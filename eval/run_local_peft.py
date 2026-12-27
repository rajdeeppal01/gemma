"""Local 4-bit Transformers + PEFT evaluator for Gemma 4 (works on a 16GB T4 GPU)."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from env.store import INITIAL_ORDERS, OOD_ORDERS, MockStoreDB
from env.tools import TOOL_SCHEMAS, execute_tool
from eval.run_eval import DEFAULT_DATASET, POLICY_PATH, load_dataset, score_case


def _parse_gemma4_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse Gemma 4 native tool calls or JSON tool calls from generated text."""
    calls: list[dict[str, Any]] = []
    # Pattern 1: Gemma 4 native: <|tool_call>call:fn_name{...}<tool_call|>
    for match in re.finditer(r"call:(\w+)\s*(\{.*?\})\s*(?:<tool_call\|>|$)", text, re.DOTALL):
        name, raw = match.group(1), match.group(2)
        # Convert Gemma 4 pseudo-JSON (<|"|>str<|"|> or unquoted keys) safely
        cleaned = raw.replace('<|"|>', '"')
        cleaned = re.sub(r"([{,]\s*)([a-zA-Z_]\w*)\s*:", r'\1"\2":', cleaned)
        try:
            args = json.loads(cleaned)
        except json.JSONDecodeError:
            args = {}
        calls.append({"name": name, "args": args})
    if calls:
        return calls

    # Pattern 2: Fallback JSON object {"name": "...", "arguments": {...}}
    for match in re.finditer(r'\{\s*"name"\s*:\s*"(\w+)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}', text, re.DOTALL):
        try:
            args = json.loads(match.group(2))
        except json.JSONDecodeError:
            args = {}
        calls.append({"name": match.group(1), "args": args})
    return calls


def _strip_special_blocks(text: str) -> str:
    text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.DOTALL)
    text = re.sub(r"<\|tool_call>.*?<tool_call\|>", "", text, flags=re.DOTALL)
    return text.strip()


def run_episode(
    model: Any,
    tokenizer: Any,
    policy_text: str,
    case: dict[str, Any],
    max_turns: int = 5,
    max_new_tokens: int = 256,
    debug: bool = False,
) -> tuple[str, list[dict[str, Any]], int, int]:
    orders = OOD_ORDERS if case.get("use_ood_db") else INITIAL_ORDERS
    db = MockStoreDB(orders=orders)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": policy_text},
        {"role": "user", "content": case["user_message"]},
    ]
    tool_trace: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0
    final_reply = ""

    for turn in range(max_turns):
        rendered = tokenizer.apply_chat_template(
            messages,
            tools=TOOL_SCHEMAS,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
        in_len = inputs["input_ids"].shape[1]
        prompt_tokens += in_len

        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0][in_len:]
        completion_tokens += int(gen_ids.shape[0])
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        clean_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        if debug:
            print(f"  [turn {turn}] raw={raw_text!r}")

        parsed_calls = _parse_gemma4_tool_calls(raw_text)
        if not parsed_calls:
            final_reply = _strip_special_blocks(clean_text)
            break

        tc_msgs = []
        for idx, tc in enumerate(parsed_calls):
            tc_msgs.append(
                {
                    "id": f"call_{turn}_{idx}",
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["args"]},
                }
            )
        messages.append({"role": "assistant", "content": "", "tool_calls": tc_msgs})

        for idx, tc in enumerate(parsed_calls):
            result = execute_tool(db, tc["name"], tc["args"])
            tool_trace.append({"name": tc["name"], "args": tc["args"], "result": result})
            messages.append({"role": "tool", "tool_call_id": f"call_{turn}_{idx}", "content": result})

    return final_reply, tool_trace, prompt_tokens, completion_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Gemma 4 (+ optional LoRA) in 4-bit locally.")
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter dir (omit for zero-shot baseline)")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    has_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if has_bf16 else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        dtype=compute_dtype,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, args.adapter) if args.adapter else base_model
    model.eval()

    policy_text = POLICY_PATH.read_text(encoding="utf-8")
    cases = load_dataset(args.dataset)
    if args.limit > 0:
        cases = cases[: args.limit]

    label = f"{args.model} + {args.adapter}" if args.adapter else f"{args.model} (zero-shot)"
    results = []
    latencies_ms = []
    total_p = 0
    total_c = 0

    for case in cases:
        t0 = time.perf_counter()
        reply, trace, p_tok, c_tok = run_episode(model, tokenizer, policy_text, case, debug=args.debug)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        total_p += p_tok
        total_c += c_tok

        orders = OOD_ORDERS if case.get("use_ood_db") else INITIAL_ORDERS
        db_check = MockStoreDB(orders=orders)
        for t in trace:
            execute_tool(db_check, t["name"], t["args"])
        score = score_case(case, reply, trace, db_check)
        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "latency_ms": round(elapsed_ms, 2),
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "tool_calls": [t["name"] for t in trace],
                "reply": reply,
                **score,
            }
        )

    passed_count = sum(1 for r in results if r["passed"])
    p50 = statistics.median(latencies_ms) if latencies_ms else 0.0
    p95 = sorted(latencies_ms)[max(0, int(0.95 * len(latencies_ms)) - 1)] if latencies_ms else 0.0

    print(f"\nModel: {label}")
    print(f"Pass rate: {passed_count}/{len(results)} ({100.0 * passed_count / len(results):.1f}%)")
    print(f"Latency p50: {p50:.1f} ms | p95: {p95:.1f} ms")
    print(f"Tokens: {total_p} prompt + {total_c} completion\n")

    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {r['id']} ({r['category']}) | tools={r['tool_calls']} | {r['latency_ms']}ms")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved detailed results to {args.output}")


if __name__ == "__main__":
    main()
