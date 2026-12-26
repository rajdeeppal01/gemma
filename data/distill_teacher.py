"""Distill verified tool-calling trajectories from a frontier teacher model."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from openai import OpenAI, RateLimitError

from env.store import MockStoreDB
from env.tools import TOOL_SCHEMAS, execute_tool
from eval.run_eval import POLICY_PATH, load_dataset, score_case

ROOT = Path(__file__).resolve().parent.parent


def _create_with_retry(client: OpenAI, **kwargs: Any) -> Any:
    for attempt in range(5):
        try:
            return client.chat.completions.create(**kwargs)
        except RateLimitError:
            wait_s = 15 * (attempt + 1)
            print(f"[rate-limit] 429 hit, sleeping {wait_s}s before retry...")
            time.sleep(wait_s)
    return client.chat.completions.create(**kwargs)


def collect_trajectory(
    client: OpenAI,
    model: str,
    policy_text: str,
    case: dict[str, Any],
    max_turns: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run a single episode and return (messages, score_dict)."""
    db = MockStoreDB()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": policy_text},
        {"role": "user", "content": case["user_message"]},
    ]
    tool_trace: list[dict[str, Any]] = []
    final_reply = ""

    for _ in range(max_turns):
        resp = _create_with_retry(
            client,
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            temperature=0.0,
        )
        choice = resp.choices[0].message
        if not choice.tool_calls:
            final_reply = choice.content or ""
            messages.append({"role": "assistant", "content": final_reply})
            break

        messages.append(choice.model_dump(exclude_none=True))
        for tc in choice.tool_calls:
            result = execute_tool(db, tc.function.name, tc.function.arguments)
            tool_trace.append({"name": tc.function.name, "args": tc.function.arguments, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    score = score_case(case, final_reply, tool_trace, db)
    return messages, score


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verified SFT traces from a teacher API.")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--base-url", default="https://generativelanguage.googleapis.com/v1beta/openai/")
    parser.add_argument("--api-key-env", default="GEMINI_API_KEY")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train_prompts.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "train_sft.jsonl")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise SystemExit(f"Missing API key in env var: {args.api_key_env}")

    client = OpenAI(api_key=api_key, base_url=args.base_url)
    policy_text = POLICY_PATH.read_text(encoding="utf-8")
    cases = load_dataset(args.input)

    kept = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for case in cases:
            messages, score = collect_trajectory(client, args.model, policy_text, case)
            if score["passed"]:
                out.write(json.dumps({"id": case["id"], "messages": messages, "tools": TOOL_SCHEMAS}) + "\n")
                kept += 1

    print(f"Distilled {kept}/{len(cases)} verified trajectories -> {args.output}")


if __name__ == "__main__":
    main()
