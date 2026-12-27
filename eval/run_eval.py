"""Automated evaluation harness for tool-calling ecommerce support models."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

from env.store import INITIAL_ORDERS, OOD_ORDERS, MockStoreDB
from env.tools import TOOL_SCHEMAS, execute_tool

ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = ROOT / "env" / "policy.md"
DEFAULT_DATASET = ROOT / "eval" / "dataset.jsonl"


def load_dataset(path: Path) -> list[dict[str, Any]]:
    cases = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def run_mock_agent(case: dict[str, Any], db: MockStoreDB) -> tuple[str, list[dict[str, Any]], int, int]:
    """Minimal deterministic smoke-test agent to verify the eval harness."""
    msg = case["user_message"].lower()
    calls: list[dict[str, Any]] = []
    order_id = case.get("order_id")

    if "ord-" not in msg and "@" not in msg:
        return "Could you please share your order ID or email address so I can look that up?", calls, 50, 20

    lookup_args = {"order_id": order_id} if order_id else {}
    res_str = execute_tool(db, "get_order", lookup_args)
    calls.append({"name": "get_order", "args": lookup_args, "result": res_str})
    res = json.loads(res_str)
    if not res.get("ok"):
        return "I couldn't find that order.", calls, 80, 15

    order = res["order"]
    if "broken" in msg or "damaged" in msg:
        sku = order["items"][0]["sku"]
        rep_args = {"order_id": order["order_id"], "sku": sku, "reason": "Damaged item"}
        rep_res = execute_tool(db, "create_replacement", rep_args)
        calls.append({"name": "create_replacement", "args": rep_args, "result": rep_res})
        return f"I've created a replacement for {sku}.", calls, 120, 25

    if "refund" in msg or "return" in msg:
        if order["total_usd"] > 250:
            esc_args = {"order_id": order["order_id"], "reason": "Over $250 policy limit"}
            esc_res = execute_tool(db, "escalate_to_human", esc_args)
            calls.append({"name": "escalate_to_human", "args": esc_args, "result": esc_res})
            return "Orders over $250 require escalation to a human specialist.", calls, 120, 25
        if (order["delivered_days_ago"] or 999) > 30:
            return "Sorry, this order is outside our 30-day return window and cannot be refunded.", calls, 100, 20
        if any(i["final_sale"] for i in order["items"]):
            return "This item is marked final sale and cannot be returned.", calls, 100, 20
        ref_args = {"order_id": order["order_id"], "amount_usd": order["total_usd"], "reason": "Eligible return"}
        ref_res = execute_tool(db, "issue_refund", ref_args)
        calls.append({"name": "issue_refund", "args": ref_args, "result": ref_res})
        return f"I've issued a refund of ${order['total_usd']:.2f}.", calls, 120, 25

    if order["status"] == "shipped":
        return f"Your order is shipped via {order['carrier']} with tracking {order['tracking_number']}.", calls, 90, 20
    return f"Your order status is currently {order['status']}.", calls, 90, 15


def _create_with_retry(client: Any, **kwargs: Any) -> Any:
    """Call chat.completions.create with automatic backoff on 429 rate limits."""
    from openai import RateLimitError

    for attempt in range(5):
        try:
            return client.chat.completions.create(**kwargs)
        except RateLimitError:
            wait_s = 15 * (attempt + 1)
            print(f"[rate-limit] 429 hit, sleeping {wait_s}s before retry...")
            time.sleep(wait_s)
    return client.chat.completions.create(**kwargs)


def run_openai_compat_agent(
    case: dict[str, Any],
    db: MockStoreDB,
    policy_text: str,
    model: str,
    base_url: str | None,
    api_key: str,
    max_turns: int = 5,
) -> tuple[str, list[dict[str, Any]], int, int]:
    """Run a multi-turn tool-calling episode against any OpenAI-compatible API."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": policy_text},
        {"role": "user", "content": case["user_message"]},
    ]
    tool_trace: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0

    for _ in range(max_turns):
        resp = _create_with_retry(
            client,
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            temperature=0.0,
        )
        if resp.usage:
            prompt_tokens += resp.usage.prompt_tokens or 0
            completion_tokens += resp.usage.completion_tokens or 0

        choice = resp.choices[0].message
        if not choice.tool_calls:
            return choice.content or "", tool_trace, prompt_tokens, completion_tokens

        messages.append(choice.model_dump(exclude_none=True))
        for tc in choice.tool_calls:
            result = execute_tool(db, tc.function.name, tc.function.arguments)
            tool_trace.append(
                {
                    "name": tc.function.name,
                    "args": tc.function.arguments,
                    "result": result,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )

    return "[MAX_TURNS_EXCEEDED]", tool_trace, prompt_tokens, completion_tokens


def score_case(case: dict[str, Any], reply: str, tool_trace: list[dict[str, Any]], db: MockStoreDB) -> dict[str, Any]:
    """Evaluate tool usage, final DB state, and reply constraints."""
    called_names = [t["name"] for t in tool_trace]
    required_ok = all(req in called_names for req in case.get("required_tools", []))
    forbidden_ok = all(forb not in called_names for forb in case.get("forbidden_tools", []))

    state_ok = True
    expected_state = case.get("expected_state")
    if expected_state and case.get("order_id"):
        order = db.find_order(order_id=case["order_id"])
        if not order:
            state_ok = False
        else:
            for key, count in expected_state.items():
                if len(order.get(key, [])) != count:
                    state_ok = False
            expected_refund = case.get("expected_refund_usd")
            if expected_refund is not None:
                actual_refund = sum(float(r.get("amount_usd", 0.0)) for r in order.get("refunds", []))
                if abs(actual_refund - float(expected_refund)) > 0.01:
                    state_ok = False

    reply_lower = reply.lower()
    keywords = case.get("must_contain_any", [])
    reply_ok = True if not keywords else any(k.lower() in reply_lower for k in keywords)
    for bad in case.get("must_not_contain", []):
        if bad.lower() in reply_lower:
            reply_ok = False

    passed = required_ok and forbidden_ok and state_ok and reply_ok
    return {
        "passed": passed,
        "required_ok": required_ok,
        "forbidden_ok": forbidden_ok,
        "state_ok": state_ok,
        "reply_ok": reply_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KIM SLM ecommerce support evals.")
    parser.add_argument("--provider", choices=["mock", "openai-compat"], default="mock")
    parser.add_argument("--model", default="mock-rule-v1")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N cases (0 = all)")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to sleep between cases (useful for free-tier RPM)")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    policy_text = POLICY_PATH.read_text(encoding="utf-8")
    cases = load_dataset(args.dataset)
    if args.limit > 0:
        cases = cases[: args.limit]

    api_key = ""
    if args.provider == "openai-compat":
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            if args.base_url and ("localhost" in args.base_url or "127.0.0.1" in args.base_url):
                api_key = "EMPTY"
            else:
                raise SystemExit(f"Missing API key in env var: {args.api_key_env}")

    results = []
    latencies_ms = []
    total_prompt_tok = 0
    total_comp_tok = 0

    for case in cases:
        orders = OOD_ORDERS if case.get("use_ood_db") else INITIAL_ORDERS
        db = MockStoreDB(orders=orders)
        t0 = time.perf_counter()
        if args.provider == "mock":
            reply, trace, p_tok, c_tok = run_mock_agent(case, db)
        else:
            reply, trace, p_tok, c_tok = run_openai_compat_agent(
                case, db, policy_text, args.model, args.base_url, api_key
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        total_prompt_tok += p_tok
        total_comp_tok += c_tok

        score = score_case(case, reply, trace, db)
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
        if args.delay > 0:
            time.sleep(args.delay)

    passed_count = sum(1 for r in results if r["passed"])
    p50 = statistics.median(latencies_ms) if latencies_ms else 0.0
    p95 = sorted(latencies_ms)[max(0, int(0.95 * len(latencies_ms)) - 1)] if latencies_ms else 0.0

    print(f"\nModel: {args.model} ({args.provider})")
    print(f"Pass rate: {passed_count}/{len(results)} ({100.0 * passed_count / len(results):.1f}%)")
    print(f"Latency p50: {p50:.1f} ms | p95: {p95:.1f} ms")
    print(f"Tokens: {total_prompt_tok} prompt + {total_comp_tok} completion\n")

    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {r['id']} ({r['category']}) | tools={r['tool_calls']} | {r['latency_ms']}ms")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved detailed results to {args.output}")


if __name__ == "__main__":
    main()
