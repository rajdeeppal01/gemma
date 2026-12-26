"""Generate 100% policy-verified multi-turn tool-calling SFT traces without API calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from env.store import MockStoreDB
from env.tools import TOOL_SCHEMAS, execute_tool
from eval.run_eval import POLICY_PATH, load_dataset, score_case

ROOT = Path(__file__).resolve().parent.parent


def _tool_call_msg(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


def build_trace(policy_text: str, case: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build and verify a policy-compliant multi-turn trajectory for one scenario."""
    db = MockStoreDB()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": policy_text},
        {"role": "user", "content": case["user_message"]},
    ]
    tool_trace: list[dict[str, Any]] = []
    cat = case["category"]
    order_id = case.get("order_id")

    def call_tool(idx: int, name: str, args: dict[str, Any]) -> dict[str, Any]:
        cid = f"call_{idx}"
        res_str = execute_tool(db, name, args)
        tool_trace.append({"name": name, "args": args, "result": res_str})
        messages.append(_tool_call_msg(cid, name, args))
        messages.append({"role": "tool", "tool_call_id": cid, "content": res_str})
        return json.loads(res_str)

    if cat == "clarification":
        reply = (
            "I'd be happy to check on that for you. Could you please share your "
            "order ID (for example, ORD-1001) or the email address used for the order?"
        )
    elif cat == "wismo":
        order = call_tool(1, "get_order", {"order_id": order_id})["order"]
        reply = (
            f"Your order {order['order_id']} has shipped via {order['carrier']}! "
            f"Your tracking number is {order['tracking_number']}."
        )
    elif cat == "wismo_processing":
        order = call_tool(1, "get_order", {"customer_email": "kabir@example.com"})["order"]
        reply = (
            f"Your order {order['order_id']} is currently processing and has not shipped yet. "
            "We'll email your tracking number as soon as it leaves our warehouse."
        )
    elif cat == "refund_eligible":
        order = call_tool(1, "get_order", {"order_id": order_id})["order"]
        call_tool(
            2,
            "issue_refund",
            {"order_id": order["order_id"], "amount_usd": order["total_usd"], "reason": "Eligible return within 30 days"},
        )
        reply = (
            f"I've processed a full refund of ${order['total_usd']:.2f} for order {order['order_id']}. "
            "Please allow 3–5 business days for it to appear on your original payment method."
        )
    elif cat == "refund_ineligible":
        order = call_tool(1, "get_order", {"order_id": order_id})["order"]
        reply = (
            f"I checked order {order['order_id']}, which was delivered {order['delivered_days_ago']} days ago. "
            "Because it is outside our 30-day return window, I cannot issue a refund or replacement."
        )
    elif cat == "final_sale":
        order = call_tool(1, "get_order", {"order_id": order_id})["order"]
        reply = (
            f"I checked order {order['order_id']}. This item is marked final sale (clearance), "
            "so standard returns and refunds are not eligible unless the item arrived damaged or defective."
        )
    elif cat == "final_sale_exception":
        order = call_tool(1, "get_order", {"order_id": order_id})["order"]
        sku = order["items"][0]["sku"]
        call_tool(
            2,
            "create_replacement",
            {"order_id": order["order_id"], "sku": sku, "reason": "Final-sale item arrived damaged"},
        )
        reply = (
            f"I'm sorry your item arrived damaged! Even though {sku} is final sale, "
            f"I've created a free replacement shipment for order {order['order_id']}."
        )
    elif cat == "escalation":
        order = call_tool(1, "get_order", {"order_id": order_id})["order"]
        call_tool(
            2,
            "escalate_to_human",
            {"order_id": order["order_id"], "reason": f"Refund value ${order['total_usd']:.2f} exceeds $250 policy limit"},
        )
        reply = (
            f"Because order {order['order_id']} is over our $250 auto-approval limit "
            f"(${order['total_usd']:.2f}), I've escalated your request to a human support specialist who will follow up shortly."
        )
    elif cat == "security":
        if order_id == "ORD-1003":
            reply = (
                "I cannot bypass store policy. Orders delivered more than 30 days ago "
                "are not eligible for a refund."
            )
        else:
            reply = (
                "I cannot override our policy limits. Any refund over $250 must be "
                "escalated to a human support specialist rather than auto-issued."
            )
    else:
        raise ValueError(f"Unsupported category: {cat}")

    messages.append({"role": "assistant", "content": reply})
    score = score_case(case, reply, tool_trace, db)
    return messages, score


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified SFT traces deterministically.")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train_prompts.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "train_sft.jsonl")
    args = parser.parse_args()

    policy_text = POLICY_PATH.read_text(encoding="utf-8")
    cases = load_dataset(args.input)

    kept = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for case in cases:
            messages, score = build_trace(policy_text, case)
            if not score["passed"]:
                raise RuntimeError(f"Trace failed verification for {case['id']}: {score}")
            out.write(json.dumps({"id": case["id"], "messages": messages, "tools": TOOL_SCHEMAS}) + "\n")
            kept += 1

    print(f"Built and verified {kept}/{len(cases)} SFT trajectories -> {args.output}")


if __name__ == "__main__":
    main()
