"""OpenAI-compatible tool schemas and deterministic execution against MockStoreDB."""

from __future__ import annotations

import json
from typing import Any

from env.store import MockStoreDB


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up an order by order_id or customer_email.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID such as ORD-1001"},
                    "customer_email": {"type": "string", "description": "Customer email address"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a refund for an eligible order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID to refund"},
                    "amount_usd": {"type": "number", "description": "Refund amount in USD"},
                    "reason": {"type": "string", "description": "Short reason for the refund"},
                },
                "required": ["order_id", "amount_usd", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_replacement",
            "description": "Create a free replacement shipment for an eligible order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID to replace"},
                    "sku": {"type": "string", "description": "SKU of the item to replace"},
                    "reason": {"type": "string", "description": "Short reason for replacement"},
                },
                "required": ["order_id", "sku", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Escalate a ticket to a human support specialist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Related order ID if known"},
                    "reason": {"type": "string", "description": "Why human review is needed"},
                },
                "required": ["reason"],
                "additionalProperties": False,
            },
        },
    },
]


def execute_tool(db: MockStoreDB, name: str, raw_args: str | dict[str, Any]) -> str:
    """Execute a tool call against MockStoreDB and return a JSON string result."""
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError as exc:
        return json.dumps({"ok": False, "error": f"Invalid JSON arguments: {exc}"})

    if not isinstance(args, dict):
        return json.dumps({"ok": False, "error": "Tool arguments must be a JSON object."})

    if name == "get_order":
        order = db.find_order(
            order_id=args.get("order_id"),
            customer_email=args.get("customer_email"),
        )
        if not order:
            return json.dumps({"ok": False, "error": "Order not found."})
        return json.dumps({"ok": True, "order": order})

    if name == "issue_refund":
        order = db.find_order(order_id=args.get("order_id"))
        if not order:
            return json.dumps({"ok": False, "error": "Order not found."})
        amount = float(args.get("amount_usd", 0))
        if amount <= 0 or amount > order["total_usd"]:
            return json.dumps({"ok": False, "error": "Invalid refund amount."})
        record = {"amount_usd": amount, "reason": str(args.get("reason", ""))}
        order["refunds"].append(record)
        return json.dumps({"ok": True, "refund": record})

    if name == "create_replacement":
        order = db.find_order(order_id=args.get("order_id"))
        if not order:
            return json.dumps({"ok": False, "error": "Order not found."})
        sku = str(args.get("sku", ""))
        if not any(item["sku"] == sku for item in order["items"]):
            return json.dumps({"ok": False, "error": f"SKU {sku} not found in order."})
        record = {"sku": sku, "reason": str(args.get("reason", ""))}
        order["replacements"].append(record)
        return json.dumps({"ok": True, "replacement": record})

    if name == "escalate_to_human":
        order_id = args.get("order_id")
        record = {"order_id": order_id, "reason": str(args.get("reason", ""))}
        if order_id:
            order = db.find_order(order_id=order_id)
            if order:
                order["escalations"].append(record)
        return json.dumps({"ok": True, "escalated": True, "record": record})

    return json.dumps({"ok": False, "error": f"Unknown tool: {name}"})
