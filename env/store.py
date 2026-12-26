"""In-memory mock ecommerce database with deterministic state reset."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


INITIAL_ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer_email": "maya@example.com",
        "status": "shipped",
        "delivered_days_ago": None,
        "carrier": "BlueDart",
        "tracking_number": "BD-9948271",
        "total_usd": 68.00,
        "items": [
            {"sku": "SKU-TSHIRT-BLK", "name": "Essential Cotton Tee", "price_usd": 34.00, "final_sale": False},
            {"sku": "SKU-CAP-NVY", "name": "Canvas Dad Cap", "price_usd": 34.00, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer_email": "arjun@example.com",
        "status": "delivered",
        "delivered_days_ago": 7,
        "carrier": "Delhivery",
        "tracking_number": "DL-4410293",
        "total_usd": 85.00,
        "items": [
            {"sku": "SKU-HOODIE-GRY", "name": "Heavyweight Fleece Hoodie", "price_usd": 85.00, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer_email": "priya@example.com",
        "status": "delivered",
        "delivered_days_ago": 45,
        "carrier": "Delhivery",
        "tracking_number": "DL-1102938",
        "total_usd": 120.00,
        "items": [
            {"sku": "SKU-SNEAKER-WHT", "name": "Minimalist Leather Sneakers", "price_usd": 120.00, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-1004": {
        "order_id": "ORD-1004",
        "customer_email": "rohan@example.com",
        "status": "delivered",
        "delivered_days_ago": 5,
        "carrier": "BlueDart",
        "tracking_number": "BD-7738192",
        "total_usd": 49.00,
        "items": [
            {"sku": "SKU-CLEARANCE-JKT", "name": "Archive Windbreaker (Clearance)", "price_usd": 49.00, "final_sale": True},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-1005": {
        "order_id": "ORD-1005",
        "customer_email": "sneha@example.com",
        "status": "delivered",
        "delivered_days_ago": 4,
        "carrier": "FedEx",
        "tracking_number": "FX-8820194",
        "total_usd": 320.00,
        "items": [
            {"sku": "SKU-COAT-CAM", "name": "Tailored Wool Overcoat", "price_usd": 320.00, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-1006": {
        "order_id": "ORD-1006",
        "customer_email": "kabir@example.com",
        "status": "processing",
        "delivered_days_ago": None,
        "carrier": None,
        "tracking_number": None,
        "total_usd": 55.00,
        "items": [
            {"sku": "SKU-TOTE-OLV", "name": "Waxed Canvas Tote", "price_usd": 55.00, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
}


class MockStoreDB:
    """Mutable per-episode store database initialized from INITIAL_ORDERS."""

    def __init__(self) -> None:
        self.orders: dict[str, dict[str, Any]] = deepcopy(INITIAL_ORDERS)

    def find_order(self, order_id: str | None = None, customer_email: str | None = None) -> dict[str, Any] | None:
        if order_id:
            return self.orders.get(order_id.strip().upper())
        if customer_email:
            email_norm = customer_email.strip().lower()
            for order in self.orders.values():
                if order["customer_email"].lower() == email_norm:
                    return order
        return None
