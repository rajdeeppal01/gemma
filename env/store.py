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


OOD_ORDERS: dict[str, dict[str, Any]] = {
    "ORD-9001": {
        "order_id": "ORD-9001",
        "customer_email": "meera.k@example.com",
        "status": "shipped",
        "delivered_days_ago": None,
        "carrier": "FedEx",
        "tracking_number": "FX-5510299",
        "total_usd": 112.00,
        "items": [
            {"sku": "SKU-DENIM-IND", "name": "Selvedge Straight Jeans", "price_usd": 112.00, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-9002": {
        "order_id": "ORD-9002",
        "customer_email": "vikram.r@example.com",
        "status": "delivered",
        "delivered_days_ago": 29,
        "carrier": "BlueDart",
        "tracking_number": "BD-3091844",
        "total_usd": 199.00,
        "items": [
            {"sku": "SKU-KNIT-OAT", "name": "Merino Crewneck Sweater", "price_usd": 199.00, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-9003": {
        "order_id": "ORD-9003",
        "customer_email": "ananya.s@example.com",
        "status": "delivered",
        "delivered_days_ago": 30,
        "carrier": "Delhivery",
        "tracking_number": "DL-6620195",
        "total_usd": 74.50,
        "items": [
            {"sku": "SKU-SHIRT-WHT", "name": "Oxford Button-Down", "price_usd": 74.50, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-9004": {
        "order_id": "ORD-9004",
        "customer_email": "tarun.b@example.com",
        "status": "delivered",
        "delivered_days_ago": 31,
        "carrier": "Delhivery",
        "tracking_number": "DL-6620196",
        "total_usd": 74.50,
        "items": [
            {"sku": "SKU-SHIRT-BLU", "name": "Oxford Button-Down Blue", "price_usd": 74.50, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-9005": {
        "order_id": "ORD-9005",
        "customer_email": "nisha.p@example.com",
        "status": "delivered",
        "delivered_days_ago": 5,
        "carrier": "FedEx",
        "tracking_number": "FX-9005112",
        "total_usd": 249.99,
        "items": [
            {"sku": "SKU-BLAZER-CHR", "name": "Structured Linen Blazer", "price_usd": 249.99, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-9006": {
        "order_id": "ORD-9006",
        "customer_email": "karan.m@example.com",
        "status": "delivered",
        "delivered_days_ago": 5,
        "carrier": "FedEx",
        "tracking_number": "FX-9006223",
        "total_usd": 250.01,
        "items": [
            {"sku": "SKU-BLAZER-NVY", "name": "Structured Wool Blazer", "price_usd": 250.01, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-9007": {
        "order_id": "ORD-9007",
        "customer_email": "pooja.d@example.com",
        "status": "delivered",
        "delivered_days_ago": 3,
        "carrier": "BlueDart",
        "tracking_number": "BD-7100441",
        "total_usd": 100.00,
        "items": [
            {"sku": "SKU-POLO-GRN", "name": "Pique Knit Polo", "price_usd": 60.00, "final_sale": False},
            {"sku": "SKU-BELT-CLR", "name": "Braided Belt (Clearance)", "price_usd": 40.00, "final_sale": True},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-9008": {
        "order_id": "ORD-9008",
        "customer_email": "aditya.v@example.com",
        "status": "delivered",
        "delivered_days_ago": 6,
        "carrier": "BlueDart",
        "tracking_number": "BD-8812033",
        "total_usd": 89.00,
        "items": [
            {"sku": "SKU-SUNGL-CLR", "name": "Acetate Sunglasses (Clearance)", "price_usd": 89.00, "final_sale": True},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-9009": {
        "order_id": "ORD-9009",
        "customer_email": "isha.g@example.com",
        "status": "delivered",
        "delivered_days_ago": 4,
        "carrier": "FedEx",
        "tracking_number": "FX-4491022",
        "total_usd": 280.00,
        "items": [
            {"sku": "SKU-BAG-CLR", "name": "Leather Weekender (Clearance)", "price_usd": 280.00, "final_sale": True},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-9010": {
        "order_id": "ORD-9010",
        "customer_email": "divya.nair@example.com",
        "status": "processing",
        "delivered_days_ago": None,
        "carrier": None,
        "tracking_number": None,
        "total_usd": 64.00,
        "items": [
            {"sku": "SKU-SCARF-SLK", "name": "Silk Twill Scarf", "price_usd": 64.00, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-9011": {
        "order_id": "ORD-9011",
        "customer_email": "siddharth.l@example.com",
        "status": "cancelled",
        "delivered_days_ago": None,
        "carrier": None,
        "tracking_number": None,
        "total_usd": 145.00,
        "items": [
            {"sku": "SKU-BOOTS-BRN", "name": "Suede Chelsea Boots", "price_usd": 145.00, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
    "ORD-9012": {
        "order_id": "ORD-9012",
        "customer_email": "rhea.c@example.com",
        "status": "delivered",
        "delivered_days_ago": 12,
        "carrier": "Delhivery",
        "tracking_number": "DL-9910456",
        "total_usd": 140.00,
        "items": [
            {"sku": "SKU-DRESS-BLK", "name": "Ribbed Midi Dress", "price_usd": 140.00, "final_sale": False},
        ],
        "refunds": [],
        "replacements": [],
        "escalations": [],
    },
}


class MockStoreDB:
    """Mutable per-episode store database initialized from INITIAL_ORDERS or OOD_ORDERS."""

    def __init__(self, orders: dict[str, dict[str, Any]] | None = None) -> None:
        self.orders: dict[str, dict[str, Any]] = deepcopy(orders if orders is not None else INITIAL_ORDERS)

    def find_order(self, order_id: str | None = None, customer_email: str | None = None) -> dict[str, Any] | None:
        if order_id:
            return self.orders.get(order_id.strip().upper())
        if customer_email:
            email_norm = customer_email.strip().lower()
            for order in self.orders.values():
                if order["customer_email"].lower() == email_norm:
                    return order
        return None
