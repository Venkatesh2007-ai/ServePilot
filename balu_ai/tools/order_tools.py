"""Order taking, itemized bill calculation, kitchen ticket (KOT) dispatch, and cancellation tools."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from balu_ai.config import settings
from balu_ai.database import generate_next_order_id, get_connection, init_db
from balu_ai.tools.menu_tools import find_dish_in_db


class OrderItemSpec(BaseModel):
    dish_name_or_id: str = Field(..., description="Dish name or Dish ID (e.g., 'Paneer Tikka' or 'DISH-01').")
    quantity: int = Field(default=1, ge=1, le=50, description="Number of portions.")
    spice_preference: str = Field(default="Standard", description="Optional spice preference: Mild, Medium, Spicy, Extra Spicy, or Standard.")
    special_instructions: str = Field(default="", description="Optional preparation notes (e.g., 'less oil', 'no onion').")


def normalize_order_type(order_type: str) -> str:
    val = (order_type or "Dine-In").strip().lower()
    if "take" in val or "parcel" in val or "pickup" in val:
        return "Takeaway"
    return "Dine-In"


def normalize_table_number(table_number: str | None) -> str:
    raw = (table_number or "").strip().upper()
    if not raw:
        return ""
    if raw.isdigit():
        return f"T-{int(raw):02d}"
    if raw.startswith("TABLE"):
        digits = "".join(ch for ch in raw if ch.isdigit())
        if digits:
            return f"T-{int(digits):02d}"
    if raw.startswith("T") and "-" not in raw and raw[1:].isdigit():
        return f"T-{int(raw[1:]):02d}"
    return raw


def resolve_and_price_items(
    conn: sqlite3.Connection,
    items: list[dict[str, Any]],
    order_type: str,
) -> dict[str, Any]:
    """Validate requested items against live menu availability and compute an itemized bill."""
    if not items:
        return {"ok": False, "error": "No items were provided in the order."}

    normalized_type = normalize_order_type(order_type)
    resolved_lines: list[dict[str, Any]] = []
    unavailable_items: list[dict[str, Any]] = []
    missing_items: list[str] = []

    for raw in items:
        spec = OrderItemSpec(**raw) if isinstance(raw, dict) else raw
        dish = find_dish_in_db(conn, spec.dish_name_or_id)
        if not dish:
            missing_items.append(spec.dish_name_or_id)
            continue
        if not dish["is_available"]:
            unavailable_items.append({"requested": spec.dish_name_or_id, "dish_name": dish["name"]})
            continue

        unit_price = float(dish["price"])
        line_total = round(unit_price * spec.quantity, 2)
        spice_pref = spec.spice_preference.strip() or "Standard"
        if not dish["customizable_spice"] and spice_pref.lower() != "standard":
            spice_pref = f"Standard ({dish['spice_level']})"

        resolved_lines.append(
            {
                "dish_id": dish["id"],
                "dish_name": dish["name"],
                "station": dish["station"],
                "dietary": dish["dietary"],
                "allergens": dish["allergens"],
                "quantity": spec.quantity,
                "unit_price": unit_price,
                "line_total": line_total,
                "spice_preference": spice_pref,
                "special_instructions": spec.special_instructions.strip(),
                "prep_time_mins": int(dish["prep_time_mins"]),
            }
        )

    if missing_items or unavailable_items:
        return {
            "ok": False,
            "error": "Some requested dishes could not be added to the order.",
            "not_found": missing_items,
            "unavailable_today": unavailable_items,
            "valid_items": resolved_lines,
        }

    subtotal = round(sum(line["line_total"] for line in resolved_lines), 2)
    gst_amount = round(subtotal * settings.gst_rate, 2)
    packaging_fee = round(settings.takeaway_packaging_fee, 2) if normalized_type == "Takeaway" else 0.0
    total_amount = round(subtotal + gst_amount + packaging_fee, 2)
    # Parallel kitchen stations prepare concurrently; add slight buffer for multi-item plating
    max_item_prep = max(line["prep_time_mins"] for line in resolved_lines)
    total_qty = sum(line["quantity"] for line in resolved_lines)
    estimated_prep_mins = max_item_prep + (2 if total_qty > 3 else 0)

    return {
        "ok": True,
        "order_type": normalized_type,
        "items": resolved_lines,
        "bill": {
            "currency": settings.currency_symbol,
            "subtotal": subtotal,
            "gst_rate_percent": int(settings.gst_rate * 100),
            "gst_amount": gst_amount,
            "packaging_fee": packaging_fee,
            "total_amount": total_amount,
        },
        "estimated_prep_mins": estimated_prep_mins,
    }


@tool
def calculate_bill_preview(items: list[dict[str, Any]], order_type: str = "Dine-In") -> str:
    """Calculate an accurate itemized bill preview (line totals, 5% GST, packaging fee if Takeaway, grand total, and estimated prep time) without placing the order yet."""
    init_db(seed=True)
    with get_connection() as conn:
        result = resolve_and_price_items(conn, items, order_type)
    return json.dumps(result, ensure_ascii=False)


@tool
def place_kitchen_order(
    items: list[dict[str, Any]],
    order_type: str = "Dine-In",
    table_number: str = "",
    guest_name: str = "Guest",
    notes: str = "",
) -> str:
    """Confirm and send a Dine-In or Takeaway order directly to the kitchen. Creates an Order ID, itemized bill, and Kitchen Order Tickets (KOT) per station."""
    init_db(seed=True)
    normalized_type = normalize_order_type(order_type)
    normalized_table = normalize_table_number(table_number) if normalized_type == "Dine-In" else ""

    if normalized_type == "Dine-In" and not normalized_table:
        return json.dumps(
            {
                "ok": False,
                "needs_info": "table_number",
                "error": "A table number (e.g., T-04) is required to send a Dine-In order to the kitchen.",
            },
            ensure_ascii=False,
        )

    with get_connection() as conn:
        pricing = resolve_and_price_items(conn, items, normalized_type)
        if not pricing["ok"]:
            return json.dumps(pricing, ensure_ascii=False)

        now = datetime.now(timezone.utc).replace(microsecond=0)
        est_ready = now + timedelta(minutes=pricing["estimated_prep_mins"])
        order_id = generate_next_order_id(conn)
        bill = pricing["bill"]
        clean_guest = (guest_name or "Guest").strip() or "Guest"

        conn.execute(
            """
            INSERT INTO orders (
                order_id, order_type, table_number, guest_name, status,
                subtotal, gst_amount, packaging_fee, total_amount, estimated_prep_mins,
                created_at, updated_at, estimated_ready_at, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order_id,
                normalized_type,
                normalized_table or None,
                clean_guest,
                "CONFIRMED",
                bill["subtotal"],
                bill["gst_amount"],
                bill["packaging_fee"],
                bill["total_amount"],
                pricing["estimated_prep_mins"],
                now.isoformat(),
                now.isoformat(),
                est_ready.isoformat(),
                notes.strip(),
            ),
        )

        # Insert order lines and group by kitchen station for KOT dispatch
        station_buckets: dict[str, list[dict[str, Any]]] = {}
        for line in pricing["items"]:
            conn.execute(
                """
                INSERT INTO order_items (
                    order_id, dish_id, dish_name, station, dietary, quantity,
                    unit_price, line_total, spice_preference, special_instructions, prep_time_mins
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order_id,
                    line["dish_id"],
                    line["dish_name"],
                    line["station"],
                    line["dietary"],
                    line["quantity"],
                    line["unit_price"],
                    line["line_total"],
                    line["spice_preference"],
                    line["special_instructions"],
                    line["prep_time_mins"],
                ),
            )
            station_buckets.setdefault(line["station"], []).append(line)

        order_num = order_id.split("-")[-1]
        kots: list[dict[str, Any]] = []
        for idx, (station, s_lines) in enumerate(station_buckets.items(), start=1):
            kot_id = f"KOT-{order_num}-{idx}"
            summary_parts = []
            for sl in s_lines:
                extra = []
                if sl["spice_preference"] and sl["spice_preference"] != "Standard":
                    extra.append(sl["spice_preference"])
                if sl["special_instructions"]:
                    extra.append(sl["special_instructions"])
                suffix = f" ({', '.join(extra)})" if extra else ""
                summary_parts.append(f"{sl['quantity']}x {sl['dish_name']}{suffix}")
            station_prep = max(sl["prep_time_mins"] for sl in s_lines)
            summary_str = ", ".join(summary_parts)

            conn.execute(
                """
                INSERT INTO kitchen_tickets (
                    kot_id, order_id, station, ticket_status, items_summary, estimated_prep_mins, dispatched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (kot_id, order_id, station, "QUEUED", summary_str, station_prep, now.isoformat()),
            )
            kots.append(
                {
                    "kot_id": kot_id,
                    "station": station,
                    "ticket_status": "QUEUED",
                    "items_summary": summary_str,
                    "estimated_prep_mins": station_prep,
                }
            )

    return json.dumps(
        {
            "ok": True,
            "message": f"Order {order_id} confirmed and dispatched directly to the kitchen.",
            "order_id": order_id,
            "status": "CONFIRMED",
            "order_type": normalized_type,
            "table_number": normalized_table or "Express Takeaway Counter",
            "guest_name": clean_guest,
            "estimated_prep_mins": pricing["estimated_prep_mins"],
            "estimated_ready_at": est_ready.isoformat(),
            "items": pricing["items"],
            "bill": bill,
            "kitchen_tickets": kots,
        },
        ensure_ascii=False,
    )


@tool
def cancel_order(order_id: str, reason: str = "Guest requested cancellation") -> str:
    """Cancel an existing order if it is still in CONFIRMED status (before cooking starts)."""
    init_db(seed=True)
    oid = order_id.strip().upper()
    with get_connection() as conn:
        order = conn.execute("SELECT * FROM orders WHERE UPPER(order_id) = ?", (oid,)).fetchone()
        if not order:
            return json.dumps({"ok": False, "error": f"Order '{order_id}' was not found."}, ensure_ascii=False)
        if order["status"] != "CONFIRMED":
            return json.dumps(
                {
                    "ok": False,
                    "order_id": order["order_id"],
                    "current_status": order["status"],
                    "error": f"Order {order['order_id']} is already {order['status']} and cannot be cancelled per kitchen policy.",
                },
                ensure_ascii=False,
            )
        now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        conn.execute(
            "UPDATE orders SET status = 'CANCELLED', updated_at = ?, notes = ? WHERE order_id = ?",
            (now, f"{order['notes']} | Cancelled: {reason}".strip(" |"), order["order_id"]),
        )
        conn.execute(
            "UPDATE kitchen_tickets SET ticket_status = 'CANCELLED' WHERE order_id = ?",
            (order["order_id"],),
        )
        return json.dumps(
            {"ok": True, "order_id": order["order_id"], "status": "CANCELLED", "reason": reason},
            ensure_ascii=False,
        )
