"""Live order status, kitchen ticket progress, and ordered item detail tools."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from langchain_core.tools import tool

from balu_ai.config import settings
from balu_ai.database import (
    STATUS_TO_KOT_STATUS,
    VALID_ORDER_STATUSES,
    get_connection,
    init_db,
)
from balu_ai.tools.order_tools import normalize_table_number

PROGRESSION_ORDER = ["CONFIRMED", "PREPARING", "READY", "SERVED"]


def _parse_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _build_order_payload(conn: Any, order_row: Any) -> dict[str, Any]:
    order = dict(order_row)
    items = [
        dict(r)
        for r in conn.execute(
            "SELECT dish_id, dish_name, station, dietary, quantity, unit_price, line_total, spice_preference, special_instructions, prep_time_mins "
            "FROM order_items WHERE order_id = ? ORDER BY id ASC",
            (order["order_id"],),
        ).fetchall()
    ]
    kots = [
        dict(r)
        for r in conn.execute(
            "SELECT kot_id, station, ticket_status, items_summary, estimated_prep_mins, dispatched_at "
            "FROM kitchen_tickets WHERE order_id = ? ORDER BY kot_id ASC",
            (order["order_id"],),
        ).fetchall()
    ]

    now = datetime.now(timezone.utc)
    created_dt = _parse_utc(order.get("created_at")) or now
    ready_dt = _parse_utc(order.get("estimated_ready_at"))
    served_dt = _parse_utc(order.get("served_at")) or (_parse_utc(order.get("updated_at")) if order["status"] == "SERVED" else None)

    if order["status"] == "SERVED" and served_dt is not None:
        elapsed_wait_mins = max(0, round((served_dt - created_dt).total_seconds() / 60))
        total_serve_time_mins: int | None = elapsed_wait_mins
    elif order["status"] == "CANCELLED":
        upd_dt = _parse_utc(order.get("updated_at")) or now
        elapsed_wait_mins = max(0, round((upd_dt - created_dt).total_seconds() / 60))
        total_serve_time_mins = None
    else:
        elapsed_wait_mins = max(0, round((now - created_dt).total_seconds() / 60))
        total_serve_time_mins = None

    est_prep = int(order["estimated_prep_mins"])
    remaining_mins = 0
    if order["status"] in ("CONFIRMED", "PREPARING"):
        if ready_dt is not None:
            diff = int((ready_dt - now).total_seconds() // 60)
            remaining_mins = max(1, diff) if diff >= 0 else 0
        else:
            remaining_mins = max(1, est_prep - elapsed_wait_mins)

    is_delayed = order["status"] in ("CONFIRMED", "PREPARING") and elapsed_wait_mins > est_prep

    if order["status"] == "SERVED":
        waiting_summary = f"Served in {elapsed_wait_mins} min(s) total (Est. prep was {est_prep} mins)"
    elif order["status"] == "READY":
        waiting_summary = f"Prepared in {elapsed_wait_mins} min(s) — Ready for serving/pickup!"
    elif order["status"] == "CANCELLED":
        waiting_summary = f"Cancelled after {elapsed_wait_mins} min(s)"
    else:
        delay_note = " (Running slightly behind est.)" if is_delayed else ""
        waiting_summary = (
            f"Waiting {elapsed_wait_mins} min(s) so far · ~{remaining_mins} min(s) remaining "
            f"(Est. total ~{est_prep} mins){delay_note}"
        )

    return {
        "order_id": order["order_id"],
        "status": order["status"],
        "order_type": order["order_type"],
        "table_number": order["table_number"] or "Express Takeaway Counter",
        "guest_name": order["guest_name"],
        "created_at": order["created_at"],
        "updated_at": order["updated_at"],
        "served_at": order.get("served_at") or "",
        "estimated_prep_mins": est_prep,
        "elapsed_wait_mins": elapsed_wait_mins,
        "estimated_remaining_mins": remaining_mins,
        "total_serve_time_mins": total_serve_time_mins,
        "is_delayed": is_delayed,
        "waiting_time_summary": waiting_summary,
        "estimated_ready_at": order["estimated_ready_at"],
        "notes": order["notes"],
        "ordered_items": items,
        "kitchen_tickets": kots,
        "bill": {
            "currency": settings.currency_symbol,
            "subtotal": order["subtotal"],
            "gst_amount": order["gst_amount"],
            "packaging_fee": order["packaging_fee"],
            "total_amount": order["total_amount"],
        },
    }


@tool
def get_order_status(order_id: str = "", table_number: str = "") -> str:
    """Retrieve the live status, kitchen station tickets, estimated remaining time, ordered items, and itemized bill for an order ID or table number."""
    init_db(seed=True)
    oid = order_id.strip().upper()
    tnum = normalize_table_number(table_number)

    with get_connection() as conn:
        order_rows = []
        if oid:
            row = conn.execute("SELECT * FROM orders WHERE UPPER(order_id) = ?", (oid,)).fetchone()
            if row:
                order_rows = [row]
        elif tnum:
            order_rows = conn.execute(
                "SELECT * FROM orders WHERE UPPER(table_number) = ? ORDER BY created_at DESC LIMIT 3",
                (tnum,),
            ).fetchall()
        else:
            return json.dumps(
                {
                    "found": False,
                    "error": "Please provide an Order ID (e.g., ORD-1001) or Table Number (e.g., T-02) to check status.",
                },
                ensure_ascii=False,
            )

        if not order_rows:
            return json.dumps(
                {
                    "found": False,
                    "error": f"No order found matching order_id='{order_id}' table_number='{table_number}'.",
                },
                ensure_ascii=False,
            )

        orders = [_build_order_payload(conn, r) for r in order_rows]
        return json.dumps({"found": True, "count": len(orders), "orders": orders}, ensure_ascii=False)


@tool
def list_active_orders(table_number: str = "") -> str:
    """List all active (non-served, non-cancelled) orders, optionally filtered by table number."""
    init_db(seed=True)
    tnum = normalize_table_number(table_number)
    with get_connection() as conn:
        if tnum:
            rows = conn.execute(
                "SELECT * FROM orders WHERE UPPER(table_number) = ? AND status NOT IN ('SERVED', 'CANCELLED') ORDER BY created_at DESC",
                (tnum,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM orders WHERE status NOT IN ('SERVED', 'CANCELLED') ORDER BY created_at DESC"
            ).fetchall()
        orders = [_build_order_payload(conn, r) for r in rows]
        return json.dumps({"count": len(orders), "active_orders": orders}, ensure_ascii=False)


def advance_order_status(order_id: str, new_status: str | None = None) -> dict[str, Any]:
    """Update an order's kitchen status (CONFIRMED -> PREPARING -> READY -> SERVED). Used by the Kitchen Display Board & tests."""
    init_db(seed=True)
    oid = order_id.strip().upper()
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM orders WHERE UPPER(order_id) = ?", (oid,)).fetchone()
        if not row:
            return {"ok": False, "error": f"Order '{order_id}' not found."}
        current = row["status"]
        if new_status:
            target = new_status.strip().upper()
            if target not in VALID_ORDER_STATUSES:
                return {"ok": False, "error": f"Invalid status '{new_status}'. Valid: {VALID_ORDER_STATUSES}"}
        else:
            if current in PROGRESSION_ORDER:
                idx = PROGRESSION_ORDER.index(current)
                target = PROGRESSION_ORDER[min(idx + 1, len(PROGRESSION_ORDER) - 1)]
            else:
                target = current

        now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        served_at_val = now_iso if target == "SERVED" else (row["served_at"] or "")
        conn.execute(
            "UPDATE orders SET status = ?, updated_at = ?, served_at = ? WHERE order_id = ?",
            (target, now_iso, served_at_val, row["order_id"]),
        )
        kot_status = STATUS_TO_KOT_STATUS.get(target, "QUEUED")
        conn.execute(
            "UPDATE kitchen_tickets SET ticket_status = ? WHERE order_id = ?",
            (kot_status, row["order_id"]),
        )
        updated = conn.execute("SELECT * FROM orders WHERE order_id = ?", (row["order_id"],)).fetchone()
        return {"ok": True, "order": _build_order_payload(conn, updated)}
