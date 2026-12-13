"""Unit tests for SQLite persistence, menu search, billing math, KOT dispatch, and order status."""

from __future__ import annotations

import json

import pytest

from balu_ai.database import init_db
from balu_ai.tools.menu_tools import get_dish_details, get_restaurant_policies, search_menu
from balu_ai.tools.order_tools import calculate_bill_preview, cancel_order, place_kitchen_order
from balu_ai.tools.status_tools import advance_order_status, get_order_status


@pytest.fixture()
def isolated_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_balu.db"
    monkeypatch.setenv("BALU_DB_PATH", str(db_file))
    init_db(db_file, seed=True)
    return db_file


def test_menu_search_filters(isolated_db):
    # Veg + Nut-free starters
    res = json.loads(
        search_menu.invoke(
            {"category": "Starters", "dietary": "Veg", "exclude_allergen": "Nuts", "only_available": True}
        )
    )
    names = {d["name"] for d in res["dishes"]}
    assert "Paneer Tikka" in names
    assert "Crispy Corn Pepper Fry" in names
    assert "Guntur Chicken 65" not in names

    # Check sold-out dish details
    sold_out = json.loads(get_dish_details.invoke({"dish_name_or_id": "Mutton Rogan Josh"}))
    assert sold_out["found"] is True
    assert sold_out["dish"]["is_available"] is False

    # Policies
    policies = json.loads(get_restaurant_policies.invoke({"topic": "billing"}))
    assert len(policies["policies"]) >= 1
    assert "5% GST" in policies["policies"][0]["details"]


def test_bill_calculation_dine_in_and_takeaway(isolated_db):
    items = [
        {"dish_name_or_id": "Paneer Tikka", "quantity": 2, "spice_preference": "Medium"},
        {"dish_name_or_id": "Garlic Naan", "quantity": 2},
    ]
    dine_in = json.loads(calculate_bill_preview.invoke({"items": items, "order_type": "Dine-In"}))
    assert dine_in["ok"] is True
    # 2*260 + 2*75 = 670; 5% GST = 33.5; total = 703.5
    assert dine_in["bill"]["subtotal"] == 670.0
    assert dine_in["bill"]["gst_amount"] == 33.5
    assert dine_in["bill"]["packaging_fee"] == 0.0
    assert dine_in["bill"]["total_amount"] == 703.5

    takeaway = json.loads(calculate_bill_preview.invoke({"items": items, "order_type": "Takeaway"}))
    assert takeaway["ok"] is True
    assert takeaway["bill"]["packaging_fee"] == 20.0
    assert takeaway["bill"]["total_amount"] == 723.5


def test_place_order_creates_kot_and_advances_status(isolated_db):
    # Requires table number for Dine-In
    missing_table = json.loads(
        place_kitchen_order.invoke(
            {
                "items": [{"dish_name_or_id": "Dal Tadka", "quantity": 1}],
                "order_type": "Dine-In",
                "table_number": "",
            }
        )
    )
    assert missing_table["ok"] is False
    assert missing_table["needs_info"] == "table_number"

    # Valid multi-station order
    placed = json.loads(
        place_kitchen_order.invoke(
            {
                "items": [
                    {"dish_name_or_id": "Paneer Tikka", "quantity": 1, "spice_preference": "Spicy"},
                    {"dish_name_or_id": "Dal Tadka", "quantity": 1, "special_instructions": "Less oil"},
                ],
                "order_type": "Dine-In",
                "table_number": "4",
                "guest_name": "Meera",
            }
        )
    )
    assert placed["ok"] is True
    oid = placed["order_id"]
    assert placed["table_number"] == "T-04"
    assert len(placed["kitchen_tickets"]) == 2  # Tandoor + Curry Kitchen

    # Status check
    status_res = json.loads(get_order_status.invoke({"order_id": oid}))
    assert status_res["found"] is True
    assert status_res["orders"][0]["status"] == "CONFIRMED"
    assert len(status_res["orders"][0]["ordered_items"]) == 2

    # Advance kitchen status to PREPARING -> cannot cancel anymore
    adv = advance_order_status(oid, "PREPARING")
    assert adv["ok"] is True
    assert adv["order"]["status"] == "PREPARING"
    assert isinstance(adv["order"]["elapsed_wait_mins"], int)
    assert "Waiting" in adv["order"]["waiting_time_summary"]

    # Advance to SERVED -> served_at and total_serve_time_mins are recorded
    served = advance_order_status(oid, "SERVED")
    assert served["ok"] is True
    assert served["order"]["status"] == "SERVED"
    assert served["order"]["served_at"] != ""
    assert isinstance(served["order"]["total_serve_time_mins"], int)
    assert "Served in" in served["order"]["waiting_time_summary"]

    cancel_fail = json.loads(cancel_order.invoke({"order_id": oid}))
    assert cancel_fail["ok"] is False

    # Seeded ORD-1001 was created 8 mins ago -> elapsed_wait_mins >= 8
    seeded = json.loads(get_order_status.invoke({"order_id": "ORD-1001"}))
    assert seeded["orders"][0]["elapsed_wait_mins"] >= 8
