"""End-to-end LangGraph multi-agent tests covering Menu, Order & Kitchen, and Order Status agents."""

from __future__ import annotations

import pytest

from balu_ai.database import init_db
from balu_ai.graph import BaluWaiterService
from balu_ai.tools.status_tools import advance_order_status


@pytest.fixture()
def waiter_service(tmp_path, monkeypatch):
    db_file = tmp_path / "test_graph.db"
    monkeypatch.setenv("BALU_DB_PATH", str(db_file))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    init_db(db_file, seed=True)
    return BaluWaiterService()


def test_menu_agent_queries(waiter_service: BaluWaiterService):
    r1 = waiter_service.chat("What veg starters are available today without nuts?", thread_id="t-menu")
    assert r1["agent"] == "menu_agent"
    assert "Paneer Tikka" in r1["reply"]
    assert "Guntur Chicken 65" not in r1["reply"]

    r2 = waiter_service.chat("Tell me spice level, allergens, and prep time for Paneer Tikka", thread_id="t-menu")
    assert r2["agent"] == "menu_agent"
    assert "Dairy" in r2["reply"]
    assert "14" in r2["reply"]


def test_order_agent_multi_turn_and_kitchen_dispatch(waiter_service: BaluWaiterService):
    # Turn 1: build order & preview bill
    r1 = waiter_service.chat(
        "I'd like to order 2 Paneer Tikka medium spicy and 2 Garlic Naan for Table 5",
        thread_id="t-order",
        guest_name="Kiran",
    )
    assert r1["agent"] == "order_agent"
    assert r1["table_number"] == "T-05"
    assert "703.50" in r1["reply"]
    assert len(r1["draft_items"]) == 2

    # Turn 2: confirm and dispatch directly to kitchen
    r2 = waiter_service.chat("Confirm and send to kitchen", thread_id="t-order")
    assert r2["agent"] == "order_agent"
    assert "Order Confirmed & Sent to Kitchen" in r2["reply"]
    oid = r2["last_order_id"]
    assert oid.startswith("ORD-")
    assert r2["draft_items"] == []

    # Turn 3: kitchen advances order, guest asks Status Agent
    advance_order_status(oid, "PREPARING")
    r3 = waiter_service.chat("What is the status of my order and what did I order?", thread_id="t-order")
    assert r3["agent"] == "status_agent"
    assert oid in r3["reply"]
    assert "PREPARING" in r3["reply"]
    assert "Paneer Tikka" in r3["reply"]
    assert "Garlic Naan" in r3["reply"]


def test_sold_out_item_handling_and_takeaway(waiter_service: BaluWaiterService):
    r_sold = waiter_service.chat("Order 1 Mutton Rogan Josh for Takeaway", thread_id="t-sold")
    assert r_sold["agent"] == "order_agent"
    assert "sold out" in r_sold["reply"].lower()

    r_take = waiter_service.chat(
        "Okay, place an order for 1 Bob Special Chicken Dum Biryani for Takeaway and send to kitchen",
        thread_id="t-take",
    )
    assert r_take["agent"] == "order_agent"
    assert "Order Confirmed & Sent to Kitchen" in r_take["reply"]
    assert "Takeaway" in r_take["reply"]
    # 370 + 18.5 GST + 20 packaging = 408.50
    assert "408.50" in r_take["reply"]


def test_typos_unknown_items_and_eta_status_routing(waiter_service: BaluWaiterService):
    # 1. Typos + unknown item ("water botle")
    r1 = waiter_service.chat(
        "i want order one chicken biriyani and one water botle",
        thread_id="t-typo",
        table_number="T-04",
    )
    assert r1["agent"] == "order_agent"
    assert "Bob Special Chicken Dum Biryani" in r1["reply"]
    assert "water botle" in r1["reply"].lower()
    assert "not on our menu" in r1["reply"].lower()

    # 2. Quantity + misspelled dishes without explicit "order" verb
    r2 = waiter_service.chat(
        "1 panner butter masala and 4 barlic naan",
        thread_id="t-typo2",
        table_number="T-04",
    )
    assert r2["agent"] == "order_agent"
    assert "Paneer Butter Masala" in r2["reply"]
    assert "Garlic Naan" in r2["reply"]
    # 1*320 + 4*75 = 620; + 5% GST (31) = 651.00
    assert "651.00" in r2["reply"]

    # Confirm so T-04 has an active confirmed order
    r3 = waiter_service.chat("confirm order", thread_id="t-typo2")
    assert "Order Confirmed & Sent to Kitchen" in r3["reply"]

    # 3. Natural wait-time / ETA phrasing must route to status_agent, not menu_agent
    r4 = waiter_service.chat("what time it will take to give the items", thread_id="t-typo2")
    assert r4["agent"] == "status_agent"
    assert "Kitchen ETA" in r4["reply"]
    assert "Paneer Butter Masala" in r4["reply"]

    r5 = waiter_service.chat(
        "how much time it will take to give the items to my T-04",
        thread_id="t-fresh-eta",
    )
    assert r5["agent"] == "status_agent"
    assert "T-04" in r5["reply"]
    assert "Kitchen ETA" in r5["reply"]


def test_real_session_typos_confirm_amount_discounts_and_veg(waiter_service: BaluWaiterService):
    # 1. Confirm order should NOT emit "confirm order is not on our menu"
    waiter_service.chat("3 buttter chicken and 1 tandoori prawns", thread_id="t-real", table_number="T-04")
    c = waiter_service.chat("confirm order", thread_id="t-real")
    assert c["agent"] == "order_agent"
    assert "not on our menu" not in c["reply"].lower()
    assert "Order Confirmed & Sent to Kitchen" in c["reply"]

    # 2. "what is the order statu" -> status_agent
    s = waiter_service.chat("what is the order statu", thread_id="t-real")
    assert s["agent"] == "status_agent"
    assert c["last_order_id"] in s["reply"]

    # 3. "what is the amount of these items i ahve ordered" -> status_agent with bill total
    amt = waiter_service.chat("what is the amount of these items i ahve ordered", thread_id="t-real")
    assert amt["agent"] == "status_agent"
    assert "1638.00" in amt["reply"]

    # 4. "are there any discounts todat" -> menu_agent policy response (not 17 dishes)
    disc = waiter_service.chat("are there any discounts todat", thread_id="t-real")
    assert disc["agent"] == "menu_agent"
    assert "Discounts" in disc["reply"]

    # 5. "what items are there for the beg" -> menu_agent Veg items only
    beg = waiter_service.chat("what items are there for the beg", thread_id="t-real")
    assert beg["agent"] == "menu_agent"
    assert "Paneer Tikka" in beg["reply"]
    assert "Butter Chicken" not in beg["reply"]

    # 6. Waiting time / serve time question -> status_agent with Customer Waiting Time
    wt = waiter_service.chat("how much time it was taking to serve the order", thread_id="t-real")
    assert wt["agent"] == "status_agent"
    assert "Customer Waiting Time" in wt["reply"]


def test_confirm_typo_out_of_stock_query_category_swap_and_qty(waiter_service: BaluWaiterService):
    from balu_ai.tools.menu_tools import update_menu_item

    update_menu_item("DISH-17", {"is_available": False})  # Mark Mango Lassi out of stock

    # 1. "what are the items that are out of stock" -> only lists out-of-stock dishes
    oos = waiter_service.chat("what are the items that are out of stock", thread_id="t-ux-1")
    assert oos["agent"] == "menu_agent"
    assert "out of stock" in oos["reply"].lower()
    assert "Mango Lassi" in oos["reply"]
    assert "Mutton Rogan Josh" in oos["reply"]
    assert "Paneer Tikka" not in oos["reply"]

    # 2. Sold-out Mango Lassi suggests same-category Beverage (Fresh Lime Soda), not curry
    lassi = waiter_service.chat("1 mango lassi", thread_id="t-ux-2", table_number="T-04")
    assert lassi["agent"] == "order_agent"
    assert "sold out" in lassi["reply"].lower()
    assert "Fresh Lime Soda" in lassi["reply"]
    assert "Chettinad Chicken Curry" not in lassi["reply"]

    # 3. Repeating "1 chicken dum biriyani" keeps 1x (does not double); "add 1 ..." increments to 2x
    b1 = waiter_service.chat("1 chicken dum biriyani", thread_id="t-ux-2", table_number="T-04")
    assert "1x **Bob Special Chicken Dum Biryani**" in b1["reply"]
    b2 = waiter_service.chat("1 chicken dum biriyani", thread_id="t-ux-2", table_number="T-04")
    assert "1x **Bob Special Chicken Dum Biryani**" in b2["reply"]
    b3 = waiter_service.chat("add 1 chicken dum biriyani", thread_id="t-ux-2", table_number="T-04")
    assert "2x **Bob Special Chicken Dum Biryani**" in b3["reply"]

    # 4. Typo "confirom order" routes to order_agent and confirms the order
    conf = waiter_service.chat("confirom order", thread_id="t-ux-2", table_number="T-04")
    assert conf["agent"] == "order_agent"
    assert "Order Confirmed & Sent to Kitchen" in conf["reply"]
