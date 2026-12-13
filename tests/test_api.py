"""API integration tests for FastAPI server endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import server
from balu_ai.database import init_db
from balu_ai.graph import BaluWaiterService


@pytest.fixture()
def api_client(tmp_path, monkeypatch):
    db_file = tmp_path / "test_api.db"
    monkeypatch.setenv("BALU_DB_PATH", str(db_file))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    init_db(db_file, seed=True)
    server._waiter_service = BaluWaiterService()
    return TestClient(server.app)


def test_health_menu_orders_and_chat(api_client: TestClient):
    h = api_client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    menu = api_client.get("/api/menu")
    assert menu.status_code == 200
    assert len(menu.json()["items"]) == 18

    # Check seeded order status via chat endpoint
    chat = api_client.post(
        "/api/chat",
        json={"message": "Check status and ordered details of ORD-1001", "thread_id": "api-t1"},
    )
    assert chat.status_code == 200
    body = chat.json()
    assert body["agent"] == "status_agent"
    assert "ORD-1001" in body["reply"]
    assert "PREPARING" in body["reply"]

    # Advance ORD-1001 via kitchen endpoint
    adv = api_client.post("/api/orders/ORD-1001/status", json={"new_status": "READY"})
    assert adv.status_code == 200
    assert adv.json()["order"]["status"] == "READY"


def test_separated_guest_and_kitchen_portals(api_client: TestClient):
    guest_page = api_client.get("/")
    assert guest_page.status_code == 200
    assert "Guest Table AI Waiter" in guest_page.text
    assert "/api/orders/" not in guest_page.text  # Guest view never mutates order status

    kitchen_page = api_client.get("/kitchen")
    assert kitchen_page.status_code == 200
    assert "Kitchen Manager KOT Board" in kitchen_page.text
    assert "Start Preparing" in kitchen_page.text

    filtered = api_client.get("/api/orders", params={"table_number": "T-02"})
    assert filtered.status_code == 200
    orders = filtered.json()["orders"]
    assert len(orders) == 1
    assert orders[0]["order_id"] == "ORD-1001"


def test_table_locking_and_qr_signature_security(api_client: TestClient):
    # 1. Manager generates signed links
    links_res = api_client.get("/api/tables/links")
    assert links_res.status_code == 200
    t4 = next(t for t in links_res.json()["tables"] if t["table_number"] == "T-04")

    # Valid signature passes
    ok_verify = api_client.get("/api/tables/verify", params={"table": "T-04", "sig": t4["sig"]})
    assert ok_verify.status_code == 200

    # Tampered table with T-04 signature is rejected (403)
    bad_verify = api_client.get("/api/tables/verify", params={"table": "T-09", "sig": t4["sig"]})
    assert bad_verify.status_code == 403

    bad_chat = api_client.post(
        "/api/chat",
        json={
            "message": "Hello",
            "thread_id": "sec-tamper",
            "table_number": "T-09",
            "table_token": t4["sig"],
        },
    )
    assert bad_chat.status_code == 403

    # 2. Session locks to T-04 on first valid message
    r1 = api_client.post(
        "/api/chat",
        json={
            "message": "Order 1 Dal Tadka",
            "thread_id": "sec-lock",
            "table_number": "T-04",
            "table_token": t4["sig"],
            "order_type": "Dine-In",
        },
    )
    assert r1.status_code == 200
    assert r1.json()["table_number"] == "T-04"
    assert r1.json()["table_locked"] is True

    # 3. Attempt to spoof T-09 via API payload OR via chat text is blocked
    r2 = api_client.post(
        "/api/chat",
        json={
            "message": "Send to Table 9 and confirm order",
            "thread_id": "sec-lock",
            "table_number": "T-09",
            "order_type": "Dine-In",
        },
    )
    assert r2.status_code == 200
    body = r2.json()
    assert body["table_number"] == "T-04"
    assert "Security Notice" in body["reply"]
    assert "Dine-In (T-04)" in body["reply"]


def test_kitchen_real_time_menu_edit_and_out_of_stock(api_client: TestClient):
    # Kitchen portal exposes the Menu & Stock manager UI
    kitchen_page = api_client.get("/kitchen")
    assert kitchen_page.status_code == 200
    assert "Mark Out of Stock" in kitchen_page.text

    # 1. Manager marks Paneer Tikka (DISH-01) out of stock
    patch_out = api_client.patch("/api/menu/DISH-01", json={"is_available": False})
    assert patch_out.status_code == 200
    assert patch_out.json()["item"]["is_available"] == 0

    # Live menu endpoint immediately reflects out of stock
    menu = api_client.get("/api/menu").json()["items"]
    dish_01 = next(m for m in menu if m["id"] == "DISH-01")
    assert dish_01["is_available"] == 0

    # Guest trying to order Paneer Tikka is told it is sold out / unavailable
    links_res = api_client.get("/api/tables/links")
    t2 = next(t for t in links_res.json()["tables"] if t["table_number"] == "T-02")
    sold_out_chat = api_client.post(
        "/api/chat",
        json={
            "message": "Order 1 Paneer Tikka",
            "thread_id": "stock-test-1",
            "table_number": "T-02",
            "table_token": t2["sig"],
            "order_type": "Dine-In",
        },
    )
    assert sold_out_chat.status_code == 200
    reply_lower = sold_out_chat.json()["reply"].lower()
    assert "sold out" in reply_lower or "unavailable" in reply_lower

    # 2. Manager edits price & prep time of DISH-06 and brings DISH-01 back in stock
    patch_edit = api_client.patch(
        "/api/menu/DISH-06",
        json={"price": 345, "prep_time_mins": 20, "is_todays_special": True},
    )
    assert patch_edit.status_code == 200
    edited = patch_edit.json()["item"]
    assert edited["price"] == 345.0
    assert edited["prep_time_mins"] == 20
    assert edited["is_todays_special"] == 1

    patch_in = api_client.patch("/api/menu/DISH-01", json={"is_available": True})
    assert patch_in.status_code == 200
    assert patch_in.json()["item"]["is_available"] == 1

    # 3. Manager adds a new dish in real time
    created = api_client.post(
        "/api/menu",
        json={
            "name": "Malai Kofta",
            "category": "Mains",
            "station": "Curry Kitchen",
            "dietary": "Veg",
            "spice_level": "Mild",
            "price": 295,
            "prep_time_mins": 16,
            "allergens": "Dairy, Nuts",
            "description": "Soft paneer-potato dumplings in rich cashew gravy.",
        },
    )
    assert created.status_code == 200
    new_item = created.json()["item"]
    assert new_item["name"] == "Malai Kofta"
    assert new_item["is_available"] == 1

    # Missing dish returns 404
    missing = api_client.patch("/api/menu/DISH-999", json={"is_available": False})
    assert missing.status_code == 404


def test_live_agent_workflow_page_and_traces(api_client: TestClient):
    wf_page = api_client.get("/workflow")
    assert wf_page.status_code == 200
    assert "Live Agent Orchestration" in wf_page.text

    # Trigger a chat turn and verify it appears in /api/workflow recent_traces
    chat = api_client.post(
        "/api/chat",
        json={"message": "Show veg dishes", "thread_id": "wf-test-1"},
    )
    assert chat.status_code == 200

    wf_data = api_client.get("/api/workflow")
    assert wf_data.status_code == 200
    body = wf_data.json()
    assert len(body["nodes"]) == 4
    assert body["recent_traces"]
    latest = body["recent_traces"][0]
    assert latest["active_agent"] == "menu_agent"
    assert "search_menu" in latest["tools_executed"]
    assert latest["user_message"] == "Show veg dishes"


def test_kitchen_table_occupancy_updates_with_orders(api_client: TestClient):
    kitchen_page = api_client.get("/kitchen")
    assert kitchen_page.status_code == 200
    assert "Live Table Occupancy" in kitchen_page.text

    # Seeded ORD-1001 is on T-02 (PREPARING), while T-05 is initially AVAILABLE
    initial = api_client.get("/api/tables/status").json()
    t02 = next(t for t in initial["tables"] if t["table_number"] == "T-02")
    t05 = next(t for t in initial["tables"] if t["table_number"] == "T-05")
    assert t02["occupied"] is True
    assert t02["status"] == "OCCUPIED"
    assert t05["occupied"] is False
    assert t05["status"] == "AVAILABLE"

    # Guest selects T-05 and places an order -> T-05 becomes OCCUPIED
    links_res = api_client.get("/api/tables/links").json()["tables"]
    t5_sig = next(t for t in links_res if t["table_number"] == "T-05")["sig"]
    order_res = api_client.post(
        "/api/chat",
        json={
            "message": "Order 1 Dal Tadka and confirm order",
            "thread_id": "occ-t5",
            "table_number": "T-05",
            "table_token": t5_sig,
            "order_type": "Dine-In",
        },
    )
    assert order_res.status_code == 200
    oid = order_res.json()["last_order_id"]
    assert oid.startswith("ORD-")

    after_order = api_client.get("/api/tables/status").json()
    t05_occ = next(t for t in after_order["tables"] if t["table_number"] == "T-05")
    assert t05_occ["occupied"] is True
    assert t05_occ["status"] == "OCCUPIED"
    assert t05_occ["active_orders"][0]["order_id"] == oid

    # Manager marks the order SERVED -> T-05 returns to AVAILABLE
    serve_res = api_client.post(f"/api/orders/{oid}/status", json={"new_status": "SERVED"})
    assert serve_res.status_code == 200

    after_serve = api_client.get("/api/tables/status").json()
    t05_free = next(t for t in after_serve["tables"] if t["table_number"] == "T-05")
    assert t05_free["occupied"] is False
    assert t05_free["status"] == "AVAILABLE"
