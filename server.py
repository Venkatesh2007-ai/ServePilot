"""FastAPI server for ServePilot — Bob Restaurant AI Waiter & Live Kitchen Display System."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from balu_ai.database import get_connection, init_db
from balu_ai.graph import BaluWaiterService
from balu_ai.llm import get_active_provider
from balu_ai.security import sign_table_token, verify_table_token
from balu_ai.tools.menu_tools import create_menu_item, update_menu_item
from balu_ai.tools.order_tools import normalize_table_number
from balu_ai.tools.status_tools import _build_order_payload, advance_order_status

STATIC_DIR = Path(__file__).resolve().parent / "static"

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    init_db(seed=True)
    get_waiter_service()
    yield


app = FastAPI(
    title="ServePilot — Bob Restaurant AI Waiter",
    description="Multi-agent LangGraph table-side assistant & live Kitchen Order Ticket (KOT) server.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_waiter_service: BaluWaiterService | None = None


def get_waiter_service() -> BaluWaiterService:
    global _waiter_service
    if _waiter_service is None:
        _waiter_service = BaluWaiterService()
    return _waiter_service


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    thread_id: str = Field(default="table-session-1")
    table_number: str = Field(default="")
    table_token: str = Field(default="")
    order_type: str = Field(default="")
    guest_name: str = Field(default="Guest")


class StatusUpdateRequest(BaseModel):
    new_status: str | None = Field(default=None)


class MenuItemUpdateRequest(BaseModel):
    name: str | None = None
    category: str | None = None
    station: str | None = None
    dietary: str | None = None
    spice_level: str | None = None
    allergens: str | None = None
    prep_time_mins: int | None = Field(default=None, ge=1)
    price: float | None = Field(default=None, ge=0)
    is_available: bool | None = None
    is_todays_special: bool | None = None
    customizable_spice: bool | None = None
    description: str | None = None


class MenuItemCreateRequest(BaseModel):
    name: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    station: str = Field(..., min_length=1)
    dietary: str = Field(..., min_length=1)
    spice_level: str = Field(..., min_length=1)
    allergens: str = Field(default="None")
    prep_time_mins: int = Field(default=10, ge=1)
    price: float = Field(..., ge=0)
    is_available: bool = Field(default=True)
    is_todays_special: bool = Field(default=False)
    customizable_spice: bool = Field(default=True)
    description: str = Field(default="")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI index.html not found")
    return FileResponse(str(index_path))


@app.get("/kitchen", include_in_schema=False)
def serve_kitchen() -> FileResponse:
    kitchen_path = STATIC_DIR / "kitchen.html"
    if not kitchen_path.exists():
        raise HTTPException(status_code=404, detail="Kitchen UI kitchen.html not found")
    return FileResponse(str(kitchen_path))


@app.get("/workflow", include_in_schema=False)
def serve_workflow() -> FileResponse:
    workflow_path = STATIC_DIR / "workflow.html"
    if not workflow_path.exists():
        raise HTTPException(status_code=404, detail="Workflow UI workflow.html not found")
    return FileResponse(str(workflow_path))


@app.get("/api/workflow")
def workflow_endpoint() -> dict[str, Any]:
    return get_waiter_service().get_workflow_snapshot()


@app.get("/api/health")
def health() -> dict[str, Any]:
    init_db(seed=True)
    return {"status": "ok", "llm_provider": get_active_provider()}


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest) -> dict[str, Any]:
    service = get_waiter_service()
    try:
        return service.chat(
            message=req.message,
            thread_id=req.thread_id,
            table_number=req.table_number,
            table_token=req.table_token,
            order_type=req.order_type,
            guest_name=req.guest_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/tables/verify")
def verify_table_endpoint(table: str, sig: str) -> dict[str, Any]:
    tnum = normalize_table_number(table)
    if not verify_table_token(tnum, sig):
        raise HTTPException(status_code=403, detail="Invalid or tampered table QR signature.")
    return {"valid": True, "table_number": tnum}


@app.get("/api/tables/links")
def table_links_endpoint() -> dict[str, Any]:
    links = []
    for i in range(1, 11):
        tnum = f"T-{i:02d}"
        sig = sign_table_token(tnum)
        links.append({"table_number": tnum, "sig": sig, "path": f"/?table={tnum}&sig={sig}"})
    return {"tables": links}


@app.get("/api/tables/status")
def table_status_endpoint() -> dict[str, Any]:
    init_db(seed=True)
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT order_id, table_number, status, guest_name, total_amount, created_at
            FROM orders
            WHERE order_type = 'Dine-In' AND status IN ('CONFIRMED', 'PREPARING', 'READY')
            ORDER BY created_at DESC
            """
        ).fetchall()

    by_table: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        tnum = normalize_table_number(r["table_number"] or "")
        if not tnum:
            continue
        by_table.setdefault(tnum, []).append(
            {
                "order_id": r["order_id"],
                "status": r["status"],
                "guest_name": r["guest_name"],
                "total_amount": float(r["total_amount"]),
            }
        )

    tables = []
    occupied_count = 0
    for i in range(1, 11):
        tnum = f"T-{i:02d}"
        active = by_table.get(tnum, [])
        occupied = len(active) > 0
        if occupied:
            occupied_count += 1
        tables.append(
            {
                "table_number": tnum,
                "occupied": occupied,
                "status": "OCCUPIED" if occupied else "AVAILABLE",
                "active_orders": active,
            }
        )

    return {
        "total_tables": 10,
        "occupied_count": occupied_count,
        "available_count": 10 - occupied_count,
        "tables": tables,
    }


@app.get("/api/menu")
def menu_endpoint() -> dict[str, Any]:
    init_db(seed=True)
    with get_connection() as conn:
        items = [dict(r) for r in conn.execute("SELECT * FROM menu_items ORDER BY category, id").fetchall()]
        policies = [dict(r) for r in conn.execute("SELECT * FROM restaurant_policies").fetchall()]
    return {"items": items, "policies": policies}


@app.patch("/api/menu/{dish_id}")
def update_menu_item_endpoint(dish_id: str, req: MenuItemUpdateRequest) -> dict[str, Any]:
    updates = req.model_dump(exclude_unset=True)
    result = update_menu_item(dish_id=dish_id, updates=updates)
    if not result.get("ok"):
        raise HTTPException(status_code=result.get("status_code", 400), detail=result.get("error", "Unable to update menu item"))
    return result


@app.post("/api/menu")
def create_menu_item_endpoint(req: MenuItemCreateRequest) -> dict[str, Any]:
    result = create_menu_item(req.model_dump())
    if not result.get("ok"):
        raise HTTPException(status_code=result.get("status_code", 400), detail=result.get("error", "Unable to create menu item"))
    return result


@app.get("/api/orders")
def orders_endpoint(table_number: str = "", order_id: str = "") -> dict[str, Any]:
    init_db(seed=True)
    with get_connection() as conn:
        sql = "SELECT * FROM orders WHERE 1=1"
        params: list[Any] = []
        if order_id.strip():
            sql += " AND UPPER(order_id) = ?"
            params.append(order_id.strip().upper())
        elif table_number.strip():
            sql += " AND UPPER(table_number) = ?"
            params.append(table_number.strip().upper())
        rows = conn.execute(sql + " ORDER BY created_at DESC", params).fetchall()
        orders = [_build_order_payload(conn, r) for r in rows]
    return {"orders": orders}


@app.post("/api/orders/{order_id}/status")
def update_order_status_endpoint(order_id: str, req: StatusUpdateRequest) -> dict[str, Any]:
    result = advance_order_status(order_id=order_id, new_status=req.new_status)
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error", "Unable to update order status"))
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
