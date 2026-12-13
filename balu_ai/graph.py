"""LangGraph Multi-Agent System for ServePilot — Bob Restaurant AI Waiter."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import operator
import time
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from balu_ai.database import init_db
from balu_ai.llm import get_active_provider, get_chat_model
from balu_ai.security import verify_table_token
from balu_ai.tools.order_tools import normalize_table_number
from balu_ai.offline_agent import (
    extract_context_hints,
    latest_human_text,
    offline_menu_agent_step,
    offline_order_agent_step,
    offline_status_agent_step,
    route_intent,
    trailing_tool_messages,
)
from balu_ai.tools import MENU_TOOLS, ORDER_TOOLS, STATUS_TOOLS

SUPERVISOR_PROMPT = """You are the Supervisor Router for ServePilot (Bob Restaurant AI Waiter).
Choose exactly ONE specialist agent to handle the guest's latest message:
- menu_agent: questions about available dishes, Veg/Vegan/Non-Veg options, spice levels, allergens, prep times, today's specials, dish prices, or restaurant policies (GST, packaging, hours).
- order_agent: placing or building an order, adding/removing dishes, calculating an itemized bill preview, confirming & sending an order to the kitchen, or cancelling a CONFIRMED order.
- status_agent: checking live order status, kitchen progress, ETA, active orders, or reviewing ordered items & bill details of an existing order.

Reply with ONLY one token: menu_agent, order_agent, or status_agent."""

MENU_AGENT_PROMPT = """You are the Menu & Policy Specialist Agent at Bob Restaurant.
Always use your tools (`search_menu`, `get_dish_details`, `get_restaurant_policies`) to answer with live database facts—never guess prices, allergens, spice levels, prep times, or availability.
Clearly mention Veg/Vegan/Non-Veg status, spice level, allergens, prep time (~mins), and price in ₹ (INR). If a dish is sold out today, state it clearly and suggest available alternatives."""

ORDER_AGENT_PROMPT = """You are the Order Taking & Kitchen Dispatch Specialist Agent at Bob Restaurant.
Your job is to take accurate Dine-In or Takeaway orders, verify availability and dietary/spice customizations, calculate accurate itemized bills (subtotal + 5% GST + ₹20 packaging fee for Takeaway), and send confirmed orders directly to the kitchen via `place_kitchen_order`.
Rules:
1. Always run `calculate_bill_preview` first when building or reviewing an order, unless the guest explicitly confirmed AND you already have all required details (for Dine-In, a table_number such as T-04 is required).
2. Never invent prices or pretend an order was sent to the kitchen—only report an Order ID and Kitchen Order Tickets (KOT) after `place_kitchen_order` returns ok=true.
3. If a requested dish is sold out (`unavailable_today`), inform the guest and suggest available alternatives from `search_menu`."""

STATUS_AGENT_PROMPT = """You are the Order Status & Ordered Details Specialist Agent at Bob Restaurant.
Always use `get_order_status` or `list_active_orders` to fetch live status (`CONFIRMED`, `PREPARING`, `READY`, `SERVED`, `CANCELLED`), customer waiting time (`waiting_time_summary`, `elapsed_wait_mins`, `total_serve_time_mins`), station-by-station Kitchen Ticket progress, remaining ETA, full ordered item details (quantities, spice preference, special instructions), and itemized bill summary."""


class WaiterState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    table_number: str
    table_locked: bool
    security_notice: str
    order_type: str
    guest_name: str
    active_agent: str
    draft_items: list[dict[str, Any]]
    last_order_id: str
    tool_events: list[dict[str, Any]]


def _collect_tool_events(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for tm in trailing_tool_messages(messages):
        try:
            parsed = json.loads(str(tm.content))
        except Exception:
            parsed = {"raw": str(tm.content)}
        events.append({"tool": tm.name, "output": parsed})
    return events


def supervisor_node(state: WaiterState) -> dict[str, Any]:
    """Route the guest query to Menu Agent, Order Agent, or Status Agent while preserving & locking table context."""
    user_text = latest_human_text(state["messages"])
    hints = extract_context_hints(user_text)

    updates: dict[str, Any] = {"tool_events": [], "security_notice": ""}
    is_locked = bool(state.get("table_locked")) and bool(state.get("table_number"))

    if is_locked:
        locked_t = state["table_number"]
        if hints.get("table_number") and hints["table_number"] != locked_t:
            updates["security_notice"] = (
                f"Table {locked_t} is locked for this session. For security, you cannot switch to {hints['table_number']}."
            )
    else:
        if hints.get("table_number"):
            updates["table_number"] = hints["table_number"]
            updates["table_locked"] = True
        if hints.get("order_type"):
            updates["order_type"] = hints["order_type"]

    if hints.get("order_id"):
        updates["last_order_id"] = hints["order_id"]

    llm = get_chat_model(temperature=0.0)
    if llm is not None:
        context_summary = (
            f"Context -> order_type={updates.get('order_type', state.get('order_type', 'Dine-In'))}, "
            f"table_number={updates.get('table_number', state.get('table_number', ''))}, "
            f"last_order_id={updates.get('last_order_id', state.get('last_order_id', ''))}, "
            f"draft_items_count={len(state.get('draft_items') or [])}."
        )
        try:
            resp = llm.invoke(
                [
                    SystemMessage(content=SUPERVISOR_PROMPT),
                    HumanMessage(content=f"{context_summary}\nGuest message: {user_text}"),
                ]
            )
            choice = str(resp.content).strip().lower()
            if "status_agent" in choice:
                target = "status_agent"
            elif "order_agent" in choice:
                target = "order_agent"
            elif "menu_agent" in choice:
                target = "menu_agent"
            else:
                target = route_intent(user_text, state)
        except Exception:
            target = route_intent(user_text, state)
    else:
        target = route_intent(user_text, state)

    updates["active_agent"] = target
    return updates


def _route_from_supervisor(state: WaiterState) -> Literal["menu_agent", "order_agent", "status_agent"]:
    agent = state.get("active_agent", "menu_agent")
    if agent in ("menu_agent", "order_agent", "status_agent"):
        return agent  # type: ignore[return-value]
    return "menu_agent"


def menu_agent_node(state: WaiterState) -> dict[str, Any]:
    """Handle menu browsing, dietary/allergen filters, spice levels, prep times, and restaurant policies."""
    llm = get_chat_model(temperature=0.1)
    tool_events = _collect_tool_events(state["messages"])

    if llm is None:
        ai_msg = offline_menu_agent_step(state["messages"])
        return {"messages": [ai_msg], "active_agent": "menu_agent", "tool_events": tool_events}

    bound = llm.bind_tools(MENU_TOOLS)
    ai_msg = bound.invoke([SystemMessage(content=MENU_AGENT_PROMPT)] + state["messages"])
    return {"messages": [ai_msg], "active_agent": "menu_agent", "tool_events": tool_events}


def order_agent_node(state: WaiterState) -> dict[str, Any]:
    """Handle order taking, itemized bill preview, kitchen KOT dispatch, and cancellations."""
    llm = get_chat_model(temperature=0.1)
    tool_events = _collect_tool_events(state["messages"])

    if llm is None:
        ai_msg, extra_updates = offline_order_agent_step(state["messages"], state)
        return {
            "messages": [ai_msg],
            "active_agent": "order_agent",
            "tool_events": tool_events,
            **extra_updates,
        }

    # Sync state if live LLM placed an order via tool_calls
    extra_updates: dict[str, Any] = {}
    for ev in tool_events:
        if ev["tool"] == "place_kitchen_order" and ev["output"].get("ok"):
            extra_updates["last_order_id"] = ev["output"]["order_id"]
            extra_updates["draft_items"] = []

    context_msg = (
        f"{ORDER_AGENT_PROMPT}\n"
        f"Current Session Context: order_type={state.get('order_type', 'Dine-In')}, "
        f"table_number={state.get('table_number') or 'NOT PROVIDED'}, "
        f"guest_name={state.get('guest_name') or 'Guest'}, "
        f"last_order_id={state.get('last_order_id') or 'None'}."
    )
    bound = llm.bind_tools(ORDER_TOOLS)
    ai_msg = bound.invoke([SystemMessage(content=context_msg)] + state["messages"])
    return {
        "messages": [ai_msg],
        "active_agent": "order_agent",
        "tool_events": tool_events,
        **extra_updates,
    }


def status_agent_node(state: WaiterState) -> dict[str, Any]:
    """Handle live order status, kitchen progress, ETA, and ordered item details."""
    llm = get_chat_model(temperature=0.1)
    tool_events = _collect_tool_events(state["messages"])

    if llm is None:
        ai_msg, extra_updates = offline_status_agent_step(state["messages"], state)
        return {
            "messages": [ai_msg],
            "active_agent": "status_agent",
            "tool_events": tool_events,
            **extra_updates,
        }

    extra_updates: dict[str, Any] = {}
    for ev in tool_events:
        if ev["tool"] == "get_order_status" and ev["output"].get("found"):
            orders = ev["output"].get("orders") or []
            if orders:
                extra_updates["last_order_id"] = orders[0]["order_id"]

    context_msg = (
        f"{STATUS_AGENT_PROMPT}\n"
        f"Current Session Context: table_number={state.get('table_number') or 'None'}, "
        f"last_order_id={state.get('last_order_id') or 'None'}."
    )
    bound = llm.bind_tools(STATUS_TOOLS)
    ai_msg = bound.invoke([SystemMessage(content=context_msg)] + state["messages"])
    return {
        "messages": [ai_msg],
        "active_agent": "status_agent",
        "tool_events": tool_events,
        **extra_updates,
    }


def _needs_tools(state: WaiterState) -> Literal["tools", "__end__"]:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    return "__end__"


def build_waiter_graph(checkpointer: Any | None = None):
    """Build and compile the ServePilot (Bob Restaurant AI Waiter) LangGraph multi-agent workflow."""
    init_db(seed=True)
    builder = StateGraph(WaiterState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("menu_agent", menu_agent_node)
    builder.add_node("menu_tools", ToolNode(MENU_TOOLS))
    builder.add_node("order_agent", order_agent_node)
    builder.add_node("order_tools", ToolNode(ORDER_TOOLS))
    builder.add_node("status_agent", status_agent_node)
    builder.add_node("status_tools", ToolNode(STATUS_TOOLS))

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        _route_from_supervisor,
        {
            "menu_agent": "menu_agent",
            "order_agent": "order_agent",
            "status_agent": "status_agent",
        },
    )

    builder.add_conditional_edges("menu_agent", _needs_tools, {"tools": "menu_tools", "__end__": END})
    builder.add_edge("menu_tools", "menu_agent")

    builder.add_conditional_edges("order_agent", _needs_tools, {"tools": "order_tools", "__end__": END})
    builder.add_edge("order_tools", "order_agent")

    builder.add_conditional_edges("status_agent", _needs_tools, {"tools": "status_tools", "__end__": END})
    builder.add_edge("status_tools", "status_agent")

    return builder.compile(checkpointer=checkpointer or MemorySaver())


class BaluWaiterService:
    """High-level conversational facade over the compiled LangGraph waiter system."""

    def __init__(self, checkpointer: Any | None = None) -> None:
        init_db(seed=True)
        self.checkpointer = checkpointer or MemorySaver()
        self.graph = build_waiter_graph(checkpointer=self.checkpointer)
        self.recent_traces: deque[dict[str, Any]] = deque(maxlen=30)

    def chat(
        self,
        message: str,
        thread_id: str = "default-guest",
        table_number: str = "",
        order_type: str = "",
        guest_name: str = "Guest",
        table_token: str = "",
    ) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        existing = snapshot.values if snapshot and snapshot.values else {}

        requested_table = normalize_table_number(table_number) if table_number else ""
        if table_token and not verify_table_token(requested_table, table_token):
            raise ValueError("Invalid or tampered table QR token.")

        api_notice = ""
        if existing.get("table_locked") and existing.get("table_number"):
            effective_table = existing["table_number"]
            effective_locked = True
            effective_order_type = existing.get("order_type", "Dine-In")
            if requested_table and requested_table != effective_table:
                api_notice = (
                    f"Table {effective_table} is locked for this session. "
                    f"For security, you cannot switch to {requested_table}."
                )
        else:
            effective_table = requested_table or existing.get("table_number", "")
            effective_locked = bool(effective_table)
            effective_order_type = order_type or existing.get("order_type", "Dine-In")

        input_state: dict[str, Any] = {
            "messages": [HumanMessage(content=message)],
            "table_number": effective_table,
            "table_locked": effective_locked,
            "security_notice": "",
            "order_type": effective_order_type,
            "guest_name": guest_name or existing.get("guest_name", "Guest"),
            "active_agent": existing.get("active_agent", "supervisor"),
            "draft_items": existing.get("draft_items", []),
            "last_order_id": existing.get("last_order_id", ""),
            "tool_events": [],
        }

        t0 = time.perf_counter()
        result = self.graph.invoke(input_state, config=config)
        duration_ms = round((time.perf_counter() - t0) * 1000, 1)
        reply = ""
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                reply = str(msg.content)
                break

        notice = api_notice or result.get("security_notice", "")
        if notice:
            reply = f"Security Notice: {notice}\n\n{reply}"

        active_agent = result.get("active_agent", "menu_agent")
        tool_events = result.get("tool_events", [])
        self.recent_traces.appendleft(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "thread_id": thread_id,
                "table_number": result.get("table_number", "") or "N/A",
                "order_type": result.get("order_type", "Dine-In"),
                "user_message": message[:160],
                "active_agent": active_agent,
                "tools_executed": [ev.get("tool", "") for ev in tool_events if ev.get("tool")],
                "last_order_id": result.get("last_order_id", ""),
                "duration_ms": duration_ms,
            }
        )

        return {
            "reply": reply,
            "agent": active_agent,
            "table_number": result.get("table_number", ""),
            "table_locked": bool(result.get("table_locked", False)),
            "security_notice": notice,
            "order_type": result.get("order_type", "Dine-In"),
            "draft_items": result.get("draft_items", []),
            "last_order_id": result.get("last_order_id", ""),
            "tool_events": tool_events,
            "llm_provider": get_active_provider(),
        }

    def get_workflow_snapshot(self) -> dict[str, Any]:
        """Return the LangGraph topology and recent live agent execution traces."""
        return {
            "llm_provider": get_active_provider(),
            "nodes": [
                {"id": "supervisor", "label": "Supervisor Router", "role": "Intent routing, typo handling & table lock"},
                {"id": "menu_agent", "label": "Menu & Policy Agent", "role": "Dishes, dietary/allergens, out-of-stock & policies"},
                {"id": "order_agent", "label": "Order & Kitchen Agent", "role": "Bill preview, sold-out swaps, KOT dispatch & cancel"},
                {"id": "status_agent", "label": "Order Status Agent", "role": "Live KOT progress, waiting time & ETA"},
            ],
            "tools": {
                "menu_agent": ["search_menu", "get_dish_details", "get_restaurant_policies"],
                "order_agent": ["calculate_bill_preview", "place_kitchen_order", "cancel_order"],
                "status_agent": ["get_order_status", "list_active_orders"],
            },
            "recent_traces": list(self.recent_traces),
        }
