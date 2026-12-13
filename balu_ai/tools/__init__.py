"""Specialized LangChain tools for Menu, Ordering/Kitchen, and Order Status agents."""

from balu_ai.tools.menu_tools import get_dish_details, get_restaurant_policies, search_menu
from balu_ai.tools.order_tools import (
    calculate_bill_preview,
    cancel_order,
    place_kitchen_order,
)
from balu_ai.tools.status_tools import (
    advance_order_status,
    get_order_status,
    list_active_orders,
)

MENU_TOOLS = [search_menu, get_dish_details, get_restaurant_policies]
ORDER_TOOLS = [calculate_bill_preview, place_kitchen_order, cancel_order, search_menu, get_dish_details]
STATUS_TOOLS = [get_order_status, list_active_orders]

__all__ = [
    "MENU_TOOLS",
    "ORDER_TOOLS",
    "STATUS_TOOLS",
    "search_menu",
    "get_dish_details",
    "get_restaurant_policies",
    "calculate_bill_preview",
    "place_kitchen_order",
    "cancel_order",
    "get_order_status",
    "list_active_orders",
    "advance_order_status",
]
