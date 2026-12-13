"""Menu, dietary, allergen, prep-time, and restaurant policy tools."""

from __future__ import annotations

import difflib
import json
import sqlite3
from typing import Any

from langchain_core.tools import tool

from balu_ai.database import get_connection, init_db, row_to_dict

SPICE_RANK = {
    "none": 0,
    "mild": 1,
    "medium": 2,
    "spicy": 3,
    "extra spicy": 4,
}


def find_dish_in_db(conn: sqlite3.Connection, dish_name_or_id: str) -> dict[str, Any] | None:
    """Resolve a dish by exact ID, exact name, or best substring match."""
    needle = dish_name_or_id.strip()
    if not needle:
        return None

    row = conn.execute(
        "SELECT * FROM menu_items WHERE LOWER(id) = LOWER(?) OR LOWER(name) = LOWER(?)",
        (needle, needle),
    ).fetchone()
    if row:
        return dict(row)

    rows = conn.execute(
        "SELECT * FROM menu_items WHERE LOWER(name) LIKE LOWER(?) ORDER BY is_available DESC, LENGTH(name) ASC",
        (f"%{needle}%",),
    ).fetchall()
    if rows:
        return dict(rows[0])

    # Token overlap + fuzzy fallback for slight phrasing or spelling variations
    tokens = [t for t in needle.lower().split() if len(t) > 2]
    all_rows = conn.execute("SELECT * FROM menu_items").fetchall()
    if tokens:
        scored: list[tuple[float, dict[str, Any]]] = []
        for r in all_rows:
            name_words = r["name"].lower().split()
            score = 0.0
            for tok in tokens:
                if tok in r["name"].lower():
                    score += 1.0
                else:
                    best_ratio = max((difflib.SequenceMatcher(None, tok, nw).ratio() for nw in name_words), default=0.0)
                    if best_ratio >= 0.72:
                        score += best_ratio
            if score >= 0.9:
                scored.append((score, dict(r)))
        if scored:
            scored.sort(key=lambda pair: (-pair[0], -pair[1]["is_available"], len(pair[1]["name"])))
            return scored[0][1]

    # Full-string close match fallback
    names = [r["name"] for r in all_rows]
    close = difflib.get_close_matches(needle, names, n=1, cutoff=0.6)
    if close:
        for r in all_rows:
            if r["name"] == close[0]:
                return dict(r)
    return None


@tool
def search_menu(
    query: str = "",
    category: str = "",
    dietary: str = "",
    max_spice: str = "",
    exclude_allergen: str = "",
    only_available: bool = True,
    only_specials: bool = False,
) -> str:
    """Search Bob Restaurant's live menu by keyword, category, Veg/Non-Veg/Vegan, max spice level, allergens to exclude, availability, or today's specials."""
    init_db(seed=True)
    with get_connection() as conn:
        sql = "SELECT * FROM menu_items WHERE 1=1"
        params: list[Any] = []

        if only_available:
            sql += " AND is_available = 1"
        if only_specials:
            sql += " AND is_todays_special = 1"
        if category.strip():
            sql += " AND LOWER(category) LIKE LOWER(?)"
            params.append(f"%{category.strip()}%")
        if dietary.strip():
            d = dietary.strip().lower()
            if d in ("veg", "vegetarian"):
                sql += " AND dietary IN ('Veg', 'Vegan')"
            elif d in ("non-veg", "nonveg", "non veg"):
                sql += " AND dietary = 'Non-Veg'"
            elif d == "vegan":
                sql += " AND dietary = 'Vegan'"
        if query.strip():
            q = f"%{query.strip()}%"
            sql += " AND (LOWER(name) LIKE LOWER(?) OR LOWER(description) LIKE LOWER(?) OR LOWER(category) LIKE LOWER(?))"
            params.extend([q, q, q])

        rows = [dict(r) for r in conn.execute(sql + " ORDER BY category, id", params).fetchall()]

    if max_spice.strip():
        max_rank = SPICE_RANK.get(max_spice.strip().lower())
        if max_rank is not None:
            rows = [r for r in rows if SPICE_RANK.get(r["spice_level"].lower(), 2) <= max_rank]

    if exclude_allergen.strip():
        excluded = [a.strip().lower() for a in exclude_allergen.split(",") if a.strip()]
        filtered = []
        for r in rows:
            dish_allergens = [a.strip().lower() for a in r["allergens"].split(",") if a.strip() and a.strip().lower() != "none"]
            if not any(ex in da or da in ex for ex in excluded for da in dish_allergens):
                filtered.append(r)
        rows = filtered

    formatted = [
        {
            "id": r["id"],
            "name": r["name"],
            "category": r["category"],
            "dietary": r["dietary"],
            "spice_level": r["spice_level"],
            "allergens": r["allergens"],
            "prep_time_mins": r["prep_time_mins"],
            "price_inr": r["price"],
            "is_available": bool(r["is_available"]),
            "is_todays_special": bool(r["is_todays_special"]),
            "customizable_spice": bool(r["customizable_spice"]),
            "description": r["description"],
        }
        for r in rows
    ]
    return json.dumps({"count": len(formatted), "dishes": formatted}, ensure_ascii=False)


@tool
def get_dish_details(dish_name_or_id: str) -> str:
    """Get full details for a specific dish: availability, Veg/Non-Veg status, spice level, allergens, prep time, price, and description."""
    init_db(seed=True)
    with get_connection() as conn:
        dish = find_dish_in_db(conn, dish_name_or_id)
        if not dish:
            all_names = [r["name"] for r in conn.execute("SELECT name FROM menu_items ORDER BY id").fetchall()]
            return json.dumps(
                {"found": False, "message": f"No dish matching '{dish_name_or_id}' found.", "available_dishes": all_names},
                ensure_ascii=False,
            )

        return json.dumps(
            {
                "found": True,
                "dish": {
                    "id": dish["id"],
                    "name": dish["name"],
                    "category": dish["category"],
                    "station": dish["station"],
                    "dietary": dish["dietary"],
                    "spice_level": dish["spice_level"],
                    "allergens": dish["allergens"],
                    "prep_time_mins": dish["prep_time_mins"],
                    "price_inr": dish["price"],
                    "is_available": bool(dish["is_available"]),
                    "is_todays_special": bool(dish["is_todays_special"]),
                    "customizable_spice": bool(dish["customizable_spice"]),
                    "description": dish["description"],
                },
            },
            ensure_ascii=False,
        )


@tool
def get_restaurant_policies(topic: str = "") -> str:
    """Retrieve Bob Restaurant policies on billing/GST, takeaway packaging, allergens, spice customization, cancellation, or dining hours."""
    init_db(seed=True)
    with get_connection() as conn:
        if topic.strip():
            rows = conn.execute(
                "SELECT * FROM restaurant_policies WHERE LOWER(topic) LIKE LOWER(?) OR LOWER(title) LIKE LOWER(?) OR LOWER(details) LIKE LOWER(?)",
                (f"%{topic.strip()}%", f"%{topic.strip()}%", f"%{topic.strip()}%"),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM restaurant_policies").fetchall()

        if not rows:
            rows = conn.execute("SELECT * FROM restaurant_policies").fetchall()

        policies = [row_to_dict(r) for r in rows]
        return json.dumps({"policies": policies}, ensure_ascii=False)


def update_menu_item(dish_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    """Update a menu item's availability, pricing, prep time, or metadata in real time."""
    init_db(seed=True)
    clean_updates: dict[str, Any] = {}

    str_fields = ("name", "category", "station", "dietary", "spice_level", "allergens", "description")
    for field in str_fields:
        if field in updates and updates[field] is not None:
            val = str(updates[field]).strip()
            if field in ("name", "category", "station", "dietary", "spice_level") and not val:
                return {"ok": False, "status_code": 400, "error": f"Field '{field}' cannot be empty."}
            clean_updates[field] = val or ("None" if field == "allergens" else "")

    if "price" in updates and updates["price"] is not None:
        price = float(updates["price"])
        if price < 0:
            return {"ok": False, "status_code": 400, "error": "Price cannot be negative."}
        clean_updates["price"] = round(price, 2)

    if "prep_time_mins" in updates and updates["prep_time_mins"] is not None:
        prep = int(updates["prep_time_mins"])
        if prep < 1:
            return {"ok": False, "status_code": 400, "error": "Prep time must be at least 1 minute."}
        clean_updates["prep_time_mins"] = prep

    for bool_field in ("is_available", "is_todays_special", "customizable_spice"):
        if bool_field in updates and updates[bool_field] is not None:
            clean_updates[bool_field] = 1 if bool(updates[bool_field]) else 0

    if not clean_updates:
        return {"ok": False, "status_code": 400, "error": "No valid fields provided to update."}

    with get_connection() as conn:
        existing = conn.execute(
            "SELECT * FROM menu_items WHERE LOWER(id) = LOWER(?)",
            (dish_id.strip(),),
        ).fetchone()
        if not existing:
            return {"ok": False, "status_code": 404, "error": f"Menu item '{dish_id}' not found."}

        assignments = ", ".join(f"{col} = ?" for col in clean_updates)
        values = [*clean_updates.values(), existing["id"]]
        conn.execute(f"UPDATE menu_items SET {assignments} WHERE id = ?", values)
        updated = conn.execute("SELECT * FROM menu_items WHERE id = ?", (existing["id"],)).fetchone()
        return {"ok": True, "item": dict(updated)}


def create_menu_item(payload: dict[str, Any]) -> dict[str, Any]:
    """Create a new dish in the live menu_items table."""
    init_db(seed=True)
    name = str(payload.get("name", "")).strip()
    category = str(payload.get("category", "")).strip()
    station = str(payload.get("station", "")).strip()
    dietary = str(payload.get("dietary", "")).strip()
    spice_level = str(payload.get("spice_level", "")).strip()
    if not all([name, category, station, dietary, spice_level]):
        return {
            "ok": False,
            "status_code": 400,
            "error": "Fields 'name', 'category', 'station', 'dietary', and 'spice_level' are required.",
        }

    price = round(float(payload.get("price", 0)), 2)
    prep_time_mins = int(payload.get("prep_time_mins", 10))
    if price < 0:
        return {"ok": False, "status_code": 400, "error": "Price cannot be negative."}
    if prep_time_mins < 1:
        return {"ok": False, "status_code": 400, "error": "Prep time must be at least 1 minute."}

    allergens = str(payload.get("allergens", "None")).strip() or "None"
    description = str(payload.get("description", "")).strip() or f"Freshly prepared {name}."
    is_available = 1 if bool(payload.get("is_available", True)) else 0
    is_todays_special = 1 if bool(payload.get("is_todays_special", False)) else 0
    customizable_spice = 1 if bool(payload.get("customizable_spice", True)) else 0

    with get_connection() as conn:
        dup = conn.execute("SELECT id FROM menu_items WHERE LOWER(name) = LOWER(?)", (name,)).fetchone()
        if dup:
            return {"ok": False, "status_code": 400, "error": f"A dish named '{name}' already exists ({dup['id']})."}

        rows = conn.execute("SELECT id FROM menu_items").fetchall()
        max_num = 0
        for r in rows:
            parts = str(r["id"]).split("-")
            if len(parts) == 2 and parts[1].isdigit():
                max_num = max(max_num, int(parts[1]))
        dish_id = str(payload.get("id", "")).strip().upper() or f"DISH-{max_num + 1:02d}"

        conn.execute(
            """
            INSERT INTO menu_items (
                id, name, category, station, dietary, spice_level, allergens,
                prep_time_mins, price, is_available, is_todays_special, customizable_spice, description
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dish_id,
                name,
                category,
                station,
                dietary,
                spice_level,
                allergens,
                prep_time_mins,
                price,
                is_available,
                is_todays_special,
                customizable_spice,
                description,
            ),
        )
        created = conn.execute("SELECT * FROM menu_items WHERE id = ?", (dish_id,)).fetchone()
        return {"ok": True, "item": dict(created)}
