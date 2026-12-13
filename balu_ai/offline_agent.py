"""Offline Smart Waiter engine that produces genuine LangGraph ToolCalls and formats live ToolMessages."""

from __future__ import annotations

import difflib
import json
import re
import uuid
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from balu_ai.database import get_connection, init_db
from balu_ai.tools.order_tools import normalize_order_type, normalize_table_number

WORD_NUMBERS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

ORDER_ID_RE = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
TABLE_RE = re.compile(r"\b(?:table\s*(?:no\.?|number)?\s*#?\s*(\d+)|T-?(\d{1,2}))\b", re.IGNORECASE)


CONFIRM_PHRASES = (
    "confirm",
    "place order",
    "place the order",
    "place my order",
    "send to kitchen",
    "send it to kitchen",
    "send to the kitchen",
    "submit order",
    "yes order",
    "go ahead",
    "checkout",
)


def _is_confirm_intent(low: str) -> bool:
    """Detect order-confirmation intent, tolerating minor typos like 'confirom order'."""
    if any(kw in low for kw in CONFIRM_PHRASES):
        return True
    for tok in re.findall(r"[a-z]+", low):
        if len(tok) >= 5 and difflib.SequenceMatcher(None, tok, "confirm").ratio() >= 0.78:
            return True
    return False


def _suggest_available_alternatives(unavailable_names: list[str], limit: int = 2) -> list[dict[str, Any]]:
    """Suggest in-stock alternatives, prioritizing the same category as the sold-out dish."""
    init_db(seed=True)
    with get_connection() as conn:
        avail_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, name, category, dietary, price, is_todays_special FROM menu_items WHERE is_available = 1 ORDER BY is_todays_special DESC, id"
            ).fetchall()
        ]
        if not avail_rows:
            return []

        target_cats: set[str] = set()
        target_diets: set[str] = set()
        for uname in unavailable_names:
            row = conn.execute(
                "SELECT category, dietary FROM menu_items WHERE LOWER(name) = LOWER(?)",
                (uname.strip(),),
            ).fetchone()
            if row:
                target_cats.add(row["category"])
                target_diets.add(row["dietary"])

        same_cat = [r for r in avail_rows if r["category"] in target_cats]
        same_cat.sort(
            key=lambda r: (
                0 if r["dietary"] in target_diets else 1,
                0 if r["is_todays_special"] else 1,
                r["id"],
            )
        )
        chosen: list[dict[str, Any]] = same_cat[:limit]
        if len(chosen) < limit:
            chosen_ids = {c["id"] for c in chosen}
            for r in avail_rows:
                if r["id"] not in chosen_ids:
                    chosen.append(r)
                    chosen_ids.add(r["id"])
                    if len(chosen) >= limit:
                        break
        return chosen


def _get_available_beverages_hint() -> str:
    """Return a formatted list of currently available beverages, or a generic prompt."""
    init_db(seed=True)
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT name, price FROM menu_items WHERE category = 'Beverages' AND is_available = 1 ORDER BY id"
        ).fetchall()
    if not rows:
        return "or ask me to show today's Veg / Non-Veg menu!"
    drinks = ", ".join(f"**{r['name']}** (₹{r['price']:.0f})" for r in rows)
    return f"For drinks we have {drinks}, or ask me to show today's Veg / Non-Veg menu!"


def _new_call_id(prefix: str = "call") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def extract_context_hints(text: str) -> dict[str, str]:
    hints: dict[str, str] = {}
    t_match = TABLE_RE.search(text)
    if t_match:
        num = t_match.group(1) or t_match.group(2)
        if num:
            hints["table_number"] = normalize_table_number(num)
    low = text.lower()
    if any(w in low for w in ("takeaway", "take away", "parcel", "pickup", "pick up")):
        hints["order_type"] = "Takeaway"
    elif any(w in low for w in ("dine-in", "dine in", "table")):
        hints["order_type"] = "Dine-In"
    o_match = ORDER_ID_RE.search(text)
    if o_match:
        hints["order_id"] = o_match.group(0).upper()
    return hints


def latest_human_text(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return ""


def trailing_tool_messages(messages: list[BaseMessage]) -> list[ToolMessage]:
    """Return ToolMessages produced after the latest AIMessage with tool_calls."""
    tools_out: list[ToolMessage] = []
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            tools_out.append(msg)
        else:
            break
    tools_out.reverse()
    return tools_out


def route_intent(text: str, state: dict[str, Any]) -> str:
    """Classify guest intent into 'menu_agent', 'order_agent', or 'status_agent'."""
    low = text.lower().strip()
    draft_items = state.get("draft_items") or []
    active_agent = state.get("active_agent") or ""

    # 1. Status, ETA, ordered-details & ordered-bill queries
    status_keywords = (
        "status",
        "statu",
        "where is my order",
        "how long",
        "ready yet",
        "is my food",
        "track",
        "progress",
        "what did i order",
        "ordered details",
        "my ordered",
        "odered",
        "ordred",
        "active order",
        "kitchen status",
        "eta",
        "give the items",
        "deliver",
        "waiting time",
        "wait time",
        "serve time",
        "been waiting",
    )
    if ORDER_ID_RE.search(text) and "cancel" not in low:
        return "status_agent"
    if any(kw in low for kw in status_keywords):
        return "status_agent"

    # Wait/time questions about an active order or table (vs general dish prep-time question)
    time_wait_phrases = (
        "what time",
        "how much time",
        "time it will take",
        "time it was taking",
        "time is it taking",
        "time will it take",
        "taking to serve",
        "when will",
        "when is my",
        "recieve the order",
        "receive the order",
        "take to give",
        "take to serve",
        "take to arrive",
        "take to prepare my",
    )
    if any(p in low for p in time_wait_phrases):
        has_order_context = bool(
            state.get("last_order_id")
            or TABLE_RE.search(text)
            or any(w in low for w in ("my", "items", "order", "give", "serve", "we"))
        )
        if has_order_context:
            return "status_agent"

    # Ordered-items bill / amount / total questions
    asks_amount = any(w in low for w in ("amount", "total", "bill", "cost", "price", "how much"))
    refers_to_ordered = any(
        w in low
        for w in (
            "these items",
            "those items",
            "my items",
            "have ordered",
            "ahve ordered",
            "i ordered",
            "my order",
            "my bill",
        )
    )
    if asks_amount and refers_to_ordered:
        if draft_items and not state.get("last_order_id"):
            return "order_agent"
        return "status_agent"

    if ("my order" in low or "order details" in low) and not any(
        w in low for w in ("place", "confirm", "send", "add", "cancel", "remove", "bill preview")
    ):
        return "status_agent"

    # 2. Ordering & kitchen dispatch queries
    order_keywords = (
        "i want to order",
        "i want order",
        "i'd like to order",
        "would like to order",
        "order them",
        "order those",
        "order ",
        "add ",
        "i want ",
        "i'd like ",
        "give me ",
        "get me ",
        "bring me ",
        "remove ",
        "clear cart",
        "clear my order",
        "calculate bill",
        "bill total",
        "itemized bill",
        "total bill",
        "how much is my bill",
        "cancel ord-",
        "cancel order",
    )
    if _is_confirm_intent(low):
        return "order_agent"
    if any(kw in low for kw in order_keywords):
        return "order_agent"

    # Follow-up confirmation / table number during active ordering
    if active_agent == "order_agent" and draft_items:
        if low in ("yes", "yep", "sure", "ok", "okay", "please do", "confirm it", "yes please"):
            return "order_agent"
        if TABLE_RE.search(text) and not any(w in low for w in ("status", "menu", "veg", "allergen", "spice")):
            return "order_agent"

    # Check if user directly asks for dish + quantity (e.g. "1 panner butter masala and 4 barlic naan")
    matched_items, _ = _extract_order_items_with_unknowns(text)
    if matched_items:
        info_only = any(
            w in low
            for w in (
                "allergen",
                "allergy",
                "spice level",
                "how spicy",
                "prep time",
                "how long does",
                "ingredients",
                "available",
                "is there",
                "tell me about",
                "details",
                "price of",
                "cost of",
            )
        )
        if not info_only:
            return "order_agent"

    # 3. Default to Menu & Policy Agent for dishes, dietary, allergens, specials, policies, greetings
    return "menu_agent"


def _load_menu_catalog() -> list[dict[str, Any]]:
    init_db(seed=True)
    with get_connection() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM menu_items ORDER BY LENGTH(name) DESC").fetchall()]


ALIASES: dict[str, str] = {
    "chicken biryani": "Bob Special Chicken Dum Biryani",
    "chicken dum biryani": "Bob Special Chicken Dum Biryani",
    "veg biryani": "Hyderabadi Veg Dum Biryani",
    "veg dum biryani": "Hyderabadi Veg Dum Biryani",
    "corn pepper fry": "Crispy Corn Pepper Fry",
    "crispy corn": "Crispy Corn Pepper Fry",
    "samosa": "Vegetable Samosa Platter",
    "chicken 65": "Guntur Chicken 65",
    "chettinad chicken": "Chettinad Chicken Curry",
    "lime soda": "Fresh Lime Soda",
}

FILLER_PREFIX_RE = re.compile(
    r"^(?:but\s+|also\s+|and\s+|please\s+|i\s+want\s+to\s+order\s+|i\s+want\s+order\s+|"
    r"i'd\s+like\s+to\s+order\s+|would\s+like\s+to\s+order\s+|i\s+ordered\s+|"
    r"order\s+me\s+|order\s+|add\s+|i\s+want\s+|i'd\s+like\s+|give\s+me\s+|get\s+me\s+|bring\s+me\s+|the\s+)+",
    re.IGNORECASE,
)
TRAILING_CONTEXT_RE = re.compile(
    r"\s+(?:for|to|at)\s+(?:table\s*(?:no\.?|number)?\s*#?\s*\d+|t-?\d{1,2}|takeaway|take away|dine-?in).*$",
    re.IGNORECASE,
)


def _match_clause_to_dish(phrase: str, candidates: list[tuple[str, str]]) -> str | None:
    """Match a cleaned dish phrase to a canonical menu dish name using exact, substring, and fuzzy similarity."""
    p = phrase.strip().lower()
    if not p:
        return None
    # 1. Exact or substring match
    for pat, canonical in candidates:
        if pat == p or pat in p or (len(p) >= 5 and p in pat):
            return canonical

    # 2. Fuzzy token + full-phrase similarity (handles typos like 'chicken biriyani', 'panner butter masala', 'barlic naan')
    p_tokens = [t for t in p.split() if len(t) > 1]
    best_score = 0.0
    best_canonical: str | None = None
    for pat, canonical in candidates:
        pat_tokens = pat.split()
        full_ratio = difflib.SequenceMatcher(None, p, pat).ratio()

        # Token-level best match average
        if p_tokens and pat_tokens:
            token_hits = 0.0
            for pt in p_tokens:
                best_tok = max(difflib.SequenceMatcher(None, pt, ct).ratio() for ct in pat_tokens)
                if best_tok >= 0.72:
                    token_hits += best_tok
            token_coverage = token_hits / max(len(p_tokens), 1)
        else:
            token_coverage = 0.0

        score = max(full_ratio, token_coverage * (0.95 if len(p_tokens) >= 2 else 0.85))
        if score > best_score:
            best_score = score
            best_canonical = canonical

    if best_score >= 0.74:
        return best_canonical
    return None


def _extract_order_items_with_unknowns(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse dish names, quantities, spice preferences, and unrecognized item requests from natural text."""
    catalog = _load_menu_catalog()
    candidates: list[tuple[str, str]] = [(item["name"].lower(), item["name"]) for item in catalog]
    for alias, canonical in ALIASES.items():
        candidates.append((alias, canonical))
    candidates.sort(key=lambda pair: -len(pair[0]))

    # Clean leading/trailing order wrappers & split into clauses
    raw_clauses = re.split(r"\s*(?:,|;|\+|\&|\band\b)\s*", text, flags=re.IGNORECASE)
    merged: dict[str, dict[str, Any]] = {}
    unknowns: list[str] = []

    for raw_clause in raw_clauses:
        clause = raw_clause.strip().strip("*'\"")
        if not clause:
            continue
        clause = TRAILING_CONTEXT_RE.sub("", clause).strip()
        clause = FILLER_PREFIX_RE.sub("", clause).strip()
        if not clause:
            continue
        # Strip trailing confirmation phrases inside same clause
        clause_low = clause.lower()
        for confirm_tail in ("and confirm", "confirm", "send to kitchen", "place order"):
            if clause_low.endswith(confirm_tail):
                clause = clause[: -len(confirm_tail)].strip()
                clause_low = clause.lower()
        if not clause:
            continue

        # Extract leading quantity
        qty = 1
        num_match = re.match(r"^(\d+)\s*(?:x|plates?|bowls?|pcs?|pieces?)?\s+(.+)$", clause, re.IGNORECASE)
        if num_match:
            qty = max(1, min(50, int(num_match.group(1))))
            rest = num_match.group(2).strip()
        else:
            word_match = re.match(
                r"^(a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(.+)$",
                clause,
                re.IGNORECASE,
            )
            if word_match:
                qty = WORD_NUMBERS[word_match.group(1).lower()]
                rest = word_match.group(2).strip()
            else:
                rest = clause

        rest_low = rest.lower()
        spice_pref = "Standard"
        for sp_pat, sp_val in (
            ("extra spicy", "Extra Spicy"),
            ("less spicy", "Mild"),
            ("mild", "Mild"),
            ("medium spicy", "Medium"),
            ("medium", "Medium"),
            ("spicy", "Spicy"),
        ):
            if sp_pat in rest_low:
                spice_pref = sp_val
                rest_low = rest_low.replace(sp_pat, " ").strip()
                break

        special_notes = ""
        for note_pat, note_val in (
            ("less oil", "Less oil"),
            ("no onion", "No onion"),
            ("salted", "Salted"),
            ("masala style", "Masala style"),
        ):
            if note_pat in rest_low:
                special_notes = note_val
                rest_low = rest_low.replace(note_pat, " ").strip()
                break

        dish_phrase = re.sub(r"\s+", " ", rest_low).strip(" .,-")
        if not dish_phrase or dish_phrase in (
            "them",
            "those",
            "that",
            "it",
            "order",
            "my order",
            "confirm order",
            "confirm",
            "place order",
            "send to kitchen",
        ):
            continue

        matched = _match_clause_to_dish(dish_phrase, candidates)
        if matched:
            if matched in merged:
                merged[matched]["quantity"] += qty
                if spice_pref != "Standard":
                    merged[matched]["spice_preference"] = spice_pref
                if special_notes:
                    merged[matched]["special_instructions"] = special_notes
            else:
                merged[matched] = {
                    "dish_name_or_id": matched,
                    "quantity": qty,
                    "spice_preference": spice_pref,
                    "special_instructions": special_notes,
                }
        else:
            # Record unrecognized item ONLY when user explicitly issued an item-ordering phrase (not a status/question/confirm)
            is_question_or_command = bool(
                re.match(r"^(?:what|where|when|how|which|why|is|are|check|track|confirm)\b", text.strip(), re.IGNORECASE)
            )
            has_ordering_intent = bool(
                re.search(r"\b(i want|i'd like|give me|get me|bring me|add)\b", text, re.IGNORECASE)
                or re.search(r"\border\s+(?:a|an|one|two|three|\d+|[a-z]+)", text, re.IGNORECASE)
                or num_match
                or ("word_match" in locals() and word_match)
            )
            if has_ordering_intent and not is_question_or_command:
                unknowns.append(dish_phrase)

    return list(merged.values()), unknowns


def _extract_order_items(text: str) -> list[dict[str, Any]]:
    items, _ = _extract_order_items_with_unknowns(text)
    return items


# ---------------------------------------------------------------------------
# Menu Agent (Offline Tool-Calling + Formatting)
# ---------------------------------------------------------------------------


def offline_menu_agent_step(messages: list[BaseMessage]) -> AIMessage:
    tool_msgs = trailing_tool_messages(messages)
    user_text = latest_human_text(messages)
    low = user_text.lower()

    if not tool_msgs:
        # Check if greeting only
        if low.strip() in ("hi", "hello", "hey", "namaste", "good morning", "good evening", "help"):
            return AIMessage(
                content=(
                    "Namaste and welcome to **Bob Restaurant**! I am your AI table-side waiter (ServePilot).\n\n"
                    "I can help you with:\n"
                    "- **Menu & Dietary Info**: Today's available dishes, Veg/Vegan/Non-Veg options, spice levels, allergens, and prep times.\n"
                    "- **Ordering & Billing**: Calculate accurate itemized bills (with GST) and send Dine-In or Takeaway orders directly to the kitchen.\n"
                    "- **Live Order Status**: Track your kitchen preparation progress and review ordered item details.\n\n"
                    "What can I help you with today?"
                )
            )

        # Policy / Discount query?
        if any(w in low for w in ("discount", "discounts", "offer", "offers", "promo", "coupon", "deal")):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": _new_call_id("menu"),
                        "name": "get_restaurant_policies",
                        "args": {"topic": "discount"},
                    }
                ],
            )
        if any(w in low for w in ("policy", "policies", "gst", "tax", "packaging", "service charge", "hours", "open", "cancel policy")):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": _new_call_id("menu"),
                        "name": "get_restaurant_policies",
                        "args": {"topic": ""},
                    }
                ],
            )

        # Specific dish detail query?
        catalog = _load_menu_catalog()
        matched_dish = next((d["name"] for d in catalog if d["name"].lower() in low), None)
        if matched_dish and any(
            w in low for w in ("detail", "allergen", "allergy", "spice", "prep", "time", "available", "price", "cost", "tell me about", "ingredient")
        ):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": _new_call_id("menu"),
                        "name": "get_dish_details",
                        "args": {"dish_name_or_id": matched_dish},
                    }
                ],
            )

        # Otherwise build search_menu filters
        dietary = ""
        if "vegan" in low:
            dietary = "Vegan"
        elif any(w in low for w in ("non-veg", "non veg", "nonveg", "non-beg", "non beg", "chicken", "prawn", "mutton")):
            dietary = "Non-Veg"
        elif "veg" in low or "vegetarian" in low or re.search(r"\bbeg\b", low):
            dietary = "Veg"

        category = ""
        for cat_kw, cat_val in (
            ("starter", "Starters"),
            ("appetizer", "Starters"),
            ("main", "Mains"),
            ("curry", "Mains"),
            ("biryani", "Biryani & Rice"),
            ("rice", "Biryani & Rice"),
            ("bread", "Breads"),
            ("naan", "Breads"),
            ("roti", "Breads"),
            ("drink", "Beverages"),
            ("beverage", "Beverages"),
            ("dessert", "Desserts"),
            ("sweet", "Desserts"),
        ):
            if cat_kw in low:
                category = cat_val
                break

        max_spice = ""
        if "no spice" in low or "not spicy" in low or "mild" in low:
            max_spice = "Mild"
        elif "medium" in low:
            max_spice = "Medium"

        exclude_list = []
        for allergen in ("dairy", "nuts", "nut", "gluten", "shellfish"):
            if (
                f"no {allergen}" in low
                or f"without {allergen}" in low
                or f"{allergen} free" in low
                or f"{allergen}-free" in low
                or f"{allergen} allergy" in low
                or f"allergic to {allergen}" in low
            ):
                exclude_list.append("Nuts" if allergen in ("nut", "nuts") else allergen.capitalize())
        exclude_allergen = ", ".join(dict.fromkeys(exclude_list))

        only_specials = "special" in low
        asks_out_of_stock = any(k in low for k in ("out of stock", "sold out", "unavailable"))
        only_available = not (asks_out_of_stock or "all dishes" in low)

        query = ""
        if not (dietary or category or max_spice or exclude_allergen or only_specials):
            for kw in ("biryani", "paneer", "chicken", "prawns", "dal", "naan", "lassi", "gulab", "mutton"):
                if kw in low:
                    query = kw
                    break

        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": _new_call_id("menu"),
                    "name": "search_menu",
                    "args": {
                        "query": query,
                        "category": category,
                        "dietary": dietary,
                        "max_spice": max_spice,
                        "exclude_allergen": exclude_allergen,
                        "only_available": only_available,
                        "only_specials": only_specials,
                    },
                }
            ],
        )

    # Format ToolMessage results
    lines: list[str] = []
    for tm in tool_msgs:
        payload = json.loads(str(tm.content))
        if tm.name == "get_restaurant_policies":
            lines.append("**Bob Restaurant Policies:**")
            for p in payload.get("policies", []):
                lines.append(f"- **{p['title']}**: {p['details']}")
        elif tm.name == "get_dish_details":
            if not payload.get("found"):
                lines.append(payload.get("message", "Dish not found."))
            else:
                d = payload["dish"]
                avail = "Available today" if d["is_available"] else "Currently SOLD OUT today"
                special = " | Chef's Special" if d["is_todays_special"] else ""
                lines.append(
                    f"**{d['name']}** ({d['dietary']} | {d['category']}{special})\n"
                    f"- **Status:** {avail}\n"
                    f"- **Price:** ₹{d['price_inr']:.0f}\n"
                    f"- **Spice Level:** {d['spice_level']} ({'Customizable' if d['customizable_spice'] else 'Fixed'})\n"
                    f"- **Allergens:** {d['allergens']}\n"
                    f"- **Estimated Prep Time:** ~{d['prep_time_mins']} mins\n"
                    f"- **Description:** {d['description']}"
                )
        elif tm.name == "search_menu":
            dishes = payload.get("dishes", [])
            asks_out_of_stock = any(k in low for k in ("out of stock", "sold out", "unavailable")) and "all dishes" not in low
            if asks_out_of_stock:
                out_dishes = [d for d in dishes if not d["is_available"]]
                if not out_dishes:
                    lines.append("Good news! All dishes on today's menu are currently **in stock** and available.")
                else:
                    lines.append(f"Here are **{len(out_dishes)}** currently **out of stock** (sold out) items today:")
                    for d in out_dishes:
                        lines.append(
                            f"- **{d['name']}** ({d['dietary']}, {d['category']}) [OUT OF STOCK] — **₹{d['price_inr']:.0f}**"
                        )
                    lines.append("\nAsk me if you'd like available alternatives in any category!")
            elif not dishes:
                lines.append("No matching dishes are currently available with those exact filters. Would you like me to broaden the search?")
            else:
                lines.append(f"Here are **{len(dishes)}** matching dishes from today's live menu:")
                for d in dishes:
                    tag = " [Special]" if d["is_todays_special"] else ""
                    avail_tag = "" if d["is_available"] else " [SOLD OUT]"
                    lines.append(
                        f"- **{d['name']}** ({d['dietary']}, {d['category']}){tag}{avail_tag} — "
                        f"**₹{d['price_inr']:.0f}** | Spice: {d['spice_level']} | "
                        f"Allergens: {d['allergens']} | Prep: ~{d['prep_time_mins']}m"
                    )
                lines.append("\nLet me know if you'd like details on any dish or want to start an order!")
    return AIMessage(content="\n".join(lines))


# ---------------------------------------------------------------------------
# Order & Kitchen Dispatch Agent (Offline Tool-Calling + Formatting)
# ---------------------------------------------------------------------------


def _format_bill_lines(items: list[dict[str, Any]], bill: dict[str, Any]) -> list[str]:
    out = ["**Itemized Bill:**"]
    for it in items:
        note = []
        if it.get("spice_preference") and it["spice_preference"] != "Standard":
            note.append(it["spice_preference"])
        if it.get("special_instructions"):
            note.append(it["special_instructions"])
        suffix = f" ({', '.join(note)})" if note else ""
        out.append(
            f"- {it['quantity']}x **{it['dish_name']}**{suffix} @ ₹{it['unit_price']:.0f} = **₹{it['line_total']:.2f}** (~{it['prep_time_mins']}m)"
        )
    out.append(f"- Subtotal: ₹{bill['subtotal']:.2f}")
    out.append(f"- GST (5%): ₹{bill['gst_amount']:.2f}")
    if bill.get("packaging_fee", 0) > 0:
        out.append(f"- Takeaway Packaging Fee: ₹{bill['packaging_fee']:.2f}")
    out.append(f"- **Grand Total: ₹{bill['total_amount']:.2f}**")
    return out


def offline_order_agent_step(messages: list[BaseMessage], state: dict[str, Any]) -> tuple[AIMessage, dict[str, Any]]:
    tool_msgs = trailing_tool_messages(messages)
    user_text = latest_human_text(messages)
    low = user_text.lower()
    draft_items: list[dict[str, Any]] = [dict(x) for x in (state.get("draft_items") or [])]
    hints = extract_context_hints(user_text)
    if state.get("table_locked") and state.get("table_number"):
        table_number = state["table_number"]
        order_type = state.get("order_type") or "Dine-In"
    else:
        order_type = hints.get("order_type") or state.get("order_type") or "Dine-In"
        table_number = hints.get("table_number") or state.get("table_number") or ""
    guest_name = state.get("guest_name") or "Guest"
    state_updates: dict[str, Any] = {"order_type": order_type, "table_number": table_number}

    if not tool_msgs:
        # 1. Explicit order cancellation by ID
        o_match = ORDER_ID_RE.search(user_text)
        if "cancel" in low and o_match:
            return (
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": _new_call_id("order"),
                            "name": "cancel_order",
                            "args": {"order_id": o_match.group(0).upper(), "reason": "Guest requested cancellation"},
                        }
                    ],
                ),
                state_updates,
            )

        # 2. Clear cart
        if any(w in low for w in ("clear cart", "clear order", "clear my order", "start over")):
            state_updates["draft_items"] = []
            return AIMessage(content="I've cleared your draft order. Tell me whenever you're ready to add dishes!"), state_updates

        # 3. Remove specific item
        if low.startswith("remove ") or "remove " in low:
            to_remove = _extract_order_items(user_text)
            if to_remove and draft_items:
                remove_names = {r["dish_name_or_id"].lower() for r in to_remove}
                draft_items = [d for d in draft_items if d["dish_name_or_id"].lower() not in remove_names]
                state_updates["draft_items"] = draft_items
                if not draft_items:
                    return AIMessage(content="Item removed. Your draft order is now empty."), state_updates
                return (
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": _new_call_id("order"),
                                "name": "calculate_bill_preview",
                                "args": {"items": draft_items, "order_type": order_type},
                            }
                        ],
                    ),
                    state_updates,
                )

        # 4. Extract new items (and any unknown items) mentioned in this message & merge into draft_items
        new_items, unknown_items = _extract_order_items_with_unknowns(user_text)
        if not new_items and not draft_items and any(w in low for w in ("them", "those", "that")):
            for prev in reversed(messages[:-1]):
                if isinstance(prev, HumanMessage):
                    prev_items, _ = _extract_order_items_with_unknowns(str(prev.content))
                    if prev_items:
                        new_items = prev_items
                        break

        if new_items:
            is_additive = any(
                re.search(rf"\b{kw}\b", low)
                for kw in ("add", "also", "more", "another", "extra", "plus")
            )
            by_name = {d["dish_name_or_id"]: dict(d) for d in draft_items}
            for ni in new_items:
                name = ni["dish_name_or_id"]
                if name in by_name:
                    if is_additive:
                        by_name[name]["quantity"] += ni["quantity"]
                    else:
                        by_name[name]["quantity"] = ni["quantity"]
                    if ni["spice_preference"] != "Standard":
                        by_name[name]["spice_preference"] = ni["spice_preference"]
                    if ni["special_instructions"]:
                        by_name[name]["special_instructions"] = ni["special_instructions"]
                else:
                    by_name[name] = ni
            draft_items = list(by_name.values())
            state_updates["draft_items"] = draft_items

        if not draft_items:
            if unknown_items:
                unk_str = ", ".join(f"**{u}**" for u in unknown_items)
                return (
                    AIMessage(
                        content=f"Sorry, {unk_str} is not on our menu. {_get_available_beverages_hint()}"
                    ),
                    state_updates,
                )
            return (
                AIMessage(
                    content=(
                        "I'd be happy to take your order! Please tell me which dishes and quantities you'd like "
                        "(e.g., *'2 Paneer Tikka and 2 Garlic Naan for Table T-04'* or *'1 Chicken Dum Biryani for Takeaway'*)."
                    )
                ),
                state_updates,
            )

        wants_confirm = _is_confirm_intent(low) or low.strip() in (
            "yes", "yep", "sure", "ok", "okay", "yes please", "confirm it"
        )

        # Only auto-dispatch if guest confirmed AND (Takeaway OR table_number is known)
        if wants_confirm:
            if normalize_order_type(order_type) == "Dine-In" and not table_number:
                # Preview bill and ask for table number before dispatching
                return (
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": _new_call_id("order"),
                                "name": "calculate_bill_preview",
                                "args": {"items": draft_items, "order_type": order_type},
                            }
                        ],
                    ),
                    state_updates,
                )
            return (
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": _new_call_id("order"),
                            "name": "place_kitchen_order",
                            "args": {
                                "items": draft_items,
                                "order_type": order_type,
                                "table_number": table_number,
                                "guest_name": guest_name,
                                "notes": "",
                            },
                        }
                    ],
                ),
                state_updates,
            )

        return (
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": _new_call_id("order"),
                        "name": "calculate_bill_preview",
                        "args": {"items": draft_items, "order_type": order_type},
                    }
                ],
            ),
            state_updates,
        )

    # Format ToolMessage results
    _, unknown_items = _extract_order_items_with_unknowns(user_text)
    lines: list[str] = []
    if unknown_items:
        unk_str = ", ".join(f"**{u}**" for u in unknown_items)
        lines.append(
            f"*Note: {unk_str} is not on our menu ({_get_available_beverages_hint()}).*\n"
        )
    for tm in tool_msgs:
        payload = json.loads(str(tm.content))
        if tm.name == "cancel_order":
            if payload.get("ok"):
                lines.append(f"Order **{payload['order_id']}** has been **CANCELLED** ({payload.get('reason', '')}).")
            else:
                lines.append(payload.get("error", "Could not cancel order."))
        elif tm.name == "calculate_bill_preview":
            if not payload.get("ok"):
                if payload.get("unavailable_today"):
                    unavail_list = [u["dish_name"] for u in payload["unavailable_today"]]
                    unavail_names = ", ".join(unavail_list)
                    # Remove unavailable items from draft so cart stays valid
                    bad_set = {u.lower() for u in unavail_list}
                    state_updates["draft_items"] = [
                        d for d in draft_items if d["dish_name_or_id"].lower() not in bad_set
                    ]
                    alts = _suggest_available_alternatives(unavail_list, limit=2)
                    if alts:
                        alt_str = " or ".join(f"**{a['name']}** (₹{a['price']:.0f})" for a in alts)
                        lines.append(
                            f"Sorry! **{unavail_names}** is currently **sold out today**. "
                            f"Would you like to swap it for {alt_str}?"
                        )
                    else:
                        lines.append(f"Sorry! **{unavail_names}** is currently **sold out today**.")
                else:
                    lines.append(payload.get("error", "Unable to price items."))
            else:
                lines.append(f"Here is your **{payload['order_type']}** bill preview (Estimated prep time: **~{payload['estimated_prep_mins']} mins**):")
                lines.extend(_format_bill_lines(payload["items"], payload["bill"]))
                if payload["order_type"] == "Dine-In" and not table_number:
                    lines.append("\nPlease share your **table number** (e.g., `T-04`) and confirm so I can send this straight to the kitchen!")
                else:
                    loc = f"Table **{table_number}**" if payload["order_type"] == "Dine-In" else "**Express Takeaway Counter**"
                    lines.append(f"\nOrder Mode: {loc}. Say **'confirm order'** or **'send to kitchen'** whenever you're ready!")
        elif tm.name == "place_kitchen_order":
            if not payload.get("ok"):
                lines.append(payload.get("error", "Could not place order."))
                if payload.get("unavailable_today"):
                    bad_set = {u["dish_name"].lower() for u in payload["unavailable_today"]}
                    state_updates["draft_items"] = [
                        d for d in draft_items if d["dish_name_or_id"].lower() not in bad_set
                    ]
            else:
                state_updates["draft_items"] = []
                state_updates["last_order_id"] = payload["order_id"]
                kot_str = ", ".join(
                    f"`{kot['kot_id']}` → **{kot['station']}** [{kot['ticket_status']}]"
                    for kot in payload.get("kitchen_tickets", [])
                )
                items_str = ", ".join(f"{it['quantity']}x {it['dish_name']}" for it in payload.get("items", []))
                lines.append(
                    f"**Order Confirmed & Sent to Kitchen!**\n"
                    f"- **Order ID:** `{payload['order_id']}` · {payload['order_type']} ({payload['table_number']}) · Status: `{payload['status']}`\n"
                    f"- **Items:** {items_str}\n"
                    f"- **Total:** **₹{payload['bill']['total_amount']:.2f}** · **Est. Prep:** ~{payload['estimated_prep_mins']} mins"
                    + (f"\n- **Kitchen:** {kot_str}" if kot_str else "")
                )

    return AIMessage(content="\n".join(lines)), state_updates


# ---------------------------------------------------------------------------
# Order Status & Ordered Details Agent (Offline Tool-Calling + Formatting)
# ---------------------------------------------------------------------------


def offline_status_agent_step(messages: list[BaseMessage], state: dict[str, Any]) -> tuple[AIMessage, dict[str, Any]]:
    tool_msgs = trailing_tool_messages(messages)
    user_text = latest_human_text(messages)
    hints = extract_context_hints(user_text)
    order_id = hints.get("order_id") or ""
    if state.get("table_locked") and state.get("table_number"):
        table_number = state["table_number"]
    else:
        table_number = hints.get("table_number") or ""

    if not tool_msgs:
        wants_all_table_orders = any(k in user_text.lower() for k in ("all orders", "all my orders", "all active"))
        if not order_id and not wants_all_table_orders and state.get("last_order_id"):
            order_id = state["last_order_id"]
        if not order_id and not table_number:
            order_id = state.get("last_order_id") or ""
            table_number = state.get("table_number") or ""

        if order_id or table_number:
            return (
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": _new_call_id("status"),
                            "name": "get_order_status",
                            "args": {"order_id": order_id, "table_number": table_number},
                        }
                    ],
                ),
                {},
            )
        return (
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": _new_call_id("status"),
                        "name": "list_active_orders",
                        "args": {"table_number": ""},
                    }
                ],
            ),
            {},
        )

    lines: list[str] = []
    updates: dict[str, Any] = {}
    for tm in tool_msgs:
        payload = json.loads(str(tm.content))
        orders = payload.get("orders") or payload.get("active_orders") or []
        if not orders:
            draft_items = state.get("draft_items") or []
            if draft_items:
                draft_summary = ", ".join(f"{d['quantity']}x {d['dish_name_or_id']}" for d in draft_items)
                lines.append(
                    f"No confirmed kitchen order was found yet, **but you currently have items in your draft order**: {draft_summary}. "
                    "Say **'confirm order'** to send them to the kitchen!"
                )
            else:
                lines.append(
                    payload.get(
                        "error",
                        "No matching active orders were found. Please share your Order ID (e.g., `ORD-1001`) or Table Number (e.g., `T-02`).",
                    )
                )
            continue

        updates["last_order_id"] = orders[0]["order_id"]
        low_q = user_text.lower()
        asks_time = any(k in low_q for k in ("wait", "waiting", "eta", "time", "how long", "how fast", "served"))
        asks_full_details = any(
            k in low_q for k in ("what did i order", "ordered", "details", "bill", "total", "kot", "station")
        )
        for o in orders:
            eta_str = (
                f"~{o['estimated_remaining_mins']} mins remaining"
                if o["status"] in ("CONFIRMED", "PREPARING")
                else ("Ready for pickup/serving!" if o["status"] == "READY" else o["status"])
            )
            items_compact = ", ".join(f"{it['quantity']}x {it['dish_name']}" for it in o["ordered_items"])
            kots_compact = ", ".join(f"{k['station']} [{k['ticket_status']}]" for k in o["kitchen_tickets"])
            b = o["bill"]

            if asks_time and not asks_full_details:
                perf_line = (
                    f"\n- **Estimated vs. Served Time:** {o['performance_summary']}"
                    if o.get("performance_summary")
                    else ""
                )
                lines.append(
                    f"**Order `{o['order_id']}` — `{o['status']}`** ({o['order_type']} · {o['table_number']})\n"
                    f"- **Customer Waiting Time:** {o['waiting_time_summary']}{perf_line}\n"
                    f"- **Kitchen ETA:** {eta_str}\n"
                    f"- **Items:** {items_compact}"
                )
            elif not asks_full_details:
                lines.append(
                    f"**Order `{o['order_id']}` — Live Status: `{o['status']}`** ({o['order_type']} · {o['table_number']})\n"
                    f"- **Kitchen ETA:** {eta_str} ({o['waiting_time_summary']})\n"
                    f"- **Items:** {items_compact}\n"
                    f"- **Kitchen:** {kots_compact} · **Total:** ₹{b['total_amount']:.2f}"
                )
            else:
                lines.append(
                    f"**Order `{o['order_id']}` — Live Status: `{o['status']}`**\n"
                    f"- **Service:** {o['order_type']} ({o['table_number']}) | Guest: {o['guest_name']}\n"
                    f"- **Customer Waiting Time:** {o['waiting_time_summary']}\n"
                    f"- **Kitchen ETA:** {eta_str}"
                )
                lines.append("**Ordered Items:**")
                for it in o["ordered_items"]:
                    extra = []
                    if it.get("spice_preference") and it["spice_preference"] != "Standard":
                        extra.append(it["spice_preference"])
                    if it.get("special_instructions"):
                        extra.append(it["special_instructions"])
                    suffix = f" ({', '.join(extra)})" if extra else ""
                    lines.append(f"- {it['quantity']}x **{it['dish_name']}**{suffix} — ₹{it['line_total']:.2f}")
                lines.append("**Kitchen Station Progress:**")
                for kot in o["kitchen_tickets"]:
                    lines.append(f"- `{kot['kot_id']}` ({kot['station']}): **{kot['ticket_status']}** — {kot['items_summary']}")
                lines.append(
                    f"**Bill Summary:** Subtotal ₹{b['subtotal']:.2f} + GST ₹{b['gst_amount']:.2f}"
                    + (f" + Packaging ₹{b['packaging_fee']:.2f}" if b["packaging_fee"] > 0 else "")
                    + f" = **Total ₹{b['total_amount']:.2f}**\n"
                )
    return AIMessage(content="\n".join(lines).strip()), updates
