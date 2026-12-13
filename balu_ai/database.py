"""SQLite persistence and seed data for ServePilot — Bob Restaurant AI Waiter."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from balu_ai.config import settings

VALID_ORDER_STATUSES = ("CONFIRMED", "PREPARING", "READY", "SERVED", "CANCELLED")
STATUS_TO_KOT_STATUS = {
    "CONFIRMED": "QUEUED",
    "PREPARING": "COOKING",
    "READY": "READY",
    "SERVED": "DISPATCHED",
    "CANCELLED": "CANCELLED",
}

SEED_MENU: list[dict[str, Any]] = [
    {
        "id": "DISH-01",
        "name": "Paneer Tikka",
        "category": "Starters",
        "station": "Tandoor",
        "dietary": "Veg",
        "spice_level": "Medium",
        "allergens": "Dairy",
        "prep_time_mins": 14,
        "price": 260.0,
        "is_available": 1,
        "is_todays_special": 1,
        "customizable_spice": 1,
        "description": "Char-grilled cottage cheese cubes marinated in hung curd, Kashmiri chili, and carom seeds.",
    },
    {
        "id": "DISH-02",
        "name": "Crispy Corn Pepper Fry",
        "category": "Starters",
        "station": "Curry Kitchen",
        "dietary": "Vegan",
        "spice_level": "Medium",
        "allergens": "None",
        "prep_time_mins": 10,
        "price": 210.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 1,
        "description": "Golden fried sweet corn tossed with crushed black pepper, curry leaves, and spring onions.",
    },
    {
        "id": "DISH-03",
        "name": "Guntur Chicken 65",
        "category": "Starters",
        "station": "Curry Kitchen",
        "dietary": "Non-Veg",
        "spice_level": "Extra Spicy",
        "allergens": "None",
        "prep_time_mins": 15,
        "price": 310.0,
        "is_available": 1,
        "is_todays_special": 1,
        "customizable_spice": 1,
        "description": "Crispy Andhra-style boneless chicken bites tempered with fiery Guntur chilies and garlic.",
    },
    {
        "id": "DISH-04",
        "name": "Tandoori Prawns",
        "category": "Starters",
        "station": "Tandoor",
        "dietary": "Non-Veg",
        "spice_level": "Medium",
        "allergens": "Shellfish, Dairy",
        "prep_time_mins": 16,
        "price": 420.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 1,
        "description": "Jumbo tiger prawns skewered and roasted in clay oven with ajwain and mustard oil.",
    },
    {
        "id": "DISH-05",
        "name": "Vegetable Samosa Platter",
        "category": "Starters",
        "station": "Curry Kitchen",
        "dietary": "Vegan",
        "spice_level": "Mild",
        "allergens": "Gluten",
        "prep_time_mins": 8,
        "price": 150.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 0,
        "description": "Crisp pastry triangles stuffed with spiced potatoes and green peas, served with tamarind & mint chutneys.",
    },
    {
        "id": "DISH-06",
        "name": "Paneer Butter Masala",
        "category": "Mains",
        "station": "Curry Kitchen",
        "dietary": "Veg",
        "spice_level": "Mild",
        "allergens": "Dairy, Nuts",
        "prep_time_mins": 18,
        "price": 320.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 1,
        "description": "Silky tomato-cashew gravy simmered with butter, fenugreek leaves, and soft paneer cubes.",
    },
    {
        "id": "DISH-07",
        "name": "Dal Tadka",
        "category": "Mains",
        "station": "Curry Kitchen",
        "dietary": "Vegan",
        "spice_level": "Mild",
        "allergens": "None",
        "prep_time_mins": 12,
        "price": 220.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 1,
        "description": "Yellow lentils slow-cooked and finished with roasted cumin, garlic, and hing tempering.",
    },
    {
        "id": "DISH-08",
        "name": "Chettinad Chicken Curry",
        "category": "Mains",
        "station": "Curry Kitchen",
        "dietary": "Non-Veg",
        "spice_level": "Spicy",
        "allergens": "None",
        "prep_time_mins": 20,
        "price": 360.0,
        "is_available": 1,
        "is_todays_special": 1,
        "customizable_spice": 1,
        "description": "Traditional South Indian curry roasted with star anise, stone flower, black pepper, and coconut.",
    },
    {
        "id": "DISH-09",
        "name": "Butter Chicken",
        "category": "Mains",
        "station": "Curry Kitchen",
        "dietary": "Non-Veg",
        "spice_level": "Mild",
        "allergens": "Dairy, Nuts",
        "prep_time_mins": 18,
        "price": 380.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 1,
        "description": "Charcoal-grilled chicken tikka folded into creamy tomato makhani sauce.",
    },
    {
        "id": "DISH-10",
        "name": "Mutton Rogan Josh",
        "category": "Mains",
        "station": "Curry Kitchen",
        "dietary": "Non-Veg",
        "spice_level": "Spicy",
        "allergens": "Dairy",
        "prep_time_mins": 25,
        "price": 460.0,
        "is_available": 0,
        "is_todays_special": 0,
        "customizable_spice": 1,
        "description": "Slow-braised Kashmiri lamb curry with saffron and caramelized shallots (Sold out for today).",
    },
    {
        "id": "DISH-11",
        "name": "Hyderabadi Veg Dum Biryani",
        "category": "Biryani & Rice",
        "station": "Biryani Counter",
        "dietary": "Veg",
        "spice_level": "Medium",
        "allergens": "Dairy, Nuts",
        "prep_time_mins": 20,
        "price": 290.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 1,
        "description": "Aged basmati rice slow-cooked on dum with seasonal vegetables, saffron, mint, and raita.",
    },
    {
        "id": "DISH-12",
        "name": "Bob Special Chicken Dum Biryani",
        "category": "Biryani & Rice",
        "station": "Biryani Counter",
        "dietary": "Non-Veg",
        "spice_level": "Spicy",
        "allergens": "Dairy",
        "prep_time_mins": 22,
        "price": 370.0,
        "is_available": 1,
        "is_todays_special": 1,
        "customizable_spice": 1,
        "description": "Signature saffron-infused basmati biryani layered with marinated chicken and crispy onions, served with mirchi ka salan.",
    },
    {
        "id": "DISH-13",
        "name": "Jeera Rice",
        "category": "Biryani & Rice",
        "station": "Biryani Counter",
        "dietary": "Vegan",
        "spice_level": "Mild",
        "allergens": "None",
        "prep_time_mins": 10,
        "price": 170.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 0,
        "description": "Fragrant steamed basmati rice tempered with roasted cumin seeds and fresh coriander.",
    },
    {
        "id": "DISH-14",
        "name": "Garlic Naan",
        "category": "Breads",
        "station": "Tandoor",
        "dietary": "Veg",
        "spice_level": "None",
        "allergens": "Gluten, Dairy",
        "prep_time_mins": 7,
        "price": 75.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 0,
        "description": "Soft leavened tandoor flatbread topped with roasted minced garlic and brushed with butter.",
    },
    {
        "id": "DISH-15",
        "name": "Tandoori Roti",
        "category": "Breads",
        "station": "Tandoor",
        "dietary": "Vegan",
        "spice_level": "None",
        "allergens": "Gluten",
        "prep_time_mins": 6,
        "price": 45.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 0,
        "description": "Crisp whole-wheat flatbread baked on the walls of our clay tandoor.",
    },
    {
        "id": "DISH-16",
        "name": "Fresh Lime Soda",
        "category": "Beverages",
        "station": "Beverage Bar",
        "dietary": "Vegan",
        "spice_level": "None",
        "allergens": "None",
        "prep_time_mins": 4,
        "price": 90.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 0,
        "description": "Chilled sparkling lime refresher—choose sweet, salted, or masala style.",
    },
    {
        "id": "DISH-17",
        "name": "Mango Lassi",
        "category": "Beverages",
        "station": "Beverage Bar",
        "dietary": "Veg",
        "spice_level": "None",
        "allergens": "Dairy",
        "prep_time_mins": 5,
        "price": 140.0,
        "is_available": 1,
        "is_todays_special": 1,
        "customizable_spice": 0,
        "description": "Thick Alphonso mango yogurt smoothie finished with a pinch of cardamom.",
    },
    {
        "id": "DISH-18",
        "name": "Gulab Jamun",
        "category": "Desserts",
        "station": "Dessert Station",
        "dietary": "Veg",
        "spice_level": "None",
        "allergens": "Dairy, Gluten, Nuts",
        "prep_time_mins": 6,
        "price": 130.0,
        "is_available": 1,
        "is_todays_special": 0,
        "customizable_spice": 0,
        "description": "Warm milk-solid dumplings soaked in rose-cardamom sugar syrup, garnished with pistachios.",
    },
]

SEED_POLICIES: list[dict[str, str]] = [
    {
        "topic": "billing_and_taxes",
        "title": "Billing, GST & Packaging Policy",
        "details": (
            "All menu prices are in INR (₹) excluding taxes. A standard 5% GST applies to all dine-in and takeaway orders. "
            "Bob Restaurant charges 0% mandatory service charge. Takeaway orders include a flat ₹20 eco-friendly leak-proof packaging fee."
        ),
    },
    {
        "topic": "allergens_and_dietary",
        "title": "Allergens & Dietary Customization Policy",
        "details": (
            "Veg, Vegan, and Non-Veg items are prepared in dedicated sections with separate utensils. "
            "Guests with Dairy, Nut, Gluten, or Shellfish allergies should verify dish allergens before ordering; "
            "spice levels (Mild, Medium, Spicy, Extra Spicy) can be customized for most curries, starters, and biryanis."
        ),
    },
    {
        "topic": "ordering_and_cancellation",
        "title": "Order Confirmation & Cancellation Policy",
        "details": (
            "Confirmed orders are dispatched immediately as Kitchen Order Tickets (KOT) to the kitchen stations. "
            "Orders can be cancelled or modified only while in CONFIRMED status before cooking begins (PREPARING)."
        ),
    },
    {
        "topic": "hours_and_tables",
        "title": "Hours & Dine-In / Takeaway Service",
        "details": (
            "Open daily from 11:30 AM to 11:00 PM. Dine-in tables (T-01 through T-20) receive table-side service directly from the kitchen; "
            "Takeaway orders are picked up at the Express Counter using your Order ID (e.g., ORD-1001)."
        ),
    },
    {
        "topic": "discounts_and_offers",
        "title": "Discounts, Offers & Pricing Policy",
        "details": (
            "Bob Restaurant follows transparent everyday pricing with 0% mandatory service charge. "
            "There are no active coupon or percentage discounts today, though our Chef's Specials are highlighted on today's menu."
        ),
    },
]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat()


def resolve_db_path(db_path: Path | str | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("BALU_DB_PATH")
    if env_path:
        return Path(env_path)
    return settings.db_path


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None, seed: bool = True) -> None:
    """Create database schema and optionally populate initial restaurant menu, policies, and sample orders."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS menu_items (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                station TEXT NOT NULL,
                dietary TEXT NOT NULL,
                spice_level TEXT NOT NULL,
                allergens TEXT NOT NULL,
                prep_time_mins INTEGER NOT NULL,
                price REAL NOT NULL,
                is_available INTEGER NOT NULL DEFAULT 1,
                is_todays_special INTEGER NOT NULL DEFAULT 0,
                customizable_spice INTEGER NOT NULL DEFAULT 1,
                description TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS restaurant_policies (
                topic TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                details TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                order_type TEXT NOT NULL,
                table_number TEXT,
                guest_name TEXT NOT NULL,
                status TEXT NOT NULL,
                subtotal REAL NOT NULL,
                gst_amount REAL NOT NULL,
                packaging_fee REAL NOT NULL,
                total_amount REAL NOT NULL,
                estimated_prep_mins INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                estimated_ready_at TEXT NOT NULL,
                served_at TEXT DEFAULT '',
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS order_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
                dish_id TEXT NOT NULL,
                dish_name TEXT NOT NULL,
                station TEXT NOT NULL,
                dietary TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                unit_price REAL NOT NULL,
                line_total REAL NOT NULL,
                spice_preference TEXT DEFAULT 'Standard',
                special_instructions TEXT DEFAULT '',
                prep_time_mins INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS kitchen_tickets (
                kot_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
                station TEXT NOT NULL,
                ticket_status TEXT NOT NULL,
                items_summary TEXT NOT NULL,
                estimated_prep_mins INTEGER NOT NULL,
                dispatched_at TEXT NOT NULL
            );
            """
        )

        existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(orders)").fetchall()}
        if "served_at" not in existing_cols:
            conn.execute("ALTER TABLE orders ADD COLUMN served_at TEXT DEFAULT ''")

        if not seed:
            return

        existing_menu = conn.execute("SELECT COUNT(*) FROM menu_items").fetchone()[0]
        if existing_menu == 0:
            conn.executemany(
                """
                INSERT INTO menu_items (
                    id, name, category, station, dietary, spice_level, allergens,
                    prep_time_mins, price, is_available, is_todays_special, customizable_spice, description
                ) VALUES (
                    :id, :name, :category, :station, :dietary, :spice_level, :allergens,
                    :prep_time_mins, :price, :is_available, :is_todays_special, :customizable_spice, :description
                )
                """,
                SEED_MENU,
            )

        conn.executemany(
            "INSERT OR IGNORE INTO restaurant_policies (topic, title, details) VALUES (:topic, :title, :details)",
            SEED_POLICIES,
        )

        existing_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        if existing_orders == 0:
            _seed_sample_orders(conn)


def _seed_sample_orders(conn: sqlite3.Connection) -> None:
    """Seed two active sample orders so guests and staff can immediately inspect live status & KOTs."""
    now = _utc_now()
    # Sample Order 1: Dine-in at T-02, currently PREPARING
    o1_created = now - timedelta(minutes=8)
    o1_ready = o1_created + timedelta(minutes=20)
    conn.execute(
        """
        INSERT INTO orders (
            order_id, order_type, table_number, guest_name, status,
            subtotal, gst_amount, packaging_fee, total_amount, estimated_prep_mins,
            created_at, updated_at, estimated_ready_at, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "ORD-1001",
            "Dine-In",
            "T-02",
            "Aarav",
            "PREPARING",
            730.0,
            36.5,
            0.0,
            766.5,
            20,
            _iso(o1_created),
            _iso(now - timedelta(minutes=3)),
            _iso(o1_ready),
            "Less oil on Paneer Butter Masala",
        ),
    )
    conn.executemany(
        """
        INSERT INTO order_items (
            order_id, dish_id, dish_name, station, dietary, quantity,
            unit_price, line_total, spice_preference, special_instructions, prep_time_mins
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("ORD-1001", "DISH-01", "Paneer Tikka", "Tandoor", "Veg", 1, 260.0, 260.0, "Medium", "", 14),
            ("ORD-1001", "DISH-06", "Paneer Butter Masala", "Curry Kitchen", "Veg", 1, 320.0, 320.0, "Mild", "Less oil", 18),
            ("ORD-1001", "DISH-14", "Garlic Naan", "Tandoor", "Veg", 2, 75.0, 150.0, "Standard", "", 7),
        ],
    )
    conn.executemany(
        """
        INSERT INTO kitchen_tickets (
            kot_id, order_id, station, ticket_status, items_summary, estimated_prep_mins, dispatched_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("KOT-1001-1", "ORD-1001", "Tandoor", "COOKING", "1x Paneer Tikka (Medium), 2x Garlic Naan", 14, _iso(o1_created)),
            ("KOT-1001-2", "ORD-1001", "Curry Kitchen", "COOKING", "1x Paneer Butter Masala (Mild - Less oil)", 18, _iso(o1_created)),
        ],
    )

    # Sample Order 2: Takeaway, currently READY
    o2_created = now - timedelta(minutes=22)
    o2_ready = now - timedelta(minutes=1)
    conn.execute(
        """
        INSERT INTO orders (
            order_id, order_type, table_number, guest_name, status,
            subtotal, gst_amount, packaging_fee, total_amount, estimated_prep_mins,
            created_at, updated_at, estimated_ready_at, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "ORD-1002",
            "Takeaway",
            None,
            "Priya",
            "READY",
            460.0,
            23.0,
            20.0,
            503.0,
            22,
            _iso(o2_created),
            _iso(o2_ready),
            _iso(o2_ready),
            "Pack raita separately",
        ),
    )
    conn.executemany(
        """
        INSERT INTO order_items (
            order_id, dish_id, dish_name, station, dietary, quantity,
            unit_price, line_total, spice_preference, special_instructions, prep_time_mins
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("ORD-1002", "DISH-12", "Bob Special Chicken Dum Biryani", "Biryani Counter", "Non-Veg", 1, 370.0, 370.0, "Spicy", "Raita separate", 22),
            ("ORD-1002", "DISH-16", "Fresh Lime Soda", "Beverage Bar", "Vegan", 1, 90.0, 90.0, "Standard", "Salted", 4),
        ],
    )
    conn.executemany(
        """
        INSERT INTO kitchen_tickets (
            kot_id, order_id, station, ticket_status, items_summary, estimated_prep_mins, dispatched_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("KOT-1002-1", "ORD-1002", "Biryani Counter", "READY", "1x Bob Special Chicken Dum Biryani (Spicy)", 22, _iso(o2_created)),
            ("KOT-1002-2", "ORD-1002", "Beverage Bar", "READY", "1x Fresh Lime Soda (Salted)", 4, _iso(o2_created)),
        ],
    )


def generate_next_order_id(conn: sqlite3.Connection) -> str:
    rows = conn.execute("SELECT order_id FROM orders").fetchall()
    max_num = 1000
    for row in rows:
        oid = str(row["order_id"])
        if oid.startswith("ORD-"):
            try:
                num = int(oid.split("-", 1)[1])
                if num > max_num:
                    max_num = num
            except ValueError:
                pass
    return f"ORD-{max_num + 1}"


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None
