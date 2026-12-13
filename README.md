# ServePilot — Bob Restaurant AI Waiter (LangGraph Multi-Agent System)

**ServePilot** is an intelligent, multi-agent table-side & takeaway restaurant assistant for **Bob Restaurant**, built with **LangGraph**, **LangChain Tools**, **SQLite**, and **FastAPI** to eliminate guest wait times and streamline kitchen operations during peak dining hours.

---

## Problem Statement

During peak dining hours, restaurants face bottlenecks across guest ordering, real-time stock visibility, and kitchen coordination:
- Guests wait for staff to check dish availability, dietary/allergen details, spice levels, and prep times.
- Sold-out items mid-service cause order friction when menus aren't updated in real time.
- Guests lack live ETA/status visibility, while kitchen managers need a unified view of Kitchen Order Tickets (KOTs), table occupancy, and order progression.

---

## Key Features

### 1. Guest Table-Side AI Waiter (`/`)
- **Multi-Agent Conversational Assistant:** Grouped **Menu** & **Order** quick-action chips, animated typing indicator, and concise intent-focused responses.
- **Multi-Item Order Cart:** Add multiple dishes from the Live Menu (`+ Order`), adjust quantities with `−`/`+` steppers, and send all items in a single query.
- **One-Click Order Confirmation:** Inline **`✓ Confirm & Send to Kitchen`** button appears directly on bill previews.
- **Live Menu & Order Tracker:** Auto-refreshes every 4 seconds, disables `SOLD OUT` items in real time, and displays a 4-step order progress bar (`CONFIRMED` → `PREPARING` → `READY` → `SERVED`).
- **HMAC-Signed Table QR Locking:** Prevents table spoofing by locking guest sessions to their verified table token.

### 2. Kitchen Manager Portal (`/kitchen`)
- **Live KOT Board:** Station-level Kitchen Order Tickets (`Tandoor`, `Curry Kitchen`, `Biryani Counter`, `Beverage Bar`, `Dessert Station`) with KPIs and one-click status advancement.
- **Live Table Occupancy (`T-01`–`T-10`):** Displays `OCCUPIED` vs `FREE` tables in real time as Dine-In orders are placed and served, with click-to-filter support.
- **Real-Time Menu & Stock Manager:** One-click **Mark Out of Stock / Mark In Stock**, inline dish editing (price, prep time, station, spice, description, Chef's Special), and **Add New Dish** form—immediately synced to the AI Waiter and Guest Menu.

### 3. Live Agent Orchestration Monitor (`/workflow`)
- Horizontal left-to-right **LangGraph** topology view with real-time path highlighting, tool execution badges, and a clickable **Recent Runs** trace inspector.

---

## Multi-Agent Architecture

```mermaid
flowchart LR
    Guest["Guest (/api/chat)"] --> Sup["supervisor_node"]
    Sup -->|"menu_agent"| Menu["menu_agent_node"]
    Sup -->|"order_agent"| Order["order_agent_node"]
    Sup -->|"status_agent"| Status["status_agent_node"]
    Menu <--> MenuTools["search_menu · get_dish_details · get_restaurant_policies"]
    Order <--> OrderTools["calculate_bill_preview · place_kitchen_order · cancel_order"]
    Status <--> StatusTools["get_order_status · list_active_orders"]
```

- **Supervisor Router (`supervisor`)**: Classifies guest queries (including typo-tolerant confirmation detection), enforces HMAC table-locking, and routes to the right specialist agent.
- **Menu & Policy Agent (`menu_agent`)**: Answers live questions about available/out-of-stock dishes, Veg/Vegan/Non-Veg options, spice levels, allergens, prep times, specials, and restaurant policies.
- **Order & Kitchen Dispatch Agent (`order_agent`)**: Builds Dine-In & Takeaway orders, validates live stock, suggests category-matched swaps for sold-out items, computes itemized bills (subtotal + 5% GST + ₹20 Takeaway packaging fee), and dispatches station KOTs.
- **Order Status Agent (`status_agent`)**: Reports concise waiting time, Kitchen ETA, live status, and station KOT progress.

---

## API Endpoints

- `GET /` — Guest Table-Side AI Waiter UI
- `GET /kitchen` — Kitchen Manager KOT Board, Table Occupancy & Menu/Stock Manager
- `GET /workflow` — Live Agent Orchestration UI
- `GET /api/health` — Health check & active LLM mode
- `POST /api/chat` — Multi-agent chat endpoint
- `GET /api/menu`, `PATCH /api/menu/{dish_id}`, `POST /api/menu` — Live menu read, stock/price edits & dish creation
- `GET /api/orders`, `POST /api/orders/{order_id}/status` — Order & KOT listing and status updates
- `GET /api/tables/links`, `GET /api/tables/verify`, `GET /api/tables/status` — Signed table QR links & live table occupancy
- `GET /api/workflow` — LangGraph topology & recent execution traces

---

## Project Structure

```text
├── balu_ai/
│   ├── config.py             # App & restaurant settings
│   ├── database.py           # SQLite schema & seed data
│   ├── graph.py              # LangGraph multi-agent workflow & trace tracking
│   ├── llm.py                # Gemini / Groq / Offline provider selection
│   ├── offline_agent.py      # Built-in Smart Offline agent engine
│   ├── security.py           # HMAC table QR signing & verification
│   └── tools/
│       ├── menu_tools.py     # Menu search, dish details, policies & live edits
│       ├── order_tools.py    # Bill preview, KOT dispatch & cancellation
│       └── status_tools.py   # Order status, ETA & wait-time tracking
├── static/
│   ├── index.html            # Guest Table-Side AI Waiter UI
│   ├── kitchen.html          # Kitchen Manager KOT, Table & Menu/Stock UI
│   └── workflow.html         # Live Agent Orchestration UI
├── tests/
│   ├── test_api.py
│   ├── test_database_and_tools.py
│   └── test_multi_agent_graph.py
├── cli.py                    # Interactive Rich Terminal CLI
├── server.py                 # FastAPI + Uvicorn server
└── requirements.txt
```

---

## Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run Automated Tests
```powershell
python -m pytest -v
```

### 3. Run the Web Portals
```powershell
python -m uvicorn server:app --reload
```
- **Guest Table-Side AI Waiter:** `http://127.0.0.1:8000/`
- **Kitchen Manager KOT Board:** `http://127.0.0.1:8000/kitchen`
- **Live Agent Orchestration:** `http://127.0.0.1:8000/workflow`

### 4. Run the Terminal CLI
```powershell
python cli.py
```

### 5. Optional Cloud LLM Configuration
By default, **ServePilot** runs out-of-the-box in **Offline Smart Waiter Mode** using the exact same LangGraph graph and SQLite tools. To use **Google Gemini** or **Groq**, copy `.env.example` to `.env` and set `GOOGLE_API_KEY` or `GROQ_API_KEY`.
