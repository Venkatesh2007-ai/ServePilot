# ServePilot — Bob Restaurant AI Waiter (LangGraph Multi-Agent System)

**ServePilot** is an intelligent, multi-agent table-side & takeaway assistant for **Bob Restaurant**, built with **LangGraph**, **LangChain Tools**, **SQLite**, and **FastAPI** to eliminate guest wait times during peak dining hours.

## Multi-Agent Architecture

- **Supervisor Router (`supervisor`)**: Classifies guest queries in real time while preserving session context (`table_number`, `order_type`, `draft_items`, `last_order_id`) and routes to the right specialist agent.
- **Menu & Policy Agent (`menu_agent`)**: Answers live questions about today's available dishes, Veg/Vegan/Non-Veg options, spice levels, allergen details, estimated prep times, today's specials, and restaurant policies (`search_menu`, `get_dish_details`, `get_restaurant_policies`).
- **Order Taking & Kitchen Dispatch Agent (`order_agent`)**: Builds Dine-In and Takeaway orders, validates live dish availability, calculates accurate itemized bills (subtotal + 5% GST + ₹20 Takeaway packaging fee), and sends confirmed orders directly to kitchen stations as Kitchen Order Tickets (`KOT`) (`calculate_bill_preview`, `place_kitchen_order`, `cancel_order`).
- **Order Status & Ordered Details Agent (`status_agent`)**: Retrieves live order status (`CONFIRMED`, `PREPARING`, `READY`, `SERVED`, `CANCELLED`), station-by-station KOT progress, remaining ETA, full ordered item details, and itemized bill summary (`get_order_status`, `list_active_orders`).

## Quick Start

### 1. Run Automated Tests
```powershell
pytest -v
```

### 2. Run the Guest & Kitchen Manager Portals
```powershell
uvicorn server:app --reload
```
- **Guest Table-Side AI Waiter:** `http://127.0.0.1:8000/` (chat with Menu, Order & Status agents, browse live menu, and track your table's order status)
- **Kitchen Manager KOT Board:** `http://127.0.0.1:8000/kitchen` (monitor station KOTs, live table occupancy `T-01`–`T-10`, edit menu & stock in real time, and update order status: `CONFIRMED` → `PREPARING` → `READY` → `SERVED`)
- **Live Agent Orchestration:** `http://127.0.0.1:8000/workflow` (real-time horizontal LangGraph execution flow & path inspector)

### 3. Run the Terminal CLI
```powershell
python cli.py
```

### 4. Optional Cloud LLM Configuration
By default, the system runs out-of-the-box in **Offline Smart Waiter Mode** using the exact same LangGraph graph and SQLite tools. To use **Google Gemini** or **Groq**, copy `.env.example` to `.env` and set `GOOGLE_API_KEY` or `GROQ_API_KEY`.
