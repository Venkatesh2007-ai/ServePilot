"""Interactive Terminal CLI for ServePilot — Bob Restaurant AI Waiter."""

from __future__ import annotations

import uuid

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from balu_ai.database import init_db
from balu_ai.graph import BaluWaiterService
from balu_ai.llm import get_active_provider

console = Console()

AGENT_LABELS = {
    "menu_agent": ("Menu & Policy Agent", "green"),
    "order_agent": ("Order & Kitchen Agent", "yellow"),
    "status_agent": ("Order Status Agent", "cyan"),
    "supervisor": ("Supervisor Router", "magenta"),
}


def main() -> None:
    init_db(seed=True)
    service = BaluWaiterService()
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    provider = get_active_provider()

    console.print(
        Panel.fit(
            f"[bold gold1]ServePilot · Bob Restaurant — AI Table-Side Waiter[/bold gold1]\n"
            f"Mode: [cyan]{provider}[/cyan] | Session: [dim]{thread_id}[/dim]\n"
            f"Type your request (or [bold]exit[/bold] to quit).\n"
            f"Try: [italic]'What veg starters have no nuts?'[/italic], "
            f"[italic]'Order 2 Paneer Tikka and 2 Garlic Naan for Table 4'[/italic], "
            f"[italic]'What is the status of ORD-1001?'[/italic]",
            border_style="gold1",
        )
    )

    while True:
        try:
            user_input = console.input("\n[bold white]Guest > [/bold white]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Thank you for visiting Bob Restaurant![/dim]")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "bye"):
            console.print("[dim]Thank you for visiting Bob Restaurant![/dim]")
            break

        resp = service.chat(message=user_input, thread_id=thread_id)
        label, color = AGENT_LABELS.get(resp["agent"], ("AI Waiter", "blue"))
        tools_used = ", ".join(ev["tool"] for ev in resp.get("tool_events", [])) or "none"

        console.print(
            Panel(
                Markdown(resp["reply"]),
                title=f"[bold {color}]{label}[/bold {color}] [dim](tools: {tools_used})[/dim]",
                border_style=color,
            )
        )


if __name__ == "__main__":
    main()
