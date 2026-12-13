"""LLM provider factory supporting Google Gemini, Groq, and Offline Smart Waiter mode."""

from __future__ import annotations

import os
from typing import Any

from balu_ai.config import settings


def get_active_provider() -> str:
    if os.getenv("GOOGLE_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip():
        return "google_genai"
    if os.getenv("GROQ_API_KEY", "").strip():
        return "groq"
    return "offline_rule_agent"


def get_chat_model(temperature: float = 0.1) -> Any | None:
    """Return a configured LangChain chat model, or None when running in offline mode."""
    provider = get_active_provider()
    if provider == "google_genai":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        return ChatGoogleGenerativeAI(
            model=os.getenv("BALU_LLM_MODEL", settings.gemini_model),
            google_api_key=api_key,
            temperature=temperature,
        )
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("BALU_GROQ_MODEL", settings.groq_model),
            groq_api_key=os.getenv("GROQ_API_KEY"),
            temperature=temperature,
        )
    return None
