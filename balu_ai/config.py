"""Configuration settings for ServePilot — Bob Restaurant AI Waiter."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    restaurant_name: str = "Bob Restaurant"
    currency_symbol: str = "₹"
    gst_rate: float = 0.05  # 5% GST on restaurant food
    takeaway_packaging_fee: float = 20.0  # Flat ₹20 eco-friendly packaging fee for Takeaway
    dine_in_service_charge_rate: float = 0.0  # 0% mandatory service charge (guest-friendly policy)
    db_path: Path = Path(os.getenv("BALU_DB_PATH", str(BASE_DIR / "balu_restaurant.db")))
    google_api_key: str = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
    groq_api_key: str = os.getenv("GROQ_API_KEY") or ""
    gemini_model: str = os.getenv("BALU_LLM_MODEL", "gemini-2.5-flash")
    groq_model: str = os.getenv("BALU_GROQ_MODEL", "llama-3.3-70b-versatile")

    @property
    def active_llm_provider(self) -> str:
        if self.google_api_key.strip():
            return "google_genai"
        if self.groq_api_key.strip():
            return "groq"
        return "offline_rule_agent"


settings = Settings()
