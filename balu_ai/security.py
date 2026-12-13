"""Table-session security: HMAC-signed table QR tokens and table-lock helpers."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets

from balu_ai.tools.order_tools import normalize_table_number

_DEFAULT_SECRET = os.getenv("BALU_TABLE_SECRET") or secrets.token_hex(32)


def _get_secret() -> bytes:
    val = os.getenv("BALU_TABLE_SECRET")
    if val:
        return val.encode("utf-8")
    return _DEFAULT_SECRET.encode("utf-8")


def sign_table_token(table_number: str) -> str:
    """Create a short HMAC-SHA256 signature binding a table number to its QR link."""
    tnum = normalize_table_number(table_number)
    if not tnum:
        raise ValueError("Cannot sign an empty table number")
    digest = hmac.new(_get_secret(), tnum.encode("utf-8"), hashlib.sha256).hexdigest()
    return digest[:24]


def verify_table_token(table_number: str, token: str) -> bool:
    """Constant-time verification of a table's HMAC QR token."""
    tnum = normalize_table_number(table_number)
    if not tnum or not token:
        return False
    expected = sign_table_token(tnum)
    return hmac.compare_digest(expected, token.strip())
