"""Secret handling: never log or serialize raw credentials.

All exchange keys / private keys live in .env (which must be git-ignored).
This module centralises reading them and redacting them from logs and dumps.
"""

from __future__ import annotations

import os
import re

# Env var names that hold secrets. Values are redacted from any log/dump.
SECRET_ENV_VARS = (
    "BINANCE_API_KEY",
    "BINANCE_API_SECRET",
    "HYPERLIQUID_PRIVATE_KEY",
)

# Non-secret-but-sensitive (addresses): masked, not fully redacted.
ADDRESS_ENV_VARS = (
    "HYPERLIQUID_MASTER_ADDRESS",
    "HYPERLIQUID_WALLET_ADDRESS",
)


def is_secret_configured(name: str) -> bool:
    val = os.getenv(name, "").strip()
    if not val:
        return False
    # treat obvious placeholders as unconfigured
    lowered = val.lower()
    placeholders = ("your_", "changeme", "0x...", "<", "xxx", "placeholder")
    return not any(p in lowered for p in placeholders)


def credentials_status() -> dict:
    """Boolean map of whether each secret is present (never the value)."""
    return {name: is_secret_configured(name) for name in SECRET_ENV_VARS}


def get_wallet_address() -> str | None:
    """Master (funded) wallet address used to query HL state."""
    for name in ADDRESS_ENV_VARS:
        val = os.getenv(name, "").strip()
        if val and is_secret_configured(name):
            return val
    return None


def mask_wallet(addr: str | None) -> str:
    if not addr:
        return "<none>"
    addr = addr.strip()
    if len(addr) <= 10:
        return "0x****"
    return f"{addr[:6]}…{addr[-4:]}"


def _secret_values() -> list[str]:
    vals = []
    for name in SECRET_ENV_VARS:
        v = os.getenv(name, "").strip()
        if v:
            vals.append(v)
    return vals


def redact_text(text: str) -> str:
    """Remove any known secret value + wallet-like / key-like tokens from text."""
    if not text:
        return text
    out = text
    for v in _secret_values():
        if v:
            out = out.replace(v, "***REDACTED***")
    # hex private keys / addresses (0x + 40 or 64 hex)
    out = re.sub(r"0x[a-fA-F0-9]{40,64}", "0x***REDACTED***", out)
    # long base64-ish api keys
    out = re.sub(r"[A-Za-z0-9]{48,}", "***REDACTED***", out)
    return out


def redact_dict(obj):
    """Recursively redact secrets from a dict/list structure."""
    if isinstance(obj, dict):
        clean = {}
        for k, v in obj.items():
            if any(s.lower() in str(k).lower() for s in ("private", "secret", "api_key", "apikey", "password")):
                clean[k] = "***REDACTED***"
            else:
                clean[k] = redact_dict(v)
        return clean
    if isinstance(obj, (list, tuple)):
        return [redact_dict(x) for x in obj]
    if isinstance(obj, str):
        return redact_text(obj)
    return obj
