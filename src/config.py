"""Configuration + environment loading + secret-safe logging."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config or {}


def load_env(path: str | Path | None = None) -> None:
    """Load .env into os.environ (no-op if python-dotenv missing)."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        logger.warning("python-dotenv not installed — relying on process env only")
        return
    env_path = Path(path) if path else ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def ensure_dirs(config: dict) -> None:
    paths = config.get("paths", {})
    for key in ("data_dir", "models_dir", "logs_dir"):
        d = ROOT / paths.get(key, key.replace("_dir", ""))
        d.mkdir(parents=True, exist_ok=True)


def setup_safe_logging(level: str = "INFO") -> None:
    """Configure loguru so no secret value is ever written to a sink."""
    from src.secrets import redact_text

    def _patch(record):
        try:
            record["message"] = redact_text(record["message"])
        except Exception:
            pass

    logger.remove()
    logger.configure(patcher=_patch)
    logger.add(sys.stderr, level=level, backtrace=False, diagnose=False)
