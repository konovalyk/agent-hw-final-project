"""Увімкнення LangSmith і локальний JSON-фрагмент trace."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from config import get_settings
from guardrails import redact_pii

ROOT = Path(__file__).resolve().parent
TRACE_DIR = ROOT / "traces"


def enable_tracing() -> dict[str, str]:
    """Вмикає LangSmith, якщо є ключ. Інакше лишає лише локальний журнал."""
    settings = get_settings()
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    key = settings["langsmith_api_key"]
    tracing_flag = (settings["langsmith_tracing"] or "").strip().lower()
    enabled = bool(key) and tracing_flag not in {"0", "false", "no", "off"}
    if enabled:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = key
        os.environ["LANGCHAIN_API_KEY"] = key
        os.environ["LANGSMITH_PROJECT"] = settings["langsmith_project"]
        os.environ["LANGCHAIN_PROJECT"] = settings["langsmith_project"]
        os.environ["LANGSMITH_ENDPOINT"] = settings["langsmith_endpoint"]
    else:
        os.environ.setdefault("LANGSMITH_TRACING", "false")
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
    return {
        "enabled": "true" if enabled else "false",
        "project": settings["langsmith_project"],
        "mode": "langsmith" if enabled else "local",
    }


def _sanitize(value):
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    return value


def save_trace(framework: str, payload: dict) -> Path:
    """Пише JSON-фрагмент прогону: вузли, tools і відповідь без PII."""
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = TRACE_DIR / f"{framework}-{stamp}.json"
    record = {
        "framework": framework,
        "saved_at": stamp,
        "tracing": enable_tracing(),
        "spans": _sanitize(payload),
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    latest = TRACE_DIR / f"{framework}-latest.json"
    latest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    return path
