"""Налаштування DeepSeek, пошуку, LangSmith і структурованої відповіді."""

from __future__ import annotations

import os
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_openai import ChatOpenAI

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_PROJECT = "hw3-mas-travel"


def load_env_file() -> None:
    """Підхоплює .env, не перезаписуючи вже задані змінні оточення."""
    path = Path(__file__).resolve().parent / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value
    # Без ключа LangSmith не намагається слати traces і не сипле 401 у тестах.
    if not os.environ.get("LANGSMITH_API_KEY"):
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"


def _chat_root(base_url: str) -> str:
    """Прибирає кінцевий /v1, щоб адреса tools не подвоїлась."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root


def get_settings() -> dict[str, str]:
    """Читає ключ моделі, адресу DeepSeek, пошук і параметри LangSmith."""
    load_env_file()
    base_url = os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    search_base = os.environ.get("SEARCH_BASE_URL", "").strip()
    if not search_base:
        search_base = f"{_chat_root(base_url)}/v1/tools"
    return {
        "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
        "base_url": base_url,
        "model": os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL),
        "search_base_url": search_base.rstrip("/"),
        "langsmith_api_key": os.environ.get("LANGSMITH_API_KEY", ""),
        "langsmith_tracing": os.environ.get("LANGSMITH_TRACING", ""),
        "langsmith_project": os.environ.get("LANGSMITH_PROJECT", DEFAULT_PROJECT),
        "langsmith_endpoint": os.environ.get(
            "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"
        ),
    }


class TokenMeter(BaseCallbackHandler):
    """Збирає prompt/completion токени з усіх викликів моделі."""

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:  # noqa: ARG002
        usage = (response.llm_output or {}).get("token_usage") or {}
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        if not (prompt or completion):
            for generations in response.generations:
                for generation in generations:
                    message = getattr(generation, "message", None)
                    meta = getattr(message, "usage_metadata", None) or {}
                    prompt += int(meta.get("input_tokens") or meta.get("prompt_tokens") or 0)
                    completion += int(
                        meta.get("output_tokens") or meta.get("completion_tokens") or 0
                    )
        if prompt or completion:
            self.calls += 1
            self.prompt_tokens += prompt
            self.completion_tokens += completion

    def snapshot(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "llm_calls": self.calls,
        }


def build_llm(temperature: float = 0, callbacks: list | None = None) -> ChatOpenAI:
    """OpenAI-сумісний клієнт DeepSeek.

    Thinking у deepseek-flash увімкнений за замовчуванням і відхиляє
    примусовий tool_choice, без якого не працює structured output.
    """
    settings = get_settings()
    return ChatOpenAI(
        model=settings["model"],
        api_key=settings["api_key"] or "missing",
        base_url=settings["base_url"],
        temperature=temperature,
        extra_body={"thinking": {"type": "disabled"}},
        callbacks=callbacks or [],
    )


def llm_model_name(llm: object) -> str:
    return str(
        getattr(llm, "model_name", None)
        or getattr(llm, "model", None)
        or get_settings()["model"]
    )


def invoke_structured(llm: object, schema: type, messages: list):
    """Спершу function calling. Якщо провайдер його відхиляє, пробує json schema."""
    errors: list[str] = []
    for kwargs in ({"method": "function_calling"}, {}):
        try:
            structured = llm.with_structured_output(schema, **kwargs)
            return structured.invoke(messages)
        except Exception as exc:  # noqa: BLE001 — другий метод лише після відмови першого
            label = kwargs.get("method", "json_schema")
            errors.append(f"{label}: {exc}")
    raise RuntimeError("Не вдалося зібрати структуровану відповідь. " + " | ".join(errors))


def has_api_key() -> bool:
    """Чи є ключ DeepSeek для живих прогонів."""
    return bool(get_settings()["api_key"])
