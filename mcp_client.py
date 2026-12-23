"""Завантаження MCP tools через langchain-mcp-adapters і локальний запасний шлях."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from langchain_core.tools import StructuredTool

from mcp_server import (
    AttractionSearchInput,
    BookingConfirmInput,
    BookingIdInput,
    SearchBookingsInput,
    WeatherLookupInput,
    call_tool,
)

ROOT = Path(__file__).resolve().parent
MCP_SERVER = ROOT / "mcp_server.py"


def _run_local(name: str, **kwargs) -> str:
    return call_tool(name, kwargs)


def local_langchain_tools() -> list[StructuredTool]:
    """Ті самі 5 tools, що на FastMCP. Для тестів і коли stdio-клієнт недоступний."""

    def get_booking(booking_id: str) -> str:
        """Отримати бронь за ID BKG-XXX."""
        return _run_local("get_booking", booking_id=booking_id)

    def search_bookings(query: str) -> str:
        """Знайти броні за містом, готелем або ім'ям."""
        return _run_local("search_bookings", query=query)

    def weather_lookup(city: str, date: str) -> str:
        """Повернути mock-погоду міста на дату YYYY-MM-DD."""
        return _run_local("weather_lookup", city=city, date=date)

    def attraction_search(city: str, category: str) -> str:
        """Знайти визначні місця в каталозі."""
        return _run_local("attraction_search", city=city, category=category)

    def booking_confirm(hotel: str, dates: str, total_cost: float) -> str:
        """Підтвердити бронювання. Ризикова дія, потрібен HITL."""
        return _run_local(
            "booking_confirm", hotel=hotel, dates=dates, total_cost=total_cost
        )

    return [
        StructuredTool.from_function(
            func=get_booking,
            name="get_booking",
            description="Отримати бронь за ID BKG-XXX.",
            args_schema=BookingIdInput,
        ),
        StructuredTool.from_function(
            func=search_bookings,
            name="search_bookings",
            description="Знайти броні за містом, готелем або ім'ям мандрівника.",
            args_schema=SearchBookingsInput,
        ),
        StructuredTool.from_function(
            func=weather_lookup,
            name="weather_lookup",
            description="Повернути mock-погоду міста на дату YYYY-MM-DD.",
            args_schema=WeatherLookupInput,
        ),
        StructuredTool.from_function(
            func=attraction_search,
            name="attraction_search",
            description="Знайти визначні місця в каталозі.",
            args_schema=AttractionSearchInput,
        ),
        StructuredTool.from_function(
            func=booking_confirm,
            name="booking_confirm",
            description="Підтвердити бронювання готелю. Ризикова дія, потрібен HITL.",
            args_schema=BookingConfirmInput,
        ),
    ]


def _stdio_params() -> dict:
    return {
        "travel": {
            "command": sys.executable,
            "args": [str(MCP_SERVER)],
            "transport": "stdio",
        }
    }


async def _load_mcp_tools_async() -> list:
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(_stdio_params())
    tools = await client.get_tools()
    return list(tools)


def load_mcp_tools(*, prefer_mcp: bool = True) -> tuple[list, str]:
    """Повертає tools і джерело: mcp або local."""
    if prefer_mcp:
        try:
            tools = asyncio.run(_load_mcp_tools_async())
            if tools:
                return tools, "mcp"
        except Exception:
            pass
    return local_langchain_tools(), "local"


def _unwrap_tool_result(result: object) -> str:
    """Дістає текст із відповіді MCP adapter або звичайного tool."""
    if result is None:
        return ""
    if isinstance(result, str):
        text = result.strip()
        if text.startswith("[") and '"type"' in text and '"text"' in text:
            try:
                loaded = json.loads(text)
            except json.JSONDecodeError:
                return result
            return _unwrap_tool_result(loaded)
        return result
    if isinstance(result, dict):
        if "text" in result:
            return str(result["text"])
        return json.dumps(result, ensure_ascii=False)
    if isinstance(result, list):
        parts = [_unwrap_tool_result(item) for item in result]
        return "\n".join(part for part in parts if part)
    content = getattr(result, "content", None)
    if content is not None:
        return _unwrap_tool_result(content)
    return str(result)


def invoke_tool(tool, args: dict) -> str:
    """Синхронний виклик LangChain/MCP tool. MCP tools часто асинхронні."""
    try:
        result = tool.invoke(args)
    except NotImplementedError:
        result = asyncio.run(tool.ainvoke(args))
    except Exception:
        if hasattr(tool, "ainvoke"):
            result = asyncio.run(tool.ainvoke(args))
        else:
            raise
    if hasattr(result, "__await__"):
        result = asyncio.run(result)
    return _unwrap_tool_result(result)


def tools_by_name(tools: list) -> dict:
    return {getattr(item, "name", ""): item for item in tools}
