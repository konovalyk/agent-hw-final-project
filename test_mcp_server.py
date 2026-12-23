"""Unit tests для MCP Server. Запуск: python test_mcp_server.py"""

from __future__ import annotations

import asyncio
import json

from mcp_server import mcp, reset_store


async def call_tool(name: str, args: dict) -> str:
    """Хелпер: виклик MCP-tool у тестах."""
    result = await mcp.call_tool(name, args)
    blocks = result[0] if isinstance(result, tuple) else result
    if isinstance(blocks, list):
        first = blocks[0]
        return getattr(first, "text", str(first))
    return getattr(blocks, "text", str(blocks))


def _payload(raw: str) -> dict:
    return json.loads(raw)


async def main() -> None:
    reset_store()

    tools = await mcp.list_tools()
    names = {item.name for item in tools}
    expected = {
        "get_booking",
        "search_bookings",
        "weather_lookup",
        "attraction_search",
        "booking_confirm",
    }
    assert expected.issubset(names), names
    print("TEST 1 PASS — list_tools")

    data = _payload(await call_tool("get_booking", {"booking_id": "BKG-001"}))
    assert data["status"] == "ok" and data["data"]["id"] == "BKG-001"
    print("TEST 2 PASS — get_booking(BKG-001)")

    data = _payload(await call_tool("get_booking", {"booking_id": "BKG-999"}))
    assert data["status"] == "error"
    print("TEST 3 PASS — get_booking(BKG-999) → error")

    data = _payload(await call_tool("get_booking", {"booking_id": "001"}))
    assert data["status"] == "error"
    print("TEST 4 PASS — get_booking(invalid) → error")

    data = _payload(await call_tool("search_bookings", {"query": "Барселона"}))
    assert data["status"] == "ok" and data["data"]["count"] >= 1
    print("TEST 5 PASS — search_bookings(Барселона)")

    data = _payload(
        await call_tool("weather_lookup", {"city": "Барселона", "date": "2027-06-12"})
    )
    assert data["status"] == "ok" and data["data"]["temp_c"] == 28
    print("TEST 6 PASS — weather_lookup")

    data = _payload(
        await call_tool("attraction_search", {"city": "Барселона", "category": "any"})
    )
    assert data["status"] == "ok" and len(data["data"]["places"]) >= 1
    print("TEST 7 PASS — attraction_search")

    data = _payload(
        await call_tool(
            "booking_confirm",
            {"hotel": "Casa Camper", "dates": "2027-06-12..2027-06-14", "total_cost": 420},
        )
    )
    assert data["status"] == "ok" and data["data"]["confirmed"] is True
    print("TEST 8 PASS — booking_confirm(valid)")

    data = _payload(
        await call_tool(
            "booking_confirm",
            {"hotel": "X", "dates": "2027-06-12..2027-06-14", "total_cost": -1},
        )
    )
    assert data["status"] == "error"
    print("TEST 9 PASS — booking_confirm(invalid) → error")

    resources = await mcp.list_resources()
    uris = [str(getattr(item, "uri", item)) for item in resources]
    assert any("faq://travel" in uri for uri in uris)
    assert any("catalog://barcelona" in uri for uri in uris)
    print("TEST 10 PASS — list_resources")

    prompts = await mcp.list_prompts()
    assert "trip_reply" in [item.name for item in prompts]
    print("TEST 11 PASS — list_prompts contains trip_reply")

    print("\nAll MCP unit tests passed!")
    reset_store()


if __name__ == "__main__":
    asyncio.run(main())
