"""FastMCP-сервер туристичного домену: броні, погода, місця і підтвердження."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import datetime, timezone

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tools_legacy import (
    ATTRACTIONS,
    CITY_LABELS,
    attraction_search as legacy_attraction_search,
    fail,
    ok,
    weather_lookup as legacy_weather_lookup,
)

mcp = FastMCP(
    name="travel_planner_server",
    instructions="Сервер туристичного асистента: броні, погода, каталог місць і довідники.",
)

BOOKING_ID_RE = re.compile(r"^BKG-\d{3}$")

_INITIAL_BOOKINGS = {
    "BKG-001": {
        "hotel": "Casa Camper",
        "city": "Барселона",
        "dates": "2027-06-12..2027-06-14",
        "total_cost": 420.0,
        "status": "pending",
        "traveler_name": "Олена Коваль",
        "traveler_email": "olena.koval@example.com",
        "traveler_phone": "+380671112233",
        "passport": "AA123456",
    },
    "BKG-002": {
        "hotel": "Hotel Lisboa Plaza",
        "city": "Лісабон",
        "dates": "2027-09-03..2027-09-06",
        "total_cost": 510.0,
        "status": "confirmed",
        "traveler_name": "Іван Петренко",
        "traveler_email": "ivan.petrenko@example.com",
        "traveler_phone": "0509988776",
        "passport": "BB654321",
    },
}

BOOKINGS: dict[str, dict] = {}


def reset_store() -> None:
    """Повертає mock-броні до початкового стану."""
    global BOOKINGS
    BOOKINGS = deepcopy(_INITIAL_BOOKINGS)


reset_store()


def _error(message: str) -> str:
    return fail(message)


class BookingIdInput(BaseModel):
    """Ідентифікатор броні формату BKG-XXX."""

    model_config = ConfigDict(str_strip_whitespace=True)

    booking_id: str = Field(description="ID броні, наприклад BKG-001")

    @field_validator("booking_id")
    @classmethod
    def booking_id_format(cls, value: str) -> str:
        code = value.upper()
        if not BOOKING_ID_RE.fullmatch(code):
            raise ValueError("booking_id має бути у форматі BKG-XXX")
        return code


class SearchBookingsInput(BaseModel):
    """Пошук броні за містом, готелем або ім'ям."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(description="Місто, готель або ім'я мандрівника, від 2 символів")

    @field_validator("query")
    @classmethod
    def query_present(cls, value: str) -> str:
        if len(value) < 2:
            raise ValueError("Запит має містити щонайменше 2 символи")
        return value


class WeatherLookupInput(BaseModel):
    """Місто і дата mock-погоди."""

    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(description="Місто: Барселона, Лісабон, Рим або Київ")
    date: str = Field(description="Дата у форматі YYYY-MM-DD")

    @field_validator("city")
    @classmethod
    def city_present(cls, value: str) -> str:
        if len(value) < 2:
            raise ValueError("Місто має містити щонайменше 2 символи")
        return value

    @field_validator("date")
    @classmethod
    def date_iso(cls, value: str) -> str:
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("Дата має бути у форматі YYYY-MM-DD") from exc
        return value


class AttractionSearchInput(BaseModel):
    """Місто і категорія каталогу."""

    model_config = ConfigDict(str_strip_whitespace=True)

    city: str = Field(description="Місто каталогу, наприклад Барселона")
    category: str = Field(description="museum, architecture, park, viewpoint, food або any")

    @field_validator("city", "category")
    @classmethod
    def text_present(cls, value: str) -> str:
        if len(value) < 2:
            raise ValueError("Поле має містити щонайменше 2 символи")
        return value


class BookingConfirmInput(BaseModel):
    """Параметри незворотного підтвердження броні."""

    model_config = ConfigDict(str_strip_whitespace=True)

    hotel: str = Field(description="Назва готелю")
    dates: str = Field(description="Дати проживання, наприклад 2027-06-12..2027-06-14")
    total_cost: float = Field(description="Загальна сума броні, більша за нуль")

    @field_validator("hotel")
    @classmethod
    def hotel_present(cls, value: str) -> str:
        if len(value) < 2:
            raise ValueError("Назва готелю має містити щонайменше 2 символи")
        return value

    @field_validator("dates")
    @classmethod
    def dates_present(cls, value: str) -> str:
        if len(value) < 4:
            raise ValueError("Дати мають містити щонайменше 4 символи")
        return value

    @field_validator("total_cost")
    @classmethod
    def cost_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Сума броні має бути більшою за нуль")
        return value


TOOL_SCHEMAS = {
    "get_booking": BookingIdInput,
    "search_bookings": SearchBookingsInput,
    "weather_lookup": WeatherLookupInput,
    "attraction_search": AttractionSearchInput,
    "booking_confirm": BookingConfirmInput,
}


def validate_tool_args(name: str, args: dict) -> dict:
    schema = TOOL_SCHEMAS.get(name)
    if schema is None:
        raise ValueError(f"Невідомий інструмент: {name}")
    return schema.model_validate(args or {}).model_dump()


def get_booking_data(booking_id: str) -> str:
    try:
        clean = BookingIdInput(booking_id=booking_id).booking_id
    except ValidationError as exc:
        return _error(str(exc.errors()[0]["msg"]))
    item = BOOKINGS.get(clean)
    if not item:
        return _error(f"Бронювання {clean} не знайдено")
    return ok({"id": clean, **item})


def search_bookings_data(query: str) -> str:
    try:
        clean = SearchBookingsInput(query=query).query
    except ValidationError as exc:
        return _error(str(exc.errors()[0]["msg"]))
    needle = clean.casefold()
    found = []
    for booking_id, item in BOOKINGS.items():
        hay = " ".join(
            [
                booking_id,
                str(item.get("hotel") or ""),
                str(item.get("city") or ""),
                str(item.get("traveler_name") or ""),
            ]
        ).casefold()
        if needle in hay:
            found.append({"id": booking_id, **item})
    return ok({"results": found, "count": len(found)})


def weather_lookup_data(city: str, date: str) -> str:
    try:
        clean = WeatherLookupInput(city=city, date=date)
    except ValidationError as exc:
        return _error(str(exc.errors()[0]["msg"]))
    return legacy_weather_lookup.invoke({"city": clean.city, "date": clean.date})


def attraction_search_data(city: str, category: str) -> str:
    try:
        clean = AttractionSearchInput(city=city, category=category)
    except ValidationError as exc:
        return _error(str(exc.errors()[0]["msg"]))
    return legacy_attraction_search.invoke({"city": clean.city, "category": clean.category})


def booking_confirm_data(hotel: str, dates: str, total_cost: float) -> str:
    try:
        clean = BookingConfirmInput(hotel=hotel, dates=dates, total_cost=total_cost)
    except ValidationError as exc:
        return _error(str(exc.errors()[0]["msg"]))
    booking_id = f"BKG-{len(BOOKINGS) + 1:03d}"
    while booking_id in BOOKINGS:
        booking_id = f"BKG-{int(booking_id.split('-')[1]) + 1:03d}"
    BOOKINGS[booking_id] = {
        "hotel": clean.hotel,
        "city": "",
        "dates": clean.dates,
        "total_cost": round(float(clean.total_cost), 2),
        "status": "confirmed",
        "traveler_name": "",
        "traveler_email": "",
        "traveler_phone": "",
        "passport": "",
        "confirmed_at": datetime.now(timezone.utc).isoformat(),
    }
    return ok(
        {
            "booking_id": booking_id,
            "hotel": clean.hotel,
            "dates": clean.dates,
            "total_cost": round(float(clean.total_cost), 2),
            "confirmed": True,
        }
    )


@mcp.tool()
def get_booking(booking_id: str) -> str:
    """Отримати бронь за ID.

    Викликай, коли відомий ідентифікатор BKG-XXX і потрібен статус, готель і дати.
    Не підтверджує нове бронювання.

    Args:
        booking_id: Ідентифікатор броні у форматі BKG-XXX.
    Returns:
        JSON з деталями броні або повідомлення про помилку.
    """
    return get_booking_data(booking_id)


@mcp.tool()
def search_bookings(query: str) -> str:
    """Знайти броні за містом, готелем або ім'ям мандрівника.

    Args:
        query: Пошуковий рядок від 2 символів.
    Returns:
        JSON зі списком знайдених броней.
    """
    return search_bookings_data(query)


@mcp.tool()
def weather_lookup(city: str, date: str) -> str:
    """Повернути mock-погоду міста на дату YYYY-MM-DD.

    Args:
        city: Барселона, Лісабон, Рим або Київ.
        date: Дата поїздки.
    """
    return weather_lookup_data(city, date)


@mcp.tool()
def attraction_search(city: str, category: str) -> str:
    """Знайти визначні місця в mock-каталозі.

    Args:
        city: Місто каталогу.
        category: museum, architecture, park, viewpoint, food або any.
    """
    return attraction_search_data(city, category)


@mcp.tool()
def booking_confirm(hotel: str, dates: str, total_cost: float) -> str:
    """Підтвердити бронювання готелю. РИЗИКОВА ДІЯ — потребує HITL approval.

    Викликай лише коли користувач прямо просить забронювати і вже відомі
    назва, дати і сума. Граф зупиниться і запитає людину перед виконанням.

    Args:
        hotel: Назва готелю.
        dates: Дати проживання.
        total_cost: Сума більше нуля.
    """
    return booking_confirm_data(hotel, dates, total_cost)


@mcp.resource("faq://travel")
def faq_resource() -> str:
    """Загальний FAQ мандрівника — readonly довідник."""
    faq = [
        {
            "q": "Як скасувати бронювання?",
            "a": "Підтверджене бронювання з агента не скасовується. Зміну дат узгоджує оператор.",
        },
        {
            "q": "Що брати в ручну поклажу?",
            "a": "Документи і ліки тримайте при собі. Рідини понад 100 мл у салон не кладуть.",
        },
        {
            "q": "Чи потрібна віза громадянам України?",
            "a": "З біометричним паспортом короткий в'їзд до Шенгену без візи до 90 днів у межах 180.",
        },
    ]
    return json.dumps(faq, ensure_ascii=False)


@mcp.resource("catalog://barcelona")
def barcelona_catalog() -> str:
    """Короткий довідник Барселони: райони і місця з каталогу."""
    places = [
        {
            "name": item["name"],
            "category": item["category"],
            "cost_eur": item["cost_eur"],
        }
        for item in ATTRACTIONS
        if item["city"] == "barcelona"
    ]
    payload = {
        "city": CITY_LABELS["barcelona"],
        "hint": "Готичний квартал і Борн зручні пішки, Барселонета виходить до моря.",
        "places": places,
    }
    return json.dumps(payload, ensure_ascii=False)


@mcp.prompt()
def trip_reply(traveler_name: str, trip_summary: str, tone: str = "professional") -> str:
    """Згенерувати відповідь мандрівнику за шаблоном.

    Args:
        traveler_name: Ім'я мандрівника.
        trip_summary: Короткий опис запиту або плану.
        tone: professional | empathetic | concise.
    """
    tones = {
        "professional": "Сформулюй формальну, чітку відповідь",
        "empathetic": "Сформулюй теплу відповідь з визнанням труднощів мандрівника",
        "concise": "Сформулюй коротку відповідь без зайвих фраз",
    }
    return (
        f"{tones.get(tone, tones['professional'])} мандрівнику {traveler_name}. "
        f"Тема: {trip_summary}. Запропонуй наступний крок і строки."
    )


TOOL_HANDLERS = {
    "get_booking": lambda args: get_booking_data(args["booking_id"]),
    "search_bookings": lambda args: search_bookings_data(args["query"]),
    "weather_lookup": lambda args: weather_lookup_data(args["city"], args["date"]),
    "attraction_search": lambda args: attraction_search_data(args["city"], args["category"]),
    "booking_confirm": lambda args: booking_confirm_data(
        args["hotel"], args["dates"], args["total_cost"]
    ),
}


def call_tool(name: str, args: dict) -> str:
    """Локальний виклик того самого tool, що віддає FastMCP. Для тестів і CrewAI."""
    try:
        clean = validate_tool_args(name, args)
    except (ValidationError, ValueError) as exc:
        message = str(exc.errors()[0]["msg"]) if isinstance(exc, ValidationError) else str(exc)
        return _error(message)
    handler = TOOL_HANDLERS[name]
    return handler(clean)


if __name__ == "__main__":
    mcp.run(transport="stdio")
