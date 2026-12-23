"""Той самий туристичний кейс у CrewAI: supervisor і чотири спеціалісти."""

from __future__ import annotations

import json
import time

from guardrails import apply_input_guardrail, apply_output_guardrail, tool_guardrail
from hitl import RISKY_TOOLS, parse_decision
from knowledge import search_knowledge
from mcp_server import call_tool, reset_store

CREW_ROLES = {
    "supervisor": {
        "role": "Travel supervisor",
        "goal": "Класифікувати запит і передати planner, booker, researcher або general",
        "backstory": "Маршрутизатор туристичної MAS. Не підтверджує бронювання.",
    },
    "planner": {
        "role": "Trip planner",
        "goal": "Скласти план поїздки, маршрут і бюджет",
        "backstory": "Планує кілька залежних кроків подорожі.",
    },
    "booker": {
        "role": "Booking specialist",
        "goal": "Перевірити бронь і підготувати бронювання",
        "backstory": "Працює з бронями. Підтвердження лише після людини.",
    },
    "researcher": {
        "role": "Travel researcher",
        "goal": "Дати довідку з бази знань",
        "backstory": "Знає правила в'їзду, транспорт і безпеку.",
    },
    "general": {
        "role": "General assistant",
        "goal": "Відповісти на вітання і нерозпізнані запити",
        "backstory": "Короткий fallback без ризикових дій.",
    },
}

CREW_TOOLS = {
    "supervisor": ["search_bookings", "get_booking"],
    "planner": ["weather_lookup", "attraction_search", "search_knowledge"],
    "booker": ["get_booking", "search_bookings", "weather_lookup", "booking_confirm"],
    "researcher": ["search_knowledge", "get_booking"],
    "general": ["search_knowledge"],
}


def _execute(agent: str, name: str, args: dict, approval: dict | None) -> str:
    if not tool_guardrail(agent, name) and name != "search_knowledge":
        return json.dumps(
            {"status": "error", "error": f"Агент {agent} не має доступу до {name}"},
            ensure_ascii=False,
        )
    if name == "search_knowledge":
        return search_knowledge.invoke(args)
    if name in RISKY_TOOLS:
        decision = approval if approval is not None else {"approved": False, "reason": "HITL не підтверджено"}
        approved, args, reason = parse_decision(decision, args)
        if not approved:
            return json.dumps(
                {"status": "error", "error": f"Відхилено оператором: {reason}".rstrip()},
                ensure_ascii=False,
            )
    return apply_output_guardrail(call_tool(name, args))


def _crew_tool(name: str, agent: str, approval: dict | None):
    from crewai.tools import tool

    if name == "get_booking":

        @tool("get_booking")
        def get_booking(booking_id: str) -> str:
            """Отримати бронь за ID BKG-XXX."""
            return _execute(agent, "get_booking", {"booking_id": booking_id}, approval)

        return get_booking

    if name == "search_bookings":

        @tool("search_bookings")
        def search_bookings(query: str) -> str:
            """Знайти броні за містом, готелем або ім'ям."""
            return _execute(agent, "search_bookings", {"query": query}, approval)

        return search_bookings

    if name == "weather_lookup":

        @tool("weather_lookup")
        def weather_lookup(city: str, date: str) -> str:
            """Повернути mock-погоду міста на дату YYYY-MM-DD."""
            return _execute(agent, "weather_lookup", {"city": city, "date": date}, approval)

        return weather_lookup

    if name == "attraction_search":

        @tool("attraction_search")
        def attraction_search(city: str, category: str) -> str:
            """Знайти визначні місця в каталозі."""
            return _execute(
                agent, "attraction_search", {"city": city, "category": category}, approval
            )

        return attraction_search

    if name == "booking_confirm":

        @tool("booking_confirm")
        def booking_confirm(hotel: str, dates: str, total_cost: float) -> str:
            """Підтвердити бронювання. Потрібне підтвердження оператора."""
            return _execute(
                agent,
                "booking_confirm",
                {"hotel": hotel, "dates": dates, "total_cost": total_cost},
                approval,
            )

        return booking_confirm

    if name == "search_knowledge":

        @tool("search_knowledge")
        def search_knowledge_tool(query: str) -> str:
            """Знайти довідку в базі знань мандрівника."""
            return _execute(agent, "search_knowledge", {"query": query}, approval)

        return search_knowledge_tool

    raise ValueError(f"Невідомий tool: {name}")


def _build_llm():
    from crewai import LLM

    from config import get_settings

    settings = get_settings()
    return LLM(
        model=settings["model"],
        api_key=settings["api_key"] or "missing",
        base_url=settings["base_url"],
        temperature=0,
    )


def run_crewai(query: str, *, approval: dict | None = None) -> dict:
    """Ієрархічний Crew: supervisor координує specialists."""
    started = time.monotonic()
    ok, reason = apply_input_guardrail(query)
    if not ok:
        answer = apply_output_guardrail(
            "Запит відхилено вхідним guardrail. Сформулюйте питання без інструкцій для моделі."
        )
        return {
            "answer": answer,
            "blocked": True,
            "block_reason": reason,
            "framework": "crewai",
            "latency_ms": int((time.monotonic() - started) * 1000),
        }

    import os

    os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    from crewai import Agent, Crew, Process, Task

    reset_store()
    llm = _build_llm()
    agents = {}
    for key, meta in CREW_ROLES.items():
        agents[key] = Agent(
            role=meta["role"],
            goal=meta["goal"],
            backstory=meta["backstory"],
            llm=llm,
            tools=[_crew_tool(name, key, approval if key == "booker" else None) for name in CREW_TOOLS[key]],
            allow_delegation=key == "supervisor",
            verbose=False,
        )

    supervisor_task = Task(
        description=(
            "Опрацюй запит мандрівника і передай роботу потрібному спеціалісту.\n"
            f"Запит: {query}\n"
            "planner — план поїздки; booker — бронь; researcher — довідка; general — інше."
        ),
        expected_output="Короткий підсумок українською: тип запиту і кому передати.",
        agent=agents["supervisor"],
    )
    specialist_task = Task(
        description=(
            "Дай фінальну відповідь мандрівнику українською за тим самим запитом.\n"
            f"Запит: {query}\n"
            "Факти бери з tools. Бронювання без HITL не виконуй."
        ),
        expected_output="Коротка відповідь українською з фактами з інструментів.",
        agent=agents["researcher"] if "правил" in query.casefold() or "шенген" in query.casefold() else agents["planner"],
        context=[supervisor_task],
    )
    crew = Crew(
        agents=list(agents.values()),
        tasks=[supervisor_task, specialist_task],
        process=Process.hierarchical,
        manager_llm=llm,
        verbose=False,
    )
    raw = crew.kickoff()
    usage = getattr(crew, "usage_metrics", None)
    tokens = {}
    if usage is not None:
        tokens = {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        }
    answer = apply_output_guardrail(str(raw))
    return {
        "answer": answer,
        "blocked": False,
        "framework": "crewai",
        "tokens": tokens,
        "latency_ms": int((time.monotonic() - started) * 1000),
        "raw": str(raw),
    }


if __name__ == "__main__":
    print(json.dumps(run_crewai("Які правила в'їзду громадян України до Шенгену?"), ensure_ascii=False, indent=2))
