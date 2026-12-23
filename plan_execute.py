"""Plan-and-Execute для planner-агента MAS: план, виконання кроку, replan."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from config import invoke_structured

MAX_PLAN_STEPS = 8
MAX_REPLANS = 2

PLANNER_PROMPT = """Склади план для задачі мандрівника.
Кожен крок викликає рівно один інструмент або є фінальним маршрутом без інструмента:
- weather_lookup: mock-погода. Аргументи city і date YYYY-MM-DD.
- attraction_search: каталог місць. category any дає до п'яти місць.
- distance_calculator: відстань між містами в км.
- currency_converter: фіксований курс UAH, EUR, USD.
- budget_calculator: сума вже відомих витрат.
- search_knowledge: правила в'їзду, транспорт, сієста, безпека.
- get_booking / search_bookings: статус існуючої броні.
- booking_confirm: незворотне бронювання. Додавай лише якщо прямо просять забронювати.

Правила:
- Від 1 до 6 коротких кроків українською.
- Для повної поїздки останній крок — маршрут по днях без нового інструмента.
- Не став booking_confirm, якщо користувач не просить бронювати.
- Якщо просять лише довідку, залиш search_knowledge.
"""

EXECUTOR_PROMPT = """Виконай лише поточний крок і зупинись.
Не починай наступні кроки плану. Не вигадуй погоду, ціни, місця і правила.
Аргументи бери з тексту кроку, попередніх результатів і запиту користувача.
Якщо крок просить маршрут без нового інструмента, відповідай текстом за вже зібраними результатами.
"""

REPLANNER_PROMPT = """Оціни прогрес і поверни одне рішення.
- continue: наступний крок плану ще потрібен.
- replan: заміни лише НЕВИКОНАНІ кроки.
- finish: ціль досягнута або корисної дії більше немає.
"""


class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(description="Головна ціль задачі")
    steps: list[str] = Field(description="Список кроків для досягнення цілі")


class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="continue, replan або finish"
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description="Лише ще не виконані кроки, якщо action=replan",
    )
    reasoning: str = Field(description="Пояснення рішення")


def make_plan(llm, task: str, previous: str = "") -> Plan:
    prompt = f"{PLANNER_PROMPT}\n{previous}Задача: {task}"
    raw = invoke_structured(llm, Plan, [HumanMessage(content=prompt)])
    plan = raw if isinstance(raw, Plan) else Plan.model_validate(raw)
    if not plan.steps:
        plan.steps = ["Підсумуй відповідь за вже відомими фактами без нового інструмента."]
    return plan


def replan(llm, *, goal: str, plan: list[str], step_idx: int, results: list[str]) -> ReplanDecision:
    remaining = plan[step_idx:]
    prompt = (
        f"{REPLANNER_PROMPT}\n"
        f"Ціль: {goal}\n"
        f"План: {plan}\n"
        f"Виконано кроків: {step_idx}/{len(plan)}\n"
        f"Результати: {results}\n"
        f"Залишилось: {remaining}"
    )
    raw = invoke_structured(llm, ReplanDecision, [HumanMessage(content=prompt)])
    return raw if isinstance(raw, ReplanDecision) else ReplanDecision.model_validate(raw)
