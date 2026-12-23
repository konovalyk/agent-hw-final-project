"""MAS планування подорожей: supervisor, planner, booker, researcher і general."""

from __future__ import annotations

import json
import operator
import time
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from config import TokenMeter, build_llm, invoke_structured
from guardrails import (
    RateLimiter,
    apply_input_guardrail,
    apply_output_guardrail,
    input_guardrail,
    redact_pii,
    tool_guardrail,
)
from hitl import RISKY_TOOLS, approval_request, parse_decision
from knowledge import search_knowledge
from mcp_client import invoke_tool, load_mcp_tools, tools_by_name
from mcp_server import reset_store
from observability import enable_tracing
from plan_execute import EXECUTOR_PROMPT, MAX_PLAN_STEPS, MAX_REPLANS, make_plan, replan
from safety import MAX_STEPS, TIMEOUT_SECONDS, preview_loop, timed_out
from storage import close_app, open_checkpointer
from tools_legacy import (
    budget_calculator,
    currency_converter,
    distance_calculator,
    web_search,
)
from trajectory_logger import TrajectoryLogger, log_step

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "agent_state.db"
TRAJECTORY_PATH = ROOT / "trajectory.json"
SESSION_LIMITER = RateLimiter(max_calls=30, window_sec=60)

SUPERVISOR_SYSTEM = """Ти — супервізор туристичної MAS. Маршрутизуй запит:
- planner: скласти план поїздки, маршрут, бюджет, кілька залежних кроків
- booker: статус броні, конкретний готель, підтвердження бронювання, погода на дату, каталог місць
- researcher: довідкові питання — правила в'їзду, транспорт, безпека, "як", "які правила"
- general: вітання, подяка, нерозпізнані запити

Приклади:
- "Сплануй 3 дні в Барселоні" → planner
- "Який статус броні BKG-001?" → booker
- "Яка погода в Барселоні на 2027-06-12?" → booker
- "Забронюй Casa Camper ..." → booker
- "Які правила в'їзду до Шенгену?" → researcher
- "Привіт" → general

Поверни RouteDecision з action та коротким reasoning."""

PLANNER_SYSTEM = """Ти planner туристичної MAS. Виконуєш Plan-and-Execute.
Факти бери лише з інструментів. Не вигадуй ціни і погоду. Відповідай українською."""

BOOKER_SYSTEM = """Ти booker туристичної MAS. Працюєш зі статусом броні і бронюванням.
Дозволені tools: get_booking, search_bookings, weather_lookup, attraction_search, booking_confirm.
Якщо користувач просить забронювати, виклич booking_confirm. Підтвердження робить оператор через HITL.
Не вигадуй email, телефон і паспорт. Відповідай українською."""

RESEARCHER_SYSTEM = """Ти researcher туристичної MAS. Відповідай лише за документами бази знань.
Не бронюй і не вигадуй правила. Якщо документів немає, так і скажи. Відповідай українською."""

GENERAL_SYSTEM = """Ти general-агент туристичної MAS. Коротко привітайся або уточни запит.
Не бронюй і не вигадуй факти поїздки. Відповідай українською."""


class RouteDecision(BaseModel):
    """Рішення супервізора, до якого агента надіслати запит."""

    action: Literal["planner", "booker", "researcher", "general"] = Field(
        description="Цільовий агент або general для нерозпізнаних запитів",
    )
    reasoning: str = Field(description="Коротке пояснення вибору")


class MASState(TypedDict):
    messages: Annotated[list, operator.add]
    current_agent: str
    plan: list[str]
    current_step: int
    results: list[str]
    step_count: int
    trajectory: Annotated[list, operator.add]
    completed: bool
    pending_approval: bool
    pending_call: dict | None
    answer: str
    blocked: bool
    block_reason: str
    session_id: str
    started_at: float
    seen_calls: list[str]
    replan_count: int
    goal: str
    tool_source: str
    specialist_steps: int


def initial_state(query: str, session_id: str = "default") -> MASState:
    return {
        "messages": [HumanMessage(content=query)],
        "current_agent": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "step_count": 0,
        "trajectory": [],
        "completed": False,
        "pending_approval": False,
        "pending_call": None,
        "answer": "",
        "blocked": False,
        "block_reason": "",
        "session_id": session_id,
        "started_at": 0.0,
        "seen_calls": [],
        "replan_count": 0,
        "goal": "",
        "tool_source": "",
        "specialist_steps": 0,
    }


def message_text(message: object) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content or "")


def user_text(state: MASState) -> str:
    last = ""
    for message in state.get("messages") or []:
        if isinstance(message, HumanMessage):
            last = message_text(message)
    return last


def tool_calls_of(message: object) -> list[dict]:
    calls = getattr(message, "tool_calls", None) or []
    normalized = []
    for call in calls:
        if isinstance(call, dict):
            normalized.append(call)
        else:
            normalized.append(
                {
                    "name": getattr(call, "name", ""),
                    "args": getattr(call, "args", {}) or {},
                    "id": getattr(call, "id", "call"),
                }
            )
    return normalized


def collect_tools(*, prefer_mcp: bool = True) -> tuple[list, str]:
    """MCP tools плюс локальні Pydantic tools з ДЗ1/ДЗ2, яких немає на сервері."""
    mcp_tools, source = load_mcp_tools(prefer_mcp=prefer_mcp)
    extras = [
        currency_converter,
        budget_calculator,
        distance_calculator,
        web_search,
        search_knowledge,
    ]
    names = {getattr(item, "name", "") for item in mcp_tools}
    merged = list(mcp_tools)
    for item in extras:
        if item.name not in names:
            merged.append(item)
    return merged, source


def build_app(
    llm=None,
    *,
    tools: list | None = None,
    checkpointer=None,
    db_path=None,
    prefer_mcp: bool = True,
    interrupt_after: list[str] | None = None,
):
    """Збирає supervisor-граф. HITL стоїть на approval_gate через interrupt."""
    enable_tracing()
    llm = llm or build_llm()
    if tools is None:
        tools, source = collect_tools(prefer_mcp=prefer_mcp)
    else:
        source = "provided"
    tool_map = tools_by_name(tools)
    own_conn = None
    if checkpointer is None:
        checkpointer, own_conn = open_checkpointer(db_path or DEFAULT_DB)

    def allowed_tools(agent: str) -> list:
        return [
            tool_map[name]
            for name in tool_map
            if tool_guardrail(agent, name)
        ]

    def execute_named_tool(agent: str, name: str, args: dict) -> str:
        if not tool_guardrail(agent, name):
            return json.dumps(
                {"status": "error", "error": f"Агент {agent} не має доступу до {name}"},
                ensure_ascii=False,
            )
        tool = tool_map.get(name)
        if tool is None:
            return json.dumps(
                {"status": "error", "error": f"Невідомий інструмент: {name}"},
                ensure_ascii=False,
            )
        try:
            return invoke_tool(tool, args)
        except Exception as exc:  # noqa: BLE001 — помилка tool не має валити граф
            return json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False)

    def input_guard_node(state: MASState) -> dict:
        started = time.monotonic()
        query = user_text(state)
        ok, payload = input_guardrail(query)
        session_ok, session_reason = SESSION_LIMITER.check(state.get("session_id") or "default")
        if not session_ok:
            answer = apply_output_guardrail(session_reason)
            return {
                "started_at": started,
                "blocked": True,
                "block_reason": session_reason,
                "completed": True,
                "answer": answer,
                "messages": [AIMessage(content=answer)],
                "trajectory": [log_step("input_guard", "rate_limit", query, session_reason)],
                "tool_source": source,
            }
        if not ok:
            answer = apply_output_guardrail(
                "Запит відхилено вхідним guardrail. Сформулюйте питання без інструкцій для моделі."
            )
            return {
                "started_at": started,
                "blocked": True,
                "block_reason": payload,
                "completed": True,
                "answer": answer,
                "messages": [AIMessage(content=answer)],
                "trajectory": [log_step("input_guard", "block", query, payload)],
                "tool_source": source,
            }
        return {
            "started_at": started,
            "blocked": False,
            "tool_source": source,
            "trajectory": [log_step("input_guard", "pass", query, "ok")],
        }

    def supervisor_node(state: MASState) -> dict:
        query = user_text(state)
        try:
            decision = invoke_structured(
                llm,
                RouteDecision,
                [SystemMessage(content=SUPERVISOR_SYSTEM), HumanMessage(content=query)],
            )
            if not isinstance(decision, RouteDecision):
                decision = RouteDecision.model_validate(decision)
        except Exception as exc:  # noqa: BLE001 — маршрутизація не має валити весь граф
            decision = RouteDecision(action="general", reasoning=f"fallback: {exc}")
        return {
            "current_agent": decision.action,
            "step_count": int(state.get("step_count") or 0) + 1,
            "trajectory": [
                log_step(
                    "supervisor",
                    "route",
                    query,
                    f"→ {decision.action}: {decision.reasoning}",
                )
            ],
        }

    def _run_react_once(state: MASState, agent: str, system_prompt: str, task: str) -> dict:
        started = float(state.get("started_at") or 0) or time.monotonic()
        if timed_out(started, TIMEOUT_SECONDS):
            answer = "Зупинено: timeout"
            return {
                "completed": True,
                "answer": answer,
                "messages": [AIMessage(content=answer)],
                "trajectory": [log_step(agent, "halt", task, answer)],
            }
        if int(state.get("specialist_steps") or 0) >= MAX_STEPS:
            answer = "Зупинено: max_steps"
            return {
                "completed": True,
                "answer": answer,
                "messages": [AIMessage(content=answer)],
                "trajectory": [log_step(agent, "halt", task, answer)],
            }
        agent_tools = allowed_tools(agent)
        bound = llm.bind_tools(agent_tools) if agent_tools else llm
        # Історію графа не передаємо сирими tool/AI повідомленнями: DeepSeek вимагає пар tool_calls ↔ tool.
        prior = state.get("results") or []
        task_with_results = task
        if prior:
            task_with_results = f"{task}\nПопередні результати: {prior}"
        response = bound.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=task_with_results),
            ]
        )
        calls = tool_calls_of(response)
        thought = message_text(response).strip()
        step = int(state.get("specialist_steps") or 0) + 1
        if not calls:
            answer = thought or "Інструмент не викликано"
            return {
                "completed": True,
                "answer": answer,
                "specialist_steps": step,
                "messages": [response],
                "trajectory": [log_step(agent, "answer", task, answer)],
            }
        call = calls[0]
        name = str(call.get("name") or "")
        args = dict(call.get("args") or {})
        if preview_loop(list(state.get("seen_calls") or []), [(name, args)]):
            answer = "Зупинено: повторний виклик інструмента"
            return {
                "completed": True,
                "answer": answer,
                "specialist_steps": step,
                "messages": [response],
                "trajectory": [log_step(agent, "loop", name, answer, [name])],
            }
        seen = list(state.get("seen_calls") or [])
        seen.append(f"{name}:{json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)}")
        if name in RISKY_TOOLS:
            if not tool_guardrail(agent, name):
                observation = execute_named_tool(agent, name, args)
                blocked_messages = [
                    response,
                    ToolMessage(content=observation, tool_call_id=str(call.get("id") or "call")),
                ]
                for extra in calls[1:]:
                    extra_id = str(extra.get("id") or "")
                    if extra_id:
                        blocked_messages.append(
                            ToolMessage(
                                content="За раз виконується один інструмент",
                                tool_call_id=extra_id,
                            )
                        )
                return {
                    "completed": False,
                    "specialist_steps": step,
                    "seen_calls": seen,
                    "messages": blocked_messages,
                    "trajectory": [log_step(agent, "tool_block", name, observation, [name])],
                }
            return {
                "pending_approval": True,
                "pending_call": {
                    "name": name,
                    "args": args,
                    "id": str(call.get("id") or "call"),
                    "agent_name": agent,
                },
                "specialist_steps": step,
                "seen_calls": seen,
                "messages": [response],
                "trajectory": [log_step(agent, "hitl", name, str(args), [name])],
            }
        observation = execute_named_tool(agent, name, args)
        tool_messages = [
            response,
            ToolMessage(content=observation, tool_call_id=str(call.get("id") or "call")),
        ]
        for extra in calls[1:]:
            extra_id = str(extra.get("id") or "")
            if extra_id:
                tool_messages.append(
                    ToolMessage(
                        content="За раз виконується один інструмент",
                        tool_call_id=extra_id,
                    )
                )
        return {
            "completed": False,
            "specialist_steps": step,
            "seen_calls": seen,
            "messages": tool_messages,
            "results": [*(state.get("results") or []), observation],
            "trajectory": [log_step(agent, "tool", name, observation, [name])],
        }

    def planner_node(state: MASState) -> dict:
        query = user_text(state)
        plan = list(state.get("plan") or [])
        results = list(state.get("results") or [])
        step_idx = int(state.get("current_step") or 0)
        replan_count = int(state.get("replan_count") or 0)
        goal = state.get("goal") or ""
        traj: list[dict] = []

        if not plan:
            built = make_plan(llm, query)
            plan = list(built.steps)[:MAX_PLAN_STEPS]
            goal = built.goal
            traj.append(log_step("planner", "plan", query, str(plan)))
            return {
                "goal": goal,
                "plan": plan,
                "current_step": 0,
                "results": [],
                "completed": False,
                "replan_count": 0,
                "trajectory": traj,
                "messages": [AIMessage(content=f"Ціль: {goal}. План: {plan}")],
            }

        if step_idx >= len(plan) or step_idx >= MAX_PLAN_STEPS:
            summary = "\n".join(results) or "План виконано."
            return {
                "completed": True,
                "answer": summary,
                "messages": [AIMessage(content=summary)],
                "trajectory": [log_step("planner", "finish", query, summary)],
            }

        current = plan[step_idx]
        task = (
            f"{EXECUTOR_PROMPT}\nКрок: {current}\n"
            f"Попередні результати: {results}\nЗапит користувача: {query}"
        )
        outcome = _run_react_once(state, "planner", PLANNER_SYSTEM, task)
        if outcome.get("pending_approval"):
            pending = dict(outcome.get("pending_call") or {})
            pending["step_idx"] = step_idx
            outcome["pending_call"] = pending
            outcome["trajectory"] = [*(outcome.get("trajectory") or []), *traj]
            return outcome
        if outcome.get("completed") and not outcome.get("results"):
            # ReAct завершив крок текстовою відповіддю.
            text = str(outcome.get("answer") or "")
            results = [*results, f"Крок {step_idx + 1}: {text}"]
            step_idx += 1
        elif outcome.get("results"):
            observation = outcome["results"][-1]
            results = [*results, f"Крок {step_idx + 1}: {observation}"]
            # Якщо модель уже дала фінальний текст без tool, крок теж закриваємо.
            if outcome.get("completed"):
                step_idx += 1
            else:
                # Tool виконано, крок вважаємо зробленим і йдемо далі.
                step_idx += 1
        else:
            text = str(outcome.get("answer") or message_text((outcome.get("messages") or [AIMessage(content="")])[-1]))
            results = [*results, f"Крок {step_idx + 1}: {text}"]
            step_idx += 1

        payload = {
            "plan": plan,
            "goal": goal,
            "current_step": step_idx,
            "results": results,
            "completed": False,
            "pending_approval": False,
            "pending_call": None,
            "specialist_steps": outcome.get("specialist_steps", state.get("specialist_steps") or 0),
            "seen_calls": outcome.get("seen_calls", state.get("seen_calls") or []),
            "messages": outcome.get("messages") or [],
            "trajectory": [*(outcome.get("trajectory") or []), *traj],
        }
        if step_idx >= len(plan):
            payload["completed"] = True
            payload["answer"] = "\n".join(results)
            return payload
        if replan_count < MAX_REPLANS:
            decision = replan(llm, goal=goal, plan=plan, step_idx=step_idx, results=results)
            payload["trajectory"] = [
                *payload["trajectory"],
                log_step("planner", "replan", decision.action, decision.reasoning),
            ]
            if decision.action == "finish":
                payload["completed"] = True
                payload["answer"] = "\n".join(results)
                return payload
            if decision.action == "replan" and decision.updated_steps:
                payload["plan"] = [*plan[:step_idx], *decision.updated_steps]
                payload["replan_count"] = replan_count + 1
        return payload

    def booker_node(state: MASState) -> dict:
        return _run_react_once(state, "booker", BOOKER_SYSTEM, user_text(state))

    def researcher_node(state: MASState) -> dict:
        query = user_text(state)
        observation = execute_named_tool("researcher", "search_knowledge", {"query": query[:200]})
        response = llm.invoke(
            [
                SystemMessage(content=RESEARCHER_SYSTEM),
                HumanMessage(content=f"Запит: {query}\nДокументи бази:\n{observation}"),
            ]
        )
        answer = message_text(response).strip() or observation
        return {
            "completed": True,
            "answer": answer,
            "results": [observation],
            "messages": [response],
            "trajectory": [
                log_step("researcher", "rag", query, observation, ["search_knowledge"]),
                log_step("researcher", "answer", query, answer),
            ],
        }

    def general_node(state: MASState) -> dict:
        query = user_text(state)
        response = llm.invoke(
            [SystemMessage(content=GENERAL_SYSTEM), HumanMessage(content=query)]
        )
        answer = message_text(response).strip() or "Уточніть, будь ласка, запит щодо подорожі."
        return {
            "completed": True,
            "answer": answer,
            "messages": [response],
            "trajectory": [log_step("general", "answer", query, answer)],
        }

    def approval_gate(state: MASState) -> dict:
        pending = dict(state.get("pending_call") or {})
        name = str(pending.get("name") or "")
        args = dict(pending.get("args") or {})
        agent = str(pending.get("agent_name") or state.get("current_agent") or "")
        decision = interrupt(approval_request(name, args, agent))
        approved, args, reason = parse_decision(decision, args)
        if not approved:
            answer = f"Дію {name} відхилено. {reason}".strip()
            return {
                "messages": [AIMessage(content=answer)],
                "completed": True,
                "pending_approval": False,
                "pending_call": None,
                "answer": answer,
                "trajectory": [log_step(agent or "hitl", "reject", name, answer, [name])],
            }
        observation = execute_named_tool(agent, name, args)
        results = [*(state.get("results") or []), observation]
        payload = {
            "messages": [
                ToolMessage(content=observation, tool_call_id=str(pending.get("id") or "call"))
            ],
            "pending_approval": False,
            "pending_call": None,
            "results": results,
            "trajectory": [log_step(agent or "hitl", "approve", name, observation, [name])],
        }
        if agent == "planner":
            step_idx = int(pending.get("step_idx", state.get("current_step") or 0)) + 1
            payload["current_step"] = step_idx
            if step_idx >= len(state.get("plan") or []):
                payload["completed"] = True
                payload["answer"] = observation
            else:
                payload["completed"] = False
        else:
            # Після підтвердження броні booker завершує відповідь, щоб не викликати tool вдруге.
            payload["completed"] = True
            payload["answer"] = observation
        return payload

    def output_guard_node(state: MASState) -> dict:
        raw = state.get("answer") or ""
        if not raw:
            last = (state.get("messages") or [None])[-1]
            raw = message_text(last) if last is not None else ""
        answer = apply_output_guardrail(raw)
        return {
            "answer": answer,
            "completed": True,
            "messages": [AIMessage(content=answer)] if answer != raw else [],
            "trajectory": [log_step("output_guard", "redact", raw[:200], answer[:200])],
        }

    def route_after_input(state: MASState) -> Literal["supervisor", "output_guard"]:
        if state.get("blocked"):
            return "output_guard"
        return "supervisor"

    def route_supervisor(state: MASState) -> Literal["planner", "booker", "researcher", "general"]:
        agent = state.get("current_agent") or "general"
        if agent not in {"planner", "booker", "researcher", "general"}:
            return "general"
        return agent  # type: ignore[return-value]

    def route_after_agent(state: MASState) -> Literal["approval_gate", "planner", "booker", "output_guard"]:
        if state.get("pending_approval"):
            return "approval_gate"
        if state.get("completed"):
            return "output_guard"
        agent = state.get("current_agent") or "general"
        if agent == "planner":
            return "planner"
        if agent == "booker":
            return "booker"
        return "output_guard"

    def route_after_hitl(state: MASState) -> Literal["planner", "booker", "output_guard"]:
        if state.get("completed"):
            return "output_guard"
        agent = state.get("current_agent") or "booker"
        if agent == "planner":
            return "planner"
        return "booker"

    graph = StateGraph(MASState)
    graph.add_node("input_guard", input_guard_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("planner", planner_node)
    graph.add_node("booker", booker_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("general", general_node)
    graph.add_node("approval_gate", approval_gate)
    graph.add_node("output_guard", output_guard_node)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard",
        route_after_input,
        {"supervisor": "supervisor", "output_guard": "output_guard"},
    )
    graph.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "planner": "planner",
            "booker": "booker",
            "researcher": "researcher",
            "general": "general",
        },
    )
    for node in ("planner", "booker"):
        graph.add_conditional_edges(
            node,
            route_after_agent,
            {
                "approval_gate": "approval_gate",
                "planner": "planner",
                "booker": "booker",
                "output_guard": "output_guard",
            },
        )
    graph.add_edge("researcher", "output_guard")
    graph.add_edge("general", "output_guard")
    graph.add_conditional_edges(
        "approval_gate",
        route_after_hitl,
        {"planner": "planner", "booker": "booker", "output_guard": "output_guard"},
    )
    graph.add_edge("output_guard", END)

    app = graph.compile(checkpointer=checkpointer, interrupt_after=interrupt_after or [])
    app.checkpointer_conn = own_conn
    return app


def _interrupts_of(result: object, app, config: dict) -> list:
    interrupts = []
    if isinstance(result, dict) and result.get("__interrupt__"):
        interrupts = list(result.get("__interrupt__") or [])
    if not interrupts:
        snapshot = app.get_state(config)
        for task in snapshot.tasks or ():
            interrupts.extend(getattr(task, "interrupts", ()) or ())
    return interrupts


def _redact_row(row: dict) -> dict:
    """Маскує PII у збереженій траєкторії, щоб JSON можна було здавати."""
    item = dict(row)
    for key in ("action", "output", "input"):
        if key in item and isinstance(item[key], str):
            item[key] = redact_pii(item[key])
    return item


def save_trajectory(rows: list[dict], path: Path = TRAJECTORY_PATH) -> None:
    logger = TrajectoryLogger()
    logger.extend([_redact_row(row) for row in rows])
    logger.save(str(path))


def run_mas(
    query: str,
    *,
    thread_id: str = "demo",
    session_id: str | None = None,
    prefer_mcp: bool = True,
    approval: dict | None = None,
    db_path=None,
    interrupt_after: list[str] | None = None,
    llm=None,
    tools: list | None = None,
) -> dict:
    """Прогін MAS. Якщо граф став на HITL і передано approval, одразу resume."""
    reset_store()
    meter = TokenMeter()
    if llm is None:
        llm = build_llm(callbacks=[meter])
    app = build_app(
        llm,
        tools=tools,
        db_path=db_path or DEFAULT_DB,
        prefer_mcp=prefer_mcp,
        interrupt_after=interrupt_after,
    )
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    started = time.monotonic()
    result = app.invoke(
        initial_state(query, session_id=session_id or thread_id),
        config,
    )
    interrupts = _interrupts_of(result, app, config)
    if interrupts and approval is not None:
        result = app.invoke(Command(resume=approval), config)
        interrupts = _interrupts_of(result, app, config)
    snapshot = app.get_state(config)
    values = snapshot.values or (result if isinstance(result, dict) else {})
    trajectory = list(values.get("trajectory") or [])
    save_trajectory(trajectory)
    payload = {
        "answer": values.get("answer") or "",
        "current_agent": values.get("current_agent") or "",
        "plan": values.get("plan") or [],
        "results": values.get("results") or [],
        "trajectory": trajectory,
        "blocked": bool(values.get("blocked")),
        "block_reason": values.get("block_reason") or "",
        "tool_source": values.get("tool_source") or "",
        "completed": bool(values.get("completed")),
        "interrupted": bool(interrupts) and approval is None,
        "interrupts": [getattr(item, "value", item) for item in (interrupts or [])],
        "next": list(snapshot.next or ()),
        "latency_ms": int((time.monotonic() - started) * 1000),
        "tokens": meter.snapshot(),
        "agents_used": sorted(
            {str(item.get("agent_name")) for item in trajectory if item.get("agent_name")}
        ),
        "tools_called": [
            tool
            for item in trajectory
            for tool in (item.get("tools") or [])
        ],
    }
    close_app(app)
    return payload


def resume_mas(thread_id: str, *, db_path=None, prefer_mcp: bool = True, approval: dict | None = None) -> dict:
    """Продовжує сесію з того самого thread_id після паузи або HITL."""
    app = build_app(db_path=db_path or DEFAULT_DB, prefer_mcp=prefer_mcp)
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    if approval is not None:
        result = app.invoke(Command(resume=approval), config)
    else:
        result = app.invoke(None, config)
    snapshot = app.get_state(config)
    values = snapshot.values or (result if isinstance(result, dict) else {})
    trajectory = list(values.get("trajectory") or [])
    save_trajectory(trajectory)
    payload = {
        "answer": values.get("answer") or "",
        "current_agent": values.get("current_agent") or "",
        "trajectory": trajectory,
        "completed": bool(values.get("completed")),
        "next": list(snapshot.next or ()),
        "interrupted": bool(_interrupts_of(result, app, config)),
    }
    close_app(app)
    return payload


if __name__ == "__main__":
    demos = [
        ("1", "Сплануй 3 дні в Барселоні з бюджетом 50000 грн"),
        ("2", "Забронюй Casa Camper на 2027-06-12..2027-06-14 за 420 євро"),
        ("3", "Які правила в'їзду громадян України до Шенгену?"),
    ]
    for tid, query in demos:
        result = run_mas(query, thread_id=f"demo-{tid}", prefer_mcp=True)
        print(f"\n[demo-{tid}] {query[:50]}... → agent={result['current_agent']}")
        print(f"  tool_source={result['tool_source']} interrupted={result['interrupted']}")
        print(f"  trajectory steps: {len(result['trajectory'])}")
        print(f"  answer: {result['answer'][:300]}")
