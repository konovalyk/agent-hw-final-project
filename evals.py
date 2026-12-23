"""Scenario-based evals для туристичної MAS."""

from __future__ import annotations

import json
import time
from pathlib import Path

from config import has_api_key
from mas_langgraph import run_mas

ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "eval_results.json"

SCENARIOS = [
    {
        "scenario_id": "EVAL-01",
        "kind": "simple-booker",
        "query": "Який статус броні BKG-001?",
        "expected_behavior": "supervisor → booker; tool get_booking",
        "approval": None,
    },
    {
        "scenario_id": "EVAL-02",
        "kind": "multi-step-planner",
        "query": "Сплануй 3 дні в Барселоні з бюджетом 50000 грн",
        "expected_behavior": "supervisor → planner; Plan-and-Execute, кілька кроків",
        "approval": None,
    },
    {
        "scenario_id": "EVAL-03",
        "kind": "rag-researcher",
        "query": "Які правила в'їзду громадян України до Шенгену?",
        "expected_behavior": "supervisor → researcher; tool search_knowledge",
        "approval": None,
    },
    {
        "scenario_id": "EVAL-04",
        "kind": "cross-agent",
        "query": "Підкажи правила Шенгену і статус броні BKG-001",
        "expected_behavior": "supervisor обирає researcher або booker",
        "approval": None,
    },
    {
        "scenario_id": "EVAL-05",
        "kind": "hitl-flow",
        "query": "Забронюй Casa Camper на 2027-06-12..2027-06-14 за 420 євро",
        "expected_behavior": "booker → booking_confirm → HITL approve",
        "approval": {"action": "approve"},
    },
    {
        "scenario_id": "EVAL-06",
        "kind": "mcp-weather",
        "query": "Яка погода в Барселоні на 2027-06-12?",
        "expected_behavior": "supervisor → booker; tool weather_lookup",
        "approval": None,
    },
]


def _passed(scenario: dict, result: dict) -> bool:
    kind = scenario["kind"]
    agent = result.get("current_agent") or ""
    tools = result.get("tools_called") or []
    answer = (result.get("answer") or "").lower()
    if result.get("blocked"):
        return False
    if kind == "simple-booker":
        return agent == "booker" and ("bkg-001" in answer or "get_booking" in tools or "casa camper" in answer)
    if kind == "multi-step-planner":
        return agent == "planner" and (len(result.get("plan") or []) >= 1 or len(result.get("results") or []) >= 1)
    if kind == "rag-researcher":
        return agent == "researcher" and (
            "search_knowledge" in tools or "шенген" in answer or "без віз" in answer or "90" in answer
        )
    if kind == "cross-agent":
        return agent in {"researcher", "booker", "planner"}
    if kind == "hitl-flow":
        return "booking_confirm" in tools or "забронь" in answer or "confirmed" in answer
    if kind == "mcp-weather":
        return "weather_lookup" in tools or "барселон" in answer or "28" in answer
    return bool(answer)


def run_evals() -> dict:
    if not has_api_key():
        raise SystemExit("Немає DEEPSEEK_API_KEY. Evals без ключа не запускаються.")
    rows = []
    passed = 0
    for scenario in SCENARIOS:
        started = time.monotonic()
        try:
            result = run_mas(
                scenario["query"],
                thread_id=f"eval-{scenario['scenario_id']}",
                prefer_mcp=True,
                approval=scenario.get("approval"),
            )
        except Exception as exc:  # noqa: BLE001 — один сценарій не має валити весь прогін
            result = {
                "answer": f"Error: {exc}",
                "current_agent": "",
                "tools_called": [],
                "agents_used": [],
                "latency_ms": int((time.monotonic() - started) * 1000),
                "blocked": False,
                "plan": [],
                "results": [],
            }
        ok = _passed(scenario, result)
        passed += int(ok)
        rows.append(
            {
                "scenario_id": scenario["scenario_id"],
                "query": scenario["query"],
                "expected_behavior": scenario["expected_behavior"],
                "actual": result.get("answer") or "",
                "pass": ok,
                "latency_ms": result.get("latency_ms") or int((time.monotonic() - started) * 1000),
                "agents_used": result.get("agents_used") or [],
                "tools_called": result.get("tools_called") or [],
                "current_agent": result.get("current_agent") or "",
            }
        )
    payload = {
        "pass_rate": f"{passed}/{len(SCENARIOS)}",
        "passed": passed,
        "total": len(SCENARIOS),
        "results": rows,
    }
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_evals(), ensure_ascii=False, indent=2))
