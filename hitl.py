"""Підтвердження людини перед ризиковим бронюванням."""

from __future__ import annotations

RISKY_TOOLS = {"booking_confirm"}


def approval_request(name: str, args: dict, agent_name: str = "") -> dict:
    """Що показати людині, поки граф стоїть на interrupt."""
    return {
        "action": name,
        "args": args,
        "agent_name": agent_name,
        "message": (
            "Підтвердіть ризикову дію:\n"
            f"Tool: {name}\n"
            f"Параметри: {args}"
        ),
    }


def parse_decision(approval: object, original_args: dict) -> tuple[bool, dict, str]:
    """Розбирає approve, reject і edit.

    Підтримує обидва формати:
    - {"approved": true/false, "reason": "...", "args": {...}}
    - {"action": "approve"|"reject"|"edit", "reason": "...", "args": {...}}
    edit підміняє лише передані поля, решта аргументів лишається.
    """
    if not isinstance(approval, dict):
        return False, dict(original_args), "Очікувався словник із рішенням людини"
    args = dict(original_args)
    extra = approval.get("args")
    if isinstance(extra, dict):
        args.update(extra)
    action = str(approval.get("action") or "").strip().lower()
    if action == "reject":
        return False, args, str(approval.get("reason") or "").strip()
    if action in {"approve", "edit"}:
        return True, args, str(approval.get("reason") or "").strip()
    if "approved" in approval:
        approved = bool(approval.get("approved"))
        reason = str(approval.get("reason") or "").strip()
        return approved, args, reason
    return False, args, "Невідоме рішення людини"
