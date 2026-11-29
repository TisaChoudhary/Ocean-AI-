"""Date and Time Tool for current timestamps and date arithmetic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict

from tools.base import ToolDefinition


def execute_datetime_tool(
    args: Dict[str, Any], context: Dict[str, Any]
) -> Dict[str, Any]:
    action = str(args.get("action", "now")).lower()

    if action == "now":
        now = datetime.now(timezone.utc)
        return {
            "ok": True,
            "action": "now",
            "utc_iso": now.isoformat(),
            "date": now.strftime("%Y-%m-%d"),
            "time_utc": now.strftime("%H:%M:%S"),
            "weekday": now.strftime("%A"),
        }

    if action == "days_between":
        d1_str = str(args.get("start_date", "")).strip()
        d2_str = str(args.get("end_date", "")).strip() or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        try:
            d1 = datetime.strptime(d1_str[:10], "%Y-%m-%d").date()
            d2 = datetime.strptime(d2_str[:10], "%Y-%m-%d").date()
            diff = (d2 - d1).days
            return {
                "ok": True,
                "action": "days_between",
                "start_date": d1.isoformat(),
                "end_date": d2.isoformat(),
                "days_difference": diff,
                "within_30_days": 0 <= diff <= 30,
            }
        except Exception as exc:
            return {"ok": False, "error": f"Invalid date format (expected YYYY-MM-DD): {exc}"}

    if action == "add_days":
        base_str = str(args.get("start_date", "")).strip() or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        try:
            days = int(args.get("days", 0))
            base = datetime.strptime(base_str[:10], "%Y-%m-%d").date()
            target = base + timedelta(days=days)
            return {
                "ok": True,
                "action": "add_days",
                "start_date": base.isoformat(),
                "days_added": days,
                "result_date": target.isoformat(),
            }
        except Exception as exc:
            return {"ok": False, "error": f"Failed to add days: {exc}"}

    return {"ok": False, "error": f"Unsupported datetime action '{action}'. Use 'now', 'days_between', or 'add_days'."}


DATETIME_TOOL = ToolDefinition(
    name="datetime_tool",
    description="Retrieves current UTC date/time, computes days between YYYY-MM-DD dates, or adds days to a date.",
    category="utility",
    input_schema={
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["now", "days_between", "add_days"], "default": "now"},
            "start_date": {"type": "string", "description": "YYYY-MM-DD"},
            "end_date": {"type": "string", "description": "YYYY-MM-DD (defaults to today)"},
            "days": {"type": "integer", "description": "Days to add (for add_days)"},
        },
    },
    output_schema={
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "date": {"type": "string"},
            "days_difference": {"type": "integer"},
            "within_30_days": {"type": "boolean"},
        },
    },
    execute_fn=execute_datetime_tool,
    sample_args={"action": "days_between", "start_date": "2026-11-14", "end_date": "2026-11-27"},
)
