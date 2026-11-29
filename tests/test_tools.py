"""Tests for Module 4: Tool Registry, 4 core tools, permissions, and safety."""

from models.schemas import AgentConfig
from tools.registry import ToolRegistry


def _make_agent(allowed_tools, datasets=None, knowledge=None) -> AgentConfig:
    return AgentConfig(
        project_id="p1",
        spec_id="s1",
        name="ToolTester",
        role="Tester",
        objective="Test tools",
        system_prompt="Test",
        allowed_tools=allowed_tools,
        dataset_paths=datasets or [],
        knowledge_sources=knowledge or [],
    )


def test_calculator_tool_and_safety(registry: ToolRegistry) -> None:
    agent = _make_agent(["calculator"])
    res, log = registry.execute(agent, "calculator", {"expression": "(16766.4 / 20958) * 100", "precision": 2})
    assert log.success is True
    assert res["ok"] is True
    assert res["result"] == 80.0

    # Unsafe syntax blocked
    bad_res, bad_log = registry.execute(agent, "calculator", {"expression": "__import__('os').system('ls')"})
    assert bad_log.success is False
    assert bad_res["ok"] is False


def test_data_lookup_and_knowledge_search(registry: ToolRegistry, sample_orders_csv: str) -> None:
    agent = _make_agent(
        ["data_lookup", "knowledge_search", "datetime_tool"],
        datasets=[sample_orders_csv],
        knowledge=["support_policy.md"],
    )

    d_res, d_log = registry.execute(agent, "data_lookup", {"filters": {"order_id": "ORD-1001"}})
    assert d_log.success is True
    assert d_res["total_matched"] == 1
    assert d_res["records"][0]["status"] == "Delivered"

    k_res, k_log = registry.execute(agent, "knowledge_search", {"query": "refund $150"})
    assert k_log.success is True
    assert len(k_res["matches"]) >= 1

    dt_res, dt_log = registry.execute(
        agent,
        "datetime_tool",
        {"action": "days_between", "start_date": "2026-11-14", "end_date": "2026-11-27"},
    )
    assert dt_log.success is True
    assert dt_res["days_difference"] == 13
    assert dt_res["within_30_days"] is True


def test_tool_permission_enforcement(registry: ToolRegistry) -> None:
    restricted_agent = _make_agent(["datetime_tool"])
    res, log = registry.execute(restricted_agent, "calculator", {"expression": "2 + 2"})
    assert log.success is False
    assert "Permission denied" in (log.error or "")
    assert res["ok"] is False
