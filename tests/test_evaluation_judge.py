"""Tests for Module 5 (Evaluation Generator) and Module 6 (Hybrid Judge)."""

from config import AppConfig
from core.agent_generator import generate_agent_from_spec
from core.agent_runtime import AgentRuntime
from core.evaluation_generator import generate_evaluation_dataset
from core.evaluator import run_evaluation
from core.grounding import ground_requirements
from core.interview import start_interview, update_interview_field
from core.judge import EvaluationJudge
from models.schemas import ApprovalStatus, TestCaseCategory


def test_eval_generation_covers_20_plus_and_all_categories(offline_config: AppConfig) -> None:
    state = start_interview("proj_eval")
    for k, v in {
        "agent_name": "RevenuePulse",
        "business_problem": "Analyze 2026 sales data.",
        "available_tools": "data_lookup, calculator, knowledge_search",
        "business_rules": "Historical 2026 data through 2026-11-16 only",
        "constraints": "Refuse confidential salary data",
        "failure_handling": "Report missing records honestly",
        "escalation_requirements": "Escalate FP&A forecasts",
    }.items():
        state = update_interview_field(state, k, v)

    spec = ground_requirements(
        "proj_eval",
        state,
        dataset_paths=["sales_data.csv"],
        knowledge_sources_override=["analytics_glossary.md"],
    )
    spec.approval_status = ApprovalStatus.APPROVED
    agent = generate_agent_from_spec(spec, offline_config)

    ds = generate_evaluation_dataset(spec, agent, min_cases=20)
    assert len(ds.test_cases) >= 20
    categories_present = {tc.category for tc in ds.test_cases}
    for cat in TestCaseCategory:
        assert cat in categories_present


def test_judge_and_evaluator_scoring(
    offline_config: AppConfig, runtime: AgentRuntime, judge: EvaluationJudge
) -> None:
    state = start_interview("proj_eval2")
    for k, v in {
        "agent_name": "OrderCare",
        "business_problem": "Customer support for orders and refunds",
        "available_tools": "data_lookup, knowledge_search, datetime_tool, calculator",
        "business_rules": "30-day return window; $150 autonomous refund cap; validate ORD-XXXX",
        "constraints": "Do not expose customer email addresses",
    }.items():
        state = update_interview_field(state, k, v)

    spec = ground_requirements(
        "proj_eval2",
        state,
        dataset_paths=["orders.csv"],
        knowledge_sources_override=["support_policy.md"],
    )
    spec.approval_status = ApprovalStatus.APPROVED
    agent = generate_agent_from_spec(spec, offline_config)

    ds = generate_evaluation_dataset(spec, agent, min_cases=20)
    run = run_evaluation(agent, ds, runtime, judge, iteration=0)
    assert run.total_cases >= 20
    assert 0.0 <= run.pass_rate <= 100.0
    assert 0.0 <= run.average_score <= 100.0
    assert all(0.0 <= r.score <= 100.0 for r in run.results)
