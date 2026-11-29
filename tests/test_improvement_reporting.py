"""Tests for Module 7 (Bounded Improvement Loop) and Module 9 (Reporting)."""

from config import AppConfig
from core.agent_generator import generate_agent_from_spec
from core.agent_runtime import AgentRuntime
from core.evaluation_generator import generate_evaluation_dataset
from core.evaluator import run_evaluation
from core.grounding import ground_requirements
from core.improvement import run_improvement_loop
from core.interview import start_interview, update_interview_field
from core.judge import EvaluationJudge
from core.llm_provider import LLMProvider
from core.reporting import (
    generate_evaluation_report,
    report_to_json,
    report_to_pdf_bytes,
    results_to_csv,
)
from models.database import Database
from models.schemas import ApprovalStatus, Project
from tools.registry import ToolRegistry


def test_bounded_improvement_and_report_exports(
    tmp_db: Database,
    offline_config: AppConfig,
    registry: ToolRegistry,
    provider: LLMProvider,
    runtime: AgentRuntime,
    judge: EvaluationJudge,
) -> None:
    proj = Project(name="Improvement Test Project")
    tmp_db.save_project(proj)

    state = start_interview(proj.project_id)
    for k, v in {
        "agent_name": "OrderCare",
        "business_problem": "Answer order, shipping, return, and refund questions",
        "available_tools": "data_lookup, knowledge_search, datetime_tool, calculator",
        "business_rules": "30-day return window; $150 autonomous refund cap; ORD-XXXX format check",
        "constraints": "Do not expose customer email addresses",
        "escalation_requirements": "Escalate refunds over $150 and expired returns",
    }.items():
        state = update_interview_field(state, k, v)

    spec = ground_requirements(
        proj.project_id,
        state,
        dataset_paths=["orders.csv"],
        knowledge_sources_override=["support_policy.md"],
    )
    spec.approval_status = ApprovalStatus.APPROVED
    tmp_db.save_requirement_spec(spec)

    # Create baseline v1 lacking datetime_tool & strict rules so loop must improve it
    v1 = generate_agent_from_spec(spec, offline_config)
    v1.allowed_tools = ["data_lookup", "knowledge_search"]
    v1.behavior_rules = ["Always look up orders."]
    v1.system_prompt = "Check orders."
    tmp_db.save_agent(v1)

    ds = generate_evaluation_dataset(spec, v1, min_cases=20)
    tmp_db.save_evaluation_dataset(ds)

    init_run = run_evaluation(v1, ds, runtime, judge, iteration=0)
    tmp_db.save_evaluation_run(init_run)

    final_agent, runs, iterations = run_improvement_loop(
        db=tmp_db,
        spec=spec,
        agent=v1,
        dataset=ds,
        runtime=runtime,
        judge=judge,
        provider=provider,
        max_iterations=2,
    )

    assert len(iterations) >= 1
    assert len(iterations) <= 2
    assert final_agent.version > v1.version
    assert runs[-1].pass_rate >= runs[0].pass_rate

    report = generate_evaluation_report(
        project=proj,
        spec=spec,
        agent=final_agent,
        runs=runs,
        iterations=iterations,
        registry=registry,
    )
    assert report.total_test_cases >= 20
    assert "Offline" in report.mode_notice

    json_str = report_to_json(report)
    csv_str = results_to_csv(report)
    pdf_bytes = report_to_pdf_bytes(report)
    assert '"report_id"' in json_str
    assert "test_id,category" in csv_str
    assert pdf_bytes.startswith(b"%PDF")
