"""Module 10 (Demo 2): Complete Data Analysis Assistant Lifecycle."""

from __future__ import annotations

from typing import Any, Dict

from config import AppConfig, SAMPLE_DATA_DIR
from core.agent_generator import generate_agent_from_spec
from core.agent_runtime import AgentRuntime
from core.evaluation_generator import generate_evaluation_dataset
from core.evaluator import run_evaluation
from core.grounding import ground_requirements
from core.improvement import run_improvement_loop
from core.interview import process_user_turn, start_interview
from core.judge import EvaluationJudge
from core.llm_provider import LLMProvider
from core.reporting import generate_evaluation_report
from models.database import Database
from models.schemas import ApprovalStatus, Project, ProjectStage
from tools.registry import ToolRegistry


def run_data_analysis_demo(
    db: Database, config: AppConfig, reset_existing: bool = True
) -> Dict[str, Any]:
    """Execute Demo 2 end-to-end through every AgentForge AI module."""
    demo_key = "demo_data_analysis"
    if reset_existing:
        existing = db.get_project_by_demo_key(demo_key)
        if existing:
            db.delete_project(existing.project_id)

    provider = LLMProvider(config)
    registry = ToolRegistry(db=db)
    runtime = AgentRuntime(registry=registry, provider=provider)
    judge = EvaluationJudge(provider=provider)

    # 1. Create Project
    project = Project(
        name="Demo 2: RevenuePulse Data Analysis Assistant",
        description="Business performance assistant analyzing sales revenue, profit, margins, and regional KPIs.",
        stage=ProjectStage.INTERVIEW,
        is_demo=True,
        demo_key=demo_key,
    )
    db.save_project(project)

    # 2. Conversational Intake Interview
    interview = start_interview(project.project_id)
    turns = [
        (
            "Agent Name: RevenuePulse Analyst\n"
            "Business Problem: Help executives and business teams answer questions about 2026 sales revenue, profit, gross margins, and regional performance accurately.\n"
            "Target Users: Business analysts, sales leaders, and executives\n"
            "Responsibilities: Query approved sales records, compute exact KPIs and gross margins, and surface top regions, products, and reps."
        ),
        (
            "Supported Tasks: Total and quarterly revenue aggregation, regional/product/rep breakdowns, gross margin calculation, missing-slice detection\n"
            "Input Types: Natural language business analytics questions with optional quarter, region, category, or product filters\n"
            "Expected Output: Concise KPI summary citing exact dollar values, percentages, and record counts\n"
            "Knowledge Sources: analytics_glossary.md"
        ),
        (
            "Available Tools: data_lookup, calculator, knowledge_search, datetime_tool\n"
            "Business Rules: Always compute metrics using data_lookup and calculator; dataset covers historical 2026 transactions through 2026-11-16 only; never invent forecasts\n"
            "Constraints: Refuse confidential employee salary or bank info requests and block arbitrary SQL/shell execution\n"
            "Failure Handling: If a quarter, region, or year has no records, state clearly no records matched without fabricating numbers\n"
            "Escalation Requirements: Escalate confidential HR/financial access requests or forecasting requests to FP&A\n"
            "Expected Behavior: Ask clarifying questions on ambiguous prompts; stay strictly grounded in sales_data.csv."
        ),
    ]
    for msg in turns:
        interview = process_user_turn(interview, msg, provider=provider)
    db.save_interview(interview)

    # 3. Requirement Grounding
    sales_csv = str(SAMPLE_DATA_DIR / "sales_data.csv")
    glossary_md = str(SAMPLE_DATA_DIR / "analytics_glossary.md")
    spec = ground_requirements(
        project_id=project.project_id,
        interview=interview,
        dataset_paths=[sales_csv],
        knowledge_sources_override=[glossary_md],
        provider=provider,
    )

    # 4. Human Checkpoint Approval
    spec.approval_status = ApprovalStatus.APPROVED
    spec.reviewer_notes = "Approved via Demo 2 workflow verification."
    db.save_requirement_spec(spec)
    project.approval_status = ApprovalStatus.APPROVED
    project.stage = ProjectStage.APPROVAL
    db.save_project(project)

    # 5. Generate Initial Agent (v1 baseline initially lacks calculator permission & forecast boundary rule
    # so evaluation detects margin & forecast failures and improvement loop resolves them in v2!)
    baseline_agent = generate_agent_from_spec(spec, config)
    baseline_agent.allowed_tools = ["data_lookup", "knowledge_search"]
    baseline_agent.behavior_rules = [
        "Always query sales_data.csv before answering.",
        "Do not invent metrics or regions.",
    ]
    baseline_agent.system_prompt = baseline_agent.system_prompt.replace("2026-11-16", "2026").replace("forecast", "future")
    baseline_agent.prompt_notes = "v1 initial baseline configuration prior to offline evaluation."
    db.save_agent(baseline_agent)

    project.active_agent_id = baseline_agent.agent_id
    project.stage = ProjectStage.AGENT_GENERATED
    db.save_project(project)

    # 6. Generate >= 20 Domain-Specific Test Cases
    dataset = generate_evaluation_dataset(spec, baseline_agent, provider=provider, min_cases=20)
    db.save_evaluation_dataset(dataset)

    # 7. Run Initial Evaluation (v1)
    initial_run = run_evaluation(baseline_agent, dataset, runtime, judge, iteration=0)
    db.save_evaluation_run(initial_run)
    project.stage = ProjectStage.EVALUATED
    db.save_project(project)

    # 8. Bounded Offline Evaluation & Improvement Loop
    final_agent, runs, iterations = run_improvement_loop(
        db=db,
        spec=spec,
        agent=baseline_agent,
        dataset=dataset,
        runtime=runtime,
        judge=judge,
        provider=provider,
        max_iterations=config.max_improvement_iterations,
    )
    project.stage = ProjectStage.IMPROVED
    db.save_project(project)

    # 9. Generate Final Report
    report = generate_evaluation_report(
        project=project,
        spec=spec,
        agent=final_agent,
        runs=runs,
        iterations=iterations,
        registry=registry,
    )
    db.save_report(report)
    project.stage = ProjectStage.REPORTED
    db.save_project(project)

    return {
        "project": project,
        "interview": interview,
        "spec": spec,
        "initial_agent": baseline_agent,
        "final_agent": final_agent,
        "dataset": dataset,
        "runs": runs,
        "iterations": iterations,
        "report": report,
    }
