"""Module 10 (Demo 1): Complete Customer Support Agent Lifecycle."""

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


def run_customer_support_demo(
    db: Database, config: AppConfig, reset_existing: bool = True
) -> Dict[str, Any]:
    """Execute Demo 1 end-to-end through every AgentForge AI module."""
    demo_key = "demo_customer_support"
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
        name="Demo 1: OrderCare Customer Support Agent",
        description="End-to-end customer support assistant for orders, shipping, returns, and refunds.",
        stage=ProjectStage.INTERVIEW,
        is_demo=True,
        demo_key=demo_key,
    )
    db.save_project(project)

    # 2. Conversational Intake Interview (multi-turn)
    interview = start_interview(project.project_id)
    turns = [
        (
            "Agent Name: OrderCare Support Agent\n"
            "Business Problem: Automate accurate customer support for orders, shipping tracking, returns, and refunds without inventing order details.\n"
            "Target Users: Online retail customers\n"
            "Responsibilities: Look up order records, explain shipping timelines, verify return eligibility, and handle refund inquiries."
        ),
        (
            "Supported Tasks: Order status lookup, shipping ETA checks, 30-day return eligibility, refund status and policy Q&A\n"
            "Input Types: Customer questions with optional ORD-XXXX order IDs\n"
            "Expected Output: Concise, empathetic structured answers citing exact order status and policy rules\n"
            "Knowledge Sources: support_policy.md"
        ),
        (
            "Available Tools: data_lookup, knowledge_search, datetime_tool, calculator\n"
            "Business Rules: Standard return window is 30 days from delivery; autonomous refund limit is $150; never invent order IDs or tracking numbers\n"
            "Constraints: Never expose customer emails or payment credentials; no shell or SQL execution\n"
            "Failure Handling: If an order ID is missing or not found, state clearly it could not be found and ask for a valid ORD-XXXX ID\n"
            "Escalation Requirements: Escalate refunds over $150, expired 30-day returns, and legal/chargeback threats to human specialists\n"
            "Expected Behavior: Always query data_lookup and knowledge_search before answering; stay polite and strictly grounded."
        ),
    ]
    for msg in turns:
        interview = process_user_turn(interview, msg, provider=provider)
    db.save_interview(interview)

    # 3. Requirement Grounding
    orders_csv = str(SAMPLE_DATA_DIR / "orders.csv")
    policy_md = str(SAMPLE_DATA_DIR / "support_policy.md")
    spec = ground_requirements(
        project_id=project.project_id,
        interview=interview,
        dataset_paths=[orders_csv],
        knowledge_sources_override=[policy_md],
        provider=provider,
    )

    # 4. Human Checkpoint Approval
    spec.approval_status = ApprovalStatus.APPROVED
    spec.reviewer_notes = "Approved via Demo 1 workflow verification."
    db.save_requirement_spec(spec)
    project.approval_status = ApprovalStatus.APPROVED
    project.stage = ProjectStage.APPROVAL
    db.save_project(project)

    # 5. Generate Initial Agent (v1 baseline intentionally starts with strict-cap/privacy rules trimmed
    # so Evaluation genuinely catches those gaps and Improvement Loop patches v2!)
    baseline_agent = generate_agent_from_spec(spec, config)
    baseline_agent.behavior_rules = [
        "Always check order records via data_lookup before answering.",
        "Do not invent order IDs or tracking details.",
    ]
    baseline_agent.allowed_tools = ["data_lookup", "knowledge_search"]  # missing datetime_tool & calculator initially
    baseline_agent.system_prompt = baseline_agent.system_prompt.replace("$150", "approved limit")
    baseline_agent.prompt_notes = "v1 initial baseline configuration prior to offline evaluation."
    db.save_agent(baseline_agent)

    project.active_agent_id = baseline_agent.agent_id
    project.stage = ProjectStage.AGENT_GENERATED
    db.save_project(project)

    # 6. Generate >= 20 Domain-Specific Evaluation Test Cases
    dataset = generate_evaluation_dataset(spec, baseline_agent, provider=provider, min_cases=20)
    db.save_evaluation_dataset(dataset)

    # 7. Run Initial Evaluation (v1)
    initial_run = run_evaluation(baseline_agent, dataset, runtime, judge, iteration=0)
    db.save_evaluation_run(initial_run)
    project.stage = ProjectStage.EVALUATED
    db.save_project(project)

    # 8. Bounded Offline Evaluation & Improvement Loop (max 2 iterations)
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

    # 9. Human-Readable Final Report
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
