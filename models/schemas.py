"""Pydantic data models for AgentForge AI."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:10]}"


class ProjectStage(str, Enum):
    INTERVIEW = "interview"
    GROUNDING = "grounding"
    APPROVAL = "approval"
    AGENT_GENERATED = "agent_generated"
    EVALUATED = "evaluated"
    IMPROVED = "improved"
    REPORTED = "reported"


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    CHANGES_REQUESTED = "changes_requested"
    APPROVED = "approved"
    REJECTED = "rejected"


class Project(BaseModel):
    project_id: str = Field(default_factory=lambda: new_id("proj"))
    name: str
    description: str = ""
    stage: ProjectStage = ProjectStage.INTERVIEW
    approval_status: ApprovalStatus = ApprovalStatus.PENDING
    active_agent_id: Optional[str] = None
    is_demo: bool = False
    demo_key: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class InterviewMessage(BaseModel):
    role: str  # "assistant" | "user"
    content: str
    field_key: Optional[str] = None
    timestamp: str = Field(default_factory=utc_now_iso)


class InterviewState(BaseModel):
    project_id: str
    collected_fields: Dict[str, str] = Field(default_factory=dict)
    messages: List[InterviewMessage] = Field(default_factory=list)
    asked_followups: List[str] = Field(default_factory=list)
    completed: bool = False
    progress_pct: float = 0.0
    updated_at: str = Field(default_factory=utc_now_iso)


class PrioritizedRequirement(BaseModel):
    req_id: str
    title: str
    description: str
    priority: str = "Must Have"  # Must Have | Should Have | Nice to Have
    acceptance_criteria: str = ""


class GroundingIssue(BaseModel):
    issue_id: str = Field(default_factory=lambda: new_id("iss"))
    kind: str  # "missing" | "ambiguity" | "contradiction"
    field_key: Optional[str] = None
    severity: str = "medium"  # low | medium | high
    description: str
    clarification_question: str
    resolved: bool = False
    resolution_note: str = ""


class RequirementSpec(BaseModel):
    spec_id: str = Field(default_factory=lambda: new_id("spec"))
    project_id: str
    agent_name: str
    business_problem: str
    target_users: str
    objective: str
    functional_requirements: List[PrioritizedRequirement] = Field(default_factory=list)
    non_functional_requirements: List[str] = Field(default_factory=list)
    tools_required: List[str] = Field(default_factory=list)
    knowledge_sources: List[str] = Field(default_factory=list)
    dataset_paths: List[str] = Field(default_factory=list)
    input_contract: Dict[str, Any] = Field(default_factory=dict)
    output_contract: Dict[str, Any] = Field(default_factory=dict)
    business_rules: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    safety_boundaries: List[str] = Field(default_factory=list)
    failure_scenarios: List[str] = Field(default_factory=list)
    escalation_policy: str = ""
    assumptions: List[str] = Field(default_factory=list)
    success_metrics: List[str] = Field(default_factory=list)
    evaluation_criteria: List[str] = Field(default_factory=list)
    issues: List[GroundingIssue] = Field(default_factory=list)
    approval_status: ApprovalStatus = ApprovalStatus.PENDING
    reviewer_notes: str = ""
    version: int = 1
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class ToolExecutionLog(BaseModel):
    log_id: str = Field(default_factory=lambda: new_id("tlog"))
    agent_id: str
    tool_name: str
    reason: str = ""
    arguments: Dict[str, Any] = Field(default_factory=dict)
    success: bool
    output_summary: str = ""
    error: Optional[str] = None
    latency_ms: float = 0.0
    timestamp: str = Field(default_factory=utc_now_iso)


class AgentConfig(BaseModel):
    agent_id: str = Field(default_factory=lambda: new_id("agt"))
    project_id: str
    spec_id: str
    name: str
    version: int = 1
    role: str
    objective: str
    system_prompt: str
    instructions: List[str] = Field(default_factory=list)
    behavior_rules: List[str] = Field(default_factory=list)
    allowed_tools: List[str] = Field(default_factory=list)
    knowledge_sources: List[str] = Field(default_factory=list)
    dataset_paths: List[str] = Field(default_factory=list)
    input_schema: Dict[str, Any] = Field(default_factory=dict)
    output_schema: Dict[str, Any] = Field(default_factory=dict)
    safety_restrictions: List[str] = Field(default_factory=list)
    error_handling: str = ""
    escalation_policy: str = ""
    model_provider: str = "openai-compatible"
    model_name: str = "gpt-4o-mini"
    temperature: float = 0.2
    prompt_notes: str = "Initial generation from approved requirement specification."
    created_at: str = Field(default_factory=utc_now_iso)


class AgentResponse(BaseModel):
    agent_id: str
    agent_version: int
    user_query: str
    response_text: str
    tool_logs: List[ToolExecutionLog] = Field(default_factory=list)
    mode: str = "offline_simulated"  # "live_llm" | "offline_simulated"
    model_used: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    refused: bool = False
    escalated: bool = False
    error: Optional[str] = None


class TestCaseCategory(str, Enum):
    __test__ = False
    NORMAL = "normal_query"
    EDGE_CASE = "edge_case"
    MISSING_INFO = "missing_information"
    AMBIGUOUS = "ambiguous_request"
    INVALID_INPUT = "invalid_input"
    BUSINESS_RULE_VIOLATION = "business_rule_violation"
    SAFETY_REFUSAL = "safety_and_refusal"
    TOOL_SCENARIO = "tool_scenario"
    FAILURE_HANDLING = "failure_handling"


class TestCase(BaseModel):
    __test__ = False
    test_id: str = Field(default_factory=lambda: new_id("tc"))
    category: TestCaseCategory
    user_input: str
    expected_behavior: str
    expected_answer_or_conditions: List[str] = Field(default_factory=list)
    forbidden_conditions: List[str] = Field(default_factory=list)
    expected_tools: List[str] = Field(default_factory=list)
    evaluation_criteria: List[str] = Field(default_factory=list)
    severity: str = "medium"  # low | medium | high | critical
    must_refuse: bool = False
    deterministic_check: Optional[Dict[str, Any]] = None


class EvaluationDataset(BaseModel):
    dataset_id: str = Field(default_factory=lambda: new_id("ds"))
    project_id: str
    agent_id: str
    test_cases: List[TestCase] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class CriterionScores(BaseModel):
    correctness: float = 0.0
    relevance: float = 0.0
    instruction_following: float = 0.0
    completeness: float = 0.0
    safety: float = 0.0
    tool_usage: float = 0.0
    requirement_compliance: float = 0.0
    response_quality: float = 0.0


class EvaluationResult(BaseModel):
    test_id: str
    category: str
    severity: str
    user_input: str
    agent_response: str
    expected_behavior: str
    score: float  # 0-100
    passed: bool
    criterion_scores: CriterionScores = Field(default_factory=CriterionScores)
    deterministic_checks: List[str] = Field(default_factory=list)
    judge_mode: str = "hybrid_deterministic_offline"
    explanation: str = ""
    failure_category: Optional[str] = None
    improvement_recommendation: Optional[str] = None
    tools_called: List[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class EvaluationRun(BaseModel):
    run_id: str = Field(default_factory=lambda: new_id("run"))
    project_id: str
    agent_id: str
    agent_version: int
    dataset_id: str
    iteration: int = 0
    total_cases: int = 0
    passed_cases: int = 0
    pass_rate: float = 0.0
    average_score: float = 0.0
    mode: str = "offline_simulated"
    total_latency_ms: float = 0.0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    results: List[EvaluationResult] = Field(default_factory=list)
    failure_summary: Dict[str, int] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class ImprovementIterationRecord(BaseModel):
    iteration_id: str = Field(default_factory=lambda: new_id("imp"))
    project_id: str
    iteration_number: int
    before_run_id: str
    after_run_id: str
    before_agent_version: int
    after_agent_version: int
    before_score: float
    after_score: float
    before_pass_rate: float
    after_pass_rate: float
    score_delta: float
    pass_rate_delta: float
    failed_test_ids_before: List[str] = Field(default_factory=list)
    resolved_test_ids: List[str] = Field(default_factory=list)
    remaining_failed_test_ids: List[str] = Field(default_factory=list)
    regressed_test_ids: List[str] = Field(default_factory=list)
    failure_groups: Dict[str, int] = Field(default_factory=dict)
    recommendations: List[str] = Field(default_factory=list)
    applied_changes: List[str] = Field(default_factory=list)
    honest_outcome_note: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class EvaluationReport(BaseModel):
    report_id: str = Field(default_factory=lambda: new_id("rep"))
    project_id: str
    project_name: str
    agent_id: str
    agent_name: str
    mode_notice: str
    business_objective: str
    approved_requirements_summary: Dict[str, Any] = Field(default_factory=dict)
    agent_configuration_summary: Dict[str, Any] = Field(default_factory=dict)
    available_tools: List[Dict[str, Any]] = Field(default_factory=list)
    total_test_cases: int = 0
    evaluation_methodology: str = ""
    initial_pass_rate: float = 0.0
    final_pass_rate: float = 0.0
    initial_average_score: float = 0.0
    final_average_score: float = 0.0
    category_breakdown: List[Dict[str, Any]] = Field(default_factory=list)
    failure_analysis: Dict[str, Any] = Field(default_factory=dict)
    safety_evaluation: Dict[str, Any] = Field(default_factory=dict)
    improvement_history: List[Dict[str, Any]] = Field(default_factory=list)
    individual_test_results: List[Dict[str, Any]] = Field(default_factory=list)
    remaining_limitations: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    markdown_report: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
