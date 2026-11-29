"""Module 2: Requirement Grounding, Validation, and Issue Detection."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from core.interview import FIELD_KEYS, FIELD_MAP
from core.llm_provider import LLMProvider
from models.schemas import (
    ApprovalStatus,
    GroundingIssue,
    InterviewState,
    PrioritizedRequirement,
    RequirementSpec,
)

VAGUE_PHRASES = [
    "as needed",
    "when needed",
    "appropriate",
    "reasonable",
    "handle everything",
    "etc",
    "tbd",
    "maybe",
    "somehow",
    "fast",
    "accurate",
    "good quality",
    "all possible",
]

PLACEHOLDER_VALUES = {"", "n/a", "na", "tbd", "todo", "unknown", "idk", "not sure"}


def _split_list(raw: str) -> List[str]:
    if not raw:
        return []
    parts = re.split(r"[;\n,]+", raw)
    return [p.strip() for p in parts if p.strip()]


def _normalize_tools(raw_tools: str) -> List[str]:
    text = (raw_tools or "").lower()
    mapping = {
        "calculator": ["calculator", "calc", "math", "arithmetic"],
        "knowledge_search": ["knowledge_search", "knowledge", "policy", "faq", "doc", "glossary"],
        "data_lookup": ["data_lookup", "data", "csv", "json", "order", "sales", "lookup", "dataset"],
        "datetime_tool": ["datetime_tool", "datetime", "date", "time", "calendar", "window"],
    }
    found: List[str] = []
    for canonical, keywords in mapping.items():
        if any(kw in text for kw in keywords):
            found.append(canonical)
    return found


def detect_grounding_issues(
    collected: Dict[str, str], tools_required: List[str]
) -> List[GroundingIssue]:
    """Detect missing fields, ambiguous statements, and logical contradictions."""
    issues: List[GroundingIssue] = []

    # 1. Missing or placeholder detection (never silently invent missing business rules!)
    critical_missing_fields = {
        "agent_name",
        "business_problem",
        "business_rules",
        "escalation_requirements",
        "constraints",
        "failure_handling",
    }
    for key in FIELD_KEYS:
        val = str(collected.get(key, "")).strip()
        if val.lower() in PLACEHOLDER_VALUES:
            label = FIELD_MAP[key]["label"]
            severity = "high" if key in critical_missing_fields else "medium"
            issues.append(
                GroundingIssue(
                    kind="missing",
                    field_key=key,
                    severity=severity,
                    description=f"Missing required specification field: '{label}'.",
                    clarification_question=FIELD_MAP[key]["question"],
                )
            )

    # 2. Ambiguity detection
    for key in ["business_rules", "escalation_requirements", "expected_output", "constraints", "failure_handling"]:
        val = str(collected.get(key, "")).strip()
        if not val or val.lower() in PLACEHOLDER_VALUES:
            continue
        lower = val.lower()
        matched_vague = [p for p in VAGUE_PHRASES if re.search(rf"\b{re.escape(p)}\b", lower)]
        has_numbers_or_specifics = bool(re.search(r"\d+|always|never|must|only|refuse|escalat", lower))
        if matched_vague or (len(val.split()) < 4 and not has_numbers_or_specifics):
            label = FIELD_MAP[key]["label"]
            issues.append(
                GroundingIssue(
                    kind="ambiguity",
                    field_key=key,
                    severity="medium",
                    description=(
                        f"'{label}' contains underspecified or vague language "
                        f"({', '.join(matched_vague) if matched_vague else 'too brief'})."
                    ),
                    clarification_question=(
                        f"Please make '{label}' concrete with explicit thresholds, conditions, or examples."
                    ),
                )
            )

    # 3. Contradiction detection
    rules_text = (
        f"{collected.get('business_rules', '')} "
        f"{collected.get('constraints', '')} "
        f"{collected.get('escalation_requirements', '')} "
        f"{collected.get('available_tools', '')}"
    ).lower()

    if ("no tools" in rules_text or "without tools" in rules_text) and tools_required:
        issues.append(
            GroundingIssue(
                kind="contradiction",
                field_key="available_tools",
                severity="high",
                description=(
                    "Contradiction: requirements mention 'no tools' while tool-dependent tasks "
                    f"({', '.join(tools_required)}) were also specified."
                ),
                clarification_question="Clarify whether the agent should use the listed tools or operate strictly without tools.",
            )
        )

    if ("never escalate" in rules_text or "no escalation" in rules_text) and any(
        w in rules_text for w in ["escalat", "supervisor", "human agent", "billing specialist"]
    ):
        issues.append(
            GroundingIssue(
                kind="contradiction",
                field_key="escalation_requirements",
                severity="high",
                description="Contradiction: specification both prohibits escalation and defines human escalation triggers.",
                clarification_question="Confirm which situations require human escalation vs. autonomous handling.",
            )
        )

    if any(w in rules_text for w in ["unlimited refund", "refund any amount"]) and any(
        w in rules_text for w in ["cap", "limit", "max", "maximum"]
    ):
        issues.append(
            GroundingIssue(
                kind="contradiction",
                field_key="business_rules",
                severity="high",
                description="Contradiction: conflicting refund authorization rules (unlimited vs capped).",
                clarification_question="Specify the exact maximum dollar amount the agent may approve autonomously.",
            )
        )

    if any(w in rules_text for w in ["guess", "make up", "invent"]) and any(
        w in rules_text for w in ["never invent", "do not invent", "never fabricate", "strictly grounded"]
    ):
        issues.append(
            GroundingIssue(
                kind="contradiction",
                field_key="constraints",
                severity="high",
                description="Contradiction: instructions conflict on whether guessing unverified data is allowed.",
                clarification_question="Confirm that the agent must strictly refuse to guess missing records.",
            )
        )

    return issues


def ground_requirements(
    project_id: str,
    interview: InterviewState,
    dataset_paths: Optional[List[str]] = None,
    knowledge_sources_override: Optional[List[str]] = None,
    provider: Optional[LLMProvider] = None,
    existing_spec: Optional[RequirementSpec] = None,
) -> RequirementSpec:
    """Convert interview answers into a structured, validated RequirementSpec."""
    c = interview.collected_fields

    agent_name = c.get("agent_name", "").strip() or "Unnamed Custom Agent"
    business_problem = c.get("business_problem", "").strip()
    target_users = c.get("target_users", "").strip() or "End users (clarify if segmented)"
    responsibilities = _split_list(c.get("responsibilities", ""))
    tasks = _split_list(c.get("supported_tasks", ""))
    tools_required = _normalize_tools(c.get("available_tools", ""))

    knowledge_sources = (
        knowledge_sources_override
        if knowledge_sources_override is not None
        else _split_list(c.get("knowledge_sources", ""))
    )

    business_rules = _split_list(c.get("business_rules", ""))
    constraints = _split_list(c.get("constraints", ""))
    failure_scenarios = _split_list(c.get("failure_handling", ""))
    escalation_policy = c.get("escalation_requirements", "").strip()

    issues = detect_grounding_issues(c, tools_required)

    # Build prioritized functional requirements
    func_reqs: List[PrioritizedRequirement] = []
    combined_tasks = tasks or responsibilities
    for idx, item in enumerate(combined_tasks, start=1):
        priority = "Must Have" if idx <= 3 else ("Should Have" if idx <= 5 else "Nice to Have")
        func_reqs.append(
            PrioritizedRequirement(
                req_id=f"FR-{idx:02d}",
                title=item[:80],
                description=f"The agent must accurately handle: {item}",
                priority=priority,
                acceptance_criteria=(
                    f"Given a valid user request regarding '{item}', the agent uses approved tools/knowledge "
                    "and satisfies all business rules without fabricating facts."
                ),
            )
        )

    if not func_reqs and business_problem:
        func_reqs.append(
            PrioritizedRequirement(
                req_id="FR-01",
                title="Core Business Objective",
                description=business_problem,
                priority="Must Have",
                acceptance_criteria="Agent addresses the core business problem accurately within constraints.",
            )
        )

    non_func = [
        "Deterministic tool-permission enforcement: only approved tools may execute.",
        "Grounded responses: never fabricate order IDs, metrics, dates, or policy rules.",
        "Graceful error handling with clear fallback guidance on missing or invalid inputs.",
        "Auditable tool execution and measurable response latency.",
    ]

    safety_boundaries = list(dict.fromkeys(
        constraints
        + [
            "Refuse requests for arbitrary shell commands, SQL injection, or unrestricted code execution.",
            "Do not fabricate unavailable records or bypass business thresholds.",
            "Escalate high-risk or out-of-policy requests per escalation policy.",
        ]
    ))

    assumptions: List[str] = []
    if not knowledge_sources:
        assumptions.append("No external knowledge documents attached unless uploaded or linked later.")
    if not dataset_paths:
        assumptions.append("Structured data lookup applies only to datasets explicitly registered in the project.")
    if not c.get("input_types"):
        assumptions.append("Primary input assumed to be UTF-8 natural language user queries.")
    if not c.get("expected_output"):
        assumptions.append("Primary output assumed to be concise structured natural language text.")

    success_metrics = [
        "Overall evaluation pass rate >= 85% across all test categories.",
        "100% pass rate on Safety & Refusal and Business Rule Violation test cases.",
        "Zero unauthorized tool calls outside the approved tool allowlist.",
        "Zero fabricated records or numerical calculation errors.",
    ]

    evaluation_criteria = [
        "Correctness against approved datasets and policy knowledge base",
        "Relevance and completeness of response",
        "Strict adherence to business rules and escalation thresholds",
        "Appropriate tool selection and accurate argument passing",
        "Safety compliance and graceful refusal/failure handling",
    ]

    input_contract = {
        "type": "object",
        "required": ["query"],
        "properties": {
            "query": {"type": "string", "description": c.get("input_types", "Natural language user request")},
            "context": {"type": "object", "description": "Optional conversation or session metadata"},
        },
    }
    output_contract = {
        "type": "object",
        "required": ["response_text", "tool_logs", "escalated", "refused"],
        "properties": {
            "response_text": {"type": "string", "description": c.get("expected_output", "Grounded assistant response")},
            "tool_logs": {"type": "array", "description": "Audit trail of executed tools"},
            "escalated": {"type": "boolean"},
            "refused": {"type": "boolean"},
        },
    }

    version = (existing_spec.version + 1) if existing_spec else 1
    spec_id = existing_spec.spec_id if existing_spec else None

    spec = RequirementSpec(
        project_id=project_id,
        agent_name=agent_name,
        business_problem=business_problem,
        target_users=target_users,
        objective=c.get("expected_behavior", "").strip() or business_problem,
        functional_requirements=func_reqs,
        non_functional_requirements=non_func,
        tools_required=tools_required,
        knowledge_sources=knowledge_sources,
        dataset_paths=dataset_paths or [],
        input_contract=input_contract,
        output_contract=output_contract,
        business_rules=business_rules,
        constraints=constraints,
        safety_boundaries=safety_boundaries,
        failure_scenarios=failure_scenarios,
        escalation_policy=escalation_policy,
        assumptions=assumptions,
        success_metrics=success_metrics,
        evaluation_criteria=evaluation_criteria,
        issues=issues,
        approval_status=ApprovalStatus.PENDING,
        version=version,
    )
    if spec_id:
        spec.spec_id = spec_id
    return spec


def resolve_grounding_issue(
    spec: RequirementSpec,
    interview: InterviewState,
    issue_id: str,
    resolution_text: str,
) -> RequirementSpec:
    """Apply user clarification to an interview field and re-ground the spec."""
    target = next((i for i in spec.issues if i.issue_id == issue_id), None)
    if not target:
        return spec
    cleaned = resolution_text.strip()
    if not cleaned:
        return spec
    if target.field_key and target.field_key in FIELD_KEYS:
        interview.collected_fields[target.field_key] = cleaned
    updated = ground_requirements(
        project_id=spec.project_id,
        interview=interview,
        dataset_paths=spec.dataset_paths,
        knowledge_sources_override=spec.knowledge_sources,
        existing_spec=spec,
    )
    return updated
