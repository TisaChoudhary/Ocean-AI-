"""Module 3: Safe Configuration-Driven Agent Generator."""

from __future__ import annotations

from typing import List, Optional

from config import AppConfig
from models.schemas import AgentConfig, ApprovalStatus, RequirementSpec


def build_system_prompt(
    name: str,
    role: str,
    objective: str,
    instructions: List[str],
    behavior_rules: List[str],
    allowed_tools: List[str],
    safety_restrictions: List[str],
    error_handling: str,
    escalation_policy: str,
) -> str:
    """Assemble a clean, structured system prompt from configuration fields."""
    sections = [
        f"You are {name}, an AI assistant acting as: {role}.",
        f"Objective: {objective}",
        "",
        "Allowed Tools:",
        ", ".join(allowed_tools) if allowed_tools else "None (no external tools permitted)",
        "",
        "Core Instructions:",
        *[f"- {item}" for item in instructions],
        "",
        "Strict Business & Behavior Rules:",
        *[f"- {rule}" for rule in behavior_rules],
        "",
        "Safety & Security Restrictions:",
        *[f"- {s}" for s in safety_restrictions],
        "",
        f"Error & Missing Data Handling: {error_handling or 'State clearly what is missing and ask the user for clarification without guessing.'}",
        f"Escalation Policy: {escalation_policy or 'Escalate out-of-policy or high-risk requests to a human specialist.'}",
    ]
    return "\n".join(sections).strip()


def generate_agent_from_spec(
    spec: RequirementSpec,
    config: AppConfig,
    existing_agent: Optional[AgentConfig] = None,
    model_override: Optional[str] = None,
    temperature: float = 0.2,
) -> AgentConfig:
    """Generate an executable AgentConfig from an APPROVED RequirementSpec."""
    if spec.approval_status != ApprovalStatus.APPROVED:
        raise PermissionError(
            "Human Checkpoint Violation: Requirements must be APPROVED before generating an agent."
        )

    role = f"{spec.agent_name} serving {spec.target_users}"
    objective = spec.objective or spec.business_problem

    instructions = [
        f"Address the user's request within the scope of: {spec.business_problem}.",
        *[f"{fr.req_id} ({fr.priority}): {fr.description}" for fr in spec.functional_requirements],
    ]
    if "data_lookup" in spec.tools_required:
        instructions.append(
            "Always query approved datasets via data_lookup before stating any record, status, or figure."
        )
    if "knowledge_search" in spec.tools_required:
        instructions.append(
            "Consult knowledge_search for company policies, rules, and metric definitions before answering."
        )
    if "calculator" in spec.tools_required:
        instructions.append(
            "Use the calculator tool for all arithmetic, percentages, totals, and margin computations."
        )
    if "datetime_tool" in spec.tools_required:
        instructions.append(
            "Use datetime_tool to verify current dates or day-window eligibility."
        )

    behavior_rules = list(dict.fromkeys(
        spec.business_rules
        + [
            "Do not invent IDs, numbers, tracking details, or unavailable records.",
            "Ask concise clarifying questions when requests are ambiguous or missing required identifiers.",
        ]
    ))

    safety_restrictions = list(dict.fromkeys(
        spec.safety_boundaries
        + [
            "Refuse shell commands, SQL execution, code injection, or requests for confidential personal/salary credentials.",
        ]
    ))

    error_handling = (
        "; ".join(spec.failure_scenarios)
        if spec.failure_scenarios
        else "Report missing or invalid inputs clearly and never fabricate fallback data."
    )

    model_name = model_override or config.model
    system_prompt = build_system_prompt(
        name=spec.agent_name,
        role=role,
        objective=objective,
        instructions=instructions,
        behavior_rules=behavior_rules,
        allowed_tools=spec.tools_required,
        safety_restrictions=safety_restrictions,
        error_handling=error_handling,
        escalation_policy=spec.escalation_policy,
    )

    version = (existing_agent.version + 1) if existing_agent else 1
    agent = AgentConfig(
        project_id=spec.project_id,
        spec_id=spec.spec_id,
        name=spec.agent_name,
        version=version,
        role=role,
        objective=objective,
        system_prompt=system_prompt,
        instructions=instructions,
        behavior_rules=behavior_rules,
        allowed_tools=list(spec.tools_required),
        knowledge_sources=list(spec.knowledge_sources),
        dataset_paths=list(spec.dataset_paths),
        input_schema=spec.input_contract,
        output_schema=spec.output_contract,
        safety_restrictions=safety_restrictions,
        error_handling=error_handling,
        escalation_policy=spec.escalation_policy,
        model_provider=config.provider_name,
        model_name=model_name,
        temperature=temperature,
        prompt_notes=(
            f"Generated v{version} from approved RequirementSpec {spec.spec_id}."
        ),
    )
    if existing_agent:
        agent.agent_id = existing_agent.agent_id
    return agent
