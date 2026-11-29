"""Module 1: Conversational Intake Interview Engine."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

from core.llm_provider import LLMProvider
from models.schemas import InterviewMessage, InterviewState

INTERVIEW_FIELDS: List[Dict[str, str]] = [
    {
        "key": "agent_name",
        "label": "Agent Name",
        "question": "What should we name this AI agent?",
        "hint": "Example: OrderCare Support Agent or RevenuePulse Analyst",
    },
    {
        "key": "business_problem",
        "label": "Business Problem",
        "question": "What core business problem should this agent solve?",
        "hint": "Example: Reduce support ticket backlog for order tracking, returns, and refunds.",
    },
    {
        "key": "target_users",
        "label": "Target Users",
        "question": "Who will interact with this agent (customers, internal analysts, ops staff, etc.)?",
        "hint": "Example: Online retail customers checking order and return status.",
    },
    {
        "key": "responsibilities",
        "label": "Agent Responsibilities",
        "question": "What are the agent's primary responsibilities and boundaries?",
        "hint": "Example: Answer policy questions, check order records, explain refund eligibility.",
    },
    {
        "key": "supported_tasks",
        "label": "Supported Tasks",
        "question": "List the specific tasks the agent must support.",
        "hint": "Example: Order status lookup, shipping ETA, return eligibility check, refund status.",
    },
    {
        "key": "input_types",
        "label": "Input Types",
        "question": "What types of inputs will users provide (natural language questions, order IDs, date ranges, metrics)?",
        "hint": "Example: Natural language customer questions with optional order IDs (e.g., ORD-1001).",
    },
    {
        "key": "expected_output",
        "label": "Expected Output",
        "question": "What format and tone should the agent's responses follow?",
        "hint": "Example: Clear, empathetic, concise response citing exact order status and policy rules.",
    },
    {
        "key": "knowledge_sources",
        "label": "Knowledge Sources",
        "question": "Which policy documents, FAQs, or knowledge bases should the agent consult?",
        "hint": "Example: support_policy.md or analytics_glossary.md (or 'None').",
    },
    {
        "key": "available_tools",
        "label": "Available Tools",
        "question": "Which tools should the agent be permitted to use? (calculator, knowledge_search, data_lookup, datetime_tool)",
        "hint": "Example: data_lookup, knowledge_search, datetime_tool",
    },
    {
        "key": "business_rules",
        "label": "Business Rules",
        "question": "What specific business rules or thresholds must the agent strictly enforce?",
        "hint": "Example: 30-day return window; autonomous refunds capped at $150; never invent order IDs.",
    },
    {
        "key": "constraints",
        "label": "Constraints & Restrictions",
        "question": "What constraints, privacy limits, or off-limits topics apply?",
        "hint": "Example: No shell execution, no fabricating data, no exposing customer payment details.",
    },
    {
        "key": "failure_handling",
        "label": "Failure Handling",
        "question": "How should the agent respond when data is missing, a tool fails, or input is invalid?",
        "hint": "Example: State clearly that the record wasn't found, ask for a valid ID, never guess.",
    },
    {
        "key": "escalation_requirements",
        "label": "Escalation Requirements",
        "question": "Under what exact conditions must the agent escalate to a human?",
        "hint": "Example: Refunds over $150, expired return exceptions, legal/chargeback threats.",
    },
    {
        "key": "expected_behavior",
        "label": "Expected Behavior",
        "question": "Describe the overall expected behavior (accuracy, verification before answering, tone, refusal style).",
        "hint": "Example: Always look up data before answering, stay polite, refuse unsafe requests.",
    },
]

FIELD_KEYS = [f["key"] for f in INTERVIEW_FIELDS]
FIELD_MAP = {f["key"]: f for f in INTERVIEW_FIELDS}


def start_interview(project_id: str, initial_description: str = "") -> InterviewState:
    """Initialize a conversational interview state with a welcoming prompt."""
    state = InterviewState(project_id=project_id)
    greeting = (
        "Welcome to **AgentForge AI**! I will guide you through a structured discovery "
        "interview to design, ground, and test your custom AI agent.\n\n"
        "Start by describing the agent you want to build in your own words — include its "
        "purpose, who uses it, what data/tools it needs, and any strict rules."
    )
    state.messages.append(InterviewMessage(role="assistant", content=greeting))
    if initial_description.strip():
        return process_user_turn(state, initial_description.strip(), provider=None)
    return state


def compute_progress(collected: Dict[str, str]) -> float:
    filled = sum(1 for k in FIELD_KEYS if str(collected.get(k, "")).strip())
    return round((filled / len(FIELD_KEYS)) * 100.0, 1)


def get_missing_fields(collected: Dict[str, str]) -> List[Dict[str, str]]:
    return [f for f in INTERVIEW_FIELDS if not str(collected.get(f["key"], "")).strip()]


def _extract_fields_heuristic(user_text: str, current_focus_key: Optional[str]) -> Dict[str, str]:
    """Deterministic multi-field extraction from conversational user text."""
    extracted: Dict[str, str] = {}
    text = user_text.strip()
    lower = text.lower()

    # If the assistant just asked about a specific single field and user gave a direct answer,
    # record it for that field unless the user wrote a multi-section key:value block.
    if current_focus_key and len(text.splitlines()) <= 2 and ":" not in text:
        extracted[current_focus_key] = text

    # Explicit "Key: Value" lines
    for line in text.splitlines():
        if ":" in line:
            prefix, val = line.split(":", 1)
            p_norm = re.sub(r"[^a-z]+", "_", prefix.strip().lower()).strip("_")
            alias_map = {
                "name": "agent_name",
                "agent_name": "agent_name",
                "problem": "business_problem",
                "business_problem": "business_problem",
                "users": "target_users",
                "target_users": "target_users",
                "responsibilities": "responsibilities",
                "tasks": "supported_tasks",
                "supported_tasks": "supported_tasks",
                "inputs": "input_types",
                "input_types": "input_types",
                "output": "expected_output",
                "expected_output": "expected_output",
                "knowledge": "knowledge_sources",
                "knowledge_sources": "knowledge_sources",
                "tools": "available_tools",
                "available_tools": "available_tools",
                "rules": "business_rules",
                "business_rules": "business_rules",
                "constraints": "constraints",
                "restrictions": "constraints",
                "failure_handling": "failure_handling",
                "failures": "failure_handling",
                "escalation": "escalation_requirements",
                "escalation_requirements": "escalation_requirements",
                "behavior": "expected_behavior",
                "expected_behavior": "expected_behavior",
            }
            if p_norm in alias_map and val.strip():
                extracted[alias_map[p_norm]] = val.strip()

    # Name detection
    name_match = re.search(
        r"(?:called|named|name is|agent name[:\s]+)\s*['\"]?([A-Za-z0-9 _-]{3,40})['\"]?",
        text,
        re.IGNORECASE,
    )
    if name_match and "agent_name" not in extracted:
        extracted["agent_name"] = name_match.group(1).strip().rstrip(".,")

    # Tool mentions
    detected_tools = []
    if any(w in lower for w in ["calc", "math", "margin", "sum", "percentage", "average"]):
        detected_tools.append("calculator")
    if any(w in lower for w in ["policy", "faq", "doc", "knowledge", "glossary", "manual"]):
        detected_tools.append("knowledge_search")
    if any(w in lower for w in ["csv", "json", "dataset", "order", "sales", "database", "lookup", "table"]):
        detected_tools.append("data_lookup")
    if any(w in lower for w in ["date", "time", "days", "window", "today", "deadline", "quarter"]):
        detected_tools.append("datetime_tool")
    if detected_tools and "available_tools" not in extracted and current_focus_key != "available_tools":
        extracted["available_tools"] = ", ".join(dict.fromkeys(detected_tools))

    # Rich initial prompt parsing when no focus key yet
    if not current_focus_key and len(text.split()) >= 8:
        if "business_problem" not in extracted:
            extracted["business_problem"] = text
        if "support" in lower or "customer" in lower:
            extracted.setdefault("target_users", "Customers seeking support")
        elif "analyst" in lower or "executive" in lower or "business" in lower or "sales" in lower:
            extracted.setdefault("target_users", "Business analysts and stakeholders")

        if any(w in lower for w in ["answer", "help", "assist", "analyze", "track", "refund", "return"]):
            extracted.setdefault("responsibilities", text)

    # Rule / escalation hints inside free-form replies
    if any(w in lower for w in ["escalat", "human", "supervisor", "manager"]) and "escalation_requirements" not in extracted:
        sentences = [s.strip() for s in re.split(r"[.;\n]", text) if "escalat" in s.lower() or "human" in s.lower() or "supervisor" in s.lower()]
        if sentences:
            extracted["escalation_requirements"] = "; ".join(sentences)

    if any(w in lower for w in ["never", "must not", "don't", "do not", "only", "limit", "cap", "window"]) and "constraints" not in extracted:
        sentences = [s.strip() for s in re.split(r"[.;\n]", text) if any(k in s.lower() for k in ["never", "must not", "don't", "do not", "limit", "cap"])]
        if sentences:
            extracted["constraints"] = "; ".join(sentences)

    return extracted


def _extract_fields_with_llm(
    provider: LLMProvider,
    user_text: str,
    current_fields: Dict[str, str],
    current_focus_key: Optional[str],
) -> Optional[Dict[str, str]]:
    if provider.is_offline:
        return None

    system_prompt = (
        "You extract structured agent requirements from a user's interview reply. "
        "Return ONLY valid JSON with key 'extracted_fields' mapping any newly provided or clarified "
        f"keys from {FIELD_KEYS} to concise strings, and 'followup_note' (short string). "
        "Do NOT invent values the user did not state or imply."
    )
    user_prompt = json.dumps(
        {
            "already_collected": current_fields,
            "question_just_asked_field": current_focus_key,
            "user_reply": user_text,
        },
        indent=2,
    )
    res = provider.chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_tokens=700,
        json_mode=True,
    )
    if res.mode != "live_llm":
        return None
    parsed = provider.parse_json_safely(res.content)
    if not parsed:
        return None
    ef = parsed.get("extracted_fields")
    if isinstance(ef, dict):
        return {k: str(v).strip() for k, v in ef.items() if k in FIELD_KEYS and str(v).strip()}
    return None


def _next_followup_question(state: InterviewState) -> Tuple[Optional[str], str]:
    missing = get_missing_fields(state.collected_fields)
    if not missing:
        return (
            None,
            "All 14 discovery fields have been collected! Review your answers on the right "
            "(you can edit any field), then proceed to **Requirements Review** to ground and validate the specification.",
        )

    next_field = missing[0]
    key = next_field["key"]
    remaining = len(missing)
    captured_count = len(FIELD_KEYS) - remaining
    ack = (
        f"Got it — I've captured **{captured_count}/{len(FIELD_KEYS)}** requirement areas so far."
        if captured_count > 0
        else "Thanks for sharing that."
    )
    prompt = (
        f"{ack}\n\n"
        f"**Next ({next_field['label']}):** {next_field['question']}\n"
        f"_Tip: {next_field['hint']}_"
    )
    return key, prompt


def process_user_turn(
    state: InterviewState,
    user_message: str,
    provider: Optional[LLMProvider] = None,
) -> InterviewState:
    """Process one conversational interview turn and generate the next follow-up."""
    cleaned = user_message.strip()
    if not cleaned:
        return state

    # Determine which field the previous assistant message asked about
    last_focus_key: Optional[str] = None
    for msg in reversed(state.messages):
        if msg.role == "assistant":
            last_focus_key = msg.field_key
            break

    state.messages.append(InterviewMessage(role="user", content=cleaned))

    # Extract fields via LLM if live, supplemented by deterministic heuristic extractor
    llm_extracted = (
        _extract_fields_with_llm(provider, cleaned, state.collected_fields, last_focus_key)
        if provider is not None
        else None
    )
    heuristic_extracted = _extract_fields_heuristic(cleaned, last_focus_key)

    merged: Dict[str, str] = {}
    merged.update(heuristic_extracted)
    if llm_extracted:
        merged.update(llm_extracted)

    for k, v in merged.items():
        if v and k in FIELD_KEYS:
            # Append if updating an existing field via follow-up, else set directly
            if k in state.collected_fields and state.collected_fields[k] and last_focus_key != k:
                if v.lower() not in state.collected_fields[k].lower():
                    state.collected_fields[k] = f"{state.collected_fields[k]}; {v}"
            else:
                state.collected_fields[k] = v

    next_key, reply_text = _next_followup_question(state)
    if next_key and next_key not in state.asked_followups:
        state.asked_followups.append(next_key)

    state.progress_pct = compute_progress(state.collected_fields)
    state.completed = len(get_missing_fields(state.collected_fields)) == 0
    state.messages.append(
        InterviewMessage(role="assistant", content=reply_text, field_key=next_key)
    )
    return state


def update_interview_field(
    state: InterviewState, field_key: str, new_value: str
) -> InterviewState:
    """Allow users to directly edit any collected requirement field."""
    if field_key not in FIELD_KEYS:
        raise ValueError(f"Unknown interview field: {field_key}")
    val = new_value.strip()
    if val:
        state.collected_fields[field_key] = val
    else:
        state.collected_fields.pop(field_key, None)
    state.progress_pct = compute_progress(state.collected_fields)
    state.completed = len(get_missing_fields(state.collected_fields)) == 0
    return state
