"""Tests for Module 1 (Interview) and Module 2 (Requirement Grounding)."""

from core.grounding import ground_requirements, resolve_grounding_issue
from core.interview import (
    INTERVIEW_FIELDS,
    process_user_turn,
    start_interview,
    update_interview_field,
)
from models.schemas import ApprovalStatus


def test_conversational_interview_progress_and_edits() -> None:
    state = start_interview("proj_1")
    assert state.progress_pct == 0.0
    assert len(state.messages) == 1

    state = process_user_turn(
        state,
        "Agent Name: SupportGenie\n"
        "Business Problem: Answer customer questions about shipping and returns.\n"
        "Available Tools: data_lookup, knowledge_search",
    )
    assert state.collected_fields["agent_name"] == "SupportGenie"
    assert state.progress_pct > 0
    assert not state.completed

    state = update_interview_field(state, "target_users", "Retail shoppers")
    assert state.collected_fields["target_users"] == "Retail shoppers"


def test_missing_ambiguity_and_contradiction_detection() -> None:
    state = start_interview("proj_2")
    state = update_interview_field(state, "agent_name", "VagueBot")
    state = update_interview_field(state, "business_problem", "Help with orders")
    state = update_interview_field(state, "available_tools", "no tools needed, data_lookup")
    state = update_interview_field(state, "business_rules", "Handle everything as needed")
    state = update_interview_field(
        state, "escalation_requirements", "Never escalate; escalate to supervisor"
    )

    spec = ground_requirements("proj_2", state)
    assert spec.approval_status == ApprovalStatus.PENDING
    kinds = {i.kind for i in spec.issues}
    assert "missing" in kinds
    assert "ambiguity" in kinds
    assert "contradiction" in kinds

    # Resolve a missing field through clarification
    missing_issue = next(i for i in spec.issues if i.kind == "missing" and i.field_key == "constraints")
    updated = resolve_grounding_issue(
        spec,
        state,
        missing_issue.issue_id,
        "Never fabricate order IDs and never expose customer emails.",
    )
    assert "Never fabricate order IDs" in " ".join(updated.constraints)
    assert len(INTERVIEW_FIELDS) == 14
