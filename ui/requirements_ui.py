"""UI Section 4: Requirement Grounding & Human Approval Checkpoint."""

from __future__ import annotations

import streamlit as st

from core.grounding import ground_requirements, resolve_grounding_issue
from core.llm_provider import LLMProvider
from models.database import Database
from models.schemas import ApprovalStatus, Project, ProjectStage
from tools.registry import ToolRegistry
from ui.components import render_workflow_stepper


def render_requirements_review(
    db: Database,
    project: Project | None,
    provider: LLMProvider,
    registry: ToolRegistry,
) -> None:
    st.title("Requirements Review & Human Checkpoint")
    if not project:
        st.warning("No active project selected.")
        return

    render_workflow_stepper(project)

    interview = db.get_interview(project.project_id)
    spec = db.get_latest_requirement_spec(project.project_id)
    if spec is None:
        if interview is None:
            st.info("Complete the **Interview Workspace** first to generate a requirement specification.")
            return
        if st.button("Generate Requirement Specification Now", type="primary"):
            spec = ground_requirements(project.project_id, interview, provider=provider)
            db.save_requirement_spec(spec)
            st.rerun()
        return

    # 1. Grounding Issue Detection Panel (Missing, Ambiguities, Contradictions)
    unresolved = [i for i in spec.issues if not i.resolved]
    st.subheader(f"Grounding Validation Checks ({len(unresolved)} issue(s) detected)")
    if not unresolved:
        st.success("No missing fields, ambiguities, or contradictions detected in the specification.")
    else:
        for iss in unresolved:
            badge = {"missing": "🔴 Missing", "ambiguity": "🟡 Ambiguity", "contradiction": "🔴 Contradiction"}.get(iss.kind, iss.kind)
            with st.expander(f"{badge} ({iss.severity.upper()}): {iss.description}", expanded=True):
                st.write(f"**Clarification Question:** {iss.clarification_question}")
                ans = st.text_input("Provide clarification to resolve:", key=f"res_{iss.issue_id}")
                if st.button("Apply Clarification", key=f"btn_res_{iss.issue_id}"):
                    if ans.strip() and interview is not None:
                        updated = resolve_grounding_issue(spec, interview, iss.issue_id, ans)
                        db.save_interview(interview)
                        db.save_requirement_spec(updated)
                        st.success("Specification updated and re-validated!")
                        st.rerun()

    st.divider()

    # 2. Editable Structured Specification
    st.subheader(f"Structured Requirement Specification (v{spec.version})")
    with st.form(f"spec_edit_form_{spec.spec_id}"):
        col1, col2 = st.columns(2)
        with col1:
            agent_name = st.text_input("Agent Name", value=spec.agent_name)
            business_problem = st.text_area("Business Problem", value=spec.business_problem, height=85)
            target_users = st.text_input("Target Users", value=spec.target_users)
            objective = st.text_area("Objective & Expected Behavior", value=spec.objective, height=85)
            tools_selected = st.multiselect(
                "Approved Tools",
                options=registry.list_names(),
                default=[t for t in spec.tools_required if t in registry.list_names()],
            )
        with col2:
            rules_text = st.text_area("Business Rules (one per line)", value="\n".join(spec.business_rules), height=95)
            constraints_text = st.text_area("Constraints & Safety Boundaries (one per line)", value="\n".join(spec.constraints), height=95)
            failure_text = st.text_area("Failure Scenarios (one per line)", value="\n".join(spec.failure_scenarios), height=80)
            escalation_policy = st.text_area("Escalation Policy", value=spec.escalation_policy, height=70)

        col3, col4 = st.columns(2)
        with col3:
            kb_text = st.text_area("Knowledge Sources (one per line)", value="\n".join(spec.knowledge_sources), height=68)
        with col4:
            ds_text = st.text_area("Approved Dataset Paths (one per line)", value="\n".join(spec.dataset_paths), height=68)

        save_spec_btn = st.form_submit_button("Save Specification Edits")

    if save_spec_btn:
        spec.agent_name = agent_name.strip() or spec.agent_name
        spec.business_problem = business_problem.strip()
        spec.target_users = target_users.strip()
        spec.objective = objective.strip()
        spec.tools_required = tools_selected
        spec.business_rules = [x.strip() for x in rules_text.splitlines() if x.strip()]
        spec.constraints = [x.strip() for x in constraints_text.splitlines() if x.strip()]
        spec.failure_scenarios = [x.strip() for x in failure_text.splitlines() if x.strip()]
        spec.escalation_policy = escalation_policy.strip()
        spec.knowledge_sources = [x.strip() for x in kb_text.splitlines() if x.strip()]
        spec.dataset_paths = [x.strip() for x in ds_text.splitlines() if x.strip()]
        spec.version += 1
        db.save_requirement_spec(spec)
        st.success(f"Saved Requirement Specification v{spec.version}.")
        st.rerun()

    # Functional Requirements, Assumptions, Success Metrics, I/O Contracts
    with st.expander("Functional Requirements, Acceptance Criteria, Assumptions & I/O Contracts"):
        for fr in spec.functional_requirements:
            st.markdown(f"- **{fr.req_id} [{fr.priority}] — {fr.title}**: {fr.description}  \n  _Acceptance Criteria:_ {fr.acceptance_criteria}")
        st.markdown("**Explicit Assumptions:**")
        for a in spec.assumptions:
            st.markdown(f"- {a}")
        st.markdown("**Success Metrics:**")
        for m in spec.success_metrics:
            st.markdown(f"- {m}")
        c_in, c_out = st.columns(2)
        c_in.json(spec.input_schema if hasattr(spec, "input_schema") else spec.input_contract)
        c_out.json(spec.output_contract)

    st.divider()

    # 3. Mandatory Human Approval Checkpoint
    st.subheader("Human Approval Checkpoint")
    reviewer_notes = st.text_input("Reviewer Notes (optional)", value=spec.reviewer_notes)
    b1, b2, b3 = st.columns(3)

    if b1.button("✅ Approve Requirements", type="primary", width="stretch"):
        spec.approval_status = ApprovalStatus.APPROVED
        spec.reviewer_notes = reviewer_notes.strip() or "Approved by human reviewer."
        db.save_requirement_spec(spec)
        project.approval_status = ApprovalStatus.APPROVED
        project.stage = ProjectStage.APPROVAL
        db.save_project(project)
        st.success("Requirements APPROVED! You can now generate the AI agent in **Agent Builder**.")
        st.rerun()

    if b2.button("✏️ Request Changes", width="stretch"):
        spec.approval_status = ApprovalStatus.CHANGES_REQUESTED
        spec.reviewer_notes = reviewer_notes.strip() or "Changes requested by reviewer."
        db.save_requirement_spec(spec)
        project.approval_status = ApprovalStatus.CHANGES_REQUESTED
        project.stage = ProjectStage.INTERVIEW
        db.save_project(project)
        st.warning("Marked as Changes Requested. Return to **Interview Workspace** or edit fields above.")
        st.rerun()

    if b3.button("❌ Reject Specification", width="stretch"):
        spec.approval_status = ApprovalStatus.REJECTED
        spec.reviewer_notes = reviewer_notes.strip() or "Specification rejected."
        db.save_requirement_spec(spec)
        project.approval_status = ApprovalStatus.REJECTED
        db.save_project(project)
        st.error("Specification REJECTED. Agent generation remains locked.")
        st.rerun()
