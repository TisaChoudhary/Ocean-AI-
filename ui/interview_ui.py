"""UI Section 3: Conversational Interview Workspace."""

from __future__ import annotations

import streamlit as st

from core.grounding import ground_requirements
from core.interview import (
    INTERVIEW_FIELDS,
    process_user_turn,
    start_interview,
    update_interview_field,
)
from core.llm_provider import LLMProvider
from models.database import Database
from models.schemas import Project, ProjectStage
from ui.components import render_workflow_stepper


def render_interview_workspace(
    db: Database, project: Project | None, provider: LLMProvider
) -> None:
    st.title("Interview Workspace")
    if not project:
        st.warning("No active project selected. Create one in **Create New Agent** or run a demo in **Demo Gallery**.")
        return

    render_workflow_stepper(project)

    interview = db.get_interview(project.project_id)
    if interview is None:
        interview = start_interview(project.project_id)
        db.save_interview(interview)

    left_col, right_col = st.columns([1.35, 1.0])

    with left_col:
        st.subheader("Conversational Discovery")
        st.progress(min(100, int(interview.progress_pct)), text=f"Requirement Coverage: {interview.progress_pct:.0f}% ({len(interview.collected_fields)}/{len(INTERVIEW_FIELDS)} areas)")

        chat_container = st.container(height=440)
        with chat_container:
            for msg in interview.messages:
                with st.chat_message(msg.role):
                    st.markdown(msg.content)

        user_reply = st.chat_input("Reply to the interviewer (describe requirements, tools, rules, or answer the question)...")
        if user_reply:
            interview = process_user_turn(interview, user_reply, provider=provider)
            db.save_interview(interview)
            st.rerun()

    with right_col:
        st.subheader("Collected Requirements (Editable)")
        st.caption("Edit any extracted requirement directly, then ground the specification.")

        with st.form(f"edit_interview_fields_{project.project_id}"):
            edited_values = {}
            for field in INTERVIEW_FIELDS:
                k = field["key"]
                current = interview.collected_fields.get(k, "")
                edited_values[k] = st.text_area(
                    field["label"],
                    value=current,
                    height=68,
                    placeholder=field["hint"],
                    key=f"fld_{project.project_id}_{k}",
                )
            save_edits = st.form_submit_button("Save Edited Answers")

        if save_edits:
            for k, val in edited_values.items():
                interview = update_interview_field(interview, k, val)
            db.save_interview(interview)
            st.success("Interview responses updated!")
            st.rerun()

        if st.button("Ground Requirements & Validate →", type="primary", width="stretch"):
            ds_paths = st.session_state.get(f"datasets_{project.project_id}", [])
            kb_paths = st.session_state.get(f"kb_{project.project_id}")
            existing_spec = db.get_latest_requirement_spec(project.project_id)
            spec = ground_requirements(
                project_id=project.project_id,
                interview=interview,
                dataset_paths=ds_paths or (existing_spec.dataset_paths if existing_spec else []),
                knowledge_sources_override=kb_paths if kb_paths is not None else (existing_spec.knowledge_sources if existing_spec else None),
                provider=provider,
                existing_spec=existing_spec,
            )
            db.save_requirement_spec(spec)
            project.stage = ProjectStage.GROUNDING
            project.approval_status = spec.approval_status
            db.save_project(project)
            st.session_state["nav_page"] = "Requirements Review"
            st.rerun()
