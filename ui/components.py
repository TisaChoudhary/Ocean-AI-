"""Reusable Streamlit UI components for AgentForge AI."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from config import AppConfig
from models.database import Database
from models.schemas import ApprovalStatus, Project, ProjectStage

STAGE_ORDER = [
    (ProjectStage.INTERVIEW, "1. Interview"),
    (ProjectStage.GROUNDING, "2. Grounding"),
    (ProjectStage.APPROVAL, "3. Human Approval"),
    (ProjectStage.AGENT_GENERATED, "4. Agent Built"),
    (ProjectStage.EVALUATED, "5. Evaluated"),
    (ProjectStage.IMPROVED, "6. Improved"),
    (ProjectStage.REPORTED, "7. Reported"),
]


def render_mode_banner(config: AppConfig) -> None:
    if config.is_offline:
        st.info(
            "**Mode: Offline / Simulated Mode (Deterministic)** — Running without an external LLM API key. "
            "All tool executions (`data_lookup`, `calculator`, `knowledge_search`, `datetime_tool`), "
            "deterministic checks, and evaluation scoring run reproducibly and are explicitly labeled.",
            icon="🧪",
        )
    else:
        st.success(
            f"**Mode: Live LLM Connected** — Provider: `{config.provider_name}` | Model: `{config.model}`",
            icon="⚡",
        )


def render_workflow_stepper(project: Optional[Project]) -> None:
    if not project:
        return
    stage_values = [s.value for s, _ in STAGE_ORDER]
    current_idx = stage_values.index(project.stage.value) if project.stage.value in stage_values else 0
    pills = []
    for idx, (_, label) in enumerate(STAGE_ORDER):
        if idx < current_idx:
            cls = "af-step-item af-step-done"
            prefix = "✓ "
        elif idx == current_idx:
            cls = "af-step-item af-step-active"
            prefix = "● "
        else:
            cls = "af-step-item"
            prefix = ""
        pills.append(f'<span class="{cls}">{prefix}{label}</span>')

    approval_color = {
        ApprovalStatus.APPROVED: "af-badge-green",
        ApprovalStatus.PENDING: "af-badge-amber",
        ApprovalStatus.CHANGES_REQUESTED: "af-badge-amber",
        ApprovalStatus.REJECTED: "af-badge-red",
    }[project.approval_status]

    st.markdown(
        f"""
        <div class="af-stepper">
            <span style="font-weight:700;margin-right:0.5rem;">{project.name}</span>
            <span class="af-badge {approval_color}" style="margin-right:0.6rem;">
                Approval: {project.approval_status.value.replace('_', ' ').title()}
            </span>
            {''.join(pills)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtitle: str = "") -> None:
    sub_html = f'<div class="af-metric-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="af-card">
            <div class="af-metric-label">{label}</div>
            <div class="af-metric-val">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def select_active_project(db: Database) -> Optional[Project]:
    projects = db.list_projects()
    if not projects:
        return None
    active_id = st.session_state.get("active_project_id")
    if active_id:
        found = next((p for p in projects if p.project_id == active_id), None)
        if found:
            return found
    st.session_state["active_project_id"] = projects[0].project_id
    return projects[0]
