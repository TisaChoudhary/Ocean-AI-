"""AgentForge AI — The Agent That Builds Agents.

Main Streamlit application entrypoint connecting all 10 SaaS workspace views.
"""

from __future__ import annotations

import streamlit as st

from config import load_config
from core.agent_runtime import AgentRuntime
from core.judge import EvaluationJudge
from core.llm_provider import LLMProvider
from models.database import Database
from tools.registry import ToolRegistry
from ui.agent_ui import render_agent_builder, render_tool_registry
from ui.components import render_mode_banner, select_active_project
from ui.dashboard import render_create_new_agent, render_overview_dashboard
from ui.demos_ui import render_demo_gallery
from ui.evaluation_ui import render_evaluation_center, render_improvement_history
from ui.interview_ui import render_interview_workspace
from ui.reports_ui import render_reports_page
from ui.requirements_ui import render_requirements_review
from ui.styles import get_theme_css

NAV_ITEMS = [
    "Overview Dashboard",
    "Create New Agent",
    "Interview Workspace",
    "Requirements Review",
    "Agent Builder",
    "Tool Registry",
    "Evaluation Center",
    "Improvement History",
    "Reports",
    "Demo Gallery",
]


def main() -> None:
    st.set_page_config(
        page_title="AgentForge AI — Agent Factory",
        page_icon="⚒️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Overview Dashboard"

    st.markdown(get_theme_css(st.session_state["dark_mode"]), unsafe_allow_html=True)

    config = load_config()

    # Optional in-session provider override (never written to disk)
    with st.sidebar:
        st.markdown("## ⚒️ AgentForge AI")
        st.caption("The Agent That Builds Agents")

        dark_toggle = st.toggle("Dark Theme", value=st.session_state["dark_mode"])
        if dark_toggle != st.session_state["dark_mode"]:
            st.session_state["dark_mode"] = dark_toggle
            st.rerun()

        st.divider()
        selected_nav = st.radio(
            "Navigation",
            NAV_ITEMS,
            index=NAV_ITEMS.index(st.session_state["nav_page"])
            if st.session_state["nav_page"] in NAV_ITEMS
            else 0,
        )
        st.session_state["nav_page"] = selected_nav

        db = Database(config.db_path)
        projects = db.list_projects()
        st.divider()
        st.subheader("Active Project")
        if projects:
            proj_ids = [p.project_id for p in projects]
            proj_names = {p.project_id: p.name for p in projects}
            cur_id = st.session_state.get("active_project_id", proj_ids[0])
            if cur_id not in proj_ids:
                cur_id = proj_ids[0]
            chosen_id = st.selectbox(
                "Switch Project",
                proj_ids,
                index=proj_ids.index(cur_id),
                format_func=lambda pid: proj_names[pid],
            )
            st.session_state["active_project_id"] = chosen_id
        else:
            st.caption("No projects created yet.")

        st.divider()
        with st.expander("LLM Provider Settings"):
            session_key = st.text_input(
                "API Key (session-only)",
                value=st.session_state.get("session_api_key", ""),
                type="password",
                placeholder="Leave blank for Offline Mode",
            )
            st.session_state["session_api_key"] = session_key
            session_base = st.text_input(
                "Base URL",
                value=st.session_state.get("session_base_url", config.base_url),
            )
            st.session_state["session_base_url"] = session_base
            session_model = st.text_input(
                "Model",
                value=st.session_state.get("session_model", config.model),
            )
            st.session_state["session_model"] = session_model
            force_off = st.checkbox(
                "Force Offline / Demo Mode",
                value=st.session_state.get("session_force_offline", config.force_offline),
            )
            st.session_state["session_force_offline"] = force_off

    if st.session_state.get("session_api_key"):
        config.api_key = st.session_state["session_api_key"]
    if st.session_state.get("session_base_url"):
        config.base_url = st.session_state["session_base_url"]
    if st.session_state.get("session_model"):
        config.model = st.session_state["session_model"]
    config.force_offline = bool(st.session_state.get("session_force_offline", config.force_offline))

    provider = LLMProvider(config)
    registry = ToolRegistry(db=db)
    runtime = AgentRuntime(registry=registry, provider=provider)
    judge = EvaluationJudge(provider=provider)
    active_project = select_active_project(db)

    render_mode_banner(config)

    page = st.session_state["nav_page"]
    if page == "Overview Dashboard":
        render_overview_dashboard(db)
    elif page == "Create New Agent":
        render_create_new_agent(db, provider)
    elif page == "Interview Workspace":
        render_interview_workspace(db, active_project, provider)
    elif page == "Requirements Review":
        render_requirements_review(db, active_project, provider, registry)
    elif page == "Agent Builder":
        render_agent_builder(db, active_project, config, runtime)
    elif page == "Tool Registry":
        render_tool_registry(db, active_project, registry)
    elif page == "Evaluation Center":
        render_evaluation_center(db, active_project, config, runtime, judge, provider)
    elif page == "Improvement History":
        render_improvement_history(db, active_project, config, runtime, judge, provider)
    elif page == "Reports":
        render_reports_page(db, active_project, registry)
    elif page == "Demo Gallery":
        render_demo_gallery(db, config)


if __name__ == "__main__":
    main()
