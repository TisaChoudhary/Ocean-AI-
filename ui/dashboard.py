"""UI Sections 1 & 2: Overview Dashboard and Create New Agent."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config import SAMPLE_DATA_DIR
from core.interview import start_interview
from core.llm_provider import LLMProvider
from models.database import Database
from models.schemas import Project, ProjectStage
from ui.components import render_metric_card

PROMPT_TEMPLATES = {
    "Custom Blank Agent": "",
    "Customer Support Specialist": (
        "Agent Name: SupportDesk AI\n"
        "Business Problem: Answer customer questions about orders, shipping, returns, and refunds using approved policy and order data.\n"
        "Target Users: Online store customers\n"
        "Available Tools: data_lookup, knowledge_search, datetime_tool, calculator\n"
        "Business Rules: Standard 30-day return window; autonomous refund limit $150; never invent order IDs."
    ),
    "Business Data Analyst": (
        "Agent Name: InsightPulse Analyst\n"
        "Business Problem: Analyze sales performance, revenue, profit, and margins from approved datasets.\n"
        "Target Users: Business executives and sales managers\n"
        "Available Tools: data_lookup, calculator, knowledge_search, datetime_tool\n"
        "Business Rules: Always calculate percentages with calculator tool; never fabricate figures outside the dataset."
    ),
}


def render_overview_dashboard(db: Database) -> None:
    st.title("Overview Dashboard")
    st.caption("Monitor generated agents, evaluation pass rates, pending human approvals, and recent activity.")

    metrics = db.get_dashboard_metrics()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Total Agents Created", str(metrics["total_agents"]), f"Across {metrics['total_projects']} project(s)")
    with c2:
        render_metric_card("Total Evaluation Runs", str(metrics["total_evaluation_runs"]), "Hybrid AI + deterministic")
    with c3:
        render_metric_card("Average Pass Rate", f"{metrics['average_pass_rate']:.1f}%", "Across all evaluation runs")
    with c4:
        render_metric_card("Pending Approvals", str(metrics["pending_approvals"]), "Human checkpoint queue")

    col_left, col_right = st.columns([1.25, 1.0])

    with col_left:
        st.subheader("Recent Projects")
        projects = metrics["recent_projects"]
        if not projects:
            st.info(
                "No projects yet. Go to **Create New Agent** to design your own agent, or open **Demo Gallery** "
                "to run the Customer Support and Data Analysis demos."
            )
        else:
            for p in projects:
                with st.container():
                    cols = st.columns([3, 1.4, 1.2])
                    cols[0].markdown(f"**{p.name}**  \n<small>{p.description[:95]}</small>", unsafe_allow_html=True)
                    cols[1].markdown(
                        f"`{p.stage.value}`  \nApproval: `{p.approval_status.value}`"
                    )
                    if cols[2].button("Open", key=f"dash_open_{p.project_id}", width="stretch"):
                        st.session_state["active_project_id"] = p.project_id
                        st.session_state["nav_page"] = "Interview Workspace"
                        st.rerun()

    with col_right:
        st.subheader("Recent Evaluation Activity")
        runs = metrics["recent_runs"]
        if not runs:
            st.info("No evaluation runs recorded yet. Generate an agent and run tests in **Evaluation Center**.")
        else:
            chart_df = pd.DataFrame(
                [
                    {
                        "Run": f"{r.agent_id[:8]} v{r.agent_version} (it.{r.iteration})",
                        "Pass Rate (%)": r.pass_rate,
                        "Avg Score": r.average_score,
                    }
                    for r in reversed(runs)
                ]
            )
            fig = px.bar(
                chart_df,
                x="Run",
                y=["Pass Rate (%)", "Avg Score"],
                barmode="group",
                height=300,
            )
            fig.update_layout(
                margin=dict(l=10, r=10, t=20, b=10),
                legend_title_text="",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch")


def render_create_new_agent(db: Database, provider: LLMProvider) -> None:
    st.title("Create New Agent")
    st.caption("Start a new AI agent factory project, optionally attach datasets/knowledge files, and launch the intake interview.")

    uploads_dir = SAMPLE_DATA_DIR / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    with st.form("create_project_form"):
        name = st.text_input("Project / Agent Initiative Name", placeholder="e.g., Acme Billing & Order Assistant")
        template_choice = st.selectbox("Reusable Prompt Template (Optional)", list(PROMPT_TEMPLATES.keys()))
        initial_desc = st.text_area(
            "Describe the agent you want to build",
            value=PROMPT_TEMPLATES[template_choice],
            height=140,
            placeholder="Example: I need a customer support AI agent that answers questions about orders, shipping, returns, and refunds...",
        )

        col1, col2 = st.columns(2)
        with col1:
            uploaded_csvs = st.file_uploader(
                "Attach Structured CSV/JSON Datasets (Optional)",
                type=["csv", "json"],
                accept_multiple_files=True,
            )
            sample_ds = st.multiselect(
                "Or attach built-in sample datasets",
                ["orders.csv", "sales_data.csv"],
            )
        with col2:
            uploaded_docs = st.file_uploader(
                "Attach Knowledge Base Docs (.md / .txt) (Optional)",
                type=["md", "txt"],
                accept_multiple_files=True,
            )
            sample_kb = st.multiselect(
                "Or attach built-in knowledge docs",
                ["support_policy.md", "analytics_glossary.md"],
            )

        submitted = st.form_submit_button("Create Project & Start Interview", type="primary")

    if submitted:
        if not name.strip():
            st.error("Please enter a project name.")
            return

        project = Project(
            name=name.strip(),
            description=initial_desc.strip()[:220] or "Custom AI agent project",
            stage=ProjectStage.INTERVIEW,
        )
        db.save_project(project)

        dataset_paths = [str(SAMPLE_DATA_DIR / s) for s in sample_ds]
        for f in uploaded_csvs or []:
            dest = uploads_dir / f"{project.project_id}_{Path(f.name).name}"
            dest.write_bytes(f.getvalue())
            dataset_paths.append(str(dest))

        kb_paths = [str(SAMPLE_DATA_DIR / k) for k in sample_kb]
        for f in uploaded_docs or []:
            dest = uploads_dir / f"{project.project_id}_{Path(f.name).name}"
            dest.write_bytes(f.getvalue())
            kb_paths.append(str(dest))

        st.session_state[f"datasets_{project.project_id}"] = dataset_paths
        st.session_state[f"kb_{project.project_id}"] = kb_paths

        if initial_desc.strip():
            from core.interview import process_user_turn
            interview = start_interview(project.project_id)
            interview = process_user_turn(interview, initial_desc.strip(), provider=provider)
        else:
            interview = start_interview(project.project_id)
        db.save_interview(interview)

        st.session_state["active_project_id"] = project.project_id
        st.session_state["nav_page"] = "Interview Workspace"
        st.success(f"Created project **{project.name}**!")
        st.rerun()
