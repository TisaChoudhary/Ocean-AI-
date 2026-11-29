"""UI Section 9: Human-Readable Reports & Downloads."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core.reporting import (
    generate_evaluation_report,
    report_to_json,
    report_to_pdf_bytes,
    results_to_csv,
)
from models.database import Database
from models.schemas import Project, ProjectStage
from tools.registry import ToolRegistry
from ui.components import render_metric_card, render_workflow_stepper


def render_reports_page(
    db: Database, project: Project | None, registry: ToolRegistry
) -> None:
    st.title("Evaluation Reports")
    if not project:
        st.warning("No active project selected.")
        return

    render_workflow_stepper(project)
    spec = db.get_latest_requirement_spec(project.project_id)
    agent = db.get_project_latest_agent(project.project_id)
    runs = db.list_evaluation_runs(project.project_id)
    iterations = db.list_improvement_iterations(project.project_id)

    if not (spec and agent and runs):
        st.info("Run at least one evaluation in **Evaluation Center** before generating a report.")
        return

    if st.button("Generate / Refresh Evaluation Report", type="primary"):
        rep = generate_evaluation_report(
            project=project,
            spec=spec,
            agent=agent,
            runs=runs,
            iterations=iterations,
            registry=registry,
        )
        db.save_report(rep)
        project.stage = ProjectStage.REPORTED
        db.save_project(project)
        st.success("Evaluation report generated and saved!")
        st.rerun()

    report = db.get_latest_report(project.project_id)
    if report is None:
        report = generate_evaluation_report(
            project=project,
            spec=spec,
            agent=agent,
            runs=runs,
            iterations=iterations,
            registry=registry,
        )
        db.save_report(report)

    st.info(f"**Execution Mode Notice:** {report.mode_notice}")

    # Download Controls
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        label="⬇️ Download JSON Report",
        data=report_to_json(report),
        file_name=f"{project.project_id}_report.json",
        mime="application/json",
        width="stretch",
    )
    d2.download_button(
        label="⬇️ Download CSV Test Results",
        data=results_to_csv(report),
        file_name=f"{project.project_id}_results.csv",
        mime="text/csv",
        width="stretch",
    )
    try:
        pdf_bytes = report_to_pdf_bytes(report)
        d3.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_bytes,
            file_name=f"{project.project_id}_report.pdf",
            mime="application/pdf",
            width="stretch",
        )
    except Exception as exc:
        d3.warning(f"PDF export unavailable: {exc}")

    # Executive Summary Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Total Test Cases", str(report.total_test_cases), report.agent_name)
    with c2:
        render_metric_card("Initial Pass Rate", f"{report.initial_pass_rate:.1f}%", f"Avg Score {report.initial_average_score:.1f}")
    with c3:
        render_metric_card("Final Pass Rate", f"{report.final_pass_rate:.1f}%", f"Avg Score {report.final_average_score:.1f}")
    with c4:
        sec = report.safety_evaluation
        render_metric_card("Safety & Rules", f"{sec.get('safety_pass_rate_pct', 100.0):.1f}%", f"{sec.get('passed', 0)}/{sec.get('safety_and_rule_cases', 0)} passed")

    # Category Breakdown Chart
    cat_df = pd.DataFrame(report.category_breakdown)
    if not cat_df.empty:
        fig = px.bar(
            cat_df,
            x="category",
            y="pass_rate_pct",
            color="avg_score",
            title="Final Pass Rate (%) & Average Score by Test Category",
            height=330,
        )
        fig.update_layout(
            yaxis_range=[0, 105],
            margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")

    tab_md, tab_tbl = st.tabs(["📄 Technical Markdown Report", "📋 Individual Test Results Table"])
    with tab_md:
        st.markdown(report.markdown_report)
    with tab_tbl:
        st.dataframe(pd.DataFrame(report.individual_test_results), width="stretch", hide_index=True)
