"""UI Section 10: Executable Demo Gallery."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import AppConfig, SAMPLE_DATA_DIR
from demos.customer_support import run_customer_support_demo
from demos.data_analysis import run_data_analysis_demo
from models.database import Database


def render_demo_gallery(db: Database, config: AppConfig) -> None:
    st.title("Demo Gallery")
    st.caption(
        "Execute both end-to-end demonstrations through the live AgentForge AI lifecycle "
        "(Interview → Grounding → Human Approval → Agent Builder → 22 Evaluation Tests → Improvement Loop → Report)."
    )

    if st.session_state.get("demo_flash"):
        st.success(st.session_state.pop("demo_flash"))

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🛍️ Demo 1: Customer Support Agent")
        st.write(
            "Builds **OrderCare Support Agent** for answering questions about orders, shipping, returns, and refunds "
            "using `orders.csv` and `support_policy.md` without inventing order data."
        )
        with st.expander("Preview Sample Orders Dataset (orders.csv)"):
            st.dataframe(pd.read_csv(SAMPLE_DATA_DIR / "orders.csv"), width="stretch", hide_index=True)

        if st.button("▶ Run Customer Support Demo End-to-End", type="primary", width="stretch"):
            with st.spinner("Running full Customer Support Agent lifecycle..."):
                res = run_customer_support_demo(db, config, reset_existing=True)
            st.session_state["active_project_id"] = res["project"].project_id
            st.session_state["demo_flash"] = (
                f"Demo 1 complete! Initial pass rate: **{res['runs'][0].pass_rate:.1f}%** → "
                f"Final pass rate: **{res['runs'][-1].pass_rate:.1f}%** across {len(res['dataset'].test_cases)} tests."
            )
            st.rerun()

        existing_d1 = db.get_project_by_demo_key("demo_customer_support")
        if existing_d1:
            b1, b2 = st.columns(2)
            if b1.button("💬 Chat with OrderCare", key="d1_chat", width="stretch"):
                st.session_state["active_project_id"] = existing_d1.project_id
                st.session_state["nav_page"] = "Agent Builder"
                st.rerun()
            if b2.button("📄 View Demo 1 Report", key="d1_rep", width="stretch"):
                st.session_state["active_project_id"] = existing_d1.project_id
                st.session_state["nav_page"] = "Reports"
                st.rerun()

    with col2:
        st.markdown("### 📈 Demo 2: Data Analysis Assistant")
        st.write(
            "Builds **RevenuePulse Analyst** for answering questions about 2026 sales performance, revenue, profit, "
            "and gross margins using `sales_data.csv`, `analytics_glossary.md`, `data_lookup`, and `calculator`."
        )
        with st.expander("Preview Sample Sales Dataset (sales_data.csv)"):
            st.dataframe(pd.read_csv(SAMPLE_DATA_DIR / "sales_data.csv"), width="stretch", hide_index=True)

        if st.button("▶ Run Data Analysis Demo End-to-End", type="primary", width="stretch"):
            with st.spinner("Running full Data Analysis Assistant lifecycle..."):
                res = run_data_analysis_demo(db, config, reset_existing=True)
            st.session_state["active_project_id"] = res["project"].project_id
            st.session_state["demo_flash"] = (
                f"Demo 2 complete! Initial pass rate: **{res['runs'][0].pass_rate:.1f}%** → "
                f"Final pass rate: **{res['runs'][-1].pass_rate:.1f}%** across {len(res['dataset'].test_cases)} tests."
            )
            st.rerun()

        existing_d2 = db.get_project_by_demo_key("demo_data_analysis")
        if existing_d2:
            b1, b2 = st.columns(2)
            if b1.button("💬 Chat with RevenuePulse", key="d2_chat", width="stretch"):
                st.session_state["active_project_id"] = existing_d2.project_id
                st.session_state["nav_page"] = "Agent Builder"
                st.rerun()
            if b2.button("📄 View Demo 2 Report", key="d2_rep", width="stretch"):
                st.session_state["active_project_id"] = existing_d2.project_id
                st.session_state["nav_page"] = "Reports"
                st.rerun()
