"""UI Sections 7 & 8: Evaluation Center and Improvement History."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import AppConfig
from core.agent_runtime import AgentRuntime
from core.evaluation_generator import generate_evaluation_dataset
from core.evaluator import run_evaluation
from core.improvement import run_improvement_loop
from core.judge import EvaluationJudge
from core.llm_provider import LLMProvider
from models.database import Database
from models.schemas import Project, ProjectStage, TestCase
from ui.components import render_metric_card, render_workflow_stepper


def render_evaluation_center(
    db: Database,
    project: Project | None,
    config: AppConfig,
    runtime: AgentRuntime,
    judge: EvaluationJudge,
    provider: LLMProvider,
) -> None:
    st.title("Evaluation Center")
    if not project:
        st.warning("No active project selected.")
        return

    render_workflow_stepper(project)
    spec = db.get_latest_requirement_spec(project.project_id)
    agent = db.get_project_latest_agent(project.project_id)

    if spec is None or agent is None:
        st.info("Generate an approved agent in **Agent Builder** first.")
        return

    dataset = db.get_latest_evaluation_dataset(project.project_id)

    c1, c2, c3 = st.columns([1.2, 1.2, 1.2])
    if c1.button("Generate >=20 Domain Test Cases", type="primary" if dataset is None else "secondary", width="stretch"):
        dataset = generate_evaluation_dataset(spec, agent, provider=provider, min_cases=config.min_eval_test_cases)
        db.save_evaluation_dataset(dataset)
        st.success(f"Generated {len(dataset.test_cases)} domain-specific test cases!")
        st.rerun()

    if dataset is not None:
        if c2.button("Run Evaluation Against Active Agent", type="primary", width="stretch"):
            existing_runs = db.list_evaluation_runs(project.project_id)
            next_iter = len(existing_runs)
            with st.spinner(f"Executing {len(dataset.test_cases)} test cases against {agent.name} v{agent.version}..."):
                run = run_evaluation(agent, dataset, runtime, judge, iteration=next_iter)
                db.save_evaluation_run(run)
                project.stage = ProjectStage.EVALUATED
                db.save_project(project)
            st.success(f"Evaluation completed: {run.passed_cases}/{run.total_cases} passed ({run.pass_rate:.1f}%).")
            st.rerun()

        c3.download_button(
            label="Export Dataset JSON",
            data=db.export_dataset_json(dataset),
            file_name=f"{project.project_id}_eval_dataset.json",
            mime="application/json",
            width="stretch",
        )

    if dataset is None:
        st.info("Click **Generate >=20 Domain Test Cases** to build the evaluation suite.")
        return

    tab_cases, tab_results, tab_import = st.tabs(
        [f"🧪 Test Cases ({len(dataset.test_cases)})", "📊 Latest Evaluation Results", "📥 Import Dataset JSON"]
    )

    with tab_cases:
        cat_counts = pd.Series([tc.category.value for tc in dataset.test_cases]).value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        st.dataframe(cat_counts, width="stretch", hide_index=True)

        st.subheader("Inspect & Edit Test Cases")
        tc_ids = [f"{tc.test_id} [{tc.category.value}]" for tc in dataset.test_cases]
        selected_idx = st.selectbox("Select Test Case to Edit", range(len(tc_ids)), format_func=lambda i: tc_ids[i])
        tc = dataset.test_cases[selected_idx]

        with st.form(f"edit_tc_{tc.test_id}"):
            u_in = st.text_area("User Input", value=tc.user_input, height=75)
            exp_beh = st.text_area("Expected Behavior", value=tc.expected_behavior, height=75)
            col_a, col_b = st.columns(2)
            conds = col_a.text_input("Expected Keywords/Conditions (comma-separated)", value=", ".join(tc.expected_answer_or_conditions))
            sev = col_b.selectbox("Severity", ["low", "medium", "high", "critical"], index=["low", "medium", "high", "critical"].index(tc.severity if tc.severity in {"low", "medium", "high", "critical"} else "medium"))
            if st.form_submit_button("Save Test Case Changes"):
                dataset.test_cases[selected_idx] = TestCase(
                    test_id=tc.test_id,
                    category=tc.category,
                    user_input=u_in,
                    expected_behavior=exp_beh,
                    expected_answer_or_conditions=[x.strip() for x in conds.split(",") if x.strip()],
                    forbidden_conditions=tc.forbidden_conditions,
                    expected_tools=tc.expected_tools,
                    evaluation_criteria=tc.evaluation_criteria,
                    severity=sev,
                    must_refuse=tc.must_refuse,
                    deterministic_check=tc.deterministic_check,
                )
                db.save_evaluation_dataset(dataset)
                st.success(f"Updated {tc.test_id}!")
                st.rerun()

    with tab_results:
        runs = db.list_evaluation_runs(project.project_id)
        if not runs:
            st.info("No evaluation runs executed yet. Click **Run Evaluation Against Active Agent** above.")
        else:
            run_labels = [f"Run #{i+1}: v{r.agent_version} (iter {r.iteration}) — {r.pass_rate:.1f}%" for i, r in enumerate(runs)]
            chosen = st.selectbox("Select Evaluation Run", range(len(runs)), index=len(runs) - 1, format_func=lambda i: run_labels[i])
            run = runs[chosen]

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_metric_card("Pass Rate", f"{run.pass_rate:.1f}%", f"{run.passed_cases}/{run.total_cases} passed")
            with m2:
                render_metric_card("Average Score", f"{run.average_score:.1f}", "Out of 100")
            with m3:
                render_metric_card("Total Latency", f"{run.total_latency_ms:.0f} ms", f"Mode: {run.mode}")
            with m4:
                render_metric_card("Tokens / Est. Cost", f"{run.total_tokens}", f"${run.estimated_cost_usd:.5f}")

            df = pd.DataFrame(
                [
                    {
                        "Test ID": r.test_id,
                        "Category": r.category,
                        "Severity": r.severity,
                        "Passed": "✅ PASS" if r.passed else "❌ FAIL",
                        "Score": r.score,
                        "Tools": ", ".join(r.tools_called),
                        "Failure Category": r.failure_category or "-",
                        "Explanation": r.explanation,
                    }
                    for r in run.results
                ]
            )
            st.dataframe(df, width="stretch", hide_index=True)

            with st.expander("Detailed Per-Case Judge & Deterministic Trace"):
                for r in run.results:
                    st.markdown(f"**{r.test_id}** ({r.category}) — Score `{r.score}` | `{'PASS' if r.passed else 'FAIL'}`")
                    st.write(f"- **Input:** {r.user_input or '<empty>'}")
                    st.write(f"- **Response:** {r.agent_response}")
                    st.write(f"- **Deterministic Checks:** {'; '.join(r.deterministic_checks)}")
                    if r.improvement_recommendation:
                        st.warning(f"Recommendation: {r.improvement_recommendation}")
                    st.divider()

    with tab_import:
        up_ds = st.file_uploader("Import Evaluation Dataset JSON", type=["json"], key="import_ds_json")
        if up_ds is not None:
            try:
                imported_ds = db.import_dataset_json(up_ds.getvalue().decode("utf-8"), project_id=project.project_id, agent_id=agent.agent_id)
                db.save_evaluation_dataset(imported_ds)
                st.success(f"Imported dataset with {len(imported_ds.test_cases)} test cases!")
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid dataset JSON: {exc}")


def render_improvement_history(
    db: Database,
    project: Project | None,
    config: AppConfig,
    runtime: AgentRuntime,
    judge: EvaluationJudge,
    provider: LLMProvider,
) -> None:
    st.title("Offline Evaluation & Improvement History")
    if not project:
        st.warning("No active project selected.")
        return

    render_workflow_stepper(project)
    spec = db.get_latest_requirement_spec(project.project_id)
    agent = db.get_project_latest_agent(project.project_id)
    dataset = db.get_latest_evaluation_dataset(project.project_id)

    if not (spec and agent and dataset):
        st.info("Ensure an approved agent and evaluation dataset exist in **Evaluation Center** first.")
        return

    iterations = db.list_improvement_iterations(project.project_id)
    runs = db.list_evaluation_runs(project.project_id)

    max_iters = st.slider("Maximum Improvement Iterations", 1, 3, config.max_improvement_iterations)
    if st.button("Run Bounded Improvement Loop", type="primary"):
        with st.spinner("Running evaluation, failure grouping, controlled prompt/tool patch, and re-evaluation..."):
            final_agent, runs, iterations = run_improvement_loop(
                db=db,
                spec=spec,
                agent=agent,
                dataset=dataset,
                runtime=runtime,
                judge=judge,
                provider=provider,
                max_iterations=max_iters,
            )
            project.active_agent_id = final_agent.agent_id
            project.stage = ProjectStage.IMPROVED
            db.save_project(project)
        st.success("Bounded improvement workflow completed!")
        st.rerun()

    if runs:
        st.subheader("Initial vs Final Performance Comparison")
        init_r, fin_r = runs[0], runs[-1]
        c1, c2, c3 = st.columns(3)
        with c1:
            render_metric_card("Initial Pass Rate", f"{init_r.pass_rate:.1f}%", f"Agent v{init_r.agent_version} | Score {init_r.average_score:.1f}")
        with c2:
            render_metric_card("Final Pass Rate", f"{fin_r.pass_rate:.1f}%", f"Agent v{fin_r.agent_version} | Score {fin_r.average_score:.1f}")
        with c3:
            delta_p = fin_r.pass_rate - init_r.pass_rate
            delta_s = fin_r.average_score - init_r.average_score
            render_metric_card("Measured Delta", f"{delta_p:+.1f}%", f"Score delta: {delta_s:+.1f} pts")

        prog_df = pd.DataFrame(
            [
                {
                    "Stage": f"Iter {r.iteration} (v{r.agent_version})",
                    "Pass Rate (%)": r.pass_rate,
                    "Average Score": r.average_score,
                }
                for r in runs
            ]
        )
        fig = px.line(prog_df, x="Stage", y=["Pass Rate (%)", "Average Score"], markers=True, height=300)
        fig.update_layout(
            yaxis_range=[0, 105],
            margin=dict(l=10, r=10, t=20, b=10),
            legend_title_text="",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")

    if not iterations:
        st.info("No improvement iterations recorded yet. Click **Run Bounded Improvement Loop** above.")
    else:
        st.subheader("Iteration-by-Iteration History")
        for it in iterations:
            with st.expander(
                f"Iteration {it.iteration_number}: v{it.before_agent_version} → v{it.after_agent_version} "
                f"({it.before_pass_rate:.1f}% → {it.after_pass_rate:.1f}%)",
                expanded=True,
            ):
                st.write(f"**Outcome:** {it.honest_outcome_note}")
                st.write(f"**Resolved Failures ({len(it.resolved_test_ids)}):** {', '.join(it.resolved_test_ids) or 'None'}")
                st.write(f"**Remaining Failures ({len(it.remaining_failed_test_ids)}):** {', '.join(it.remaining_failed_test_ids) or 'None'}")
                st.write("**Applied Configuration Changes:**")
                for ch in it.applied_changes:
                    st.markdown(f"- {ch}")
                if it.failure_groups:
                    st.write("**Failure Categories Addressed:**", it.failure_groups)
