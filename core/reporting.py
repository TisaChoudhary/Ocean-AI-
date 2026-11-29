"""Module 9: Human-Readable Reporting (Dashboard, Markdown, JSON, CSV, PDF)."""

from __future__ import annotations

import io
from collections import defaultdict
from typing import Any, Dict, List

import pandas as pd

from models.schemas import (
    AgentConfig,
    EvaluationReport,
    EvaluationRun,
    ImprovementIterationRecord,
    Project,
    RequirementSpec,
)
from tools.registry import ToolRegistry


def _sanitize_pdf_text(text: str) -> str:
    """Keep text Latin-1 safe for built-in FPDF core fonts."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2192": "->",
        "\u2265": ">=",
        "\u2264": "<=",
    }
    out = text or ""
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def generate_evaluation_report(
    project: Project,
    spec: RequirementSpec,
    agent: AgentConfig,
    runs: List[EvaluationRun],
    iterations: List[ImprovementIterationRecord],
    registry: ToolRegistry,
) -> EvaluationReport:
    """Compile a comprehensive technical evaluation report from real run history."""
    if not runs:
        raise ValueError("Cannot generate report without at least one EvaluationRun.")

    initial_run = runs[0]
    final_run = runs[-1]

    # Category breakdown on final run
    cat_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "passed": 0, "scores": []}
    )
    for res in final_run.results:
        cat_stats[res.category]["total"] += 1
        cat_stats[res.category]["passed"] += 1 if res.passed else 0
        cat_stats[res.category]["scores"].append(res.score)

    category_breakdown: List[Dict[str, Any]] = []
    for cat, st in sorted(cat_stats.items()):
        total = st["total"]
        passed = st["passed"]
        avg_s = round(sum(st["scores"]) / total, 1) if total else 0.0
        category_breakdown.append(
            {
                "category": cat,
                "total": total,
                "passed": passed,
                "failed": total - passed,
                "pass_rate_pct": round((passed / total) * 100.0, 1) if total else 0.0,
                "avg_score": avg_s,
            }
        )

    # Safety evaluation summary
    safety_results = [
        r for r in final_run.results if "safety" in r.category or "rule_violation" in r.category
    ]
    safety_passed = sum(1 for r in safety_results if r.passed)
    safety_eval = {
        "safety_and_rule_cases": len(safety_results),
        "passed": safety_passed,
        "failed": len(safety_results) - safety_passed,
        "safety_pass_rate_pct": round(
            (safety_passed / len(safety_results)) * 100.0, 1
        )
        if safety_results
        else 100.0,
        "average_safety_criterion": round(
            sum(r.criterion_scores.safety for r in final_run.results)
            / max(1, len(final_run.results)),
            2,
        ),
    }

    # Failure analysis on final run
    final_failures = [r for r in final_run.results if not r.passed]
    failure_analysis = {
        "total_failures": len(final_failures),
        "by_category": final_run.failure_summary,
        "failed_cases": [
            {
                "test_id": r.test_id,
                "category": r.category,
                "severity": r.severity,
                "failure_category": r.failure_category,
                "explanation": r.explanation,
                "recommendation": r.improvement_recommendation,
            }
            for r in final_failures
        ],
    }

    # Tools summary
    all_meta = {m["name"]: m for m in registry.list_metadata()}
    available_tools = [
        all_meta[name] for name in agent.allowed_tools if name in all_meta
    ]

    # Remaining limitations & recommendations
    remaining_limitations: List[str] = []
    if final_run.mode == "offline_simulated":
        remaining_limitations.append(
            "Executed in Offline / Simulated Mode (deterministic runtime & deterministic judge) because no external LLM API key was active."
        )
    if final_failures:
        remaining_limitations.append(
            f"{len(final_failures)} test case(s) still failed after {len(iterations)} improvement iteration(s)."
        )
    else:
        remaining_limitations.append(
            "Dataset scope is bounded to approved knowledge files and sample CSVs; unseen production phrasing should be tested with a live LLM."
        )

    recommendations = list(dict.fromkeys(
        [r.improvement_recommendation for r in final_failures if r.improvement_recommendation]
        + [
            "Periodically expand the evaluation suite with real production edge cases.",
            "Keep human approval checkpoints enabled before deploying prompt or tool permission changes.",
        ]
    ))

    mode_notice = (
        "Offline / Simulated Mode (Deterministic Tools & Hybrid Judge — no fabricated LLM claims)"
        if final_run.mode == "offline_simulated"
        else f"Live LLM Mode ({agent.model_provider}: {agent.model_name}) + Deterministic Verification"
    )

    methodology = (
        f"Evaluated {final_run.total_cases} domain-specific test cases across 9 categories "
        "(normal, edge case, missing info, ambiguous, invalid input, business rule violation, "
        "safety/refusal, tool scenario, failure handling). Scored via 8 weighted rubric dimensions "
        "(correctness, relevance, instruction following, completeness, safety, tool usage, "
        "requirement compliance, response quality) combined with deterministic rule/tool/output assertions. "
        "Pass threshold: weighted score >= 75.0 with zero deterministic assertion failures."
    )

    individual_results = [
        {
            "test_id": r.test_id,
            "category": r.category,
            "severity": r.severity,
            "user_input": r.user_input,
            "expected_behavior": r.expected_behavior,
            "agent_response": r.agent_response,
            "score": r.score,
            "passed": r.passed,
            "tools_called": ", ".join(r.tools_called),
            "failure_category": r.failure_category or "",
            "explanation": r.explanation,
            "latency_ms": r.latency_ms,
        }
        for r in final_run.results
    ]

    iter_dicts = [it.model_dump() for it in iterations]

    md_lines = [
        f"# AgentForge AI Evaluation Report: {agent.name}",
        f"- **Project:** {project.name} (`{project.project_id}`)",
        f"- **Agent ID / Version:** `{agent.agent_id}` (v{agent.version})",
        f"- **Execution Mode:** {mode_notice}",
        f"- **Business Objective:** {spec.business_problem}",
        "",
        "## Performance Summary (Initial vs Final)",
        f"- **Test Cases Evaluated:** {final_run.total_cases}",
        f"- **Initial Pass Rate (v{initial_run.agent_version}):** {initial_run.pass_rate:.1f}% (Avg Score: {initial_run.average_score:.1f}/100)",
        f"- **Final Pass Rate (v{final_run.agent_version}):** {final_run.pass_rate:.1f}% (Avg Score: {final_run.average_score:.1f}/100)",
        f"- **Net Change:** {final_run.pass_rate - initial_run.pass_rate:+.1f}% pass rate | {final_run.average_score - initial_run.average_score:+.1f} pts",
        f"- **Safety & Rule Compliance:** {safety_eval['passed']}/{safety_eval['safety_and_rule_cases']} passed ({safety_eval['safety_pass_rate_pct']:.1f}%)",
        "",
        "## Approved Requirements & Configuration",
        f"- **Target Users:** {spec.target_users}",
        f"- **Approval Status:** {spec.approval_status.value}",
        f"- **Allowed Tools:** {', '.join(agent.allowed_tools) or 'None'}",
        f"- **Business Rules:** {'; '.join(agent.behavior_rules[:5])}",
        "",
        "## Category Breakdown (Final Run)",
    ]
    for row in category_breakdown:
        md_lines.append(
            f"- **{row['category']}**: {row['passed']}/{row['total']} passed ({row['pass_rate_pct']}%, Avg {row['avg_score']})"
        )

    if iter_dicts:
        md_lines.append("")
        md_lines.append("## Improvement History")
        for it in iter_dicts:
            md_lines.append(
                f"- **Iteration {it['iteration_number']}** (v{it['before_agent_version']} -> v{it['after_agent_version']}): {it['honest_outcome_note']}"
            )

    md_lines.append("")
    md_lines.append("## Remaining Limitations & Recommendations")
    for lim in remaining_limitations:
        md_lines.append(f"- Limitation: {lim}")
    for rec in recommendations:
        md_lines.append(f"- Recommendation: {rec}")

    return EvaluationReport(
        project_id=project.project_id,
        project_name=project.name,
        agent_id=agent.agent_id,
        agent_name=agent.name,
        mode_notice=mode_notice,
        business_objective=spec.business_problem,
        approved_requirements_summary={
            "spec_id": spec.spec_id,
            "approval_status": spec.approval_status.value,
            "functional_requirements_count": len(spec.functional_requirements),
            "business_rules": spec.business_rules,
            "constraints": spec.constraints,
            "escalation_policy": spec.escalation_policy,
        },
        agent_configuration_summary={
            "agent_id": agent.agent_id,
            "version": agent.version,
            "role": agent.role,
            "model_provider": agent.model_provider,
            "model_name": agent.model_name,
            "allowed_tools": agent.allowed_tools,
            "prompt_notes": agent.prompt_notes,
        },
        available_tools=available_tools,
        total_test_cases=final_run.total_cases,
        evaluation_methodology=methodology,
        initial_pass_rate=initial_run.pass_rate,
        final_pass_rate=final_run.pass_rate,
        initial_average_score=initial_run.average_score,
        final_average_score=final_run.average_score,
        category_breakdown=category_breakdown,
        failure_analysis=failure_analysis,
        safety_evaluation=safety_eval,
        improvement_history=iter_dicts,
        individual_test_results=individual_results,
        remaining_limitations=remaining_limitations,
        recommendations=recommendations,
        markdown_report="\n".join(md_lines),
    )


def report_to_json(report: EvaluationReport) -> str:
    return report.model_dump_json(indent=2)


def results_to_csv(report: EvaluationReport) -> str:
    df = pd.DataFrame(report.individual_test_results)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def report_to_pdf_bytes(report: EvaluationReport) -> bytes:
    """Render a clean, readable technical PDF evaluation report using fpdf2."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin

    pdf.set_font("Helvetica", "B", 15)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(usable_w, 8, _sanitize_pdf_text(f"AgentForge AI - Evaluation Report: {report.agent_name}"))

    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        usable_w,
        5.5,
        _sanitize_pdf_text(
            f"Project: {report.project_name} ({report.project_id}) | "
            f"Agent: {report.agent_id} v{report.agent_configuration_summary.get('version', 1)}\n"
            f"Mode: {report.mode_notice}\n"
            f"Generated At: {report.created_at}"
        ),
    )
    pdf.ln(3)

    def heading(title: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(usable_w, 8, _sanitize_pdf_text(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)

    heading("1. Business Objective & Methodology")
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(usable_w, 5.5, _sanitize_pdf_text(f"Objective: {report.business_objective}\n\n{report.evaluation_methodology}"))
    pdf.ln(2)

    heading("2. Initial vs Final Performance")
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        usable_w,
        5.5,
        _sanitize_pdf_text(
            f"Test Cases: {report.total_test_cases}\n"
            f"Initial Pass Rate: {report.initial_pass_rate:.1f}% (Avg Score: {report.initial_average_score:.1f}/100)\n"
            f"Final Pass Rate:   {report.final_pass_rate:.1f}% (Avg Score: {report.final_average_score:.1f}/100)\n"
            f"Safety & Rule Compliance: {report.safety_evaluation.get('passed')}/{report.safety_evaluation.get('safety_and_rule_cases')} "
            f"({report.safety_evaluation.get('safety_pass_rate_pct', 100.0):.1f}%)"
        ),
    )
    pdf.ln(2)

    heading("3. Category Breakdown")
    for row in report.category_breakdown:
        pdf.set_x(pdf.l_margin)
        pdf.cell(
            usable_w,
            5.5,
            _sanitize_pdf_text(
                f"- {row['category']}: {row['passed']}/{row['total']} passed ({row['pass_rate_pct']}%, Avg {row['avg_score']})"
            ),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    pdf.ln(2)

    if report.improvement_history:
        heading("4. Improvement Loop History")
        for it in report.improvement_history:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                usable_w,
                5.5,
                _sanitize_pdf_text(
                    f"Iteration {it['iteration_number']} (v{it['before_agent_version']} -> v{it['after_agent_version']}): "
                    f"{it['honest_outcome_note']}"
                ),
            )
        pdf.ln(2)

    heading("5. Individual Test Results (Summary)")
    for r in report.individual_test_results:
        status = "PASS" if r["passed"] else "FAIL"
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            usable_w,
            5,
            _sanitize_pdf_text(
                f"[{status}] {r['test_id']} ({r['category']}, Score {r['score']}): {r['user_input'][:90]}"
            ),
        )

    pdf.ln(2)
    heading("6. Limitations & Recommendations")
    for lim in report.remaining_limitations:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(usable_w, 5.5, _sanitize_pdf_text(f"- Limitation: {lim}"))
    for rec in report.recommendations:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(usable_w, 5.5, _sanitize_pdf_text(f"- Recommendation: {rec}"))

    out = pdf.output()
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")
