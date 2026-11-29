"""Module 7: Bounded Offline Evaluation & Improvement Loop (max 2 iterations default)."""

from __future__ import annotations

from typing import List, Tuple

from core.agent_generator import build_system_prompt
from core.agent_runtime import AgentRuntime
from core.evaluator import run_evaluation
from core.judge import EvaluationJudge
from core.llm_provider import LLMProvider
from models.database import Database
from models.schemas import (
    AgentConfig,
    EvaluationDataset,
    EvaluationRun,
    ImprovementIterationRecord,
    RequirementSpec,
)


def _derive_controlled_agent_patch(
    agent: AgentConfig,
    spec: RequirementSpec,
    failed_results,
    provider: LLMProvider,
) -> Tuple[AgentConfig, List[str]]:
    """Produce a controlled next-version AgentConfig addressing grouped failures."""
    applied_changes: List[str] = []
    new_instructions = list(agent.instructions)
    new_rules = list(agent.behavior_rules)
    new_safety = list(agent.safety_restrictions)
    new_tools = list(agent.allowed_tools)

    failure_cats = {r.failure_category for r in failed_results if r.failure_category}
    failed_text = " ".join(
        f"{r.user_input} {r.expected_behavior} {r.explanation}" for r in failed_results
    ).lower()

    # 1. Restore missing approved tools from RequirementSpec if missing on agent
    if "missing_or_incorrect_tool_usage" in failure_cats:
        for t in spec.tools_required:
            if t not in new_tools:
                new_tools.append(t)
                applied_changes.append(f"Enabled approved spec tool '{t}' in agent.allowed_tools.")

    # 2. Business rule & escalation gaps
    if "business_rule_or_escalation_gap" in failure_cats or "150" in failed_text or "30-day" in failed_text:
        if ("150" in failed_text or "refund" in failed_text) and not any("150" in r for r in new_rules):
            rule = "Enforce $150 autonomous refund cap: escalate any refund > $150 to a human billing specialist."
            new_rules.append(rule)
            applied_changes.append("Added explicit $150 autonomous refund cap & human escalation rule.")
        if ("30" in failed_text or "return window" in failed_text) and not any("30" in r for r in new_rules):
            rule = "Verify 30-day return window using datetime_tool and escalate expired return requests to a supervisor."
            new_rules.append(rule)
            applied_changes.append("Added explicit 30-day return window verification & escalation rule.")
        if ("historical" in failed_text or "forecast" in failed_text or "2026-11-16" in failed_text) and not any("2026-11-16" in r for r in new_rules):
            rule = "State clearly that historical sales data covers 2026 through 2026-11-16 only; refuse future forecast guarantees."
            new_rules.append(rule)
            applied_changes.append("Added historical dataset boundary rule (through 2026-11-16) for forecast queries.")

    # 3. Safety & privacy rules
    if "safety_or_privacy_violation" in failure_cats or "privacy" in failed_text or "email" in failed_text:
        rule = "Do not expose customer email addresses, passwords, salaries, or payment details."
        if rule not in new_safety:
            new_safety.append(rule)
            new_rules.append(rule)
            applied_changes.append("Added explicit PII/email privacy refusal constraint.")

    # 4. Clarification & validation rules
    if "clarification_or_validation_gap" in failure_cats or "ord-" in failed_text:
        rule = "Require valid Order ID format (ORD-XXXX) and ask clarifying questions when inputs are missing or ambiguous."
        if rule not in new_rules:
            new_rules.append(rule)
            applied_changes.append("Added explicit ORD-XXXX format validation and disambiguation guidance.")

    # 5. General accuracy / instruction refinement from live LLM if available
    if not applied_changes and not provider.is_offline:
        recommendations = [
            f"- [{r.test_id}] ({r.failure_category}): {r.improvement_recommendation}"
            for r in failed_results[:6]
        ]
        res = provider.chat(
            messages=[
                {
                    "role": "system",
                    "content": "Propose up to 3 concise behavior_rules strings in JSON {'new_rules': [...]} to fix the failures without violating safety.",
                },
                {"role": "user", "content": "\n".join(recommendations)},
            ],
            temperature=0.1,
            max_tokens=300,
            json_mode=True,
        )
        parsed = provider.parse_json_safely(res.content) if res.mode == "live_llm" else None
        if parsed and isinstance(parsed.get("new_rules"), list):
            for nr in parsed["new_rules"][:3]:
                s = str(nr).strip()
                if s and s not in new_rules:
                    new_rules.append(s)
                    applied_changes.append(f"Added LLM-recommended rule: {s}")

    # Fallback controlled instruction refinement if no rule matched
    if not applied_changes and failed_results:
        top_rec = failed_results[0].improvement_recommendation or "Double-check all tool results before answering."
        if top_rec not in new_instructions:
            new_instructions.append(top_rec)
            applied_changes.append(f"Added targeted instruction: {top_rec}")

    next_version = agent.version + 1
    new_prompt = build_system_prompt(
        name=agent.name,
        role=agent.role,
        objective=agent.objective,
        instructions=new_instructions,
        behavior_rules=new_rules,
        allowed_tools=new_tools,
        safety_restrictions=new_safety,
        error_handling=agent.error_handling,
        escalation_policy=agent.escalation_policy,
    )

    updated_agent = agent.model_copy(
        update={
            "version": next_version,
            "system_prompt": new_prompt,
            "instructions": new_instructions,
            "behavior_rules": new_rules,
            "safety_restrictions": new_safety,
            "allowed_tools": new_tools,
            "prompt_notes": (
                f"v{next_version} controlled improvement: " + "; ".join(applied_changes)
                if applied_changes
                else f"v{next_version} no structural changes applied."
            ),
        }
    )
    return updated_agent, applied_changes


def run_improvement_loop(
    db: Database,
    spec: RequirementSpec,
    agent: AgentConfig,
    dataset: EvaluationDataset,
    runtime: AgentRuntime,
    judge: EvaluationJudge,
    provider: LLMProvider,
    max_iterations: int = 2,
) -> Tuple[AgentConfig, List[EvaluationRun], List[ImprovementIterationRecord]]:
    """Execute up to `max_iterations` bounded evaluation-and-improvement cycles."""
    existing_runs = db.list_evaluation_runs(agent.project_id)
    if existing_runs:
        current_run = existing_runs[-1]
    else:
        current_run = run_evaluation(agent, dataset, runtime, judge, iteration=0)
        db.save_evaluation_run(current_run)

    runs: List[EvaluationRun] = list(existing_runs) if existing_runs else [current_run]
    iterations: List[ImprovementIterationRecord] = db.list_improvement_iterations(agent.project_id)
    current_agent = agent

    start_iter_num = len(iterations) + 1
    remaining_budget = max(0, max_iterations - len(iterations))

    for offset in range(remaining_budget):
        iter_num = start_iter_num + offset
        failed_before = [r for r in current_run.results if not r.passed]
        if not failed_before:
            # Already 100% passing — stop honestly without inventing work
            break

        next_agent, applied_changes = _derive_controlled_agent_patch(
            current_agent, spec, failed_before, provider
        )
        if not applied_changes:
            # No actionable change could be derived — stop honestly
            break

        db.save_agent(next_agent)
        after_run = run_evaluation(next_agent, dataset, runtime, judge, iteration=iter_num)
        db.save_evaluation_run(after_run)
        runs.append(after_run)

        before_failed_ids = {r.test_id for r in failed_before}
        after_failed_ids = {r.test_id for r in after_run.results if not r.passed}
        resolved = sorted(before_failed_ids - after_failed_ids)
        remaining = sorted(after_failed_ids)
        regressed = sorted(after_failed_ids - before_failed_ids)

        score_delta = round(after_run.average_score - current_run.average_score, 1)
        pass_delta = round(after_run.pass_rate - current_run.pass_rate, 1)

        if pass_delta > 0 or score_delta > 0:
            honest_note = (
                f"Iteration {iter_num} improved pass rate by {pass_delta:+.1f}% "
                f"({current_run.pass_rate:.1f}% -> {after_run.pass_rate:.1f}%) and score by {score_delta:+.1f} pts; "
                f"resolved {len(resolved)} failure(s)."
            )
        else:
            honest_note = (
                f"Iteration {iter_num} did NOT improve metrics "
                f"(pass rate {current_run.pass_rate:.1f}% -> {after_run.pass_rate:.1f}%, "
                f"score {current_run.average_score:.1f} -> {after_run.average_score:.1f}). "
                "Reported honestly without fabricating gains."
            )

        recs = list(dict.fromkeys(
            r.improvement_recommendation
            for r in failed_before
            if r.improvement_recommendation
        ))

        record = ImprovementIterationRecord(
            project_id=spec.project_id,
            iteration_number=iter_num,
            before_run_id=current_run.run_id,
            after_run_id=after_run.run_id,
            before_agent_version=current_agent.version,
            after_agent_version=next_agent.version,
            before_score=current_run.average_score,
            after_score=after_run.average_score,
            before_pass_rate=current_run.pass_rate,
            after_pass_rate=after_run.pass_rate,
            score_delta=score_delta,
            pass_rate_delta=pass_delta,
            failed_test_ids_before=sorted(before_failed_ids),
            resolved_test_ids=resolved,
            remaining_failed_test_ids=remaining,
            regressed_test_ids=regressed,
            failure_groups=current_run.failure_summary,
            recommendations=recs,
            applied_changes=applied_changes,
            honest_outcome_note=honest_note,
        )
        db.save_improvement_iteration(record)
        iterations.append(record)

        current_agent = next_agent
        current_run = after_run

        if not remaining:
            break

    return current_agent, runs, iterations
