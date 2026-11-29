"""Module 6 (Runner): Executes EvaluationDataset against AgentRuntime."""

from __future__ import annotations

from collections import Counter

from core.agent_runtime import AgentRuntime
from core.judge import EvaluationJudge
from models.schemas import (
    AgentConfig,
    EvaluationDataset,
    EvaluationResult,
    EvaluationRun,
)


def run_evaluation(
    agent: AgentConfig,
    dataset: EvaluationDataset,
    runtime: AgentRuntime,
    judge: EvaluationJudge,
    iteration: int = 0,
) -> EvaluationRun:
    """Run every test case in dataset against agent and score each response."""
    results: list[EvaluationResult] = []
    total_latency = 0.0
    total_tokens = 0
    total_cost = 0.0
    mode = "offline_simulated"

    for tc in dataset.test_cases:
        resp = runtime.run(agent, tc.user_input)
        mode = resp.mode
        total_latency += resp.latency_ms
        total_tokens += resp.prompt_tokens + resp.completion_tokens
        total_cost += resp.estimated_cost_usd
        scored = judge.evaluate(agent, tc, resp)
        results.append(scored)

    total_cases = len(results)
    passed_cases = sum(1 for r in results if r.passed)
    pass_rate = round((passed_cases / total_cases) * 100.0, 1) if total_cases else 0.0
    avg_score = round(sum(r.score for r in results) / total_cases, 1) if total_cases else 0.0

    failure_counts = Counter(
        r.failure_category for r in results if not r.passed and r.failure_category
    )

    return EvaluationRun(
        project_id=agent.project_id,
        agent_id=agent.agent_id,
        agent_version=agent.version,
        dataset_id=dataset.dataset_id,
        iteration=iteration,
        total_cases=total_cases,
        passed_cases=passed_cases,
        pass_rate=pass_rate,
        average_score=avg_score,
        mode=mode,
        total_latency_ms=round(total_latency, 2),
        total_tokens=total_tokens,
        estimated_cost_usd=round(total_cost, 6),
        results=results,
        failure_summary=dict(failure_counts),
    )
