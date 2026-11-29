"""SQLite persistence layer for AgentForge AI.

Persists projects, interviews, requirement specifications, agent versions,
tool execution logs, evaluation datasets, evaluation runs, improvement
iterations, reports, and per-agent chat histories.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from models.schemas import (
    AgentConfig,
    ApprovalStatus,
    EvaluationDataset,
    EvaluationReport,
    EvaluationRun,
    ImprovementIterationRecord,
    InterviewState,
    Project,
    ProjectStage,
    RequirementSpec,
    ToolExecutionLog,
    utc_now_iso,
)


class Database:
    """Thread-safe SQLite repository for all AgentForge AI artifacts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    stage TEXT NOT NULL,
                    approval_status TEXT NOT NULL,
                    active_agent_id TEXT,
                    is_demo INTEGER NOT NULL DEFAULT 0,
                    demo_key TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS interviews (
                    project_id TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(project_id) REFERENCES projects(project_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS requirement_specs (
                    spec_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    approval_status TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(project_id) REFERENCES projects(project_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    project_id TEXT NOT NULL,
                    spec_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (agent_id, version),
                    FOREIGN KEY(project_id) REFERENCES projects(project_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS tool_registry_entries (
                    tool_name TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tool_logs (
                    log_id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    data_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluation_datasets (
                    dataset_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(project_id) REFERENCES projects(project_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    run_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    agent_version INTEGER NOT NULL,
                    iteration INTEGER NOT NULL,
                    pass_rate REAL NOT NULL,
                    average_score REAL NOT NULL,
                    data_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(project_id) REFERENCES projects(project_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS improvement_iterations (
                    iteration_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    iteration_number INTEGER NOT NULL,
                    data_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(project_id) REFERENCES projects(project_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS reports (
                    report_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(project_id) REFERENCES projects(project_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS agent_conversations (
                    agent_id TEXT PRIMARY KEY,
                    messages_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------
    def save_project(self, project: Project) -> Project:
        project.updated_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (
                    project_id, name, description, stage, approval_status,
                    active_agent_id, is_demo, demo_key, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    stage = excluded.stage,
                    approval_status = excluded.approval_status,
                    active_agent_id = excluded.active_agent_id,
                    is_demo = excluded.is_demo,
                    demo_key = excluded.demo_key,
                    updated_at = excluded.updated_at
                """,
                (
                    project.project_id,
                    project.name,
                    project.description,
                    project.stage.value,
                    project.approval_status.value,
                    project.active_agent_id,
                    1 if project.is_demo else 0,
                    project.demo_key,
                    project.created_at,
                    project.updated_at,
                ),
            )
        return project

    def get_project(self, project_id: str) -> Optional[Project]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE project_id = ?", (project_id,)
            ).fetchone()
        if not row:
            return None
        return self._row_to_project(row)

    def get_project_by_demo_key(self, demo_key: str) -> Optional[Project]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE demo_key = ? ORDER BY updated_at DESC LIMIT 1",
                (demo_key,),
            ).fetchone()
        if not row:
            return None
        return self._row_to_project(row)

    def list_projects(self) -> List[Project]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM projects ORDER BY updated_at DESC"
            ).fetchall()
        return [self._row_to_project(r) for r in rows]

    def delete_project(self, project_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))

    @staticmethod
    def _row_to_project(row: sqlite3.Row) -> Project:
        return Project(
            project_id=row["project_id"],
            name=row["name"],
            description=row["description"],
            stage=ProjectStage(row["stage"]),
            approval_status=ApprovalStatus(row["approval_status"]),
            active_agent_id=row["active_agent_id"],
            is_demo=bool(row["is_demo"]),
            demo_key=row["demo_key"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # Interviews
    # ------------------------------------------------------------------
    def save_interview(self, interview: InterviewState) -> InterviewState:
        interview.updated_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO interviews (project_id, data_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (interview.project_id, interview.model_dump_json(), interview.updated_at),
            )
        return interview

    def get_interview(self, project_id: str) -> Optional[InterviewState]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data_json FROM interviews WHERE project_id = ?", (project_id,)
            ).fetchone()
        if not row:
            return None
        return InterviewState.model_validate_json(row["data_json"])

    # ------------------------------------------------------------------
    # Requirement Specifications
    # ------------------------------------------------------------------
    def save_requirement_spec(self, spec: RequirementSpec) -> RequirementSpec:
        spec.updated_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO requirement_specs (
                    spec_id, project_id, version, approval_status, data_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(spec_id) DO UPDATE SET
                    version = excluded.version,
                    approval_status = excluded.approval_status,
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (
                    spec.spec_id,
                    spec.project_id,
                    spec.version,
                    spec.approval_status.value,
                    spec.model_dump_json(),
                    spec.created_at,
                    spec.updated_at,
                ),
            )
        return spec

    def get_latest_requirement_spec(self, project_id: str) -> Optional[RequirementSpec]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT data_json FROM requirement_specs
                WHERE project_id = ?
                ORDER BY version DESC, updated_at DESC
                LIMIT 1
                """,
                (project_id,),
            ).fetchone()
        if not row:
            return None
        return RequirementSpec.model_validate_json(row["data_json"])

    # ------------------------------------------------------------------
    # Agents (versioned)
    # ------------------------------------------------------------------
    def save_agent(self, agent: AgentConfig) -> AgentConfig:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agents (
                    agent_id, version, project_id, spec_id, name, data_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(agent_id, version) DO UPDATE SET
                    name = excluded.name,
                    data_json = excluded.data_json
                """,
                (
                    agent.agent_id,
                    agent.version,
                    agent.project_id,
                    agent.spec_id,
                    agent.name,
                    agent.model_dump_json(),
                    agent.created_at,
                ),
            )
        return agent

    def get_latest_agent(self, agent_id: str) -> Optional[AgentConfig]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data_json FROM agents WHERE agent_id = ? ORDER BY version DESC LIMIT 1",
                (agent_id,),
            ).fetchone()
        if not row:
            return None
        return AgentConfig.model_validate_json(row["data_json"])

    def get_project_latest_agent(self, project_id: str) -> Optional[AgentConfig]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT data_json FROM agents
                WHERE project_id = ?
                ORDER BY version DESC, created_at DESC
                LIMIT 1
                """,
                (project_id,),
            ).fetchone()
        if not row:
            return None
        return AgentConfig.model_validate_json(row["data_json"])

    def list_agent_versions(self, agent_id: str) -> List[AgentConfig]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT data_json FROM agents WHERE agent_id = ? ORDER BY version ASC",
                (agent_id,),
            ).fetchall()
        return [AgentConfig.model_validate_json(r["data_json"]) for r in rows]

    def list_all_agents(self) -> List[AgentConfig]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.data_json
                FROM agents a
                INNER JOIN (
                    SELECT agent_id, MAX(version) AS max_v
                    FROM agents
                    GROUP BY agent_id
                ) latest ON a.agent_id = latest.agent_id AND a.version = latest.max_v
                ORDER BY a.created_at DESC
                """
            ).fetchall()
        return [AgentConfig.model_validate_json(r["data_json"]) for r in rows]

    # ------------------------------------------------------------------
    # Tool Registry Metadata & Logs
    # ------------------------------------------------------------------
    def save_tool_registry_snapshot(self, tools_meta: List[Dict[str, Any]]) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            for item in tools_meta:
                conn.execute(
                    """
                    INSERT INTO tool_registry_entries (tool_name, data_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(tool_name) DO UPDATE SET
                        data_json = excluded.data_json,
                        updated_at = excluded.updated_at
                    """,
                    (item["name"], json.dumps(item), now),
                )

    def log_tool_execution(self, log: ToolExecutionLog) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tool_logs (log_id, agent_id, tool_name, success, data_json, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    log.log_id,
                    log.agent_id,
                    log.tool_name,
                    1 if log.success else 0,
                    log.model_dump_json(),
                    log.timestamp,
                ),
            )

    def list_tool_logs(
        self, agent_id: Optional[str] = None, limit: int = 100
    ) -> List[ToolExecutionLog]:
        with self._connect() as conn:
            if agent_id:
                rows = conn.execute(
                    """
                    SELECT data_json FROM tool_logs
                    WHERE agent_id = ?
                    ORDER BY timestamp DESC LIMIT ?
                    """,
                    (agent_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT data_json FROM tool_logs ORDER BY timestamp DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [ToolExecutionLog.model_validate_json(r["data_json"]) for r in rows]

    # ------------------------------------------------------------------
    # Evaluation Datasets
    # ------------------------------------------------------------------
    def save_evaluation_dataset(self, dataset: EvaluationDataset) -> EvaluationDataset:
        dataset.updated_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_datasets (
                    dataset_id, project_id, agent_id, data_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (
                    dataset.dataset_id,
                    dataset.project_id,
                    dataset.agent_id,
                    dataset.model_dump_json(),
                    dataset.created_at,
                    dataset.updated_at,
                ),
            )
        return dataset

    def get_latest_evaluation_dataset(
        self, project_id: str
    ) -> Optional[EvaluationDataset]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT data_json FROM evaluation_datasets
                WHERE project_id = ?
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (project_id,),
            ).fetchone()
        if not row:
            return None
        return EvaluationDataset.model_validate_json(row["data_json"])

    # ------------------------------------------------------------------
    # Evaluation Runs
    # ------------------------------------------------------------------
    def save_evaluation_run(self, run: EvaluationRun) -> EvaluationRun:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    run_id, project_id, agent_id, agent_version, iteration,
                    pass_rate, average_score, data_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.project_id,
                    run.agent_id,
                    run.agent_version,
                    run.iteration,
                    run.pass_rate,
                    run.average_score,
                    run.model_dump_json(),
                    run.created_at,
                ),
            )
        return run

    def list_evaluation_runs(
        self, project_id: Optional[str] = None
    ) -> List[EvaluationRun]:
        with self._connect() as conn:
            if project_id:
                rows = conn.execute(
                    """
                    SELECT data_json FROM evaluation_runs
                    WHERE project_id = ?
                    ORDER BY created_at ASC
                    """,
                    (project_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT data_json FROM evaluation_runs ORDER BY created_at DESC"
                ).fetchall()
        return [EvaluationRun.model_validate_json(r["data_json"]) for r in rows]

    def get_evaluation_run(self, run_id: str) -> Optional[EvaluationRun]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data_json FROM evaluation_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if not row:
            return None
        return EvaluationRun.model_validate_json(row["data_json"])

    # ------------------------------------------------------------------
    # Improvement Iterations
    # ------------------------------------------------------------------
    def save_improvement_iteration(
        self, record: ImprovementIterationRecord
    ) -> ImprovementIterationRecord:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO improvement_iterations (
                    iteration_id, project_id, iteration_number, data_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    record.iteration_id,
                    record.project_id,
                    record.iteration_number,
                    record.model_dump_json(),
                    record.created_at,
                ),
            )
        return record

    def list_improvement_iterations(
        self, project_id: str
    ) -> List[ImprovementIterationRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT data_json FROM improvement_iterations
                WHERE project_id = ?
                ORDER BY iteration_number ASC
                """,
                (project_id,),
            ).fetchall()
        return [
            ImprovementIterationRecord.model_validate_json(r["data_json"])
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------
    def save_report(self, report: EvaluationReport) -> EvaluationReport:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reports (report_id, project_id, agent_id, data_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    report.report_id,
                    report.project_id,
                    report.agent_id,
                    report.model_dump_json(),
                    report.created_at,
                ),
            )
        return report

    def get_latest_report(self, project_id: str) -> Optional[EvaluationReport]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT data_json FROM reports
                WHERE project_id = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (project_id,),
            ).fetchone()
        if not row:
            return None
        return EvaluationReport.model_validate_json(row["data_json"])

    def list_reports(self) -> List[EvaluationReport]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT data_json FROM reports ORDER BY created_at DESC"
            ).fetchall()
        return [EvaluationReport.model_validate_json(r["data_json"]) for r in rows]

    # ------------------------------------------------------------------
    # Agent Conversations (isolated per agent_id)
    # ------------------------------------------------------------------
    def save_agent_conversation(
        self, agent_id: str, messages: List[Dict[str, Any]]
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_conversations (agent_id, messages_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(agent_id) DO UPDATE SET
                    messages_json = excluded.messages_json,
                    updated_at = excluded.updated_at
                """,
                (agent_id, json.dumps(messages), now),
            )

    def get_agent_conversation(self, agent_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT messages_json FROM agent_conversations WHERE agent_id = ?",
                (agent_id,),
            ).fetchone()
        if not row:
            return []
        return json.loads(row["messages_json"])

    # ------------------------------------------------------------------
    # JSON Import / Export Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def export_agent_json(agent: AgentConfig) -> str:
        return agent.model_dump_json(indent=2)

    @staticmethod
    def import_agent_json(raw_json: str, project_id: Optional[str] = None) -> AgentConfig:
        agent = AgentConfig.model_validate_json(raw_json)
        if project_id:
            agent.project_id = project_id
        return agent

    @staticmethod
    def export_dataset_json(dataset: EvaluationDataset) -> str:
        return dataset.model_dump_json(indent=2)

    @staticmethod
    def import_dataset_json(
        raw_json: str, project_id: Optional[str] = None, agent_id: Optional[str] = None
    ) -> EvaluationDataset:
        dataset = EvaluationDataset.model_validate_json(raw_json)
        if project_id:
            dataset.project_id = project_id
        if agent_id:
            dataset.agent_id = agent_id
        return dataset

    # ------------------------------------------------------------------
    # Dashboard Metrics
    # ------------------------------------------------------------------
    def get_dashboard_metrics(self) -> Dict[str, Any]:
        projects = self.list_projects()
        agents = self.list_all_agents()
        runs = self.list_evaluation_runs()
        avg_pass = (
            round(sum(r.pass_rate for r in runs) / len(runs), 1) if runs else 0.0
        )
        pending_approvals = sum(
            1
            for p in projects
            if p.approval_status
            in (ApprovalStatus.PENDING, ApprovalStatus.CHANGES_REQUESTED)
        )
        return {
            "total_projects": len(projects),
            "total_agents": len(agents),
            "total_evaluation_runs": len(runs),
            "average_pass_rate": avg_pass,
            "pending_approvals": pending_approvals,
            "recent_projects": projects[:6],
            "recent_runs": runs[:6],
        }
