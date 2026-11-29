"""Tests for SQLite persistence and JSON import/export."""

from models.database import Database
from models.schemas import (
    AgentConfig,
    ApprovalStatus,
    EvaluationDataset,
    Project,
    ProjectStage,
    TestCase,
    TestCaseCategory,
)


def test_project_and_agent_persistence(tmp_db: Database) -> None:
    proj = Project(name="Order Bot", description="Handles customer orders")
    tmp_db.save_project(proj)

    fetched = tmp_db.get_project(proj.project_id)
    assert fetched is not None
    assert fetched.name == "Order Bot"
    assert fetched.stage == ProjectStage.INTERVIEW
    assert fetched.approval_status == ApprovalStatus.PENDING

    v1 = AgentConfig(
        project_id=proj.project_id,
        spec_id="spec_1",
        name="Order Bot",
        version=1,
        role="Support",
        objective="Help customers",
        system_prompt="Be helpful",
        allowed_tools=["data_lookup"],
    )
    v2 = v1.model_copy(update={"version": 2, "allowed_tools": ["data_lookup", "calculator"]})
    tmp_db.save_agent(v1)
    tmp_db.save_agent(v2)

    latest = tmp_db.get_latest_agent(v1.agent_id)
    assert latest is not None
    assert latest.version == 2
    assert "calculator" in latest.allowed_tools
    assert len(tmp_db.list_agent_versions(v1.agent_id)) == 2


def test_json_import_export_and_conversations(tmp_db: Database) -> None:
    proj = Project(name="JSON Test")
    tmp_db.save_project(proj)

    agent = AgentConfig(
        project_id=proj.project_id,
        spec_id="spec_x",
        name="Exported Agent",
        role="Tester",
        objective="Test JSON",
        system_prompt="Test",
    )
    raw_agent = tmp_db.export_agent_json(agent)
    reimported = tmp_db.import_agent_json(raw_agent, project_id=proj.project_id)
    assert reimported.name == "Exported Agent"

    ds = EvaluationDataset(
        project_id=proj.project_id,
        agent_id=agent.agent_id,
        test_cases=[
            TestCase(
                test_id="TC-01",
                category=TestCaseCategory.NORMAL,
                user_input="Hello",
                expected_behavior="Greet",
            )
        ],
    )
    raw_ds = tmp_db.export_dataset_json(ds)
    re_ds = tmp_db.import_dataset_json(raw_ds, project_id=proj.project_id, agent_id=agent.agent_id)
    assert len(re_ds.test_cases) == 1

    tmp_db.save_agent_conversation("agt_1", [{"role": "user", "content": "hi"}])
    tmp_db.save_agent_conversation("agt_2", [{"role": "user", "content": "hello"}])
    assert tmp_db.get_agent_conversation("agt_1")[0]["content"] == "hi"
    assert tmp_db.get_agent_conversation("agt_2")[0]["content"] == "hello"
