"""End-to-end tests for both Demo 1 (Customer Support) and Demo 2 (Data Analysis)."""

from config import AppConfig
from demos.customer_support import run_customer_support_demo
from demos.data_analysis import run_data_analysis_demo
from models.database import Database
from models.schemas import ApprovalStatus, ProjectStage


def test_demo_1_customer_support_e2e(tmp_db: Database, offline_config: AppConfig) -> None:
    res = run_customer_support_demo(tmp_db, offline_config, reset_existing=True)
    assert res["project"].stage == ProjectStage.REPORTED
    assert res["spec"].approval_status == ApprovalStatus.APPROVED
    assert len(res["dataset"].test_cases) >= 20
    assert len(res["runs"]) >= 2
    assert res["runs"][-1].pass_rate > res["runs"][0].pass_rate
    assert res["runs"][-1].pass_rate >= 90.0
    assert res["report"].final_pass_rate == res["runs"][-1].pass_rate


def test_demo_2_data_analysis_e2e(tmp_db: Database, offline_config: AppConfig) -> None:
    res = run_data_analysis_demo(tmp_db, offline_config, reset_existing=True)
    assert res["project"].stage == ProjectStage.REPORTED
    assert res["spec"].approval_status == ApprovalStatus.APPROVED
    assert len(res["dataset"].test_cases) >= 20
    assert len(res["runs"]) >= 2
    assert res["runs"][-1].pass_rate > res["runs"][0].pass_rate
    assert res["runs"][-1].pass_rate >= 90.0
    assert res["report"].final_pass_rate == res["runs"][-1].pass_rate
