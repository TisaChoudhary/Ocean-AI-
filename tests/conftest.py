"""Shared pytest fixtures for AgentForge AI test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import AppConfig, SAMPLE_DATA_DIR, load_config
from core.agent_runtime import AgentRuntime
from core.judge import EvaluationJudge
from core.llm_provider import LLMProvider
from models.database import Database
from tools.registry import ToolRegistry


@pytest.fixture
def tmp_db(tmp_path: Path) -> Database:
    return Database(tmp_path / "test_agentforge.db")


@pytest.fixture
def offline_config(tmp_path: Path) -> AppConfig:
    cfg = load_config(db_path_override=tmp_path / "test_agentforge.db")
    cfg.api_key = ""
    cfg.force_offline = True
    return cfg


@pytest.fixture
def registry(tmp_db: Database) -> ToolRegistry:
    return ToolRegistry(db=tmp_db)


@pytest.fixture
def provider(offline_config: AppConfig) -> LLMProvider:
    return LLMProvider(offline_config)


@pytest.fixture
def runtime(registry: ToolRegistry, provider: LLMProvider) -> AgentRuntime:
    return AgentRuntime(registry=registry, provider=provider)


@pytest.fixture
def judge(provider: LLMProvider) -> EvaluationJudge:
    return EvaluationJudge(provider=provider)


@pytest.fixture
def sample_orders_csv() -> str:
    return str(SAMPLE_DATA_DIR / "orders.csv")


@pytest.fixture
def sample_sales_csv() -> str:
    return str(SAMPLE_DATA_DIR / "sales_data.csv")
