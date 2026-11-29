"""Central configuration for AgentForge AI.

Loads environment variables and optional Streamlit secrets cleanly without
ever hardcoding API keys.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"
REPORTS_DIR = BASE_DIR / "reports"

load_dotenv(BASE_DIR / ".env")


def _read_secret(key: str, default: str = "") -> str:
    """Read config from environment first, then Streamlit secrets if available."""
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()
    try:
        import streamlit as st

        if hasattr(st, "secrets") and key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return default


@dataclass
class AppConfig:
    """Runtime configuration for LLM integration, storage, and workflow limits."""

    api_key: str
    base_url: str
    model: str
    provider_name: str
    force_offline: bool
    db_path: Path
    max_improvement_iterations: int
    min_eval_test_cases: int = 20

    @property
    def is_offline(self) -> bool:
        return self.force_offline or not bool(self.api_key)

    @property
    def mode_label(self) -> str:
        if self.is_offline:
            return "Offline / Simulated Mode (Deterministic)"
        return f"Live LLM Mode ({self.provider_name}: {self.model})"


def load_config(db_path_override: Optional[str | Path] = None) -> AppConfig:
    """Build an AppConfig instance from environment variables and Streamlit secrets."""
    api_key = _read_secret("AGENTFORGE_API_KEY") or _read_secret("OPENAI_API_KEY")
    base_url = _read_secret("AGENTFORGE_BASE_URL", "https://api.openai.com/v1")
    model = _read_secret("AGENTFORGE_MODEL", "gpt-4o-mini")
    provider_name = _read_secret("AGENTFORGE_PROVIDER_NAME", "openai-compatible")
    force_offline = _read_secret("AGENTFORGE_OFFLINE_MODE", "false").lower() in {
        "1",
        "true",
        "yes",
    }
    raw_db = str(db_path_override) if db_path_override else _read_secret(
        "AGENTFORGE_DB_PATH", str(BASE_DIR / "agentforge.db")
    )
    max_iters_str = _read_secret("AGENTFORGE_MAX_IMPROVEMENT_ITERATIONS", "2")
    try:
        max_iters = max(1, min(5, int(max_iters_str)))
    except ValueError:
        max_iters = 2

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return AppConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        provider_name=provider_name,
        force_offline=force_offline,
        db_path=Path(raw_db),
        max_improvement_iterations=max_iters,
    )
