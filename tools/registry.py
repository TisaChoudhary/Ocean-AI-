"""Reusable Tool Registry with strict permission enforcement and audit logging."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from models.database import Database
from models.schemas import AgentConfig, ToolExecutionLog
from tools.base import ToolDefinition
from tools.calculator import CALCULATOR_TOOL
from tools.data_lookup import DATA_LOOKUP_TOOL
from tools.datetime_tool import DATETIME_TOOL
from tools.knowledge_search import KNOWLEDGE_SEARCH_TOOL


class ToolRegistry:
    """Central registry controlling tool discovery, permissions, and execution logging."""

    def __init__(self, db: Optional[Database] = None) -> None:
        self._tools: Dict[str, ToolDefinition] = {}
        self._db = db
        self.register(CALCULATOR_TOOL)
        self.register(KNOWLEDGE_SEARCH_TOOL)
        self.register(DATA_LOOKUP_TOOL)
        self.register(DATETIME_TOOL)
        if self._db is not None:
            self._db.save_tool_registry_snapshot(self.list_metadata())

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, tool_name: str) -> Optional[ToolDefinition]:
        return self._tools.get(tool_name)

    def list_names(self) -> List[str]:
        return list(self._tools.keys())

    def list_metadata(self) -> List[Dict[str, Any]]:
        return [t.to_metadata() for t in self._tools.values()]

    def list_openai_schemas(self, allowed_tools: List[str]) -> List[Dict[str, Any]]:
        schemas: List[Dict[str, Any]] = []
        for name in allowed_tools:
            tool = self._tools.get(name)
            if tool:
                schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.input_schema,
                        },
                    }
                )
        return schemas

    def execute(
        self,
        agent: AgentConfig,
        tool_name: str,
        arguments: Dict[str, Any],
        reason: str = "",
    ) -> tuple[Dict[str, Any], ToolExecutionLog]:
        """Execute a tool only if registered and explicitly permitted for the agent."""
        start = time.perf_counter()

        if tool_name not in agent.allowed_tools:
            latency = round((time.perf_counter() - start) * 1000, 2)
            err = f"Permission denied: tool '{tool_name}' is not in agent '{agent.name}' allowed_tools ({agent.allowed_tools})."
            log = ToolExecutionLog(
                agent_id=agent.agent_id,
                tool_name=tool_name,
                reason=reason or "Unauthorized tool invocation blocked",
                arguments=arguments,
                success=False,
                output_summary="",
                error=err,
                latency_ms=latency,
            )
            if self._db is not None:
                self._db.log_tool_execution(log)
            return {"ok": False, "error": err}, log

        tool = self._tools.get(tool_name)
        if tool is None:
            latency = round((time.perf_counter() - start) * 1000, 2)
            err = f"Unknown tool '{tool_name}'."
            log = ToolExecutionLog(
                agent_id=agent.agent_id,
                tool_name=tool_name,
                reason=reason,
                arguments=arguments,
                success=False,
                output_summary="",
                error=err,
                latency_ms=latency,
            )
            if self._db is not None:
                self._db.log_tool_execution(log)
            return {"ok": False, "error": err}, log

        context = {
            "knowledge_sources": agent.knowledge_sources,
            "dataset_paths": agent.dataset_paths,
            "agent_id": agent.agent_id,
        }
        try:
            result = tool.execute_fn(arguments, context)
            ok = bool(result.get("ok", True))
            err = result.get("error") if not ok else None
            summary = json.dumps(result)[:360]
        except Exception as exc:
            result = {"ok": False, "error": str(exc)}
            ok = False
            err = str(exc)
            summary = ""

        latency = round((time.perf_counter() - start) * 1000, 2)
        log = ToolExecutionLog(
            agent_id=agent.agent_id,
            tool_name=tool_name,
            reason=reason,
            arguments=arguments,
            success=ok,
            output_summary=summary,
            error=err,
            latency_ms=latency,
        )
        if self._db is not None:
            self._db.log_tool_execution(log)
        return result, log
