"""Base interfaces for AgentForge AI tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict


@dataclass
class ToolDefinition:
    """Metadata, JSON schemas, and safe execution callable for a registered tool."""

    name: str
    description: str
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    execute_fn: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]
    category: str = "general"
    requires_context: bool = False
    permissions_note: str = "Allowed only when listed in agent.allowed_tools"
    sample_args: Dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "permissions_note": self.permissions_note,
            "sample_args": self.sample_args,
        }
