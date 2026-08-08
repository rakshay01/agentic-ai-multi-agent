"""
core/tools.py

A minimal, dependency-free abstraction for giving an LLM "tools" it can call.

Design goals (worth reading if you're reviewing this repo):
  - No framework magic. A Tool is just a name, a description, a JSON-schema
    for its parameters, and a plain Python function. This makes the
    orchestration in core/agent.py fully inspectable.
  - Tool execution errors are caught and turned into a string result rather
    than raised, because a tool failure is information the *agent* should
    see and reason about (e.g. "file not found" -> try a different path),
    not a crash.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema, e.g. {"type": "object", "properties": {...}, "required": [...]}
    function: Callable[..., str]

    def to_schema(self) -> dict[str, Any]:
        """Convert to the OpenAI/Groq-compatible tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Holds a set of Tools available to a given agent instance."""

    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def schemas(self) -> list[dict[str, Any]]:
        return [t.to_schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any] | str) -> str:
        """Run a tool by name. Never raises -- returns an error string instead,
        so the agent loop can keep going and let the LLM see what went wrong."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments else {}
            except json.JSONDecodeError as e:
                return f"Error: could not parse tool arguments as JSON ({e})"

        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self.names()) or "(none registered)"
            return f"Error: unknown tool '{name}'. Available tools: {available}"

        try:
            result = tool.function(**arguments)
            return str(result)
        except TypeError as e:
            return f"Error: bad arguments for tool '{name}': {e}"
        except Exception as e:  # tool implementations should be sandboxed, but never trust them fully
            return f"Error: tool '{name}' raised an exception: {e}"
