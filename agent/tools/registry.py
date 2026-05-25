"""Tool registry: lookup, schema export, error-swallowing execution."""

from __future__ import annotations

from typing import Any

from .base import Tool, ToolError


class ToolRegistry:
    """Holds the set of tools the agent can call.

    :meth:`execute` is the single entry point used by the ReAct loop. It is
    deliberately total: it never raises. Any exception from the tool is caught
    and returned to the LLM as a string starting with ``ERROR:`` so the
    reflection step can read it and pivot.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Add a tool to the registry. Tool names must be unique."""
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        """Return the tool with the given name, or raise ``KeyError``."""
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(
                f"unknown tool {name!r}; registered: {sorted(self._tools)}"
            ) from exc

    def names(self) -> list[str]:
        """Return registered tool names, sorted."""
        return sorted(self._tools)

    def list_schemas(self) -> list[dict[str, Any]]:
        """Return Anthropic tool-use schemas for every registered tool."""
        return [t.to_schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Run a tool by name, never raise.

        Returns the tool's string result on success; on failure returns
        ``ERROR: <message>`` so the LLM can read it as an observation.
        """
        try:
            tool = self.get(name)
        except KeyError as exc:
            return f"ERROR: {exc}"

        try:
            return tool.run(**arguments)
        except ToolError as exc:
            return f"ERROR: {exc}"
