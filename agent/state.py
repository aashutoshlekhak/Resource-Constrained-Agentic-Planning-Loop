"""Agent state and trace data models."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

StepType = Literal["think", "act", "observe", "reflect", "stop"]
StopReason = Literal["complete", "budget_exceeded", "max_iter", "error"]


class TraceStep(BaseModel):
    """A single event in the agent's reasoning history."""

    model_config = ConfigDict(extra="forbid")

    step_type: StepType
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: float = Field(default_factory=time.time)


class AgentState(BaseModel):
    """Per-task mutable state. Carries messages, trace, and outcome flags."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    iteration: int = 0
    done: bool = False
    final_answer: str | None = None
    stop_reason: StopReason | None = None
    # Per-tool counts, useful for the report's "Tool calls: <breakdown>" line.
    tool_call_counts: dict[str, int] = Field(default_factory=dict)

    def add_message(self, role: str, content: Any) -> None:
        """Append a message in the Anthropic Messages API format."""
        self.messages.append({"role": role, "content": content})

    def add_trace(self, step_type: StepType, content: str, **metadata: Any) -> None:
        """Append a TraceStep with optional metadata."""
        self.trace.append(
            TraceStep(step_type=step_type, content=content, metadata=metadata)
        )

    def record_tool_call(self, tool_name: str) -> None:
        self.tool_call_counts[tool_name] = self.tool_call_counts.get(tool_name, 0) + 1

    def render_trace(self) -> str:
        """Return a human-readable rendering of the trace for reports."""
        if not self.trace:
            return "(empty trace)"
        lines: list[str] = []
        for i, step in enumerate(self.trace, start=1):
            tag = step.step_type.upper()
            content = step.content.strip()
            # Wrap long content lines so reports stay readable.
            if len(content) > 600:
                content = content[:600].rstrip() + "..."
            lines.append(f"[{i:02d} {tag}] {content}")
            if step.metadata:
                # Render short metadata inline.
                meta_repr = ", ".join(
                    f"{k}={_short(v)}" for k, v in step.metadata.items()
                )
                if meta_repr:
                    lines.append(f"     ({meta_repr})")
        return "\n".join(lines)


def _short(value: Any) -> str:
    """Truncate metadata values for trace rendering."""
    text = str(value)
    if len(text) > 80:
        return text[:77] + "..."
    return text
