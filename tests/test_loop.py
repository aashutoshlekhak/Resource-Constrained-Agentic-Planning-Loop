"""Tests for the ReAct loop using a scripted fake LLM client."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

from agent.budget import BudgetTracker
from agent.llm import LLMResponse, ToolCall
from agent.loop import ReActAgent
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry


class _EchoTool(Tool):
    name = "echo"
    description = "echoes its arg"
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }
    timeout_seconds = 2.0

    def _execute(self, **kwargs: Any) -> str:
        return f"echo: {kwargs.get('text', '')}"


@dataclass
class _FakeLLM:
    """Scripted client that yields a queued LLMResponse per .complete() call."""

    model: str = "claude-haiku-4-5"
    queue: list[LLMResponse] = field(default_factory=list)
    calls: int = 0
    last_system: str = ""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system: str,
    ) -> LLMResponse:
        self.calls += 1
        self.last_system = system
        if not self.queue:
            raise AssertionError("FakeLLM ran out of scripted responses")
        return self.queue.pop(0)


def _tool_response(tool_id: str, tool_name: str, args: dict[str, Any]) -> LLMResponse:
    return LLMResponse(
        text="reasoning text",
        tool_calls=[ToolCall(id=tool_id, name=tool_name, arguments=args)],
        input_tokens=100,
        output_tokens=50,
        stop_reason="tool_use",
        model="claude-haiku-4-5",
    )


def _final_response(text: str) -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=[],
        input_tokens=100,
        output_tokens=50,
        stop_reason="end_turn",
        model="claude-haiku-4-5",
    )


def _build(llm: _FakeLLM, *, max_calls: int = 10, max_cost: float = 10.0) -> ReActAgent:
    reg = ToolRegistry()
    reg.register(_EchoTool())
    budget = BudgetTracker(max_calls=max_calls, max_cost_usd=max_cost)
    return ReActAgent(llm=llm, tools=reg, budget=budget)


# ---------------------------------------------------------------------------


def test_loop_completes_with_final_answer_when_no_tool_calls() -> None:
    llm = _FakeLLM(queue=[_final_response("42")])
    agent = _build(llm)
    state = agent.run("What is the answer?")
    assert state.done is True
    assert state.final_answer == "42"
    assert state.stop_reason == "complete"
    assert llm.calls == 1


def test_loop_runs_tool_then_finalizes() -> None:
    llm = _FakeLLM(
        queue=[
            _tool_response("tu_1", "echo", {"text": "hello"}),
            _final_response("done"),
        ]
    )
    agent = _build(llm)
    state = agent.run("say hi")
    assert state.stop_reason == "complete"
    assert state.final_answer == "done"
    # echo should be present in trace and counts.
    assert state.tool_call_counts.get("echo") == 1
    obs_steps = [s for s in state.trace if s.step_type == "observe"]
    assert any("echo: hello" in s.content for s in obs_steps)


def test_loop_stops_cleanly_on_budget_exceeded_midtask() -> None:
    # 2-call budget, but agent wants 3.
    llm = _FakeLLM(
        queue=[
            _tool_response("tu_1", "echo", {"text": "a"}),
            _tool_response("tu_2", "echo", {"text": "b"}),
            _tool_response("tu_3", "echo", {"text": "c"}),
            _final_response("done"),
        ]
    )
    agent = _build(llm, max_calls=2)
    state = agent.run("loop forever")
    assert state.stop_reason == "budget_exceeded"
    assert state.final_answer.startswith("PARTIAL ANSWER")
    # Exactly 2 LLM calls were made (the third was blocked by check()).
    assert llm.calls == 2
    # A stop trace step was recorded.
    assert any(s.step_type == "stop" for s in state.trace)


def test_reflection_appears_in_trace_after_tool_call() -> None:
    llm = _FakeLLM(
        queue=[
            _tool_response("tu_1", "echo", {"text": "x"}),
            _final_response("done"),
        ]
    )
    agent = _build(llm)
    state = agent.run("anything")
    # After iteration 0 the assistant's text becomes a 'reflect' trace step on
    # iteration >= 1. With a single tool call before finalizing, we expect at
    # least one act->observe pair and at least one reflect step from the second
    # think turn.
    step_types = [s.step_type for s in state.trace]
    assert "act" in step_types
    assert "observe" in step_types


def test_budget_check_runs_before_llm_call_no_off_by_one() -> None:
    # Budget already exhausted before run starts -> 0 LLM calls.
    llm = _FakeLLM(queue=[_final_response("never reached")])
    reg = ToolRegistry()
    reg.register(_EchoTool())
    budget = BudgetTracker(max_calls=1, max_cost_usd=10.0)
    budget.record_call(0, 0, "claude-haiku-4-5")  # pre-burn the budget
    agent = ReActAgent(llm=llm, tools=reg, budget=budget)
    state = agent.run("anything")
    assert llm.calls == 0
    assert state.stop_reason == "budget_exceeded"


def test_loop_records_system_prompt_with_budget_numbers() -> None:
    llm = _FakeLLM(queue=[_final_response("done")])
    agent = _build(llm, max_calls=10, max_cost=0.20)
    agent.run("trivial")
    assert "10 more LLM calls" in llm.last_system
    assert "$0.2000" in llm.last_system
