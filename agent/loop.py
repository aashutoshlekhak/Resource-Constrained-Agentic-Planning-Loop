"""The ReAct loop.

Implements the spec's think -> act -> observe -> reflect cycle, with hard
budget enforcement. Reflection is implemented as a *prefix injection*: instead
of burning an additional LLM call per round, the reflection prompt is folded
into the user message that ships back the tool result. The model's next
response opens with a 2-4 sentence progress evaluation that is logged as a
`reflect` trace step, then either emits the next tool call or the final answer.
This is documented in decisions.md (entry #5) and keeps the call count low
enough that the 10-call budget is realistically usable.
"""

from __future__ import annotations

import logging
from typing import Any

from .budget import BudgetExceeded, BudgetTracker
from .llm import LLMClient, LLMResponse, ToolCall
from .prompts import REFLECTION_PROMPT, SYSTEM_PROMPT
from .state import AgentState
from .tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


# Crude stuck-detection: substrings the reflection text might use when the
# agent has noticed it's not making progress. When matched, the loop injects
# a hard "change approach" nudge into the next user message.
_STUCK_MARKERS = (
    "no progress",
    "not making progress",
    "same result",
    "same answer",
    "stuck",
    "tried this already",
    "previous search",
    "same query",
)


class ReActAgent:
    """A single-task ReAct loop with reflection + budget enforcement."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        budget: BudgetTracker,
        max_iterations: int = 15,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.budget = budget
        self.max_iterations = max_iterations

    # ------------------------------------------------------------------
    # Public entry
    # ------------------------------------------------------------------

    def run(self, task: str) -> AgentState:
        """Drive the loop for one task and return the final AgentState.

        Always returns; never raises out of the budget machinery. On
        ``BudgetExceeded`` the state is annotated with stop_reason
        ``budget_exceeded`` and a partial answer is synthesized locally
        (no extra LLM call) from whatever the trace contains.
        """
        state = AgentState(task=task)
        state.add_message("user", task)
        state.add_trace("think", f"Starting task: {task}")

        try:
            while not state.done and state.iteration < self.max_iterations:
                self.budget.check()
                response = self._think(state)
                self.budget.record_call(
                    response.input_tokens,
                    response.output_tokens,
                    response.model or self.llm.model,
                )

                if response.tool_calls:
                    # Record the assistant's tool_use turn in messages.
                    state.add_message("assistant", self._assistant_blocks(response))

                    # Log reflection content if the assistant prefixed text.
                    if response.text:
                        state.add_trace(
                            "reflect" if state.iteration > 0 else "think",
                            response.text,
                            budget=self.budget.summary(),
                        )

                    # Execute every tool_use block and gather results.
                    tool_result_blocks: list[dict[str, Any]] = []
                    for tc in response.tool_calls:
                        result = self._act(tc, state)
                        tool_result_blocks.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "content": result,
                            }
                        )
                        self._observe(tc, result, state)

                    self._reflect_prefix_next(state, tool_result_blocks)
                else:
                    # No tool calls => final answer.
                    final = (response.text or "").strip()
                    state.add_message("assistant", final)
                    state.final_answer = final or "(empty final answer)"
                    state.done = True
                    state.stop_reason = "complete"
                    state.add_trace("stop", state.final_answer)

                state.iteration += 1

            if not state.done and state.iteration >= self.max_iterations:
                state.stop_reason = "max_iter"
                state.final_answer = self._partial_answer(
                    state, f"hit max_iterations={self.max_iterations}"
                )
                state.add_trace("stop", f"Stopped at max_iterations={self.max_iterations}")

        except BudgetExceeded as exc:
            state.stop_reason = "budget_exceeded"
            state.final_answer = self._partial_answer(state, str(exc))
            state.add_trace(
                "stop",
                f"Budget exceeded: {exc.reason}",
                calls_used=exc.calls_used,
                cost_used=round(exc.cost_used, 6),
            )

        return state

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _think(self, state: AgentState) -> LLMResponse:
        """Send the current message history to the LLM."""
        system = SYSTEM_PROMPT.format(
            calls_remaining=self.budget.calls_remaining,
            cost_remaining=self.budget.cost_remaining,
        )
        return self.llm.complete(
            messages=state.messages,
            tools=self.tools.list_schemas(),
            system=system,
        )

    def _act(self, tool_call: ToolCall, state: AgentState) -> str:
        """Execute a single tool call. Always returns a string."""
        state.record_tool_call(tool_call.name)
        state.add_trace(
            "act",
            f"{tool_call.name}({_short_args(tool_call.arguments)})",
            tool=tool_call.name,
            arguments=tool_call.arguments,
        )
        return self.tools.execute(tool_call.name, tool_call.arguments)

    def _observe(self, tool_call: ToolCall, result: str, state: AgentState) -> None:
        """Log the tool result."""
        state.add_trace(
            "observe",
            result,
            tool=tool_call.name,
            is_error=result.startswith("ERROR:"),
        )

    def _reflect_prefix_next(
        self,
        state: AgentState,
        tool_result_blocks: list[dict[str, Any]],
    ) -> None:
        """Inject the reflection prompt alongside the tool_result content.

        The user-role message sent back contains both:
          * the actual tool_result blocks (one per tool_use_id), and
          * a text block with the REFLECTION_PROMPT and a stuck-check nudge
            if the previous reflect step matched a stuck-marker.
        """
        reflection_text = REFLECTION_PROMPT
        if self._previously_stuck(state):
            reflection_text += (
                "\n\nIMPORTANT: Your previous reflection indicated lack of progress. "
                "Do NOT repeat the same query or tool call. Either try a meaningfully "
                "different approach or conclude with a partial answer."
            )

        content_blocks: list[dict[str, Any]] = list(tool_result_blocks)
        content_blocks.append({"type": "text", "text": reflection_text})
        state.add_message("user", content_blocks)

    def _previously_stuck(self, state: AgentState) -> bool:
        """Scan the most recent reflect step for stuck-markers."""
        for step in reversed(state.trace):
            if step.step_type == "reflect":
                content_lc = step.content.lower()
                return any(marker in content_lc for marker in _STUCK_MARKERS)
            if step.step_type == "act":
                # No reflect step yet for this round; check earlier ones.
                continue
        return False

    def _assistant_blocks(self, response: LLMResponse) -> list[dict[str, Any]]:
        """Reconstruct the assistant message content as Anthropic blocks."""
        blocks: list[dict[str, Any]] = []
        if response.text:
            blocks.append({"type": "text", "text": response.text})
        for tc in response.tool_calls:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": tc.arguments,
                }
            )
        return blocks

    def _partial_answer(self, state: AgentState, reason: str) -> str:
        """Synthesize a partial answer without consuming another LLM call.

        Combines the last assistant text (if any), the last tool observation,
        and a short note about why the agent stopped. This keeps the budget
        promise (no extra calls past the limit) while still giving the user
        something useful.
        """
        last_text = ""
        last_observation = ""
        for step in reversed(state.trace):
            if not last_text and step.step_type in ("think", "reflect"):
                last_text = step.content
            elif not last_observation and step.step_type == "observe":
                last_observation = step.content
            if last_text and last_observation:
                break

        pieces: list[str] = [f"PARTIAL ANSWER (stopped: {reason})"]
        if last_text:
            pieces.append(f"Last reasoning: {last_text[:600]}")
        if last_observation:
            pieces.append(f"Last observation: {last_observation[:600]}")
        if not last_text and not last_observation:
            pieces.append("No useful intermediate results were collected.")
        return "\n\n".join(pieces)


def _short_args(args: dict[str, Any], limit: int = 200) -> str:
    text = ", ".join(f"{k}={v!r}" for k, v in args.items())
    if len(text) > limit:
        return text[:limit].rstrip() + "..."
    return text
