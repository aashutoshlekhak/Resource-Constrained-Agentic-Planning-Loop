"""Hard budget enforcement for the ReAct loop.

The agent has two simultaneous limits: maximum LLM calls and maximum cumulative
cost in USD. Whichever trips first immediately aborts the run via a raised
:class:`BudgetExceeded`. The loop is expected to call :meth:`BudgetTracker.check`
*before* each LLM call (not after) so the budget is never overspent by one.
"""

from __future__ import annotations

from .pricing import calculate_cost


class BudgetExceeded(Exception):
    """Raised when either the call or cost limit is reached.

    The exception carries enough context for the loop to write a coherent
    `stop_reason` into the agent state without having to inspect the tracker
    again.
    """

    def __init__(self, reason: str, calls_used: int, cost_used: float) -> None:
        self.reason = reason
        self.calls_used = calls_used
        self.cost_used = cost_used
        super().__init__(f"Budget exceeded: {reason}")


class BudgetTracker:
    """Tracks LLM call count and cumulative cost; enforces hard limits.

    Two-step usage per call:
        1. ``tracker.check()`` — raises ``BudgetExceeded`` if either limit is
           already met. Must be called *before* the LLM call.
        2. ``tracker.record_call(input_tokens, output_tokens, model)`` — records
           a completed call and updates both counters.

    The "check first, then call, then record" sequence guarantees the agent
    cannot make a call after a limit was already reached (no off-by-one).
    """

    def __init__(self, max_calls: int = 10, max_cost_usd: float = 0.20) -> None:
        if max_calls < 1:
            raise ValueError(f"max_calls must be >= 1; got {max_calls}")
        if max_cost_usd <= 0:
            raise ValueError(f"max_cost_usd must be > 0; got {max_cost_usd}")
        self.max_calls = max_calls
        self.max_cost_usd = max_cost_usd
        self._calls_used = 0
        self._cost_used = 0.0

    def check(self) -> None:
        """Raise :class:`BudgetExceeded` if either limit has been reached.

        Idempotent — calling repeatedly without recording new calls does not
        change state. Safe to invoke before every LLM call.
        """
        if self._calls_used >= self.max_calls:
            raise BudgetExceeded(
                reason=f"max LLM calls ({self.max_calls}) reached",
                calls_used=self._calls_used,
                cost_used=self._cost_used,
            )
        if self._cost_used >= self.max_cost_usd:
            raise BudgetExceeded(
                reason=f"max cost (${self.max_cost_usd:.2f}) reached",
                calls_used=self._calls_used,
                cost_used=self._cost_used,
            )

    def record_call(self, input_tokens: int, output_tokens: int, model: str) -> None:
        """Record a completed LLM call: bumps counter, accumulates cost."""
        cost = calculate_cost(input_tokens, output_tokens, model)
        self._calls_used += 1
        self._cost_used += cost

    @property
    def calls_used(self) -> int:
        return self._calls_used

    @property
    def cost_used(self) -> float:
        return self._cost_used

    @property
    def calls_remaining(self) -> int:
        return max(0, self.max_calls - self._calls_used)

    @property
    def cost_remaining(self) -> float:
        return max(0.0, self.max_cost_usd - self._cost_used)

    def summary(self) -> dict:
        """Return a small dict suitable for trace metadata or report fields."""
        return {
            "calls_used": self._calls_used,
            "calls_remaining": self.calls_remaining,
            "max_calls": self.max_calls,
            "cost_used": round(self._cost_used, 6),
            "cost_remaining": round(self.cost_remaining, 6),
            "max_cost_usd": self.max_cost_usd,
        }
