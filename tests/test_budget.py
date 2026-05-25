"""Tests for BudgetTracker and pricing math."""

from __future__ import annotations

import pytest

from agent.budget import BudgetExceeded, BudgetTracker
from agent.pricing import (
    CLAUDE_HAIKU_INPUT_USD_PER_TOKEN,
    CLAUDE_HAIKU_OUTPUT_USD_PER_TOKEN,
    MOCK_OLLAMA_PRICE,
    calculate_cost,
)


def test_initial_state_has_zero_usage() -> None:
    t = BudgetTracker(max_calls=10, max_cost_usd=0.20)
    assert t.calls_used == 0
    assert t.cost_used == 0.0
    assert t.calls_remaining == 10
    assert t.cost_remaining == 0.20


def test_check_does_not_raise_when_under_budget() -> None:
    t = BudgetTracker(max_calls=10, max_cost_usd=0.20)
    # Idempotent: many checks in a row are fine.
    for _ in range(5):
        t.check()


def test_check_raises_at_exactly_10_calls() -> None:
    t = BudgetTracker(max_calls=10, max_cost_usd=10.0)
    # Use 0 tokens so cost stays at 0 and only the call counter trips.
    for i in range(10):
        t.check()
        t.record_call(0, 0, "claude-haiku-4-5")
        assert t.calls_used == i + 1
    with pytest.raises(BudgetExceeded) as exc_info:
        t.check()
    assert exc_info.value.calls_used == 10
    assert "max LLM calls" in exc_info.value.reason


def test_check_raises_at_exactly_cost_limit() -> None:
    # Configure a cost limit hit before the call limit.
    t = BudgetTracker(max_calls=100, max_cost_usd=0.20)
    # Each call: 1M output tokens at $4/1M => $4. So one call blasts $0.20.
    t.check()
    t.record_call(input_tokens=0, output_tokens=1_000_000, model="claude-haiku-4-5")
    assert t.cost_used >= 0.20
    with pytest.raises(BudgetExceeded) as exc_info:
        t.check()
    assert "max cost" in exc_info.value.reason
    assert exc_info.value.cost_used >= 0.20


def test_record_call_updates_cost_correctly_for_haiku() -> None:
    t = BudgetTracker(max_calls=100, max_cost_usd=100.0)
    t.record_call(input_tokens=1000, output_tokens=500, model="claude-haiku-4-5")
    expected = 1000 * CLAUDE_HAIKU_INPUT_USD_PER_TOKEN + 500 * CLAUDE_HAIKU_OUTPUT_USD_PER_TOKEN
    assert t.cost_used == pytest.approx(expected, rel=1e-9)


def test_check_is_idempotent_after_tripping() -> None:
    t = BudgetTracker(max_calls=1, max_cost_usd=10.0)
    t.check()
    t.record_call(0, 0, "claude-haiku-4-5")
    # Two consecutive checks should both raise — state must not "consume" the trip.
    with pytest.raises(BudgetExceeded):
        t.check()
    with pytest.raises(BudgetExceeded):
        t.check()


def test_calls_and_cost_remaining_floor_at_zero() -> None:
    t = BudgetTracker(max_calls=2, max_cost_usd=0.001)
    t.record_call(input_tokens=1_000_000, output_tokens=0, model="claude-haiku-4-5")
    # Cost overshot the limit; remaining must clamp to 0 (not go negative).
    assert t.cost_remaining == 0.0
    t.record_call(0, 0, "claude-haiku-4-5")
    t.record_call(0, 0, "claude-haiku-4-5")
    assert t.calls_remaining == 0


def test_summary_shape() -> None:
    t = BudgetTracker(max_calls=10, max_cost_usd=0.20)
    t.record_call(100, 100, "claude-haiku-4-5")
    s = t.summary()
    assert {"calls_used", "calls_remaining", "max_calls", "cost_used",
            "cost_remaining", "max_cost_usd"} <= set(s)
    assert s["calls_used"] == 1
    assert s["calls_remaining"] == 9


def test_ollama_pricing_uses_mock_rate() -> None:
    cost = calculate_cost(input_tokens=1000, output_tokens=2000, model="llama3.1")
    assert cost == pytest.approx(3000 * MOCK_OLLAMA_PRICE, rel=1e-9)


def test_unknown_claude_model_falls_back_to_haiku_rates() -> None:
    cost_unknown = calculate_cost(1000, 500, "claude-future-model-9000")
    cost_haiku = calculate_cost(1000, 500, "claude-haiku-4-5")
    assert cost_unknown == pytest.approx(cost_haiku, rel=1e-9)


def test_negative_tokens_rejected() -> None:
    with pytest.raises(ValueError):
        calculate_cost(-1, 100, "claude-haiku-4-5")
    with pytest.raises(ValueError):
        calculate_cost(100, -1, "claude-haiku-4-5")


def test_invalid_tracker_args_rejected() -> None:
    with pytest.raises(ValueError):
        BudgetTracker(max_calls=0, max_cost_usd=0.20)
    with pytest.raises(ValueError):
        BudgetTracker(max_calls=10, max_cost_usd=0.0)
