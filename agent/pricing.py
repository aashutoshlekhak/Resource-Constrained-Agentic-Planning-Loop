"""Token-cost pricing table for the LLMs used by the agent.

Prices are expressed in USD per token (not per million) for direct multiplication.
Spec-mandated rates for Claude Haiku 4.5; verified 2026-05-25 against the spec
build document. If Anthropic updates list prices, update the constants below and
the verification date.
"""

from __future__ import annotations

# Per-token USD prices (i.e. price-per-1M-tokens divided by 1_000_000).
# Claude Haiku 4.5 list prices per the build spec: $0.80 / 1M input,
# $4.00 / 1M output. Verified 2026-05-25.
CLAUDE_HAIKU_INPUT_USD_PER_TOKEN = 0.80 / 1_000_000
CLAUDE_HAIKU_OUTPUT_USD_PER_TOKEN = 4.00 / 1_000_000

# Simulated price for local Ollama models: a flat $0.01 per 1k tokens
# (applied uniformly to input + output) so that the budget tracker still
# has meaningful numbers when running locally.
MOCK_OLLAMA_PRICE = 0.01 / 1000


# Family -> (input_per_token, output_per_token).
_PRICING: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (CLAUDE_HAIKU_INPUT_USD_PER_TOKEN, CLAUDE_HAIKU_OUTPUT_USD_PER_TOKEN),
    # Older haiku names map to the same rates so the tracker keeps working
    # if the model id is overridden via env var.
    "claude-3-5-haiku-latest": (CLAUDE_HAIKU_INPUT_USD_PER_TOKEN, CLAUDE_HAIKU_OUTPUT_USD_PER_TOKEN),
    "claude-3-haiku-20240307": (CLAUDE_HAIKU_INPUT_USD_PER_TOKEN, CLAUDE_HAIKU_OUTPUT_USD_PER_TOKEN),
}


def calculate_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    """Return the USD cost of a completed LLM call.

    Args:
        input_tokens: Prompt tokens billed for the call.
        output_tokens: Completion tokens billed for the call.
        model: Model identifier as reported by the provider.

    Returns:
        Cost in USD as a float. Ollama models use the simulated price.
        Unknown Claude variants fall back to Haiku rates (and are flagged
        via a structured logging event upstream by the LLM client).
    """
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError(f"token counts must be non-negative; got {input_tokens=}, {output_tokens=}")

    if model.startswith("ollama:") or model.startswith("llama") or model.startswith("mistral"):
        return (input_tokens + output_tokens) * MOCK_OLLAMA_PRICE

    rates = _PRICING.get(model)
    if rates is None:
        # Unknown Claude variant — fall back to Haiku rates so the budget
        # still enforces something. The LLM client logs a warning.
        rates = (CLAUDE_HAIKU_INPUT_USD_PER_TOKEN, CLAUDE_HAIKU_OUTPUT_USD_PER_TOKEN)

    in_rate, out_rate = rates
    return input_tokens * in_rate + output_tokens * out_rate
