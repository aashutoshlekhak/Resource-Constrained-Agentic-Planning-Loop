"""LLM client abstraction.

Wraps the Anthropic Messages API as a thin Protocol-conforming client returning
a normalized :class:`LLMResponse` (text + parsed ``tool_use`` blocks + token
counts + raw payload). The loop talks only to this interface, which keeps the
budget tracker honest and makes the Ollama stub interchangeable.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Protocol

import anthropic
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ToolCall(BaseModel):
    """A parsed tool_use request from the model."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Normalized response shape across providers."""

    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""
    model: str = ""
    # Raw provider response (best-effort, for tracing/debugging).
    raw: dict[str, Any] = Field(default_factory=dict)


class LLMClient(Protocol):
    """The interface the ReAct loop sees."""

    model: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system: str,
    ) -> LLMResponse: ...


class AnthropicClient:
    """Wraps the official Anthropic SDK.

    Defaults to Claude Haiku because the spec recommends it (cheapest;
    leaves the most budget room for tool calls and reflection).
    """

    def __init__(
        self,
        model: str = "claude-haiku-4-5",
        api_key: str | None = None,
        max_tokens: int = 1024,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to .env or pass api_key=..."
            )
        self._client = anthropic.Anthropic(api_key=api_key)

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system: str,
    ) -> LLMResponse:
        """Send a Messages API call with tool-use enabled."""
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=messages,
                tools=tools,
            )
        except anthropic.APITimeoutError as exc:
            raise RuntimeError(f"Anthropic API timeout: {exc}") from exc
        except anthropic.APIConnectionError as exc:
            raise RuntimeError(f"Anthropic API connection error: {exc}") from exc
        except anthropic.RateLimitError as exc:
            raise RuntimeError(f"Anthropic rate limit: {exc}") from exc
        except anthropic.AuthenticationError as exc:
            raise RuntimeError(f"Anthropic auth error: {exc}") from exc
        except anthropic.BadRequestError as exc:
            raise RuntimeError(f"Anthropic bad request: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise RuntimeError(f"Anthropic API status error: {exc}") from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                text_parts.append(block.text)
            elif block_type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=dict(block.input) if block.input else {},
                    )
                )
            # Ignore other block types (e.g. thinking blocks) silently.

        usage = response.usage
        return LLMResponse(
            text="\n".join(text_parts) if text_parts else None,
            tool_calls=tool_calls,
            input_tokens=getattr(usage, "input_tokens", 0),
            output_tokens=getattr(usage, "output_tokens", 0),
            stop_reason=response.stop_reason or "",
            model=response.model,
            raw={"id": response.id, "stop_reason": response.stop_reason},
        )


class OllamaClient:
    """Stub for local models.

    The spec allows starting with a stub; this client raises immediately so
    that anyone setting ``LLM_PROVIDER=ollama`` gets a clear error rather
    than silent fallback. A full implementation would translate the
    Anthropic tool-use format to Ollama's function-calling JSON and back.
    """

    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.base_url = base_url

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system: str,
    ) -> LLMResponse:
        raise NotImplementedError(
            "OllamaClient is a stub. Set LLM_PROVIDER=anthropic to run, or "
            "implement Ollama tool-use translation in agent/llm.py."
        )


def build_client_from_env() -> LLMClient:
    """Factory: returns the configured LLM client based on env vars."""
    provider = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
    model_override = os.getenv("LLM_MODEL", "").strip()

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return OllamaClient(
            model=model_override or "llama3.1",
            base_url=base_url,
        )
    if provider == "anthropic":
        return AnthropicClient(model=model_override or "claude-haiku-4-5")
    raise ValueError(
        f"Unknown LLM_PROVIDER={provider!r}; expected 'anthropic' or 'ollama'."
    )
