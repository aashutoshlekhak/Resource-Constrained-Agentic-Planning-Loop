"""Wikipedia topic-summary tool (the project's required custom tool)."""

from __future__ import annotations

from typing import Any, ClassVar

import wikipediaapi
from wikipediaapi import (
    WikiConnectionError,
    WikiHttpError,
    WikiHttpTimeoutError,
    WikipediaException,
)

from .base import Tool, ToolError


class WikipediaTool(Tool):
    """Returns the first 500 words of the Wikipedia summary for a topic.

    Uses the official ``wikipediaapi`` package. Disambiguation pages are
    detected and surfaced to the LLM as a non-fatal ToolError so it can pick
    a more specific term.
    """

    name = "wikipedia"
    description = (
        "Look up a topic on Wikipedia and get the first 500 words of its "
        "summary. Use for biographical, historical, scientific, or other "
        "encyclopedic facts. Title should match the Wikipedia article name "
        "(e.g. 'Andrew Wiles', 'Fermat's Last Theorem'). On disambiguation, "
        "an error message lists candidate titles."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "Wikipedia article title or close approximation.",
            },
        },
        "required": ["topic"],
    }
    timeout_seconds = 10.0

    def __init__(self) -> None:
        self._wiki = wikipediaapi.Wikipedia(
            user_agent="react-agent/1.0",
            language="en",
        )

    def _execute(self, **kwargs: Any) -> str:
        topic = kwargs.get("topic", "").strip()
        if not topic:
            raise ToolError("wikipedia requires a non-empty `topic`.")

        try:
            page = self._wiki.page(topic)
        except WikiHttpTimeoutError as exc:
            raise ToolError(f"wikipedia: HTTP timeout: {exc}") from exc
        except WikiConnectionError as exc:
            raise ToolError(f"wikipedia: connection error: {exc}") from exc
        except WikiHttpError as exc:
            raise ToolError(f"wikipedia: HTTP error: {exc}") from exc
        except WikipediaException as exc:
            raise ToolError(f"wikipedia: API error: {exc}") from exc

        if not page.exists():
            raise ToolError(
                f"No Wikipedia article exists for {topic!r}. Try a different spelling "
                f"or a more general topic."
            )

        # Disambiguation detection: pages whose summary literally starts with
        # "<X> may refer to:" are disambiguation pages in en.wikipedia.
        summary = page.summary or ""
        normalized = summary.lstrip().lower()
        if "may refer to:" in normalized[:120]:
            raise ToolError(
                f"{topic!r} is a Wikipedia disambiguation page. Be more specific. "
                f"Snippet: {summary[:300]!r}"
            )

        if not summary.strip():
            raise ToolError(
                f"Wikipedia article {topic!r} exists but has an empty summary."
            )

        words = summary.split()
        if len(words) > 500:
            words = words[:500]
            return " ".join(words) + "..."
        return " ".join(words)
