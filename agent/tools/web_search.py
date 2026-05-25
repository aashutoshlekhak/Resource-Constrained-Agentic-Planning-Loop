"""Tavily-backed web search tool."""

from __future__ import annotations

import os
from typing import Any, ClassVar

import httpx
from tavily import InvalidAPIKeyError, MissingAPIKeyError, TavilyClient, UsageLimitExceededError

from .base import Tool, ToolError


class WebSearchTool(Tool):
    """Searches the web via the Tavily API and returns the top 3 results.

    Each result is formatted as::

        Title: <title> | URL: <url> | Snippet: <snippet>

    separated by blank lines. The tool is read-only and side-effect-free,
    aside from the outbound HTTP call.
    """

    name = "web_search"
    description = (
        "Search the web for up-to-date information. Returns the top 3 results "
        "as title/URL/snippet. Use for facts that are time-sensitive or that "
        "may have changed (current populations, weather, recent events). Do "
        "not use for static knowledge already in your training data."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query. Be specific and concise.",
            },
        },
        "required": ["query"],
    }
    timeout_seconds = 15.0

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key or os.getenv("TAVILY_API_KEY")
        self._client: TavilyClient | None = None

    def _get_client(self) -> TavilyClient:
        if self._client is None:
            if not self._api_key:
                raise ToolError(
                    "TAVILY_API_KEY is not set. Cannot perform web search."
                )
            try:
                self._client = TavilyClient(api_key=self._api_key)
            except MissingAPIKeyError as exc:
                raise ToolError("Tavily reports the API key is missing.") from exc
            except InvalidAPIKeyError as exc:
                raise ToolError("Tavily reports the API key is invalid.") from exc
        return self._client

    def _execute(self, **kwargs: Any) -> str:
        query = kwargs.get("query", "").strip()
        if not query:
            raise ToolError("web_search requires a non-empty `query`.")

        client = self._get_client()

        try:
            response = client.search(
                query=query,
                search_depth="basic",
                max_results=3,
                include_answer=False,
            )
        except MissingAPIKeyError as exc:
            raise ToolError("Tavily reports the API key is missing.") from exc
        except InvalidAPIKeyError as exc:
            raise ToolError("Tavily reports the API key is invalid.") from exc
        except UsageLimitExceededError as exc:
            raise ToolError("Tavily usage limit exceeded.") from exc
        except httpx.TimeoutException as exc:
            # Network-level timeout (separate from the wrapper-enforced one).
            raise ToolError(f"web_search: network timeout: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"web_search: HTTP error: {exc}") from exc

        results = response.get("results", []) if isinstance(response, dict) else []
        if not results:
            return f"No results found for query: {query!r}."

        lines: list[str] = []
        for r in results[:3]:
            title = (r.get("title") or "(no title)").strip()
            url = (r.get("url") or "(no url)").strip()
            snippet = (r.get("content") or r.get("snippet") or "").strip()
            # Keep snippet bounded so the LLM context doesn't blow up.
            if len(snippet) > 600:
                snippet = snippet[:600].rstrip() + "..."
            lines.append(f"Title: {title} | URL: {url} | Snippet: {snippet}")

        return "\n\n".join(lines)
