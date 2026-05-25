"""Base classes and exceptions for the agent's tool system.

Every tool inherits from :class:`Tool`, declares a mandatory ``timeout_seconds``
class attribute, and implements ``_execute``. The public ``run`` method enforces
the timeout in a thread (cross-platform: ``signal.alarm`` doesn't exist on
Windows and breaks if the agent is ever embedded in a non-main thread), and
converts any subclass exception into a :class:`ToolError` so the registry can
surface it as a string for the LLM to read and react to.
"""

from __future__ import annotations

import concurrent.futures
from abc import ABC, abstractmethod
from typing import Any, ClassVar


class ToolError(Exception):
    """Recoverable tool failure.

    The ReAct loop catches these, formats the message as a tool-result block,
    and lets the LLM decide whether to retry, switch tools, or give up.
    """


class ToolTimeout(ToolError):
    """Tool exceeded its declared ``timeout_seconds``."""


class Tool(ABC):
    """Abstract base class for tools.

    Subclasses must declare:

    * ``name`` (class attr) — short identifier used by the LLM and registry.
    * ``description`` — human-readable description sent to the LLM.
    * ``input_schema`` — JSON schema for the arguments.
    * ``timeout_seconds`` — mandatory float, enforced by :meth:`run`.

    And implement :meth:`_execute`.
    """

    name: str = ""
    description: str = ""
    input_schema: ClassVar[dict[str, Any]] = {}
    timeout_seconds: float = 0.0

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Don't enforce on intermediate ABCs; only concrete tools.
        if not getattr(cls, "__abstractmethods__", None):
            if not cls.name:
                raise TypeError(f"{cls.__name__} must declare a non-empty `name`")
            if not cls.description:
                raise TypeError(f"{cls.__name__} must declare a non-empty `description`")
            if cls.timeout_seconds <= 0:
                raise TypeError(
                    f"{cls.__name__} must declare a positive `timeout_seconds`; "
                    f"got {cls.timeout_seconds!r}"
                )

    @abstractmethod
    def _execute(self, **kwargs: Any) -> str:
        """Subclasses implement. Must return a string result for the LLM."""

    def run(self, **kwargs: Any) -> str:
        """Run ``_execute`` with timeout enforcement.

        Returns the string result on success. Raises :class:`ToolTimeout`
        if execution exceeds ``timeout_seconds``; raises :class:`ToolError`
        for any other exception, preserving the original message.

        Uses a non-context-managed executor so a timed-out worker does not
        delay the caller: ``shutdown(wait=False, cancel_futures=True)`` is
        invoked on the timeout path so this method returns promptly.
        """
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self._execute, **kwargs)
        try:
            try:
                return future.result(timeout=self.timeout_seconds)
            except concurrent.futures.TimeoutError as exc:
                raise ToolTimeout(
                    f"{self.name} exceeded {self.timeout_seconds}s timeout"
                ) from exc
            except ToolError:
                raise
            except Exception as exc:
                # Boundary conversion: any subclass exception becomes a ToolError
                # so the loop has a single error type to handle. The original is
                # chained via __cause__ for debugging.
                raise ToolError(f"{self.name} failed: {type(exc).__name__}: {exc}") from exc
        finally:
            # Don't block on the worker thread; abandon it.
            executor.shutdown(wait=False, cancel_futures=True)

    def to_schema(self) -> dict[str, Any]:
        """Return the Anthropic tool-use schema for this tool."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
