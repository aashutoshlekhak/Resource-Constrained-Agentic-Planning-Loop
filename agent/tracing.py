"""Structured JSON logging for the agent.

Configures stdlib :mod:`logging` to emit one JSON object per line. Each line
carries: timestamp, level, logger name, message, and any extra fields the
caller passes via the ``extra=`` kwarg. Used by the loop to log every step
with iteration / step_type / budget / cost.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any

_RESERVED = {
    "args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
    "levelname", "levelno", "lineno", "message", "module", "msecs", "msg", "name",
    "pathname", "process", "processName", "relativeCreated", "stack_info",
    "thread", "threadName", "taskName",
}


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            try:
                json.dumps(value)
                payload[key] = value
            except TypeError:
                payload[key] = repr(value)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: int = logging.INFO) -> None:
    """Install the JSON formatter on the root logger (idempotent)."""
    root = logging.getLogger()
    root.setLevel(level)
    # Replace any existing handlers so re-configuration in tests is clean.
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(_JsonFormatter())
    root.addHandler(handler)


def log_step(
    logger: logging.Logger,
    *,
    iteration: int,
    step_type: str,
    content_summary: str,
    budget_remaining: int,
    cost_used: float,
    **extra: Any,
) -> None:
    """Convenience wrapper used by the loop to log a single step."""
    logger.info(
        content_summary,
        extra={
            "iteration": iteration,
            "step_type": step_type,
            "budget_remaining": budget_remaining,
            "cost_used": round(cost_used, 6),
            **extra,
        },
    )
