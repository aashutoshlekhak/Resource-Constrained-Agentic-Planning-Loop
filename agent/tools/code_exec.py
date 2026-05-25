"""Constrained Python code execution tool.

Executes a snippet with a per-call timeout in a subprocess. A small prefilter
refuses obvious filesystem/network/process-escape attempts. This is *not* a
full sandbox — it is a guardrail that makes accidental escapes impossible and
deliberate ones obviously visible. For real isolation, use a container with no
network and a read-only filesystem; this is noted in ``decisions.md`` and
``README.md`` Future Work.
"""

from __future__ import annotations

import re
import subprocess
import sys
from typing import Any, ClassVar

from .base import Tool, ToolError

# Patterns that obviously aim to escape the sandbox.
# Matched as whole tokens / call sites (word boundaries / parentheses) so that
# safe identifiers like `closed` or `disclose` are not flagged.
_BLOCKED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("import os", re.compile(r"\bimport\s+os\b")),
    ("from os import ...", re.compile(r"\bfrom\s+os\b")),
    ("import subprocess", re.compile(r"\bimport\s+subprocess\b")),
    ("from subprocess import ...", re.compile(r"\bfrom\s+subprocess\b")),
    ("import socket", re.compile(r"\bimport\s+socket\b")),
    ("from socket import ...", re.compile(r"\bfrom\s+socket\b")),
    ("import sys", re.compile(r"\bimport\s+sys\b")),
    ("from sys import ...", re.compile(r"\bfrom\s+sys\b")),
    ("import shutil", re.compile(r"\bimport\s+shutil\b")),
    ("import pathlib", re.compile(r"\bimport\s+pathlib\b")),
    ("import urllib", re.compile(r"\bimport\s+urllib\b")),
    ("import requests", re.compile(r"\bimport\s+requests\b")),
    ("import httpx", re.compile(r"\bimport\s+httpx\b")),
    ("open(", re.compile(r"\bopen\s*\(")),
    ("eval(", re.compile(r"\beval\s*\(")),
    ("exec(", re.compile(r"\bexec\s*\(")),
    ("__import__", re.compile(r"\b__import__\b")),
    ("globals(", re.compile(r"\bglobals\s*\(")),
    ("locals(", re.compile(r"\blocals\s*\(")),
    ("getattr-builtins", re.compile(r"__builtins__")),
)


class CodeExecTool(Tool):
    """Runs a short Python snippet in a fresh subprocess with a timeout.

    On success returns the captured stdout. On runtime error returns
    ``ERROR: <reason>: <stderr>`` so the LLM can read and react. Snippets
    containing obvious sandbox-escape constructs are refused outright.
    """

    name = "code_exec"
    description = (
        "Execute a short Python 3 snippet and return its stdout. Use this for "
        "math, string manipulation, or any deterministic computation. The "
        "snippet runs in a fresh subprocess with a 10-second timeout. "
        "Filesystem, subprocess, socket, and dynamic-import constructs are "
        "rejected; if you need external data, use web_search or wikipedia "
        "instead. Print the result you want returned."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": (
                    "Python source. Must print the value(s) you need returned. "
                    "Cannot import os, subprocess, socket, sys, shutil, "
                    "pathlib, urllib, requests, httpx, and cannot use open(), "
                    "eval(), exec(), or __import__."
                ),
            },
        },
        "required": ["code"],
    }
    timeout_seconds = 12.0  # outer wrapper; subprocess itself uses 10s

    def _prefilter(self, code: str) -> None:
        for label, pattern in _BLOCKED_PATTERNS:
            if pattern.search(code):
                raise ToolError(
                    f"code_exec refused: snippet contains disallowed construct "
                    f"({label}). Stick to pure-Python computation."
                )

    def _execute(self, **kwargs: Any) -> str:
        code = kwargs.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ToolError("code_exec requires a non-empty `code` string.")

        self._prefilter(code)

        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-c", code],
                timeout=10,
                capture_output=True,
                text=True,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolError("code_exec: snippet timed out after 10s") from exc
        except subprocess.SubprocessError as exc:
            raise ToolError(f"code_exec: subprocess error: {exc}") from exc
        except FileNotFoundError as exc:
            raise ToolError(f"code_exec: python interpreter not found: {exc}") from exc

        if completed.returncode != 0:
            stderr = (completed.stderr or "").strip() or "(no stderr)"
            return f"ERROR: returncode={completed.returncode}: {stderr[-1000:]}"

        stdout = completed.stdout or ""
        # Bound output so a runaway print doesn't poison the context.
        if len(stdout) > 4000:
            stdout = stdout[:4000].rstrip() + "\n...(truncated)"
        return stdout.rstrip() or "(no stdout)"
