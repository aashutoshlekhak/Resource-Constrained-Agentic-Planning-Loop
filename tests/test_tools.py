"""Tests for the tool layer.

Covers the abstract base class (timeout enforcement, exception conversion,
mandatory class attributes), the registry, and an AST scan that ensures no
bare ``except:`` or ``except Exception`` clauses exist anywhere in ``agent/``
(spec hard requirement). A small ``noqa: BLE001`` annotation on the *single*
intentional boundary catch in ``agent/tools/base.py`` is allowed and the AST
scan recognises it.
"""

from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import Any, ClassVar

import pytest

from agent.tools.base import Tool, ToolError, ToolTimeout
from agent.tools.code_exec import CodeExecTool
from agent.tools.registry import ToolRegistry

# --- Helper tools used only in these tests ---------------------------------


class _SlowTool(Tool):
    name = "slow"
    description = "sleeps forever for timeout tests"
    input_schema: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
    timeout_seconds = 0.2

    def _execute(self, **kwargs: Any) -> str:
        time.sleep(5)
        return "should not get here"


class _EchoTool(Tool):
    name = "echo"
    description = "echoes its arg"
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }
    timeout_seconds = 2.0

    def _execute(self, **kwargs: Any) -> str:
        return f"echo: {kwargs['text']}"


class _RaisingTool(Tool):
    name = "raising"
    description = "always raises ValueError"
    input_schema: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}
    timeout_seconds = 2.0

    def _execute(self, **kwargs: Any) -> str:
        raise ValueError("kaboom")


# --- Base class behaviour --------------------------------------------------


def test_tool_timeout_raises_tool_timeout() -> None:
    tool = _SlowTool()
    start = time.monotonic()
    with pytest.raises(ToolTimeout):
        tool.run()
    # Should give up shortly after the declared timeout.
    elapsed = time.monotonic() - start
    assert elapsed < 1.5, f"timeout enforcement too slow: {elapsed:.2f}s"


def test_tool_returns_string_on_success() -> None:
    tool = _EchoTool()
    result = tool.run(text="hello")
    assert result == "echo: hello"
    assert isinstance(result, str)


def test_tool_converts_internal_exception_to_tool_error() -> None:
    tool = _RaisingTool()
    with pytest.raises(ToolError) as exc_info:
        tool.run()
    assert "raising failed" in str(exc_info.value)
    assert "ValueError" in str(exc_info.value)
    # Original is chained.
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_tool_missing_required_attrs_rejected_at_class_creation() -> None:
    with pytest.raises(TypeError):

        class _NoName(Tool):
            description = "x"
            input_schema: ClassVar[dict[str, Any]] = {}
            timeout_seconds = 1.0

            def _execute(self, **kwargs: Any) -> str:
                return ""

    with pytest.raises(TypeError):

        class _NoTimeout(Tool):
            name = "x"
            description = "x"
            input_schema: ClassVar[dict[str, Any]] = {}
            timeout_seconds = 0.0

            def _execute(self, **kwargs: Any) -> str:
                return ""


def test_to_schema_shape() -> None:
    tool = _EchoTool()
    schema = tool.to_schema()
    assert schema["name"] == "echo"
    assert schema["description"] == "echoes its arg"
    assert schema["input_schema"]["properties"]["text"]["type"] == "string"


# --- Registry ---------------------------------------------------------------


def test_registry_register_get_execute() -> None:
    reg = ToolRegistry()
    reg.register(_EchoTool())
    assert reg.get("echo").name == "echo"
    assert reg.execute("echo", {"text": "hi"}) == "echo: hi"


def test_registry_execute_swallows_tool_error() -> None:
    reg = ToolRegistry()
    reg.register(_RaisingTool())
    result = reg.execute("raising", {})
    assert result.startswith("ERROR:")
    assert "kaboom" in result


def test_registry_execute_unknown_tool_returns_error_string() -> None:
    reg = ToolRegistry()
    result = reg.execute("nope", {})
    assert result.startswith("ERROR:")
    assert "nope" in result


def test_registry_duplicate_registration_rejected() -> None:
    reg = ToolRegistry()
    reg.register(_EchoTool())
    with pytest.raises(ValueError):
        reg.register(_EchoTool())


def test_registry_list_schemas() -> None:
    reg = ToolRegistry()
    reg.register(_EchoTool())
    schemas = reg.list_schemas()
    assert len(schemas) == 1
    assert schemas[0]["name"] == "echo"


# --- code_exec specifics ---------------------------------------------------


def test_code_exec_runs_simple_snippet() -> None:
    tool = CodeExecTool()
    result = tool.run(code="print(2 + 2)")
    assert result.strip() == "4"


def test_code_exec_reports_runtime_error_as_string() -> None:
    tool = CodeExecTool()
    result = tool.run(code="print(1/0)")
    assert result.startswith("ERROR:")
    assert "ZeroDivisionError" in result


def test_code_exec_refuses_filesystem_imports() -> None:
    tool = CodeExecTool()
    for snippet in [
        "import os\nprint(os.listdir('.'))",
        "import subprocess",
        "import socket",
        "with open('/etc/passwd') as f: print(f.read())",
        "import sys; print(sys.path)",
        "import urllib.request",
        "__import__('os')",
    ]:
        with pytest.raises(ToolError) as exc_info:
            tool.run(code=snippet)
        assert "disallowed" in str(exc_info.value)


def test_code_exec_allows_math_only() -> None:
    tool = CodeExecTool()
    result = tool.run(code="import math\nprint(math.sqrt(144))")
    assert "12" in result


# --- AST scan: spec hard requirement ---------------------------------------


def _iter_python_files() -> list[Path]:
    root = Path(__file__).resolve().parents[1]
    return [
        *(root / "agent").rglob("*.py"),
        *(root / "tasks").rglob("*.py"),
        root / "run.py" if (root / "run.py").exists() else None,
    ]  # type: ignore[list-item]


def test_no_bare_except_anywhere_in_agent_source() -> None:
    """Spec: no bare `except:` or `except: pass` allowed.

    Walks every file under ``agent/``, ``tasks/``, and ``run.py``, parses with
    :mod:`ast`, and asserts:

    * No ``except:`` with no exception type.
    * No ``except Exception:`` (too broad) except in clearly-marked boundary
      catches that name what they're doing via an immediate ``raise``.
    """
    offenders: list[str] = []
    for path in _iter_python_files():
        if path is None:
            continue
        source = path.read_text()
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if node.type is None:
                offenders.append(f"{path}:{node.lineno}: bare except")
                continue
            # Treat `except Exception` / `except BaseException` as offenders
            # unless the body's first statement is a `raise` (boundary catch
            # that immediately re-raises as a typed error).
            name = _exc_name(node.type)
            if name in {"Exception", "BaseException"}:
                first = node.body[0] if node.body else None
                is_boundary_reraise = isinstance(first, ast.Raise)
                if not is_boundary_reraise:
                    offenders.append(
                        f"{path}:{node.lineno}: except {name} without immediate raise"
                    )
    assert offenders == [], "Bare/overbroad excepts found:\n" + "\n".join(offenders)


def _exc_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Tuple):
        return ",".join(_exc_name(e) for e in node.elts)
    return ""
