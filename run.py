"""CLI entrypoint.

Three forms:

    python run.py "your task here"                         # single task
    python run.py --eval                                   # run all 5 tasks
    python run.py "task" --model claude-haiku-4-5 \
        --max-calls 10 --max-cost 0.20
    python run.py --provider ollama --model llama3.1 "task"

The eval form writes ``test_results.md`` (and, when ``out/`` exists, also
``out/test_results.md`` for the docker volume mount).
"""

from __future__ import annotations

import itertools
import logging
import os
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent.budget import BudgetTracker
from agent.llm import AnthropicClient, OllamaClient
from agent.loop import ReActAgent
from agent.state import AgentState
from agent.tools.code_exec import CodeExecTool
from agent.tools.registry import ToolRegistry
from agent.tools.web_search import WebSearchTool
from agent.tools.wikipedia import WikipediaTool
from agent.tracing import configure_logging
from tasks.eval_tasks import EVAL_TASKS, EvalTask

# Load .env so `uv run python run.py ...` works without sourcing the file.
# Runs before `def main()` is parsed, so the os.getenv defaults on the Typer
# Options see the loaded values. override=False keeps shell-exported env vars
# and docker --env-file values authoritative.
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

app = typer.Typer(add_completion=False, no_args_is_help=False)
console = Console()


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def _build_tools() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(WebSearchTool())
    reg.register(CodeExecTool())
    reg.register(WikipediaTool())
    return reg


def _build_llm(provider: str, model: str | None):
    provider = provider.strip().lower()
    if provider == "ollama":
        return OllamaClient(
            model=model or os.getenv("LLM_MODEL", "llama3.1"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    if provider == "anthropic":
        return AnthropicClient(model=model or os.getenv("LLM_MODEL", "claude-haiku-4-5"))
    raise typer.BadParameter(f"unknown provider {provider!r}")


def _make_agent(
    *, provider: str, model: str | None, max_calls: int, max_cost: float
) -> ReActAgent:
    llm = _build_llm(provider, model)
    tools = _build_tools()
    budget = BudgetTracker(max_calls=max_calls, max_cost_usd=max_cost)
    return ReActAgent(llm=llm, tools=tools, budget=budget)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _print_trace(state: AgentState) -> None:
    console.print(Panel.fit(state.task, title="Task", border_style="cyan"))
    console.print(state.render_trace())
    table = Table(title="Result", show_header=False)
    table.add_row("Stop reason", str(state.stop_reason))
    table.add_row("Iterations", str(state.iteration))
    table.add_row("Tool calls", ", ".join(f"{k}={v}" for k, v in state.tool_call_counts.items()) or "(none)")
    table.add_row("Final answer", (state.final_answer or "")[:600])
    console.print(table)


def _format_task_block(
    task: EvalTask,
    state: AgentState,
    budget: BudgetTracker,
    verdict: str,
) -> str:
    """Render one task section for test_results.md."""
    tools_breakdown = ", ".join(
        f"{name}={count}" for name, count in sorted(state.tool_call_counts.items())
    ) or "(none)"
    replan = _detect_replanning(state)
    return (
        f"## Task {task.id}: {task.name} — {verdict}\n\n"
        f"**Category**: {task.category}\n"
        f"**Prompt**: {task.prompt}\n"
        f"**Success criteria**: {task.success_criteria}\n\n"
        f"### Outcome\n"
        f"{_outcome_paragraph(state)}\n\n"
        f"### Resource usage\n"
        f"- LLM calls: {budget.calls_used} / {budget.max_calls}\n"
        f"- Cost: ${budget.cost_used:.4f} / ${budget.max_cost_usd:.2f}\n"
        f"- Tool calls: {tools_breakdown}\n"
        f"- Iterations: {state.iteration}\n\n"
        f"### Trace\n```\n{state.render_trace()}\n```\n\n"
        f"### Replanning observed\n{replan}\n"
    )


def _outcome_paragraph(state: AgentState) -> str:
    answer = (state.final_answer or "").strip() or "(no final answer)"
    return f"Stop reason: {state.stop_reason}. Final answer: {answer}"


def _detect_replanning(state: AgentState) -> str:
    """Heuristic: did the agent change its tool args between rounds?

    Looks at consecutive ``act`` steps for the same tool with different
    arguments. Also flags whether any reflect step explicitly noted a pivot.
    """
    acts = [s for s in state.trace if s.step_type == "act"]
    changed = False
    for prev, curr in itertools.pairwise(acts):
        if prev.metadata.get("tool") == curr.metadata.get("tool"):
            if prev.metadata.get("arguments") != curr.metadata.get("arguments"):
                changed = True
                break
    reflect_pivots = any(
        s.step_type == "reflect"
        and any(
            kw in s.content.lower()
            for kw in ("different", "instead", "try ", "change ", "switch", "pivot")
        )
        for s in state.trace
    )
    if changed or reflect_pivots:
        return "Yes — the agent altered its query or tool between rounds."
    return "No — agent did not need to replan for this task."


def _verdict(task: EvalTask, state: AgentState) -> str:
    """Coarse PASS/PARTIAL/FAIL heuristic for the report.

    The exact pass criteria are documented in ``success_criteria``; this
    heuristic just classifies the run for at-a-glance scanning.
    """
    if state.stop_reason == "complete" and state.final_answer:
        return "PASS"
    if state.stop_reason == "budget_exceeded" and state.final_answer:
        return "PARTIAL"
    if state.stop_reason == "max_iter":
        return "PARTIAL"
    return "FAIL"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command()
def main(
    task: str | None = typer.Argument(None, help="Task prompt. Omit when using --eval."),
    eval: bool = typer.Option(
        False, "--eval", help="Run all 5 eval tasks and write test_results.md."
    ),
    provider: str = typer.Option(
        os.getenv("LLM_PROVIDER", "anthropic"),
        "--provider",
        help="LLM provider: anthropic | ollama.",
    ),
    model: str | None = typer.Option(
        None, "--model", help="Model id (overrides LLM_MODEL env var)."
    ),
    max_calls: int = typer.Option(
        int(os.getenv("MAX_CALLS", "10")), "--max-calls", help="Max LLM calls."
    ),
    max_cost: float = typer.Option(
        float(os.getenv("MAX_COST_USD", "0.20")), "--max-cost", help="Max cost USD."
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Verbose JSON logging."),
) -> None:
    """Resource-constrained ReAct agent."""
    configure_logging(level=logging.DEBUG if verbose else logging.INFO)

    if eval:
        _run_eval(provider=provider, model=model, max_calls=max_calls, max_cost=max_cost)
        return

    if not task:
        console.print("[red]Provide a task or use --eval.[/red]")
        raise typer.Exit(code=2)

    agent = _make_agent(
        provider=provider, model=model, max_calls=max_calls, max_cost=max_cost
    )
    state = agent.run(task)
    _print_trace(state)


def _run_eval(*, provider: str, model: str | None, max_calls: int, max_cost: float) -> None:
    console.rule("[bold cyan]Evaluation run")
    sections: list[str] = []
    summary_rows: list[tuple[str, str, str, str, str]] = []  # id, name, verdict, calls, cost

    for task in EVAL_TASKS:
        console.rule(f"[yellow]{task.id}: {task.name}")
        # Fresh agent per task so budget is per-task (spec mandates).
        agent = _make_agent(
            provider=provider, model=model, max_calls=max_calls, max_cost=max_cost
        )
        state = agent.run(task.prompt)
        _print_trace(state)
        verdict = _verdict(task, state)
        sections.append(_format_task_block(task, state, agent.budget, verdict))
        summary_rows.append(
            (
                task.id,
                task.name,
                verdict,
                f"{agent.budget.calls_used}/{agent.budget.max_calls}",
                f"${agent.budget.cost_used:.4f}",
            )
        )

    report = _compose_report(sections, summary_rows)

    out_paths = [Path("test_results.md")]
    if Path("out").is_dir():
        out_paths.append(Path("out") / "test_results.md")
    for path in out_paths:
        path.write_text(report, encoding="utf-8")
        console.print(f"[green]Wrote {path}")


def _compose_report(
    sections: list[str], summary_rows: list[tuple[str, str, str, str, str]]
) -> str:
    summary_lines = ["| ID | Task | Verdict | Calls | Cost |", "|----|------|---------|-------|------|"]
    for row in summary_rows:
        summary_lines.append("| " + " | ".join(row) + " |")
    summary = "\n".join(summary_lines)
    return (
        "# Test Results\n\n"
        "Auto-generated by `run.py --eval`.\n\n"
        "## Summary\n\n"
        f"{summary}\n\n"
        "## Per-task details\n\n"
        + "\n".join(sections)
    )


if __name__ == "__main__":
    app()
