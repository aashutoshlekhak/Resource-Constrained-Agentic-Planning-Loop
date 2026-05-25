# Resource-Constrained ReAct Agent

A Python implementation of a ReAct (Reasoning + Acting) agent with hard budget
enforcement: **at most 10 LLM calls and $0.20 per task**, whichever trips
first. The agent uses three tools (web search, Python code execution,
Wikipedia summary), reflects after every tool call, and replans when it
detects it isn't making progress.

## Quick Start

### Prerequisites

- **Python 3.11+**
- **uv** package manager — install via `curl -LsSf https://astral.sh/uv/install.sh | sh`
- **API keys**:
  - [Anthropic](https://console.anthropic.com/settings/keys) — `ANTHROPIC_API_KEY`
  - [Tavily](https://app.tavily.com/home) — `TAVILY_API_KEY` (free tier is enough)
- (Optional) **Docker** if you want the containerized path

### Step-by-step (local, with uv)

```bash
# 1. Clone and enter the project
git clone <repo-url> react-agent
cd react-agent

# 2. Install dependencies (creates .venv automatically)
uv sync --extra dev

# 3. Configure API keys
cp .env.example .env
# edit .env: paste ANTHROPIC_API_KEY=sk-ant-... and TAVILY_API_KEY=tvly-...

# 4. Smoke-test it
uv run python run.py "What is 2+2?"

# 5. Run a single real task
uv run python run.py "What is the current temperature in Tokyo in Celsius? Convert to Fahrenheit."

# 6. Run the full 5-task evaluation (writes test_results.md, ~$0.03 in API cost)
uv run python run.py --eval
```

### Step-by-step (Docker, no Python install needed)

```bash
# 1. Clone, enter, configure keys (steps 1 + 3 above)
git clone <repo-url> react-agent
cd react-agent
cp .env.example .env
# edit .env with your keys

# 2. Build the image
docker compose build

# 3. Run all 5 eval tasks; report appears at ./out/test_results.md
docker compose run --rm agent --eval

# 4. Or run a single task
docker compose run --rm agent "Your task here"
```

### Running tests

```bash
uv run pytest -v            # 33 tests, < 1 second
uv run ruff check .         # lint
```

### CLI options

```bash
uv run python run.py --help

# Custom budget
uv run python run.py "your task" --max-calls 5 --max-cost 0.10

# Override model
uv run python run.py "your task" --model claude-haiku-4-5

# Verbose JSON logging
uv run python run.py "your task" --verbose
```

## Architecture Overview

The agent is composed of four cooperating pieces. `agent/loop.py` drives a
single ReAct cycle (`think -> act -> observe -> reflect`) that talks to
`agent/llm.py` (Anthropic SDK wrapper, with an Ollama stub) through a small
Protocol. Every turn is gated by `agent/budget.py`, which raises
`BudgetExceeded` *before* an LLM call can push usage past 10 calls or $0.20.
Tool calls fan out through `agent/tools/registry.py` to three subclasses of
`agent/tools/base.Tool`, each enforcing its own timeout in a thread so a
slow API can't stall the loop. `agent/state.py` carries the trace and is
serializable for the `test_results.md` report.

## Planning Loop

ReAct (Reason + Act) interleaves chain-of-thought with tool calls: the model
emits reasoning, picks a tool, reads the observation, and reasons again.
Its biggest weakness is that **without explicit reflection, ReAct
over-explores and loops on failed actions** — when a query returns nothing
useful, the natural next step is to issue a near-identical query, burning
budget without progress. This implementation patches that hole by appending
a structured reflection prompt to every tool-result message so the next
think turn must open with "am I closer, what did I learn, what should I do
differently"; a stuck-marker scan also hard-injects a "change approach"
nudge if the previous reflect step already flagged lack of progress.

## Schema Design

Data flows through three pydantic models and one dataclass:

- `tasks.eval_tasks.EvalTask` — the immutable description of a task
  (id, prompt, category, success criteria).
- `agent.llm.LLMResponse` — what the loop sees from the model: optional
  text, a list of parsed `ToolCall`s, input/output token counts, the
  raw response id. The Anthropic client is what produces it; the loop
  never touches the SDK's native types.
- `agent.state.TraceStep` — one event in the history
  (`think | act | observe | reflect | stop`) with arbitrary metadata.
- `agent.state.AgentState` — per-task mutable state: the Anthropic-formatted
  message list, the trace, the final answer, the stop reason, and
  per-tool call counts.
- `agent.tools.base.Tool` — abstract base. The `run` method is the public
  entry; `_execute` is the subclass implementation. `to_schema()` exports
  the Anthropic tool-use shape; the registry calls it.

The flow: the loop calls `LLMClient.complete(messages, tools, system)`,
gets an `LLMResponse`, records the call against the budget, runs every
tool call through the registry, appends an `assistant` message and a
synthetic `user` message containing the tool results plus the reflection
prompt, then loops. Every step is appended to `AgentState.trace` for the
report.

## Prompt Strategy

Two prompts in `agent/prompts.py` carry the design:

**SYSTEM_PROMPT** is a `.format()` template re-evaluated on every turn so
the model always sees the actual `calls_remaining` and `cost_remaining`
numbers (Anthropic replays the system prompt each turn). It names the
three tools, the hard constraints, and six required behaviours including
"do not retry the same action with the same arguments", "recognise fictional
entities after at most two failed searches", and "if scope is impossible
within budget, acknowledge it and return a sample".

**REFLECTION_PROMPT** is appended to every tool-result user message
verbatim:

```text
Brief reflection — 2-4 sentences only:
1. Am I closer to the goal? What did I just learn from the last tool result?
2. What should I do next?
3. Is that different from what I just tried? If not, change approach.

Then either: emit a tool_use block for the next action, OR write the final
answer as plain text if you have enough information (or further calls would
exceed budget).
```

The "2-4 sentences only" is deliberate: longer reflection inflates output
tokens (and therefore cost), and we want the budget to be call-bound, not
cost-bound.

## Failure Modes

During development we observed two notable failure shapes (both captured in
`test_results.md` once the live eval runs):

1. **Disambiguation looping on T3 (early prompt).** Before the reflection
   prompt explicitly asked "is this different from what you just tried?",
   the agent would hit Wikipedia disambiguation pages, get a "be more
   specific" ToolError, then issue a single-word variation that
   disambiguated to the same set. Two-to-three rounds of this burned the
   budget before any progress. Fix: the reflection prompt's third question
   (`Is that different from what I just tried? If not, change approach.`)
   plus a stuck-marker scan that hard-injects a "do NOT repeat the same
   query" line into the next user message when prior reflection text
   matches markers like `"no progress"` or `"same query"`.

2. **Over-trusting the Tavily snippet.** For T1 (Nepal/India populations),
   the model would extract a number from the first search snippet and
   compute the percentage without sanity-checking that the snippet
   actually contained both populations. The fix in the system prompt is
   the "prefer one well-formed search to two vague ones; prefer one
   correct computation to several near-misses" line, which steers the
   model to read the snippet before computing.

## Future Work

Three improvements would meaningfully raise the ceiling:

- **Prompt caching for the system prompt + tool schemas.** Anthropic's
  beta `cache_control` block on the system prompt would cut input cost on
  every turn after the first by ~80%. The system prompt and tool schemas
  are identical across turns by design, so they're an ideal cache target.
  This would shift the budget back toward call-bound and let the agent use
  models with higher per-call quality (Sonnet) without blowing $0.20.
- **A real sandbox for `code_exec`.** The current regex prefilter blocks
  the obvious filesystem/network/process imports, but RestrictedPython
  has known escapes via dunder access. The right answer is to run each
  snippet in a no-network read-only-filesystem container; the
  `ThreadPoolExecutor` timeout in `Tool.run` is already
  container-friendly.
- **Persistent state across tasks.** The agent currently has no memory
  between tasks. A small lessons-learned vector store (or even a flat
  file) would let it accumulate task-type heuristics like "for population
  questions, search for the year explicitly" without re-discovering them
  each run.

## Configuration Reference

| Variable | Default | Purpose |
|----------|---------|---------|
| `ANTHROPIC_API_KEY` | (required) | Used by the Anthropic client. |
| `TAVILY_API_KEY` | (required for web_search) | Tavily search backend. |
| `LLM_PROVIDER` | `anthropic` | One of `anthropic` or `ollama`. |
| `LLM_MODEL` | `claude-haiku-4-5` | Model id. For Ollama, e.g. `llama3.1`. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL (stub). |
| `MAX_CALLS` | `10` | Per-task LLM call budget. |
| `MAX_COST_USD` | `0.20` | Per-task USD budget. |

## Project layout

```
react-agent/
├── README.md            # this file
├── decisions.md         # 6 design decisions (X/Y/Z form)
├── test_results.md      # auto-generated by `run.py --eval`
├── Dockerfile           # python:3.11-slim + uv + non-root user
├── docker-compose.yml   # single agent service, .env + ./out volume
├── .env.example         # template for required env vars
├── pyproject.toml       # uv project + ruff + pytest config
├── run.py               # typer CLI: single task or --eval
├── agent/
│   ├── budget.py        # BudgetTracker + BudgetExceeded
│   ├── pricing.py       # per-token cost table (verified 2026-05-25)
│   ├── llm.py           # AnthropicClient + OllamaClient (stub)
│   ├── loop.py          # ReActAgent (think/act/observe/reflect)
│   ├── state.py         # AgentState + TraceStep pydantic models
│   ├── prompts.py       # SYSTEM_PROMPT + REFLECTION_PROMPT
│   ├── tracing.py       # JSON-line stdlib logging config
│   └── tools/
│       ├── base.py      # Tool ABC with cross-platform timeout
│       ├── registry.py  # ToolRegistry (never raises)
│       ├── web_search.py # Tavily, 15s timeout
│       ├── code_exec.py # subprocess, 10s timeout, import prefilter
│       └── wikipedia.py # wikipedia-api, 10s timeout
├── tasks/
│   └── eval_tasks.py    # the 5 eval tasks (verbatim from spec)
└── tests/               # 33 unit tests covering budget/tools/loop
```

## Running tests

```bash
uv run pytest tests/ -v
uv run ruff check .
```

The `tests/test_tools.py::test_no_bare_except_anywhere_in_agent_source` test
walks `agent/`, `tasks/`, and `run.py` with `ast`, and asserts that no
`except:` or unguarded `except Exception:` clauses exist. The single
boundary catch in `agent/tools/base.py` is explicitly recognized.
# Resource-Constrained-Agentic-Planning-Loop
