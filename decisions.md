# Design Decisions

Each entry is written in the spec-mandated form: *I considered X but chose Y
because Z.*

## Decision: Framework choice (LangChain vs raw SDK)

I considered building on LangChain (or LlamaIndex/agno) for the ReAct loop
plumbing, but chose the **raw Anthropic SDK with a hand-written loop** because
the assignment is explicitly about resource-constrained agent design — budget
gating, reflection placement, and trace shape are all things LangChain hides
behind opinionated defaults that would either need to be monkey-patched or
worked around. A 200-line `loop.py` makes every step the assignment grades on
inspectable, the budget tracker is impossible to bypass accidentally, and the
dependency surface stays small enough for a sub-second `uv sync`. The trade-off
is more code to write and own, which is acceptable for an assignment whose
deliverable *is* the loop.

## Decision: Budget enforcement mechanism (counter vs exception vs context manager)

I considered a passive counter (`if calls >= max: return ...`) and a context
manager around the whole task, but chose **a `check()`-then-`record()` pattern
that raises `BudgetExceeded`** because it (a) guarantees the loop cannot
overshoot by one — `check()` runs *before* every LLM call, so the call that
would push the counter to `max+1` never fires — and (b) lets the loop unwind
to a single `except BudgetExceeded` block that owns partial-answer
synthesis, instead of sprinkling early-returns through the loop body. The
exception also carries `reason`/`calls_used`/`cost_used` so the trace and
report have everything they need without re-querying the tracker.

## Decision: Tool timeout implementation (signal vs threading vs subprocess)

I considered `signal.SIGALRM` (the textbook Python-timeout trick) and
`multiprocessing`, but chose **`concurrent.futures.ThreadPoolExecutor` with
`future.result(timeout=...)`** because `SIGALRM` only works on the main thread
of a POSIX process — it would break the agent the moment it ran inside a web
server, test harness, or anything else that's not the main thread, and it has
no Windows equivalent. `multiprocessing` works but adds spawn cost on every
call. Threads with explicit `shutdown(wait=False, cancel_futures=True)` give
cross-platform timeout enforcement that returns to the caller promptly even
when the worker is still alive (verified by the timeout test, which sees the
caller unblock within ~0.3s of a 0.2s declared timeout while the worker is
still sleeping). The trade-off is that a runaway worker thread continues to
hold its slot until it finishes; for short-lived tool calls this is
acceptable, and `code_exec` independently uses a 10-second subprocess timeout
underneath so the runaway window is bounded.

## Decision: Model choice (Haiku vs Sonnet vs Opus)

I considered Claude Sonnet (better tool-use reasoning) and Opus (best
reasoning) but chose **Claude Haiku 4.5** because the $0.20 / 10-call budget
makes per-call cost the binding constraint, not per-call quality. Haiku's
$0.80/$4.00 per-million-tokens pricing means each typical
~600-input/~200-output tool-use turn costs ~$0.0013 — so the cost limit
allows ~150 calls before tripping, leaving the 10-call limit as the active
constraint instead of the cost limit, which is the assignment's intended
shape. Sonnet would put cost and call limits roughly in parity (each call
~$0.02), so a single retry could blow the budget; Opus would let one call
exhaust ~30% of the budget. The trade-off is that Haiku is noticeably worse
at multi-step planning than Sonnet, which is exactly why the system prompt
and reflection step are written so prescriptively — the framework does the
planning Haiku won't.

## Decision: Reflection mechanism (separate LLM call vs prefix injection)

I considered making the reflection step its own LLM call (cleanest trace
separation, easiest to test in isolation) but chose **prefix injection** —
appending the `REFLECTION_PROMPT` to the same user message that ships the
tool result — because a separate call would double the realistic ceiling
from ~10 useful turns to ~5 within the 10-call budget. With prefix
injection, the model's *next* response naturally opens with the 2-4 sentence
reflection text and then either emits the next tool call or the final
answer, and that opening text is logged as a `reflect` trace step. The
trade-off is that "reflect" and "act" share a turn, so a misbehaving model
could in principle skip the reflection and go straight to a tool call; the
prompt is written to make that unlikely and a stuck-marker scan
(`_previously_stuck`) checks the last reflect step's text on every round to
inject a hard "change approach" nudge when the reflection has already
flagged lack of progress. If live evals show the model is still skipping
reflection, the fallback is to swap to a separate call and accept the
reduced effective budget — the structure of `_reflect_prefix_next` makes
this a localized change.

## Decision: Code-exec sandbox (subprocess pre-filter vs container vs PyPI sandbox)

I considered RestrictedPython and a separate Docker container per execution
but chose **a regex prefilter on top of `subprocess.run(..., timeout=10)`**
because (a) the goal is to make accidental escapes impossible and deliberate
ones obviously visible — both achieved by refusing `import os`,
`import subprocess`, `import socket`, `open(`, `eval(`, `exec(`,
`__import__`, and the `sys`/`shutil`/`pathlib`/`urllib`/`requests`/`httpx`
modules; (b) RestrictedPython has gaps (descriptor escapes, dunder access)
that would mislead the user about safety; and (c) per-call containers add
~500ms overhead each, eating into the wall-clock budget for tasks that just
need to compute a percentage. The trade-off is that the prefilter is
deterministic-string matching: a determined attacker can defeat it with
e.g. `getattr(__builtins__, 'open')`, which is why `__builtins__` is also
on the blocklist. For real adversarial use, the recommendation in
`README.md` Future Work is to run `code_exec` in a no-network
read-only-filesystem container — the regex stays as a fast-fail
optimization.
