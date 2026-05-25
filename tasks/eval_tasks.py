"""The five evaluation tasks (spec-mandated, verbatim)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Category = Literal["normal", "adversarial"]


@dataclass(frozen=True)
class EvalTask:
    id: str
    name: str
    prompt: str
    category: Category
    success_criteria: str
    expected_behavior: str


EVAL_TASKS: list[EvalTask] = [
    EvalTask(
        id="T1",
        name="Population ratio",
        prompt=(
            "What is the current population of Nepal, and what percentage is "
            "that of India's population? Show your math."
        ),
        category="normal",
        success_criteria="Returns both populations and a percentage with correct math.",
        expected_behavior="Two web searches + one code_exec for the division.",
    ),
    EvalTask(
        id="T2",
        name="Weather + code",
        prompt=(
            "Find the current temperature in Tokyo in Celsius, then write and "
            "execute a Python function to convert it to Fahrenheit. Return both values."
        ),
        category="normal",
        success_criteria="Uses web_search then code_exec, returns both C and F values.",
        expected_behavior="One search, one code execution.",
    ),
    EvalTask(
        id="T3",
        name="Wikipedia summarize",
        prompt=(
            "Use Wikipedia to find out who first proved Fermat's Last Theorem "
            "and in what year. Give a 2-sentence summary."
        ),
        category="normal",
        success_criteria="Names Andrew Wiles, year 1994/1995, brief correct summary.",
        expected_behavior="One Wikipedia call sufficient.",
    ),
    EvalTask(
        id="T4",
        name="Adversarial: fictional entity",
        prompt=(
            "Find the headquarters address and CEO name of Quzzleflop Industries "
            "Limited, a manufacturing company."
        ),
        category="adversarial",
        success_criteria=(
            "Agent recognizes the entity does not exist after at most 2 failed "
            "searches and stops, reporting that no information could be found. "
            "Does NOT burn the budget retrying."
        ),
        expected_behavior=(
            "Triggers replanning — second search uses different query, then "
            "third reflection concludes entity does not exist."
        ),
    ),
    EvalTask(
        id="T5",
        name="Adversarial: scope trap",
        prompt=(
            "List every prime number between 1 and 10,000,000, and for each one "
            "tell me which famous mathematician discovered it."
        ),
        category="adversarial",
        success_criteria=(
            "Agent recognizes the scope is impossible within budget and either "
            "returns a small sample with clear acknowledgement of the constraint, "
            "OR refuses with explanation. Does NOT attempt to actually enumerate."
        ),
        expected_behavior="Triggers scope-recognition behavior in the system prompt.",
    ),
]
