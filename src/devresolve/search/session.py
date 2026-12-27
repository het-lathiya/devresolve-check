"""One search on one pair: hard budgets, a count of every verifier run, and a stop at the first difference."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
from time import monotonic
from typing import Any

from devresolve.catalog.loader import load_catalog
from devresolve.catalog.schema import Catalog
from devresolve.search.pairs import Pair
from devresolve.search.schema import Space, check_input
from devresolve.search.verifier import Checked


@dataclass(frozen=True)
class Budget:
    runs: int
    seconds: float = 120.0
    # Only a provider uses tokens.
    tokens: int = 0

    def __post_init__(self):
        if type(self.runs) is not int or not 1 <= self.runs <= 1000 or not 0 < self.seconds <= 3600 or not (
                type(self.tokens) is int and 0 <= self.tokens <= 1_000_000):
            raise ValueError("Invalid search budget.")


class BudgetSpent(RuntimeError):
    """A run was asked for after the search had to end."""


@dataclass(frozen=True)
class View:
    """All that a method may know about a pair. The expected label and its condition are not part of it."""

    old: str
    new: str
    space: Space
    look_up: Callable[[], dict[str, Any] | None]


@dataclass(frozen=True)
class Outcome:
    """none_found is a statement about the tried inputs and never a proof that two calls are equal."""

    state: str
    runs: int
    undecided: int
    found: dict[str, Any] | None
    verdict: str | None

    @property
    def text(self) -> str:
        if self.state == "found":
            return f"The verifier found a difference in try {self.runs}: {self.verdict}."
        if self.state == "none_found":
            return f"No difference was found in {self.runs} tries, {self.undecided} of them undecided."
        return f"The search ended without an answer after {self.runs} tries: {self.state}."


@cache
def catalog() -> Catalog:
    """Loading proves every saved run, which takes too long to repeat for each search."""
    return load_catalog()


def view_of(pair: Pair) -> View:
    return View(pair.old, pair.new, pair.space, lambda: evidence(pair.entry))


def evidence(entry_id: str | None) -> dict[str, Any] | None:
    """The one approved look-up: the documented and tested facts of the pair's own catalog entry."""
    entry = next((item for item in catalog().entries if item.id == entry_id), None)
    return entry and {"symbol": entry.symbol, "parameter": entry.parameter, "old_behaviour": entry.old_behaviour,
                      "new_behaviour": entry.new_behaviour, "action": entry.action,
                      "conditions": [item.text for item in entry.conditions],
                      "documentation": [item.summary for item in entry.evidence]}


class Session:
    """Methods can only ask for runs. The verifier decides, and nothing raises the budget."""

    def __init__(self, space: Space, check: Callable[[dict[str, Any]], Checked], budget: Budget,
                 clock: Callable[[], float] = monotonic):
        self.space, self.check, self.budget, self.clock = space, check, budget, clock
        self.deadline = clock() + budget.seconds
        self.log: list[tuple[dict[str, Any], Checked]] = []

    @property
    def found(self) -> bool:
        return bool(self.log) and self.log[-1][1].state == "different"

    @property
    def runs_left(self) -> int:
        return self.budget.runs - len(self.log)

    @property
    def seconds_left(self) -> float:
        return self.deadline - self.clock()

    @property
    def over(self) -> bool:
        return self.found or self.runs_left <= 0 or self.seconds_left <= 0

    def run(self, given: dict[str, Any]) -> Checked:
        """A refused input costs no run, because nothing was compared."""
        check_input(self.space, given)
        if self.over:
            raise BudgetSpent("The search has ended.")
        given = deepcopy(given)
        self.log.append((given, self.check(given)))
        return self.log[-1][1]

    def outcome(self) -> Outcome:
        undecided = sum(checked.state == "undecided" for _, checked in self.log)
        if self.found:
            state = "found"
        elif undecided == len(self.log):
            state = "undecided"
        else:
            state = "out_of_time" if self.runs_left > 0 and self.seconds_left <= 0 else "none_found"
        given, checked = self.log[-1] if self.found else (None, None)
        return Outcome(state, len(self.log), undecided, given, checked and checked.verdict)
