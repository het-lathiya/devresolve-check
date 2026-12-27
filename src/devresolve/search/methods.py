"""The rivals. Each one proposes inputs from the same view of a pair and stops at the first difference."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import math
import random
import re
import tempfile
from typing import Any

from devresolve.search.schema import PREFIX, Domain, Space, assemble, edges, pick
from devresolve.search.session import Outcome, Session, View
from devresolve.verifier.registry import Choice, Whole

Inputs = Iterator[dict[str, Any]]
METHODS = ("fixed-inputs", "random-inputs", "property-based", "fixed-tool-order")
SEEDED = frozenset({"random-inputs", "property-based"})


def primes() -> Iterator[int]:
    number = 2
    while True:
        if all(number % other for other in range(2, math.isqrt(number) + 1)):
            yield number
        number += 1


def fixed_inputs(view: View, seed: int | None = None) -> Inputs:
    """The middle, the lowest and the highest values, then a list that spreads evenly over all fields.

    The place of a field in input n is the fraction of n times the root of a prime, one prime per
    field. The list depends on the schema alone, so it could be written down before any run.
    """
    fields = view.space.fields()
    for place in (0.5, 0.0, 1.0):
        yield assemble({name: pick(domain, place) for name, domain in fields.items()})
    steps = [math.sqrt(prime) for _, prime in zip(fields, primes())]
    number = 0
    while True:
        number += 1
        yield assemble({name: pick(domain, (0.5 + number * step) % 1)
                        for (name, domain), step in zip(fields.items(), steps)})


def random_inputs(view: View, seed: int | None = 0) -> Inputs:
    """Every field on its own, with equal chance for all its values."""
    source, fields = random.Random(seed), view.space.fields()
    while True:
        yield assemble({name: pick(domain, source.random()) for name, domain in fields.items()})


def fixed_tool_order(view: View, seed: int | None = None) -> Inputs:
    """The tools in a set order, with no choice in between: evidence, sweeps, then random inputs.

    1. Look up the evidence. 2. From the middle input, try every edge of each parameter that the
    evidence names. 3. Do the same for all other fields. 4. Continue with random inputs, seed 0.
    """
    fields = view.space.fields()
    middle = {name: pick(domain, 0.5) for name, domain in fields.items()}
    words = set(re.findall(r"\w+", " ".join(map(str, (view.look_up() or {}).values()))))
    named = [name for name in fields if name.startswith(PREFIX) and name.removeprefix(PREFIX) in words]
    yield assemble(middle)
    for name in (*named, *(name for name in fields if name not in named)):
        for value in edges(fields[name]):
            if value != middle[name]:
                yield assemble({**middle, name: value})
    yield from random_inputs(view, 0)


def strategy(domain: Domain) -> Any:
    from hypothesis import strategies

    if isinstance(domain, Choice):
        return strategies.sampled_from(domain.values)
    return (strategies.integers if isinstance(domain, Whole) else strategies.floats)(domain.low, domain.high)


class Different(Exception):
    """Tells the property-based tool that the property 'both calls agree' failed."""


def property_based(view: View, session: Session, seed: int) -> None:
    """Search with Hypothesis, an optional tool. The property is that both calls agree.

    There is no shrinking, because the search ends at the first difference. The tool repeats a
    failing input once to confirm it. The known answer is given then, without another verifier run.
    """
    import hypothesis
    from hypothesis.configuration import set_hypothesis_home_dir

    space: Space = view.space

    def agrees(flat: dict[str, Any]) -> None:
        given = assemble(flat)
        if not session.over:
            session.run(given)
        if session.found and session.log[-1][0] == given:
            raise Different

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        # Nothing is written into the repository, and no earlier search is remembered.
        set_hypothesis_home_dir(folder)
        settings = hypothesis.settings(
            max_examples=session.budget.runs, database=None, deadline=None, phases=(hypothesis.Phase.generate,),
            suppress_health_check=list(hypothesis.HealthCheck), report_multiple_bugs=False)
        inputs = hypothesis.strategies.fixed_dictionaries(
            {name: strategy(domain) for name, domain in space.fields().items()})
        try:
            hypothesis.seed(seed)(settings(hypothesis.given(inputs)(agrees)))()
        except Different:
            pass


LISTS: dict[str, Callable[..., Inputs]] = {
    "fixed-inputs": fixed_inputs, "random-inputs": random_inputs, "fixed-tool-order": fixed_tool_order}


def search(method: str, view: View, session: Session, seed: int | None = None) -> Outcome:
    if method not in METHODS or (method in SEEDED) != (seed is not None):
        raise ValueError("Unknown search method, or a seed that it does not use.")
    if method == "property-based":
        property_based(view, session, seed)
    else:
        for given in LISTS[method](view, seed):
            session.run(given)
            if session.over:
                break
    return session.outcome()
