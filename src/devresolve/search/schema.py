"""The one typed input that every search method proposes. Standard library only: the workers import it.

An input holds values and nothing else: a table described by its size, value range, distribution,
dtype and data seed, and the values of declared parameters. The worker builds the table from them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from devresolve.verifier.registry import Choice, Real, Refused, Whole

Domain = Choice | Whole | Real
DISTRIBUTIONS = ("uniform", "normal", "groups", "spikes", "constant", "repeated", "unequal")
TABLE = ("rows", "columns", "outputs", "classes", "noise", "low", "width", "distribution", "dtype", "data_seed")
PREFIX = "parameters."


@dataclass(frozen=True)
class Space:
    """What one pair allows. A field that a pair does not use has one allowed value."""

    rows: Whole = Whole(8, 60)
    columns: Whole = Whole(1, 6)
    # The number of target columns, and the number of classes or categories.
    outputs: Whole = Whole(1, 1)
    classes: Whole = Whole(1, 1)
    # Noise added to a target that is otherwise an exact function of the features.
    noise: Real = Real(0.0, 0.0)
    # All values lie between low and low + width.
    low: Real = Real(-100.0, 100.0)
    width: Real = Real(0.1, 1000.0)
    distribution: Choice = Choice(DISTRIBUTIONS)
    dtype: Choice = Choice(("float64", "int64"))
    data_seed: Whole = Whole(0, 9999)
    parameters: dict[str, Domain] = field(default_factory=dict)

    def fields(self) -> dict[str, Domain]:
        return {**{name: getattr(self, name) for name in TABLE},
                **{PREFIX + name: domain for name, domain in self.parameters.items()}}


def assemble(flat: dict[str, Any]) -> dict[str, Any]:
    """Turn flat field values into an input."""
    return {**{name: value for name, value in flat.items() if not name.startswith(PREFIX)},
            "parameters": {name.removeprefix(PREFIX): value for name, value in flat.items() if name.startswith(PREFIX)}}


def check_input(space: Space, value: Any) -> dict[str, Any]:
    """Refuse everything that is not a complete input of this space. The message never repeats a value."""
    if not isinstance(value, dict) or set(value) != {*TABLE, "parameters"}:
        raise Refused("An input has exactly the fields of the schema.")
    parameters = value["parameters"]
    if not isinstance(parameters, dict) or set(parameters) != set(space.parameters):
        raise Refused("An input states exactly the declared parameters.")
    for name, domain in space.fields().items():
        given = parameters[name.removeprefix(PREFIX)] if name.startswith(PREFIX) else value[name]
        if not domain.accepts(given):
            raise Refused(f"The value for {name} is not allowed.")
    return value


def pick(domain: Domain, fraction: float) -> Any:
    """The value at a place between 0, the first or lowest one, and 1, the last or highest one."""
    if isinstance(domain, Real):
        return min(domain.high, domain.low + fraction * (domain.high - domain.low))
    count = len(domain.values) if isinstance(domain, Choice) else domain.high - domain.low + 1
    index = min(count - 1, int(fraction * count))
    return domain.values[index] if isinstance(domain, Choice) else domain.low + index


def edges(domain: Domain) -> list[Any]:
    """Every listed value, or both ends of a range."""
    if isinstance(domain, Choice):
        return list(domain.values)
    return [domain.low] if domain.low == domain.high else [domain.low, domain.high]


def describe(space: Space) -> dict[str, Any]:
    """The schema as plain data. Every method and the freeze file use this form."""
    return {name: list(domain.values) if isinstance(domain, Choice) else
            {"type": "whole" if isinstance(domain, Whole) else "real", "low": domain.low, "high": domain.high}
            for name, domain in space.fields().items()}
