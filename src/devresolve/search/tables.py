"""Build the tables of an input. The same input gives the same bytes in both environments."""

from __future__ import annotations

from typing import Any

import numpy as np


def generator(given: dict[str, Any], stream: int) -> np.random.RandomState:
    """Each table of an input has its own stream, so its values do not depend on another table's size."""
    return np.random.RandomState([given["data_seed"], stream])


def units(given: dict[str, Any], stream: int, columns: int) -> np.ndarray:
    """Values from 0 to 1 with the wanted pattern."""
    source, shape = generator(given, stream), (given["rows"], columns)
    pattern = given["distribution"]
    if pattern == "normal":
        return np.clip(0.5 + source.normal(size=shape) / 6, 0, 1)
    if pattern == "groups":
        centres = source.uniform(size=(3, columns))
        return np.clip(centres[np.arange(shape[0]) % 3] + 0.02 * source.normal(size=shape), 0, 1)
    if pattern == "repeated":
        return source.uniform(size=(4, columns))[source.randint(4, size=shape[0])]
    made = source.uniform(size=shape)
    if pattern == "spikes":
        # Most values equal the lowest one, which gives ties and rare other values.
        made[source.uniform(size=shape) < 0.7] = 0
    elif pattern == "constant":
        made[:, 0] = 0.5
    elif pattern == "unequal":
        made *= 10.0 ** -np.arange(columns)
    return made


def table(given: dict[str, Any], stream: int, columns: int) -> np.ndarray:
    made = given["low"] + given["width"] * units(given, stream, columns)
    return (np.rint(made) if given["dtype"] == "int64" else made).astype(given["dtype"])


def features(given: dict[str, Any]) -> tuple[np.ndarray, ...]:
    return (table(given, 0, given["columns"]),)


def outputs(given: dict[str, Any]) -> tuple[np.ndarray, ...]:
    """The wanted and the predicted values. One output is a flat array, as callers write it."""
    made = [table(given, stream, given["outputs"]) for stream in (1, 2)]
    return tuple(item[:, 0] if given["outputs"] == 1 else item for item in made)


def halves(given: dict[str, Any]) -> tuple[np.ndarray, ...]:
    """Category codes. A category of the second half can be missing from the first one."""
    count = given["classes"]
    codes = np.minimum(count - 1, np.floor(units(given, 0, given["columns"]) * count)).astype(given["dtype"])
    middle = given["rows"] // 2
    return codes[:middle], codes[middle:]


def signal(given: dict[str, Any], rows: np.ndarray, scaled: bool) -> np.ndarray:
    source = generator(given, 3)
    weights = source.normal(size=rows.shape[1])
    if scaled:
        spread = rows.std(axis=0)
        rows = (rows - rows.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    return rows @ weights + given["noise"] * source.normal(size=len(rows))


def labelled(given: dict[str, Any]) -> tuple[np.ndarray, ...]:
    """Classes of nearly equal size, by the rank of a linear score, so that every class is present."""
    (rows,) = features(given)
    ranks = np.argsort(np.argsort(signal(given, rows, True), kind="stable"), kind="stable")
    return rows, ranks * given["classes"] // len(rows)


def regression(given: dict[str, Any]) -> tuple[np.ndarray, ...]:
    (rows,) = features(given)
    return rows, signal(given, rows, False) + 1.0
