"""Scores for one set of predictions. Plain Python, so they can be checked by hand."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

BINS = 10


@dataclass(frozen=True)
class Prediction:
    label: str
    # The probability of every class, or None for a system that gives no probability.
    chances: Mapping[str, float] | None = None


def f1(truth: Sequence[str], found: Sequence[str], name: str) -> float:
    hits = sum(one == two == name for one, two in zip(truth, found))
    total = truth.count(name) + found.count(name)
    return 2 * hits / total if total else 0.0


def macro_f1(truth: Sequence[str], found: Sequence[str]) -> float:
    """The mean over the classes that occur in the truth. A rare class counts as much as a frequent one."""
    truth, found = list(truth), list(found)
    names = sorted(set(truth))
    return sum(f1(truth, found, name) for name in names) / len(names)


def brier(truth: str, chances: Mapping[str, float]) -> float:
    """Squared distance to the right answer over all classes: 0 is best and 2 is worst."""
    return sum((chance - (name == truth)) ** 2 for name, chance in chances.items()) + (truth not in chances)


def calibration_error(truth: Sequence[str], found: Sequence[Prediction], bins: int = BINS) -> float:
    """Expected calibration error: the gap between stated and real accuracy, in bins of equal width.

    The confidence is the probability given to the predicted class. A bin counts by the number of its cases.
    """
    cells: dict[int, list[tuple[float, bool]]] = {}
    for right, item in zip(truth, found):
        confidence = item.chances[item.label]
        cells.setdefault(min(int(confidence * bins), bins - 1), []).append((confidence, item.label == right))
    return sum(abs(sum(confidence - correct for confidence, correct in cell)) for cell in cells.values()) / len(truth)


def score(truth: Sequence[str], found: Sequence[Prediction]) -> dict[str, Any]:
    if not truth or len(truth) != len(found):
        raise ValueError("Every case needs one prediction.")
    labels = [item.label for item in found]
    support = Counter(truth)
    stated = all(item.chances is not None for item in found)
    if stated and any(not math.isclose(sum(item.chances.values()), 1, abs_tol=1e-6) for item in found):
        raise ValueError("The probabilities of a case do not add up to 1.")
    return {
        "cases": len(truth), "correct": sum(one == two for one, two in zip(truth, labels)),
            "macro_f1": macro_f1(truth, labels),
        "recall": {name: {"found": sum(one == two == name for one, two in zip(truth, labels)), "of": support[name]}
                   for name in sorted(support)},
        "calibration_error": calibration_error(truth, found) if stated else None,
        "brier": sum(brier(right, item.chances) for right, item in zip(truth, found)) / len(truth) if stated else None}
