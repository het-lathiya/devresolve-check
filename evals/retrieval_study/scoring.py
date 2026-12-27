"""Measures for one ranking, a paired comparison of two systems, and the rule for the choice."""

from __future__ import annotations

from collections.abc import Sequence
import math
import random
from typing import Any

from .queries import Query
from .rank import TOP

RESAMPLES = 10_000
SEED = 20_240
CONFIDENCE = 0.90
MARGIN = 0.05
# From simple to complex. The choice takes the first one that is not clearly worse than the best.
SIMPLICITY = ("bm25", "dense", "fusion", "rerank")


def measure(query: Query, ranking: Sequence[str], allowed: set[str]) -> dict[str, Any]:
    """A group of needed passages is found when any one of its equal members is."""
    first = [min((ranking.index(item) + 1 for item in group if item in ranking), default=None)
             for group in query.needed]
    ranks = [rank for rank in first if rank is not None]
    top = list(ranking[:TOP])
    return {"complete": all(rank is not None and rank <= TOP for rank in first),
            "reciprocal_rank": 1 / min(ranks) if ranks else 0.0, "ranks": first, "top": top,
            "wrong_version": sum(item not in allowed for item in top)}


def interval(rows: Sequence[tuple[str, float]]) -> tuple[float, float]:
    """Resample whole families, because the queries of one family are related. The seed is fixed."""
    families: dict[str, list[float]] = {}
    for family, value in rows:
        families.setdefault(family, []).append(value)
    groups = [families[name] for name in sorted(families)]
    source, means = random.Random(SEED), []
    for _ in range(RESAMPLES):
        drawn = [groups[source.randrange(len(groups))] for _ in groups]
        means.append(sum(map(sum, drawn)) / sum(map(len, drawn)))
    means.sort()
    tail = (1 - CONFIDENCE) / 2
    return means[math.floor(tail * RESAMPLES)], means[math.ceil((1 - tail) * RESAMPLES) - 1]


def gap(queries: Sequence[Query], better: dict[str, dict], other: dict[str, dict]) -> dict[str, float]:
    """The share of complete queries of one system minus that of another, on the same queries."""
    rows = [(query.family, float(better[query.id]["complete"]) - float(other[query.id]["complete"]))
            for query in queries]
    low, high = interval(rows)
    return {"gap": sum(value for _, value in rows) / len(rows), "low": low, "high": high}


def choose(queries: Sequence[Query], results: dict[str, dict[str, dict]]) -> dict[str, Any]:
    """Clearly worse means both: more than the margin behind the best, and an interval that lies above zero."""
    def strength(name: str) -> tuple[int, float, int]:
        rows = results[name].values()
        return (sum(row["complete"] for row in rows), sum(row["reciprocal_rank"] for row in rows),
                -SIMPLICITY.index(name))

    best = max(SIMPLICITY, key=strength)
    gaps = {name: gap(queries, results[best], results[name]) for name in SIMPLICITY}
    worse = {name: item["gap"] > MARGIN and item["low"] > 0 for name, item in gaps.items()}
    return {"best": best, "choice": next(name for name in SIMPLICITY if not worse[name]),
            "gaps": gaps, "clearly_worse": worse}


def compared(queries: Sequence[Query], base: dict[str, dict], other: dict[str, dict]) -> dict[str, list[str]]:
    """Which queries got better or worse: first by completeness, then by the rank of the first needed passage."""
    def value(row: dict) -> tuple[bool, float]:
        return row["complete"], row["reciprocal_rank"]
    return {"better": [query.id for query in queries if value(other[query.id]) > value(base[query.id])],
            "worse": [query.id for query in queries if value(other[query.id]) < value(base[query.id])]}
