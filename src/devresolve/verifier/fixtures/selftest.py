"""Planted results that test the comparison and the runner. None of them calls scikit-learn."""

from __future__ import annotations

import os
import time
from typing import Any
import warnings

import numpy as np
from scipy import sparse

from devresolve.verifier.fixtures.support import attempt, attempt_seeds, observe


def values(shift: float = 0.0, container: str = "dense") -> dict[str, Any]:
    table = np.array([[1.0, 0.0, np.nan], [np.inf, -np.inf, 2.5]])
    table[0, 0] += shift
    return attempt(lambda: {"table": observe(sparse.csr_matrix(table) if container == "sparse" else table)})


def labels(swap: bool = False, move_one: bool = False) -> dict[str, Any]:
    groups = np.array([0, 0, 1, 1, 2, 2])
    if swap:
        groups = np.array([2, 0, 1])[groups]
    if move_one:
        groups[0] = groups[2]
    return attempt(lambda: {"labels": observe(groups, align="grouping")})


def signs(flip: bool = False, flip_one_side: bool = False) -> dict[str, Any]:
    components = np.array([[0.6, 0.8], [0.8, -0.6]])
    scores = np.array([[1.0, 2.0], [-3.0, 0.5], [2.0, -2.5]])
    if flip:
        components[1] *= -1
        scores[:, 1] *= -1
    if flip_one_side:
        components[0] *= -1
    return attempt(lambda: {"components": observe(components, align="sign-rows", link="axis"),
                            "scores": observe(scores, align="sign-columns", link="axis")})


def outcomes(outcome: str) -> dict[str, Any]:
    def run() -> dict[str, Any]:
        if outcome == "type_error":
            raise TypeError("A planted type error.")
        if outcome == "value_error":
            raise ValueError("A planted value error.")
        if outcome == "future_warning":
            warnings.warn("A planted deprecation.", FutureWarning)
        return {"value": observe(1.0)}
    return attempt(run)


def seeds(seeds: list[int], shift: float = 0.0, stream: int = 0) -> dict[str, Any]:
    """Equal streams give paired numbers. Different streams give independent ones."""
    return attempt_seeds(seeds, lambda seed: {
        "score": np.random.RandomState([seed, stream]).normal() + shift})


def failures(failure: str) -> dict[str, Any]:
    if failure == "sleep":
        time.sleep(120)
    if failure == "exit":
        os._exit(7)
    if failure == "fault":
        raise KeyError("A planted fault outside the tested call.")
    return attempt(lambda: {f"part_{index}": observe(np.arange(1500) / 7) for index in range(4)})
