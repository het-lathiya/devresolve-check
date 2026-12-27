"""Calls whose keyword was renamed or removed. All results here are deterministic."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn import cluster, metrics
from sklearn.preprocessing import OneHotEncoder

from devresolve.verifier.fixtures.support import attempt, fingerprint, observe


def regression_data(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name == "above_minus_one":
        # Between -1 and 0 the logarithm of 1 + y exists, but the prior version refuses the values.
        return np.array([-0.5, 0.25, 1.0, 3.0]), np.array([-0.25, 0.5, 1.5, 2.0])
    generator = np.random.RandomState(11)
    shape = (40,) if name == "one_output" else (40, 2)
    truth = generator.uniform(0.5, 20.0, size=shape)
    # The second output has a larger error, so a mean of roots differs from a root of the mean.
    scale = 1.0 if name == "one_output" else np.array([0.5, 5.0])
    return truth, np.abs(truth + generator.normal(size=shape) * scale)


def squared_error_metric(call: str, data: str, weighted: bool = False, **options: Any) -> dict[str, Any]:
    """The call names the metric. The sqrt_of_ calls are hand-written replacements for a root metric."""
    truth, predicted = regression_data(data)
    if weighted:
        options["sample_weight"] = np.linspace(0.5, 2.0, len(truth))

    def run() -> dict[str, Any]:
        # Looked up inside the attempt, so a version without the function gives a recorded error.
        value = getattr(metrics, call.removeprefix("sqrt_of_"))(truth, predicted, **options)
        return {"value": observe(np.sqrt(value) if call.startswith("sqrt_of_") else value)}

    return {**attempt(run), "data": fingerprint(truth, predicted)}


def one_hot_encoder(**options: Any) -> dict[str, Any]:
    rows = np.array([["red", "small"], ["blue", "large"], ["green", "small"], ["red", "medium"]], dtype=object)

    def run() -> dict[str, Any]:
        encoder = OneHotEncoder(**options)
        encoded = encoder.fit_transform(rows)
        names = encoder.get_feature_names_out(["colour", "size"])
        return {"encoded": observe(encoded), "columns": observe(names)}

    return {**attempt(run), "data": fingerprint(rows)}


def agglomerative(estimator: str, **options: Any) -> dict[str, Any]:
    generator = np.random.RandomState(5)
    # Continuous values avoid equal distances, and features of unequal scale separate the metrics.
    rows = generator.normal(size=(40, 3)) * np.array([1.0, 2.5, 4.0]) + 1.0
    if "precomputed" in (options.get("affinity"), options.get("metric")):
        rows = np.abs(rows[:, None, :] - rows[None, :, :]).sum(axis=2)
    # FeatureAgglomeration clusters columns, so it receives the same table on its side.
    table = rows.T if estimator == "FeatureAgglomeration" else rows

    def run() -> dict[str, Any]:
        model = getattr(cluster, estimator)(compute_distances=True, **options).fit(table)
        return {"labels": observe(model.labels_, align="grouping"), "distances": observe(model.distances_),
                "merges": observe(model.children_)}

    return {**attempt(run), "data": fingerprint(table)}
