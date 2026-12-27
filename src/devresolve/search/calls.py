"""The prewritten calls behind every pair. No other code can run in a worker.

Each pair names how its data is made, its old call and its new call. A side runs only its own call.
"""

from __future__ import annotations

from collections.abc import Callable
import os
import time
from typing import Any

import numpy as np
from sklearn import cluster, covariance, linear_model, metrics, svm
from sklearn.ensemble import AdaBoostClassifier
from sklearn.manifold import MDS
from sklearn.preprocessing import OneHotEncoder

from devresolve.search import tables
from devresolve.verifier.fixtures.support import attempt, fingerprint, observe

Observations = dict[str, dict[str, Any]]


def metric(name: str, by_hand: bool = False, **fixed: Any) -> Callable[..., Observations]:
    def run(data: tuple, weighted: bool, **given: Any) -> Observations:
        weights = np.linspace(0.5, 2.0, len(data[0])) if weighted else None
        # Looked up here, so that a version without the function gives a recorded error.
        value = getattr(metrics, name)(*data, sample_weight=weights, **fixed, **given)
        return {"value": observe(np.sqrt(value) if by_hand else value)}
    return run


def one_hot(name: str, **fixed: Any) -> Callable[..., Observations]:
    def run(data: tuple, sparse: bool = False, **given: Any) -> Observations:
        encoder = OneHotEncoder(**{name: sparse}, **fixed, **given).fit(data[0])
        return {"encoded": observe(encoder.transform(data[1])), "columns": observe(encoder.get_feature_names_out())}
    return run


def merged(estimator: str, distances: bool, rename: str | None = None, **fixed: Any) -> Callable[..., Observations]:
    """rename says which keyword receives the metric of the input."""
    def run(data: tuple, metric: str | None = None, **given: Any) -> Observations:
        named = {rename: metric} if rename else {}
        model = getattr(cluster, estimator)(compute_distances=distances, **fixed, **named, **given).fit(data[0])
        result = {"labels": observe(model.labels_, align="grouping")}
        return {**result, "distances": observe(model.distances_)} if distances else result
    return run


def inertia(estimator: str, **fixed: Any) -> Callable[..., Observations]:
    return lambda data, **given: {
        "inertia": observe(getattr(cluster, estimator)(**fixed, **given).fit(data[0]).inertia_)}


def linear_svm(estimator: str, **fixed: Any) -> Callable[..., Observations]:
    """Both solvers minimise the same objective, so its value shows whether they reached the same answer."""
    def run(data: tuple, **given: Any) -> Observations:
        rows, wanted = data
        model = getattr(svm, estimator)(**fixed, **given).fit(rows, wanted)
        weights, offset = np.ravel(model.coef_), np.ravel(model.intercept_)[0]
        output = rows @ weights + offset
        missed = np.maximum(0, 1 - (2 * wanted - 1) * output) if estimator == "LinearSVC" else np.abs(wanted - output)
        missed = missed ** 2 if given.get("loss") == "squared_hinge" else missed
        return {"objective": observe(0.5 * (weights @ weights + offset ** 2) + missed.sum())}
    return run


def descent(estimator: str, **fixed: Any) -> Callable[..., Observations]:
    def run(data: tuple, **given: Any) -> Observations:
        model = getattr(linear_model, estimator)(**fixed, **given).fit(*data)
        offset = model.offset_ if estimator == "SGDOneClassSVM" else model.intercept_
        return {"weights": observe(model.coef_), "offset": observe(offset), "epochs": observe(model.n_iter_)}
    return run


def flags(data: tuple, **given: Any) -> Observations:
    return {"flags": observe(covariance.EllipticEnvelope(**given).fit(data[0]).predict(data[0]))}


def boosting(probabilities: bool, **fixed: Any) -> Callable[..., Observations]:
    def run(data: tuple, **given: Any) -> Observations:
        model = AdaBoostClassifier(n_estimators=10, **fixed, **given).fit(*data)
        result = {"predicted": observe(model.predict(data[0]))}
        return {**result, "probabilities": observe(model.predict_proba(data[0]))} if probabilities else result
    return run


def scaling(**fixed: Any) -> Callable[..., Observations]:
    return lambda data, **given: {"stress": observe(
        MDS(n_init=1, eps=1e-3, normalized_stress=False, **fixed, **given).fit(data[0]).stress_)}


def failing(data: tuple, failure: str) -> Observations:
    if failure == "sleep":
        time.sleep(3600)
    if failure == "exit":
        os._exit(5)
    if failure == "fault":
        raise MemoryError
    return total(data)


def total(data: tuple) -> Observations:
    return {"value": observe(data[0].sum())}


EPOCHS = {"tol": None, "max_iter": 20}
ROOT_ERROR = metric("mean_squared_error", squared=False)
ROOT_LOG_ERROR = metric("mean_squared_log_error", squared=False), metric("root_mean_squared_log_error")
MANHATTAN = {"affinity": "manhattan"}
KMEANS, BATCHES = inertia("KMeans"), inertia("MiniBatchKMeans", init="random")
SVC, SVR = linear_svm("LinearSVC"), linear_svm("LinearSVR")
AVERAGED, STOPPED = descent("SGDClassifier", **EPOCHS), descent("SGDRegressor")
FIXED = descent("SGDRegressor", tol=None)
BOOSTED = boosting(False)

# Name: how the data is made, the old call, the new call.
CALLS: dict[str, tuple[Callable, Callable, Callable]] = {
    "mse-root-by-hand": (tables.outputs, ROOT_ERROR, metric("mean_squared_error", by_hand=True)),
    "mse-root-function": (tables.outputs, ROOT_ERROR, metric("root_mean_squared_error")),
    "msle-root-from-minus-five": (tables.outputs, *ROOT_LOG_ERROR),
    "msle-root-from-zero": (tables.outputs, *ROOT_LOG_ERROR),
    "mse-squared-true-dropped": (tables.outputs, metric("mean_squared_error", squared=True),
                                 metric("mean_squared_error")),
    "one-hot-unknown-ignored": (tables.halves, one_hot("sparse"), one_hot("sparse_output", handle_unknown="ignore")),
    "one-hot-sparse-renamed": (tables.halves, one_hot("sparse"), one_hot("sparse_output")),
    "agglomerative-affinity-dropped": (tables.features, merged("AgglomerativeClustering", False, **MANHATTAN),
                                       merged("AgglomerativeClustering", False)),
    "agglomerative-affinity-renamed": (tables.features, merged("AgglomerativeClustering", True, "affinity"),
                                       merged("AgglomerativeClustering", True, "metric")),
    "feature-agglomeration-affinity-dropped": (tables.features, merged("FeatureAgglomeration", False, **MANHATTAN),
                                               merged("FeatureAgglomeration", False)),
    "agglomerative-metric-none-dropped": (tables.features, merged("AgglomerativeClustering", True, "metric"),
                                          merged("AgglomerativeClustering", True)),
    "elliptic-envelope-flags": (tables.features, flags, flags),
    "kmeans-n-init-omitted": (tables.features, KMEANS, KMEANS),
    "kmeans-n-init-stated": (tables.features, KMEANS, inertia("KMeans", n_init=10)),
    "mini-batch-kmeans-random-init": (tables.features, BATCHES, BATCHES),
    "linear-svc-dual-omitted": (tables.labelled, SVC, SVC),
    "linear-svc-dual-stated": (tables.labelled, SVC, linear_svm("LinearSVC", dual=True)),
    "linear-svr-dual-omitted": (tables.regression, SVR, SVR),
    "mds-eps-stated": (tables.features, scaling(), scaling(init="random")),
    "sgd-average-number": (tables.labelled, AVERAGED, AVERAGED),
    "sgd-average-false": (tables.labelled, descent("SGDClassifier", average=0, **EPOCHS),
                          descent("SGDClassifier", average=False, **EPOCHS)),
    "sgd-one-class-eta0-dropped": (tables.features, descent("SGDOneClassSVM", eta0=0.0, **EPOCHS),
                                   descent("SGDOneClassSVM", **EPOCHS)),
    "sgd-regressor-tol-omitted": (tables.regression, STOPPED, STOPPED),
    "sgd-regressor-fixed-epochs": (tables.regression, FIXED, FIXED),
    "adaboost-algorithm-omitted": (tables.labelled, BOOSTED, BOOSTED),
    "adaboost-samme-dropped": (tables.labelled, boosting(True, algorithm="SAMME"), boosting(True)),
    "toy-sum-of-sizes": (tables.features, lambda data: {"value": observe(np.abs(data[0]).sum())},
                         lambda data: {"value": observe(abs(data[0].sum()))}),
    "toy-same-sum": (tables.features, total, total),
    "toy-failing": (tables.features, lambda data, failure: total(data), failing),
}


def run_call(name: str, side: int, given: dict[str, Any]) -> dict[str, Any]:
    """side is 0 for the old call and 1 for the new one. Data and estimator are made fresh for every input."""
    prepare, *both = CALLS[name]
    data = prepare(given)
    digest = fingerprint(*data)
    return {**attempt(lambda: both[side](data, **given["parameters"])), "data": digest}
