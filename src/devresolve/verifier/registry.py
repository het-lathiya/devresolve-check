"""The fixed list of fixtures and the typed inputs each one accepts.

Nothing outside this file can add a fixture. A request holds a fixture id, values and seeds, and
never code, a path or an import name. The parent checks a request before it starts a process, and
the worker checks it again.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MAX_SEEDS = 200
# A change in any of these files can change a result, so all of them are part of a run's code hash.
SHARED_SOURCES = ("values.py", "rules.py", "worker.py", "fixtures/support.py")


class Refused(ValueError):
    """The request is not one of the prewritten comparisons."""


@dataclass(frozen=True)
class Choice:
    values: tuple[bool | int | float | str | None, ...]

    def accepts(self, value: Any) -> bool:
        # Compare types too, because True == 1 and 1 == 1.0 in Python.
        return any(type(value) is type(item) and value == item for item in self.values)


@dataclass(frozen=True)
class Whole:
    low: int
    high: int

    def accepts(self, value: Any) -> bool:
        return type(value) is int and self.low <= value <= self.high


@dataclass(frozen=True)
class Real:
    low: float
    high: float

    def accepts(self, value: Any) -> bool:
        return type(value) is float and self.low <= value <= self.high


@dataclass(frozen=True)
class Fixture:
    module: str
    function: str
    inputs: dict[str, Choice | Whole | Real]
    required: tuple[str, ...] = ()
    seeded: bool = False


FLAG = Choice((True, False))
REGRESSION_DATA = Choice(("one_output", "two_outputs", "above_minus_one"))
METRICS = Choice(("euclidean", "manhattan", "cosine", "precomputed", None))

FIXTURES: dict[str, Fixture] = {
    "squared-error-metric": Fixture("renames", "squared_error_metric", {
        "call": Choice(("mean_squared_error", "root_mean_squared_error", "sqrt_of_mean_squared_error",
                        "mean_squared_log_error", "root_mean_squared_log_error",
                        "sqrt_of_mean_squared_log_error")),
        "data": REGRESSION_DATA,
        "squared": FLAG,
        "multioutput": Choice(("uniform_average", "raw_values")),
        "weighted": FLAG,
    }, required=("call", "data")),
    "one-hot-encoder": Fixture("renames", "one_hot_encoder", {
        "sparse": FLAG,
        "sparse_output": FLAG,
        "handle_unknown": Choice(("error", "ignore")),
    }),
    "agglomerative": Fixture("renames", "agglomerative", {
        "estimator": Choice(("AgglomerativeClustering", "FeatureAgglomeration")),
        "affinity": METRICS,
        "metric": METRICS,
        "linkage": Choice(("ward", "average", "complete", "single")),
        "n_clusters": Whole(2, 10),
    }, required=("estimator",)),
    "kmeans": Fixture("kmeans", "kmeans", {
        "estimator": Choice(("KMeans", "MiniBatchKMeans")),
        "data": Choice(("separated", "crowded", "stretched", "uniform")),
        "n_init": Choice(("auto", 1, 3, 10)),
        "init": Choice(("k-means++", "random", "first_rows")),
    }, required=("estimator", "data"), seeded=True),
    "kmeans-blobs": Fixture("blobs", "kmeans_blobs", {
        "call": Choice(("KMeans", "k_means")),
        "n_init": Choice(("auto", 1, 10)),
        "init": Choice(("k-means++", "random")),
    }, required=("call",), seeded=True),
    "adaboost-classifier": Fixture("estimators", "adaboost_classifier", {
        "algorithm": Choice(("SAMME", "SAMME.R")),
        "data": Choice(("two_classes", "three_classes")),
    }, required=("data",), seeded=True),
    "linear-svm": Fixture("estimators", "linear_svm", {
        "estimator": Choice(("LinearSVC", "LinearSVR")),
        "data": Choice(("tall", "tall_unscaled", "wide")),
        "dual": Choice((True, False, "auto")),
        "loss": Choice(("hinge", "squared_hinge", "epsilon_insensitive", "squared_epsilon_insensitive")),
    }, required=("estimator", "data"), seeded=True),
    "sgd": Fixture("estimators", "sgd", {
        "estimator": Choice(("SGDOneClassSVM", "SGDClassifier", "SGDRegressor")),
        "tol": Choice((None, 1e-3)),
        "max_iter": Whole(1, 1000),
        "eta0": Choice((0, 0.0, 0.01)),
        "learning_rate": Choice(("optimal", "constant", "invscaling")),
        "average": Choice((0, 0.0, False, True)),
    }, required=("estimator",), seeded=True),
    "robust-covariance": Fixture("estimators", "robust_covariance", {
        "estimator": Choice(("MinCovDet", "EllipticEnvelope")),
        "data": Choice(("clean", "contaminated")),
    }, required=("estimator", "data"), seeded=True),
    "mds": Fixture("estimators", "mds", {
        "metric": Choice((True, False, "euclidean", "precomputed")),
        "metric_mds": FLAG,
        "dissimilarity": Choice(("euclidean", "precomputed")),
        "n_init": Whole(1, 8),
        "init": Choice(("random", "classical_mds")),
        "eps": Choice((1e-3, 1e-6)),
        "normalized_stress": Choice((True, False, "auto")),
    }, seeded=True),
    "kinds-of-data": Fixture("shipped", "kinds_of_data", {
        "estimator": Choice(("SGDClassifier", "SGDRegressor", "KMeans", "MiniBatchKMeans", "k_means", "LinearSVC",
                             "LinearSVR")),
        "data": Choice(("digits", "wine_scaled", "iris_scaled", "breast_cancer", "breast_cancer_scaled", "separable",
                        "overlapping", "diabetes", "diabetes_scaled", "exact_line", "curved")),
        "tol": Choice((None, 1e-3)),
        "max_iter": Whole(1, 1000),
        "init": Choice(("random",)),
        "loss": Choice(("hinge",)),
    }, required=("estimator", "data"), seeded=True),
    "noisy-line": Fixture("noisy", "noisy_line", {
        "tol": Choice((None, 1e-3)),
        "max_iter": Whole(1, 1000),
    }, seeded=True),
    "noisy-line-one-state": Fixture("noisy", "noisy_line_one_state", {
        "random_state": Whole(0, 59),
        "tol": Choice((None, 1e-3)),
        "max_iter": Whole(1, 1000),
    }, required=("random_state",)),
    "sgd-schedules": Fixture("gradient", "sgd_schedules", {
        "estimator": Choice(("SGDOneClassSVM", "SGDClassifier")),
        "data": Choice(("noisy", "clear")),
        "tol": Choice((None, 1e-4)),
        "max_iter": Whole(1, 1000),
        "eta0": Choice((0.01,)),
        "learning_rate": Choice(("invscaling", "adaptive")),
    }, required=("estimator", "data"), seeded=True),
    # The fixtures below test the verifier itself and never support a catalog entry.
    "selftest-values": Fixture("selftest", "values", {"shift": Real(-1.0, 1.0), "container": Choice(("dense", "sparse"))}),
    "selftest-labels": Fixture("selftest", "labels", {"swap": FLAG, "move_one": FLAG}),
    "selftest-signs": Fixture("selftest", "signs", {"flip": FLAG, "flip_one_side": FLAG}),
    "selftest-outcomes": Fixture("selftest", "outcomes", {
        "outcome": Choice(("value", "type_error", "value_error", "future_warning"))}, required=("outcome",)),
    "selftest-seeds": Fixture("selftest", "seeds", {"shift": Real(-1.0, 1.0), "stream": Whole(0, 9)}, seeded=True),
    "selftest-failures": Fixture("selftest", "failures", {
        "failure": Choice(("sleep", "exit", "fault", "large"))}, required=("failure",)),
}


def check_request(fixture: Any, inputs: Any, seeds: Any) -> Fixture:
    """Return the registered fixture, or refuse without naming the value that was sent."""
    if not isinstance(fixture, str) or fixture not in FIXTURES:
        raise Refused("Unknown fixture.")
    known = FIXTURES[fixture]
    if not isinstance(inputs, dict) or any(name not in known.inputs for name in inputs):
        raise Refused(f"Fixture {fixture} does not have one of the given inputs.")
    for name in known.required:
        if name not in inputs:
            raise Refused(f"Fixture {fixture} needs the input {name}.")
    for name, value in inputs.items():
        if not known.inputs[name].accepts(value):
            raise Refused(f"Fixture {fixture} does not accept this value for {name}.")
    if not isinstance(seeds, (list, tuple)) or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise Refused("Seeds must be whole numbers from 0 to 4294967295.")
    if len(seeds) > MAX_SEEDS or len(set(seeds)) != len(seeds):
        raise Refused(f"Seeds must be different, and at most {MAX_SEEDS}.")
    if bool(seeds) != known.seeded:
        raise Refused(f"Fixture {fixture} {'needs' if known.seeded else 'does not use'} seeds.")
    return known


def code_hash(fixture: str) -> str:
    """Hash the code behind a result. CRLF and LF checkouts of the same commit give the same hash."""
    known = FIXTURES[fixture]
    parts = {"fixture": repr(known)}
    for name in (*SHARED_SOURCES, f"fixtures/{known.module}.py"):
        # The runs were saved when the package had its first name, so the hash is taken with that name.
        text = (HERE / name).read_bytes().replace(b"\r\n", b"\n").replace(b"devresolve.", b"backend" b".local.")
        parts[name] = sha256(text).hexdigest()
    return sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()
