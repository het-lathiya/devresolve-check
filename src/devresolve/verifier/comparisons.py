"""The declared comparisons between the two versions.

Each one asks a single question. The target side repeats the prior call unedited, or holds one
proposed repair, or holds a repair that looks right and is wrong. No expected verdict is written
here, because the runs decide it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from devresolve.verifier.rules import TOLERANCES

SEEDS = tuple(range(60))
# Slow estimators use fewer seeds, still above the minimum of the rule.
FEWER_SEEDS = tuple(range(40))
# LinearSVC and LinearSVR stop at tol=1e-4, so two solvers agree to about this much when both converge.
SOLVER = {"absolute": 1e-3, "relative": 1e-3}


@dataclass(frozen=True)
class Comparison:
    name: str
    fixture: str
    prior: dict[str, Any]
    target: dict[str, Any]
    seeds: tuple[int, ...] = ()
    tolerance: dict[str, float] = field(default_factory=dict)

    @property
    def rule(self) -> str:
        return "paired-seeds" if self.seeds else "deterministic"

    @property
    def limits(self) -> dict[str, float]:
        return {**TOLERANCES[self.rule], **self.tolerance}


def three(name: str, fixture: str, common: dict, old: dict, repair: dict, wrong: dict | None = None,
          **settings: Any) -> list[Comparison]:
    """The unedited call, its repair and, where one exists, the repair that is silently wrong."""
    prior = {**common, **old}
    result = [Comparison(f"{name}-unedited", fixture, prior, prior, **settings),
              Comparison(f"{name}-repaired", fixture, prior, {**common, **repair}, **settings)]
    if wrong is not None:
        result.append(Comparison(f"{name}-keyword-dropped", fixture, prior, {**common, **wrong}, **settings))
    return result


def same(name: str, fixture: str, inputs: dict, **settings: Any) -> Comparison:
    return Comparison(name, fixture, inputs, inputs, **settings)


def error_metrics() -> list[Comparison]:
    result = []
    for short, call in (("mse", "mean_squared_error"), ("msle", "mean_squared_log_error")):
        root, fixture = f"root_{call}", "squared-error-metric"
        for data in ("one_output", "two_outputs"):
            name, common = f"{short}-{data.replace('_', '-')}", {"data": data}
            result += three(f"{name}-squared-false", fixture, common, {"call": call, "squared": False},
                            {"call": root}, {"call": call})
            result.append(Comparison(f"{name}-squared-false-manual-root", fixture,
                                     {**common, "call": call, "squared": False}, {**common, "call": f"sqrt_of_{call}"}))
            result += three(f"{name}-squared-true", fixture, common, {"call": call, "squared": True}, {"call": call})
            result.append(same(f"{name}-default", fixture, {**common, "call": call}))
        raw = {"data": "two_outputs", "multioutput": "raw_values", "weighted": True}
        result += three(f"{short}-raw-weighted-squared-false", fixture, raw, {"call": call, "squared": False}, {"call": root})
        result.append(same(f"{short}-new-root-function", fixture, {"data": "one_output", "call": root}))
    result.append(same("msle-between-minus-one-and-zero", "squared-error-metric",
                       {"data": "above_minus_one", "call": "mean_squared_log_error"}))
    return result


def encoder() -> list[Comparison]:
    fixture = "one-hot-encoder"
    return [*three("one-hot-sparse-false", fixture, {}, {"sparse": False}, {"sparse_output": False}, {}),
            *three("one-hot-sparse-true", fixture, {}, {"sparse": True}, {"sparse_output": True}),
            Comparison("one-hot-sparse-true-keyword-dropped", fixture, {"sparse": True}, {}),
            same("one-hot-sparse-output-false", fixture, {"sparse_output": False}),
            same("one-hot-default", fixture, {})]


def clustering() -> list[Comparison]:
    fixture, result = "agglomerative", []
    for estimator, short in (("AgglomerativeClustering", "agglomerative"), ("FeatureAgglomeration", "feature-agglomeration")):
        count = {"estimator": estimator, "n_clusters": 4 if short == "agglomerative" else 2}
        result += three(f"{short}-affinity-manhattan-average", fixture, {**count, "linkage": "average"},
                        {"affinity": "manhattan"}, {"metric": "manhattan"}, {})
        result.append(same(f"{short}-metric-none", fixture, {**count, "metric": None}))
        result.append(Comparison(f"{short}-metric-none-dropped", fixture, {**count, "metric": None}, count))
        result.append(same(f"{short}-default", fixture, count))
    count = {"estimator": "AgglomerativeClustering", "n_clusters": 4}
    result += three("agglomerative-affinity-euclidean-ward", fixture, count, {"affinity": "euclidean"},
                    {"metric": "euclidean"})
    for metric, linkage in (("manhattan", "average"), ("manhattan", "complete"), ("cosine", "average"),
                            ("euclidean", "single"), ("precomputed", "average"), ("manhattan", "ward")):
        name = f"agglomerative-metric-{metric}-{linkage}"
        result.append(same(name, fixture, {**count, "metric": metric, "linkage": linkage}))
        if metric != "manhattan":
            result.append(Comparison(f"{name}-from-affinity", fixture, {**count, "affinity": metric, "linkage": linkage},
                                     {**count, "metric": metric, "linkage": linkage}))
    # Changing the linkage to keep ward valid is a repair that alters the clusters.
    result.append(Comparison("agglomerative-manhattan-average-to-ward", fixture,
                             {**count, "affinity": "manhattan", "linkage": "average"}, {**count, "linkage": "ward"}))
    return result


def kmeans() -> list[Comparison]:
    fixture, result = "kmeans", []
    for estimator, old in (("KMeans", 10), ("MiniBatchKMeans", 3)):
        for data in ("crowded", "stretched", "uniform", "separated"):
            name, common = f"{estimator.lower()}-{data}", {"estimator": estimator, "data": data}
            result.append(same(f"{name}-default", fixture, common, seeds=SEEDS))
            result.append(Comparison(f"{name}-default-to-n-init-{old}", fixture, common, {**common, "n_init": old}, SEEDS))
            # Writing out the default init must not change what the omitted n_init does.
            stated = {**common, "init": "k-means++"}
            result.append(same(f"{name}-init-stated", fixture, stated, seeds=SEEDS))
            result.append(Comparison(f"{name}-init-stated-to-n-init-{old}", fixture, stated, {**stated, "n_init": old}, SEEDS))
        common = {"estimator": estimator, "data": "crowded"}
        for value in ("auto", old):
            result.append(same(f"{estimator.lower()}-crowded-n-init-{value}", fixture, {**common, "n_init": value}, seeds=SEEDS))
        for init in ("random", "first_rows"):
            result.append(same(f"{estimator.lower()}-crowded-init-{init.replace('_', '-')}", fixture,
                               {**common, "init": init}, seeds=SEEDS))
    for call in ("KMeans", "k_means"):
        for init in (None, "k-means++", "random"):
            common = {"call": call, **({"init": init} if init else {})}
            tag = {None: "default", "k-means++": "init-stated", "random": "init-random"}[init]
            name = f"{call.lower().replace('_', '-')}-blobs-{tag}"
            result.append(same(name, "kmeans-blobs", common, seeds=SEEDS))
            result.append(Comparison(f"{name}-to-n-init-10", "kmeans-blobs", common, {**common, "n_init": 10}, SEEDS))
    return result


def boosting() -> list[Comparison]:
    result = []
    for data in ("two_classes", "three_classes"):
        name, common = f"adaboost-{data.replace('_', '-')}", {"data": data}
        result.append(same(f"{name}-default", "adaboost-classifier", common, seeds=FEWER_SEEDS))
        result += three(f"{name}-samme", "adaboost-classifier", common, {"algorithm": "SAMME"}, {}, seeds=FEWER_SEEDS)
    result.append(same("adaboost-two-classes-samme-r", "adaboost-classifier",
                       {"data": "two_classes", "algorithm": "SAMME.R"}, seeds=FEWER_SEEDS))
    return result


def linear_models() -> list[Comparison]:
    result = []
    for estimator, losses in (("LinearSVC", (None, "squared_hinge", "hinge")), ("LinearSVR", (None, "squared_epsilon_insensitive"))):
        for data in ("tall", "tall_unscaled", "wide"):
            for loss in losses:
                common = {"estimator": estimator, "data": data, **({"loss": loss} if loss else {})}
                name = "-".join(part.replace("_", "-") for part in (estimator.lower(), data, loss) if part)
                settings = {"seeds": FEWER_SEEDS, "tolerance": SOLVER}
                result.append(same(f"{name}-default", "linear-svm", common, **settings))
                result.append(Comparison(f"{name}-default-to-dual-true", "linear-svm", common, {**common, "dual": True},
                                         **settings))
    for estimator in ("SGDOneClassSVM", "SGDClassifier", "SGDRegressor"):
        name, common = estimator.lower(), {"estimator": estimator}
        result.append(same(f"{name}-default", "sgd", common, seeds=SEEDS))
        result.append(same(f"{name}-tol-stated", "sgd", {**common, "tol": 1e-3}, seeds=SEEDS))
        # Without a stopping rule both versions run the same number of epochs.
        result.append(same(f"{name}-fixed-epochs", "sgd", {**common, "tol": None, "max_iter": 20}, seeds=SEEDS))
        result.append(same(f"{name}-average-zero", "sgd", {**common, "average": 0}, seeds=FEWER_SEEDS))
        result.append(same(f"{name}-average-float-zero", "sgd", {**common, "average": 0.0}, seeds=FEWER_SEEDS))
        result.append(Comparison(f"{name}-average-zero-to-false", "sgd", {**common, "average": 0, "tol": None, "max_iter": 20},
                                 {**common, "average": False, "tol": None, "max_iter": 20}, SEEDS))
    for estimator in ("SGDOneClassSVM", "SGDClassifier", "SGDRegressor"):
        name, common = estimator.lower(), {"estimator": estimator, "tol": None, "max_iter": 20}
        if estimator == "SGDRegressor":
            # Its default schedule needs a positive eta0, so a zero was only usable with the optimal one.
            common["learning_rate"] = "optimal"
        result.append(same(f"{name}-eta0-zero", "sgd", {**common, "eta0": 0.0}, seeds=SEEDS))
        result.append(Comparison(f"{name}-eta0-zero-dropped", "sgd", {**common, "eta0": 0.0}, common, SEEDS))
        # Callers often write the integer, which is another literal.
        result.append(same(f"{name}-eta0-integer-zero", "sgd", {**common, "eta0": 0}, seeds=SEEDS))
        result.append(Comparison(f"{name}-eta0-integer-zero-dropped", "sgd", {**common, "eta0": 0}, common, SEEDS))
        result.append(same(f"{name}-constant-rate-without-eta0", "sgd", {**common, "learning_rate": "constant"}, seeds=SEEDS))
    return result


def several_kinds_of_data() -> list[Comparison]:
    """Calls whose first runs used one data set. The data sets were chosen for their properties."""
    fixture, result = "kinds-of-data", []
    for estimator, names in (
            ("SGDClassifier", ("digits", "wine_scaled", "iris_scaled", "breast_cancer", "breast_cancer_scaled",
                               "separable", "overlapping")),
            ("SGDRegressor", ("diabetes", "diabetes_scaled", "exact_line", "curved"))):
        for data in names:
            name, common = f"{estimator.lower()}-on-{data.replace('_', '-')}", {"estimator": estimator, "data": data}
            result.append(same(f"{name}-default", fixture, common, seeds=SEEDS))
            result.append(same(f"{name}-tol-stated", fixture, {**common, "tol": 1e-3}, seeds=SEEDS))
            result.append(same(f"{name}-fixed-epochs", fixture, {**common, "tol": None, "max_iter": 20}, seeds=SEEDS))
    for estimator in ("KMeans", "MiniBatchKMeans", "k_means"):
        for data in ("digits", "wine_scaled", "breast_cancer"):
            result.append(same(f"{estimator.lower().replace('_', '-')}-on-{data.replace('_', '-')}-init-random", fixture,
                               {"estimator": estimator, "data": data, "init": "random"}, seeds=SEEDS))
    settings = {"seeds": FEWER_SEEDS, "tolerance": SOLVER}
    for data in ("digits", "breast_cancer_scaled", "separable"):
        result.append(same(f"linearsvc-on-{data.replace('_', '-')}-hinge", fixture,
                           {"estimator": "LinearSVC", "data": data, "loss": "hinge"}, **settings))
    # exact_line joined after the first runs: the shipped diabetes table is not identical in both versions,
    # so its comparisons stay unresolved and this loss had only one more data set.
    for data in ("diabetes", "diabetes_scaled", "curved", "exact_line"):
        result.append(same(f"linearsvr-on-{data.replace('_', '-')}-default", fixture,
                           {"estimator": "LinearSVR", "data": data}, **settings))
    return result


def noisy_line() -> list[Comparison]:
    """The shipped data sets above showed a difference without noise only. This line has ordinary noise."""
    # One value of random_state for which the two versions differ, taken from the 60 of the first question.
    fixed = {"random_state": 3}
    result = []
    for name, given in (("default", {}), ("tol-stated", {"tol": 1e-3}), ("fixed-epochs", {"tol": None, "max_iter": 20})):
        result.append(same(f"sgdregressor-on-noisy-line-{name}", "noisy-line", given, seeds=SEEDS))
        result.append(same(f"sgdregressor-on-noisy-line-one-state-{name}", "noisy-line-one-state", {**fixed, **given}))
    return result


def gradient_schedules() -> list[Comparison]:
    """The other schedules without a first step size, and another number of the stopping rule."""
    fixture, result = "sgd-schedules", []
    stopped = {"tol": None, "max_iter": 20}
    for estimator in ("SGDOneClassSVM", "SGDClassifier"):
        for data in ("noisy", "clear"):
            name, common = f"{estimator.lower()}-{data}", {"estimator": estimator, "data": data}
            for rate in ("invscaling", "adaptive"):
                given = {**common, **stopped, "learning_rate": rate}
                result.append(same(f"{name}-{rate}-rate-without-eta0", fixture, given, seeds=SEEDS))
                # With the same first step size both versions agree, so the missing one is the cause.
                result.append(same(f"{name}-{rate}-rate-with-eta0-fixed-epochs", fixture, {**given, "eta0": 0.01}, seeds=SEEDS))
            result.append(same(f"{name}-smaller-tol", fixture, {**common, "tol": 1e-4}, seeds=SEEDS))
            result.append(same(f"{name}-smaller-tol-fixed-epochs", fixture, {**common, **stopped}, seeds=SEEDS))
    return result


def covariance() -> list[Comparison]:
    return [same(f"{estimator.lower()}-{data}", "robust-covariance", {"estimator": estimator, "data": data}, seeds=SEEDS)
            for estimator in ("MinCovDet", "EllipticEnvelope") for data in ("clean", "contaminated")]


def scaling() -> list[Comparison]:
    old = {"n_init": 4, "eps": 1e-3, "normalized_stress": False}
    settings = {"seeds": FEWER_SEEDS}
    result = [same("mds-default", "mds", {}, **settings),
              same("mds-prior-defaults-stated", "mds", old, **settings),
              Comparison("mds-default-to-smaller-eps", "mds", {**old, "eps": 1e-6}, {**old, "eps": 1e-6, "init": "random"},
                         **settings),
              same("mds-nonmetric-default", "mds", {"metric": False}, **settings),
              Comparison("mds-nonmetric-default-to-raw-stress", "mds", {"metric": False},
                         {"metric_mds": False, "init": "random", **old}, **settings),
              same("mds-nonmetric-prior-defaults-stated", "mds", {"metric": False, **old}, **settings)]
    # The call forms that leave every other default out, as most callers write them.
    for name, given in (("metric-true", {"metric": True}), ("precomputed", {"dissimilarity": "precomputed"}),
                        ("euclidean", {"dissimilarity": "euclidean"}),
                        ("metric-true-precomputed", {"metric": True, "dissimilarity": "precomputed"}),
                        ("nonmetric-precomputed", {"metric": False, "dissimilarity": "precomputed"})):
        result.append(same(f"mds-{name}-default", "mds", given, **settings))
    result += three("mds-metric-true", "mds", old, {"metric": True}, {"metric_mds": True, "init": "random"}, **settings)
    result += three("mds-precomputed", "mds", old, {"dissimilarity": "precomputed"},
                    {"metric": "precomputed", "init": "random"}, **settings)
    return result


COMPARISONS = {item.name: item for item in (
    *error_metrics(), *encoder(), *clustering(), *kmeans(), *boosting(), *linear_models(), *several_kinds_of_data(),
    *noisy_line(), *gradient_schedules(), *covariance(), *scaling())}
