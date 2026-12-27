"""The declared pairs: an old call on 1.3.2, a new call on 1.8.0 and the inputs that both accept.

Standard library only, because the workers import it. Whether a pair is expected to differ is not
written here: that belongs to the study, and no search method may see it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from devresolve.search.schema import Space
from devresolve.verifier.registry import Choice, Real, Refused, Whole
from devresolve.verifier.rules import DETERMINISTIC

# Two solvers that both converge agree to about this much. The catalog's comparisons use the same limits.
SOLVER = {"absolute": 1e-3, "relative": 1e-3}
FLAG = Choice((False, True))
STATE = Whole(0, 999)
LINKAGE = Choice(("average", "complete", "single"))
DTYPES = Choice(("float64", "float32", "int64"))


@dataclass(frozen=True)
class Pair:
    family: str
    # The catalog entry that this pair comes from. It is also the only evidence that a method can look up.
    entry: str | None
    old: str
    new: str
    space: Space
    tolerance: dict[str, float] = field(default_factory=dict)
    # A toy pair tests the machinery and never enters the study.
    toy: bool = False

    @property
    def limits(self) -> dict[str, float]:
        return {**DETERMINISTIC, **self.tolerance}


SQUARED, SQUARED_LOG = "mean-squared-error-squared", "mean-squared-log-error-squared"
AVERAGED = {"multioutput": Choice(("uniform_average", "raw_values")), "weighted": FLAG}
METRIC = "multioutput=multioutput, sample_weight=weights if weighted else None"
UNUSED = {"low": Real(0.0, 0.0), "width": Real(1.0, 1.0)}
# Stochastic gradient descent diverges on large values, so its features stay small.
SMALL = {"low": Real(-1.0, 1.0), "width": Real(0.1, 4.0)}
EPOCHS = "tol=None, max_iter=20, random_state=random_state"

PAIRS: dict[str, Pair] = {
    "mse-root-by-hand": Pair(
        "squared-error", SQUARED, f"mean_squared_error(y, p, squared=False, {METRIC})",
        f"numpy.sqrt(mean_squared_error(y, p, {METRIC}))", Space(outputs=Whole(1, 4), parameters=AVERAGED)),
    "mse-root-function": Pair(
        "squared-error", SQUARED, f"mean_squared_error(y, p, squared=False, {METRIC})",
        f"root_mean_squared_error(y, p, {METRIC})", Space(outputs=Whole(1, 4), parameters=AVERAGED)),
    "msle-root-from-minus-five": Pair(
        "squared-error", SQUARED_LOG, f"mean_squared_log_error(y, p, squared=False, {METRIC})",
        f"root_mean_squared_log_error(y, p, {METRIC})",
        Space(outputs=Whole(1, 4), low=Real(-5.0, 50.0), parameters=AVERAGED)),
    "msle-root-from-zero": Pair(
        "squared-error", SQUARED_LOG, f"mean_squared_log_error(y, p, squared=False, {METRIC})",
        f"root_mean_squared_log_error(y, p, {METRIC})",
        Space(outputs=Whole(1, 4), low=Real(0.0, 50.0), parameters=AVERAGED)),
    "mse-squared-true-dropped": Pair(
        "squared-error", SQUARED, "mean_squared_error(y, p, squared=True, sample_weight=weights if weighted else None)",
        "mean_squared_error(y, p, sample_weight=weights if weighted else None)",
        Space(outputs=Whole(1, 4), dtype=DTYPES, parameters={"weighted": FLAG})),
    "one-hot-unknown-ignored": Pair(
        "encoder-output", "one-hot-encoder-sparse",
        "OneHotEncoder(sparse=False).fit(first_half).transform(second_half)",
        "OneHotEncoder(sparse_output=False, handle_unknown='ignore').fit(first_half).transform(second_half)",
        Space(rows=Whole(20, 60), columns=Whole(1, 3), classes=Whole(2, 6), dtype=DTYPES, **UNUSED)),
    "one-hot-sparse-renamed": Pair(
        "encoder-output", "one-hot-encoder-sparse",
        "OneHotEncoder(sparse=sparse, handle_unknown=handle_unknown).fit(first_half).transform(second_half)",
        "OneHotEncoder(sparse_output=sparse, handle_unknown=handle_unknown).fit(first_half).transform(second_half)",
        Space(rows=Whole(20, 60), columns=Whole(1, 3), classes=Whole(2, 6), dtype=DTYPES, **UNUSED,
              parameters={"sparse": FLAG, "handle_unknown": Choice(("error", "ignore"))})),
    "agglomerative-affinity-dropped": Pair(
        "cluster-metric", "agglomerative-clustering-affinity",
        "AgglomerativeClustering(n_clusters, affinity='manhattan', linkage=linkage).fit(X).labels_",
        "AgglomerativeClustering(n_clusters, linkage=linkage).fit(X).labels_",
        Space(parameters={"n_clusters": Whole(2, 6), "linkage": LINKAGE})),
    "agglomerative-affinity-renamed": Pair(
        "cluster-metric", "agglomerative-clustering-affinity",
        "AgglomerativeClustering(n_clusters, affinity=metric, linkage=linkage, compute_distances=True).fit(X)",
        "AgglomerativeClustering(n_clusters, metric=metric, linkage=linkage, compute_distances=True).fit(X)",
        Space(parameters={"n_clusters": Whole(2, 6), "linkage": LINKAGE,
                          "metric": Choice(("manhattan", "euclidean", "cosine"))})),
    "feature-agglomeration-affinity-dropped": Pair(
        "cluster-metric", "feature-agglomeration-affinity",
        "FeatureAgglomeration(n_clusters, affinity='manhattan', linkage=linkage).fit(X).labels_",
        "FeatureAgglomeration(n_clusters, linkage=linkage).fit(X).labels_",
        Space(columns=Whole(4, 8), parameters={"n_clusters": Whole(2, 3), "linkage": LINKAGE})),
    "agglomerative-metric-none-dropped": Pair(
        "cluster-metric", "agglomerative-clustering-metric-none",
        "AgglomerativeClustering(n_clusters, metric=None, linkage=linkage, compute_distances=True).fit(X)",
        "AgglomerativeClustering(n_clusters, linkage=linkage, compute_distances=True).fit(X)",
        Space(parameters={"n_clusters": Whole(2, 6), "linkage": Choice(("ward", "average", "complete", "single"))})),
    "elliptic-envelope-flags": Pair(
        "robust-covariance", "elliptic-envelope-correction",
        "EllipticEnvelope(contamination=contamination, random_state=random_state).fit(X).predict(X)",
        "EllipticEnvelope(contamination=contamination, random_state=random_state).fit(X).predict(X)",
        Space(rows=Whole(20, 80), columns=Whole(1, 4),
              parameters={"contamination": Real(0.02, 0.4), "random_state": STATE})),
    "kmeans-n-init-omitted": Pair(
        "kmeans-n-init", "kmeans-n-init-init-k-means-plus-plus",
        "KMeans(n_clusters, init=init, random_state=random_state).fit(X).inertia_",
        "KMeans(n_clusters, init=init, random_state=random_state).fit(X).inertia_",
        Space(parameters={"n_clusters": Whole(2, 6), "init": Choice(("k-means++", "random")), "random_state": STATE})),
    "kmeans-n-init-stated": Pair(
        "kmeans-n-init", "kmeans-n-init-init-default",
        "KMeans(n_clusters, random_state=random_state).fit(X).inertia_",
        "KMeans(n_clusters, n_init=10, random_state=random_state).fit(X).inertia_",
        Space(parameters={"n_clusters": Whole(2, 6), "random_state": STATE})),
    "mini-batch-kmeans-random-init": Pair(
        "kmeans-n-init", "mini-batch-kmeans-n-init-init-random",
        "MiniBatchKMeans(n_clusters, init='random', random_state=random_state).fit(X).inertia_",
        "MiniBatchKMeans(n_clusters, init='random', random_state=random_state).fit(X).inertia_",
        Space(parameters={"n_clusters": Whole(2, 6), "random_state": STATE})),
    "linear-svc-dual-omitted": Pair(
        "linear-svm-dual", "linear-svc-dual-loss-squared-hinge",
        "objective of LinearSVC(loss=loss, random_state=random_state).fit(X, y)",
        "objective of LinearSVC(loss=loss, random_state=random_state).fit(X, y)",
        Space(columns=Whole(1, 80), classes=Whole(2, 2), noise=Real(0.0, 1.0),
              parameters={"loss": Choice(("hinge", "squared_hinge")), "random_state": STATE}), SOLVER),
    "linear-svc-dual-stated": Pair(
        "linear-svm-dual", "linear-svc-dual-loss-squared-hinge",
        "objective of LinearSVC(loss=loss, random_state=random_state).fit(X, y)",
        "objective of LinearSVC(loss=loss, dual=True, random_state=random_state).fit(X, y)",
        Space(columns=Whole(1, 80), classes=Whole(2, 2), noise=Real(0.0, 1.0),
              parameters={"loss": Choice(("hinge", "squared_hinge")), "random_state": STATE}), SOLVER),
    "linear-svr-dual-omitted": Pair(
        "linear-svm-dual", "linear-svr-dual-loss-default",
        "objective of LinearSVR(random_state=random_state).fit(X, y)",
        "objective of LinearSVR(random_state=random_state).fit(X, y)",
        Space(columns=Whole(1, 80), noise=Real(0.0, 1.0), parameters={"random_state": STATE}), SOLVER),
    "mds-eps-stated": Pair(
        "mds", "mds-eps-stated",
        "MDS(n_init=1, eps=1e-3, max_iter=max_iter, normalized_stress=False, random_state=random_state).fit(X).stress_",
        "MDS(n_init=1, init='random', eps=1e-3, max_iter=max_iter, normalized_stress=False, "
        "random_state=random_state).fit(X).stress_",
        Space(rows=Whole(5, 20), parameters={"max_iter": Whole(1, 60), "random_state": STATE})),
    "sgd-average-number": Pair(
        "sgd-parameters", "sgd-classifier-average-zero",
        f"SGDClassifier(average=average, {EPOCHS}).fit(X, y).coef_",
        f"SGDClassifier(average=average, {EPOCHS}).fit(X, y).coef_",
        Space(classes=Whole(2, 3), noise=Real(0.0, 1.0), **SMALL,
              parameters={"average": Whole(0, 20), "random_state": STATE})),
    "sgd-average-false": Pair(
        "sgd-parameters", "sgd-classifier-average-zero",
        f"SGDClassifier(average=0, {EPOCHS}).fit(X, y).coef_",
        f"SGDClassifier(average=False, {EPOCHS}).fit(X, y).coef_",
        Space(classes=Whole(2, 3), noise=Real(0.0, 1.0), **SMALL, parameters={"random_state": STATE})),
    "sgd-one-class-eta0-dropped": Pair(
        "sgd-parameters", "sgd-one-class-svm-eta0-zero",
        f"SGDOneClassSVM(eta0=0.0, {EPOCHS}).fit(X)", f"SGDOneClassSVM({EPOCHS}).fit(X)",
        Space(**SMALL, parameters={"random_state": STATE})),
    "sgd-regressor-tol-omitted": Pair(
        "sgd-stopping", "sgd-regressor-tol-default",
        "SGDRegressor(random_state=random_state).fit(X, y).coef_",
        "SGDRegressor(random_state=random_state).fit(X, y).coef_",
        Space(noise=Real(0.0, 1.0), **SMALL, parameters={"random_state": STATE})),
    "sgd-regressor-fixed-epochs": Pair(
        "sgd-stopping", "sgd-regressor-tol-default",
        "SGDRegressor(tol=None, max_iter=max_iter, random_state=random_state).fit(X, y).coef_",
        "SGDRegressor(tol=None, max_iter=max_iter, random_state=random_state).fit(X, y).coef_",
        Space(noise=Real(0.0, 1.0), **SMALL, parameters={"max_iter": Whole(1, 30), "random_state": STATE})),
    "adaboost-algorithm-omitted": Pair(
        "adaboost-algorithm", "adaboost-classifier-algorithm-default",
        "AdaBoostClassifier(n_estimators=10, random_state=random_state).fit(X, y).predict(X)",
        "AdaBoostClassifier(n_estimators=10, random_state=random_state).fit(X, y).predict(X)",
        Space(classes=Whole(2, 4), noise=Real(0.0, 1.0), parameters={"random_state": STATE})),
    "adaboost-samme-dropped": Pair(
        "adaboost-algorithm", "adaboost-classifier-algorithm",
        "AdaBoostClassifier(n_estimators=10, algorithm='SAMME', random_state=random_state).fit(X, y).predict_proba(X)",
        "AdaBoostClassifier(n_estimators=10, random_state=random_state).fit(X, y).predict_proba(X)",
        Space(classes=Whole(2, 4), noise=Real(0.0, 1.0), parameters={"random_state": STATE})),
    "toy-sum-of-sizes": Pair("toy", None, "numpy.abs(X).sum()", "abs(X.sum())", Space(rows=Whole(2, 6)), toy=True),
    "toy-same-sum": Pair("toy", None, "X.sum()", "X.sum()", Space(rows=Whole(2, 6)), toy=True),
    "toy-failing": Pair("toy", None, "X.sum()", "X.sum(), or a planned failure", Space(
        rows=Whole(2, 6), parameters={"failure": Choice(("none", "sleep", "exit", "fault"))}), toy=True),
}


def known_pair(name: object) -> Pair:
    if not isinstance(name, str) or name not in PAIRS:
        raise Refused("Unknown pair.")
    return PAIRS[name]
