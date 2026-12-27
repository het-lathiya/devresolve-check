"""Estimators whose algorithm, solver or stopping rule may differ, compared over many seeds.

Each seed makes its own data and is also the random state. Metrics are computed here from the
fitted values where that is possible, so that a changed definition of an attribute is visible
beside the quantity it describes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn import covariance, linear_model, svm
from sklearn.ensemble import AdaBoostClassifier
from sklearn.manifold import MDS

from devresolve.verifier.fixtures.support import attempt_seeds, fingerprint, signature_defaults


def classes(seed: int, count: int, rows: int = 300) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.RandomState(seed)
    labels = generator.randint(count, size=rows)
    centres = generator.normal(scale=1.2, size=(count, 5))
    return centres[labels] + generator.normal(size=(rows, 5)), labels


def adaboost_classifier(data: str, seeds: list[int], **options: Any) -> dict[str, Any]:
    count = 2 if data == "two_classes" else 3
    made = {seed: classes(seed, count) for seed in seeds}

    def attempts(**given: Any) -> dict[str, Any]:
        def one(seed: int) -> dict[str, Any]:
            rows, labels = made[seed]
            model = AdaBoostClassifier(n_estimators=30, random_state=seed, **given).fit(rows[:200], labels[:200])
            chance = model.predict_proba(rows[200:])[np.arange(100), labels[200:]]
            return {"held_out_accuracy": np.mean(model.predict(rows[200:]) == labels[200:]),
                    "held_out_probability": chance.mean(), "estimator_error": np.mean(model.estimator_errors_)}
        return attempt_seeds(seeds, one)

    result = {**attempts(**options), "data": fingerprint(*(part for pair in made.values() for part in pair))}
    if "algorithm" not in options:
        result["defaults"] = signature_defaults(AdaBoostClassifier, ("algorithm",))
        result["control"] = attempts(algorithm="SAMME.R")
    return result


def linear_data(seed: int, data: str, regression: bool) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.RandomState(seed)
    shape = (30, 60) if data == "wide" else (200, 5)
    rows = generator.normal(size=shape)
    signal = rows[:, :5] @ np.array([1.0, -2.0, 0.5, 0.0, 1.5]) + generator.normal(size=len(rows))
    if data == "tall_unscaled":
        rows = rows * np.array([1.0, 10.0, 100.0, 1.0, 50.0]) + 20.0
    return rows, signal if regression else (signal > 0).astype(int)


def linear_svm(estimator: str, data: str, seeds: list[int], **options: Any) -> dict[str, Any]:
    build = getattr(svm, estimator)
    regression = estimator == "LinearSVR"
    made = {seed: linear_data(seed, data, regression) for seed in seeds}

    def attempts(**given: Any) -> dict[str, Any]:
        def one(seed: int) -> dict[str, Any]:
            rows, wanted = made[seed]
            model = build(random_state=seed, **given).fit(rows, wanted)
            weights = np.ravel(model.coef_)
            # Both solvers minimise the same objective, so its value shows which one got closer.
            output = rows @ weights + np.ravel(model.intercept_)[0]
            loss = given.get("loss", "epsilon_insensitive" if regression else "squared_hinge")
            missed = np.abs(wanted - output) if regression else np.maximum(0, 1 - (2 * wanted - 1) * output)
            penalty = 0.5 * (weights @ weights + np.ravel(model.intercept_)[0] ** 2)
            return {"objective": penalty + (missed ** 2 if loss.startswith("squared") else missed).sum(),
                    # n_iter_ is left out, because the two solvers count different steps.
                    "weight_norm": np.linalg.norm(weights), "mean_output": output.mean()}
        return attempt_seeds(seeds, one)

    result = {**attempts(**options), "data": fingerprint(*(part for pair in made.values() for part in pair))}
    if "dual" not in options:
        result["defaults"] = signature_defaults(build, ("dual",))
        result["control"] = attempts(dual=True, **options)
    return result


def sgd(estimator: str, seeds: list[int], **options: Any) -> dict[str, Any]:
    build = getattr(linear_model, estimator)
    made = {}
    for seed in seeds:
        generator = np.random.RandomState(seed)
        rows = generator.normal(size=(200, 4)) + (1.5 if estimator == "SGDOneClassSVM" else 0.0)
        signal = rows @ np.array([1.0, -1.0, 0.5, 0.0]) + 0.5 * generator.normal(size=200)
        made[seed] = rows, (signal > 0).astype(int) if estimator == "SGDClassifier" else signal

    def attempts(**given: Any) -> dict[str, Any]:
        def one(seed: int) -> dict[str, Any]:
            rows, wanted = made[seed]
            model = build(random_state=seed, **given)
            if estimator == "SGDOneClassSVM":
                model.fit(rows)
                result = {"inlier_share": np.mean(model.predict(rows) == 1), "offset": model.offset_[0]}
            else:
                model.fit(rows, wanted)
                result = {"score": model.score(rows, wanted), "intercept": model.intercept_[0]}
            return {**result, "weight_norm": np.linalg.norm(model.coef_), "epochs": model.n_iter_}
        return attempt_seeds(seeds, one)

    result = {**attempts(**options), "data": fingerprint(*(part for pair in made.values() for part in pair))}
    # The optimal schedule ignores eta0, so its default only matters for the other schedules.
    if "eta0" not in options and options.get("learning_rate", "optimal") != "optimal":
        result["defaults"] = signature_defaults(build, ("eta0",))
        result["control"] = attempts(eta0=0.01 if estimator == "SGDRegressor" else 0.0, **options)
    return result


def robust_covariance(estimator: str, data: str, seeds: list[int]) -> dict[str, Any]:
    made = {}
    for seed in seeds:
        generator = np.random.RandomState(seed)
        rows = generator.multivariate_normal([0.0, 0.0], [[1.0, 0.4], [0.4, 0.5]], size=200)
        if data == "contaminated":
            rows[:20] = generator.normal(loc=6.0, scale=0.5, size=(20, 2))
        made[seed] = rows

    def one(seed: int) -> dict[str, Any]:
        rows = made[seed]
        model = getattr(covariance, estimator)(random_state=seed).fit(rows)
        result = {"covariance_trace": np.trace(model.covariance_), "location_norm": np.linalg.norm(model.location_),
                  "support_size": model.support_.sum(), "distance_at_point": model.mahalanobis([[2.0, -1.0]])[0]}
        if estimator == "EllipticEnvelope":
            result["outliers"] = (model.predict(rows) == -1).sum()
            result["decision_at_point"] = model.decision_function([[2.0, -1.0]])[0]
        return result

    return {**attempt_seeds(seeds, one), "data": fingerprint(*made.values())}


# The defaults of the prior version. The control states each one that the call left out.
MDS_DEFAULTS = {"n_init": 4, "eps": 1e-3, "normalized_stress": False}


def mds(seeds: list[int], **options: Any) -> dict[str, Any]:
    generator = np.random.RandomState(3)
    rows = generator.normal(size=(25, 4))
    distances = np.sqrt(((rows[:, None, :] - rows[None, :, :]) ** 2).sum(axis=2))
    table = distances if "precomputed" in (options.get("dissimilarity"), options.get("metric")) else rows

    def attempts(**given: Any) -> dict[str, Any]:
        def one(seed: int) -> dict[str, Any]:
            model = MDS(random_state=seed, **given).fit(table)
            placed = model.embedding_
            made = np.sqrt(((placed[:, None, :] - placed[None, :, :]) ** 2).sum(axis=2))
            # Rotations of an embedding are equal, so compare its distances and not its coordinates.
            return {"stress": model.stress_, "raw_stress": ((made - distances) ** 2).sum() / 2,
                    "iterations": model.n_iter_}
        return attempt_seeds(seeds, one)

    result = {**attempts(**options), "data": fingerprint(table)}
    omitted = {name: value for name, value in MDS_DEFAULTS.items() if name not in options}
    if omitted:
        result["defaults"] = signature_defaults(MDS, tuple(omitted))
        result["control"] = attempts(**omitted, **options)
    return result
