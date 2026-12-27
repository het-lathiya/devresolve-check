"""The same call on several kinds of data, because one data set cannot show that nothing changed.

Most tables ship inside scikit-learn. Each one is here for a property that was chosen before any
run: classes that can or cannot be separated, features with equal or very different scales, few or
many features, two or more classes. Nothing is downloaded.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn import cluster, datasets, linear_model, svm

from devresolve.verifier.fixtures.support import attempt_seeds, fingerprint, signature_defaults

CLUSTERING = ("KMeans", "MiniBatchKMeans", "k_means")
# What each estimator predicts, and the inputs that may be passed on to it.
KINDS = {"SGDClassifier": ("classes", ("tol", "max_iter")), "SGDRegressor": ("numbers", ("tol", "max_iter")),
         "LinearSVC": ("classes", ("loss",)), "LinearSVR": ("numbers", ()),
         **{name: ("classes", ("init",)) for name in CLUSTERING}}


def scaled(rows: np.ndarray) -> np.ndarray:
    """Mean 0 and deviation 1 for each column, without an estimator of the version under test."""
    return (rows - rows.mean(axis=0)) / rows.std(axis=0)


def table(name: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Return the rows, the wanted output and its kind."""
    generator = np.random.RandomState(40)
    if name == "separable":
        # Two classes with an empty band between them, so that a linear model can reach a loss of zero.
        rows = generator.normal(size=(600, 10))
        distance = rows @ np.full(10, 1 / np.sqrt(10))
        kept = np.abs(distance) > 0.5
        return rows[kept], (distance[kept] > 0).astype(int), "classes"
    if name == "overlapping":
        # Four classes whose centres are closer together than the points of one class.
        labels = generator.randint(4, size=600)
        return generator.normal(scale=0.4, size=(4, 20))[labels] + generator.normal(size=(600, 20)), labels, "classes"
    if name == "exact_line":
        # A linear target without noise, so that the loss can keep falling.
        rows = generator.normal(size=(400, 10))
        return rows, rows @ generator.normal(size=10) + 1.0, "numbers"
    if name == "curved":
        # A target that a linear model cannot follow, with many features that say nothing.
        rows = generator.normal(size=(400, 40))
        return rows, rows[:, 0] + rows[:, 1] ** 2 + 2 * np.sin(3 * rows[:, 2]) + generator.normal(size=400), "numbers"
    # digits: 10 classes, 64 counts. wine: 3 classes, 13 features. iris: 3 classes, 4 features.
    # breast_cancer: 2 classes, 30 features whose scales differ by up to a factor of 100000.
    # diabetes: 10 very small features and a target from 25 to 346.
    source = name.removesuffix("_scaled")
    rows, wanted = getattr(datasets, f"load_{source}")(return_X_y=True)
    return scaled(rows) if name.endswith("_scaled") else rows, wanted, "numbers" if source == "diabetes" else "classes"


def kinds_of_data(estimator: str, data: str, seeds: list[int], **options: Any) -> dict[str, Any]:
    kind, allowed = KINDS[estimator]
    rows, wanted, found = table(data)
    # Outside the attempt, so that a comparison without a meaning is a fault and not two equal errors.
    if kind != found or not set(options) <= set(allowed):
        raise ValueError("This estimator does not take this data or this option.")
    groups = len(np.unique(wanted))
    build = getattr(cluster if estimator in CLUSTERING else svm if estimator.startswith("Linear") else linear_model, estimator)

    def one(seed: int, given: dict[str, Any]) -> dict[str, Any]:
        if estimator == "k_means":
            return {"inertia": build(rows, groups, random_state=seed, **given)[2]}
        if estimator in CLUSTERING:
            return {"inertia": build(groups, random_state=seed, **given).fit(rows).inertia_}
        # The seed also chooses which third of the rows is held out.
        order = np.random.RandomState(seed).permutation(len(rows))
        held_out, training = np.split(order, [len(rows) // 3])
        model = build(random_state=seed, **given).fit(rows[training], wanted[training])
        result = {"held_out_score": model.score(rows[held_out], wanted[held_out]),
                  "weight_norm": np.linalg.norm(model.coef_)}
        # The two solvers of the support vector machines count different steps, so only SGD reports epochs.
        return {**result, "epochs": model.n_iter_} if estimator.startswith("SGD") else {
            **result, "intercept_norm": np.linalg.norm(model.intercept_)}

    def attempts(**given: Any) -> dict[str, Any]:
        return attempt_seeds(seeds, lambda seed: one(seed, given))

    result = {**attempts(**options), "data": fingerprint(rows, wanted)}
    # The default that changed for this call, and the value it had in the prior version. SGD has none.
    default, prior = ("n_init", 3 if estimator == "MiniBatchKMeans" else 10) if estimator in CLUSTERING else ("dual", True)
    if not estimator.startswith("SGD"):
        result["defaults"] = signature_defaults(build, (default,))
        result["control"] = attempts(**{default: prior}, **options)
    return result
