"""KMeans over many seeds, because one seed cannot show what a changed default does."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn import cluster

from devresolve.verifier.fixtures.support import attempt_seeds, fingerprint, signature_defaults

PRIOR_N_INIT = {"KMeans": 10, "MiniBatchKMeans": 3}
CLUSTERS = {"separated": 4, "crowded": 15, "stretched": 6, "uniform": 8}


def points(name: str) -> np.ndarray:
    generator = np.random.RandomState(20)
    if name == "uniform":
        return generator.uniform(-10, 10, size=(400, 2))
    if name == "separated":
        centres = np.array([[-20.0, -20.0], [-20.0, 20.0], [20.0, -20.0], [20.0, 20.0]])
    else:
        centres = generator.uniform(-10, 10, size=(CLUSTERS[name], 2))
    rows = np.repeat(centres, 600 // len(centres), axis=0)
    rows = rows + generator.normal(size=rows.shape)
    return rows * np.array([4.0, 0.5]) if name == "stretched" else rows


def kmeans(estimator: str, data: str, seeds: list[int], init: str | None = None, **options: Any) -> dict[str, Any]:
    build = getattr(cluster, estimator)
    rows = points(data)
    count = CLUSTERS[data]
    if init is not None:
        # An array of starting centres is a third documented case of the automatic rule.
        options["init"] = rows[:: len(rows) // count][:count].copy() if init == "first_rows" else init

    def attempts(**given: Any) -> dict[str, Any]:
        def one(seed: int) -> dict[str, Any]:
            model = build(n_clusters=count, random_state=seed, **given).fit(rows)
            # Computed here from the labels, so the metric does not depend on the version.
            total = sum(((rows[model.labels_ == label] - rows[model.labels_ == label].mean(axis=0)) ** 2).sum()
                        for label in np.unique(model.labels_))
            return {"inertia": model.inertia_, "within_cluster_sum": total}
        return attempt_seeds(seeds, one)

    result = {**attempts(**options), "data": fingerprint(rows)}
    if "n_init" not in options:
        result["defaults"] = signature_defaults(build, ("n_init",))
        result["control"] = attempts(n_init=PRIOR_N_INIT[estimator], **options)
    return result
