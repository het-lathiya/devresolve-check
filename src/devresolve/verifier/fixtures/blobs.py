"""KMeans and the k_means function on one published trial: make_blobs with 600 points and 15 centres.

Seed 0 of a run is that trial. The other seeds are the evidence.
"""

from __future__ import annotations

from typing import Any

from sklearn import cluster
from sklearn.datasets import make_blobs

from devresolve.verifier.fixtures.support import attempt_seeds, fingerprint, signature_defaults


def kmeans_blobs(call: str, seeds: list[int], **options: Any) -> dict[str, Any]:
    # The digest below proves that make_blobs gives both versions the same points.
    rows, _ = make_blobs(600, centers=15, random_state=0)

    def attempts(**given: Any) -> dict[str, Any]:
        def one(seed: int) -> dict[str, Any]:
            if call == "k_means":
                return {"inertia": cluster.k_means(rows, 15, random_state=seed, **given)[2]}
            return {"inertia": cluster.KMeans(15, random_state=seed, **given).fit(rows).inertia_}
        return attempt_seeds(seeds, one)

    result = {**attempts(**options), "data": fingerprint(rows)}
    if "n_init" not in options:
        result["defaults"] = signature_defaults(getattr(cluster, call), ("n_init",))
        result["control"] = attempts(n_init=10, **options)
    return result
