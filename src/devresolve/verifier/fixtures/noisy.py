"""SGDRegressor on one ordinary noisy line, once over many values of random_state and once with a single one.

A caller who fixes random_state expects the same weights again. A comparison over many values cannot say
whether that holds, so both questions have a fixture here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import SGDRegressor

from devresolve.verifier.fixtures.support import attempt, attempt_seeds, fingerprint, observe


def table() -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(0)
    rows = generator.uniform(-1.0, 1.0, size=(120, 4))
    return rows, rows @ np.array([1.0, -2.0, 0.5, 3.0]) + 1.0 + 0.5 * generator.standard_normal(120)


def noisy_line(seeds: list[int], **options: Any) -> dict[str, Any]:
    rows, wanted = table()

    def one(seed: int) -> dict[str, Any]:
        model = SGDRegressor(random_state=seed, **options).fit(rows, wanted)
        return {"score": model.score(rows, wanted), "intercept": model.intercept_[0],
                "weight_norm": np.linalg.norm(model.coef_), "epochs": model.n_iter_}

    return {**attempt_seeds(seeds, one), "data": fingerprint(rows, wanted)}


def noisy_line_one_state(**options: Any) -> dict[str, Any]:
    rows, wanted = table()

    def call() -> dict[str, Any]:
        model = SGDRegressor(**options).fit(rows, wanted)
        return {"coef": observe(model.coef_), "intercept": observe(model.intercept_), "epochs": observe(model.n_iter_)}

    return {**attempt(call), "data": fingerprint(rows, wanted)}
