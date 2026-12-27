"""The two gradient classifiers with the other schedules of the step size, and with a smaller stopping limit.

Their earlier fixture only knows the constant schedule and the limit 0.001. Each function has two data sets,
because the effect of the stopping rule depends on the data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn import linear_model

from devresolve.verifier.fixtures.support import attempt_seeds, fingerprint, signature_defaults


def table(data: str, generator: np.random.RandomState) -> tuple[np.ndarray, np.ndarray]:
    rows = generator.normal(size=(200, 4))
    signal = rows @ np.array([1.0, -1.0, 0.5, 0.0])
    if data == "clear":
        # The two sides of the plane lie apart, and all rows lie on one side of the origin.
        rows += np.sign(signal)[:, None] * np.array([1.0, -1.0, 0.5, 0.0]) + np.array([0.0, 0.0, 0.0, 4.0])
    else:
        signal += 0.5 * generator.normal(size=200)
    return rows, (signal > 0).astype(int)


def sgd_schedules(estimator: str, data: str, seeds: list[int], **options: Any) -> dict[str, Any]:
    build = getattr(linear_model, estimator)
    made = {seed: table(data, np.random.RandomState(seed)) for seed in seeds}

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
    if "eta0" not in options and options.get("learning_rate", "optimal") != "optimal":
        result["defaults"] = signature_defaults(build, ("eta0",))
        result["control"] = attempts(eta0=0.0, **options)
    return result
