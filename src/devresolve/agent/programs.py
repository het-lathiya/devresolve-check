"""The reviewed programs that a model may name, with the inputs that each one takes.

They are the programs of the verifier without its self-tests. A model gives a name and input values. It never gives
code, a path or an import name. The lines below say what a program runs and on which data, and nothing about its result.
"""

from __future__ import annotations

import json
from typing import Any

from devresolve.verifier.registry import FIXTURES, Choice, Fixture, Refused, check_request

PROGRAMS: dict[str, Fixture] = {name: known for name, known in FIXTURES.items() if not name.startswith("selftest-")}
# Below 30 seeds the rule of the verifier cannot tell a shift from chance.
SEEDS = (30, 60)
LINES = {
    "squared-error-metric": "A squared error metric of sklearn.metrics. one_output and two_outputs are 40 rows, "
                            "above_minus_one is 4 values between -1 and 3. A name with sqrt_of_ is the square root of "
                            "that metric, written by hand.",
    "one-hot-encoder": "OneHotEncoder.fit_transform on 4 rows with two columns of words.",
    "agglomerative": "Fit AgglomerativeClustering or FeatureAgglomeration on 40 rows with 3 features. The value "
                     "precomputed gets a table of distances.",
    "kmeans": "Fit KMeans or MiniBatchKMeans on made points in the plane, with 4, 15, 6 or 8 clusters for separated, "
              "crowded, stretched and uniform. The seed is random_state.",
    "kmeans-blobs": "KMeans or the function k_means with 15 clusters on 600 points of make_blobs. The seed is "
                    "random_state.",
    "adaboost-classifier": "AdaBoostClassifier with 30 estimators on 200 rows, scored on 100 other rows.",
    "linear-svm": "Fit LinearSVC or LinearSVR. tall and tall_unscaled are 200 rows with 5 features, wide is 30 rows "
                  "with 60 features.",
    "sgd": "Fit SGDOneClassSVM, SGDClassifier or SGDRegressor on 200 rows with 4 features.",
    "robust-covariance": "Fit MinCovDet or EllipticEnvelope on 200 rows with 2 features, clean or with 20 outliers.",
    "mds": "Fit MDS on 25 rows with 4 features. The value precomputed gets a table of distances. The seed is "
           "random_state.",
    "kinds-of-data": "Several estimators on tables that ship with scikit-learn and on made tables. SGDRegressor and "
                     "LinearSVR take diabetes, diabetes_scaled, exact_line and curved. The others take the other "
                     "tables. Only SGDClassifier and SGDRegressor take tol and max_iter, only KMeans, MiniBatchKMeans "
                     "and k_means take init, only LinearSVC takes loss.",
    "noisy-line": "SGDRegressor on 120 rows of a line with noise. The seed is random_state.",
    "noisy-line-one-state": "SGDRegressor on 120 rows of a line with noise, with the one given random_state.",
    "sgd-schedules": "Fit SGDOneClassSVM or SGDClassifier on 200 rows with 4 features, noisy or clearly apart.",
}
# The program kinds-of-data refuses other pairs only after its process has started.
NUMBERS = frozenset({"diabetes", "diabetes_scaled", "exact_line", "curved"})
OPTIONS = {"SGDClassifier": {"tol", "max_iter"}, "SGDRegressor": {"tol", "max_iter"}, "LinearSVC": {"loss"},
           "LinearSVR": set(), **{name: {"init"} for name in ("KMeans", "MiniBatchKMeans", "k_means")}}


def check(program: Any, inputs: Any, seeds: Any) -> None:
    """Refuse a request before a process starts. The reason says what is allowed and never repeats what was sent."""
    if not isinstance(program, str) or program not in PROGRAMS:
        raise Refused("There is no program with this name.")
    seeded = PROGRAMS[program].seeded
    if type(seeds) is not int or not (SEEDS[0] <= seeds <= SEEDS[1] if seeded else seeds == 0):
        raise Refused(f"Program {program} takes {SEEDS[0]} to {SEEDS[1]} seeds." if seeded else
                      f"Program {program} takes no seeds. Give 0.")
    try:
        check_request(program, inputs, range_of(seeds))
    except Refused as refusal:
        raise Refused(f"{str(refusal).replace('Fixture', 'Program')}{allowed(program, inputs)}") from None
    if program == "kinds-of-data":
        if (inputs["data"] in NUMBERS) != (inputs["estimator"] in ("SGDRegressor", "LinearSVR")):
            raise Refused("Program kinds-of-data does not take this data for this estimator.")
        if not set(inputs) - {"estimator", "data"} <= OPTIONS[inputs["estimator"]]:
            raise Refused("Program kinds-of-data does not take one of these inputs for this estimator.")


def allowed(program: str, inputs: Any) -> str:
    """What the first wrong input may be. A list around a value is the most common mistake."""
    known = PROGRAMS[program].inputs
    if not isinstance(inputs, dict) or not set(inputs) <= set(known):
        return f" Its inputs are {', '.join(known)}."
    wrong = next((name for name, value in inputs.items() if not known[name].accepts(value)), None)
    return f" Give one single value, not a list. Allowed: {json.dumps(values_of(known[wrong]))}." if wrong else ""


def values_of(kind: Any) -> dict[str, Any]:
    if isinstance(kind, Choice):
        return {"one_of": list(kind.values)}
    return {"type": "integer" if type(kind.low) is int else "number", "from": kind.low, "to": kind.high}


def range_of(seeds: int) -> tuple[int, ...]:
    return tuple(range(seeds))


def describe() -> list[dict[str, Any]]:
    """What the model sees of each program."""
    return [{"name": name, "what": LINES[name],
             "inputs": {key: values_of(kind) for key, kind in known.inputs.items()},
             "required": list(known.required), "seeds": f"{SEEDS[0]} to {SEEDS[1]}" if known.seeded else 0}
            for name, known in PROGRAMS.items()]
