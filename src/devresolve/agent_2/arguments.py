"""Which programs can call the name in the code, and how the code fills their inputs.

A model names a program and the data. Everything else comes from the code. What a program cannot repeat exactly is
refused with a short reason, so a comparison never answers another question than the one that was asked.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from typing import Any

from devresolve.agent.comparing import Comparer
from devresolve.agent.programs import LINES, NUMBERS, PROGRAMS, SEEDS, values_of
from devresolve.verifier.registry import Refused
from evals.agent_study.fixed_order import name_input, names_of

from .call import Call, read_call

DATA = "data"
SEED = "random_state"
CLUSTERS = {"kmeans": {"separated": 4, "crowded": 15, "stretched": 6, "uniform": 8},
            "kinds-of-data": {"digits": 10, "wine_scaled": 3, "iris_scaled": 3, "breast_cancer": 2,
                              "breast_cancer_scaled": 2, "separable": 2, "overlapping": 4}}
# What a program passes to the call by itself. The code must say the same.
ALWAYS: dict[str, dict[str, Any]] = {
    "agglomerative": {"compute_distances": True}, "kmeans-blobs": {"n_clusters": 15},
    "adaboost-classifier": {"n_estimators": 30}}
# Arguments that hold rows, as the data do. Their values are never compared.
ROWS = {"sample_weight": "weighted"}
# A value of a program that is no value of scikit-learn. It stands for an array of the first rows.
NOT_FROM_CODE = {"init": "first_rows"}
METRICS = names_of("squared-error-metric")
# How the rows of each program are made, read from its code. No line says anything about a result.
MADE = {
    "squared-error-metric": {
        "one_output": "40 rows, one column of numbers from 0.5 to 20",
        "two_outputs": "40 rows, two columns of numbers, the second with larger errors",
        "above_minus_one": "4 values from -0.5 to 3, one of them below 0"},
    "kmeans": {
        "separated": "600 points in the plane around 4 centres that lie far apart",
        "crowded": "600 points in the plane around 15 centres that lie close together",
        "stretched": "600 points in the plane around 6 centres, one axis multiplied by 4 and the other by 0.5",
        "uniform": "400 points spread evenly over a square, without groups"},
    "adaboost-classifier": {
        "two_classes": "200 rows, 5 columns, 2 classes that overlap",
        "three_classes": "200 rows, 5 columns, 3 classes that overlap"},
    "linear-svm": {
        "tall": "200 rows, 5 columns, all columns on the same scale",
        "tall_unscaled": "200 rows, 5 columns, multiplied by 1, 10, 100, 1 and 50, then 20 is added to all",
        "wide": "30 rows, 60 columns, all columns on the same scale"},
    "robust-covariance": {
        "clean": "200 rows, 2 columns, without outliers", "contaminated": "200 rows, 2 columns, 20 of them outliers"},
    "kinds-of-data": {
        "digits": "load_digits, 1797 rows, 64 columns, 10 classes",
        "wine_scaled": "load_wine, 178 rows, 13 columns, 3 classes, columns scaled",
        "iris_scaled": "load_iris, 150 rows, 4 columns, 3 classes, columns scaled",
        "breast_cancer": "load_breast_cancer, 569 rows, 30 columns, 2 classes, columns not scaled",
        "breast_cancer_scaled": "load_breast_cancer, 569 rows, 30 columns, 2 classes, columns scaled",
        "separable": "made table, 366 rows, 10 columns, 2 classes with an empty band between them",
        "overlapping": "made table, 600 rows, 20 columns, 4 classes that overlap",
        "diabetes": "load_diabetes, 442 rows, 10 columns, columns as they ship",
        "diabetes_scaled": "load_diabetes, 442 rows, 10 columns, columns scaled",
        "exact_line": "made table, 400 rows, 10 columns, a linear target without noise",
        "curved": "made table, 400 rows, 40 columns, a target that is not linear, with noise"},
    "sgd-schedules": {
        "noisy": "standard normal columns. The 2 classes have random errors near their border. SGDOneClassSVM gets no classes",
        "clear": "the 2 classes lie apart, and 4 is added to the last column. SGDOneClassSVM gets no classes"}}
# The same for programs without a choice of data, where the line of version 1 leaves out how the rows are made.
OWN_ROWS = {
    "agglomerative": "normal columns with deviations 1, 2.5 and 4",
    "sgd": "standard normal columns. The target is a linear function of them with a random error of deviation 0.5, and "
           "SGDClassifier gets its sign. For SGDOneClassSVM 1.5 is added to every value, and there is no target",
    "mds": "standard normal columns",
    "noisy-line": "4 columns drawn evenly from -1 to 1. The error has deviation 0.5",
    "noisy-line-one-state": "4 columns drawn evenly from -1 to 1. The error has deviation 0.5"}


def always(program: str, name: str, data: Any) -> dict[str, Any]:
    if program in CLUSTERS and "means" in name.lower():
        return {"n_clusters": CLUSTERS[program].get(data)}
    return ALWAYS.get(program, {})


def places_of(name: str) -> int:
    """How many arguments without a name hold the data of the call."""
    return 2 if name in METRICS else 1 if name == "k_means" else 0


def fitting(call: Call) -> list[str]:
    """The programs that can call the name in the code."""
    return [program for program in PROGRAMS if call.name and call.name in names_of(program)]


def data_of(program: str, name: str) -> list[str]:
    """The data that a model can choose for this call."""
    if DATA not in PROGRAMS[program].inputs:
        return []
    values = list(PROGRAMS[program].inputs[DATA].values)
    if program == "kinds-of-data":
        values = [item for item in values if (item in NUMBERS) == (name in ("SGDRegressor", "LinearSVR"))]
    return values


def describe(call: Call) -> list[dict[str, Any]]:
    """What the model sees of each program that fits. Nothing here says anything about a result."""
    found = []
    for program in fitting(call):
        data = data_of(program, call.name)
        sets = {name: CLUSTERS[program] if program in CLUSTERS else value
                for name, value in always(program, call.name, None).items()}
        found.append({"name": program, "what": LINES[program], "inputs": {DATA: {item: MADE[program][item] for item in data}}
                      if data else "none, give {}",
                      **({"rows": OWN_ROWS[program]} if program in OWN_ROWS else {}),
                      **({"the program always sets": sets} if sets else {})})
    return found


def same(first: Any, second: Any) -> bool:
    """With their types, because 0 == False and 1 == 1.0 in Python."""
    return type(first) is type(second) and first == second


def filled(program: Any, given: Any, call: Call) -> dict[str, Any]:
    """The inputs of the program: the data of the model, and every argument of the code. Or a refusal."""
    if program not in fitting(call):
        raise Refused("No program with this name can call the scikit-learn name in the code.")
    known, data = PROGRAMS[program], data_of(program, call.name)
    if not isinstance(given, dict) or set(given) - ({DATA} if data else set()):
        raise Refused("The arguments of the call come from the code and cannot be given. " + (
            "The only input is data." if data else
            f"Program {program} has its own rows and takes no data. Call it again with \"inputs\": {{}}."))
    if data and given.get(DATA) not in data:
        raise Refused(f"Give the input data. Allowed: {json.dumps(data)}.")
    if call.problem:
        raise Refused(call.problem)
    if call.places != places_of(call.name):
        raise Refused("The code gives an argument without its name, and no program can take it.")
    inputs = {**({key: call.name} if (key := name_input(program)) else {}), **given}
    own, sets = set(inputs) | {DATA} | set(ROWS.values()), always(program, call.name, given.get(DATA))
    for name, value in sets.items():
        if name not in call.values or not same(call.values[name], value):
            raise Refused(f"Program {program} always sets {name} to {json.dumps(value)} here, and the code does not.")
    for name, value in call.values.items():
        if name in sets or (name == SEED and known.seeded and value is None):
            continue
        if name == SEED and known.seeded:
            raise Refused(f"Program {program} changes {SEED} with every seed, and the code has one fixed value.")
        if name in own or name not in known.inputs:
            raise Refused(f"Program {program} does not take the argument {name} of the code.")
        if not known.inputs[name].accepts(value) or name in NOT_FROM_CODE and same(
                value, NOT_FROM_CODE[name]):
            raise Refused(f"Program {program} does not take the value that the code gives to {name}.")
        inputs[name] = value
    for name, variable in call.open.items():
        if ROWS.get(name) in known.inputs:
            inputs[ROWS[name]] = True
        elif not (name == SEED and known.seeded and variable):
            raise Refused(f"The value of {name} does not stand in the call, so no program can repeat it.")
    if missing := [name for name in known.required if name not in inputs]:
        raise Refused(f"Program {program} needs the argument {missing[0]}, and the code does not give it.")
    return inputs


class FromCode:
    """The comparer of version 1 behind the arguments of the code. A model has no other way to a program."""

    def __init__(self, comparer: Comparer, code: str):
        self.comparer, self.call = comparer, read_call(code)

    def timed(self, program: Any, given: Any, _: int, seconds: float) -> tuple[dict[str, Any], float]:
        """The number of seeds of the call is not used. It is always the largest allowed one."""
        inputs = filled(program, given, self.call)
        return self.comparer.timed(program, inputs, SEEDS[1] if PROGRAMS[program].seeded else 0, seconds)


def not_in_code(program: str, inputs: dict[str, Any], code: str) -> list[str]:
    """The inputs of a comparison that are arguments of the call and do not stand in the code with this value."""
    call = read_call(code)
    own: Sequence[str | None] = (DATA, name_input(program) if program in PROGRAMS else None)
    rows = {given for name, given in ROWS.items() if name in {*call.values, *call.open}}
    return [name for name, value in inputs.items() if name not in own and not (
        (name in rows) == bool(value) if name in ROWS.values() else
        name in call.values and same(call.values[name], value))]
