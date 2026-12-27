"""The main rival: the tools of the agent in one fixed order, without a model.

It searches the documentation, takes the first program that can call the name in the code, runs it on both versions and
turns the result into an answer. It reads the code as text and never runs it.
"""

from __future__ import annotations

import ast
from time import perf_counter
from typing import Any

from devresolve.agent.answers import SAME, UNKNOWN, VERDICTS
from devresolve.agent.comparing import Comparer
from devresolve.agent.documents import Documentation, code_query
from devresolve.agent.programs import PROGRAMS
from devresolve.catalog.schema import PRIOR, TARGET
from devresolve.verifier.registry import Choice

CHANGES, FAILS = VERDICTS[:2]
SEEDS = 60
SECONDS = 120.0
# These programs call one name, so no input of theirs says which.
ONE_NAME = {"one-hot-encoder": "OneHotEncoder", "adaboost-classifier": "AdaBoostClassifier", "mds": "MDS",
            "noisy-line": "SGDRegressor", "noisy-line-one-state": "SGDRegressor"}


def name_input(program: str) -> str | None:
    """The input that says which name the program calls."""
    return next((name for name in ("estimator", "call") if name in PROGRAMS[program].inputs), None)


def names_of(program: str) -> tuple[str, ...]:
    """Every scikit-learn name that a program can call."""
    given = name_input(program)
    return PROGRAMS[program].inputs[given].values if given else (ONE_NAME[program],)


def read_call(code: str) -> tuple[str | None, dict[str, Any]]:
    """The first called scikit-learn name and the arguments whose value stands in the code."""
    tree = ast.parse(code)
    known = {item.asname or item.name: item.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
             and (node.module or "").split(".")[0] == "sklearn" for item in node.names}
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and node.func.id in known]
    if not calls:
        return None, {}
    first = min(calls, key=lambda node: (node.lineno, node.col_offset))
    return known[first.func.id], {item.arg: item.value.value for item in first.keywords
                                  if item.arg and isinstance(item.value, ast.Constant)}


def inputs_for(program: str, name: str, given: dict[str, Any]) -> dict[str, Any]:
    """The arguments of the code where the program takes them, and the first allowed value for what must be set."""
    known = PROGRAMS[program]
    result = {key: value for key, value in given.items() if key in known.inputs and known.inputs[key].accepts(value)}
    if chosen := name_input(program):
        result[chosen] = name
    for key in known.required:
        if key not in result:
            kind = known.inputs[key]
            result[key] = kind.values[0] if isinstance(kind, Choice) else kind.low
    return result


def verdict_of(result: dict[str, Any]) -> str:
    if "error" in result[TARGET] and "error" not in result[PRIOR] and "problem" not in result[PRIOR]:
        return FAILS
    return {"no": CHANGES, "yes": SAME}.get(result["agree"], UNKNOWN)


def compared(code: str, comparer: Comparer, *, literally: bool = False) -> dict[str, Any]:
    """`literally` leaves out the arguments of the code. It is counted beside the rival, only as a note."""
    name, given = read_call(code)
    program = next((item for item in PROGRAMS if name in names_of(item)), None)
    if program is None:
        return {"verdict": UNKNOWN, "comparison": None}
    inputs = inputs_for(program, name, {} if literally else given)
    result = comparer.run(program, inputs, SEEDS if PROGRAMS[program].seeded else 0, SECONDS)
    return {"verdict": verdict_of(result), "comparison": result}


def answer(code: str, documentation: Documentation, comparer: Comparer) -> dict[str, Any]:
    started = perf_counter()
    query = code_query(code)
    searches = [{"query": query, "version": version,
                 "passages": [item["id"] for item in documentation.search(query, version)]} for version in (PRIOR, TARGET)]
    found = compared(code, comparer)
    return {**found, "searches": searches, "seconds": round(perf_counter() - started, 2),
            "literally": compared(code, comparer, literally=True)}
