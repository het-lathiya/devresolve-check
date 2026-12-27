"""Run one reviewed program on both versions and tell what each side gave.

The rule of the verifier decides whether the two sides agree. The model gets that one word and the values. Our verdict
word, the changed defaults and the reasons stay here, because they would give the answer away.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import LOCAL_PATH, PRIOR, TARGET, digest
from devresolve.verifier.comparisons import SOLVER
from devresolve.verifier.registry import code_hash
from devresolve.verifier.rules import TOLERANCES, UNUSABLE, compare
from devresolve.verifier.runner import Side, VerifierError, run_side

from .programs import PROGRAMS, check, range_of

VERSIONS = (PRIOR, TARGET)
AGREE = {"same_on_tested_inputs": "yes", "same_after_alignment": "yes", "within_random_variation": "by_chance",
         "changed_default": "no", "behaviour_change": "no", "breaks": "no", "unresolved": "not_decided"}
SHOWN = 5
RunSide = Callable[[str, str, dict[str, Any], tuple[int, ...], float], Side]


def key_of(program: str, inputs: dict[str, Any], seeds: int) -> str:
    """The hash of the call. The code of the program is a part of it, so an old result is never used for new code."""
    return digest({"program": program, "inputs": inputs, "seeds": seeds, "code": code_hash(program)})


def tolerance_of(program: str, inputs: dict[str, Any], rule: str) -> dict[str, float]:
    """The usual limits. The two solvers of the linear support vector machines get the wider ones of the verifier."""
    solver = str(inputs.get("estimator", "")).startswith("Linear")
    return {**TOLERANCES[rule], **(SOLVER if solver else {})}


def short(value: Any) -> Any:
    """Eight digits, and NaN or an infinity as a word."""
    if isinstance(value, dict):
        return value["nonfinite"]
    return float(f"{value:.8g}") if isinstance(value, float) else value


def spread(values: list[Any]) -> dict[str, Any]:
    finite = [value for value in values if type(value) in (int, float)]
    if not finite:
        return {}
    centre = math.fsum(finite) / len(finite)
    return {"mean": short(centre), "lowest": short(min(finite)), "highest": short(max(finite))}


def summary(item: dict[str, Any]) -> Any:
    """A few numbers instead of a whole table. A changed type or shape stays visible."""
    if item["kind"] == "scalar":
        return {"type": item["type"], "value": short(item["value"])}
    if item["kind"] == "samples":
        return {"seeds": len(item["values"]), **spread(item["values"])}
    # The numbers of clusters are names, so a mean of them says nothing.
    more = {"names_of_groups_are_free": True} if item.get("align") == "grouping" else spread(item["values"])
    return {"type": item["container"], "dtype": item["dtype"], "shape": item["shape"],
            "first": [short(value) for value in item["values"][:SHOWN]], **more}


def shown(result: dict[str, Any]) -> dict[str, Any]:
    if result["outcome"] in UNUSABLE:
        return {"problem": result["outcome"]}
    if result["outcome"] == "error":
        words = result["error"]["message"]
        return {"error": {"type": result["error"]["type"],
                          "message": "(left out, it holds a local path)" if LOCAL_PATH.search(words) else words}}
    return {"values": {name: summary(item) for name, item in result["observations"].items()}}


def agreement(found: dict[str, Any]) -> str:
    """Values that agree beside a new warning still agree, or differ by chance alone."""
    if found["verdict"] == "warns":
        levels = {item["level"] for item in found.get("outputs", {}).values()}
        return "by_chance" if "random" in levels else "yes"
    return AGREE[found["verdict"]]


class Comparer:
    """The same call on both versions. A finished comparison is saved by its hash and is never repeated."""

    def __init__(self, folder: Path | None = None, side: RunSide = run_side):
        self.folder, self.side = folder, side

    def run(self, program: str, inputs: dict[str, Any], seeds: int, seconds: float) -> dict[str, Any]:
        return self.timed(program, inputs, seeds, seconds)[0]

    def timed(self, program: str, inputs: dict[str, Any], seeds: int, seconds: float) -> tuple[dict[str, Any], float]:
        """The result and the seconds of its run. A saved result keeps its time, so a restart gives nobody more."""
        check(program, inputs, seeds)
        key = key_of(program, inputs, seeds)
        request = {"id": f"run-{key[:8]}", "program": program, "inputs": inputs, "seeds": seeds}
        if saved := self.saved(key, request):
            return saved["result"], saved["seconds"]
        started = perf_counter()
        with ThreadPoolExecutor(2) as threads:
            sides = list(threads.map(lambda version: self.side(version, program, inputs, range_of(seeds), seconds),
                                     VERSIONS))
        self.require_equal_environments(sides)
        rule = "paired-seeds" if PROGRAMS[program].seeded else "deterministic"
        found = compare(rule, sides[0].result, sides[1].result, tolerance_of(program, inputs, rule))
        result = {**request, "agree": agreement(found),
                  **{version: shown(side.result) for version, side in zip(VERSIONS, sides)}}
        taken = round(perf_counter() - started, 3)
        # A side that ran out of time or crashed may finish another time, so only two finished sides are kept.
        if self.folder and not any("problem" in result[version] for version in VERSIONS):
            self.folder.mkdir(parents=True, exist_ok=True)
            replace_file(self.folder / f"{key}.json",
                         (json.dumps({"result": result, "seconds": taken}, allow_nan=False) + "\n").encode("ascii"))
        return result, taken

    def saved(self, key: str, request: dict[str, Any]) -> dict[str, Any] | None:
        path = self.folder / f"{key}.json" if self.folder else None
        if path is None or not path.is_file():
            return None
        try:
            found = json.loads(path.read_text(encoding="ascii"))
            fits = {name: found["result"][name] for name in request} == request and type(found["seconds"]) is float
        except (ValueError, KeyError, TypeError):
            return None
        return found if fits else None

    @staticmethod
    def require_equal_environments(sides: list[Side]) -> None:
        others = [{name: value for name, value in side.environment.items() if name != "scikit_learn"}
                  for side in sides if side.environment]
        if len(others) == 2 and others[0] != others[1]:
            raise VerifierError("The environments differ in more than scikit-learn.")
