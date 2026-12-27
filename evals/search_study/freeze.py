"""The frozen part of the study: pairs with their labels, input lists, budgets, seeds and code.

The freeze file is written once, before the first study run. Every run compares itself with it and
refuses to start after a change.
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import SOURCE, check_runs, load_run, read_json
from devresolve.catalog.schema import Catalog, RunId, Strict, Text, digest
from devresolve.contracts import ROOT
from devresolve.search import session
from devresolve.search.methods import LISTS, METHODS, SEEDED
from devresolve.search.pairs import PAIRS
from devresolve.search.schema import check_input, describe
from devresolve.search.session import catalog, view_of

HERE = Path(__file__).resolve().parent
LABELS, FREEZE = HERE / "pairs.json", HERE / "freeze.json"
# The catalog grows after the study. The study keeps reading the one that it was frozen with.
FROZEN_CATALOG = HERE / "frozen_catalog.json"
BUDGETS = (5, 20, 50)
SECONDS = 120.0
SEEDS = tuple(range(10))
# Whatever can change which inputs are tried or what the verifier says about them.
CODE = tuple(f"src/devresolve/search/{name}.py" for name in (
    "schema", "pairs", "tables", "calls", "worker", "verifier", "session", "methods")) + (
    "src/devresolve/verifier/rules.py", "src/devresolve/verifier/values.py", "src/devresolve/verifier/fixtures/support.py",
    "evals/search_study/requirements.txt")


def frozen_catalog() -> Catalog:
    """The catalog of the freeze. Its runs are still in the shared folder, because no saved run is ever removed."""
    found = Catalog.model_validate_json(json.dumps(read_json(FROZEN_CATALOG)))
    for entry in found.entries:
        if entry.run_ids:
            check_runs(entry, [load_run(SOURCE / "runs", run_id) for run_id in entry.run_ids])
    return found


# The code of the session is frozen too, so its loader is replaced here and not changed there.
session.load_catalog = frozen_catalog


class StudyError(RuntimeError):
    """The study differs from its frozen form, or a needed part is missing."""


class Label(Strict):
    pair: str
    expected: Literal["differs", "equal"]
    # Which inputs show the difference, or why none should. No search method can see this.
    condition: Text
    # Saved runs of the pair's catalog entry behind the label.
    runs: tuple[RunId, ...] = Field(min_length=1)
    # One allowed input on which the verifier found the difference before the freeze.
    witness: dict[str, Any] | None

    @model_validator(mode="after")
    def supported(self):
        pair = PAIRS.get(self.pair)
        if pair is None or pair.toy:
            raise ValueError("A label belongs to a declared study pair.")
        if (self.witness is not None) != (self.expected == "differs"):
            raise ValueError("Exactly the differing pairs have a witness.")
        if self.witness is not None:
            check_input(pair.space, self.witness)
        entry = next((item for item in catalog().entries if item.id == pair.entry), None)
        if entry is None or (entry.status, entry.family) != ("verified", pair.family) or not (
                set(self.runs) <= set(entry.run_ids)):
            raise ValueError("A label cites saved runs of the verified entry of its pair.")
        return self


class Labels(Strict):
    labels: Annotated[tuple[Label, ...], Field(min_length=2)]

    @model_validator(mode="after")
    def complete(self):
        if sorted(label.pair for label in self.labels) != sorted(name for name, pair in PAIRS.items() if not pair.toy):
            raise ValueError("Every study pair has exactly one label.")
        return self


def load_labels() -> tuple[Label, ...]:
    return Labels.model_validate_json(json.dumps(read_json(LABELS))).labels


def code_hash(name: str) -> str:
    return sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def current() -> dict[str, Any]:
    labels = load_labels()
    return {
        "pairs": {label.pair: {"expected": label.expected, "label": digest(label.model_dump(mode="json")),
                               "schema": digest(describe(PAIRS[label.pair].space))} for label in labels},
        "lists": {method: {
            label.pair: digest(list(islice(LISTS[method](view_of(PAIRS[label.pair]), None), max(BUDGETS))))
            for label in labels} for method in METHODS if method not in SEEDED},
        "budgets": list(BUDGETS), "seconds": SECONDS, "seeds": list(SEEDS), "methods": list(METHODS),
        "code": {name: code_hash(name) for name in CODE}, "catalog": catalog().digest,
    }


def write_freeze() -> str:
    if FREEZE.exists():
        raise StudyError("The study is already frozen.")
    content = {"frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "content": current()}
    replace_file(FREEZE, (json.dumps(content, indent=1, sort_keys=True) + "\n").encode("ascii"))
    return digest(content["content"])


def frozen() -> tuple[str, str]:
    """The time and the digest of the freeze, after a check that nothing has changed since."""
    if not FREEZE.exists():
        raise StudyError("The study is not frozen yet.")
    saved, now = read_json(FREEZE), current()
    changed = sorted(name for name in {*saved["content"], *now} - {"code"} if saved["content"].get(name) != now.get(name))
    if changed:
        raise StudyError(f"Changed since the freeze: {', '.join(changed)}.")
    return saved["frozen_at"], digest(saved["content"])
