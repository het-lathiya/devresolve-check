"""One real search, step by step, for the website.

The steps are those of the deterministic fixed tool order with 20 verifier runs. Nothing is written by hand: the notes
name what changed from the first input, and the verifier gives every verdict.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.registry.site import TRACE, SearchTrace
from devresolve.search.methods import search
from devresolve.search.pairs import PAIRS
from devresolve.search.session import Budget, Session, view_of
from devresolve.search.verifier import PairVerifier
from evals.search_study.freeze import SECONDS, StudyError, frozen

METHOD, BUDGET = "fixed-tool-order", 20
ANSWERS = {"different": "The results differ.", "equal": "Both versions agree.", "undecided": "No decision was possible."}


def flat(given: dict[str, Any]) -> dict[str, Any]:
    return {**{name: value for name, value in given.items() if name != "parameters"}, **given["parameters"]}


def changes(first: dict[str, Any], given: dict[str, Any]) -> str:
    """What this input changes in the first one, in words."""
    before, after = flat(first), flat(given)
    changed = [f"{name} = {json.dumps(after[name])}" for name in after if after[name] != before[name]]
    if not changed:
        return "Start with the middle value of every setting."
    if len(changed) > 3:
        return "Continue with random values for all settings."
    return f"Change one thing: {changed[0]}." if len(changed) == 1 else f"Change {', '.join(changed)}."


def trace(name: str, check: Any) -> SearchTrace:
    """Search one study pair. check(pair, input) is the verifier."""
    pair = PAIRS.get(name)
    if pair is None or pair.toy:
        raise StudyError("The trace needs a pair of the study.")
    steps: list[dict[str, Any]] = []

    def add(action: str, note: str, given: dict[str, Any] | None = None, verdict: str | None = None) -> None:
        steps.append({"number": len(steps) + 1, "action": action, "input": given, "verdict": verdict, "note": note})

    view = view_of(pair)

    def look_up() -> dict[str, Any] | None:
        found = view.look_up()
        add("look_up", f"Read the catalog entry about {found['symbol']}. It names the setting {found['parameter']}."
            if found else "The catalog has no entry for this pair.")
        return found

    session = Session(pair.space, partial(check, name), Budget(BUDGET, SECONDS))
    outcome = search(METHOD, replace(view, look_up=look_up), session)
    for given, checked in session.log:
        add("try_input", f"{changes(session.log[0][0], given)} {ANSWERS[checked.state]}", given, checked.verdict)
    add("stop", outcome.text)
    return SearchTrace.model_validate_json(json.dumps({
        "system": f"search-{METHOD}", "system_type": "deterministic", "pair": name, "old_call": pair.old,
        "new_call": pair.new, "budget": BUDGET, "runs_used": outcome.runs, "outcome": outcome.text,
        "command": ["python", "-m", "evals.search_study", "trace", "--pair", name], "steps": steps}))


def write_trace(name: str, path: Path = TRACE) -> SearchTrace:
    frozen()
    with PairVerifier() as verifier:
        found = trace(name, verifier.check)
    replace_file(path, (json.dumps(found.model_dump(mode="json"), indent=1) + "\n").encode("ascii"))
    return found
