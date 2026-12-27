"""Let the small local model choose the input values, on the frozen pairs and with the budgets of the other methods.

    python -m evals.search_study.local_model freeze
    python -m evals.search_study.local_model run --minutes 5       (again until nothing is left)
    python -m evals.search_study.local_model score --records FILE

`run` needs the environment and the weights of `src/devresolve/local_model` and both environments of the verifier.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
import sys
from time import monotonic
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import read_json
from devresolve.catalog.schema import digest
from devresolve.contracts import ROOT, CaseResult, RunRecord, new_record
from devresolve.local_model import prompts
from devresolve.local_model.proposing import MOST_TOKENS, LocalProposer, OneAnswer
from devresolve.local_model.weights import ModelError, settings
from devresolve.local_model.writer import NUMBERS, THREADS
from devresolve.registry.source import source_settings
from devresolve.search.agent import run_agent
from devresolve.search.pairs import PAIRS
from devresolve.search.session import Budget, Outcome, catalog
from devresolve.search.verifier import Checked, PairVerifier
from devresolve.verifier.runner import VerifierError
from evals.search_study import freeze as study
from evals.search_study.freeze import HERE, SECONDS, StudyError, code_hash, load_labels
from evals.search_study.study import IMPORTED, case_of, shares

FREEZE, RESULTS = HERE / "local_model_freeze.json", HERE / "local_model_results.json"
# Ignored by Git. It holds the text of every answer.
SEARCHES = ROOT / "data" / "generated" / "local_model" / "search.jsonl"
# The model needs about a minute for one search, so the larger budgets were left out before any result was seen.
BUDGETS = (5,)
PROVIDER_SECONDS, TOKENS = 60.0, 200_000
SYSTEMS = {"search-local-model": prompts.SEARCH, "search-local-model-one-answer": prompts.SEARCH_ONCE}
CODE = ("src/devresolve/local_model/writer.py", "src/devresolve/local_model/proposing.py",
        "src/devresolve/local_model/weights.py", "src/devresolve/local_model/prompts.py", "src/devresolve/search/agent.py",
        "evals/search_study/local_model.py")
FAULTS = ("invalid_output", "refused", "timeout", "unsupported_field", "unknown_tool", "over_budget", "provider_error")


def current() -> dict[str, Any]:
    return {"study": study.frozen()[1], "budgets": list(BUDGETS), "budget_seconds": SECONDS,
            "model_seconds": PROVIDER_SECONDS, "tokens": TOKENS, "most_tokens": MOST_TOKENS, "model": settings(),
            "numbers": NUMBERS, "threads": THREADS, "choice_of_words": "always the likeliest next word",
            "prompts": {name: prompts.prompt(name).hash for prompt in SYSTEMS.values()
                        for name in (prompt, f"{prompt}-example")},
            "code": {name: code_hash(name) for name in CODE}}


def freeze() -> str:
    content = {"frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "content": current()}
    try:
        with FREEZE.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(content, indent=1) + "\n")
    except FileExistsError:
        raise StudyError("The study of the local model is frozen already.") from None
    return digest(content["content"])


def frozen() -> tuple[str, str]:
    if not FREEZE.is_file():
        raise StudyError("The study of the local model is not frozen yet.")
    saved, found = read_json(FREEZE), current()
    changed = sorted(name for name in {*saved["content"], *found} - {"code"} if saved["content"].get(name) != found.get(name))
    if changed:
        raise StudyError(f"Changed since the freeze: {', '.join(changed)}.")
    return saved["frozen_at"], digest(saved["content"])


def search_once(system: str, pair: str, runs: int, writer: Any,
                check: Callable[[str, dict[str, Any]], Checked]) -> dict[str, Any]:
    """One search with everything that has to be counted. The verifier alone says whether results differ."""
    inner = LocalProposer(writer, prompts.search_turns(SYSTEMS[system]))
    tried: list[str] = []

    def checked(given: dict[str, Any]) -> Checked:
        tried.append(json.dumps(given, sort_keys=True))
        return check(pair, given)

    started = monotonic()
    result = run_agent(pair, inner if system == "search-local-model" else OneAnswer(inner), checked,
                       Budget(runs, SECONDS, TOKENS), provider_seconds=PROVIDER_SECONDS)
    return {"system": system, "pair": pair, "budget": runs, "state": result.state, "tries": result.search.runs,
            "undecided": result.search.undecided, "verdict": result.search.verdict, "found": result.search.found,
            "repeated_tries": len(tried) - len(set(tried)), "look_ups": result.look_ups,
            "question": result.question is not None, "failures": list(result.failures),
            "seconds": round(monotonic() - started, 1), "calls": [
                {"problem": call.problem, "ended": call.reply.ended, "tokens_in": call.reply.tokens_in,
                 "tokens_out": call.reply.tokens_out, "seconds": round(call.reply.seconds, 2), "text": call.reply.text}
                for call in inner.calls]}


def key(row: dict[str, Any]) -> tuple[str, int, str]:
    return row["system"], row["budget"], row["pair"]


def plan() -> list[tuple[str, int, str]]:
    return [(system, runs, label.pair) for runs in BUDGETS for system in SYSTEMS for label in load_labels()]


def saved_searches(freeze_digest: str, path: Path = SEARCHES) -> dict[tuple[str, int, str], dict[str, Any]]:
    if not path.is_file():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {key(row): row for row in rows if row["freeze"] == freeze_digest}


def run(minutes: float, show: Callable[[str], None] = print) -> int:
    from devresolve.local_model.writer import Writer

    _, freeze_digest = frozen()
    done = saved_searches(freeze_digest)
    left = [step for step in plan() if step not in done]
    if left:
        end, writer = monotonic() + 60 * minutes, Writer()
        SEARCHES.parent.mkdir(parents=True, exist_ok=True)
        with PairVerifier() as verifier, SEARCHES.open("a", encoding="utf-8", newline="\n") as stream:
            while left and monotonic() < end:
                system, runs, pair = left.pop(0)
                row = {"freeze": freeze_digest, **search_once(system, pair, runs, writer, verifier.check)}
                stream.write(json.dumps(row) + "\n")
                stream.flush()
    show(f"{len(plan()) - len(left)} of {len(plan())} searches are saved.")
    return len(left)


def counted(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Every kind of fault on its own. The loop names two faults alike, so the finer name of the provider counts."""
    rows = list(rows)
    calls = [call for row in rows for call in row["calls"]]
    finer = Counter(call["problem"] for call in calls if call["problem"])
    # The loop asks a second time after a fault, but the one answer is only repeated then. It is one fault.
    loop = Counter(kind for row in rows for kind in (
        row["failures"][:1] if row["system"] == "search-local-model-one-answer" else row["failures"]))
    loop["invalid_output"] -= finer["unsupported_field"]
    seconds = [call["seconds"] for call in calls]
    return {**{name: finer[name] if name == "unsupported_field" else loop[name] for name in FAULTS},
            "calls": len(calls), "failed_searches": sum(row["state"] in FAULTS for row in rows),
            "repeated_tries": sum(row["repeated_tries"] for row in rows), "tries": sum(row["tries"] for row in rows),
            "undecided": sum(row["undecided"] for row in rows), "look_ups": sum(row["look_ups"] for row in rows),
            "questions": sum(row["question"] for row in rows),
            "seconds_per_call": median(seconds) if seconds else None,
            "seconds_per_search": median(row["seconds"] for row in rows),
            "seconds_total": round(sum(row["seconds"] for row in rows), 1)}


def cases(rows: dict[tuple[str, int, str], dict[str, Any]], system: str, runs: int) -> list[CaseResult]:
    """A failed search keeps its own name and counts as not found, so a failure never improves a share."""
    result = []
    for label in load_labels():
        row = rows[system, runs, label.pair]
        outcome = Outcome(row["state"], row["tries"], row["undecided"], row["found"],
                          row["verdict"] if row["state"] == "found" else None)
        found = case_of(label, None, outcome)
        result.append(found.model_copy(update={"values": {
            **found.values, "calls": len(row["calls"]), "repeated-tries": row["repeated_tries"]}}))
    return result


def score(records: Path | None) -> dict[str, Any]:
    frozen_at, freeze_digest = frozen()
    if RESULTS.exists():
        raise StudyError("The searches were scored already. The first score is not replaced.")
    rows = saved_searches(freeze_digest)
    missing = [step for step in plan() if step not in rows]
    if missing:
        raise StudyError(f"{len(missing)} searches are missing. Run the model first.")
    made: list[RunRecord] = []
    result: dict[str, Any] = {"frozen_at": frozen_at, "freeze": freeze_digest, "model": settings(), "numbers": NUMBERS,
                              "budgets": list(BUDGETS), "rows": []}
    for runs in BUDGETS:
        for system, prompt in SYSTEMS.items():
            found = cases(rows, system, runs)
            counts = counted(row for name, row in rows.items() if name[:2] == (system, runs))
            record = new_record(
                command=("python", "-m", "evals.search_study.local_model", "run"), data_hash=study.frozen()[1],
                configuration={
                    **source_settings(*IMPORTED, "src/devresolve/local_model", "src/devresolve_server"),
                    "data_name": "search-pairs", "catalog_digest": catalog().digest, "freeze_digest": freeze_digest,
                    "frozen_at": frozen_at, "budget_runs": runs, "budget_seconds": SECONDS, **settings(),
                    "numbers": NUMBERS, "prompt_name": prompt, "prompt_hash": prompts.prompt(prompt).hash,
                    **{f"count_{name}": value for name, value in counts.items()}},
                seed=None, system=system, system_type="local_model", metrics=shares(found), cases=found)
            made.append(record)
            result["rows"].append({"system": system, "budget": runs, "run_id": record.run_id, "counts": counts, "pairs": {
                case.case: {"state": case.outcome, "tries": case.values["tries"],
                            "hit": case.values.get("found", case.values.get("false-alarm")),
                            "verdict": case.values["verdict"]} for case in found}})
    if records:
        replace_file(records, (json.dumps([item.model_dump(mode="json") for item in made], indent=1) + "\n").encode())
    replace_file(RESULTS, (json.dumps(result, indent=1) + "\n").encode("ascii"))
    return result


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.search_study.local_model", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze", help="write the budgets and all hashes once")
    commands.add_parser("run", help="make the missing searches").add_argument("--minutes", type=float, default=5.0)
    commands.add_parser("score", help="score the saved searches once").add_argument("--records", type=Path)
    options = parser.parse_args(arguments)
    try:
        if options.command == "freeze":
            print(f"Frozen with digest {freeze()}.")
        elif options.command == "run":
            run(options.minutes)
        else:
            for row in score(options.records)["rows"]:
                print(row["system"], row["budget"], sum(bool(item["hit"]) for item in row["pairs"].values()))
    except (StudyError, ModelError, VerifierError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
