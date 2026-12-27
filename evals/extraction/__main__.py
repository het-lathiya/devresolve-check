"""Run the rules on release notes, compare the records with the inventory, and count the runs on validation notes."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import SOURCE, read_json
from devresolve.catalog.schema import digest
from devresolve.changelog.dataset import ChangelogError, content_digest, load_entries
from devresolve.contracts import ROOT, ReleaseEntry, RunRecord, new_record
from devresolve.extraction.prompts import load_prompt
from devresolve.extraction.rules import extract, rules_hash
from devresolve.registry.source import source_settings

from .local_page import local_section
from .scoring import COMPARED, Pair, record_share, share, summary

FOLDER = Path(__file__).resolve().parent
FROZEN = FOLDER / "frozen.json"
RESULTS = FOLDER / "results.md"
# Written by the score command of `local_model.py`. The page shows it when it exists.
LOCAL = FOLDER / "local_model_results.json"
# Ignored by Git. Every run on the validation notes leaves one line.
RUNS = ROOT / "data" / "generated" / "extraction" / "validation_runs.jsonl"
SCOPE = ("src/devresolve/extraction", "src/devresolve/changelog", "src/devresolve/catalog/schema.py",
         "src/devresolve/catalog/loader.py", "src/devresolve/catalog/files.py", "src/devresolve/contracts.py",
         "src/devresolve/registry/source.py", "evals/extraction", "src/devresolve_server/generation_provider.py",
         "src/devresolve_server/investigation_schemas.py")
CHANGES = ("parameter_added", "parameter_removed", "default_changed", "kind_changed", "position_changed", "name_added",
           "name_removed", "name_deprecated", "alias_added", "alias_removed")
LIST_LIMIT = 40


class NotFrozen(ValueError):
    """The validation notes stay unread until the rules and the measures are frozen."""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def current() -> dict[str, str]:
    """The rules, and the definitions by which they are judged."""
    # The package had another name when these files were frozen.
    folder = ROOT / "src" / "devresolve" / "extraction"
    first, second, measures = (
        path.read_bytes().replace(b"\r\n", b"\n").replace(b"devresolve.", b"backend" b".local.")
        for path in (folder / "rules.py", folder / "schema.py", FOLDER / "scoring.py"))
    return {"rules": sha256(first + second).hexdigest(), "measures": sha256(measures).hexdigest()}


def freeze(path: Path = FROZEN) -> dict[str, Any]:
    content = {**current(), "written_on": "training notes of 0.20 to 1.3", "frozen_at": now()}
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(content, indent=1) + "\n")
    except FileExistsError:
        raise NotFrozen("The rules are frozen already. The first freeze is not replaced.") from None
    return content


def require_frozen(path: Path = FROZEN) -> dict[str, Any]:
    if not path.is_file():
        raise NotFrozen("Freeze the rules before the validation notes are read.")
    frozen = read_json(path)
    if {key: frozen.get(key) for key in ("rules", "measures")} != current():
        raise NotFrozen("The rules or the measures changed after the freeze.")
    return frozen


def candidates() -> list[dict[str, Any]]:
    return read_json(SOURCE / "candidates.json")["candidates"]


def score(part: str) -> tuple[list[ReleaseEntry], dict[str, Any]]:
    entries = load_entries((part,))
    return entries, summary(entries, [extract(entry) for entry in entries], candidates())


def slices(pairs: Sequence[Pair]) -> dict[str, list[Pair]]:
    result = {"all": list(pairs), "about:parameter": [pair for pair in pairs if pair.candidate["parameter"]],
              "about:name": [pair for pair in pairs if not pair.candidate["parameter"]]}
    return result | {f"change:{change}": found for change in CHANGES
                     if (found := [pair for pair in pairs if pair.candidate["change"] == change])}


def cases(pairs: Sequence[Pair]) -> list[dict[str, Any]]:
    result = []
    for pair in pairs:
        values: dict[str, Any] = {"change": pair.candidate["change"],
                                  "about": "parameter" if pair.candidate["parameter"] else "name"}
        for name in COMPARED:
            state, key = pair.fields[name], name.replace("_", "-")
            values[f"{key}-state"] = state.replace("_", "-")
            values[f"{key}-precision"] = int(state == "match") if state in ("match", "mismatch") else None
            values[f"{key}-coverage"] = int(state == "match") if state != "not_comparable" else None
        values["record-precision"] = int(pair.record == "exact") if pair.record != "missing" else None
        values["record-coverage"] = int(pair.record == "exact")
        result.append({"case": f"{pair.entry.id}:{pair.candidate['id']}", "family": pair.entry.duplicate_group,
                       "outcome": pair.record, "correct": pair.record == "exact", "values": values})
    return result


def metrics(pairs: Sequence[Pair]) -> list[dict[str, Any]]:
    result = []
    for label, found in slices(pairs).items():
        for kind in ("precision", "coverage"):
            counts = {name.replace("_", "-"): share(found, name, kind) for name in COMPARED}
            counts["record"] = record_share(found, kind)
            result += [{"name": f"{name}-{kind}", "slice": label, "kind": "share", "numerator": top,
                        "denominator": bottom} for name, (top, bottom) in counts.items()]
    return result


def run_record(part: str, entries: Sequence[ReleaseEntry], result: dict[str, Any]) -> RunRecord:
    prompt = load_prompt()
    counts = {key: value for key, value in result.items() if isinstance(value, int)}
    return new_record(
        command=["python", "-m", "evals.extraction", "score", "--part", part], seed=None, system="release-note-rules",
        system_type="deterministic",
        data_hash=digest({"notes": content_digest(entries), "candidates": digest(candidates())}),
        configuration={**source_settings(*SCOPE), "part": part, "rules_hash": rules_hash(),
                       **{f"count_{key}": value for key, value in counts.items()},
                       **{f"filled_{key}": value for key, value in result["filled"].items()},
                       # The prompt for a later model. No model was asked in this run.
                       "prepared_prompt": f"{prompt.name}:{prompt.hash}"},
        metrics=metrics(result["pairs"]), cases=cases(result["pairs"]))


def fraction(pair: tuple[int, int]) -> str:
    return f"{pair[0]}/{pair[1]}" + (f" = {pair[0] / pair[1]:.3f}" if pair[1] else "")


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(row) + " |" for row in (header, ["---"] * len(header), *rows)] + [""]


def render(result: dict[str, Any], frozen: dict[str, Any]) -> str:
    pairs = result["pairs"]
    local = read_json(LOCAL) if LOCAL.is_file() else None
    count = lambda name, state: str(sum(pair.fields[name] == state for pair in pairs))
    fields = [[name.replace("_", " "), fraction(share(pairs, name, "precision")),
               fraction(share(pairs, name, "coverage")), count(name, "missing"), count(name, "not_comparable")] for name in COMPARED]
    fields.append(["version", "", "", "", str(len(pairs))])
    whole = [[label, str(len(found)), *(fraction(record_share(found, kind)) for kind in ("precision", "coverage"))]
             for label, found in slices(pairs).items()]
    wrong = [pair for pair in pairs if pair.record == "mismatch"]
    listed = [[pair.entry.id, pair.candidate["id"], ", ".join(name.replace("_", " ") for name in COMPARED
                                                              if pair.fields[name] == "mismatch")] for pair in wrong]
    return "\n".join([
        "# Rules on the validation notes", "",
        "Written by `python -m evals.extraction score --part validation --write-results`. Do not edit this file by hand.", "",
        "The comparison uses the inventory of both versions. It is not an independent label of the notes. The README "
        "defines every count.", "",
        f"- Rules frozen at {frozen['frozen_at']}: `{frozen['rules']}`", f"- Measures: `{frozen['measures']}`",
        f"- Notes: {result['notes']}, with at least one record: {result['notes_with_a_record']}, records: {result['records']}",
        "- Filled fields: " + ", ".join(f"{name.replace('_', ' ')} {number}" for name, number in result["filled"].items()),
        f"- Notes that name at least one difference of the inventory: {result['notes_with_a_pair']}, pairs: {len(pairs)}",
        f"- Records whose symbol and parameter are no difference in the inventory, so not comparable: "
        f"{result['records_without_counterpart']} of {result['records_after_base']}", "",
        "## By field", "", *table(["Field", "Precision", "Coverage", "Missing", "Not comparable"], fields),
        "## By record", "", *table(["Pairs", "Number", "Exact of the found records", "Exact of all pairs"], whole),
        "## Mismatches", "",
        *(table(["Note", "Difference", "Field"], listed[:LIST_LIMIT]) if listed else ["None.", ""]),
        *([f"{len(listed) - LIST_LIMIT} more are not listed.", ""] if len(listed) > LIST_LIMIT else []),
        "## Other systems", "",
        *table(["System", "Result"], [["scripted provider", "only the path is tested, no score"],
                                      ["local model", "see below" if local else "not measured"],
                                      ["hosted model", "not measured"]]),
        *(local_section(local) if local else []),
    ])


def shown(result: dict[str, Any]) -> dict[str, Any]:
    pairs = result["pairs"]
    return {**{key: value for key, value in result.items() if key != "pairs"}, "pairs": len(pairs),
            "fields": {name: {"precision": share(pairs, name, "precision"), "coverage": share(pairs, name, "coverage")}
                       for name in COMPARED},
            "records_exact": {"precision": record_share(pairs, "precision"), "coverage": record_share(pairs, "coverage")}}


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.extraction", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze", help="write the hash of the rules and measures once")
    command = commands.add_parser("score", help="run the rules and print counts")
    command.add_argument("--part", choices=("train", "validation"), required=True)
    command.add_argument("--records", type=Path, help="also write a JSON array of run records")
    command.add_argument("--write-results", action="store_true", help="write the tracked page, validation only")
    options = parser.parse_args(arguments)
    try:
        if options.command == "freeze":
            print(json.dumps(freeze(), indent=1))
            return 0
        if options.write_results and options.part != "validation":
            parser.error("the tracked page covers the validation notes only")
        frozen = require_frozen() if options.part == "validation" else {}
        if options.part == "validation":
            # Before the notes are read, so that no run stays unseen.
            RUNS.parent.mkdir(parents=True, exist_ok=True)
            with RUNS.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps({"time": now(), "rules": frozen["rules"]}) + "\n")
        entries, result = score(options.part)
        if options.records:
            record = run_record(options.part, entries, result)
            content = json.dumps([record.model_dump(mode="json")], indent=1) + "\n"
            replace_file(options.records, content.encode("utf-8"))
        if options.write_results:
            replace_file(RESULTS, render(result, frozen).encode("utf-8"))
    except (NotFrozen, ChangelogError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(shown(result), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
