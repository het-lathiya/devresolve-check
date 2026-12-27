"""Condense run records into the tracked summary and write the results page from it."""

from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import read_json
from devresolve.contracts import RunRecord
from devresolve.search.methods import METHODS, SEEDED
from devresolve.search.pairs import PAIRS
from evals.search_study.freeze import BUDGETS, HERE, SEEDS, StudyError, frozen, load_labels
from evals.search_study.machinery import SCRIPTS

SUMMARY, PAGE = HERE / "results.json", HERE / "results.md"
# Written by the score command of the local model. The page shows it when it exists.
LOCAL = HERE / "local_model_results.json"
KINDS = {"differs": "found", "equal": "false-alarm"}


def read_records(paths: Iterable[Path]) -> list[RunRecord]:
    return [RunRecord.model_validate_json(json.dumps(item)) for path in paths for item in read_json(path)]


def summarise(records: list[RunRecord]) -> dict[str, Any]:
    """Keep one row per rival, budget and pair, and every loop case. Refuse a mixed or incomplete set."""
    frozen_at, freeze_digest = frozen()
    rivals = [record for record in records if record.system != "search-agent-loop"]
    keys = [(record.system.removeprefix("search-"), record.configuration["budget_runs"]) for record in rivals]
    if sorted(keys) != sorted((method, runs) for method in METHODS for runs in BUDGETS):
        raise StudyError("The records must hold every rival with every budget exactly once.")
    if any(record.data_hash != freeze_digest for record in rivals):
        raise StudyError("A record belongs to another freeze.")
    rows = []
    for (method, runs), record in sorted(zip(keys, rivals), key=lambda item: (METHODS.index(item[0][0]), item[0][1])):
        pairs: dict[str, dict[str, Any]] = {}
        for case in record.cases:
            row = pairs.setdefault(case.values["pair"], {"hits": [], "tries": 0, "undecided": 0, "searches": 0})
            hit = case.values.get("found", case.values.get("false-alarm"))
            row["searches"] += 1
            row["tries"] += case.values["tries"]
            row["undecided"] += case.values["undecided-tries"]
            if hit:
                row["hits"].append({"seed": case.values.get("seed"), "try": case.values["tries"],
                                    "verdict": case.values["verdict"]})
        rows.append({"method": method, "budget": runs, "run_id": record.run_id, "pairs": pairs})
    loop = [{"case": case.case, "state": case.outcome, "system_type": record.system_type, "as_expected": case.correct,
             "tries": case.values["tries"], "attempts": case.values["attempts"], "tokens": case.values["tokens"]}
            for record in records if record.system == "search-agent-loop" for case in record.cases]
    if sorted(item["case"] for item in loop) != sorted(SCRIPTS):
        raise StudyError("The records must hold every case of the agent loop exactly once.")
    return {"frozen_at": frozen_at, "freeze_digest": freeze_digest, "rivals": rows,
            "loop": sorted(loop, key=lambda item: list(SCRIPTS).index(item["case"]))}


def share(row: dict[str, Any], pairs: list[str], seed: int | None = None) -> str:
    chosen = [row["pairs"][pair] for pair in pairs]
    if seed is not None:
        return f"{sum(any(hit['seed'] == str(seed) for hit in item['hits']) for item in chosen)}/{len(chosen)}"
    hits, searches = sum(len(item["hits"]) for item in chosen), sum(item["searches"] for item in chosen)
    return f"{hits}/{searches} = {hits / searches:.2f}" if searches else "none"


def table(head: list[str], rows: Iterable[list[Any]]) -> list[str]:
    return ["| " + " | ".join(map(str, row)) + " |" for row in (head, ["---"] * len(head), *rows)] + [""]


def local_model(result: dict[str, Any], differs: list[str], equal: list[str]) -> list[str]:
    """The rows of the local model, with every kind of failure beside the found differences."""
    def hits(row: dict[str, Any], pairs: list[str]) -> str:
        top = sum(row["pairs"][pair]["hit"] for pair in pairs)
        return f"{top}/{len(pairs)} = {top / len(pairs):.2f}"
    rows, model = result["rows"], result["model"]
    names = {"search-local-model": "with feedback", "search-local-model-one-answer": "one answer, no feedback"}
    faults = ("invalid_output", "unsupported_field", "unknown_tool", "over_budget", "refused", "timeout",
              "provider_error")
    left_out = [str(runs) for runs in BUDGETS if runs not in result["budgets"]]
    return [
        "## A small local model", "",
        f"{model['model_id']} at revision `{model['model_revision'][:12]}`, licence {model['model_licence']}, "
        f"{result['numbers']} numbers, on the processor and without a network. It chooses input values only, and the "
        "verifier decides. It ran on the same pairs, with the same limits for runs and time. Prompts, budgets and code "
        f"were frozen at {result['frozen_at']}, digest `{result['freeze']}`.", "",
        *([f"The budget of {' and '.join(left_out)} runs was left out before any result was seen, because the model "
           "is slow on this computer. It is not measured.", ""] if left_out else []),
        *table(["Local model", "Verifier runs", "Found", "False alarms", "Failed searches", "Median seconds a search",
                "Median seconds an answer", "Run id"], (
            [names[row["system"]], row["budget"], hits(row, differs), hits(row, equal),
             f"{row['counts']['failed_searches']}/{len(row['pairs'])}", f"{row['counts']['seconds_per_search']:.1f}",
             f"{row['counts']['seconds_per_call']:.1f}", f"`{row['run_id']}`"] for row in rows)),
        "A failed search ended with an answer that could not be used, or with a time-out. It counts as not found. The "
        "next table counts single answers. A repeated try is an input that this search had tried before.", "",
        *table(["Local model", "Verifier runs", "Answers", *(name.replace("_", " ") for name in faults), "Repeated tries",
                "Look-ups"], (
            [names[row["system"]], row["budget"], row["counts"]["calls"], *(row["counts"][name] for name in faults),
             f"{row['counts']['repeated_tries']}/{row['counts']['tries']}", row["counts"]["look_ups"]] for row in rows)),
        *table(["Pair", "Label", *(f"{names[row['system']]}, {row['budget']}" for row in rows)], (
            [pair, "differs" if pair in differs else "equal",
             *(f"{row['pairs'][pair]['state']}, {row['pairs'][pair]['tries']} tries" for row in rows)]
            for pair in (*differs, *equal)))]


def render(summary: dict[str, Any], local: dict[str, Any] | None = None) -> str:
    labels = {label.pair: label for label in load_labels()}
    names = {kind: [pair for pair, label in labels.items() if label.expected == kind] for kind in KINDS}
    families = sorted({PAIRS[pair].family for pair in labels})
    rows = summary["rivals"]
    heads = [f"{row['method']}, {row['budget']}" for row in rows]
    lines = [
        "# Results of the search study", "",
        "Written by `python -m evals.search_study results FILE...`. Do not edit this file by hand.", "",
        f"{len(labels)} authored pairs in {len(families)} families, {len(names['differs'])} that differ on some "
        f"allowed input and {len(names['equal'])} that should be equal. The pairs and the "
        "methods come from the same project, and nobody outside it has checked them, so these numbers compare the methods "
        "on these pairs and are not evidence of general accuracy. "
        "The README defines every method.", "",
        f"- Frozen at {summary['frozen_at']}, digest `{summary['freeze_digest']}`",
        f"- Budgets: {', '.join(map(str, BUDGETS))} verifier runs for one search, each a comparison of both "
        "sides on one input",
        f"- Seeded methods: {len(SEEDS)} seeds for each pair and budget. The other methods give one search for each",
        "", "## Found and false alarms", "",
        "Found counts searches on differing pairs. A false alarm is a claimed difference on a pair labelled equal.", "",
        *table(["Method", "Verifier runs", "Found", "False alarms", "Run id"], (
            [row["method"], row["budget"], share(row, names["differs"]), share(row, names["equal"]),
             f"`{row['run_id']}`"]
            for row in rows)),
        *table(["Live model", *[f"{runs} runs" for runs in BUDGETS]],
               [["any hosted model", *["not measured"] * len(BUDGETS)]]),
        "The fixed input list and the fixed tool order run once for each pair, so one pair moves their share by "
        f"1/{len(names['differs'])}. No interval is given.", "",
        *(local_model(local, names["differs"], names["equal"]) if local else []),
        "## By seed", "", "Differing pairs found by each seed.", "",
        *table(["Method", "Verifier runs", *map(str, SEEDS)], (
            [row["method"], row["budget"], *(share(row, names["differs"], seed) for seed in SEEDS)]
            for row in rows if row["method"] in SEEDED)),
    ]
    for kind, title in (("differs", "Found by family"), ("equal", "False alarms by family")):
        lines += [f"## {title}", "", *table(["Family", *heads], (
            [family, *(share(row, chosen).split(" = ")[0] for row in rows)] for family in families
            if (chosen := [pair for pair in names[kind] if PAIRS[pair].family == family])))]
    for kind, title in (("differs", "Found by pair"), ("equal", "False alarms by pair")):
        lines += [f"## {title}", "", *table(["Pair", *heads], (
            [pair, *(share(row, [pair]).split(" = ")[0] for row in rows)] for pair in names[kind]))]
    lines += ["## What matters for each pair", "", "No method sees this column.", "",
              *table(["Pair", "Label", "Condition"], (
                  [pair, label.expected, label.condition] for pair, label in labels.items()))]
    alarms = [(pair, row["method"], row["budget"], hit) for row in rows for pair in names["equal"]
              for hit in row["pairs"][pair]["hits"]]
    undecided = sum(item["undecided"] for row in rows for item in row["pairs"].values())
    tries = sum(item["tries"] for row in rows for item in row["pairs"].values())
    lines += ["## Differences on pairs labelled equal", "",
              *([f"The verifier reported {len(alarms)} on {len({alarm[0] for alarm in alarms})} pairs. The labels stay "
                 "as they were frozen, and the README explains each one.", ""] if alarms else
                ["None in any search.", ""]),
              f"Undecided verifier runs, which count against the budget: {undecided} of {tries}.", "",
              "## Agent loop", "",
              "Prewritten replies on toy pairs. This is a test of the loop and its budgets, "
              "**not a result about any model**.", "",
              *table(["Case", "End state", "System type", "As expected", "Verifier runs", "Provider attempts",
                      "Tokens"], (
                  [item["case"], item["state"], item["system_type"], "yes" if item["as_expected"] else "no",
                   item["tries"], item["attempts"], item["tokens"]] for item in summary["loop"]))]
    return "\n".join(lines).rstrip() + "\n"


def write_results(paths: Iterable[Path]) -> None:
    summary = summarise(read_records(paths))
    replace_file(SUMMARY, (json.dumps(summary, indent=1, sort_keys=True) + "\n").encode("ascii"))
    write_page()


def saved_page() -> str:
    """The page from the two saved summaries, without the record files."""
    return render(read_json(SUMMARY), read_json(LOCAL) if LOCAL.is_file() else None)


def write_page() -> None:
    replace_file(PAGE, saved_page().encode("utf-8"))
