"""Count the saved answers with the measures that every other system has, and compare on the same cases.

The numbers of the other systems come from their saved runs. Nothing is typed by hand.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from functools import cache
import json
from pathlib import Path
from statistics import median
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import read_json
from devresolve.catalog.schema import digest
from devresolve.changelog.dataset import content_digest
from devresolve.contracts import ROOT, RunRecord, new_record
from devresolve.extraction.rules import extract
from devresolve.extraction.schema import Extraction
from devresolve.local_model import prompts
from devresolve.registry.measure import HELD_BACK, OPEN, PAIRS, benchmark, benchmark_case, benchmark_metrics, share
from devresolve.registry.source import source_settings
from devresolve.search.pairs import PAIRS as SEARCH_PAIRS
from devresolve.search.session import Outcome, catalog
from evals.benchmark.scoring import Scored
from evals.benchmark.systems import SYSTEMS
from evals.extraction.__main__ import SCOPE as NOTE_SCOPE, candidates, cases as note_cases, metrics as note_metrics
from evals.extraction.scoring import record_share, summary
from evals.search_study import freeze as search_freeze
from evals.search_study.freeze import load_labels
from evals.search_study.study import IMPORTED as SEARCH_SCOPE, case_of, shares

from .client import FAILURES, FOLDER, LIMITS, MODEL, TOTAL, Client, Stop
from .rules import ANSWERS, JUDGE, REPEATS, RESULTS, RULE, StudyError, case_files, case_key, frozen, judged, notes, \
    pairs, prompt, repeated, SEARCH as SEARCH_PROMPT
from .tasks import read_notes, saved_searches, verdict

SAMPLE, SEARCH, REPEAT = "release-note-records-sample", "search-pairs", "hosted-repeat-cases"
BEST, MODEL_SYSTEM = "catalog-comparison", "hosted-model"
MEASURES = ("false-acceptance", "false-alarm", "coverage", "selective-accuracy", "correct-abstention")
SCOPE = ("src/devresolve_server/environment.py", "src/devresolve_server/generation_provider.py", "src/devresolve/catalog/files.py",
         "src/devresolve/catalog/loader.py", "src/devresolve/catalog/schema.py", "src/devresolve/contracts.py",
         "src/devresolve/registry/measure.py", "src/devresolve/registry/source.py", "evals/benchmark/schema.py",
         "evals/benchmark/scoring.py", "evals/hosted_study")
Numbers = dict[tuple[str, str], tuple[float, int]]


def no_network(_: bytes) -> tuple[int, bytes]:
    raise Stop("An answer is missing. Counting never asks the model.")


def scored(name: str, answers: dict[str, str | None]) -> list[Scored]:
    """An answer that cannot be used is not decided, and it is an error of the model, never a right abstention."""
    result = []
    for case in case_files()[name].cases:
        answer = answers[case.id]
        result.append(Scored(case, ANSWERS[answer] if answer else "undecided", None if answer else "unusable_answer"))
    return result


def repeat_hash() -> str:
    chosen = {case_key(*item) for item in repeated(judged())}
    return digest({"cases": sorted(chosen), "files": {name: item.digest for name, item in case_files().items()}})


def note_hash() -> str:
    return digest({"notes": content_digest(notes()), "candidates": digest(candidates())})


def count(cases: Iterable[dict[str, Any]], name: str, part: str) -> tuple[float, int]:
    """The part of every case in a share or a mean, as the registry counts it."""
    kind, _, wanted = part.partition(":")
    values = [case["values"].get(name) for case in cases if part == "all" or (
        case["family"] if kind == "family" else case["values"].get(kind)) == wanted]
    values = [value for value in values if value is not None]
    return sum(values), len(values)


@cache
def saved_runs(path: Path) -> dict[str, dict[str, Any]]:
    return read_json(path)["runs"] if path.is_file() else {}


def recounted(run_id: str, asked: Iterable[tuple[str, str]]) -> tuple[str, Numbers] | None:
    """Count the published numbers of a run again from its tracked cases. Decisions are judged by the labels again."""
    run = saved_runs(RESULTS).get(run_id)
    if run is None:
        return None
    name = run["data_name"]
    if name in (OPEN, HELD_BACK):
        items = scored(name, {row["case"]: row["answer"] for row in run["cases"]})
        return case_files()[name].digest, {(item["name"], item["slice"]): (item["numerator"], item["denominator"])
                                           for item in benchmark_metrics(items)}
    data_hash = {SAMPLE: note_hash, REPEAT: repeat_hash, SEARCH: lambda: search_freeze.frozen()[1]}[name]()
    return data_hash, {(metric, part): count(run["cases"], metric, part) for metric, part in asked}


def usage(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What a task cost. Failed requests are in every count."""
    seconds = [row["seconds"] for row in rows if row["status"] == "answered"]
    return {"requests": len(rows), "answered": len(seconds),
            "failures": dict(sorted(Counter(row["status"] for row in rows if row["status"] != "answered").items())),
            **{name: sum(row.get(name, 0) for row in rows) for name in ("tokens_in", "tokens_out", "tokens_thought")},
            "seconds_median": round(median(seconds), 2) if seconds else None, "seconds_total": round(sum(seconds), 1)}


def rows_of(client: Client, start: str) -> list[dict[str, Any]]:
    """Every request of a task, also those that the reserve paid."""
    return [row for key in dict.fromkeys(item["key"] for item in client.requests) if key.startswith(start)
            for row in client.tried(key)]


def last_answer(client: Client, key: str) -> dict[str, Any]:
    tried = client.tried(key)
    if not tried or tried[-1]["status"] not in ("answered", "unreadable", *FAILURES):
        raise StudyError(f"The answer for {key} is missing. Go on with the requests first.")
    return tried[-1]


def record(client: Client, system: str, data_name: str, data_hash: str, cases: list, metrics: list, start: str,
           prompt_name: str, prompt_hash: str, scope: Sequence[str], freeze_digest: str, frozen_at: str,
           more: dict[str, Any] | None = None) -> RunRecord:
    rows = rows_of(client, start)
    cost = usage(rows)
    names = sorted({row["model"] for row in rows if row.get("model")})
    first = datetime.fromtimestamp(rows[0]["time"], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return new_record(
        command=("python", "-m", "evals.hosted_study", "score"), data_hash=data_hash, seed=None, system=system,
        system_type="hosted_model", metrics=metrics, cases=cases,
        configuration={
            **source_settings(*sorted({*SCOPE, *scope})), "data_name": data_name, "freeze_digest": freeze_digest,
            "frozen_at": frozen_at, "first_request_at": first, "model_id": MODEL, "model_revision": ",".join(names),
            "prompt_name": prompt_name, "prompt_hash": prompt_hash,
            **{f"count_{name}": value for name, value in cost.items() if name != "failures"},
            **{f"count_failed_{name}": value for name, value in cost["failures"].items()}, **(more or {})})


def numbers(record_metrics: Iterable[Any], part: str = "all") -> dict[str, list[int]]:
    found = {}
    for item in record_metrics:
        item = item if isinstance(item, dict) else item.model_dump(mode="json")
        if item["slice"] == part and item["name"] in MEASURES + ("right",):
            found[item["name"].replace("-", "_")] = [item["numerator"], item["denominator"]]
    return found


def judge_part(client: Client, published: list[dict[str, Any]], settings: tuple[str, str]) -> tuple[
        dict[str, Any], list[RunRecord], dict[str, list[dict[str, Any]]]]:
    freeze_digest, frozen_at = settings
    files, made, tracked = case_files(), [], {}
    sets, families, wrong, both = {}, {}, [], defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for name, content in files.items():
        read = {case.id: verdict(last_answer(client, f"judge/{case_key(name, case)}")) for case in content.cases}
        items = scored(name, {case: answer for case, (answer, _) in read.items()})
        run = record(client, MODEL_SYSTEM, name, content.digest, [benchmark_case(item) for item in items],
                     benchmark_metrics(items), f"judge/{name}/", JUDGE, prompt().hash, (), freeze_digest, frozen_at,
                     {"count_unusable": sum(answer is None for answer, _ in read.values())})
        made.append(run)
        tracked[run.run_id] = [{"case": case, "answer": answer, "unusable": None if answer else reason}
                               for case, (answer, reason) in read.items()]
        # The other systems, from their saved runs. The gate has no run of the two baselines on the pairs.
        known = {row["system"]: row for row in published if row["data_name"] == name}
        for extra in benchmark(name, None if name == OPEN else PAIRS, tuple(SYSTEMS)):
            if extra.system == BEST:
                best = {case.case: case.values["decision"] for case in extra.cases}
            if extra.system not in known:
                made.append(extra)
                known[extra.system] = extra.model_dump(mode="json")
            elif numbers(extra.metrics) != numbers(known[extra.system]["metrics"]):
                raise StudyError(f"The saved run of {extra.system} does not fit this checkout.")
        known[MODEL_SYSTEM] = run.model_dump(mode="json")
        order = (*SYSTEMS, MODEL_SYSTEM)
        sets[name] = [{"system": system, "system_type": known[system]["system_type"],
                       "run_id": known[system]["run_id"], **numbers(known[system]["metrics"])} for system in order]
        families[name] = {family: {system: numbers(known[system]["metrics"], f"family:{family}") for system in order}
                          for family in sorted({case.family for case in content.cases})}
        for row in sets[name]:
            for measure, pair in row.items():
                if isinstance(pair, list):
                    both[row["system"]][measure] = [a + b for a, b in zip(both[row["system"]][measure], pair)]
        for item in items:
            wrong.append({"case": item.case.id, "data_name": name, "family": item.case.family,
                          "kind": item.case.kind, "label": item.case.label, "answer": read[item.case.id][0],
                          "outcome": item.outcome, "best_check": best[item.case.id]})
    total = {system: dict(values) for system, values in both.items()}
    model, check = total[MODEL_SYSTEM], total[BEST]
    rule = {"text": RULE, "changed_accepted": model["false_acceptance"], "decided": model["coverage"],
            "best_check": BEST, "best_check_decided": check["coverage"],
            "candidate": model["false_acceptance"][0] == 0 and model["coverage"][0] > check["coverage"][0]}
    return {"sets": sets, "together": total, "families": families, "rule": rule,
            "outcomes": wrong}, made, tracked


def repeat_part(client: Client, settings: tuple[str, str]) -> tuple[dict[str, Any], RunRecord, list[dict[str, Any]]]:
    rows = []
    for name, case in repeated(judged()):
        key = case_key(name, case)
        answers = [verdict(last_answer(client, f"{start}/{key}"))[0] for start in (
            "judge", *(f"repeat-{time}" for time in range(2, REPEATS + 2)))]
        rows.append({"case": key, "family": case.family, "answers": answers,
                     "values": {"same-answer": int(len(set(answers)) == 1)}})
    cases = [{"case": row["case"], "family": row["family"], "correct": None,
              "outcome": "same" if row["values"]["same-answer"] else "different", "values": row["values"]}
             for row in rows]
    parts = ["all", *(f"family:{name}" for name in sorted({row["family"] for row in rows}))]
    run = record(client, "hosted-model-repeats", REPEAT, repeat_hash(), cases,
                 [share("same-answer", part, count(rows, "same-answer", part)) for part in parts], "repeat-", JUDGE,
                 prompt().hash, (), *settings)
    changed = [row["case"] for row in rows if not row["values"]["same-answer"]]
    return {"cases": len(rows), "asked": 1 + REPEATS, "other_answer": len(changed), "changed": changed,
            "run_id": run.run_id}, run, rows


def note_part(client: Client, settings: tuple[str, str]) -> tuple[dict[str, Any], RunRecord, list[dict[str, Any]]]:
    chosen, read = notes(), read_notes(client)
    given = [Extraction.model_validate_json(json.dumps(
        {"extraction_version": 1, "entry_id": row["note"], "records": row["records"]})) for row in read]
    full = summary(chosen, given, candidates())
    rules = summary(chosen, [extract(entry) for entry in chosen], candidates())
    cases, name = note_cases(full["pairs"]), prompts.WITH_EXAMPLES
    status, problem = Counter(row["status"] for row in read), Counter(row["problem"] for row in read)
    rejected = sum((Counter(row["rejected"]) for row in read), Counter())
    counts = {"answers": len(read), "valid": status["valid"],
              "invalid_output": status["invalid_json"] + status["invalid_schema"] - problem["unsupported_field"],
              "unsupported_field": problem["unsupported_field"], "no_answer": status["provider_failed"] +
              status["timed_out"], "cut_off": sum(row["ended"] == "length" for row in read),
              "invented_quotes": rejected["quote_not_in_text"], "values_not_in_quote": rejected["value_not_in_quote"],
              "without_a_record": sum(row["status"] == "valid" and not row["records"] for row in read)}
    run = record(client, "hosted-model-examples", SAMPLE, note_hash(), cases, note_metrics(full["pairs"]),
                 "notes-note/", name, prompts.prompt(name).hash, (*NOTE_SCOPE, "src/devresolve/local_model"), *settings,
                 {f"answers_{key}": value for key, value in counts.items()})
    local = read_json(ROOT / "evals" / "extraction" / "local_model_results.json")["systems"]
    if list(record_share(rules["pairs"], "coverage")) != local["release-note-rules"]["coverage"]:
        raise StudyError("The saved result of the rules does not fit this checkout.")
    rows = [{"system": system, "system_type": "local_model" if item["model"] else "deterministic",
             "run_id": item["run_id"], "rebuilt": item["coverage"], "right_of_found": item["precision"],
             "records": item["records"], "answers": item["model"] and {
                 key: item["model"].get(key) for key in counts if key in item["model"]}}
            for system, item in local.items() if system != "rules-then-local-model"]
    rows.append({"system": run.system, "system_type": run.system_type, "run_id": run.run_id,
                 "rebuilt": list(record_share(full["pairs"], "coverage")),
                 "right_of_found": list(record_share(full["pairs"], "precision")), "records": full["records"],
                 "answers": counts})
    families: dict[str, dict[str, list[int]]] = {}
    for system, found in (("release-note-rules", rules), (run.system, full)):
        for pair in found["pairs"]:
            row = families.setdefault(pair.entry.duplicate_group, {}).setdefault(system, [0, 0])
            row[0] += pair.record == "exact"
            row[1] += 1
    return {"notes": len(chosen), "pairs": len(full["pairs"]), "rows": rows, "families": families}, run, cases


def search_part(client: Client, settings: tuple[str, str], folder: Path) -> tuple[
        dict[str, Any], RunRecord, list[dict[str, Any]]]:
    saved, labels = saved_searches(settings[0], folder), {label.pair: label for label in load_labels()}
    if missing := [pair for pair in pairs() if pair not in saved]:
        raise StudyError(f"{len(missing)} searches are missing. Go on with the requests first.")
    cases, chosen = [], pairs()
    for pair in chosen:
        row = saved[pair]
        found = case_of(labels[pair], None, Outcome(row["state"], row["tries"], row["undecided"], row["found"],
                                                    row["verdict"] if row["state"] == "found" else None))
        cases.append(found.model_copy(update={"values": {
            **found.values, "requests": row["requests"], "repeated-tries": row["repeated_tries"]}}))
    run = record(client, "search-hosted-model", SEARCH, search_freeze.frozen()[1], cases, shares(cases), "search/",
                 SEARCH_PROMPT, prompt(SEARCH_PROMPT).hash, (*SEARCH_SCOPE, "src/devresolve/local_model"),
                 *settings, {"catalog_digest": catalog().digest, "budget_runs": 5})
    study = ROOT / "evals" / "search_study"
    others = [{"system": f"search-{row['method']}", "system_type": "deterministic", "run_id": row["run_id"], "pairs": {
        pair: [len(row["pairs"][pair]["hits"]), row["pairs"][pair]["searches"]] for pair in chosen}}
        for row in read_json(study / "results.json")["rivals"] if row["budget"] == 5]
    others += [{"system": row["system"], "system_type": "local_model", "run_id": row["run_id"], "pairs": {
        pair: [row["pairs"][pair]["hit"], 1] for pair in chosen}}
        for row in read_json(study / "local_model_results.json")["rows"] if row["budget"] == 5]
    others.append({"system": run.system, "system_type": run.system_type, "run_id": run.run_id, "pairs": {
        case.case: [case.values["found"], 1] for case in cases}})
    for row in others:
        by_pair, families = row.pop("pairs"), defaultdict(lambda: [0, 0])
        for pair, (top, bottom) in by_pair.items():
            for total in (families["all"], families[SEARCH_PAIRS[pair].family]):
                total[0] += top
                total[1] += bottom
        row |= {"found": families.pop("all"), "families": dict(sorted(families.items()))}
    plain = [case.model_dump(mode="json") for case in cases]
    return {"pairs": len(chosen), "verifier_runs": 5, "rows": others, "states": dict(sorted(Counter(
        case.outcome for case in cases).items()))}, run, plain


def score(records: Path | None, folder: Path = FOLDER, results: Path = RESULTS) -> dict[str, Any]:
    """The one score. A part whose answers are missing stops it, and a second score is refused."""
    frozen_at, freeze_digest = frozen()
    if results.exists():
        raise StudyError("The study was scored already. The first score is not replaced.")
    client, settings = Client(no_network, folder), (freeze_digest, frozen_at)
    published = read_json(ROOT / "evals" / "published_runs.json")["runs"]
    judge, made, tracked = judge_part(client, published, settings)
    repeat, repeat_run, repeat_rows = repeat_part(client, settings)
    note, note_run, note_rows = note_part(client, settings)
    found, search_run, search_rows = search_part(client, settings, folder)
    made += [repeat_run, note_run, search_run]
    tracked |= {repeat_run.run_id: repeat_rows, note_run.run_id: note_rows, search_run.run_id: search_rows}
    counted = [row for item in client.requests for row in client.tried(item["key"]) if row["number"] == item["number"]]
    first = next(item for item in client.requests if item["task"] != "practice")
    result = {
        "frozen_at": frozen_at, "freeze": freeze_digest,
        "first_request_at": datetime.fromtimestamp(first["time"], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {"model_id": MODEL, "names_in_answers": sorted({row["model"] for row in counted if row.get("model")})},
        "requests": {"limit": TOTAL, "sent": len(counted), "tasks": {
            task: {"limit": limit, **usage([row for row in counted if row["task"] == task])}
            for task, limit in LIMITS.items()}, "all": usage(counted)},
        "judge": judge, "repeat": repeat, "notes": note, "search": found,
        "runs": {run.run_id: {"system": run.system, "data_name": run.configuration["data_name"],
                              "cases": tracked[run.run_id]} for run in made if run.run_id in tracked}}
    if records:
        replace_file(records, (json.dumps([item.model_dump(mode="json") for item in made], indent=1) + "\n").encode())
    replace_file(results, (json.dumps(result, indent=1) + "\n").encode("ascii"))
    return result
