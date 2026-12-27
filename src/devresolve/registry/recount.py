"""Check published numbers with tracked files only, for a clone without the local run database.

A deterministic system is measured again. A study whose results are tracked for each case is counted again. A time,
a memory peak and a trained model cannot be proved by a file, so these numbers are listed as needing a new run.
Numbers that rest on private labels are named apart, because a new run elsewhere cannot give them either.
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache
import math
from typing import Any

from devresolve.catalog.schema import digest
from devresolve.contracts import Metric, RunRecord

from .published import PublishedRun

CONFIRMED = "recomputed_from_tracked_files"
CONTRADICTED = "contradicted_by_tracked_files"
NEW_RUN = "needs_a_new_run"
PRIVATE = "cannot_be_recounted_without_the_private_labels"
# The labels of one person are not published, so only totals of these runs are saved.
PRIVATE_LABELS = ("release-note-effects-test",)
CLOSE = 1e-9
# (metric, slice) to numerator and denominator.
Numbers = dict[tuple[str, str], tuple[float, int]]


def stated(record: RunRecord) -> tuple[str, Numbers]:
    return record.data_hash, {(item.name, item.slice): (item.numerator, item.denominator) for item in record.metrics}


@cache
def measured_again(data_name: str) -> dict[str, tuple[str, Numbers]]:
    from .measure import SUITES
    return {record.system: stated(record) for record in SUITES[data_name]()}


@cache
def retrieval_results() -> tuple[dict, dict]:
    from evals.retrieval_study import queries, run
    return run.saved()["runs"], {item.id: item.family for item in queries.load_queries().queries}


def retrieval(run: PublishedRun) -> tuple[str, Numbers] | None:
    """The rank of every needed passage is tracked for each question."""
    runs, families = retrieval_results()
    found = next((item for item in runs.values() if item["run_id"] == run.run_id), None)
    if found is None:
        return None
    parts = defaultdict(list)
    for name, row in found["queries"].items():
        for label in ("all", f"family:{families[name]}",
                      *(f"{key}:{value}" for key, value in found["slices"][name].items())):
            parts[label].append(row)
    numbers: Numbers = {}
    for label, rows in parts.items():
        for metric, field in (("complete-at-5", "complete"), ("reciprocal-rank", "reciprocal_rank"),
                              ("wrong-version", "wrong_version")):
            numbers[metric, label] = math.fsum(row[field] for row in rows), len(rows)
    half = next(iter(found["slices"].values()))["half"]
    return digest([found["query_digest"], found["corpus"], half]), numbers


@cache
def search_results() -> tuple[dict, dict, dict]:
    from devresolve.search.pairs import PAIRS
    from evals.search_study.freeze import load_labels
    from evals.search_study.results import SUMMARY
    import json
    rivals = json.loads(SUMMARY.read_text(encoding="utf-8"))["rivals"]
    return ({item["run_id"]: item["pairs"] for item in rivals}, {item.pair: item.expected for item in load_labels()},
            {name: pair.family for name, pair in PAIRS.items()})


@cache
def local_search_results() -> dict[str, dict]:
    from evals.search_study.results import LOCAL
    import json
    if not LOCAL.is_file():
        return {}
    return {row["run_id"]: {name: {"hits": [{"seed": None}] * item["hit"], "tries": item["tries"], "searches": 1}
                            for name, item in row["pairs"].items()}
            for row in json.loads(LOCAL.read_text(encoding="utf-8"))["rows"]}


def search(run: PublishedRun) -> tuple[str, Numbers] | None:
    """Hits and tries are tracked for each pair. Which seed used how many tries is not."""
    rivals, expected, families = search_results()
    # The answers of the local model are not tracked. What they led to is.
    rivals = {**rivals, **local_search_results()}
    if run.run_id not in rivals:
        return None
    numbers: Numbers = defaultdict(lambda: (0, 0))
    seeds = {metric.slice for metric in run.metrics if metric.slice.startswith("seed:")}
    for name, row in rivals[run.run_id].items():
        metric = "found" if expected[name] == "differs" else "false-alarm"
        for label in ("all", f"family:{families[name]}", f"pair:{name}"):
            for key, amount in ((metric, len(row["hits"])), ("tries", row["tries"])):
                top, bottom = numbers[key, label]
                numbers[key, label] = top + amount, bottom + row["searches"]
        for label in seeds:
            top, bottom = numbers[metric, label]
            numbers[metric, label] = top + sum(f"seed:{hit['seed']}" == label for hit in row["hits"]), bottom + 1
    # The results file has no hash of its own data. Its run id names the run, and the freeze names the pairs.
    return run.data_hash, dict(numbers)


@cache
def note_records() -> tuple[str, Numbers]:
    from evals.extraction.__main__ import run_record, score
    return stated(run_record("validation", *score("validation")))


@cache
def note_tags() -> dict[str, tuple[str, Numbers]]:
    """Only the systems without training. A trained model can differ in its last digits on another computer."""
    from devresolve.changelog.dataset import load_entries
    from evals.change_classifier.models import systems
    from evals.change_classifier.runs import measure, records, with_tags
    labelled = with_tags(load_entries(("train", "validation")))
    untrained = [measure(system, labelled) for system in systems("tags").values()
                 if system.kind == "deterministic"]
    return {record.system: stated(record) for record in records(untrained, labelled, "tags")}


@cache
def baselines_on_pairs() -> dict[str, tuple[str, Numbers]]:
    """The gate does not measure them there, because they never read a call. The hosted study shows them."""
    from .measure import HELD_BACK, PAIRS, benchmark
    return {record.system: stated(record) for record in benchmark(HELD_BACK, PAIRS, ("always-accept", "always-flag"))}


@cache
def hosted(run_id: str, asked: tuple[tuple[str, str], ...]) -> tuple[str, Numbers] | None:
    """The decision of the model for each case is tracked. Its own words are not."""
    from evals.hosted_study.scoring import recounted
    return recounted(run_id, asked)


@cache
def agent_study(run_id: str, system: str, asked: tuple[tuple[str, str], ...]) -> tuple[str, Numbers] | None:
    """None when the run does not belong to the study of the agent."""
    from evals.agent_study.scoring import SYSTEMS, recounted
    return recounted(run_id, asked) if system in SYSTEMS else None


class Recount:
    """Every source is read or measured once and only when a number needs it."""

    def numbers(self, run: PublishedRun) -> tuple[str, Numbers] | None:
        name, asked = run.data_name, tuple((item.name, item.slice) for item in run.metrics)
        if found := agent_study(run.run_id, run.system, asked):
            return found
        if run.system_type == "hosted_model":
            return hosted(run.run_id, asked)
        if name == "held-back-pairs" and run.system.startswith("always-"):
            return baselines_on_pairs().get(run.system)
        if name in ("open-cases", "held-back-pairs", "scanner-calls"):
            return measured_again(name).get(run.system)
        if name.startswith("retrieval-"):
            return retrieval(run)
        if name == "search-pairs":
            return search(run)
        if (name, run.system) == ("release-note-records-validation", "release-note-rules"):
            return note_records()
        if name == "release-note-tags-validation" and run.system_type == "deterministic":
            return note_tags().get(run.system)
        return None

    def check(self, run: PublishedRun, metric: Metric) -> dict[str, Any]:
        if run.data_name in PRIVATE_LABELS:
            return {"status": PRIVATE, "numerator": None, "denominator": None}
        found = self.numbers(run)
        if found is None or (metric.name, metric.slice) not in found[1]:
            return {"status": NEW_RUN, "numerator": None, "denominator": None}
        data_hash, numbers = found
        top, bottom = numbers[metric.name, metric.slice]
        same = (data_hash == run.data_hash and bottom == metric.denominator
                and math.isclose(top, metric.numerator, rel_tol=CLOSE, abs_tol=CLOSE))
        return {"status": CONFIRMED if same else CONTRADICTED, "numerator": top, "denominator": bottom}
