"""Run the rivals on the frozen pairs and write one record for each rival and budget."""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial
from importlib import metadata
from typing import Any

from devresolve.contracts import CaseResult, Metric, RunRecord, new_record
from devresolve.registry.source import source_settings
from devresolve.search.methods import SEEDED, search
from devresolve.search.pairs import PAIRS
from devresolve.search.session import Budget, Outcome, Session, catalog, view_of
from devresolve.search.verifier import PairVerifier
from evals.search_study.freeze import BUDGETS, SECONDS, SEEDS, Label, StudyError, frozen, load_labels

IMPORTED = ("src/devresolve/search", "src/devresolve/verifier", "src/devresolve/catalog", "src/devresolve/contracts.py",
            "src/devresolve/registry/source.py", "evals/search_study")


def case_of(label: Label, seed: int | None, outcome: Outcome) -> CaseResult:
    """found belongs to differing pairs and false-alarm to equal ones, so neither number can hide in the other."""
    claimed = outcome.state == "found"
    differs = label.expected == "differs"
    decided = outcome.state in ("found", "none_found")
    return CaseResult(
        case=label.pair + ("" if seed is None else f"@seed-{seed}"), family=PAIRS[label.pair].family,
        outcome=outcome.state.replace("_", "-"), correct=claimed == differs if decided else None,
        values={("found" if differs else "false-alarm"): int(claimed), "tries": outcome.runs,
                "undecided-tries": outcome.undecided, "verdict": outcome.verdict, "pair": label.pair,
                **({} if seed is None else {"seed": str(seed)})})


def shares(cases: Iterable[CaseResult]) -> list[Metric]:
    result = []
    cases = list(cases)
    slices = {"all": cases}
    for case in cases:
        for name in (f"family:{case.family}", f"pair:{case.values['pair']}",
                     *((f"seed:{case.values['seed']}",) if "seed" in case.values else ())):
            slices.setdefault(name, []).append(case)
    for name, chosen in slices.items():
        for metric in ("found", "false-alarm"):
            values = [case.values[metric] for case in chosen if metric in case.values]
            if values:
                result.append(Metric(name=metric, slice=name, kind="share", numerator=sum(values),
                                     denominator=len(values)))
        result.append(Metric(name="tries", slice=name, kind="mean", denominator=len(chosen),
                             numerator=sum(case.values["tries"] for case in chosen)))
    return result


def tool_version(method: str) -> str | None:
    if method != "property-based":
        return None
    try:
        return metadata.version("hypothesis")
    except metadata.PackageNotFoundError:
        raise StudyError("Hypothesis is not installed here. The README names its environment.") from None


def run_method(method: str) -> list[RunRecord]:
    frozen_at, freeze_digest = frozen()
    version, labels = tool_version(method), load_labels()
    seeds: tuple[int | None, ...] = SEEDS if method in SEEDED else (None,)
    records = []
    with PairVerifier() as verifier:
        for runs in BUDGETS:
            cases = []
            for label in labels:
                pair = PAIRS[label.pair]
                for seed in seeds:
                    session = Session(pair.space, partial(verifier.check, label.pair), Budget(runs, SECONDS))
                    cases.append(case_of(label, seed, search(method, view_of(pair), session, seed)))
            settings: dict[str, Any] = {
                **source_settings(*IMPORTED), "catalog_digest": catalog().digest, "freeze_digest": freeze_digest,
                "frozen_at": frozen_at, "budget_runs": runs, "budget_seconds": SECONDS,
                "seeds": ",".join(map(str, seeds)) if method in SEEDED else None, "hypothesis": version}
            records.append(new_record(
                command=("python", "-m", "evals.search_study", "run", "--method", method), data_hash=freeze_digest,
                configuration=settings, seed=None, system=f"search-{method}", system_type="deterministic",
                metrics=shares(cases), cases=cases))
    return records
