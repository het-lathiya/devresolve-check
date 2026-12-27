"""Turn decisions into counted measures by case and by family, with intervals over families."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil
from random import Random
from typing import get_args

from .schema import Case, CaseFile, require_no_leak
from .systems import Answer, Decision, System

CONFIDENCE = 0.95
RESAMPLES = 10_000
SEED = 20_260
DECISIONS = get_args(Decision)
OUTCOMES = {
    ("preserved", "accept"): "correct", ("preserved", "flag"): "false_alarm",
    ("changed", "flag"): "correct", ("changed", "accept"): "false_acceptance",
    ("not_decidable", "accept"): "unsupported_decision", ("not_decidable", "flag"): "unsupported_decision",
    ("not_decidable", "undecided"): "correct_abstention",
}
MEASURES = ("false_acceptance", "false_alarm", "coverage", "selective_accuracy", "correct_abstention")
# For these measures a family counts when any of its cases does; for the others all of them must.
ERROR_MEASURES = frozenset({"false_acceptance", "false_alarm"})
Pair = tuple[int, int]


@dataclass(frozen=True)
class Scored:
    case: Case
    decision: Decision
    error: str | None
    reason: str | None = None

    @property
    def outcome(self) -> str:
        # A crash on a case that calls for abstention is not a correct abstention.
        return "error" if self.error else OUTCOMES.get((self.case.label, self.decision), "undecided")


def ask(system: System, case: Case) -> Scored:
    view = case.view()
    require_no_leak(view, case)
    try:
        answer = system(view)
    # SystemExit is included because a system that exits with 0 would end the run as a success.
    except (Exception, SystemExit) as error:
        # Only the type is kept: a message may carry a local path.
        return Scored(case, "undecided", type(error).__name__)
    decision, reason = answer if isinstance(answer, Answer) else (answer, None)
    if type(decision) is not str or decision not in DECISIONS:
        return Scored(case, "undecided", "invalid_decision")
    return Scored(case, decision, None, reason)


def counts(items: Iterable[Scored]) -> dict[str, Pair]:
    """Numerator and denominator of every measure for these cases."""
    items = list(items)
    outcomes = Counter(item.outcome for item in items)
    labels = Counter(item.case.label for item in items)
    decided = [item for item in items if item.decision != "undecided"]
    return {
        "false_acceptance": (outcomes["false_acceptance"], labels["changed"]),
        "false_alarm": (outcomes["false_alarm"], labels["preserved"]),
        "coverage": (sum(item.case.label != "not_decidable" for item in decided),
                     labels["preserved"] + labels["changed"]),
        "selective_accuracy": (outcomes["correct"], len(decided)),
        "correct_abstention": (outcomes["correct_abstention"], labels["not_decidable"]),
    }


def ratio(pair: Pair) -> float | None:
    return pair[0] / pair[1] if pair[1] else None


def interval(clusters: Iterable[Pair]) -> dict:
    """95% interval of the pooled ratio, where each pair is one family."""
    clusters = [pair for pair in clusters if pair[1]]
    size, tail = len(clusters), (1 - CONFIDENCE) / 2
    if not clusters:
        return {"low": None, "high": None, "method": "not_available"}
    # Resampling identical extremes always returns the same value. That zero width would claim
    # certainty, so the exact binomial limit on the number of families is used instead.
    if all(top == 0 for top, _ in clusters):
        return {"low": 0.0, "high": 1 - tail ** (1 / size), "method": "exact_binomial_families"}
    if all(top == bottom for top, bottom in clusters):
        return {"low": tail ** (1 / size), "high": 1.0, "method": "exact_binomial_families"}
    random = Random(SEED)
    values = []
    for _ in range(RESAMPLES):
        drawn = random.choices(clusters, k=size)
        values.append(sum(top for top, _ in drawn) / sum(bottom for _, bottom in drawn))
    values.sort()
    low, high = values[int(tail * RESAMPLES)], values[ceil((1 - tail) * RESAMPLES) - 1]
    if low == high:
        return {"low": None, "high": None, "method": "not_available"}
    return {"low": low, "high": high, "method": "family_bootstrap"}


def measure(clusters: list[Pair]) -> dict:
    total = sum(top for top, _ in clusters), sum(bottom for _, bottom in clusters)
    return {"numerator": total[0], "denominator": total[1], "value": ratio(total), "interval": interval(clusters)}


def family_pair(name: str, pair: Pair) -> Pair:
    """One family as a single yes or no, or (0, 0) when the measure does not apply to it."""
    top, bottom = pair
    if not bottom:
        return 0, 0
    return int(top > 0 if name in ERROR_MEASURES else top == bottom), 1


def family_status(items: list[Scored]) -> str:
    critical = [item for item in items if item.case.safety_critical]
    if not critical:
        return "no_safety_critical_case"
    if any(item.outcome == "false_acceptance" for item in critical):
        return "failed"
    return "passed" if all(item.outcome == "correct" for item in critical) else "incomplete"


def report(content: CaseFile, name: str, system: System) -> dict:
    scored = [ask(system, case) for case in content.cases]
    families: dict[str, list[Scored]] = {}
    for item in scored:
        families.setdefault(item.case.family, []).append(item)
    pairs = {family: counts(items) for family, items in sorted(families.items())}
    statuses = {family: family_status(items) for family, items in sorted(families.items())}
    judged = [(int(status == "failed"), 1) for status in statuses.values() if status in ("failed", "passed")]
    kinds: dict[str, Counter[str]] = {}
    for item in scored:
        kinds.setdefault(item.case.kind, Counter())[item.outcome] += 1
    return {
        "report_version": 1,
        "population": content.note,
        "system": name,
        "case_digest": content.digest,
        "cases": len(scored),
        "families": len(families),
        "reviewed_cases": sum(item.case.reviewer is not None for item in scored),
        "labels": dict(sorted(Counter(item.case.label for item in scored).items())),
        "outcomes": dict(sorted(Counter(item.outcome for item in scored).items())),
        "outcomes_by_kind": {kind: dict(sorted(values.items())) for kind, values in sorted(kinds.items())},
        "errors": sum(item.error is not None for item in scored),
        "by_case": {key: measure([pair[key] for pair in pairs.values()]) for key in MEASURES},
        "by_family": {key: measure([family_pair(key, pair[key]) for pair in pairs.values()]) for key in MEASURES},
        "failed_families": {**measure(judged), "statuses": dict(sorted(Counter(statuses.values()).items()))},
        "family_results": {family: {
            "status": statuses[family],
            **{key: {"numerator": pair[0], "denominator": pair[1], "value": ratio(pair)}
               for key, pair in pairs[family].items()},
        } for family in pairs},
        "misses": [{"id": item.case.id, "kind": item.case.kind, "label": item.case.label,
                    "decision": item.decision, "outcome": item.outcome,
                    "safety_critical": item.case.safety_critical, "reason": item.reason, "error": item.error}
                   for item in scored if item.outcome not in ("correct", "correct_abstention")],
        "intervals": {"confidence": CONFIDENCE, "resampled_unit": "family", "resamples": RESAMPLES, "seed": SEED,
                      "meaning": "These intervals describe this set of authored families only, not other code."},
    }
