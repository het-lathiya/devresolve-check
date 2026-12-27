"""Conservative paired snapshot analysis of the protected migration semantics."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from devresolve_server.sources import TARGETS
from devresolve.compatibility import (
    CompatibilityReviewer, Finding, FindingStatus, UnresolvedIntent, family, intent, version_label,
)
from devresolve.scanner import CallFact, ScanResult, digest, scan


@dataclass
class Comparison:
    before: ScanResult
    after: ScanResult
    findings: list[Finding]

    @property
    def status(self) -> str:
        states = {self.before.status, self.after.status}
        return "complete" if states == {"complete"} else "failed" if states == {"failed"} else "partial"


def key(call: CallFact) -> tuple:
    return call.path, call.scope, call.context, family(call)


def uncertain(before: CallFact | None, after: CallFact | None, prior: str | None, target: str | None,
              status: FindingStatus, reason: str, candidates: list[CallFact] | None = None) -> Finding:
    candidates = candidates or []
    return Finding(
        id=digest(["comparison", before.id if before else None, after.id if after else None, prior, target])[:24],
        status=status, impact="review", certainty="uncertain", prior=prior, target=target, before=before, after=after,
        title={"ambiguous": "Ambiguous call match", "added": "Added call", "removed": "Removed call",
               "unsupported": "Unsupported snapshot", "insufficient_evidence": "Insufficient evidence"}.get(status, "Review required"),
        rationale=reason, candidate_after=candidates[:8], candidate_count=len(candidates))


def review_pair(before: CallFact, after: CallFact, prior: str | None, target: str | None,
                reviewer: CompatibilityReviewer) -> Finding:
    if prior not in TARGETS or target not in TARGETS:
        return uncertain(before, after, prior, target, "unsupported", "Both exact supported snapshots are required.")
    if not family(before) or family(before) != family(after):
        return uncertain(before, after, prior, target, "unresolved", "Imported API identities cannot establish a common family.")
    try:
        initial = intent(before, prior)
        proposed = intent(after, target)
    except UnresolvedIntent as exc:
        return uncertain(before, after, prior, target, "unresolved", str(exc))
    if initial.status == "migration_required":
        return uncertain(before, after, prior, target, "unresolved", "The original call is incompatible with its stated prior snapshot.")
    if (before.positional_count != after.positional_count or before.unsupported_keywords or after.unsupported_keywords):
        return uncertain(before, after, prior, target, "unresolved",
                         "Other call arguments are outside the protected comparison coverage.")
    if initial.family == "cluster" and initial.protected[2] != proposed.protected[2]:
        return uncertain(before, after, prior, target, "unresolved", "The cluster-count setting changed; further review is needed.")
    desired = reviewer.review(before, prior, target)
    observed = reviewer.review(after, prior, target)
    tools = desired.tool_calls + observed.tool_calls
    attempts = desired.provider_attempts + observed.provider_attempts
    if desired.certainty != "verified" or observed.certainty != "verified":
        result = uncertain(before, after, prior, target, "insufficient_evidence",
                           "The target evidence does not support both sides of the proposed change.")
        return result.model_copy(update={"tool_calls": tools, "provider_attempts": attempts})
    different = initial.protected != proposed.protected
    if proposed.status == "migration_required":
        status, impact, title = "migration_required", "migration", "Proposed call still needs migration"
    elif different:
        status, impact = "behavior_change", "behavior"
        title = {"metrics": "Error measure changed", "preprocessing": "Encoder output changed",
                 "cluster": "Clustering semantics changed"}[initial.family]
    else:
        status, impact = "preserved", "none"
        title = "Unchanged protected behavior" if before.fingerprint == after.fingerprint else "Protected behavior preserved"
    claims = {digest(claim.model_dump()): claim for claim in [*desired.claims, *observed.claims]}
    sources = {source.id: source for source in [*desired.sources, *observed.sources]}
    return Finding(
        id=digest(["comparison", before.id, after.id, prior, target])[:24],
        status=status, impact=impact, certainty="verified", prior=prior, target=target,
        before=before, after=after, title=title,
        rationale="Unique relative file, lexical scope, structural context and compatible API family; exact target evidence verified.",
        expected_behavior=initial.behavior, observed_change=proposed.behavior + " " + proposed.change,
        action=desired.action, claims=list(claims.values()), sources=sorted(sources.values(), key=lambda source: source.id),
        verification=desired.verification, tool_calls=tools, provider_attempts=attempts)


def compare_scans(before: ScanResult, after: ScanResult, prior: str | None, target: str | None,
                  reviewer: CompatibilityReviewer) -> Comparison:
    prior, target = version_label(prior), version_label(target)
    left: dict[tuple, list[CallFact]] = defaultdict(list)
    right: dict[tuple, list[CallFact]] = defaultdict(list)
    for call in before.calls:
        left[key(call)].append(call)
    for call in after.calls:
        right[key(call)].append(call)
    findings = []
    unmatched_before, unmatched_after = [], []
    # Same line numbers or ordinal positions never decide a match. Only a
    # unique structural context within the same file, scope and family does.
    for identity in sorted(left.keys() | right.keys(), key=str):
        old, new = left.get(identity, []), right.get(identity, [])
        if len(old) == len(new) == 1:
            findings.append(review_pair(old[0], new[0], prior, target, reviewer))
        elif old and new:
            for call in old:
                findings.append(uncertain(call, None, prior, target, "ambiguous",
                                          "Multiple calls share the same structural context.", new))
        else:
            unmatched_before.extend(old)
            unmatched_after.extend(new)
    # A moved/renamed context is possible but cannot establish identity.
    by_family: dict[str | None, list[CallFact]] = defaultdict(list)
    for call in unmatched_after:
        by_family[family(call)].append(call)
    claimed: set[str] = set()
    for call in unmatched_before:
        candidates = by_family[family(call)] if family(call) else []
        if candidates:
            claimed.update(candidate.id for candidate in candidates)
            findings.append(uncertain(call, None, prior, target, "ambiguous",
                                      "A possible moved call or changed context needs human matching.", candidates))
        else:
            reason = ("No counterpart exists in the inspected target snapshot." if after.status == "complete" else
                      "The target scan is incomplete; absence of a counterpart is unresolved.")
            findings.append(uncertain(call, None, prior, target,
                                      "removed" if after.status == "complete" else "unresolved", reason))
    for call in unmatched_after:
        if call.id not in claimed:
            reason = ("No counterpart exists in the inspected original snapshot; prior intent is unknown."
                      if before.status == "complete" else "The original scan is incomplete; prior intent is unknown.")
            findings.append(uncertain(None, call, prior, target,
                                      "added" if before.status == "complete" else "unresolved", reason))
    findings.sort(key=lambda f: ((f.before or f.after).path, (f.before or f.after).line,
                                (f.before or f.after).column, f.id))
    return Comparison(before, after, findings)


def compare(before_root: Path, after_root: Path, prior: str | None, target: str | None,
            reviewer: CompatibilityReviewer) -> Comparison:
    return compare_scans(scan(before_root), scan(after_root), prior, target, reviewer)
