"""Apply the reviewed investigation policy to safe, structured scanner facts."""

import atexit
from dataclasses import dataclass
from pathlib import Path
import re
import tempfile
from typing import Literal

from pydantic import Field, model_validator

from devresolve_server.investigation import InvestigationService
from devresolve_server.investigation_schemas import Action, Claim, EvidenceSource, InvestigationInput, StrictModel
from devresolve_server.retrieval import CORPUS, INDEX, build_index
from devresolve_server.sources import TARGETS
from devresolve.scanner import CallFact, SYMBOLS, digest

MSE = "sklearn.metrics.mean_squared_error"
RMSE = "sklearn.metrics.root_mean_squared_error"
ENCODER = "sklearn.preprocessing.OneHotEncoder"
CLUSTER = "sklearn.cluster.AgglomerativeClustering"
FindingStatus = Literal["compatible", "deprecated", "migration_required", "behavior_change",
                        "preserved", "unresolved", "unsupported", "insufficient_evidence",
                        "added", "removed", "ambiguous"]
Impact = Literal["none", "advisory", "migration", "behavior", "review"]


def version_label(value: str | None) -> str | None:
    return value if value is None or re.fullmatch(r"\d{1,4}\.\d{1,4}\.\d{1,4}", value) else "unsupported"


class Finding(StrictModel):
    id: str
    status: FindingStatus
    impact: Impact
    certainty: Literal["verified", "uncertain"]
    prior: str | None
    target: str | None
    before: CallFact | None = None
    after: CallFact | None = None
    candidate_after: list[CallFact] = Field(default_factory=list, max_length=8)
    candidate_count: int = Field(default=0, ge=0)
    title: str
    rationale: str
    expected_behavior: str | None = None
    observed_change: str | None = None
    action: Action | None = None
    claims: list[Claim] = Field(default_factory=list)
    sources: list[EvidenceSource] = Field(default_factory=list)
    verification: str | None = None
    tool_calls: int = Field(default=0, ge=0, le=2)
    provider_attempts: int = Field(default=0, ge=0, le=4)

    @model_validator(mode="after")
    def consistent(self):
        if not (self.before or self.after):
            raise ValueError("A finding requires a real call location.")
        if self.candidate_count < len(self.candidate_after) or (
                self.status != "ambiguous" and (self.candidate_after or self.candidate_count)):
            raise ValueError("Candidate locations are reserved for ambiguous matches.")
        if self.certainty == "verified":
            if (self.target not in TARGETS or self.action is None or not self.verification or
                    not self.expected_behavior or not self.claims or not self.sources):
                raise ValueError("Verified findings require a typed action, evidence and verification.")
            ids = {source.id for source in self.sources}
            if (len(ids) != len(self.sources) or any(source.version != self.target for source in self.sources)
                    or {item for claim in self.claims for item in claim.evidence_ids} != ids):
                raise ValueError("Evidence must support the selected exact target.")
        elif self.action is not None or self.claims or self.sources or self.verification:
            raise ValueError("Uncertain findings cannot carry confident recommendations.")
        return self


@dataclass(frozen=True)
class Intent:
    family: str
    protected: tuple
    behavior: str
    report: str
    status: Literal["compatible", "deprecated", "migration_required"]
    change: str


class UnresolvedIntent(ValueError):
    """The supported call facts are insufficient for a confident recommendation."""


def family(call: CallFact) -> str | None:
    if call.symbol in (MSE, RMSE):
        return "metrics"
    if call.symbol == ENCODER:
        return "preprocessing"
    if call.symbol == CLUSTER:
        return "cluster"
    return None


def require(value: bool, reason: str):
    if not value:
        raise UnresolvedIntent(reason)


def intent(call: CallFact, target: str) -> Intent:
    """Determine the protected semantic choice; no source text or execution."""
    require(call.resolution == "resolved" and call.symbol in SYMBOLS, "The imported API identity is unresolved.")
    require(not call.dynamic_kwargs and not call.starred_args, "Expanded arguments can change the intended value.")
    require(not call.unknown_arguments, "A relevant argument value is dynamic, conflicting or unsupported.")
    require(not call.unsupported_keywords, "Other keyword arguments are outside the protected compatibility coverage.")
    args = call.arguments
    symbol = call.symbol
    if symbol in (MSE, RMSE):
        require(call.positional_count == 2, "The metric call requires two positional inputs within the verified coverage.")
        require(set(args) <= {"squared"}, "Unexpected relevant arguments for this metric.")
        squared = args.get("squared", True)
        require(type(squared) is bool, "The squared setting must be a known Boolean.")
        require(symbol != RMSE or "squared" not in args, "The dedicated RMSE call cannot establish a squared setting.")
        require(symbol != RMSE or target != "1.3.2", "The dedicated RMSE function is outside the verified 1.3.2 API.")
        root = symbol == RMSE or not squared
        report = SYMBOLS[symbol]
        if symbol == MSE and "squared" in args:
            report += f"(squared={squared})"
        report += " needs RMSE" if root else " needs ordinary MSE"
        removed = target == "1.8.0" and "squared" in args
        return Intent("metrics", ("rmse" if root else "mse",),
                      "RMSE in original units (approximately 2.828427 for the reference inputs)." if root
                      else "Ordinary MSE in squared units (8 for the reference inputs).", report,
                      "migration_required" if removed else "compatible",
                      "The squared keyword is absent in 1.8.0." if removed else "The selected measure is supported by the target API.")
    require(call.positional_count == 0, "The constructor's positional arguments are outside the verified keyword coverage.")
    if symbol == ENCODER:
        require(set(args) <= {"sparse", "sparse_output"}, "Unexpected relevant arguments for this encoder.")
        require(not ("sparse" in args and "sparse_output" in args), "The old and new output settings conflict.")
        old = "sparse" in args
        value = args.get("sparse", args.get("sparse_output", True))
        require(type(value) is bool, "The output setting must be a known Boolean.")
        keyword = "sparse" if old else "sparse_output"
        status = ("deprecated" if target == "1.3.2" else "migration_required") if old else "compatible"
        change = ("The old sparse keyword is deprecated in 1.3.2." if status == "deprecated" else
                  "The sparse keyword is absent in 1.8.0." if status == "migration_required" else
                  "The target accepts the explicit or documented default output setting.")
        return Intent("preprocessing", (value,),
                      "Sparse matrix output (True)." if value else "Dense array output (False).",
                      f"OneHotEncoder({keyword}={value})", status, change)
    require(set(args) <= {"affinity", "metric", "linkage", "n_clusters"}, "Unexpected relevant clustering arguments.")
    require(not ("affinity" in args and "metric" in args), "The old and new distance settings conflict.")
    old = "affinity" in args
    metric = args.get("affinity", args.get("metric", "euclidean"))
    linkage = args.get("linkage", "ward")
    require(metric in {"euclidean", "manhattan", "cosine", "precomputed"} and linkage in {"average", "ward"},
            "The distance or linkage lacks sufficient reviewed evidence.")
    require(not (linkage == "ward" and metric != "euclidean"), "Ward linkage requires Euclidean distance.")
    require("n_clusters" not in args or (type(args["n_clusters"]) is int and args["n_clusters"] > 0),
            "The cluster-count setting is unresolved.")
    keyword = "affinity" if old else "metric"
    status = ("deprecated" if target == "1.3.2" else "migration_required") if old else "compatible"
    change = ("Affinity is deprecated in 1.3.2." if status == "deprecated" else
              "Affinity is absent in 1.8.0." if status == "migration_required" else
              "The target documents the selected distance and linkage.")
    return Intent("cluster", (metric, linkage, args.get("n_clusters")),
                  f"{metric.capitalize()} distance with {linkage} linkage.",
                  f"AgglomerativeClustering({keyword}='{metric}', linkage='{linkage}')", status, change)


def unresolved(call: CallFact, prior: str | None, target: str | None, reason: str,
               status: FindingStatus = "unresolved") -> Finding:
    return Finding(id=digest(["compatibility", call.id, prior, target])[:24], status=status,
                   impact="review", certainty="uncertain", prior=prior, target=target, before=call,
                   title="Review required", rationale=reason)


class CompatibilityReviewer:
    """Local keyless adapter to the same investigation and citation validators."""

    def __init__(self, index: Path = INDEX, *, service: InvestigationService | None = None):
        self.service = service or InvestigationService(index, strategy="fixed")

    def review(self, call: CallFact, prior: str | None, target: str | None) -> Finding:
        prior, target = version_label(prior), version_label(target)
        if target is None:
            return unresolved(call, prior, target, "Specify the exact target scikit-learn version.")
        if target not in TARGETS or (prior is not None and prior not in TARGETS):
            return unresolved(call, prior, target, "The exact prior or target snapshot is unsupported.", "unsupported")
        try:
            choice = intent(call, target)
        except UnresolvedIntent as exc:
            return unresolved(call, prior, target, str(exc))
        run = self.service.run(InvestigationInput(report=choice.report, prior=prior, target=target))
        response = run.response
        if response.status != "answer":
            finding = unresolved(call, prior, target, response.question or response.reason or "Evidence unavailable.",
                                 "unresolved" if response.status == "ask" else "insufficient_evidence")
            return finding.model_copy(update={"tool_calls": response.tool_calls, "provider_attempts": run.diagnostics.attempts})
        impact: Impact = {"compatible": "none", "deprecated": "advisory", "migration_required": "migration"}[choice.status]
        return Finding(
            id=digest(["compatibility", call.id, prior, target])[:24], status=choice.status, impact=impact,
            certainty="verified", prior=prior, target=target, before=call,
            title={"compatible": "Compatible target usage", "deprecated": "Deprecated argument",
                   "migration_required": "Migration required"}[choice.status],
            rationale="Explicit imported API, known protected settings and validated exact-target evidence.",
            expected_behavior=choice.behavior, observed_change=choice.change,
            action=response.action, claims=response.claims, sources=response.sources, verification=response.check,
            tool_calls=response.tool_calls, provider_attempts=run.diagnostics.attempts)


def reviewer_with_own_index() -> CompatibilityReviewer:
    """A reviewer for scored runs. Its search index is new and goes away with the process."""
    folder = tempfile.TemporaryDirectory()
    # The reviewer opens the index for every call, so the folder stays until the process ends.
    atexit.register(folder.cleanup)
    index = Path(folder.name) / "index.sqlite"
    build_index(CORPUS, index)
    # The longest allowed time, so that a slow computer does not change a decision.
    return CompatibilityReviewer(service=InvestigationService(index, strategy="fixed", budget_seconds=30))
