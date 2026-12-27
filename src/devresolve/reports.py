"""Versioned migration reports and safe deterministic JSON/Markdown rendering."""

from collections import Counter
from dataclasses import asdict
from html import escape
import json
import math
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import Field, model_validator

from devresolve_server.investigation import REVIEWED_CORPUS, ReviewedEvidence
from devresolve_server.investigation_policy import decide
from devresolve_server.investigation_schemas import InvestigationInput, InvestigationResponse, StrictModel
from devresolve_server.retrieval import INDEX, ROOT
from devresolve_server.sources import TARGETS
from devresolve.comparison import Comparison, compare
from devresolve.compatibility import CompatibilityReviewer, Finding, intent, version_label
from devresolve.sarif import without_links
from devresolve.scanner import (
    CallFact, Coverage, KEYWORDS, SAFE_STRINGS, SYMBOLS, ScanLimits, ScanResult, digest, safe_name, scan,
)

SAMPLE_ROOT = ROOT / "samples" / "upgrade-evaluation-pipeline"
SAMPLE_TITLE = "Upgrade the evaluation pipeline"
REPORT_LIMITS = (
    "Static inspection of supported call identities and protected settings only; no submitted source was executed.",
    "Different argument expressions, unrecognized APIs, runtime behavior and whole-program resolution are outside the verified scope.",
    "Incomplete scans, unresolved values and ambiguous matches require review.",
    "A zero-match or zero-confirmed-issue result cannot establish repository-wide compatibility.",
    "Authored development evidence; no independent migration or scanner holdout score.",
)
SECRET = re.compile(r"(?i)(?:gh[pousr]_[\w]{8,}|github_pat_[\w]{8,}|sk-[\w-]{16,}|"
                    r"(?:api[_-]?key|password|credential|secret|token)\s*[:=]\s*[^\s,;]+|"
                    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|[a-z]:[\\/]Users[\\/]|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
VERIFIED_STATUS = {"compatible", "deprecated", "migration_required", "behavior_change", "preserved"}


def safe_text(value: str, *, limit: int = 2000):
    if (len(value) > limit or SECRET.search(value) or
            any(ord(char) < 32 and char not in "\t\n\r" for char in value)):
        raise ValueError("Unsafe or oversized report text.")


def safe_relative_path(value: str):
    path = PurePosixPath(value)
    if (not value or len(value) > 4000 or path.is_absolute() or "\\" in value or
            any(part in ("", ".", "..") or safe_name(part) != part for part in value.split("/"))):
        raise ValueError("Report locations must be safe repository-relative paths.")


def validate_call(call: CallFact):
    safe_relative_path(call.path)
    safe_text(call.scope, limit=1000)
    safe_text(call.context, limit=300)
    if (not re.fullmatch(r"[0-9a-f]{24}", call.id) or not re.fullmatch(r"[0-9a-f]{64}", call.fingerprint)
            or call.line < 1 or call.column < 1 or call.positional_count < 0 or call.unsupported_keywords < 0):
        raise ValueError("Invalid call identity or location.")
    if call.resolution == "resolved":
        if call.symbol not in SYMBOLS or call.module != call.symbol.rsplit(".", 1)[0]:
            raise ValueError("Unknown resolved API.")
    elif call.resolution != "unresolved" or call.symbol is not None or call.module is not None:
        raise ValueError("Unresolved calls cannot assert an API identity.")
    if call.reason not in ("explicit_supported_import", "uncertain_or_shadowed_import", "human_clarified"):
        raise ValueError("Unknown resolution rationale.")
    unknown = set(call.unknown_arguments)
    if (not set(call.arguments) <= KEYWORDS or not unknown <= KEYWORDS or
            unknown.intersection(call.arguments) or len(unknown) != len(call.unknown_arguments)):
        raise ValueError("Invalid protected argument facts.")
    for value in call.arguments.values():
        if value is None or type(value) is bool:
            continue
        if type(value) in (int, float) and abs(value) <= 10**9 and math.isfinite(value):
            continue
        if isinstance(value, str) and value in SAFE_STRINGS:
            continue
        raise ValueError("Unsupported literal in a report.")


class ScanSummary(StrictModel):
    status: Literal["complete", "partial", "failed"]
    snapshot_digest: str
    coverage: Coverage
    limits: ScanLimits
    diagnostics: list[dict[str, str]]

    @model_validator(mode="after")
    def consistent(self):
        c = self.coverage
        if (not re.fullmatch(r"[0-9a-f]{64}", self.snapshot_digest) or
                any(value < 0 for value in asdict(c).values()) or
                c.files_considered != c.files_inspected + c.files_skipped + c.parse_failures or
                len(self.diagnostics) > self.limits.max_diagnostics):
            raise ValueError("Invalid scan coverage.")
        for entry in self.diagnostics:
            if set(entry) != {"path", "code"} or not re.fullmatch(r"[a-z_]+", entry["code"]):
                raise ValueError("Invalid scan diagnostic.")
            if entry["path"] != ".":
                safe_relative_path(entry["path"])
        return self


def summarize_scan(result: ScanResult) -> ScanSummary:
    return ScanSummary(status=result.status, snapshot_digest=result.snapshot_digest, coverage=result.coverage,
                       limits=result.limits, diagnostics=result.diagnostics)


class ReportSummary(StrictModel):
    result: Literal["scan_failed", "partial_analysis", "no_relevant_calls", "unresolved_analysis",
                    "confirmed_findings", "no_confirmed_incompatibilities"]
    reviewed_files: int = Field(ge=0)
    skipped_files: int = Field(ge=0)
    failed_files: int = Field(ge=0)
    findings: int = Field(ge=0)
    verified: int = Field(ge=0)
    unresolved: int = Field(ge=0)
    counts: dict[str, int]


def summary_for(before: ScanSummary, after: ScanSummary | None, findings: list[Finding]) -> ReportSummary:
    scans = [before] if after is None else [before, after]
    counts = dict(sorted(Counter(finding.status for finding in findings).items()))
    unresolved = sum(finding.certainty == "uncertain" for finding in findings)
    states = {item.status for item in scans}
    if states == {"failed"}:
        result = "scan_failed"
    elif states != {"complete"}:
        result = "partial_analysis"
    elif not findings:
        result = "no_relevant_calls"
    elif unresolved:
        result = "unresolved_analysis"
    elif any(finding.impact in ("migration", "advisory", "behavior") for finding in findings):
        result = "confirmed_findings"
    else:
        result = "no_confirmed_incompatibilities"
    return ReportSummary(result=result, reviewed_files=sum(item.coverage.files_inspected for item in scans),
                         skipped_files=sum(item.coverage.files_skipped for item in scans),
                         failed_files=sum(item.coverage.parse_failures for item in scans), findings=len(findings),
                         verified=len(findings) - unresolved, unresolved=unresolved, counts=counts)


Clarification = Literal["rmse", "mse", "dense", "sparse", "manhattan_average", "euclidean_average", "match_candidate"]


class Disposition(StrictModel):
    finding_id: str
    decision: Literal["approved", "rejected", "uncertain"]
    verification_status: Literal["verified", "unresolved", "insufficient_evidence"]
    clarification: Clarification | None = None
    candidate_id: str | None = None
    resolution: Finding | None = None

    @model_validator(mode="after")
    def consistent(self):
        if self.resolution is not None and self.clarification is None:
            raise ValueError("A derived resolution requires a typed human clarification.")
        if (self.clarification == "match_candidate") != (self.candidate_id is not None):
            raise ValueError("A candidate ID is required only for a matching clarification.")
        if self.decision == "approved" and self.verification_status != "verified":
            raise ValueError("Unverified findings cannot be approved.")
        return self


def verify_finding(finding: Finding, reviewed: ReviewedEvidence, prior: str | None, target: str | None):
    if (not re.fullmatch(r"[0-9a-f]{24}", finding.id) or finding.prior != prior or finding.target != target
            or (finding.certainty == "verified") != (finding.status in VERIFIED_STATUS)):
        raise ValueError("Finding identity, versions or certainty are inconsistent.")
    for call in [finding.before, finding.after, *finding.candidate_after]:
        if call:
            validate_call(call)
    for value in (finding.title, finding.rationale, finding.expected_behavior, finding.observed_change, finding.verification):
        if value is not None:
            safe_text(value)
    for claim in finding.claims:
        safe_text(claim.text)
    for source in finding.sources:
        row = reviewed.records.get(source.id)
        if (not row or row["version"] != target or row["historical_version"] or
                source.version != target or source.url != row["url"] + "#" + row["anchor"]):
            raise ValueError("Report citation is not reviewed current-target evidence.")
    if finding.certainty == "verified":
        if prior is not None and prior not in TARGETS:
            raise ValueError("A verified finding cannot assert an unsupported prior snapshot.")
        InvestigationResponse(request_id="review-validation", status="answer", mode="local",
                              target=finding.target, action=finding.action, claims=finding.claims,
                              sources=finding.sources, check=finding.verification, question=None,
                              reason=None, tool_calls=0)
        # Reconstruct the finite policy from the retained facts. A content digest
        # and canonical URLs alone cannot bind an action or claim to those facts.
        original = intent(finding.before or finding.after, target)
        desired = decide(InvestigationInput(report=original.report, prior=prior, target=target))
        expected, observed = original.behavior, original.change
        claims = list(desired.claims)
        status = original.status
        if finding.before and finding.after:
            if prior not in TARGETS:
                raise ValueError("A verified comparison requires both exact supported snapshots.")
            initial = intent(finding.before, prior)
            proposed = intent(finding.after, target)
            if (initial.family != proposed.family or initial.status == "migration_required" or
                    (initial.family == "cluster" and initial.protected[2] != proposed.protected[2])):
                raise ValueError("The paired facts are outside the verified comparison coverage.")
            expected, observed = initial.behavior, proposed.behavior + " " + proposed.change
            status = ("migration_required" if proposed.status == "migration_required" else
                      "behavior_change" if initial.protected != proposed.protected else "preserved")
            proposed_decision = decide(InvestigationInput(report=proposed.report, prior=prior, target=target))
            claims = list({digest(claim.model_dump()): claim for claim in [*claims, *proposed_decision.claims]}.values())
        impact = {"compatible": "none", "preserved": "none", "deprecated": "advisory",
                  "migration_required": "migration", "behavior_change": "behavior"}[status]
        if (finding.action != desired.action or finding.claims != claims or finding.verification != desired.check
                or finding.expected_behavior != expected or finding.observed_change != observed
                or finding.status != status or finding.impact != impact):
            raise ValueError("Verified report semantics conflict with the reviewed migration policy.")


class MigrationReport(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    report_id: str
    analysis_mode: Literal["compatibility", "comparison"]
    project: Literal["Local repository review", "Upgrade the evaluation pipeline"]
    sample: bool
    prior: str | None
    target: str | None
    source_corpus_identity: str
    before: ScanSummary
    after: ScanSummary | None = None
    summary: ReportSummary
    findings: list[Finding] = Field(max_length=10_000)
    limitations: list[str]
    review_disposition: Literal["pending", "in_progress", "reviewed", "cancelled"] = "pending"
    review_origin: Literal["interactive", "scripted_demo", "browser_sample"] | None = None
    decisions: list[Disposition] = Field(default_factory=list)

    def logical_payload(self) -> dict:
        # Human review status is separate from the immutable analysis identity.
        return self.model_dump(mode="json", exclude={"report_id", "review_disposition", "review_origin", "decisions"})

    @model_validator(mode="after")
    def consistent(self):
        if ((self.analysis_mode == "comparison") != (self.after is not None)
                or self.sample != (self.project == SAMPLE_TITLE)
                or self.source_corpus_identity != REVIEWED_CORPUS
                or self.summary != summary_for(self.before, self.after, self.findings)
                or self.report_id != digest(self.logical_payload())
                or any(value != version_label(value) and value != "unsupported" for value in (self.prior, self.target))):
            raise ValueError("Report identity, coverage, or versions are inconsistent.")
        ids = {finding.id for finding in self.findings}
        decisions = [decision.finding_id for decision in self.decisions]
        if (len(ids) != len(self.findings) or len(set(decisions)) != len(decisions)
                or not set(decisions) <= ids
                or (self.review_disposition == "pending" and (decisions or self.review_origin))
                or (self.review_disposition != "pending" and self.review_origin is None)
                or (self.review_disposition == "in_progress" and (not decisions or set(decisions) == ids))
                or (self.review_disposition == "reviewed" and set(decisions) != ids)):
            raise ValueError("Report finding and review decision counts are inconsistent.")
        reviewed = ReviewedEvidence()
        for finding in self.findings:
            if self.analysis_mode == "comparison" and finding.certainty == "verified" and not (finding.before and finding.after):
                raise ValueError("Verified comparisons require both source locations.")
            verify_finding(finding, reviewed, self.prior, self.target)
            if any(call.reason == "human_clarified" for call in [finding.before, finding.after] if call):
                raise ValueError("Original scan facts cannot be replaced by human clarifications.")
        originals = {finding.id: finding for finding in self.findings}
        selected = set()
        for decision in self.decisions:
            original = originals[decision.finding_id]
            if decision.resolution:
                if self.analysis_mode == "comparison" and decision.resolution.certainty == "verified" and not (
                        decision.resolution.before and decision.resolution.after):
                    raise ValueError("Verified comparison resolutions require both source locations.")
                verify_finding(decision.resolution, reviewed, self.prior, self.target)
                for first, second in ((original.before, decision.resolution.before), (original.after, decision.resolution.after)):
                    if first and (not second or (first.path, first.line, first.column) != (second.path, second.line, second.column)):
                        raise ValueError("Clarified findings must retain the original source locations.")
            if decision.candidate_id:
                if (decision.candidate_id not in {call.id for call in original.candidate_after}
                        or decision.candidate_id in selected):
                    raise ValueError("An ambiguous candidate must be listed and selected at most once.")
                selected.add(decision.candidate_id)
                if not decision.resolution or not decision.resolution.after or decision.resolution.after.id != decision.candidate_id:
                    raise ValueError("The derived match must use the selected candidate.")
            effective = decision.resolution or original
            if decision.decision == "approved" and effective.certainty != "verified":
                raise ValueError("Approval must reference a verified original or clarified finding.")
        for text in self.limitations:
            safe_text(text)
        if tuple(self.limitations) != REPORT_LIMITS:
            raise ValueError("Required report limitations are missing.")
        return self


def create_report(before: ScanResult, after: ScanResult | None, findings: list[Finding],
                  prior: str | None, target: str | None, *, sample: bool = False) -> MigrationReport:
    old, new = summarize_scan(before), summarize_scan(after) if after is not None else None
    payload = {
        "schema_version": "1.0", "analysis_mode": "comparison" if new else "compatibility",
        "project": SAMPLE_TITLE if sample else "Local repository review", "sample": sample,
        "prior": version_label(prior), "target": version_label(target),
        "source_corpus_identity": REVIEWED_CORPUS, "before": old.model_dump(mode="json"),
        "after": new.model_dump(mode="json") if new else None,
        "summary": summary_for(old, new, findings).model_dump(mode="json"),
        "findings": [finding.model_dump(mode="json") for finding in findings], "limitations": list(REPORT_LIMITS),
    }
    return MigrationReport.model_validate_json(json.dumps({"report_id": digest(payload), **payload}))


def report_from_comparison(result: Comparison, prior: str | None, target: str | None,
                           *, sample: bool = False) -> MigrationReport:
    return create_report(result.before, result.after, result.findings, prior, target, sample=sample)


def sample_report(index: Path = INDEX) -> MigrationReport:
    result = compare(SAMPLE_ROOT / "before", SAMPLE_ROOT / "after", "1.3.2", "1.8.0", CompatibilityReviewer(index))
    return report_from_comparison(result, "1.3.2", "1.8.0", sample=True)


def md(value) -> str:
    text = escape(str(value).replace("\n", " ").replace("\r", " "), quote=True)
    text = re.sub(r"([\\`*_\[\]()!#|])", r"\\\1", text)
    # Only verified evidence sources may be link destinations.
    return without_links(text)


def describe_call(call: CallFact) -> str:
    return (f"{call.path}:{call.line}:{call.column} · {call.scope} · {call.symbol or 'Unresolved API'} · "
            + json.dumps(call.arguments, ensure_ascii=False, sort_keys=True)
            + (f" · unknown: {', '.join(call.unknown_arguments)}" if call.unknown_arguments else ""))


def describe_action(action) -> str:
    if action.kind == "replace_function":
        return f"Use {action.new}; remove {', '.join(action.drop)}."
    if action.kind == "rename_arg":
        linkage = f", keep linkage={action.linkage!r}" if action.linkage else ""
        return f"Use {action.new}={action.value!r} in {action.symbol}{linkage}."
    arguments = ", ".join(f"{key}={value!r}" for key, value in action.arguments.items())
    return f"Use {action.symbol}({arguments})." + (f" Drop {', '.join(action.drop)}." if action.drop else "")


def render_markdown(report: MigrationReport) -> str:
    validated = MigrationReport.model_validate_json(report.model_dump_json())
    s = validated.summary
    lines = [f"# {md(report.project)}", "", f"Report {md(report.report_id)} (schema 1.0)", "",
             f"- Analysis: {md(report.analysis_mode)} | {md(report.prior)} → {md(report.target)}",
             f"- Coverage: {md(s.result)}; {s.reviewed_files} reviewed files, {s.skipped_files} skipped, {s.failed_files} failed",
             f"- Findings: {s.findings}; {s.verified} evidence-verified; {s.unresolved} require review",
             f"- Review disposition: {md(report.review_disposition)}",
             f"- Original input: {md(report.before.snapshot_digest)}",
             f"- Exact corpus: {md(report.source_corpus_identity)}"]
    if report.review_origin:
        lines.append(f"- Review origin: {md(report.review_origin)}")
    if report.after:
        lines.append(f"- Proposed input: {md(report.after.snapshot_digest)}")
    if report.sample:
        lines.append("- Authored sample project; static analysis only.")
    lines += ["", "| Finding category | Count |", "| --- | ---: |"]
    lines.extend(f"| {md(status)} | {count} |" for status, count in s.counts.items())
    decisions = {decision.finding_id: decision for decision in report.decisions}
    for finding in report.findings:
        lines += ["", f"## {md(finding.title)}", "", f"- ID: {md(finding.id)}",
                  f"- Status: {md(finding.status)} · Impact: {md(finding.impact)} · Certainty: {md(finding.certainty)}"]
        if finding.before:
            lines.append(f"- Original: {md(describe_call(finding.before))}")
        if finding.after:
            lines.append(f"- Proposed: {md(describe_call(finding.after))}")
        for candidate in finding.candidate_after:
            lines.append(f"- Possible match: {md(describe_call(candidate))}")
        if finding.candidate_count > len(finding.candidate_after):
            lines.append(f"- Additional candidates: {finding.candidate_count - len(finding.candidate_after)}")
        lines.append(f"- Rationale: {md(finding.rationale)}")
        if finding.expected_behavior:
            lines.append(f"- Intended behavior: {md(finding.expected_behavior)}")
        if finding.observed_change:
            lines.append(f"- Proposed behavior: {md(finding.observed_change)}")
        if finding.action:
            lines.append(f"- Recommended action: {md(describe_action(finding.action))}")
            lines.append(f"- Verification: {md(finding.verification)}")
        for claim in finding.claims:
            lines.append(f"- Claim: {md(claim.text)}")
        for source in finding.sources:
            lines.append(f"- Evidence: [{md(source.id)}]({source.url})")
        if decision := decisions.get(finding.id):
            lines.append(f"- Human disposition: {md(decision.decision)}")
            lines.append(f"- Review verification: {md(decision.verification_status)}")
            if decision.clarification:
                lines.append(f"- Human clarification: {md(decision.clarification)}")
            if decision.resolution:
                lines.append(f"- Derived result: {md(decision.resolution.status)} · {md(decision.resolution.observed_change or decision.resolution.rationale)}")
                if decision.resolution.action:
                    lines.append(f"- Clarified recommendation: {md(describe_action(decision.resolution.action))}")
                    for source in decision.resolution.sources:
                        lines.append(f"- Clarified evidence: [{md(source.id)}]({source.url})")
        else:
            lines.append("- Human disposition: pending")
    lines += ["", "## Limitations", "", *(f"- {md(text)}" for text in report.limitations), ""]
    return "\n".join(lines)


def export_report(report: MigrationReport, output: Path) -> None:
    validated = MigrationReport.model_validate_json(report.model_dump_json())
    output.mkdir(parents=True, exist_ok=True)
    # Stage both files before replacing their final names.
    with TemporaryDirectory(dir=output) as staging:
        json_file, md_file = Path(staging) / "review.json", Path(staging) / "review.md"
        json_file.write_text(validated.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
        md_file.write_text(render_markdown(validated), encoding="utf-8", newline="\n")
        json_file.replace(output / "review.json")
        md_file.replace(output / "review.md")


def generate_report(*, root: Path | None = None, before: Path | None = None, after: Path | None = None,
                    prior: str | None, target: str | None, index: Path = INDEX) -> MigrationReport:
    reviewer = CompatibilityReviewer(index)
    if root is not None and before is None and after is None:
        result = scan(root)
        findings = [reviewer.review(call, prior, target) for call in result.calls]
        return create_report(result, None, findings, prior, target)
    if root is None and before is not None and after is not None:
        return report_from_comparison(compare(before, after, prior, target, reviewer), prior, target)
    raise ValueError("Provide one repository root or both before and after snapshots.")
