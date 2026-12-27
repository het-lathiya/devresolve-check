"""SARIF 2.1.0 output, and the wording that every output format shares."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from html import escape
import json
import re
from typing import get_args
from urllib.parse import quote

from .catalog.result import CheckResult, Finding, NotAnalysed, Reason
from .catalog.schema import Kind, Verdict

# The same number is in pyproject.toml. A test compares them.
VERSION = "0.1.0"
SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"

NOTES = (
    "An empty result does not mean that a project is safe to upgrade.",
    "Only changes listed in the catalog are checked. Other calls can still behave differently.",
    "A verified change was observed on the inputs of its saved runs. Other inputs can behave differently.",
    "With more groups than different rows, KMeans and k_means can number equal groups differently on the two versions.",
    "The inspected code was only read. It was never imported or run.",
    "Notebook cells are counted from the top, text cells included.",
)
KINDS = {
    "removed": "removed",
    "renamed": "renamed",
    "default_changed": "default changed",
    "added": "added",
    "deprecated": "deprecated",
    "behaviour": "behaviour changed",
}
VERDICTS = {
    "same_on_tested_inputs": "same result on the tested inputs",
    "same_after_alignment": "same result after alignment",
    "within_random_variation": "difference within random variation",
    "changed_default": "the default changed",
    "behaviour_change": "the call behaves differently",
    "breaks": "the call breaks",
    "warns": "the call gives a warning",
    "unresolved": "the runs gave no clear result",
    "not_tested": "not tested",
}
REASONS = {
    "dynamic_value": "An argument that matters is not a fixed value, or it is a value that was not tested.",
    "dynamic_arguments": "The call uses *args or **kwargs, which can hide an argument that matters.",
    "positional_argument": "A value without a name may be the argument that matters.",
    "unresolved_name": "The code does not make clear which function this name refers to.",
    "indirect_reference": "The function is passed on or stored, so its later call is not visible here.",
    "dynamic_lookup": "The function is looked up while the program runs.",
    "untriaged_change": "The call meets a change that has no reviewed entry in the catalog.",
    "unresolved_change": "The call meets a change whose runs gave no clear result.",
    "notebook_cell": "The notebook cell is not plain Python.",
    "unreadable_file": "The file or folder could not be read safely.",
    "scan_limit": "A size limit was reached, so later code was not read.",
    "excluded_folder": "A build, vendor or generated folder with Python code was not read.",
    "no_source_file": "There is no Python file or notebook to read at this path.",
    "older_version_only": "This code runs only with an older version of scikit-learn, not with the version to upgrade to.",
}
assert (set(REASONS), set(VERDICTS), set(KINDS)) == tuple(set(get_args(item)) for item in (Reason, Verdict, Kind))
# In these pairs the verdict only repeats the kind.
REPEATED = {("default_changed", "changed_default"), ("behaviour", "behaviour_change")}
LEVELS = {"breaks": "error"}


def clean(text: str) -> str:
    """One line without control, direction or other invisible characters."""
    return "".join(char if char.isprintable() else " " for char in text)


def md(value: str) -> str:
    """Plain text in Markdown: no HTML, table cell, code, link or emphasis can start in it."""
    escaped = re.sub(r"([\\`*_~\[\]()!#|])", r"\\\1", escape(clean(value), quote=False))
    return without_links(escaped)


def without_links(text: str) -> str:
    """Many viewers turn a bare address into a link and @name into a message to that person."""
    text = re.sub(r"(?i)\b(https?|ftp|file|javascript):", r"\1\\:", text)
    return re.sub(r"(?i)\bwww\.", r"www\\.", text).replace("@", "@<!-- -->")


def place(item: Finding | NotAnalysed) -> str:
    """The position inside the file. Lines of a notebook are counted inside their cell."""
    parts = [f"{name} {value}" for name, value in
             (("cell", item.cell), ("line", item.line), ("column", item.column)) if value is not None]
    return ", ".join(parts)


def change(finding: Finding) -> str:
    kind, effect = KINDS[finding.kind], VERDICTS[finding.verdict]
    if (finding.kind, finding.verdict) in REPEATED:
        return kind
    # A removed name already fails where it is imported, before any call.
    return f"{kind}, " + (effect.replace("the call", "its import or use") if about_name(finding) else effect)


def about_name(finding: Finding) -> bool:
    """Whether the function or class itself is gone or deprecated, and not one of its parameters."""
    return (finding.parameter is None and finding.condition == "any call"
            and finding.kind in ("removed", "renamed", "deprecated"))


def condition(finding: Finding) -> str:
    if finding.condition != "any call":
        return finding.condition
    return "every import or use of this name" if about_name(finding) else "every call, whatever its arguments"


def basis(finding: Finding) -> str:
    if finding.basis == "verified":
        return f"Verified by saved comparison runs: {', '.join(finding.run_ids)}."
    return "Only documented. No saved run confirms it."


def action(finding: Finding) -> str:
    return finding.action or "No recommended action."


def sentence(value: str) -> str:
    return value if value.endswith((".", "!", "?")) else value + "."


def text(value: str) -> dict:
    return {"text": clean(value)}


def location(item: Finding | NotAnalysed) -> dict:
    """A cell line is not a line of the notebook file, so a notebook gets no region.

    Its cell and line are a logical location instead. A viewer then opens the right
    file and shows the position as text, and never marks a wrong line.
    """
    physical: dict = {"artifactLocation": {"uri": quote(item.path, safe="/"), "uriBaseId": "SRCROOT"}}
    if item.cell is not None:
        return {"physicalLocation": physical,
                "logicalLocations": [{"name": f"cell {item.cell}", "fullyQualifiedName": place(item), "kind": "cell"}]}
    if item.line is not None:
        physical["region"] = {"startLine": item.line} | ({"startColumn": item.column} if item.column else {})
    return {"physicalLocation": physical}


def rule(finding: Finding) -> dict:
    subject = finding.symbol + (f", {finding.parameter}" if finding.parameter else "")
    return {
        "id": finding.entry_id,
        "shortDescription": text(f"{subject}: {KINDS[finding.kind]}"),
        "fullDescription": text(f"Before: {sentence(finding.old_behaviour)} After: {sentence(finding.new_behaviour)}"),
        "help": text(action(finding)),
        "defaultConfiguration": {"level": LEVELS.get(finding.verdict, "warning")},
        "properties": {"family": finding.family, "kind": finding.kind, "verdict": finding.verdict,
                       "basis": finding.basis},
    }


def fingerprints(findings: tuple[Finding, ...]) -> list[str]:
    """Identify a finding without its line, so that code added above it does not change the value."""
    seen: Counter[tuple] = Counter()
    values = []
    for finding in findings:
        key = (finding.entry_id, finding.path, finding.symbol, finding.condition)
        content = json.dumps([*key, seen[key]], ensure_ascii=True)
        values.append(sha256(content.encode("ascii")).hexdigest())
        seen[key] += 1
    return values


def message(finding: Finding, prior: str, target: str) -> str:
    # The run ids are properties of the result. In the message they would hide the advice.
    support = (f"Verified by {len(finding.run_ids)} saved comparison run{'s' * (len(finding.run_ids) > 1)}."
               if finding.run_ids else basis(finding))
    subject = finding.symbol + (f", {finding.parameter}" if finding.parameter else "")
    return (f"{subject}: {change(finding)}. Condition met: {sentence(condition(finding))} "
            f"In {prior}: {sentence(finding.old_behaviour)} In {target}: {sentence(finding.new_behaviour)} "
            f"Action: {sentence(action(finding))} {support}" + (f" {finding.note}" if finding.note else "")
            + (f" Position: {place(finding)}." if finding.cell is not None else ""))


def notification(item: NotAnalysed, indexes: dict[str, int], failed: bool) -> dict:
    found = {
        "descriptor": {"id": item.reason, "index": indexes[item.reason]},
        "level": "error" if failed else "warning",
        "message": text(f"Not analysed: {REASONS[item.reason]} {sentence(item.detail)}"
                        + (f" Position: {place(item)}." if item.cell is not None else "")),
        "locations": [location(item)],
    }
    properties = {"symbol": item.symbol, "entryIds": list(item.entry_ids)}
    return found | {"properties": {key: value for key, value in properties.items() if value}}


def render_sarif(result: CheckResult) -> str:
    """Items that were not analysed are notifications, not results.

    They report a limit of this check and not a problem in the code. As results they
    would appear as open problems in viewers that ignore the kind of a result.
    """
    rules: dict[str, dict] = {}
    for finding in result.findings:
        rules.setdefault(finding.entry_id, rule(finding))
    rule_indexes = {name: index for index, name in enumerate(rules)}
    reasons = sorted({item.reason for item in result.not_analysed})
    reason_indexes = {name: index for index, name in enumerate(reasons)}
    results = [{
        "ruleId": finding.entry_id,
        "ruleIndex": rule_indexes[finding.entry_id],
        "kind": "fail",
        "level": LEVELS.get(finding.verdict, "warning"),
        "message": text(message(finding, result.prior, result.target)),
        "locations": [location(finding)],
        "partialFingerprints": {"devresolveFinding/v1": fingerprint},
        "properties": {
            "findingId": finding.id, "condition": finding.condition, "conditionMet": finding.condition_met,
            "basis": finding.basis, "runIds": list(finding.run_ids),
            "evidence": [item.model_dump(mode="json") for item in finding.evidence],
            **({"blockedBy": finding.blocked_by} if finding.blocked_by else {}),
        },
    } for finding, fingerprint in zip(result.findings, fingerprints(result.findings), strict=True)]
    log = {
        "$schema": SCHEMA,
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {
                "name": "DevResolve",
                "semanticVersion": VERSION,
                "fullDescription": text(" ".join(NOTES)),
                "rules": list(rules.values()),
                "notifications": [{"id": name, "shortDescription": text(REASONS[name])} for name in reasons],
            }},
            "invocations": [{
                "executionSuccessful": result.status != "failed",
                "exitCode": result.exit_code,
                "toolExecutionNotifications": [notification(item, reason_indexes, result.status == "failed")
                                               for item in result.not_analysed],
            }],
            # The absolute place of the root is private, so only its meaning is given.
            "originalUriBaseIds": {"SRCROOT": {"description": text("The inspected folder.")}},
            "columnKind": "unicodeCodePoints",
            "results": results,
            "properties": {
                "status": result.status, "prior": result.prior, "target": result.target,
                "catalogDigest": result.catalog_digest, "coverage": result.coverage.model_dump(mode="json"),
                "notes": list(NOTES),
            },
        }],
    }
    return json.dumps(log, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
