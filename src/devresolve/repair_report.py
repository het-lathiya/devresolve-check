"""The four report formats for the comparison of two copies of a project."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from hashlib import sha256
import json
from urllib.parse import quote

from .repairs import PAIR_DETAILS, CitedEntry, Pair, PairResult, Place
from .sarif import (KINDS, LEVELS, NOTES, REASONS, SCHEMA, VERDICTS, VERSION, clean, location, md, notification,
                    place, sentence, text)

PAIR_NOTES = (
    "Preserved means that saved runs of exactly this edit, or of this unedited call, agree on their inputs. "
    "Other inputs can still differ.",
    "Documented means that only the documentation says so. No saved run confirms it.",
    "For KMeans and k_means, preserved means the same groups, not always the same group numbers. With more groups than "
    "different rows, when both versions give a ConvergenceWarning, the numbers of equal groups, the order of the "
    "centres and n_iter_ can differ. Code of the project that may use them gets undecided instead.",
    "An edited call that no evidence covers is listed as undecided, never as preserved.",
    "Code outside scikit-learn calls is counted but not judged. An alias of an object, a factory that makes it and a "
    "setting from another file are followed by their names only. Not followed: an unchanged decorator, a changed caller, "
    "a module that is patched in an unusual way, code in a text for exec or eval, and objects that were saved to a file. "
    "Test the project before the upgrade.",
    "When two folders are compared, files other than Python and notebooks are compared by content only. One that was "
    "changed, added or removed is named, and its effect is not judged. Text files such as .md, .rst and .txt are taken "
    "as documentation, so a setting in one of them is not seen. Requirements and constraints files count.",
    *NOTES[4:],
)
TITLES = {
    "changed": ("Changed", "No call with a proved or documented change was found."),
    "undecided": ("Undecided", "No undecided call."),
    "documented": ("Documented, not verified", "No call rests on the documentation alone."),
    "preserved": ("Preserved", "No call was proved to keep its behaviour."),
}
COVERAGE = {
    "files_before": "Files inspected before the edit",
    "files_after": "Files inspected after the edit",
    "calls_before": "Checked calls before the edit",
    "calls_after": "Checked calls after the edit",
    "pairs_edited": "Matched calls that were edited",
    "pairs_unedited": "Matched calls that were not edited",
    "unedited_without_known_change": "Unedited calls that meet no listed change",
    "other_edits": "Other lines that were edited, added, removed or moved, not judged",
    "calls_outside_catalog": "Calls to functions that are not in the catalog",
    "other_files_changed": "Other files that were changed, added or removed, not judged",
    "other_files_not_compared": "Other files that could not be compared",
    "other_files_equal": "Other files that are equal in both copies",
}
FILES = {
    "changed": ("Changed", "Another file has a different content."),
    "added": ("Added", "Another file is only in the copy after the edit."),
    "removed": ("Removed", "Another file is only in the copy before the edit."),
    "not_compared": ("Not compared", "Another file could not be compared."),
    "not_listed": ("Not listed", "More files differ or were not compared than are listed."),
}
STATUSES = {
    "complete": "complete",
    "partial": "partial, some code was not analysed",
    "failed": "failed, one of the projects could not be read",
}


def where(item: Place | None, settings: tuple[str, ...], symbol: str | None) -> str:
    if item is None:
        return "no matching call"
    return ", ".join([item.path, place(item), *([symbol] if symbol else []), *settings])


def pair_facts(pair: Pair) -> list[tuple[str, str]]:
    basis = {"verified": f"Verified by saved comparison runs: {', '.join(pair.run_ids)}.",
             "documented_only": "Only documented. No saved run confirms it.", None: ""}[pair.basis]
    facts = [("Before", where(pair.before, pair.settings_before, pair.symbol_before)),
             ("After", where(pair.after, pair.settings_after, pair.symbol_after)),
             ("Edited", "yes" if pair.edited else "no"), ("Reason", pair.detail), ("Basis", basis),
             ("Catalog entries", ", ".join(pair.entry_ids))]
    return [(name, value) for name, value in facts if value]


def heading(pair: Pair) -> str:
    item = pair.after or pair.before
    return ", ".join(part for part in (item.path, place(item), pair.symbol_after or pair.symbol_before) if part)


def entry_facts(entry: CitedEntry, result: PairResult) -> list[tuple[str, str]]:
    return [("Change", f"{KINDS[entry.kind]}, {VERDICTS[entry.verdict]}"), (f"In {result.prior}", entry.old_behaviour),
            (f"In {result.target}", entry.new_behaviour), ("Action", entry.action or "No recommended action.")]


def sections(result: PairResult) -> list[tuple[str, str, list[tuple[str, list[tuple[str, str]]]]]]:
    """The title with its count, the text for an empty section, and the items with their facts."""
    found = [(title, empty, [(heading(pair), pair_facts(pair)) for pair in result.pairs if pair.status == status])
             for status, (title, empty) in TITLES.items()]
    unread = [(", ".join(part for part in (unread.item.path, place(unread.item)) if part),
               [("Copy", unread.side), ("Reason", REASONS[unread.item.reason]), ("Detail", unread.item.detail)])
              for unread in result.unread]
    entries = [(entry.id, entry_facts(entry, result)) for entry in result.entries]
    others = [(item.path, [(FILES[item.change][0], item.detail)]) for item in result.other_files]
    parts = [*found, ("Not analysed", "No unread file or cell to report.", unread),
             ("Cited catalog entries", "No entry was cited.", entries)]
    counted = [(f"{title}: {len(items)}", empty, items) for title, empty, items in parts]
    # The count is complete, also when the list is not.
    number = result.coverage.other_files_changed + result.coverage.other_files_not_compared
    counted.insert(len(found), (f"Other files that differ or were not compared: {number}", "No other file to report.",
                                others))
    return counted


def summary(result: PairResult) -> list[tuple[str, str]]:
    counts = Counter(pair.status for pair in result.pairs)
    return [("Upgrade", f"scikit-learn {result.prior} to {result.target}"), ("Status", STATUSES[result.status]),
            ("Calls", ", ".join(f"{counts[status]} {status}" for status in TITLES)),
            ("Catalog", result.catalog_digest)]


def pairs_text(result: PairResult) -> str:
    lines = ["DevResolve comparison", *(f"{name}: {value}" for name, value in summary(result))]
    for title, empty, items in sections(result):
        lines += ["", title]
        if not items:
            lines.append(f"  {empty}")
        for number, (name, facts) in enumerate(items, 1):
            lines += ["", f"  {number}. {clean(name)}"]
            lines += [f"     {label}: {clean(value)}" for label, value in facts]
    lines += ["", "Coverage", *(f"  {label}: {getattr(result.coverage, name)}" for name, label in COVERAGE.items())]
    lines += ["", "Please note", *(f"  - {note}" for note in PAIR_NOTES)]
    return "\n".join(lines) + "\n"


def pairs_markdown(result: PairResult) -> str:
    lines = ["# DevResolve comparison", "", *(f"- {name}: {md(value)}" for name, value in summary(result))]
    for title, empty, items in sections(result):
        lines += ["", f"## {title}"]
        if not items:
            lines += ["", empty]
        for number, (name, facts) in enumerate(items, 1):
            lines += ["", f"### {number}. {md(name)}", ""]
            lines += [f"- **{label}:** {md(value)}" for label, value in facts]
    lines += ["", "## Coverage", "", "| Measure | Count |", "| --- | ---: |"]
    lines += [f"| {label} | {getattr(result.coverage, name)} |" for name, label in COVERAGE.items()]
    lines += ["", "## Please note", "", *(f"- {note}" for note in PAIR_NOTES)]
    return "\n".join(lines) + "\n"


def pairs_json(result: PairResult) -> str:
    used = sorted({pair.reason for pair in result.pairs if pair.reason} | {item.item.reason for item in result.unread})
    report = {"tool": "devresolve", "exit_code": result.exit_code, "notes": list(PAIR_NOTES),
              "reasons": {name: meaning(name) for name in used}, "result": result.model_dump(mode="json")}
    return json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def meaning(reason: str) -> str:
    if reason.startswith("file_"):
        return FILES[reason.removeprefix("file_")][1]
    return PAIR_DETAILS.get(reason) or REASONS[reason]


def rule(entry: CitedEntry) -> dict:
    subject = entry.symbol + (f", {entry.parameter}" if entry.parameter else "")
    return {
        "id": entry.id,
        "shortDescription": text(f"{subject}: {KINDS[entry.kind]}"),
        "fullDescription": text(f"Before: {sentence(entry.old_behaviour)} After: {sentence(entry.new_behaviour)}"),
        "help": text(entry.action or "No recommended action."),
        "defaultConfiguration": {"level": LEVELS.get(entry.verdict, "warning")},
        "properties": {"kind": entry.kind, "verdict": entry.verdict},
    }


def properties(pair: Pair) -> dict:
    return {"pairId": pair.id, "status": pair.status, "basis": pair.basis, "edited": pair.edited,
            "before": pair.before.model_dump(mode="json") if pair.before else None,
            "settingsBefore": list(pair.settings_before), "settingsAfter": list(pair.settings_after),
            "entryIds": list(pair.entry_ids), "runIds": list(pair.run_ids)}


def pairs_sarif(result: PairResult) -> str:
    """Only a changed call is a result. An undecided or merely documented pair and another file are notifications.

    A preserved pair is no problem and no limit of the check, so it is only counted in the properties.
    """
    entries = {entry.id: entry for entry in result.entries}
    changed = [pair for pair in result.pairs if pair.status == "changed"]
    still_open = [pair for pair in result.pairs if pair.status in ("undecided", "documented")]
    rules = list(dict.fromkeys(pair.entry_ids[0] for pair in changed))
    codes = sorted({pair.reason or "documented" for pair in still_open} | {item.item.reason for item in result.unread}
                   | {f"file_{item.change}" for item in result.other_files})
    indexes = {name: index for index, name in enumerate(codes)}
    results, seen = [], Counter()
    for pair in changed:
        entry = entries[pair.entry_ids[0]]
        spot = pair.after or pair.before
        key = json.dumps([entry.id, spot.path, pair.symbol_after, pair.settings_before, pair.settings_after])
        seen[key] += 1
        results.append({
            "ruleId": entry.id, "ruleIndex": rules.index(entry.id), "kind": "fail",
            "level": LEVELS.get(entry.verdict, "warning"),
            "message": text(f"{pair.detail} Before: {where(pair.before, pair.settings_before, pair.symbol_before)}. "
                            f"After: {where(pair.after, pair.settings_after, pair.symbol_after)}. "
                            f"In {result.prior}: {sentence(entry.old_behaviour)} "
                            f"In {result.target}: {sentence(entry.new_behaviour)}"),
            "locations": [location(spot)],
            "partialFingerprints": {"devresolvePair/v1": sha256(f"{key}{seen[key]}".encode()).hexdigest()},
            "properties": properties(pair),
        })
    notes = [{
        "descriptor": {"id": pair.reason or "documented", "index": indexes[pair.reason or "documented"]},
        "level": "warning" if pair.reason else "note",
        "message": text(f"{'Undecided' if pair.reason else 'Documented, not verified'}: {pair.detail}"),
        "locations": [location(pair.after or pair.before)],
        "properties": properties(pair),
    } for pair in still_open]
    unread = [notification(item.item, indexes, result.status == "failed") for item in result.unread]
    for shown, item in zip(unread, result.unread, strict=True):
        shown["properties"]["side"] = item.side
    others = [{
        "descriptor": {"id": f"file_{item.change}", "index": indexes[f"file_{item.change}"]},
        "level": "warning",
        "message": text(f"{FILES[item.change][0]}: {item.detail}"),
        "locations": [{"physicalLocation": {"artifactLocation": {"uri": quote(item.path, safe="/"),
                                                                 "uriBaseId": "SRCROOT"}}}],
    } for item in result.other_files]
    log = {
        "$schema": SCHEMA,
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {
                "name": "DevResolve",
                "semanticVersion": VERSION,
                "fullDescription": text(" ".join(PAIR_NOTES)),
                "rules": [rule(entries[name]) for name in rules],
                "notifications": [{"id": name, "shortDescription": text(
                    "Only the documentation says that the behaviour stays." if name == "documented" else meaning(name))}
                    for name in codes],
            }},
            "invocations": [{"executionSuccessful": result.status != "failed", "exitCode": result.exit_code,
                             "toolExecutionNotifications": [*notes, *unread, *others]}],
            "originalUriBaseIds": {"SRCROOT": {"description": text(
                "The folder with the code after the edit. A call or a file without a counterpart there is in the other "
                "one.")}},
            "columnKind": "unicodeCodePoints",
            "results": results,
            "properties": {
                "status": result.status, "prior": result.prior, "target": result.target,
                "catalogDigest": result.catalog_digest, "coverage": result.coverage.model_dump(mode="json"),
                "pairs": dict(Counter(pair.status for pair in result.pairs)), "notes": list(PAIR_NOTES),
            },
        }],
    }
    return json.dumps(log, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


PAIR_FORMATS: dict[str, Callable[[PairResult], str]] = {
    "text": pairs_text, "json": pairs_json, "markdown": pairs_markdown, "sarif": pairs_sarif}
