"""Count the saved answers of the check by project and by call, and write the totals. No name leaves this file."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
import json
from math import sqrt
from pathlib import Path, PurePosixPath
from random import Random
import re
from typing import Any

from devresolve.catalog.loader import SOURCE, load_catalog, load_run, read_json
from devresolve.catalog.result import CheckResult, Finding
from devresolve.catalog.schema import Catalog, Run, digest, strings
from devresolve.registry.source import source_digest

from .sample import HERE, PRIVATE, SAMPLE, StudyError, load_drawn, rules, save
from .scan import SCANS, SOURCES

RESULTS = HERE / "results.json"
READING, VERDICTS, FAULTS = PRIVATE / "reading.json", PRIVATE / "verdicts.json", PRIVATE / "faults.json"
CHECKER = ("src/devresolve/checker.py", "src/devresolve/cli.py", "src/devresolve/scanner.py", "src/devresolve/uses.py")
KINDS = ("any_finding", "condition_met", "silent", "fails", "documentation_only")
VERSIONS = ("below_1_4", "allows_1_4", "says_nothing", "unclear")
# Totals and short sentences only. A path, an address, a mail or a name of a repository needs one of the others.
PLAIN = re.compile(r"[A-Za-z0-9 _.,:;()'%=+-]*")
MORE_PLACES = re.compile(r"(\d+) more unread places are not listed\.")


def wilson(count: int, of: int, z: float) -> dict[str, Any]:
    """The share with its interval, which stays inside 0 and 1 also for small counts."""
    if not of:
        return {"of": 0, "share": None, "low": None, "high": None}
    share, square = count / of, z * z
    middle = (share + square / (2 * of)) / (1 + square / of)
    half = z * sqrt(share * (1 - share) / of + square / (4 * of * of)) / (1 + square / of)
    return {"of": of, "share": round(share, 4), "low": round(max(0.0, middle - half), 4),
            "high": round(min(1.0, middle + half), 4)}


def proves_silence(run: Run) -> bool:
    """The rule behind the list "Silent" of the Changes page: the same call, a value on both versions, no warning, and
    another result. The page itself reads the texts of an entry, and its test compares it with this rule."""
    before, after = run.prior_result, run.target_result
    return (run.prior_inputs == run.target_inputs and before["outcome"] == after["outcome"] == "value"
            and not after["warnings"] and run.verdict in ("changed_default", "behaviour_change"))


def silent_entries(catalog: Catalog, directory: Path = SOURCE) -> set[str]:
    return {entry.id for entry in catalog.entries
            if any(proves_silence(load_run(directory / "runs", name)) for name in entry.run_ids)}


def in_tests_or_examples(path: str, rule: dict[str, Any]) -> bool:
    place = PurePosixPath(path.casefold())
    return bool(set(place.parts[:-1]) & set(rule["folders"]) or re.match(rule["file_names"], place.stem))


def kinds_of(finding: Finding, silent: set[str]) -> set[str]:
    """The rows of the table that one finding belongs to."""
    kinds = {"any_finding"}
    if finding.basis == "documented_only":
        return kinds | {"documentation_only"}
    if finding.condition_met is True:
        kinds.add("condition_met")
        kinds |= {"silent"} if finding.entry_id in silent else set()
        kinds |= {"fails"} if finding.verdict == "breaks" else set()
    return kinds


class Tally:
    """Projects and places in the code for one row."""

    def __init__(self):
        self.projects: set[int] = set()
        self.elsewhere: set[int] = set()
        self.places: set[tuple] = set()
        self.tests: set[tuple] = set()

    def add(self, project: int, item: Any, test: bool) -> None:
        place = project, item.path, item.cell, item.line, item.column
        self.projects.add(project)
        self.places.add(place)
        if test:
            self.tests.add(place)
        else:
            self.elsewhere.add(project)

    def counts(self) -> dict[str, int]:
        return {"projects": len(self.projects), "projects_in_other_code": len(self.elsewhere),
                "calls": len(self.places), "calls_in_tests_or_examples": len(self.tests)}


def count(records: list[dict[str, Any]], catalog: Catalog, silent: set[str], given: dict[str, Any]) -> dict[str, Any]:
    """All totals of the study. Every drawn project has one record, whatever happened to it."""
    rule = given["tests_and_examples"]
    rows, changes, open_places = {name: Tally() for name in KINDS}, defaultdict(Tally), Tally()
    gaps: dict[str, Tally] = defaultdict(Tally)
    omitted: Counter = Counter()
    versions = {name: dict.fromkeys(VERSIONS, 0) for name in ("all", "silent")}
    states, reasons, left = Counter(), Counter(), Counter()
    left_projects = 0
    with_library: list[dict[str, Any]] = []
    for record in records:
        states[record["state"]] += 1
        if record["reason"]:
            reasons[record["reason"]] += 1
        left.update(record["left_out"])
        left_projects += any(record["left_out"].values())
        if record["state"] != "read":
            continue
        result = CheckResult.model_validate_json(json.dumps(record["result"]))
        if result.catalog_digest != catalog.digest:
            raise StudyError("A project was checked with another catalog.")
        uses = record["imports_scikit_learn"] or bool(result.findings)
        states["with_scikit_learn" if uses else "no_scikit_learn"] += 1
        if uses:
            with_library.append(record)
        number = record["number"]
        for finding in result.findings:
            test = in_tests_or_examples(finding.path, rule)
            for name in kinds_of(finding, silent):
                rows[name].add(number, finding, test)
            changes[finding.entry_id].add(number, finding, test)
        for item in result.not_analysed:
            gaps[item.reason].add(number, item, False)
            if more := MORE_PLACES.fullmatch(item.detail):
                # One line stands for many places.
                omitted[item.reason] += int(more.group(1)) - 1
            if item.entry_ids:
                open_places.add(number, item, False)
    for record in with_library:
        versions["all"][record["version"]] += 1
        if record["number"] in rows["silent"].projects:
            versions["silent"][record["version"]] += 1
    z = given["shares"]["z"]
    entries = {entry.id: entry for entry in catalog.entries}
    ranked = sorted(changes.items(), key=lambda item: (-len(item[1].projects), -len(item[1].places), item[0]))
    return {
        "drawn": len(records),
        "projects": {"fetched": len(records) - states["not_fetched"], "read": states["read"],
                     "with_scikit_learn": len(with_library), "not_fetched": states["not_fetched"],
                     "not_read": states["not_read"], "no_scikit_learn": states["no_scikit_learn"],
                     "reasons": dict(sorted(reasons.items()))},
        "shares": {name: {**tally.counts(), "of_drawn": wilson(len(tally.projects), len(records), z),
                          "of_scikit_learn": wilson(len(tally.projects), len(with_library), z)}
                   for name, tally in rows.items()},
        "only_documentation": len(rows["documentation_only"].projects - rows["condition_met"].projects),
        "undecided": {"projects": len(open_places.projects), "calls": len(open_places.places),
                      "projects_without_a_finding": len(open_places.projects - rows["any_finding"].projects)},
        "not_analysed": {name: {"projects": len(tally.projects), "calls_or_files": len(tally.places) + omitted[name]}
                         for name, tally in sorted(gaps.items())},
        "top_changes": [{"id": name, **tally.counts(),
                         "basis": "verified" if entries[name].status == "verified" else "documented_only",
                         "silent": name in silent} for name, tally in ranked[:given["top_changes"]]],
        "changes_found": len(changes),
        "versions": versions["all"], "versions_with_silent": versions["silent"],
        "left_out": {"projects": left_projects, "files": dict(sorted(left.items()))},
    }


def draw_findings(records: list[dict[str, Any]], seed: int, most: int) -> list[int]:
    """The projects whose finding is read, at most one finding for each."""
    numbers = sorted(record["number"] for record in records if record.get("chosen_finding") is not None)
    return sorted(Random(seed).sample(numbers, min(most, len(numbers))))


def code_of(text: str, cell: int | None, line: int) -> str:
    """The code for a reader with line numbers. A notebook gives all its code cells, each with its number."""
    parts = [(None, text)]
    if cell is not None:
        content = json.loads(text)
        cells = content.get("cells") or [item for sheet in content.get("worksheets", []) for item in sheet["cells"]]
        parts = [(number, source if isinstance(source, str) else "".join(source))
                 for number, item in enumerate(cells, 1) if item.get("cell_type") == "code"
                 for source in [item.get("source", item.get("input", ""))]]
    lines = []
    for number, source in parts:
        if number is not None:
            lines.append(f"--- cell {number}")
        lines += [f"{'>>' if (number, place) == (cell, line) else '  '} {place:5} {words}"
                  for place, words in enumerate(re.split(r"\r\n|\r|\n", source), 1)]
    return "\n".join(lines) + "\n"


def prepare_reading(records: list[dict[str, Any]], given: dict[str, Any]) -> int:
    """One private file for each drawn finding. The code in it is data, whatever it says."""
    chosen = {record["number"]: record for record in records}
    items = []
    for place, number in enumerate(draw_findings(records, given["reading"]["seed"], given["reading"]["drawn"]), 1):
        record = chosen[number]
        finding = record["result"]["findings"][record["chosen_finding"]]
        source = SOURCES / f"{number:03}.txt"
        text = source.read_bytes().decode("utf-8-sig", "replace") if source.is_file() else ""
        folder = PRIVATE / "reading"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{place:02}.txt").write_text(code_of(text, finding["cell"], finding["line"]) if text else "",
                                                encoding="utf-8", newline="\n")
        items.append({"item": place, "project": number, "code": f"reading/{place:02}.txt", **{
            name: finding[name] for name in ("entry_id", "symbol", "parameter", "condition", "basis", "verdict",
                                             "old_behaviour", "new_behaviour", "path", "cell", "line", "column")}})
    save(READING, items)
    return len(items)


def merge_reading(given: dict[str, Any]) -> dict[str, Any] | None:
    """The totals of the reader. Each drawn finding needs exactly one verdict with a reason."""
    if not VERDICTS.exists():
        return None
    items, verdicts = read_json(READING), read_json(VERDICTS)
    if sorted(item["item"] for item in verdicts) != [item["item"] for item in items]:
        raise StudyError("Every drawn finding needs one verdict.")
    allowed = given["reading"]["causes"]
    for item in verdicts:
        cause = item.get("cause")
        if (item["verdict"] not in ("right", "wrong", "unclear") or not str(item.get("reason", "")).strip()
                or (cause in allowed) != (item["verdict"] == "wrong")):
            raise StudyError("A verdict is right, wrong or unclear, with a reason. A wrong one names a cause.")
    totals = Counter(item["verdict"] for item in verdicts)
    return {"drawn": len(items), **{name: totals[name] for name in ("right", "wrong", "unclear")},
            "causes": dict(sorted(Counter(item["cause"] for item in verdicts if item["verdict"] == "wrong").items()))}


def refuse_names(content: Any, names: Iterable[str]) -> None:
    """Stop before a name of a project, a path or an address reaches a tracked file."""
    known = {part.casefold() for name in names for part in (name, *name.split("/")) if len(part) > 4}
    for text in strings(content):
        words = set(re.split(r"[ ,:;()'%=+]+", text.casefold()))
        if not PLAIN.fullmatch(text) or re.search(r"\b(?:www|github|gitlab|https?)\b", text, re.I):
            raise StudyError("A text of the results holds a sign of a path or an address.")
        if known & words and " " in text:
            raise StudyError("A sentence of the results holds the name of a project.")


def load_records() -> list[dict[str, Any]]:
    return [read_json(SCANS / f"{item['number']:03}.json") for item in load_drawn()]


def write_results() -> dict[str, Any]:
    given, summary, drawn, records = rules(), read_json(SAMPLE), load_drawn(), load_records()
    if [(item["number"], item["id"], item["commit"]) for item in drawn] != [
            (item["number"], item["id"], item["commit"]) for item in records]:
        raise StudyError("The saved answers belong to another list.")
    commits = read_json(PRIVATE / "started.json")
    if commits["checker_source"] != source_digest(*CHECKER):
        raise StudyError("The check changed after the first project.")
    catalog = load_catalog()
    content = {
        "study": "public code, read as text", "rules_hash": digest(given), "sample_hash": summary["drawn_hash"],
        "scanned_at": {"first": min(item["started_at"] for item in records),
                       "last": max(item["started_at"] for item in records)},
        "checker_commit": commits["commit"], "checker_source": commits["checker_source"],
        "catalog_digest": catalog.digest, "candidates": summary["candidates"],
        **count(records, catalog, silent_entries(catalog), given), "reading": merge_reading(given),
        "checker_faults": read_json(FAULTS) if FAULTS.exists() else []}
    refuse_names(content, [item["full_name"] for item in drawn])
    save(RESULTS, content)
    return content
