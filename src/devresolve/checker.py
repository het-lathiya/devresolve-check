"""Compare statically scanned calls with the reviewed change catalog.

Coverage counts:
  files_inspected             files that were read and parsed, notebooks included
  files_skipped               files that were refused, unreadable or not parsable
  notebooks_inspected         the notebooks among files_inspected
  cells_inspected             code cells that were read
  calls_checked               calls that reach, or may reach, a symbol of the catalog; a scorer and a
                              partial object that is passed on count as calls
  calls_without_known_change  the calls among calls_checked with no finding and no undecided item
  folders_excluded            folders that were skipped by name or as an environment; one that holds other
                              source files is also listed as an undecided item
  calls_outside_catalog       calls of other scikit-learn functions and classes; no entry covers them
A removed name is reported once where it is imported or read, and its later calls are not counted.
Methods of an instance, such as model.fit(X), are not resolved and not counted.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

from .catalog.loader import require_versions
from .catalog.result import CheckResult, Coverage, Finding, NotAnalysed, Reason
from .catalog.schema import Catalog, Condition, Entry
from .scanner import Arguments, ScanLimits, Use, UseScan, Vocabulary, Watched, digest, scan_uses
from .uses import FLOATS, Project, text_of, type_used

DETAILS: dict[str, str] = {
    "dynamic_value": "A relevant argument is not a literal value that was tested.",
    "dynamic_arguments": "Expanded arguments or a later call can set a relevant argument.",
    "positional_argument": "A positional value may be a relevant argument.",
    "unresolved_name": "The name can refer to different objects.",
    "indirect_reference": "The object is stored or passed on, so its later calls are not visible here.",
    "dynamic_lookup": "The object is looked up by name at run time.",
    "untriaged_change": "The call meets a change that has not been reviewed.",
    "unresolved_change": "The call meets a change whose saved runs gave no clear result.",
    "older_version_only": "A version check or a failed import keeps this code from running on the target version, so a "
                          "listed change of it is no finding.",
}
# For a finding of a call that another argument already breaks. The change is real and shows after that repair.
BLOCKED = "This applies once the call works again."
# The catalog has no condition for what happens to a result, so this change has no entry.
RESULT_TYPE = ("The result is a numpy.float64 on the old version and a float on the new one. The code may use a method that "
               "a float does not have, such as round or item, or divide by it.")
GAPS: dict[str, tuple[Reason, str]] = {
    "invalid_root": ("unreadable_file", "The path is missing, a link, or not a file or folder."),
    "unsupported_file": ("unreadable_file", "Only Python files and notebooks are read."),
    "unreadable_file": ("unreadable_file", "The file could not be read."),
    "unreadable_entry": ("unreadable_file", "The entry could not be read."),
    "unreadable_or_unsafe_directory": ("unreadable_file", "The folder could not be read safely."),
    "unsafe_link": ("unreadable_file", "Links are not followed."),
    "unsafe_path": ("unreadable_file", "The file is a link or lies outside the checked folder."),
    "changed_path": ("unreadable_file", "The file changed while it was opened."),
    "nonregular_file": ("unreadable_file", "The entry is not a regular file."),
    "byte_limit": ("unreadable_file", "The file is larger than the size limit."),
    "parse_failure": ("unreadable_file", "The file could not be parsed as Python."),
    "nesting_limit": ("unreadable_file", "The code is nested too deeply to be read."),
    "invalid_notebook": ("unreadable_file", "The file is not a valid notebook."),
    "malformed_cell": ("notebook_cell", "At least one cell of the notebook has an invalid structure."),
    "broken_cell": ("notebook_cell", "The cell could not be parsed as Python."),
    "nested_cell": ("notebook_cell", "The code of the cell is nested too deeply to be read."),
    "command_cell": ("notebook_cell", "A notebook command names a relevant function and was not analysed."),
    "aggregate_byte_limit": ("scan_limit", "The total size limit does not leave room for this file."),
    "file_limit": ("scan_limit", "The file limit was reached."),
    "entry_limit": ("scan_limit", "The folder entry limit was reached."),
    "depth_limit": ("scan_limit", "The folder depth limit was reached."),
    "ast_limit": ("scan_limit", "The file has more syntax nodes than the limit."),
    "name_limit": ("scan_limit", "A name in this file is too long or has too many possible values to be followed."),
    "excluded_folder": ("excluded_folder", "The folder holds Python code but is excluded by its name."),
    "no_source_file": ("no_source_file", "There is no Python file or notebook to read."),
    "call_limit": ("scan_limit", "The call limit was reached inside this file."),
}


def group_entries(catalog: Catalog) -> tuple[dict[str, list[Entry]], dict[str, str]]:
    """Entries by object, and the object of every public path. Paths that share an entry are one object."""
    objects: dict[str, str] = {}
    for entry in catalog.entries:
        paths = (entry.symbol, *entry.aliases)
        known = {objects[path] for path in paths if path in objects}
        chosen = min(known, default=entry.symbol)
        if len(known) > 1:
            objects.update({path: chosen for path, item in objects.items() if item in known})
        objects.update(dict.fromkeys(paths, chosen))
    groups: dict[str, list[Entry]] = {}
    for entry in catalog.entries:
        groups.setdefault(objects[entry.symbol], []).append(entry)
    return groups, objects


def vocabulary(groups: dict[str, list[Entry]], objects: dict[str, str]) -> Vocabulary:
    """The symbols, parameters, positions and literals that the entries mention."""
    symbols: dict[str, dict[str, Watched]] = {}
    for symbol, entries in groups.items():
        watched = symbols.setdefault(symbol, {})
        for entry, condition in ((entry, condition) for entry in entries for condition in entry.conditions):
            known = watched.get(condition.parameter, Watched())
            place = position(entry, condition)
            watched[condition.parameter] = Watched(
                known.position if place is None else place,
                (*known.values, condition.value) if condition.state == "equals" else known.values)
    relevant, removed, deprecated = (
        {symbol for symbol, entries in groups.items() if any(test(item) for item in entries)}
        for test in (lambda item: item.disposition != "none",
                     lambda item: item.disposition != "none" and names(item) and item.kind in ("removed", "renamed"),
                     lambda item: item.disposition != "none" and names(item) and item.kind == "deprecated"))
    # An entry about the name itself says that the name came, went or will go. Every other name stays.
    moving = {symbol for symbol, entries in groups.items()
              if any(names(entry) and entry.kind != "behaviour" for entry in entries)}
    present = frozenset(path for path, symbol in objects.items() if symbol not in moving)
    return Vocabulary(symbols, objects, relevant, removed, deprecated, present)


def names(entry: Entry) -> bool:
    """Whether an entry is about the name itself and not about an argument."""
    return entry.parameter is None and not entry.conditions


def breaks(entry: Entry) -> bool:
    """Whether an argument of the entry makes the call itself fail on the target version."""
    return not names(entry) and (entry.verdict == "breaks" or entry.status == "documented_only"
                                 and entry.kind in ("removed", "renamed"))


def position(entry: Entry, condition: Condition) -> int | None:
    return entry.position if condition.parameter == entry.parameter else condition.position


def decide(entry: Entry, condition: Condition, call: Arguments) -> bool | Reason:
    """Whether a call meets a condition, or the reason why that is not known."""
    given = call.given.get(condition.parameter)
    if (position(entry, condition) is None and condition.state != "absent"
            and (given is None or given.by_position)):
        # The condition is about the keyword. A positional value, also from *args, is not that keyword.
        return "dynamic_arguments" if call.dynamic or call.open else False
    if given is None:
        # A dictionary behind ** passes names, so it cannot fill a position.
        if call.starred or call.open or call.dynamic and condition.state != "positional":
            return "dynamic_arguments"
        return condition.state == "absent"
    if condition.state == "positional":
        return given.by_position
    if condition.state != "equals":
        return condition.state == "present"
    if call.open:
        return "dynamic_arguments"
    if given.state == "unknown":
        return "positional_argument" if given.by_position else "dynamic_value"
    if given.state == "equal" and type(condition.value) is not bool and given.value == condition.value:
        return "dynamic_value"  # nobody tested this type of number, so it is neither met nor excluded
    return given.state == "known" and condition.met_by(given.value)


def meets(entry: Entry, call: Arguments) -> bool | Reason:
    answers = [decide(entry, condition, call) for condition in entry.conditions]
    if False in answers:
        return False
    return next((answer for answer in answers if answer is not True), True)


def outcome(use: Use, entry: Entry, answer: bool | Reason) -> bool | Reason:
    """The result for one entry: False is nothing, True is a finding, and a reason is an undecided item."""
    if answer is False or entry.disposition == "none":
        return False
    if use.form == "name" and not names(entry):
        return False
    if use.form == "lookup":
        return "dynamic_lookup"
    if use.form == "reference" or use.form == "subclass" and not names(entry):
        return "indirect_reference"
    if not use.certain:
        return "unresolved_name"
    if answer is True and entry.disposition == "review":
        return "untriaged_change" if entry.status == "untriaged" else "unresolved_change"
    return answer


def stated_number(entry: Entry, condition: Condition, call: Arguments) -> int | float | None:
    """The number that a call gives for a condition, or None when it gives anything else."""
    node = call.names.get(condition.parameter)
    place = position(entry, condition)
    if node is None and place is not None and not call.starred and place < len(call.places):
        node = call.places[place]
    try:
        value = ast.literal_eval(node) if node is not None else None
    except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
        return None
    return value if type(value) in (int, float) else None


def other_number(entry: Entry, call: Arguments) -> Reason | None:
    """Saved runs saw another result at one number of a setting, and the call states another number or a variable.

    Nothing says where such a change begins or ends. A refused value is different: it is about that value alone.
    """
    if entry.status != "verified" or entry.verdict not in ("behaviour_change", "within_random_variation"):
        return None
    others = []
    for condition in entry.conditions:
        given = call.given.get(condition.parameter)
        if condition.state != "equals" or type(condition.value) not in (int, float) or given is None:
            continue
        value = stated_number(entry, condition, call)
        if given.state == "unknown" or value is not None and value != condition.value:
            others.append(condition)
    rest = tuple(condition for condition in entry.conditions if condition not in others)
    if others and meets(entry.model_copy(update={"conditions": rest}), call) is not False:
        return "dynamic_value"
    return None


def location(path: str) -> str:
    return path if len(path) <= 2000 else "redacted-" + digest(path)[:12]


def finding(use: Use, entry: Entry, identifier: str) -> Finding:
    return Finding(
        id=identifier, entry_id=entry.id, family=entry.family, path=location(use.path), cell=use.cell, line=use.line,
        column=use.column, symbol=entry.symbol, parameter=entry.parameter, kind=entry.kind, verdict=entry.verdict,
        condition=(" and ".join(item.text for item in entry.conditions) or "any call")[:600], condition_met=True,
        old_behaviour=entry.old_behaviour, new_behaviour=entry.new_behaviour, action=entry.action,
        basis="verified" if entry.status == "verified" else "documented_only", evidence=entry.evidence,
        run_ids=entry.run_ids)


def used_types(result: UseScan) -> set[tuple]:
    """The places of the calls whose result is used in a way that depends on its type."""
    uses = [use for use in result.uses if use.form == "call" and use.certain and use.calls[0][0] in FLOATS]
    if not uses:
        return set()
    project = Project(result.trees)
    return {place_of(use) for use in uses if type_used(
        project, use.calls[0][0], use.node, text_of(use.calls[0][1].names.get("multioutput")) == "raw_values")}


def place_of(use: Use) -> tuple:
    return use.path, use.cell, use.line, use.column


def check_path(root: Path, catalog: Catalog, prior: str, target: str,
               limits: ScanLimits = ScanLimits()) -> CheckResult:
    require_versions(prior, target)
    groups, objects = group_entries(catalog)
    words = vocabulary(groups, objects)
    result = scan_uses(Path(root), words, limits, for_comparison=True)
    typed = used_types(result)
    if any(gap.code == "call_limit" for gap in result.gaps):
        # The calls outside the catalog took a part of the limit. They are only counted here.
        result = scan_uses(Path(root), words, limits)
    result.uses = [use for use in result.uses if use.form != "outside"]
    findings: list[Finding] = []
    items: list[NotAnalysed] = []
    seen: Counter[str] = Counter()
    checked = unchanged = 0

    for use in sorted(result.uses, key=lambda use: (use.path, use.cell or 0, use.line, use.column)):
        met: list[Entry] = []
        reasons: dict[Reason, list[Entry]] = {}
        for symbol, call in use.calls:
            for entry in groups[symbol]:
                answer = outcome(use, entry, meets(entry, call))
                if answer is True:
                    met.append(entry)
                elif answer is not False:
                    reasons.setdefault(answer, []).append(entry)
        if use.form == "lookup" and not use.calls:
            reasons["dynamic_lookup"] = []
        if use.form == "call" and use.certain:
            # One listed number of a setting is enough. The entries for its other numbers add nothing then.
            answered = {entry.parameter for entry in [*met, *(item for items in reasons.values() for item in items)]}
            for entry in groups[use.calls[0][0]]:
                if entry.parameter not in answered and (reason := other_number(entry, use.calls[0][1])):
                    reasons.setdefault(reason, []).append(entry)
        if use.older and (met or reasons):
            # The place stays visible, with every entry that it would meet.
            reasons = {"older_version_only": [*met, *(entry for entries in reasons.values() for entry in entries)]}
            met = []
        made: dict[str, Finding] = {}
        for entry in met:
            # Line numbers stay out of the id, so moving a call does not make it a new finding.
            identity = digest([use.path, use.scope, entry.id])
            seen[identity] += 1
            made[entry.id] = finding(use, entry, digest([identity, seen[identity]])[:24])
        if blocking := min((entry.id for entry in met if breaks(entry)), default=None):
            for entry in met:
                if not breaks(entry):
                    made[entry.id] = made[entry.id].model_copy(update={"blocked_by": made[blocking].id, "note": BLOCKED})
        findings.extend(made.values())
        for reason, entries in reasons.items():
            symbols = {entry.symbol for entry in entries}
            items.append(NotAnalysed(path=location(use.path), cell=use.cell, line=use.line, column=use.column,
                                     reason=reason, symbol=symbols.pop() if len(symbols) == 1 else None,
                                     detail=DETAILS[reason], entry_ids=tuple(entry.id for entry in entries)))
        if other_type := use.form == "call" and not met and not reasons and place_of(use) in typed:
            reason, detail = (("older_version_only", DETAILS["older_version_only"]) if use.older else
                              ("untriaged_change", RESULT_TYPE))
            items.append(NotAnalysed(path=location(use.path), cell=use.cell, line=use.line, column=use.column,
                                     reason=reason, symbol=use.calls[0][0], detail=detail, entry_ids=()))
        if use.form == "call":
            checked += 1
            unchanged += not met and not reasons and not other_type

    for gap in result.gaps:
        reason, detail = GAPS[gap.code]
        items.append(NotAnalysed(path=location(gap.path), cell=gap.cell, line=gap.line, column=None, reason=reason,
                                 symbol=None, detail=detail, entry_ids=()))
    if omitted := result.coverage.diagnostics_omitted:
        items.append(NotAnalysed(path=".", cell=None, line=None, column=None, reason="scan_limit", symbol=None,
                                 detail=f"{omitted} more unread places are not listed.", entry_ids=()))
    findings.sort(key=lambda item: (item.path, item.cell or 0, item.line, item.column, item.entry_id, item.id))
    items.sort(key=lambda item: (item.path, item.cell or 0, item.line or 0, item.column or 0, item.reason,
                                 item.symbol or "", item.entry_ids))
    return CheckResult(
        result_version=1, status=result.status, prior=prior, target=target, catalog_digest=catalog.digest,
        findings=tuple(findings), not_analysed=tuple(dict.fromkeys(items)),
        coverage=Coverage(
            files_inspected=result.coverage.files_inspected,
            files_skipped=result.coverage.files_skipped + result.coverage.parse_failures,
            notebooks_inspected=result.notebooks_inspected, cells_inspected=result.cells_inspected,
            calls_checked=checked, calls_without_known_change=unchanged, calls_outside_catalog=result.calls_outside,
            folders_excluded=result.folders_excluded))
