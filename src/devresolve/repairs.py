"""Compare the calls of two copies of a project: the code before an edit and the code after it.

The question for each matched pair is whether the new call does on 1.8.0 what the old call did on 1.3.2.

  preserved   a verified catalog entry with saved runs covers exactly this condition and this edit
  changed     a saved run or a documented fact shows another behaviour, a new error or a new warning
  documented  the documentation says that the edit keeps the behaviour, and no saved run confirms it
  undecided   anything else, always with a reason

Order of the decision for one pair. The first rule that fits decides:

  1. The call was not edited: the entries that it meets decide, as in a check of one project. A verified entry
     whose runs all agree gives preserved. An unedited call that meets no entry is only counted, because no
     known change is not the same as preserved.
  2. It is no plain call, or its name is not certain: undecided, unless an entry already applies to the new
     code.
  3. The new call itself meets an entry for a removed or deprecated name or argument: changed. Such a call
     fails or warns on 1.8.0, whatever the old call was.
  4. The function has no entry, no saved run compares the two functions, the code around the call was edited,
     or *args or **kwargs hide an argument: undecided. Only a root around the call that saved runs have
     compared goes on.
  5. Saved runs of exactly this edit: changed when one of them differs, preserved when all agree and nothing
     else was edited. This comes before the entries about the new call alone. AdaBoostClassifier() has another
     default on 1.8.0, but as the new form of algorithm="SAMME" it is right, and only the old call shows that.
  6. An entry with a finding applies to the old call and still applies to the new one: changed.
  7. Runs that disagree, are unresolved or agree only on average over many seeds, or a covered edit next to one
     that is not covered: undecided.
  8. Documented facts: a value that is lost or replaced by another one is a change. When every edit is a
     documented replacement that passes the value on, the pair is documented, never preserved.
  9. Everything else is undecided. An edited argument that nothing covers is never assumed to be harmless.

A documented change that only some data or some later calls meet, such as a fit with sample_weight, never makes a
pair changed, and it keeps the pair from being preserved or documented while it still applies to both calls.

An unedited call that states another number of a setting, for which the runs saw a change at one number, is
undecided, because nothing says where the change begins.

A saved run only proves the settings that it had. A call that states another setting is undecided in rules 1 and 5,
unless the setting is on the reviewed list in evidence.py.

At the end, preserved and documented become undecided when a name in the arguments is now defined or used in
another way, when the call stands in another block, when its order with lines that share a name changed, or when
the file changes a setting of the object elsewhere, edited or not, as with set_params or in a search. Every
answer except rule 3 becomes undecided when another edited line uses the result of the call. A new call that would be
changed, but that certainly runs on older versions only, is undecided as well: see older_only in scanner.py.

Three more rules hold for calls without any edit as well, also for those that would only be counted, because the two
versions of scikit-learn are the difference: the code asks for the installed version, the call shares its random
numbers with a changed or undecided one, or the project uses the number of a group. For a clustering, preserved means
the same groups. With more groups than different rows, equal groups can get other numbers, and the code does not
show how many different rows there are. So the answer says it in words, and every use of the numbers that is not on a
short list of harmless ones in uses.py makes the pair undecided.

These rules look at the whole project and not at one file: a question about the version, a changed setting or a
generator in one file counts for the calls that depend on it in another file. Rules of the same kind take an answer
back when the project still asks a file for a name that the edit removed, reads a member that 1.8.0 no longer has on an
object of unknown origin, uses the type of a metric or a score where numpy.float64 and float differ, reads an edited
setting back, or reacts to warnings around an edited call. Where a value cannot be followed, the answer is undecided.

Files that hold no code are compared by content only, in other_files.py. One that differs takes no answer about a call
back, but the comparison is then not finished with nothing open.

Two calls are matched by their file, scope, surrounding statement and unedited arguments. A line number or an
order alone never decides a match.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, NamedTuple, get_args

from pydantic import Field, model_validator

from .catalog.loader import DATA, require_versions
from .catalog.result import Line, Location, NotAnalysed, Reason
from .catalog.schema import Catalog, Digest, Entry, Kind, RunId, Slug, Strict, Symbol, Text, Verdict
from .checker import DETAILS, GAPS, group_entries, location, meets, other_number, outcome, position, vocabulary
from .edits import (NESTED, STEADY_MODULES, VERSION, Around, Module, Setters, comes_from, constant, names_in,
                    read_names,
                    shape, short)
from .evidence import (DRAWING, DRAWING_ELSEWHERE, HARMLESS, KEPT, LOST, LOST_METHODS, RENAMED, UNSTATED, Evidence,
                       Renamed, Side, Value, any_value, literal, other_setting, same_setting, unseen)
from .other_files import OtherFile, compare_others
from .scanner import (CONTAINERS, SCORER_KEYWORDS, Arguments, ScanLimits, Use, UseScan, digest, expanded, scan_uses)
from .uses import GroupUses, ObjectUses, Project, called_name, start_of, type_used

Status = Literal["preserved", "changed", "documented", "undecided"]
PairReason = Reason | Literal[
    "ambiguous_match",      # several calls could be the counterpart
    "no_counterpart",       # the call exists on one side only
    "another_function",     # the new call uses a function that no evidence connects with the old one
    "surrounding_code",     # the expression around the call was edited
    "changed_definition",   # a name in the arguments is defined or used in another way
    "result_edited",        # another edited line uses the result of the call
    "changed_configuration",  # another edit changes the settings of scikit-learn itself
    "changed_elsewhere",    # the file changes settings of the object, or its class, outside the call
    "moved_call",           # the call stands in another block, or its order with other lines changed
    "untested_setting",     # a setting is stated that no saved run had
    "edited_argument",      # an edited argument that no entry and no run covers
    "untested_value",       # the catalog knows the argument, but no run tested this combination
    "runs_disagree",        # the saved runs of this edit do not agree or are unresolved
    "unseen_condition",     # a documented change applies only to some data or later calls, which are not visible
    "random_variation",     # the saved runs agree only on average over many seeds
    "own_package",          # the project holds a package with the name sklearn
    "cannot_run",           # the call or its file is no valid Python, or an argument is given twice
    "argument_order",       # arguments that do something, such as next(rows), are written in another order
    "old_name_read",        # the file still reads the setting under a name that the target version does not have
    "data_dependent",       # the saved runs show that the answer depends on data that is not visible
    "dropped_setting",      # an argument was removed and no fact says what now applies
    "new_condition",        # the new call meets another entry than the old one
    "outside_catalog",      # an edited call of a function without an entry
    "version_dependent",    # the code asks which version is installed, and the call depends on the answer
    "shared_random_state",  # another call that draws from the same random numbers now draws another number of times
    "group_numbers",        # the code depends on which number a group has
    "result_type",          # the result is another type of number, and the code uses more than its value
    "name_still_used",      # the edit removed a name that the project still asks this file for
    "setting_read",         # the code reads an edited setting of the object back
    "warning_watched",      # the project reacts to warnings, and the edit can add or remove one
]
PAIR_DETAILS: dict[str, str] = {
    **DETAILS,
    "older_version_only": "A version check or a failed import keeps the new call from running on the target version. "
                          "What runs there instead is not judged.",
    "ambiguous_match": "Several calls could be the counterpart, or the call was moved.",
    "no_counterpart": "The other copy has no matching call, so the earlier behaviour is not known.",
    "another_function": "The new call uses another function, and no saved run compares the two.",
    "surrounding_code": "The expression around the call was edited as well.",
    "changed_definition": "A name in the arguments is defined or used in another way in the new code.",
    "result_edited": "Another edited line uses the result of this call.",
    "changed_configuration": "Another edit changes the settings of scikit-learn for the whole program.",
    "changed_elsewhere": "The project can change the settings of this object outside the call, for example with "
                         "set_params or in a search over settings.",
    "moved_call": "The call now stands in another block, or in another order with lines that share a name with it.",
    "untested_setting": "The call states a setting that the saved runs did not have.",
    "edited_argument": "An argument was edited that the catalog does not cover.",
    "untested_value": "The catalog knows this argument, but no saved run tested this combination of values.",
    "runs_disagree": "The saved runs of this edit do not agree or gave no clear result.",
    "unseen_condition": "A documented change applies only to some data or to some later calls. This call does not "
                        "show whether they are met.",
    "random_variation": "The saved runs agree only on average over many random seeds. With one fixed seed the result "
                        "can differ.",
    "own_package": "The project holds a package of its own with the name sklearn. The call may not use scikit-learn.",
    "cannot_run": "This code cannot run as it is written, for example because an argument is given twice or an imported "
                  "file of the project is gone.",
    "argument_order": "Arguments that can change something when they are computed are now written in another order.",
    "old_name_read": "The project asks an object for a member that this class no longer has on the target version.",
    "data_dependent": "The saved runs show a change for several outputs. The code does not show how many there are.",
    "dropped_setting": "A setting was removed, and the catalog does not say what now applies instead.",
    "new_condition": "The new call meets another listed change than the old one.",
    "outside_catalog": "The edited function has no entry in the catalog.",
    "version_dependent": "The code asks which version of scikit-learn is installed, and this call depends on the "
                         "answer.",
    "shared_random_state": "This call shares its random numbers with another call that changed or is undecided, so it "
                           "can get other numbers.",
    "group_numbers": "The project uses the labels, the centres, transform, predict or n_iter_ in a way that can depend "
                     "on the numbers of the groups. With more groups than different rows, these can differ between the two "
                     "versions.",
    "result_type": "The result is a numpy.float64 on the old version and a float on the new one. The value is the same, "
                   "but the project may use a method that a float does not have, such as round or item, or divide by it.",
    "name_still_used": "The edit removed a name from this file, and the project still asks for it, for example in an "
                       "import, in __all__ or in a patch.",
    "setting_read": "The project reads the settings of this object back, and an edited setting or another default shows "
                    "there.",
    "warning_watched": "The project reacts to warnings, and this edit can add or remove one.",
}
EXPLAINED = {
    "same": "Saved runs give the same result before and after exactly this edit.",
    "differs": "Saved runs of exactly this edit show another behaviour.",
    "near": "Saved runs of this edit, made with other settings than this call has, show another behaviour.",
    "entry": "A listed change applies to this call.",
    "unedited": "Saved runs of this unedited call give the same result on both versions.",
    "remains": "A listed change applies to the old call and still applies to the new one.",
    "fails": "The new call still uses a name or argument that 1.8.0 removed or deprecated.",
    "lost": "The old call gave a value that the new call no longer passes on.",
    "other_value": "The new call asks for another value than the one that keeps the old behaviour.",
    "documented": "The documentation says that this keeps the behaviour. No saved run confirms it.",
}


# What preserved means for a clustering. The runs and the drawn tests compare the groups.
GROUPED = ("sklearn.cluster.KMeans", "sklearn.cluster.k_means")
SAME_GROUPS = ("For a clustering this means the same groups, not always the same group numbers: with more groups than "
               "different rows, when both versions give a ConvergenceWarning, equal groups can get other numbers.")


class Place(Strict):
    path: Location
    cell: Line | None
    line: Line
    column: Line


class Pair(Strict):
    """The answer for one matched call, or for a call without a counterpart."""

    id: Annotated[str, Field(pattern=r"^[0-9a-f]{24}$")]
    status: Status
    reason: PairReason | None
    basis: Literal["verified", "documented_only"] | None
    edited: bool
    before: Place | None
    after: Place | None
    symbol_before: Symbol | None
    symbol_after: Symbol | None
    # Only arguments and values that the catalog itself names. Other source text never appears.
    settings_before: tuple[Text, ...]
    settings_after: tuple[Text, ...]
    detail: Text
    entry_ids: tuple[Slug, ...]
    run_ids: tuple[RunId, ...]

    @model_validator(mode="after")
    def supported(self):
        if self.before is None and self.after is None:
            raise ValueError("A pair needs a place.")
        if (self.reason is None) != (self.status != "undecided"):
            raise ValueError("Exactly an undecided pair has a reason.")
        if self.status == "preserved" and not (self.basis == "verified" and self.run_ids and self.before
                                               and self.after):
            raise ValueError("Only saved runs can prove that a pair is preserved.")
        if self.status == "documented" and self.basis != "documented_only":
            raise ValueError("A documented pair is never verified.")
        if self.status == "changed" and self.basis is None:
            raise ValueError("A change needs a basis.")
        if self.status != "undecided" and not self.entry_ids:
            raise ValueError("An answer cites its catalog entries.")
        if (self.basis == "verified") != bool(self.run_ids):
            raise ValueError("Only a verified answer cites saved runs.")
        return self


class Unread(Strict):
    """Something that was not read or not decided on one side."""

    side: Literal["before", "after"]
    item: NotAnalysed


class CitedEntry(Strict):
    """What a cited catalog entry says, once per result."""

    id: Slug
    symbol: Symbol
    parameter: Text | None
    kind: Kind
    verdict: Verdict
    old_behaviour: Text
    new_behaviour: Text
    action: Text | None


class PairCoverage(Strict):
    files_before: Annotated[int, Field(ge=0)]
    files_after: Annotated[int, Field(ge=0)]
    calls_before: Annotated[int, Field(ge=0)]
    calls_after: Annotated[int, Field(ge=0)]
    pairs_edited: Annotated[int, Field(ge=0)]
    pairs_unedited: Annotated[int, Field(ge=0)]
    # Unedited calls of a listed function that meet no entry. They are not listed as preserved.
    unedited_without_known_change: Annotated[int, Field(ge=0)]
    # Lines that were edited, added, removed or moved beside the judged edits. Their effect is not judged.
    other_edits: Annotated[int, Field(ge=0)]
    # Calls of other scikit-learn functions, on both sides together.
    calls_outside_catalog: Annotated[int, Field(ge=0)]
    # Files beside the code, without documentation. Older saved results do not have these counts.
    other_files_equal: Annotated[int, Field(ge=0)] = 0
    other_files_changed: Annotated[int, Field(ge=0)] = 0  # changed, added or removed
    other_files_not_compared: Annotated[int, Field(ge=0)] = 0


class PairResult(Strict):
    pair_result_version: Literal[1]
    status: Literal["complete", "partial", "failed"]
    prior: Literal["1.3.2"]
    target: Literal["1.8.0"]
    catalog_digest: Digest
    pairs: tuple[Pair, ...]
    entries: tuple[CitedEntry, ...]
    unread: tuple[Unread, ...]
    other_files: tuple[OtherFile, ...] = ()
    coverage: PairCoverage

    @model_validator(mode="after")
    def consistent(self):
        ids = [pair.id for pair in self.pairs]
        if len(set(ids)) != len(ids):
            raise ValueError("Pair ids must be unique.")
        if {name for pair in self.pairs for name in pair.entry_ids} != {entry.id for entry in self.entries}:
            raise ValueError("Exactly the cited entries are explained.")
        named = sum(item.change != "not_listed" for item in self.other_files)
        counted = self.coverage.other_files_changed + self.coverage.other_files_not_compared
        if named > counted or (named < counted) != (named < len(self.other_files)):
            raise ValueError("Every counted file is named, or the result says how many are not.")
        return self

    @property
    def exit_code(self) -> int:
        """0 nothing open, 1 at least one change, 2 failed, 3 no change but something is not proved."""
        if self.status == "failed":
            return 2
        if any(pair.status == "changed" for pair in self.pairs):
            return 1
        unproved = (self.unread or self.other_files or self.coverage.other_edits
                    or any(pair.status != "preserved" for pair in self.pairs))
        return 3 if unproved else 0


assert set(PAIR_DETAILS) >= set(get_args(get_args(PairReason)[1]))


@dataclass
class Call:
    """One recorded use, with its arguments as comparable values."""

    use: Use
    module: Module
    group: str
    named: dict[str, Value]
    places: tuple[Value | None, ...]  # None for a position whose parameter is known by name
    unnamed: tuple[Value, ...]
    reads: set[str]
    file: str
    several_outputs: bool = False
    order: tuple[str, ...] = ()  # the arguments that can do something when they are computed, as written
    twice: bool = False  # an argument is given twice

    @property
    def simple(self) -> bool:
        return self.use.form in ("call", "outside") and self.use.certain and len(self.use.calls) == 1

    @property
    def symbol(self) -> str:
        return self.use.calls[0][0]

    @property
    def arguments(self) -> Arguments:
        return self.use.calls[0][1]

    @property
    def hidden(self) -> bool:
        return self.arguments.dynamic or self.arguments.starred or self.arguments.open

    @property
    def given(self) -> dict[str, Value]:
        """The named arguments, and every value whose parameter is not known under its position."""
        return self.named | {f"position {index}": item for index, item in enumerate(self.places) if item is not None}

    @property
    def side(self) -> Side:
        return Side(self.symbol, self.given)

    @property
    def facts(self) -> tuple:
        """Everything that is known about the call itself. Equal facts mean that it was not edited."""
        return (self.use.form, self.use.certain, tuple(name for name, _ in self.use.calls),
                tuple(sorted(self.named.items(), key=lambda item: item[0])), self.places, self.unnamed,
                self.use.calls[0][1].open if self.use.calls else None, self.order, self.twice)


@dataclass(frozen=True)
class Knowledge:
    """The catalog and the runs, prepared once for all pairs."""

    groups: dict[str, list[Entry]]
    labels: dict[str, str]  # a symbol and the group of functions that can replace each other
    evidence: Evidence
    relevant: dict[str, set[str]]  # arguments that an entry or an edit in a saved run mentions
    literals: dict[str, set[Value]]
    sensitive: dict[str, set[str]]  # the same and every argument of the saved runs, without the harmless ones
    steady: frozenset[str]  # paths that can be imported on both versions


class Answer(NamedTuple):
    status: Status
    reason: PairReason | None = None
    basis: Literal["verified", "documented_only"] | None = None
    detail: str = ""
    entries: tuple[str, ...] = ()
    runs: tuple[str, ...] = ()


def prepare(catalog: Catalog, evidence: Evidence) -> tuple[Knowledge, dict[str, str]]:
    groups, objects = group_entries(catalog)
    labels = {symbol: symbol for symbol in groups}
    for old, new in sorted(evidence.partners):
        old, new = objects.get(old, old), objects.get(new, new)
        first = min(labels.get(old, old), labels.get(new, new))
        merged = {labels.get(old, old), labels.get(new, new)}
        labels.update({name: first for name, label in labels.items() if label in merged} | {old: first, new: first})
    relevant: dict[str, set[str]] = {}
    literals: dict[str, set[Value]] = defaultdict(set)
    for symbol, entries in groups.items():
        relevant[symbol] = {name for entry in entries for name in
                            (entry.parameter, *(item.parameter for item in entry.conditions)) if name}
        for entry in entries:
            for item in entry.conditions:
                if item.state == "equals":
                    literals[symbol].add(literal(item.value))
    for symbol, observations in evidence.observations.items():
        relevant.setdefault(symbol, set()).update(evidence.edited[symbol])
        for item in observations:
            for side in (item.prior, item.target):
                literals[side.symbol] |= set(side.given.values())
    for (symbol, _), new in RENAMED.items():
        if new.default is not UNSTATED:
            literals[symbol].add(literal(new.default))
        for value in (new.values or {}).values():
            literals[symbol].add(literal(value))
        literals[symbol] |= {literal(value) for value in new.values or {}}
    for (symbol, _), value in KEPT.items():
        literals[symbol].add(literal(value))
    for (_, symbol), defaults in evidence.defaults.items():
        literals[symbol] |= set(defaults.values())
    sensitive = {symbol: {name for name in names | evidence.arguments.get(symbol, set()) if not any_value(symbol, name)}
                 for symbol, names in relevant.items()}
    # An entry about the name itself says that the name came or went. Every other name is there on both versions.
    named = {objects[entry.symbol] for entry in catalog.entries if entry.parameter is None and not entry.conditions
             and entry.kind != "behaviour"} | {new for old, new in evidence.partners if old != new}
    steady = STEADY_MODULES | {path for path, symbol in objects.items() if symbol not in named}
    return Knowledge(groups, labels, evidence, relevant, literals, sensitive, frozenset(steady)), objects


def with_values(known: Knowledge, catalog_objects: dict[str, str]):
    """The vocabulary of the scan. A function that only a saved run names is recognized as well."""
    words = vocabulary(known.groups, catalog_objects)
    for symbol in known.evidence.symbols - set(words.paths):
        words.symbols[symbol] = {}
        words.paths[symbol] = symbol
    return words


# Reading one copy


def describe(scan: UseScan, known: Knowledge) -> list[Call]:
    recorded = [use for use in scan.uses if use.node is not None]
    labels: dict[str, dict[int, str]] = defaultdict(dict)
    scorers = {(use.path, id(use.node)) for use in recorded if use.form == "call"
               and any(symbol == "sklearn.metrics.make_scorer" for symbol, _ in use.calls)}
    metrics: dict[tuple[str, int], Use] = {}
    for use in recorded:
        label = group_of(use, known)
        if use.form in ("call", "outside") and isinstance(use.node, ast.Call):
            scorer = (use.path, id(use.node)) in scorers
            if scorer and all(symbol != "sklearn.metrics.make_scorer" for symbol, _ in use.calls):
                metrics[use.path, id(use.node)] = use
            if not scorer or label == "sklearn.metrics.make_scorer":
                labels[use.path][id(use.node)] = label
    modules = {path: Module(body, labels[path], steady=known.steady) for path, body in scan.trees.items()}
    return [read_call(use, modules[use.path], known, metrics.get((use.path, id(use.node)))) for use in recorded]


def group_of(use: Use, known: Knowledge) -> str:
    return "|".join(sorted({known.labels.get(symbol, symbol) for symbol, _ in use.calls})) or use.form


def read_call(use: Use, module: Module, known: Knowledge, metric: Use | None) -> Call:
    named: dict[str, Value] = {}
    places: list[Value | None] = []
    unnamed: list[Value] = []
    several = twice = False
    nodes: list[ast.AST] = []
    acting: list[tuple[int, int, str]] = []
    if use.calls:
        symbol, arguments = use.calls[0]
        slots = {position(entry, item): item.parameter for entry in known.groups.get(symbol, ())
                 for item in entry.conditions if position(entry, item) is not None}
        slots |= {item.place: name for name, item in HARMLESS.get(symbol, {}).items() if item.place is not None}
        # The value of an argument that another one sets, as in f(a=(k := 3), b=k), depends on their order.
        bound = {item.target.id for node in (*arguments.places, *arguments.names.values(), *arguments.expanded)
                 for item in ast.walk(node) if isinstance(item, ast.NamedExpr)}

        def acts(node: ast.AST) -> bool:
            return computes(node) or bool(bound) and not bound.isdisjoint(names_in([node]))

        making = symbol == "sklearn.metrics.make_scorer" and metric is not None and metric is not use
        for index, node in enumerate(arguments.places):
            name = slots.get(index) if not arguments.starred else None
            if making and index == 0:
                places.append(Value("expression", "metric", group_of(metric, known)))
                continue
            nodes.append(node)
            item = value_of(node, module)
            if acts(node):
                acting.append((node.lineno, node.col_offset, name or f"position {index}"))
            if name is not None and name not in named:
                named[name] = item
                places.append(None)
            else:
                places.append(item)
        for name, node in arguments.names.items():
            # Keywords that are not settings of make_scorer belong to the metric, which is a call of its own.
            if making and name not in SCORER_KEYWORDS:
                continue
            nodes.append(node)
            twice |= name in named
            if acts(node):
                acting.append((node.lineno, node.col_offset, name))
            named[name] = (Value("expression", "metric", group_of(metric, known)) if making and name == "score_func"
                           else value_of(node, module))
        unnamed = [value_of(node, module) for node in arguments.expanded]
        outputs = arguments.names.get("multioutput")
        several = isinstance(outputs, (ast.List, ast.Tuple)) and len(outputs.elts) > 1
        nodes += arguments.expanded
    if isinstance(use.node, ast.Call):
        given = [name for name, _ in expanded(use.node.keywords) if name is not None]
        twice |= len(given) != len(set(given))
    # The order only matters when there are several of them.
    order = tuple(name for *_, name in sorted(acting)) if len(acting) > 1 else ()
    return Call(use, module, group_of(use, known), named, tuple(places), tuple(unnamed),
                read_names(nodes) | module.reads(nodes) & {VERSION}, use.path, several, order, twice)


def computes(node: ast.AST) -> bool:
    """Whether computing an argument can change something for the next one, as next(rows) does."""
    return any(isinstance(item, (ast.Call, ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom))
               for item in ast.walk(node))


def value_of(node: ast.AST, module: Module) -> Value:
    try:
        known, value = constant(node)
        if known:
            return literal(value)
        # The node may itself be a recorded call. Then only its group counts, and it is compared on its own.
        text = short(shape(node, module.holes))
    except RecursionError:
        text = f"nested:{id(node)}"
    return Value("built" if isinstance(node, (ast.Call, *CONTAINERS)) else "expression", "", text)


# Matching


def anchor(call: Call, known: Knowledge) -> str:
    """The arguments that an edit covered by the catalog leaves alone."""
    watched = known.relevant.get(call.symbol, set()) if call.use.calls else set()
    symbols = {symbol for symbol, _ in call.use.calls}
    watched = watched | {new.name for (symbol, _), new in RENAMED.items() if symbol in symbols}
    rest = {name: value for name, value in call.named.items() if name not in watched}
    return repr((sorted(rest.items(), key=lambda item: item[0]), call.places, call.unnamed))


def keys(call: Call, known: Knowledge) -> tuple[tuple, ...]:
    """Descriptions of the place of a call, from the most exact one to the most general one."""
    use, module = call.use, call.module
    form = "call" if use.form == "outside" else use.form
    start = call.file, use.scope, form
    if use.statement is None:
        return tuple((level, *start, call.group) for level in range(3))
    text = module.shape_of(use.statement)
    path, outer = module.path_to(use.node, use.statement)
    exact = (*start, call.group, text, path, outer)
    return ((0, *exact, anchor(call, known)), (1, *exact), (2, *start, call.group, *target_of(use.statement), outer),
            (3, *start, *target_of(use.statement), outer))


def target_of(statement: ast.stmt) -> tuple[str, str]:
    if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        try:
            return "assignment", short("".join(shape(item, {}) for item in targets))
        except RecursionError:
            pass
    return type(statement).__name__, ""


def match(before: list[Call], after: list[Call], known: Knowledge
          ) -> tuple[list[tuple[Call, Call]], list[Call], list[Call]]:
    """Pairs, and what is left on both sides."""
    pairs: list[tuple[Call, Call]] = []
    described = [[(call, keys(call, known)) for call in side] for side in (before, after)]
    for level in range(4):
        grouped: list[dict[tuple, list[int]]] = [defaultdict(list), defaultdict(list)]
        for side, items in enumerate(described):
            for index, (call, levels) in enumerate(items):
                # Another function is only a counterpart when both are plain calls.
                if level < len(levels) and (level < 3 or call.simple):
                    grouped[side][levels[level]].append(index)
        taken: list[set[int]] = [set(), set()]
        for key, old in grouped[0].items():
            new = grouped[1].get(key, [])
            calls = [described[0][index][0] for index in old], [described[1][index][0] for index in new]
            # Repeated calls count as matched when nothing in them was edited, in the same order.
            same = len(old) == len(new) > 1 and [call.facts for call in calls[0]] == [call.facts for call in calls[1]]
            if len(old) == len(new) == 1 or same:
                pairs.extend(zip(*calls))
                taken[0].update(old)
                taken[1].update(new)
        described = [[item for index, item in enumerate(items) if index not in taken[side]]
                     for side, items in enumerate(described)]
    return pairs, [call for call, _ in described[0]], [call for call, _ in described[1]]


# Decisions


def judge_alone(call: Call, known: Knowledge) -> Answer | None:
    """What the entries say about one call that has the same text on both versions. None is no known change."""
    met: list[Entry] = []
    held: list[Entry] = []
    reasons: dict[PairReason, list[Entry]] = {}
    for symbol, arguments in call.use.calls:
        for entry in known.groups.get(symbol, ()):
            answer = meets(entry, arguments)
            shown = outcome(call.use, entry, answer)
            certain_call = call.use.certain and call.use.form == "call"
            if shown is False and certain_call and answer is not True and other_number(entry, arguments):
                shown = "untested_value" if answer is False else answer
            if shown is True:
                met.append(entry)
            elif shown is not False:
                reasons.setdefault(shown, []).append(entry)
            elif answer is True and entry.status == "verified" and certain_call:
                held.append(entry)
    if call.use.form == "lookup" and not call.use.calls:
        reasons["dynamic_lookup"] = []
    if certain := [entry for entry in met if not unseen(entry)]:
        return from_entries(certain, "entry")
    if met:
        return undecided("unseen_condition", tuple(sorted(entry.id for entry in met)))
    if reasons:
        reason, entries = next(iter(reasons.items()))
        return Answer("undecided", reason, detail=PAIR_DETAILS[reason], entries=tuple(item.id for item in entries))
    if not held:
        return None
    if not call.simple or call.hidden:
        return undecided("dynamic_arguments", tuple(entry.id for entry in held))
    supports = [known.evidence.covering(entry.id, call.side) for entry in held]
    for answer, reason in (("uncovered", "untested_setting"), ("average", "random_variation")):
        if any(support.answer == answer for support in supports):
            return undecided(reason, tuple(entry.id for entry in held))
    return Answer("preserved", None, "verified", EXPLAINED["unedited"], tuple(sorted(entry.id for entry in held)),
                  tuple(sorted({name for support in supports for name in support.runs})))


def from_entries(entries: list[Entry], why: str) -> Answer:
    """A verified entry supports the answer first. Its runs are cited, and never those of another entry."""
    runs = tuple(sorted({run for entry in entries for run in entry.run_ids}))
    return Answer("changed", None, "verified" if runs else "documented_only", EXPLAINED[why],
                  tuple(sorted({entry.id for entry in entries})), runs)


def undecided(reason: PairReason, entries: tuple[str, ...] = ()) -> Answer:
    return Answer("undecided", reason, detail=PAIR_DETAILS[reason], entries=entries)


def found(call: Call, known: Knowledge) -> list[Entry]:
    """Entries with a finding that certainly apply to a call. A stated default counts as left out."""
    defaults = known.evidence.defaults.get((True, call.symbol), {})
    given = {name: item for name, item in call.arguments.given.items()
             if name not in defaults or call.named.get(name) != defaults[name]}
    arguments = replace(call.arguments, given=given)
    return [entry for entry in known.groups.get(call.symbol, ())
            if entry.disposition == "finding" and meets(entry, arguments) is True]


def fails(entry: Entry) -> bool:
    """The call itself is refused or warned about on the target version, whatever it was before."""
    return entry.verdict in ("breaks", "warns") or (
        entry.status == "documented_only" and entry.kind in ("removed", "renamed", "deprecated"))


def bound_names(call: Call) -> set[str]:
    """The names that hold the result. A method of self can change every attribute of it."""
    statement = call.use.statement
    targets = (statement.targets if isinstance(statement, ast.Assign) else
               [statement.target] if isinstance(statement, (ast.AnnAssign, ast.AugAssign)) else [])
    return read_names(targets)


def made_names(call: Call) -> set[str]:
    """The names under which the new object is known. In a.b = KMeans() that is b, because a is another object."""
    statement = call.use.statement
    pending = (list(statement.targets) if isinstance(statement, ast.Assign) else
               [statement.target] if isinstance(statement, (ast.AnnAssign, ast.AugAssign)) else [])
    found = set()
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.Tuple, ast.List)):
            pending.extend(node.elts)
        elif isinstance(node, (ast.Starred, ast.Subscript)):
            pending.append(node.value)
        elif isinstance(node, (ast.Name, ast.Attribute)):
            found.add(node.id if isinstance(node, ast.Name) else node.attr)
    return found


def changed_elsewhere(call: Call, known: Knowledge, proved: bool, around: Around, setters: Setters) -> bool:
    """Whether the project can give the object another setting after the call, or replaces a part of its class.

    A proof covers every setting, so any other one breaks it. Without a proof only the known changes matter.
    """
    symbol = call.symbol
    name = symbol.rsplit(".", 1)[1]
    written = getattr(call.use.node, "func", None)
    names = {name, written.attr if isinstance(written, ast.Attribute) else getattr(written, "id", name)}
    if (names & call.module.setters.replaced or name in around.patched
        or any(text.endswith("." + name) for text in setters.texts)
            or any(symbol.startswith(path + ".") for path in setters.modules | around.replaced_modules)):
        return True
    if not name[0].isupper():
        return False  # a function makes no object with settings
    sensitive, made = known.sensitive.get(symbol, set()), made_names(call)

    def matters(setting: str | None, owned: bool) -> bool:
        if setting is None:
            return True
        last = setting.rsplit("__", 1)[-1] if NESTED.fullmatch(setting) else setting
        return last in sensitive or proved and (owned or last != setting) and not any_value(symbol, last)

    own = set().union(*(setters.owned.get(item, set()) for item in made))
    return (any(matters(item, True) for item in own) or any(matters(item, not made) for item in setters.names)
            or any(matters(item, False) for item in setters.texts))


def statements(*calls: Call) -> list[int]:
    return [id(call.use.statement) for call in calls if call.use.statement is not None]


def judge(old: Call, new: Call, known: Knowledge) -> tuple[Answer | None, bool]:
    """The answer for a matched pair by its own code, and whether the pair was edited."""
    places = [(call.module.shape_of(call.use.statement), *call.module.path_to(call.use.node, call.use.statement))
              if call.use.statement else ("none",) for call in (old, new)]
    # Without a shape the statement is nested too deeply to compare.
    same_place = places[0] == places[1] and bool(places[0][0])
    if old.facts == new.facts and same_place:
        return (None if new.use.form == "outside" else judge_alone(new, known)), False
    if old.simple and new.simple:
        return judge_edit(old, new, known, same_place), True
    alone = judge_alone(new, known)
    answer = alone if alone and alone.status != "preserved" else judge_alone(old, known)
    if answer is None or answer.status != "undecided" and answer is not alone:
        answer = undecided("another_function" if old.group != new.group else "indirect_reference")
    return answer, True


def another_order(old: Call, new: Call) -> bool:
    """Whether arguments that act are computed in another order. A renamed argument keeps its place."""
    if old.order == new.order or max(len(old.order), len(new.order)) < 2:
        return False
    before, after = ([name if name in other.order else "" for name in call.order]
                     for call, other in ((old, new), (new, old)))
    return before != after


def unseeded(call: Call, known: Knowledge) -> bool:
    """Whether the call takes random numbers from the state that all calls of the program share."""
    given = call.named.get("random_state")
    return ("random_state" in known.evidence.arguments.get(call.symbol, set()) | set(HARMLESS.get(call.symbol, ()))
            and (given is None or given == literal(None)))


def depends_on_version(call: Call, around: Around) -> bool:
    """Whether the call, its arguments, its function or the way to it change when another version is installed."""
    module, statement = call.module, id(call.use.statement)
    if VERSION in call.reads or not around.by_version.isdisjoint(call.reads) or module.guards.get(statement) in around.by_version:
        return True
    if any(map(around.depends, module.context.get(statement, ()))) or not around.chosen.isdisjoint(
            module.functions.get(statement, ())):
        return True
    if statement in around.by_statement and around.by_statement[statement][2].function in around.leaving:
        return True
    # A name that can stand for several functions, one for each version.
    called = call.use.node.func if isinstance(call.use.node, ast.Call) else None
    return len(call.use.calls) > 1 and called is not None and not around.by_version.isdisjoint(names_in([called]))


def numbers_groups(call: Call) -> bool:
    return call.use.form == "call" and any(symbol in GROUPED for symbol, _ in call.use.calls)


COMMON = "the state that all calls share"
UNKNOWN = "a generator of unknown origin"


class Whole:
    """What the two copies do as a whole with the results of the compared calls."""

    def __init__(self, scans: list[UseScan], around: dict[str, Around], known: Knowledge, single: bool):
        self.trees = [scan.trees for scan in scans]
        self.around, self.known, self.single = around, known, single
        self.setters = [Setters(), Setters()]
        sides = [{id(node) for body in trees.values() for node in body} for trees in self.trees]
        for module in (module for item in around.values() for module in item.modules):
            self.setters[int(any(id(node) in sides[1] for node in module.body))].merge(module.setters)
        self.watches_warnings = any(module.watches_warnings for item in around.values() for module in item.modules)
        self.seeds = any(item.seeds for item in around.values())
        self.stops = any(item.stops for item in around.values())
        self.answers: dict[tuple, bool] = {}

    @cached_property
    def projects(self) -> list[Project]:
        return [Project(trees) for trees in self.trees]

    @cached_property
    def missing(self) -> tuple[set[str], set[str]]:
        """Files that lost a name for which the project still asks, and files that import what is gone."""
        old, new = self.projects
        asked: set[str] = set()
        broken: set[str] = set()
        if self.single:
            (_, before), (file, after) = (next(iter(trees.items())) for trees in self.trees)
            lost = {file: names_at_top(before) - names_at_top(after)}
        else:
            lost = {file: names_at_top(body) - names_at_top(self.trees[1][file]) for file, body in self.trees[0].items()
                    if file in self.trees[1]}
        for file, names in lost.items():
            for name in names:
                if users := new.still_named(file, name):
                    asked |= {file, *users}
        for file, path, _ in new.imports if not self.single else ():
            before = path.rpartition(".")[0]
            if (old.sources(path) or old.sources(before)) and not new.sources(path) and not new.sources(before):
                broken.add(file)
        return asked, broken

    def numbers_used(self, call: Call, side: int) -> bool:
        key = "groups", id(call.use.node)
        if key not in self.answers:
            side = self.projects[side]
            start = start_of(side, call.use.node, "result" if call.symbol.endswith(".k_means") else "model")
            self.answers[key] = not start or GroupUses(side, start).used
        return self.answers[key]

    def type_used(self, call: Call) -> bool:
        key = "type", id(call.use.node)
        if key not in self.answers:
            self.answers[key] = type_used(self.projects[1], call.symbol, call.use.node,
                                          call.named.get("multioutput") == literal("raw_values"))
        return self.answers[key]

    def lost_member_read(self, call: Call) -> bool:
        symbol = call.symbol
        key = "lost", symbol
        if key not in self.answers:
            gone = {entry.parameter for entry in self.known.groups.get(symbol, ())
                    if entry.parameter and entry.kind in ("removed", "renamed")} | LOST.get(symbol, frozenset())
            self.answers[key] = symbol.rpartition(".")[2][:1].isupper() and bool(gone) and self.projects[1].reads_member(
                gone, LOST_METHODS, {symbol.rpartition(".")[2]})
        return self.answers[key]

    def setting_read(self, old: Call, new: Call) -> bool:
        """Whether an edited setting, or one with another default, is read from the object again."""
        if not new.symbol.rpartition(".")[2][:1].isupper():
            return False
        names = {name for name in old.named.keys() | new.named.keys() if old.named.get(name) != new.named.get(name)}
        defaults = [self.known.evidence.defaults.get((target, new.symbol), {}) for target in (False, True)]
        names |= {name for name in defaults[0].keys() & defaults[1].keys() if defaults[0][name] != defaults[1][name]
                  and not (name in old.named and name in new.named)}
        return bool(names) and ObjectUses(self.projects[1], start_of(self.projects[1], new.use.node, "model"),
                                          names).reads_setting

    def drawn_differently(self, judged: list[tuple[Call, Call, Answer | None, bool]], alone: list[Call]):
        """From which random numbers some call may draw another number of times on 1.8.0."""
        calls = [call for old, new, answer, edited in judged for call in (old, new)
                 if call.use.form == "outside" or edited and answer is None
                 or any(symbol not in self.known.evidence.symbols for symbol, _ in call.use.calls)
                 or answer is not None and answer.status != "preserved"]
        self.open_states = {self.state(call) for call in [*calls, *alone] if any(
            symbol in DRAWING or call.use.form == "outside" and symbol.rpartition(".")[2] in DRAWING_ELSEWHERE
            for symbol, _ in call.use.calls)}

    def state(self, call: Call) -> object:
        """What a call draws from. None is a seed of its own, which is a number that is written in the code."""
        node = call.arguments.names.get("random_state")
        if node is None:
            return UNKNOWN if call.hidden else COMMON
        side = next((number for number, project in enumerate(self.projects) if id(node) in project.files), 1)
        values = self.projects[side].constants(node)
        if values is not None:
            return COMMON if None in values else None
        if isinstance(node, ast.Name) and node.id in call.module.generators:
            made = self.projects[side].values.get((call.use.path, node.id), ())
            if made and all(isinstance(item, ast.Call) and called_name(item) != "check_random_state" for item in made):
                return call.file, node.id
        return UNKNOWN

    def shares_numbers(self, call: Call) -> bool:
        if not self.open_states or not any(symbol in DRAWING for symbol, _ in call.use.calls):
            return False
        state = self.state(call)
        if state is None or self.open_states == {None}:
            return False
        if state == COMMON:
            return self.seeds and not self.open_states.isdisjoint({COMMON, UNKNOWN})
        others = self.open_states - {None} - (set() if state == UNKNOWN and self.seeds else {COMMON})
        return bool(others) if state == UNKNOWN else not others.isdisjoint({state, UNKNOWN})


def names_at_top(body: list[ast.stmt]) -> set[str]:
    """The names that a file gives to others. What a function binds stays inside it."""
    found: set[str] = set()
    pending = list(body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            found |= {alias.asname or alias.name.split(".")[0] for alias in node.names}
        else:
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                found.add(node.id)
            pending.extend(ast.iter_child_nodes(node))
    return found


def doubt(old: Call, new: Call, answer: Answer | None, edited: bool, around: Around, known: Knowledge, whole: Whole
          ) -> PairReason | None:
    """What the project does with a call that would otherwise be preserved, documented or only counted.

    These rules hold for calls without any edit as well, because the two versions are the difference.
    """
    if whole.stops or depends_on_version(old, around) or depends_on_version(new, around):
        return "version_dependent"
    if whole.shares_numbers(old) or whole.shares_numbers(new):
        return "shared_random_state"
    if (answer is not None or not edited) and new.use.calls and any(
            changed_elsewhere(call, known, answer is not None, around, setters)
            for call, setters in zip((old, new), whole.setters)):
        return "changed_elsewhere"
    if numbers_groups(old) and whole.numbers_used(old, 0) or numbers_groups(new) and whole.numbers_used(new, 1):
        return "group_numbers"
    if not new.use.calls:
        return None
    asked, broken = whole.missing if answer is not None else (set(), set())
    if new.use.path in broken:
        return "cannot_run"
    if new.use.path in asked:
        return "name_still_used"
    if whole.lost_member_read(new):
        return "old_name_read"
    if whole.type_used(new):
        return "result_type"
    if answer is not None and whole.setting_read(old, new):
        return "setting_read"
    if edited and whole.watches_warnings:
        return "warning_watched"
    return None


def with_surroundings(old: Call, new: Call, answer: Answer | None, around: Around, known: Knowledge) -> Answer | None:
    """Take back an answer that the other edits of the file do not allow."""
    if answer is None or answer.status == "undecided":
        return answer
    lines = statements(old, new)
    if answer.status in ("preserved", "documented"):
        if around.own_package:
            return undecided("own_package", answer.entries)
        if new.twice or old.twice or not (old.module.compiles and new.module.compiles):
            return undecided("cannot_run", answer.entries)
        if another_order(old, new):
            return undecided("argument_order", answer.entries)
        if around.reseeded and (unseeded(old, known) or unseeded(new, known)):
            return undecided("changed_definition", answer.entries)
        if around.configured:
            return undecided("changed_configuration", answer.entries)
        around_them = [node for call in (old, new) for node in call.module.context.get(id(call.use.statement), ())]
        if around.inputs_differ(lines, old.reads | new.reads | names_in(around_them)):
            return undecided("changed_definition", answer.entries)
        if around.place_differs(lines):
            return undecided("moved_call", answer.entries)
    if answer.detail != EXPLAINED["fails"] and around.result_differs(lines, bound_names(old) | bound_names(new)):
        # A line such as model.set_params(...) or score = sqrt(score) can undo or add a change.
        return undecided("result_edited", answer.entries)
    return answer


def judge_edit(old: Call, new: Call, known: Knowledge, same_place: bool) -> Answer:
    answer = judge_change(old, new, known, same_place)
    if answer.status in ("preserved", "documented"):
        before = {entry.id for entry in found(old, known)}
        if still := [entry.id for entry in found(new, known) if unseen(entry) and entry.id in before]:
            return undecided("unseen_condition", tuple(sorted(still)))
    return answer


def judge_change(old: Call, new: Call, known: Knowledge, same_place: bool) -> Answer:
    if failing := [entry for entry in found(new, known) if fails(entry)]:
        return from_entries(failing, "fails")
    if "outside" in (old.use.form, new.use.form):
        return undecided("outside_catalog" if old.symbol == new.symbol or old.use.form == new.use.form
                         else "another_function")
    if old.group != new.group:
        return undecided("another_function", tuple(entry.id for entry in found(old, known)))
    root = False
    if not same_place:
        plain = new.module.without_root(new.use.node, new.use.statement)
        root = plain is not None and plain == (old.module.shape_of(old.use.statement),
                                               old.module.path_to(old.use.node, old.use.statement)[0])
        if not root:
            return undecided("surrounding_code")
    if old.hidden or new.hidden:
        return undecided("dynamic_arguments")
    relevant = known.relevant.get(old.symbol, set()) | known.relevant.get(new.symbol, set())
    target = Side(new.symbol, new.given, root)
    support = known.evidence.compare(old.side, target, relevant, new.several_outputs)
    if support.answer == "changed":
        return Answer("changed", None, "verified", EXPLAINED["differs" if support.exact else "near"], support.entries,
                      support.runs)
    if support.answer == "data":
        return undecided("data_dependent", support.entries)
    if root:
        return undecided("surrounding_code")
    remaining = extra_edits(old, new, relevant)
    if support.answer == "preserved" and not remaining:
        return Answer("preserved", None, "verified", EXPLAINED["same"], support.entries, support.runs)
    before = {entry.id for entry in found(old, known)}
    now = found(new, known)
    if remains := [entry for entry in now if entry.id in before and not unseen(entry)]:
        return from_entries(remains, "remains")
    if support.answer in ("disagree", "average"):
        return undecided("runs_disagree" if support.answer == "disagree" else "random_variation", support.entries)
    if support.answer in ("preserved", "uncovered"):
        return undecided("edited_argument" if remaining else "untested_setting", support.entries)
    if (answer := other_than_proved(old, new, known, relevant)) is not None:
        return answer
    return judge_documented(old, new, known, relevant, now)


def extra_edits(old: Call, new: Call, covered: set[str]) -> bool:
    """Whether anything was edited beside the arguments that the evidence covers."""
    names = {name for name in old.named.keys() | new.named.keys() if old.named.get(name) != new.named.get(name)}
    return bool(names - covered) or [item for item in old.places if item] != [item for item in new.places if item]


def other_than_proved(old: Call, new: Call, known: Knowledge, relevant: set[str]) -> Answer | None:
    """The runs prove which value keeps the old behaviour, and the new call states another number.

    No run compares the two, so this rests on the documented meaning of the argument. It only counts for an
    argument whose value alone was seen to make a difference.
    """
    for name, value, support in known.evidence.equal_settings(old.side, relevant):
        given = new.named.get(name)
        matters = any(entry.parameter == name and entry.verdict == "changed_default" and entry.id in support.entries
                      for entry in known.groups.get(old.symbol, ()))
        if given is not None and matters and other_setting(value, given) and name not in old.named and all(
                old.named.get(item) == new.named.get(item) for item in relevant - {name}):
            return Answer("changed", None, "documented_only", EXPLAINED["other_value"], support.entries)
    return None


def judge_documented(old: Call, new: Call, known: Knowledge, relevant: set[str], now: list[Entry]) -> Answer:
    """Follow the documented replacements of the old arguments and see whether the new call uses them."""
    entries = {entry.id: entry for entry in known.groups.get(old.symbol, ())}
    met = {entry.id for entry in found(old, known)}
    followed: set[str] = set()
    cited: list[str] = []
    waiting: Answer | None = None
    for name, given, wanted, rule in expectations(old, known):
        about = tuple(sorted(key for key in met if entries[key].parameter == name))
        if not about:
            continue
        open_ended = all(unseen(entries[key]) for key in about)
        actual = new.named.get(rule.name)
        default = None if rule.default is UNSTATED else literal(rule.default)
        if actual is not None and same_setting(actual, wanted):
            followed |= {name, rule.name}
            cited += about
        elif actual is not None:
            if other_setting(wanted, actual, not rule.synonyms) and open_ended:
                waiting = waiting or undecided("unseen_condition", about)
            elif other_setting(wanted, actual, not rule.synonyms):
                return Answer("changed", None, "documented_only", EXPLAINED["other_value"], about)
            else:
                waiting = waiting or undecided("untested_value" if wanted.kind == actual.kind == "literal"
                                               else "dynamic_value", about)
        elif default is None:
            waiting = waiting or undecided("dropped_setting", about)
        elif same_setting(default, wanted):
            followed |= {name, rule.name}
            cited += about
        elif other_setting(wanted, default, not rule.synonyms) or wanted.kind == "built":
            return Answer("changed", None, "documented_only", EXPLAINED["lost"], about)
        else:
            waiting = waiting or undecided("dynamic_value" if wanted.kind != "literal" else "dropped_setting", about)
    if waiting is not None:
        return waiting
    rest = replace_named(old, followed), replace_named(new, followed)
    if followed:
        if any(entry.id not in met for entry in now):
            return undecided("new_condition", tuple(entry.id for entry in now if entry.id not in met))
        if not extra_edits(*rest, set()):
            return Answer("documented", None, "documented_only", EXPLAINED["documented"], tuple(sorted(set(cited))))
    edited = {item for item in rest[0].named.keys() | rest[1].named.keys()
              if rest[0].named.get(item) != rest[1].named.get(item)}
    about = tuple(sorted(met | {entry.id for entry in now}))
    if old.symbol != new.symbol:
        return undecided("another_function", about)
    if edited - relevant or extra_edits(*rest, relevant):
        return undecided("edited_argument", about)
    if any(item.kind != "literal" for call in rest for name, item in call.named.items() if name in relevant):
        return undecided("dynamic_value", about)
    if any(entry.id not in met for entry in now):
        return undecided("new_condition", about)
    lost = {item for item in edited if item not in rest[1].named}
    return undecided("dropped_setting" if lost and edited == lost else "untested_value", about)


def on_target(call: Call, answer: Answer | None) -> Answer | None:
    """No change is known for code that does not run on the target version. What runs there instead is not judged."""
    return undecided("older_version_only", answer.entries) if (
        call.use.older and answer is not None and answer.status == "changed") else answer


def expectations(old: Call, known: Knowledge) -> list[tuple[str, Value | None, Value, Renamed]]:
    """For each documented replacement: the old argument, its value, the wanted new value and the rule."""
    result = []
    for (symbol, name), rule in RENAMED.items():
        given = old.named.get(name)
        if symbol != old.symbol or given is None:
            continue
        if rule.values is None:
            result.append((name, given, given, rule))
        else:
            for value, wanted in rule.values.items():
                if given == literal(value):
                    result.append((name, given, literal(wanted), rule))
    for (symbol, name), value in KEPT.items():
        if symbol == old.symbol and name not in old.named:
            result.append((name, None, literal(value), Renamed(name, UNSTATED)))
    return result


def replace_named(call: Call, dropped: set[str]) -> Call:
    return replace(call, named={name: value for name, value in call.named.items() if name not in dropped})


# The result


def shown_settings(call: Call | None, other: Call | None, known: Knowledge) -> tuple[str, ...]:
    """The arguments that the catalog names, as text. Another value is only said to be there."""
    if call is None or not call.use.calls:
        return ()
    names = set(known.relevant.get(call.symbol, ()))
    names |= {item for (symbol, name), rule in RENAMED.items() if symbol == call.symbol for item in (name, rule.name)}
    names |= {name for symbol, name in KEPT if symbol == call.symbol}
    given = call.named.keys() | (other.named.keys() if other is not None else set())
    lines = []
    for name in sorted(names & given):
        value = call.named.get(name)
        if value is None:
            lines.append(f"{name} is not set")
        elif value in known.literals.get(call.symbol, ()) and len(text := written(value)) < 200:
            lines.append(f"{name} is {text}")
        else:
            lines.append(f"{name} has another value")
    return tuple(lines)


def written(value: Value) -> str:
    if value.type in ("tuple", "list"):
        inner = ", ".join(written(item) for item in value.value)
        return f"[{inner}]" if value.type == "list" else f"({inner}{',' * (len(value.value) == 1)})"
    return repr(value.value)


def place(call: Call | None) -> Place | None:
    use = call.use if call is not None else None
    return Place(path=location(use.path), cell=use.cell, line=use.line, column=use.column) if use else None


def symbol_name(call: Call | None) -> str | None:
    """Only a name of the catalog or of a saved run. Another imported name stays private."""
    if call is None or call.use.form == "outside" or len({symbol for symbol, _ in call.use.calls}) != 1:
        return None
    return call.symbol


def row(old: Call | None, new: Call | None, answer: Answer, edited: bool, known: Knowledge, seen: Counter) -> Pair:
    call = new or old
    identity = digest([call.file, call.use.scope, call.group, answer.status, answer.reason, list(answer.entries)])
    seen[identity] += 1
    return Pair(id=digest([identity, seen[identity]])[:24], status=answer.status, reason=answer.reason,
                basis=answer.basis, edited=edited, before=place(old), after=place(new), symbol_before=symbol_name(old),
                symbol_after=symbol_name(new), settings_before=shown_settings(old, new, known),
                settings_after=shown_settings(new, old, known), detail=answer.detail, entry_ids=answer.entries,
                run_ids=answer.runs if answer.basis == "verified" else ())


def judge_left(call: Call, others: list[Call], known: Knowledge, is_new: bool) -> Answer | None:
    """A call without a counterpart. A new call that fails on the target version is a change in any case."""
    if call.use.form == "outside":
        return None
    if is_new and call.simple and (failing := [entry for entry in found(call, known) if fails(entry)]):
        return from_entries(failing, "fails")
    if is_new and call.use.form == "name" and (answer := judge_alone(call, known)) is not None:
        return answer
    if call.use.form in ("reference", "subclass", "lookup") and judge_alone(call, known) is None:
        return None
    moved = any(other.group == call.group and other.use.form == call.use.form for other in others)
    return undecided("ambiguous_match" if moved else "no_counterpart",
                     tuple(sorted({entry.id for entry in found(call, known)})) if call.simple else ())


def unread_items(scan: UseScan, side: Literal["before", "after"]) -> list[Unread]:
    items = []
    for gap in scan.gaps:
        reason, detail = GAPS[gap.code]
        items.append(NotAnalysed(path=location(gap.path), cell=gap.cell, line=gap.line, column=None, reason=reason,
                                 symbol=None, detail=detail, entry_ids=()))
    if omitted := scan.coverage.diagnostics_omitted:
        items.append(NotAnalysed(path=".", cell=None, line=None, column=None, reason="scan_limit", symbol=None,
                                 detail=f"{omitted} more unread places are not listed.", entry_ids=()))
    return [Unread(side=side, item=item) for item in dict.fromkeys(items)]


def compare_paths(before: Path, after: Path, catalog: Catalog, prior: str, target: str,
                  limits: ScanLimits = ScanLimits(), *, directory: Path = DATA,
                  evidence: Evidence | None = None) -> PairResult:
    """Compare two copies of a project. The code is read as text and never imported or run."""
    require_versions(prior, target)
    known, objects = prepare(catalog, evidence or Evidence.load(catalog, directory))
    words = with_values(known, objects)
    scans = [scan_uses(Path(root), words, limits, for_comparison=True) for root in (before, after)]
    sides = [describe(scan, known) for scan in scans]
    # Two single files are compared with each other, whatever their names are.
    single = Path(before).is_file() and Path(after).is_file()
    if single:
        for side in sides:
            for call in side:
                call.file = "."
    pairs, left, added = match(*sides, known)
    around = surroundings(sides, scans, pairs, single, known)
    rows: list[Pair] = []
    seen: Counter[str] = Counter()
    quiet = edits = 0
    judged = []
    for old, new in sorted(pairs, key=lambda item: order(item[1])):
        answer, edited = judge(old, new, known)
        judged.append((old, new, on_target(new, answer), edited))
    for old, new, answer, edited in judged:
        if edited and (answer is None or answer.status == "undecided"):
            # What such a call now returns or changes is open, and so is everything that is computed from it.
            around[old.file].spread(bound_names(old) | bound_names(new) or old.reads | new.reads)
    whole = Whole(scans, around, known, single)
    whole.drawn_differently(judged, [*left, *added])
    for old, new, answer, edited in judged:
        answer = with_surroundings(old, new, answer, around[old.file], known)
        if answer is None and new.use.form == "call" or answer is not None and answer.status in ("preserved",
                                                                                                 "documented"):
            entries = answer.entries if answer is not None else ()
            if (reason := doubt(old, new, answer, edited, around[old.file], known, whole)) is not None:
                answer = undecided(reason, entries)
            elif answer is not None and answer.status == "preserved" and (numbers_groups(old) or numbers_groups(new)):
                answer = answer._replace(detail=f"{answer.detail} {SAME_GROUPS}")
        edits += edited
        if answer is not None:
            rows.append(row(old, new, answer, edited, known, seen))
        elif edited:
            rows.append(row(old, new, undecided("edited_argument"), True, known, seen))
        else:
            quiet += new.use.form == "call"
    for call in left:
        if (answer := judge_left(call, added, known, False)) is not None:
            rows.append(row(call, None, answer, True, known, seen))
    for call in added:
        if (answer := on_target(call, judge_left(call, left, known, True))) is not None:
            rows.append(row(None, call, answer, True, known, seen))
    statuses = {scan.status for scan in scans}
    other_files, other_counts = compare_others(Path(before), Path(after), limits,
                                               {gap.path for scan in scans for gap in scan.gaps})
    cited = {name for item in rows for name in item.entry_ids}
    return PairResult(
        pair_result_version=1,
        status="failed" if "failed" in statuses else "partial" if "partial" in statuses else "complete",
        prior=prior, target=target, catalog_digest=catalog.digest, pairs=tuple(rows),
        entries=tuple(CitedEntry(
            id=entry.id, symbol=entry.symbol, parameter=entry.parameter, kind=entry.kind, verdict=entry.verdict,
            old_behaviour=entry.old_behaviour, new_behaviour=entry.new_behaviour, action=entry.action)
            for entry in catalog.entries if entry.id in cited),
        unread=tuple([*unread_items(scans[0], "before"), *unread_items(scans[1], "after")]),
        other_files=other_files,
        coverage=PairCoverage(
            **other_counts,
            files_before=scans[0].coverage.files_inspected, files_after=scans[1].coverage.files_inspected,
            calls_before=sum(call.use.form == "call" for call in sides[0]),
            calls_after=sum(call.use.form == "call" for call in sides[1]),
            other_edits=sum(item.edits for item in around.values()), pairs_edited=edits,
            pairs_unedited=len(pairs) - edits, unedited_without_known_change=quiet,
            calls_outside_catalog=sum(scan.calls_outside for scan in scans)))


def surroundings(sides: list[list[Call]], scans: list[UseScan], pairs: list[tuple[Call, Call]],
                 single: bool, known: Knowledge) -> dict[str, Around]:
    """The other edits of every file, with the same file keys as the calls."""
    labels: tuple[dict[int, list[str]], ...] = ({}, {})
    numbers = {id(call): f"pair{number}" for number, pair in enumerate(pairs) for call in pair}
    used: set[int] = set()
    files: list[dict[str, Module]] = []
    for number, (side, scan) in enumerate(zip(sides, scans, strict=True)):
        # The order of the calls inside one statement counts as well.
        for call in side:
            if call.use.statement is not None:
                labels[number].setdefault(id(call.use.statement), []).append(numbers.get(id(call), f"alone{id(call)}"))
            if isinstance(call.use.node, ast.Call):
                used.add(id(call.use.node.func))
        parsed = {call.use.path: call.module for call in side}
        files.append({"." if single else path: parsed.get(path) or Module(body, {}, steady=known.steady)
                      for path, body in scan.trees.items()})
    renamed: dict[str, tuple[set[str], set[str]]] = defaultdict(lambda: (set(), set()))
    for old, new in pairs:
        if old.simple and new.simple and old.symbol != new.symbol and old.group == new.group:
            renamed[old.file][0].add(old.symbol)
            renamed[old.file][1].add(new.symbol)
    found = {file: Around(files[0].get(file), files[1].get(file), labels, used, renamed[file])
             for file in sorted(files[0].keys() | files[1].keys())}
    configured = any(item.configured for item in found.values())
    patched = {name for item in found.values() for one in item.patches for name in one.patched}
    replaced = {path for item in found.values() for one in item.patches for path in one.modules}
    environment, moved_imports = (any(getattr(item, name) for item in found.values())
                                  for name in ("sets_environment", "sets_search_path"))
    places = {file: () if single else PurePosixPath(file).with_suffix("").parts for file in found}
    own_package = any("sklearn" in parts for parts in places.values())
    for item in found.values():
        item.configured, item.own_package = configured, own_package
        item.patched, item.replaced_modules = patched, replaced
        if environment:
            item.spread({"environ", "getenv"})
        if moved_imports:
            item.search_path_edited()
    # An edited file changes what other files import from it, and those can pass it on. A file can also change what
    # another one holds, as in conf.K = 5.
    names = {file: folder_and_name(parts) for file, parts in places.items()}
    waiting = [file for file, item in found.items() if item.edits]
    reached = set(waiting)
    while waiting:
        changed = {names[file] for file in waiting}
        special = {names[file] for file in waiting if found[file].implicit}
        waiting = [file for file, item in found.items() if item.imports_from(changed, special) and file not in reached]
        for item in found.values():
            paths, stores = item.changes_elsewhere()
            for file in found if paths else ():
                if "builtins" in paths or any(comes_from(path, {names[file]}) for path in paths):
                    found[file].get_changes(stores)
                    if file not in reached:
                        waiting.append(file)
        reached |= set(waiting)
    if any(not {"random", *item.tainted}.isdisjoint(names_in(module.seeding))
           if item.tainted is not None else item.seeds
           for item in found.values() for module in item.modules if item.edits) or any(
               item.reseeded for item in found.values()):
        for item in found.values():
            item.reseeded = True
    follow_versions(found, names)
    return found


def follow_versions(found: dict[str, Around], names: dict[str, tuple[str, str]]):
    """What depends on the installed version in one file can be imported by another one."""
    waiting = [file for file, item in found.items() if item.watch_versions(set())]
    while waiting:
        given = {names[file]: {name for name in found[file].by_version if not name.startswith("<")} for file in waiting}
        waiting = []
        for file, item in found.items():
            more: set[str] = set()
            for path, name in item.imported:
                for source, values in given.items():
                    if comes_from(path, {source}):
                        # from compat import NEW as new, from compat import *, and compat.NEW
                        last = path.rpartition(".")[2]
                        more |= {name} if last in values else values if last in ("*", source[1]) else set()
            if more and item.watch_versions(more):
                waiting.append(file)
    for item in found.values():
        item.choose()
    chosen = {name for item in found.values() for name in item.chosen}
    # A function that such a function calls is chosen with it.
    called: dict[str, set[str]] = defaultdict(set)
    for node in (node for item in found.values() for module in item.modules for node in module.nodes):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            called[node.name] |= names_in(node.body)
    pending = [name for name in chosen if name in called]
    while pending:
        for name in called[pending.pop()] - chosen:
            chosen.add(name)
            pending.extend([name] if name in called else [])
    for item in found.values():
        item.chosen = chosen


def folder_and_name(parts: tuple[str, ...]) -> tuple[str, str]:
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ("", *parts)[-2:] if parts else ("", "")


def order(call: Call) -> tuple:
    return call.use.path, call.use.cell or 0, call.use.line, call.use.column
