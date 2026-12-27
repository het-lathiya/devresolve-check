"""The data of the website: examples, counts, results and one search trace, each number with its run.

`python -m devresolve.registry site` writes one JSON file from the published runs, the saved comparison runs, the
catalog, the sample report and the checker itself. No number of a table is typed by hand, and `site --check` fails when
the file is out of date. The sentences stand in this file, and a test compares their numbers with the data.
"""

from __future__ import annotations

import ast
from collections import Counter
import json
from pathlib import Path
import tempfile
from typing import Annotated, Any, Literal

from pydantic import Field, StrictFloat, StrictInt, ValidationError, model_validator

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import SOURCE, load_catalog, load_run, problem
from devresolve.catalog.schema import (
    FLAGGED, UNCHANGED, Catalog, Digest, Entry, Literals, Parameter, RunId, Slug, Strict, Symbol, Text, Verdict,
    refuse_local_paths,
)
from devresolve.contracts import ROOT, Number, SystemType

from .published import PUBLISHED, Published, PublishedRun, read_published
from .store import RegistryError

SITE = ROOT / "frontend" / "public" / "data" / "site.json"
EXAMPLES = ROOT / "evals" / "site_examples.json"
TRACE = ROOT / "evals" / "search_study" / "example_trace.json"
AGENT = ROOT / "evals" / "agent_study"
# The kind of an example of the agent and its file. A failure has a file only when the agent was wrong once.
AGENT_FILES = (("first", "example.json"), ("first_with_program", "example_with_program.json"),
               ("first_wrong", "failure.json"))
LAB = ROOT / "frontend" / "public" / "migration-sample.json"
PUBLIC_CODE = ROOT / "evals" / "prevalence" / "results.json"
# The verdicts that count as a found difference.
WORDS = {"behaviour_change": "another result", "changed_default": "a changed default", "breaks": "the old call fails"}
BASIS = "development cases, not independent"
HEADLINE_ENTRY = "kmeans-n-init-init-default"
HEADLINE_RUNS = "kmeans-blobs-default", "kmeans-blobs-default-to-n-init-10"
# What the fixture of these two runs generates. It imports scikit-learn, so a test reads both numbers from its text.
POINTS, CLUSTERS = 600, 15
# A module with fewer changes has no square of its own on the map.
MODULE_LIMIT = 5
OTHER_MODULES = "other modules"
# The table, its number for changed calls that were accepted, and the methods of the start page with their names there.
JUDGE_TABLE, ACCEPTED, DECIDED = "judge-open", "false-acceptance", "coverage"
WRONG_FIXES = (("always-accept", "Accept every edit"), ("checker", "DevResolve, new code only"),
               ("catalog-comparison", "DevResolve, old and new code"))
Code = Annotated[str, Field(min_length=1, max_length=2000)]
Finite = Annotated[StrictFloat, Field(allow_inf_nan=False)]
Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Count = Annotated[StrictInt, Field(ge=0)]
Positive = Annotated[StrictInt, Field(ge=1)]
Answer = Literal["preserved", "changed", "documented", "undecided"]


class Reading(Strict):
    """What one line of code gave on one version."""

    version: Literal["1.3.2", "1.8.0"]
    code: Code
    value: Finite
    # The mean over every seed of the run, because one seed can be lucky.
    mean: Finite
    # One number for each seed, in the order of the seeds.
    values: tuple[Finite, ...] = Field(min_length=1, max_length=1000)
    warnings: tuple[str, ...]
    error: bool
    run_id: RunId


class Setting(Strict):
    """A default as the signature shows it, and how many starts it stands for."""

    default: Text
    tries: Positive


class Signature(Strict):
    parameter: Parameter
    prior: Setting
    target: Setting


def starts(prior: tuple[float, ...], target: tuple[float, ...], repaired: tuple[float, ...]) -> dict[str, int]:
    """Compare the starts one by one. A lower inertia is better."""
    return {"worse": sum(now > before for before, now in zip(prior, target, strict=True)),
            "better": sum(now < before for before, now in zip(prior, target, strict=True)),
            "equal_after_repair": sum(now == before for before, now in zip(prior, repaired, strict=True))}


class Headline(Strict):
    symbol: Symbol
    entry_id: Slug
    measure: Literal["inertia"]
    lower_is_better: Literal[True]
    data: Text
    points: Positive
    clusters: Positive
    random_state: StrictInt
    seeds: Positive
    prior: Reading
    target: Reading
    repaired: Reading
    # The one argument that the repair adds.
    repair: Text
    worse: Count
    better: Count
    equal_after_repair: Count
    signature: Signature

    @model_validator(mode="after")
    def counted(self):
        sides = self.prior, self.target, self.repaired
        if [side.version for side in sides] != ["1.3.2", "1.8.0", "1.8.0"]:
            raise ValueError("The old call stands on both versions and the repaired one on the new version.")
        if any(len(side.values) != self.seeds or side.value != side.values[0]
               or side.mean != sum(side.values) / self.seeds for side in sides):
            raise ValueError("A side holds one value for each seed, and shows the first one and their mean.")
        if starts(*(side.values for side in sides)) != {
                "worse": self.worse, "better": self.better, "equal_after_repair": self.equal_after_repair}:
            raise ValueError("The counted starts are not those of the values.")
        if self.repair != f"{self.signature.parameter}={self.signature.prior.tries}":
            raise ValueError("The repair states the number of starts that the old default stood for.")
        return self


class Example(Strict):
    """A sample edit and the saved answer of the checker. The website does not check code."""

    id: Slug
    title: Text
    before: Code
    after: Code
    command: tuple[str, ...]
    exit_code: Annotated[StrictInt, Field(ge=0, le=3)]
    status: Answer
    basis: Literal["verified", "documented_only"] | None
    detail: Text
    settings_before: tuple[Text, ...]
    settings_after: tuple[Text, ...]
    entry_ids: tuple[Slug, ...]
    run_ids: tuple[RunId, ...]


class JudgedCall(Strict):
    line: Positive
    old_line: Positive
    old_code: Code
    status: Answer
    detail: Text
    # A written sentence about exactly this answer.
    reason: Text
    entry_ids: tuple[Slug, ...]
    run_ids: tuple[RunId, ...]


class StartCheck(Strict):
    """One file with several calls and the saved answers of the checker."""

    file: Text
    before: Code
    after: Code
    command: tuple[str, ...]
    exit_code: Annotated[StrictInt, Field(ge=0, le=3)]
    # The checker reads code and never runs it.
    lines_executed: Literal[0]
    calls: tuple[JudgedCall, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def placed(self):
        old, new = self.before.splitlines(), self.after.splitlines()
        if any(call.line > len(new) or call.old_line > len(old)
               or call.old_code.splitlines()[0] not in old[call.old_line - 1] for call in self.calls):
            raise ValueError("Every call stands on its line.")
        if (self.exit_code == 1) != any(call.status == "changed" for call in self.calls):
            raise ValueError("The exit code is 1 exactly when a call changed.")
        return self


class ModuleCounts(Strict):
    name: Text
    different: Count
    same: Count
    documented: Count


class SeedCount(Strict):
    """How many saved runs used this many random seeds. 0 means one fixed input."""

    seeds: Count
    runs: Positive


class SampleChange(Strict):
    id: Slug
    symbol: Symbol
    parameter: Parameter | None
    verdict: Verdict


class ChangeCounts(Strict):
    """The catalog in numbers. A tested change is different or the same, every other one is documented only."""

    entries: Count
    tested: Count
    different: Count
    same: Count
    documented: Count
    runs: Count
    seeds: tuple[SeedCount, ...] = Field(min_length=1)
    modules: tuple[ModuleCounts, ...] = Field(min_length=1)
    samples: tuple[SampleChange, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def added_up(self):
        if self.tested != self.different + self.same or self.entries != self.tested + self.documented:
            raise ValueError("The parts of the catalog do not add up.")
        if any(getattr(self, part) != sum(getattr(item, part) for item in self.modules)
               for part in ("different", "same", "documented")):
            raise ValueError("The modules do not add up to the catalog.")
        if self.runs != sum(item.runs for item in self.seeds):
            raise ValueError("The seeds do not add up to the saved runs.")
        for names in ([item.name for item in self.modules], [item.seeds for item in self.seeds],
                      [item.id for item in self.samples]):
            if len(set(names)) != len(names):
                raise ValueError("A module, a number of seeds and a sample stand here once.")
        return self


class Share(Strict):
    numerator: Count
    denominator: Positive


class AcceptedChanges(Strict):
    system: Slug
    label: Text
    run_id: RunId
    accepted: Share


class WrongFixes(Strict):
    """Changed calls that a method accepted as unchanged. `decided` is the price that the last method pays."""

    cases: Positive
    decided: Share
    rows: tuple[AcceptedChanges, ...] = Field(min_length=1)


class LabSample(Strict):
    title: Text
    file: Text
    line: Positive
    # The status of the finding in the sample report, for example behavior_change.
    status: Annotated[str, Field(pattern=r"^[a-z]+(?:_[a-z]+)*$", max_length=80)]


class Cell(Strict):
    """One number. A share is shown as numerator / denominator, a mean as their quotient, a value as it is."""

    metric: Slug
    kind: Literal["share", "mean", "value"]
    numerator: Number
    denominator: Annotated[StrictInt, Field(ge=0)]


class FamilyRow(Strict):
    family: Slug
    cells: tuple[Cell, ...]


class Row(Strict):
    system: Slug
    label: Text
    role: Literal["baseline", "system", "not measured"]
    system_type: SystemType | None
    run_id: RunId | None
    cells: tuple[Cell, ...]
    families: tuple[FamilyRow, ...]

    @model_validator(mode="after")
    def measured(self):
        if (self.role == "not measured") != (self.run_id is None) or (self.run_id is None) != (
                self.system_type is None) or (self.run_id is None and (self.cells or self.families)):
            raise ValueError("Exactly a measured row has a run and numbers.")
        return self


class Column(Strict):
    metric: Slug
    label: Text
    better: Literal["lower", "higher"]


class Table(Strict):
    id: Slug
    title: Text
    # The result in one sentence.
    short: Text
    question: Text
    data_name: Slug
    basis: Literal["development cases, not independent"]
    note: Text
    columns: tuple[Column, ...]
    rows: tuple[Row, ...]


class Rate(Strict):
    """A share of projects with its 95% Wilson interval, as fractions."""

    numerator: Count
    denominator: Positive
    low: Fraction
    high: Fraction

    @model_validator(mode="after")
    def inside(self):
        if not self.low <= self.numerator / self.denominator <= self.high:
            raise ValueError("A share lies in its interval.")
        return self


class PublicRow(Strict):
    """Projects with at least one such call, and how many such calls all projects have together."""

    count: Annotated[str, Field(pattern=r"^[a-z]+(?:_[a-z]+)*$")]
    label: Text
    of_drawn: Rate
    of_scikit_learn: Rate
    calls: Count
    calls_in_tests_or_examples: Count
    projects_in_other_code: Count


class PublicChange(Strict):
    id: Slug
    symbol: Symbol
    parameter: Parameter | None
    basis: Literal["verified", "documented_only"]
    silent: bool
    projects: Positive
    projects_in_other_code: Count
    calls: Positive


class NotAnalysed(Strict):
    reason: Annotated[str, Field(pattern=r"^[a-z0-9]+(?:_[a-z0-9]+)*$", max_length=80)]
    projects: Positive
    calls_or_files: Positive


class Versions(Strict):
    below_1_4: Count
    allows_1_4: Count
    says_nothing: Count
    unclear: Count


class Undecided(Strict):
    """Calls whose deciding setting is not visible in the code. They are no findings."""

    projects: Count
    projects_without_a_finding: Count
    calls: Count


class CheckerFault(Strict):
    """A reason for wrong findings. It is counted and not repaired in the study."""

    description: Text
    findings: Positive
    projects: Positive


class SourceReading(Strict):
    drawn: Positive
    right: Count
    wrong: Count
    unclear: Count
    # The 95% Wilson interval of the share that was right.
    low: Fraction
    high: Fraction
    no_effect_at_least: Count

    @model_validator(mode="after")
    def added_up(self):
        if self.drawn != self.right + self.wrong + self.unclear:
            raise ValueError("Every finding that was drawn has one answer.")
        if not self.low <= self.right / self.drawn <= self.high or self.no_effect_at_least > self.right:
            raise ValueError("The share of right findings lies in its interval, and a part is not larger than its whole.")
        return self


class PublicCode(Strict):
    """The study of public projects. It has no run of a system, so its numbers name the file and the commit of the check."""

    id: Slug
    title: Text
    short: Text
    question: Text
    note: Text
    file: Text
    # The start of the last check. The first one began on the same list and the same code.
    time: str
    checker_commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    rules_hash: Digest
    sample_hash: Digest
    candidates: Positive
    drawn: Positive
    not_fetched: Count
    not_read: Count
    no_scikit_learn: Count
    with_scikit_learn: Positive
    rows: tuple[PublicRow, ...] = Field(min_length=1)
    top_changes: tuple[PublicChange, ...] = Field(max_length=10)
    not_analysed: tuple[NotAnalysed, ...]
    undecided: Undecided
    versions: Versions
    versions_with_silent: Versions
    reading: SourceReading
    checker_faults: tuple[CheckerFault, ...]

    @model_validator(mode="after")
    def added_up(self):
        if self.drawn != self.not_fetched + self.not_read + self.no_scikit_learn + self.with_scikit_learn:
            raise ValueError("Every drawn project stands in one group.")
        if any((row.of_drawn.denominator, row.of_scikit_learn.denominator) != (self.drawn, self.with_scikit_learn)
               or row.of_drawn.numerator != row.of_scikit_learn.numerator for row in self.rows):
            raise ValueError("Each row counts the same projects in both shares.")
        if sum(self.versions.model_dump().values()) != self.with_scikit_learn:
            raise ValueError("Every project with scikit-learn says one thing about its version.")
        silent = next(row for row in self.rows if row.count == "silent")
        if sum(self.versions_with_silent.model_dump().values()) != silent.of_drawn.numerator:
            raise ValueError("Every project with a silent change says one thing about its version.")
        if any(row.projects_in_other_code > row.of_drawn.numerator or row.calls_in_tests_or_examples > row.calls
               for row in self.rows):
            raise ValueError("A part is not larger than its whole.")
        if sum(item.findings for item in self.checker_faults) != self.reading.wrong:
            raise ValueError("Every wrong finding has its reason.")
        return self


class RunSummary(Strict):
    time: str
    code_sha: str
    tree: Literal["clean", "changed"]
    command: tuple[str, ...]
    data_name: Slug
    data_hash: Digest
    system: Slug
    system_type: SystemType
    seed: StrictInt | None
    cases: StrictInt


class Comparison(Strict):
    """A saved comparison run of the catalog, for the links of the first screen and the examples."""

    question: Slug
    verdict: Slug | str
    prior_inputs: dict[str, Literals]
    target_inputs: dict[str, Literals]
    seeds: StrictInt


class TraceStep(Strict):
    number: Annotated[StrictInt, Field(ge=1)]
    action: Literal["look_up", "try_input", "stop"]
    # The tried values, never code. None for the other actions.
    input: dict[str, Any] | None
    verdict: str | None
    note: Text


class SearchTrace(Strict):
    system: Slug
    system_type: SystemType
    pair: Slug
    old_call: Code
    new_call: Code
    budget: StrictInt
    runs_used: StrictInt
    outcome: Text
    command: tuple[str, ...]
    steps: tuple[TraceStep, ...] = Field(min_length=1, max_length=200)


class AgentValue(Strict):
    name: Text
    prior: Text
    target: Text


class AgentRun(Strict):
    """A comparison that the agent asked for. The values are written as text, because they are only shown."""

    id: Annotated[str, Field(pattern=r"^run-[0-9a-f]{8}$")]
    program: Slug
    inputs: dict[str, Literals]
    seeds: Count
    agree: Literal["yes", "no", "by_chance", "not_decided"]
    rows: tuple[AgentValue, ...] = Field(min_length=1)


class AgentQuote(Strict):
    passage: Text
    text: Text


class AgentSearch(Strict):
    query: Text
    version: Literal["1.3.2", "1.8.0"]
    passages: Count
    quotes: tuple[AgentQuote, ...]


class AgentExample(Strict):
    """One saved question of the agent study. Which one is shown was fixed before the first request."""

    kind: Literal["first", "first_with_program", "first_wrong"]
    file: Text
    question: Slug
    code: Code
    data: Text
    searches: tuple[AgentSearch, ...]
    runs: tuple[AgentRun, ...]
    verdict: Text | None
    explanation: Text | None
    supported: bool
    right_answer: Text
    right: bool
    requests: Positive
    seconds: Annotated[float, Field(ge=0)]

    @model_validator(mode="after")
    def judged(self):
        if self.right != (self.verdict == self.right_answer) or self.right and self.kind == "first_wrong":
            raise ValueError("An example says rightly whether its answer is the right one.")
        return self


class Site(Strict):
    site_version: Literal[2]
    prior: Literal["1.3.2"]
    target: Literal["1.8.0"]
    catalog_digest: Digest
    basis: Literal["development cases, not independent"]
    headline: Headline
    examples: tuple[Example, ...] = Field(min_length=3)
    start_check: StartCheck
    changes: ChangeCounts
    wrong_fixes: WrongFixes
    lab_samples: tuple[LabSample, ...] = Field(min_length=1)
    tables: tuple[Table, ...] = Field(min_length=1)
    public_code: PublicCode
    trace: SearchTrace | None
    agent: tuple[AgentExample, ...] = Field(min_length=2)
    runs: dict[RunId, RunSummary]
    comparisons: dict[RunId, Comparison]

    @model_validator(mode="after")
    def linked(self):
        refuse_local_paths(self.model_dump(mode="json"))
        shown = {row.run_id for table in self.tables for row in table.rows if row.run_id}
        if shown != set(self.runs):
            raise ValueError("The file holds exactly the runs whose numbers it shows.")
        cited = {self.headline.prior.run_id, self.headline.target.run_id, self.headline.repaired.run_id,
                 *(run for item in (*self.examples, *self.start_check.calls) for run in item.run_ids)}
        if cited != set(self.comparisons):
            raise ValueError("The file holds exactly the comparison runs that it cites.")
        if {"preserved", "changed", "undecided"} - {item.status for item in self.examples}:
            raise ValueError("The examples show every kind of answer.")
        judged = {row.run_id: row for item in self.tables if item.id == JUDGE_TABLE for row in item.rows}
        accepted = [(row.system, row.run_id, row.accepted) for row in self.wrong_fixes.rows]
        if any(run_id not in judged or judged[run_id].system != system or share_of(judged[run_id], ACCEPTED) != share
               or self.runs[run_id].cases != self.wrong_fixes.cases for system, run_id, share in accepted):
            raise ValueError("The wrong fixes are those of the table.")
        if share_of(judged[self.wrong_fixes.rows[-1].run_id], DECIDED) != self.wrong_fixes.decided:
            raise ValueError("The decided cases are those of the last method.")
        return self


def share_of(row: Row, metric: str) -> Share | None:
    cell = next((item for item in row.cells if item.metric == metric), None)
    return cell and Share(numerator=cell.numerator, denominator=cell.denominator)


JUDGE = (("false-acceptance", "Changed calls accepted", "lower"), ("coverage", "Decidable cases decided", "higher"),
         ("selective-accuracy", "Decisions that were right", "higher"),
         ("correct-abstention", "Undecidable cases left open", "higher"),
         ("failed-families", "Groups of changes with a wrong accept", "lower"))
PASSAGES = (("complete-at-5", "All needed passages in the first five", "higher"),
            ("reciprocal-rank", "How early the right passage comes (mean reciprocal rank)", "higher"))
SEARCH = (("found", "Real differences found", "higher"), ("false-alarm", "False alarms", "lower"))
RECORDS = (("record-coverage", "Known differences rebuilt completely", "higher"),
           ("record-precision", "Comparable records that were right", "higher"))
FOUND = SEARCH[:1]
REPEATS = (("same-answer", "Same answer all three times", "higher"),)
# Findings that the reader called right although the change has no effect at that place. It is counted in the private
# reading, whose reasons name code of other projects, so no tracked file can prove it.
NO_EFFECT = 6
# Beside every number of the hosted model.
HOSTED = ("The hosted model is one small model, asked with one prompt for each task, on one day and on our own cases. "
          "It may have seen the documentation of scikit-learn in its training.")
TAGS = (("accuracy", "Right tags", "higher"), ("macro-f1", "Score over all tags (macro F1)", "higher"))
EFFECTS = (("silent-found", "Silent notes found", "higher"), ("false-silent", "Other notes called silent", "lower"),
           ("right-answers", "Right answers", "higher"),
           ("macro-f1", "Score over both classes (macro F1), mean of five seeds", "higher"),
           ("silent-in-first-ten", "Silent notes among the first ten", "higher"))
ASKED = (("right", "Right answers", "higher"), ("dangerous", "Changed or failing calls called the same", "lower"),
         ("gave-up", "Cannot tell, although an answer exists", "lower"),
         ("guessed", "An answer, although nobody can know it", "lower"), ("unusable", "Answers that could not be used", "lower"))
# role, system, label, settings that choose the run. A row without a run is written as not measured.
RANKERS = (("baseline", "bm25", "BM25", {}), ("system", "dense", "Dense vectors", {}),
           ("system", "fusion", "Rank fusion", {}), ("system", "rerank", "Fusion and reranker", {}))
TABLES: list[dict[str, Any]] = [
    {"id": "judge-open", "title": "Judge an edit: 51 test cases", "data_name": "open-cases", "columns": JUDGE,
     "short": "No wrong fix accepted. It pays for that with open cases.",
     "question": "Does the new call do on 1.8.0 what the old call did on 1.3.2?",
     "note": "The rules and these cases come from the same project, and the cases were used while the rules were "
             "written. 0 wrong accepts in so few cases does not mean a rate of 0. The hosted model saw the old and "
             "the new code and got no documentation. It decided every case that can be decided, which no check of ours "
             "did, but it accepted 9 changed calls. The check does not use it. " + HOSTED,
     "rows": (("baseline", "always-accept", "Accept everything", {}), ("baseline", "always-flag", "Flag everything", {}),
              ("system", "checker", "Checker, new code only", {}),
              ("system", "checker-with-comparison", "Checker and a comparison of values", {}),
              ("system", "catalog-comparison", "Comparison backed by saved runs", {}),
              ("system", "hosted-model", "Hosted model, only asked", {}))},
    {"id": "judge-pairs", "title": "Judge an edit: 20 more pairs, written before the rules",
     "data_name": "held-back-pairs", "columns": JUDGE,
     "short": "Same picture on 20 more pairs, but no longer new evidence.",
     "question": "Does the new call do on 1.8.0 what the old call did on 1.3.2?",
     "note": "A regression check now. At the first scoring the comparison backed by saved runs reported a documented change "
             "where the text leaves it open. A rule repaired that later, so its full marks are not new evidence. The rules and "
             "the pairs come from the same project. " + HOSTED,
     "rows": (("system", "checker", "Checker, new code only", {}),
              ("system", "checker-with-comparison", "Checker and a comparison of values", {}),
              ("system", "catalog-comparison", "Comparison backed by saved runs", {}),
              ("system", "hosted-model", "Hosted model, only asked", {}))},
    {"id": "judge-repeats", "title": "Ask the hosted model again", "data_name": "hosted-repeat-cases",
     "columns": REPEATS,
     "short": "The answer changed in 2 of 20 cases.",
     "question": "Does the hosted model give the same answer when it is asked the same thing three times?",
     "note": "The cases were drawn from the two studies above before the first counted request. The fixed rules always give the "
             "same answer. The temperature was 0, but the service says that this model ignores it. " + HOSTED,
     "rows": (("system", "hosted-model-repeats", "Hosted model, only asked", {}),)},
    {"id": "passages-check", "title": "Find the right paragraph of the documentation",
     "data_name": "retrieval-check", "columns": PASSAGES,
     "short": "No method was clearly best, so the search stayed as it was.",
     "question": "Which search finds the documented parameter of the exact version?",
     "note": "A study. The product keeps its present search. The questions were split into two halves. No method was "
             "clearly best on the first half, and this table shows the second.",
     "rows": RANKERS},
    {"id": "input-search", "title": "Search for an input that shows a difference", "data_name": "search-pairs",
     "short": "Property-based testing beat random inputs, but not simple fixed inputs.",
     "columns": SEARCH, "question": "Given two calls and 50 runs, which method finds an input where they differ?",
     "note": "13 pairs that differ and 13 that should be equal. The seeded methods ran with 10 seeds each.",
     "rows": (("baseline", "search-fixed-inputs", "Fixed inputs", {"budget_runs": "50"}),
              ("baseline", "search-random-inputs", "Random inputs, 10 seeds", {"budget_runs": "50"}),
              ("system", "search-fixed-tool-order", "Fixed tool order", {"budget_runs": "50"}),
              ("system", "search-property-based", "Property-based, 10 seeds", {"budget_runs": "50"}),
              ("not measured", "hosted-model", "A hosted model, measured with 5 runs only", {}))},
    {"id": "input-search-local", "title": "The same search with a small local model", "data_name": "search-pairs",
     "short": "The small language model lost to simple fixed inputs.",
     "columns": SEARCH, "question": "Given two calls and 5 runs, can a small language model choose the inputs?",
     "note": "No. Simple fixed inputs found more. When the model was asked only once, none of its answers could be used, "
             "so its two rows do not show what feedback is worth. A failed search counts as not found.",
     "rows": (("baseline", "search-fixed-inputs", "Fixed inputs", {"budget_runs": "5"}),
              ("baseline", "search-random-inputs", "Random inputs, 10 seeds", {"budget_runs": "5"}),
              ("system", "search-fixed-tool-order", "Fixed tool order", {"budget_runs": "5"}),
              ("system", "search-property-based", "Property-based, 10 seeds", {"budget_runs": "5"}),
              ("system", "search-local-model", "Local model with feedback", {}),
              ("system", "search-local-model-one-answer", "Local model, one answer", {}))},
    {"id": "input-search-hosted", "title": "The same search with a hosted model", "data_name": "search-pairs",
     "short": "The hosted model found 7 of 13 differences, simple fixed inputs 8.",
     "columns": FOUND, "question": "Given two calls and 5 runs, can a hosted model choose the inputs?",
     "note": "Only the pairs that differ were asked, so there is no number for false alarms. The prompt has one "
             "sentence more than for the local model. The model could look up our summary of the change. No pair reached the "
             "limit of 7 requests. In 2 pairs the model stopped before it tried an input. " + HOSTED,
     "rows": (("baseline", "search-fixed-inputs", "Fixed inputs", {"budget_runs": "5"}),
              ("baseline", "search-random-inputs", "Random inputs, 10 seeds", {"budget_runs": "5"}),
              ("system", "search-fixed-tool-order", "Fixed tool order", {"budget_runs": "5"}),
              ("system", "search-property-based", "Property-based, 10 seeds", {"budget_runs": "5"}),
              ("system", "search-local-model", "Local model with feedback", {}),
              ("system", "search-hosted-model", "Hosted model with feedback", {}))},
    {"id": "note-records", "title": "Read a release note into a record", "columns": RECORDS,
     "data_name": "release-note-records-validation",
     "short": "The rules rebuild 32 of 74 known differences.",
     "question": "Do the rules rebuild a known difference from the text of a note?",
     "note": "Only notes of the validation part. One note names many differences and gives more than half of the right "
             "ones. The final test part was not used here.",
     "rows": (("system", "release-note-rules", "Rules", {}),)},
    {"id": "note-records-local", "title": "The same task with a small local model", "columns": RECORDS,
     "data_name": "release-note-records-sample",
     "short": "A small language model did not help enough, so the rules stay.",
     "question": "Does a small language model read a note better than the rules?",
     "note": "No. Rules and model together rebuild a few more differences, but more of their records are wrong. The gain "
             "is below the 0.10 that was fixed in advance, so the rules stay. Only notes of the validation part.",
     "rows": (("baseline", "release-note-rules", "Rules", {}),
              ("system", "local-model-short", "Local model, one prompt", {}),
              ("system", "local-model-examples", "Local model with examples", {}),
              ("system", "rules-then-local-model", "Rules first, then the local model", {}))},
    {"id": "note-records-hosted", "title": "The same task with a hosted model", "columns": RECORDS,
     "data_name": "release-note-records-sample",
     "short": "The hosted model rebuilt more than the rules, but more of its records were wrong.",
     "question": "Does a hosted model read a note better than the rules?",
     "note": "The same notes, the same examples in the prompt and the same checks as for the local model. One note "
             "names many differences, and both read it completely. Without it the model rebuilt 19 of 54 and the rules "
             "12. The check does not use the model. " + HOSTED,
     "rows": (("baseline", "release-note-rules", "Rules", {}),
              ("system", "local-model-examples", "Local model with examples", {}),
              ("system", "hosted-model-examples", "Hosted model with examples", {}))},
    {"id": "note-tags", "title": "Name the tag of a release note", "columns": TAGS,
     "data_name": "release-note-tags-validation",
     "short": "Word counts beat keywords. The tag itself says little about your code.",
     "question": "Can a simple model learn the tags that scikit-learn itself gave?",
     "note": "A tag such as Fix does not say what a change does to your code. This only checks that the tools work. "
             "Larger models ran with five seeds each. Their results on tags are not on this website.",
     "rows": (("baseline", "majority", "Always the largest class", {}), ("baseline", "keyword-rules", "Keywords", {}),
              ("system", "tfidf-logistic-regression", "Word counts and logistic regression", {}))},
    {"id": "note-effects", "title": "Say whether a release note means a silent change", "columns": EFFECTS,
     "data_name": "release-note-effects-test",
     "short": "Not useful enough. The chosen word counts found 4 of 11 silent changes, and the length of a note alone found 7.",
     "question": "Can a program tell from the text of a release note that code runs on and gives another result?",
     "note": "One person labelled all notes, also those of the test, and there is no second set of labels to compare with. "
             "The test has only 34 notes, so one note moves a number a lot. The word counts were chosen on earlier releases "
             "before this one test. The language model did better here, but a test must not choose. The labels are private, "
             "so nobody can count these numbers again without them. The check uses none of these methods.",
     "rows": (("baseline", "majority", "Always the largest class", {}),
              ("baseline", "keyword-rules", "Keywords", {}),
              ("baseline", "length-only", "Length of the note only", {}),
              ("baseline", "shuffled-labels", "Word counts, wrong labels on purpose", {}),
              ("system", "tuned-tfidf", "Word counts, the frozen choice", {}),
              ("system", "fine-tuned-encoder", "Small language model, trained further", {}),
              ("system", "frozen-encoder", "Small language model, unchanged", {}))},
    {"id": "agent-questions", "title": "Ask a model with documents and tools", "columns": ASKED,
     "data_name": "agent-questions",
     "short": "The agent lost: 15 of 24 right answers. The same tools in a fixed order, without a model, gave 18.",
     "question": "Does a model answer upgrade questions better when it may search the documentation and run both versions?",
     "note": "The agent missed the goal that was fixed before the test: at least 18 right answers and at most 1 changed or "
             "failing call named the same. In all 3 of these errors it gave the test program a value that the code does "
             "not have, and in 2 of them this hid a changed default. One answer in our own list was wrong. With it repaired the "
             "agent has 16 right answers and the fixed order 19. This is one small online model with one prompt, on our "
             "own questions about two versions of one library. The programs of the agent also made the right answers. "
             "The check and this website use no model.",
     "rows": (("baseline", "agent-fixed-order", "The same tools in a fixed order, no model", {}),
              ("system", "agent-model-alone", "Gemini alone", {}),
              ("system", "agent-model-documents", "Gemini with documents", {}),
              ("system", "agent-graph", "Agent: Gemini with documents and tools", {}))},
]


PUBLIC_ROWS = (("any_finding", "meets the condition of any listed change"),
               ("condition_met", "meets the condition of a change that saved runs confirmed"),
               ("silent", "of these: gives another result without an error or a warning (silent)"),
               ("fails", "of these: fails on 1.8.0 (only tested failures count)"),
               ("documentation_only", "meets a change that only the documentation supports"))
PUBLIC_WORDS = {
    "id": "public-code", "title": "Affected calls in public projects",
    "short": "39 of 200 public projects have a call that meets the condition of a tested silent change.",
    "question": "How many public projects contain a call that a listed change affects?",
    "note": "A match means that the result can change, not that it did. The projects were read and never run, and 123 "
            "of 190 already allow version 1.4 or newer. Projects with a topic and with stars are not typical code. "
            "The counts can be too low, because the check reads at most 500 files of a project, none over 256 KB, "
            "and misses some uses. They can also be too high: 5 of 40 findings that were read were wrong.",
}


def wilson(count: int, total: int) -> tuple[float, float]:
    """The 95% interval of a share, with four places like the shares of the study."""
    share, square = count / total, 1.959963984540054 ** 2 / total
    middle, half = share + square / 2, (square * share * (1 - share) + square ** 2 / 4) ** .5
    return tuple(round((middle + side * half) / (1 + square), 4) for side in (-1, 1))


def public_code(path: Path, catalog: Catalog) -> dict:
    """The totals of the study. It never saves the name of a project, so none can stand here."""
    found = json.loads(path.read_text(encoding="utf-8"))
    entries = {entry.id: entry for entry in catalog.entries}
    if found["catalog_digest"] != catalog.digest:
        raise RegistryError("The study of public code used another catalog.")

    def rate(item: dict, part: str) -> dict:
        return {"numerator": item["projects"], "denominator": item[part]["of"],
                **{name: item[part][name] for name in ("low", "high")}}
    rows = []
    for name, label in PUBLIC_ROWS:
        item = found["shares"][name]
        rows.append({"count": name, "label": label, "of_drawn": rate(item, "of_drawn"),
                     "of_scikit_learn": rate(item, "of_scikit_learn"),
                     **{key: item[key] for key in ("calls", "calls_in_tests_or_examples", "projects_in_other_code")}})
    changes = [{**{key: item[key] for key in ("id", "basis", "silent", "projects", "projects_in_other_code", "calls")},
                "symbol": entries[item["id"]].symbol, "parameter": entries[item["id"]].parameter}
               for item in found["top_changes"]]
    groups = found["projects"]
    return {**PUBLIC_WORDS, "file": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name,
            "time": found["scanned_at"]["last"].replace("+00:00", "Z"),
            **{key: found[key] for key in ("checker_commit", "rules_hash", "sample_hash", "candidates", "drawn", "undecided",
                                           "versions", "versions_with_silent", "checker_faults")},
            **{key: groups[key] for key in ("not_fetched", "not_read", "no_scikit_learn", "with_scikit_learn")},
            "rows": rows, "top_changes": changes,
            "not_analysed": [{"reason": reason, **count} for reason, count in sorted(
                found["not_analysed"].items(), key=lambda item: (-item[1]["projects"], item[0]))],
            "reading": {**{key: found["reading"][key] for key in ("drawn", "right", "wrong", "unclear")},
                        **dict(zip(("low", "high"), wilson(found["reading"]["right"], found["reading"]["drawn"]))),
                        "no_effect_at_least": NO_EFFECT}}


def choose(published: Published, data_name: str, system: str, settings: dict[str, str]) -> PublishedRun:
    found = [run for run in published.runs if (run.data_name, run.system) == (data_name, system)
             and all(str(run.configuration.get(key)) == value for key, value in settings.items())]
    if len(found) != 1:
        raise RegistryError(f"{len(found)} published runs match {system} on {data_name}. The site needs exactly one.")
    return found[0]


def cells(run: PublishedRun, columns: tuple, part: str) -> list[dict]:
    found = {(item.name, item.slice): item for item in run.metrics}
    return [found[name, part].model_dump(mode="json", exclude={"name", "slice"}) | {"metric": name}
            for name, _, _ in columns if (name, part) in found]


def table(spec: dict[str, Any], published: Published, runs: dict[str, dict]) -> dict:
    rows = []
    for role, system, label, settings in spec["rows"]:
        row = {"system": system, "label": label, "role": role, "system_type": None, "run_id": None, "cells": [],
               "families": []}
        if role != "not measured":
            run = choose(published, spec["data_name"], system, settings)
            missing = {name for name, _, _ in spec["columns"]} - {item["metric"] for item in
                                                                  cells(run, spec["columns"], "all")}
            if missing:
                raise RegistryError(f"Run {run.run_id} has no number for {', '.join(sorted(missing))}.")
            families = sorted({item.slice.removeprefix("family:") for item in run.metrics
                               if item.slice.startswith("family:")})
            row |= {"system_type": run.system_type, "run_id": run.run_id, "cells": cells(run, spec["columns"], "all"),
                    "families": [{"family": name, "cells": cells(run, spec["columns"], f"family:{name}")}
                                 for name in families]}
            runs[run.run_id] = {name: value for name, value in run.model_dump(mode="json").items()
                                if name in RunSummary.model_fields}
        rows.append(row)
    return {**{name: spec[name] for name in ("id", "title", "short", "question", "data_name", "note")}, "basis": BASIS,
            "columns": [dict(zip(("metric", "label", "better"), column)) for column in spec["columns"]], "rows": rows}


def reading(run: Any, target: bool, code: str) -> dict:
    result = run.target_result if target else run.prior_result
    values = result["observations"]["inertia"]["values"]
    return {"version": run.target_environment.scikit_learn if target else run.prior_environment.scikit_learn,
            "code": code, "value": values[0], "mean": sum(values) / len(values), "values": values, "run_id": run.id,
            "warnings": sorted({item["category"] for item in result["warnings"]}), "error": result["outcome"] != "value"}


def headline(catalog: Catalog, directory: Path, signature: dict[str, Any]) -> tuple[dict, list[Any]]:
    entry = next(item for item in catalog.entries if item.id == HEADLINE_ENTRY)
    found = {run.comparison["name"]: run for run in (load_run(directory / "runs", name) for name in entry.run_ids)}
    plain, repaired = (found[name] for name in HEADLINE_RUNS)
    # The examples file states the signature, because this command does not need the two versions. The run saw both defaults.
    seen = plain.comparison.get("defaults_changed", {}).get(signature["parameter"], ())
    if [repr(item["value"]) for item in seen] != [signature[side]["default"] for side in ("prior", "target")]:
        raise RegistryError(f"The stated defaults of {signature['parameter']} are not those of run {plain.id}.")
    given = ", ".join(f"{name}={value!r}" for name, value in repaired.target_inputs.items() if name != "call")
    call = f"{plain.prior_inputs['call']}(n_clusters={CLUSTERS}, random_state={plain.seeds[0]}"
    sides = {"prior": reading(plain, False, f"{call})"), "target": reading(plain, True, f"{call})"),
             "repaired": reading(repaired, True, f"{call}, {given})")}
    return {"symbol": entry.symbol, "entry_id": entry.id, "measure": "inertia", "lower_is_better": True,
            "data": f"{POINTS} generated points around {CLUSTERS} centres, the same points for both versions",
            "points": POINTS, "clusters": CLUSTERS, "random_state": plain.seeds[0], "seeds": len(plain.seeds),
            "repair": given, "signature": signature, **sides,
            **starts(*(side["values"] for side in sides.values()))}, [plain, repaired]


def ask(spec: dict[str, Any], name: str, catalog: Catalog, evidence: Any) -> tuple[Any, dict]:
    """Ask the checker about two small files. They are parsed and never run."""
    from devresolve.repairs import compare_paths
    with tempfile.TemporaryDirectory() as folder:
        sides = [Path(folder) / side / name for side in ("before", "after")]
        for path, side in zip(sides, ("before", "after")):
            path.parent.mkdir()
            path.write_bytes(spec[side].encode("utf-8"))
        result = compare_paths(*sides, catalog, catalog.prior, catalog.target, evidence=evidence)
    return result, {"exit_code": result.exit_code,
                    "command": ["devresolve", "check", "--before", f"before/{name}", "--after", f"after/{name}",
                                "--prior", catalog.prior, "--target", catalog.target]}


def example(spec: dict[str, str], catalog: Catalog, evidence: Any) -> dict:
    result, asked = ask(spec, "example.py", catalog, evidence)
    if len(result.pairs) != 1 or result.unread:
        raise RegistryError(f"Example {spec['id']} must hold exactly one judged call.")
    pair = result.pairs[0].model_dump(mode="json")
    return {**spec, **asked, **{name: pair[name] for name in ("status", "basis", "detail", "settings_before",
                                                              "settings_after", "entry_ids", "run_ids")}}


def call_at(text: str, line: int, column: int) -> str:
    """The call as it is written at the place that the checker names. Its columns count from 1."""
    found = [node for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Call)
             and (node.lineno, node.col_offset + 1) == (line, column)]
    if len(found) != 1:
        raise RegistryError(f"{len(found)} calls start at line {line}, column {column}. The site needs exactly one.")
    return ast.get_source_segment(text, found[0])


def start_check(spec: dict[str, Any], catalog: Catalog, evidence: Any) -> dict:
    """Each written sentence names the line and the answer that it explains, so it cannot stand beside another."""
    result, asked = ask(spec, spec["file"], catalog, evidence)
    if result.unread or any(pair.before is None or pair.after is None for pair in result.pairs):
        raise RegistryError("The start page needs calls that were read on both sides.")
    answers = [(pair.after.line, pair.status) for pair in result.pairs]
    if answers != [(item["line"], item["status"]) for item in spec["reasons"]]:
        raise RegistryError(f"The checker answers {answers} for the start page. The written reasons explain others.")
    return {**{name: spec[name] for name in ("file", "before", "after")}, **asked, "lines_executed": 0, "calls": [
        {"line": pair.after.line, "old_line": pair.before.line, "reason": item["reason"],
         "old_code": call_at(spec["before"], pair.before.line, pair.before.column),
         **pair.model_dump(mode="json", include={"status", "detail", "entry_ids", "run_ids"})}
        for pair, item in zip(result.pairs, spec["reasons"], strict=True)]}


def part_of(entry: Entry) -> str:
    if entry.verdict in UNCHANGED:
        return "same"
    if entry.verdict in FLAGGED:
        return "different"
    if entry.status != "documented_only":
        raise RegistryError(f"Entry {entry.id} has no place on the map: {entry.status}, {entry.verdict}.")
    return "documented"


def change_counts(catalog: Catalog, directory: Path, samples: list[str]) -> dict:
    parts = Counter(part_of(entry) for entry in catalog.entries)
    sizes = Counter(entry.symbol.split(".")[1] for entry in catalog.entries)
    names = {module: module if size >= MODULE_LIMIT else OTHER_MODULES for module, size in sizes.items()}
    squares = Counter((names[entry.symbol.split(".")[1]], part_of(entry)) for entry in catalog.entries)
    # The largest module first, equal ones by name, and the small ones together at the end.
    order = sorted(set(names.values()), key=lambda name: (name == OTHER_MODULES, -sizes[name], name))
    runs = {name for entry in catalog.entries for name in entry.run_ids}
    seeds = Counter(len(load_run(directory / "runs", name).seeds) for name in runs)
    entries = {entry.id: entry for entry in catalog.entries}
    if missing := set(samples) - set(entries):
        raise RegistryError(f"The catalog has no entry {', '.join(sorted(missing))}.")
    return {"entries": len(catalog.entries), "tested": parts["different"] + parts["same"], "runs": len(runs),
            **{part: parts[part] for part in ("different", "same", "documented")},
            "seeds": [{"seeds": number, "runs": count} for number, count in sorted(seeds.items())],
            "modules": [{"name": name, **{part: squares[name, part] for part in ("different", "same", "documented")}}
                        for name in order],
            "samples": [entries[name].model_dump(mode="json", include={"id", "symbol", "parameter", "verdict"})
                        for name in samples]}


def wrong_fixes(tables: list[dict], runs: dict[str, dict]) -> dict:
    rows = {row["system"]: row for item in tables if item["id"] == JUDGE_TABLE for row in item["rows"]}

    def share(system: str, metric: str) -> dict:
        cell = next(item for item in rows[system]["cells"] if item["metric"] == metric)
        return {name: cell[name] for name in ("numerator", "denominator")}
    last = WRONG_FIXES[-1][0]
    return {"cases": runs[rows[last]["run_id"]]["cases"], "decided": share(last, DECIDED), "rows": [
        {"system": system, "label": label, "run_id": rows[system]["run_id"], "accepted": share(system, ACCEPTED)}
        for system, label in WRONG_FIXES]}


def lab_sample(place: dict[str, Any], findings: list[dict]) -> dict:
    """One finding of the sample report, at the place of its old call or, without one, of its new call."""
    found = [item for item in findings if (side := item["before"] or item["after"])
             and (side["path"], side["line"]) == (place["file"], place["line"])]
    if len(found) != 1:
        raise RegistryError(f"The sample report has {len(found)} findings at {place['file']}:{place['line']}.")
    return {**place, "title": found[0]["title"], "status": found[0]["status"]}


def plain_trace(path: Path) -> dict | None:
    """The saved search. Its sentences are shown to visitors, so the code name of a verdict becomes words there."""
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    for verdict, words in WORDS.items():
        # Only the end of a sentence. The verdict field of a step keeps its code.
        text = text.replace(f": {verdict}.", f": {words}.")
    return json.loads(text)


def number_text(value: Any) -> str:
    return f"{value:,.6g}" if type(value) in (int, float) else str(value)


def side_text(side: dict[str, Any], name: str) -> str:
    """One number of one version as a reader sees it, or the error in its place."""
    if "values" not in side:
        return f"{side['error']['type']}: {side['error']['message']}" if "error" in side else f"no value ({side['problem']})"
    if name == "result":
        return "ran without an error"
    item = side["values"].get(name)
    if item is None:
        return "not there"
    if "value" in item:
        return number_text(item["value"])
    if "mean" in item:
        return f"mean {number_text(item['mean'])}, from {number_text(item['lowest'])} to {number_text(item['highest'])}"
    return "first values " + ", ".join(map(number_text, item.get("first", ())))


def agent_example(kind: str, path: Path) -> dict:
    found = json.loads(path.read_text(encoding="utf-8"))
    questions = json.loads((path.parent / "questions.json").read_text(encoding="utf-8"))["questions"]
    question = next(item for item in questions if item["id"] == found["question"]["id"])
    runs = []
    for item in found["comparisons"]:
        prior, target = item["1.3.2"], item["1.8.0"]
        # Beside an error there is no number to compare, so one line says what each version did.
        names = list(dict.fromkeys([*prior["values"], *target["values"]])) if "values" in prior and "values" in target else []
        runs.append({**{name: item[name] for name in ("id", "program", "inputs", "seeds", "agree")}, "rows": [
            {"name": name, "prior": side_text(prior, name), "target": side_text(target, name)}
            for name in names or ["result"]]})
    searches = [{"query": item["query"], "version": item["version"], "passages": len(item["passages"]), "quotes": [
        {"passage": one["id"], "text": text} for one in item["passages"] for text in one["quoted"]]}
        for item in found["searches"]]
    answer = found["answer"] or {}
    return {"kind": kind, "file": path.relative_to(ROOT).as_posix(), "question": question["id"],
            "code": question["code"], "data": question["data"], "searches": searches, "runs": runs,
            "verdict": answer.get("verdict"), "explanation": answer.get("explanation"),
            **{name: found[name] for name in ("supported", "right_answer", "right", "requests", "seconds")}}


def require_catalog(site: Site, catalog: Catalog) -> Site:
    """What the file alone cannot show: its entries, their runs and its counts are those of the catalog."""
    entries = {entry.id: entry for entry in catalog.entries}
    named = {site.headline.entry_id, *(item.id for item in site.changes.samples),
             *(name for item in (*site.examples, *site.start_check.calls) for name in item.entry_ids)}
    if missing := named - set(entries):
        raise RegistryError(f"The catalog has no entry {', '.join(sorted(missing))}.")
    for call in site.start_check.calls:
        if set(call.run_ids) - {name for entry in call.entry_ids for name in entries[entry].run_ids}:
            raise RegistryError(f"The call on line {call.line} cites a run that its entries do not have.")
    sizes = Counter(entry.symbol.split(".")[1] for entry in catalog.entries)
    shown = {item.name: item.different + item.same + item.documented for item in site.changes.modules}
    others = shown.pop(OTHER_MODULES, 0)
    if any(sizes[name] != size for name, size in shown.items()) or sum(shown.values()) + others != len(entries):
        raise RegistryError("The modules do not add up to the catalog.")
    return site


def build(published_path: Path = PUBLISHED, directory: Path = SOURCE, trace_path: Path = TRACE,
          examples_path: Path = EXAMPLES, public_path: Path = PUBLIC_CODE) -> Site:
    from devresolve.evidence import Evidence
    published, catalog, runs = read_published(published_path), load_catalog(directory), {}
    written = json.loads(examples_path.read_text(encoding="utf-8"))
    evidence = Evidence.load(catalog, directory)
    tables = [table(spec, published, runs) for spec in TABLES]
    first, cited = headline(catalog, directory, written["signature"])
    examples = [example(spec, catalog, evidence) for spec in written["examples"]]
    start = start_check(written["start_check"], catalog, evidence)
    findings = json.loads(LAB.read_text(encoding="utf-8"))["findings"]
    cited += [load_run(directory / "runs", name) for item in (*examples, *start["calls"]) for name in item["run_ids"]]
    comparisons = {run.id: {"question": run.comparison["name"], "verdict": run.verdict, "seeds": len(run.seeds),
                            "prior_inputs": run.prior_inputs, "target_inputs": run.target_inputs} for run in cited}
    content = {"site_version": 2, "prior": catalog.prior, "target": catalog.target, "catalog_digest": catalog.digest,
               "basis": BASIS, "headline": first, "examples": examples, "start_check": start,
               "changes": change_counts(catalog, directory, written["changes"]),
               "wrong_fixes": wrong_fixes(tables, runs),
               "lab_samples": [lab_sample(place, findings) for place in written["lab_samples"]],
               "tables": tables, "public_code": public_code(public_path, catalog), "trace": plain_trace(trace_path),
               "agent": [agent_example(kind, AGENT / name) for kind, name in AGENT_FILES if (AGENT / name).is_file()],
               "runs": runs, "comparisons": comparisons}
    try:
        return require_catalog(Site.model_validate_json(json.dumps(content)), catalog)
    except ValidationError as error:
        raise RegistryError(f"The website data is invalid: {problem(error)}") from None


def render(site: Site) -> bytes:
    return (json.dumps(site.model_dump(mode="json"), indent=1, ensure_ascii=True, sort_keys=True) + "\n").encode("ascii")


def write_site(path: Path = SITE, check: bool = False) -> dict:
    site = build()
    content = render(site)
    if not check:
        path.parent.mkdir(parents=True, exist_ok=True)
        replace_file(path, content)
    elif not path.is_file() or path.read_bytes().replace(b"\r\n", b"\n") != content:
        raise RegistryError(f"{path.name} is out of date. Run the site command.")
    return {"file": path.name, "bytes": len(content), "tables": len(site.tables), "runs": len(site.runs),
            "examples": {item.id: item.status for item in site.examples},
            "start_check": [call.status for call in site.start_check.calls], "changes": site.changes.entries,
            "public_projects": site.public_code.drawn, "trace": site.trace is not None,
            "agent": [item.kind for item in site.agent]}
