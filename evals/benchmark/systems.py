"""Systems that can be scored. A system sees one label-free input and returns one decision."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Literal, NamedTuple

from devresolve.catalog.loader import load_catalog
from devresolve.catalog.result import CheckResult
from devresolve.catalog.schema import Catalog
from devresolve.checker import check_path
from devresolve.evidence import Evidence
from devresolve.repairs import PairResult, compare_paths

from .schema import Snippet, SystemInput

if TYPE_CHECKING:
    from devresolve.comparison import Comparison
    from devresolve.compatibility import CompatibilityReviewer

# accept: the new call does on 1.8.0 what the old call did on 1.3.2.
# flag: it does not. undecided: the text does not settle it.
Decision = Literal["accept", "flag", "undecided"]
FILE = "case.py"


class Answer(NamedTuple):
    """A decision with the reason that the results file publishes next to a miss."""

    decision: Decision
    reason: str


System = Callable[[SystemInput], Decision | Answer]


def always_accept(_: SystemInput) -> Decision:
    return "accept"


def always_flag(_: SystemInput) -> Decision:
    return "flag"


@lru_cache(maxsize=1)
def catalog() -> Catalog:
    return load_catalog()


@lru_cache(maxsize=1)
def reviewer() -> CompatibilityReviewer:
    from devresolve.compatibility import reviewer_with_own_index
    return reviewer_with_own_index()


def write(folder: Path, snippet: Snippet) -> Path:
    folder.mkdir()
    (folder / FILE).write_text(snippet.source, encoding="utf-8", newline="\n")
    return folder


def judge_check(result: CheckResult) -> Answer:
    if result.findings:
        return Answer("flag", "finding: " + ", ".join(sorted({item.entry_id for item in result.findings})))
    if result.status == "failed" or result.not_analysed:
        reasons = sorted({item.reason for item in result.not_analysed})
        return Answer("undecided", "not analysed: " + (", ".join(reasons) or "failed scan"))
    # The catalog says nothing about such a call. Silence is not evidence that nothing changed.
    if result.coverage.calls_outside_catalog:
        return Answer("undecided", "a scikit-learn call is outside the catalog")
    if not result.coverage.calls_checked:
        return Answer("undecided", "no scikit-learn call was recognised")
    return Answer("accept", "no known change applies to the current call")


def judge_comparison(result: Comparison) -> Answer:
    statuses = sorted({item.status for item in result.findings})
    if {"behavior_change", "migration_required"} & set(statuses):
        return Answer("flag", "comparison: " + ", ".join(statuses))
    if result.status == "complete" and statuses == ["preserved"]:
        return Answer("accept", "comparison: preserved")
    return Answer("undecided", "comparison: " + (", ".join(statuses) or "the call is not covered"))


def combine(edited: bool, check: Answer, comparison: Answer) -> Answer:
    for answer in (check, comparison):
        if answer.decision == "flag":
            return answer
    # Without an edit there is nothing to compare, so the check of the current code stands alone.
    if check.decision == "undecided" or not edited:
        return check
    # The check says nothing about the edit. Only a finished comparison can support accepting it.
    return comparison


def checker(view: SystemInput) -> Answer:
    """`devresolve check` on the code as it is now. The old call is gone, so it is not read."""
    with tempfile.TemporaryDirectory() as folder:
        return judge_check(check_path(write(Path(folder) / "new", view.new), catalog(), view.prior, view.target))


def checker_with_comparison(view: SystemInput) -> Answer:
    """The same check, and the older comparison with the code before the edit. It needs the private service."""
    from devresolve.comparison import compare
    with tempfile.TemporaryDirectory() as folder:
        old, new = write(Path(folder) / "old", view.old), write(Path(folder) / "new", view.new)
        check = judge_check(check_path(new, catalog(), view.prior, view.target))
        comparison = judge_comparison(compare(old, new, view.prior, view.target, reviewer()))
    return combine(view.old != view.new, check, comparison)


@lru_cache(maxsize=1)
def evidence() -> Evidence:
    return Evidence.load(catalog())


def judge_pairs(result: PairResult) -> Answer:
    """Only a proved pair, or an unedited call without a known change, supports accepting the edit."""
    changed = [pair for pair in result.pairs if pair.status == "changed"]
    if changed:
        return Answer("flag", "changed: " + ", ".join(sorted({name for pair in changed for name in pair.entry_ids})))
    if result.status == "failed" or result.unread:
        reasons = sorted({item.item.reason for item in result.unread})
        return Answer("undecided", "not analysed: " + (", ".join(reasons) or "failed scan"))
    still_open = sorted({pair.reason or "documented, not verified" for pair in result.pairs if pair.status != "preserved"})
    if still_open:
        return Answer("undecided", "comparison: " + ", ".join(still_open))
    if result.coverage.calls_outside_catalog:
        return Answer("undecided", "a scikit-learn call is outside the catalog")
    if result.coverage.other_edits:
        return Answer("undecided", "comparison: code outside the calls was edited")
    if result.other_files:
        return Answer("undecided", "comparison: a file beside the code differs")
    if result.pairs:
        return Answer("accept", "comparison: preserved")
    if result.coverage.unedited_without_known_change:
        return Answer("accept", "no known change applies to the unedited call")
    return Answer("undecided", "no scikit-learn call was recognised")


def catalog_comparison(view: SystemInput) -> Answer:
    """`devresolve check --before --after` on both snippets, with the whole catalog and its saved runs."""
    with tempfile.TemporaryDirectory() as folder:
        old, new = write(Path(folder) / "old", view.old), write(Path(folder) / "new", view.new)
        return judge_pairs(compare_paths(old, new, catalog(), view.prior, view.target, evidence=evidence()))


# In the order of the results page. A copy without the private service cannot run the system that needs it.
PUBLISHED: dict[str, System] = {
    "always-accept": always_accept,
    "always-flag": always_flag,
    "checker": checker,
    "checker-with-comparison": checker_with_comparison,
    "catalog-comparison": catalog_comparison,
}
SYSTEMS: dict[str, System] = {
    name: system for name, system in PUBLISHED.items()
    if system is not checker_with_comparison or find_spec("devresolve.compatibility")}
