"""The scored systems read only what they claim to read, and the tracked results match the code."""

import contextlib
import io
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from devresolve.catalog.loader import load_catalog
from devresolve.catalog.schema import LOCAL_PATH
from evals.benchmark import __main__ as command
from evals.benchmark import systems
from evals.benchmark.results import RESULTS, render
from evals.benchmark.schema import Snippet, SystemInput, load_cases
from evals.benchmark.scoring import report
from evals.benchmark.systems import SYSTEMS, Answer, checker, checker_with_comparison, combine

EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "catalog"
METRICS = "from sklearn.metrics import mean_squared_error, root_mean_squared_error"
MSE, RMSE = "mean_squared_error(y_true, y_pred)", "root_mean_squared_error(y_true, y_pred)"
ROOT = "mean_squared_error(y_true, y_pred, squared=False)"
# The public copy of this project does not hold the service that this system asks.
SERVICE = "checker-with-comparison"
WITH_SERVICE = unittest.skipUnless(SERVICE in SYSTEMS, f"{SERVICE} needs the private service")


def view(old: str, new: str | None = None, setup: str = METRICS) -> SystemInput:
    return SystemInput(old=Snippet(setup=setup, call=old), new=Snippet(setup=setup, call=new or old),
                       prior="1.3.2", target="1.8.0", intent="Keep the result.")


class ExampleCatalogTests(unittest.TestCase):
    """Uses the small example catalog, so these rules do not depend on the real one."""

    def setUp(self):
        example = load_catalog(EXAMPLE)
        patcher = mock.patch.object(systems, "catalog", lambda: example)
        patcher.start()
        self.addCleanup(patcher.stop)


class CheckerTests(ExampleCatalogTests):
    def test_each_rule(self):
        for call, setup, decision, reason in (
                (ROOT, METRICS, "flag", "finding: example-mse-squared-false"),
                ("mean_squared_error(y_true, y_pred, **options)", METRICS, "undecided", "not analysed: dynamic_arguments"),
                (MSE, METRICS, "accept", "no known change applies to the current call"),
                ("max_error(y_true, y_pred)", "from sklearn.metrics import max_error", "undecided",
                 "a scikit-learn call is outside the catalog"),
                ("max(1, 2)", "", "undecided", "no scikit-learn call was recognised")):
            with self.subTest(call=call):
                self.assertEqual(checker(view(call, setup=setup)), Answer(decision, reason))

    def test_a_finding_outweighs_an_undecided_call(self):
        both = f"[{ROOT}, mean_squared_error(y_true, y_pred, **options)]"
        self.assertEqual(checker(view(both)).decision, "flag")

    def test_a_covered_call_next_to_an_uncovered_one_is_not_accepted(self):
        both = view(f"[{MSE}, max_error(y_true, y_pred)]", setup=METRICS + ", max_error")
        self.assertEqual(checker(both).decision, "undecided")

    def test_a_failed_scan_is_undecided(self):
        with mock.patch.object(systems, "write", lambda folder, snippet: folder / "missing"):
            self.assertEqual(checker(view(MSE)).decision, "undecided")

    def test_the_old_call_is_not_read(self):
        # The loss of squared=False is invisible in the new code. This miss is published, not hidden.
        self.assertEqual(checker(view(ROOT, MSE)), checker(view(MSE)))
        self.assertEqual(checker(view(ROOT, MSE)).decision, "accept")

    def test_scanned_text_is_never_run(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / "ran"
            setup = f"{METRICS}\nopen({str(marker)!r}, 'w').close()"
            for name in {"checker", SERVICE} & set(SYSTEMS):
                SYSTEMS[name](view(ROOT, MSE, setup=setup))
            self.assertFalse(marker.exists())


@WITH_SERVICE
class ComparisonTests(ExampleCatalogTests):
    def test_edits(self):
        cluster = "from sklearn.cluster import KMeans"
        for old, new, setup, decision, reason in (
                (ROOT, MSE, METRICS, "flag", "comparison: behavior_change"),
                ("mean_squared_error(y_true, y_pred, squared=True)", MSE, METRICS, "accept", "comparison: preserved"),
                # The checker alone accepts this one. Nothing looked at the edit, so it stays undecided.
                ("KMeans(n_clusters=3)", "KMeans(n_clusters=3, n_init=10)", cluster, "undecided",
                 "comparison: the call is not covered"),
                (ROOT, "mean_squared_error(y_true, y_pred, **options)", METRICS, "undecided",
                 "not analysed: dynamic_arguments")):
            with self.subTest(new=new):
                self.assertEqual(checker_with_comparison(view(old, new, setup)), Answer(decision, reason))

    def test_without_an_edit_the_check_stands_alone(self):
        for call in (ROOT, MSE, "mean_squared_error(y_true, y_pred, **options)"):
            with self.subTest(call=call):
                self.assertEqual(checker_with_comparison(view(call)).decision, checker(view(call)).decision)
        fixed = view("KMeans(n_clusters=3, n_init=5)", setup="from sklearn.cluster import KMeans")
        self.assertEqual(checker_with_comparison(fixed).decision, "accept")


class CombinationTests(unittest.TestCase):
    def test_combination_table(self):
        accept, flag, undecided = (Answer(name, name) for name in ("accept", "flag", "undecided"))
        table = {  # check, comparison: result with an edit, result without an edit
            (accept, accept): (accept, accept), (accept, flag): (flag, flag), (accept, undecided): (undecided, accept),
            (flag, accept): (flag, flag), (flag, flag): (flag, flag), (flag, undecided): (flag, flag),
            (undecided, accept): (undecided, undecided), (undecided, flag): (flag, flag),
            (undecided, undecided): (undecided, undecided)}
        for (check, comparison), expected in table.items():
            with self.subTest(check=check.decision, comparison=comparison.decision):
                self.assertEqual(tuple(combine(edited, check, comparison) for edited in (True, False)), expected)


class MissingServiceTests(unittest.TestCase):
    """The public copy has no service. Here its module is hidden, so the same state is tested everywhere."""

    CODE = ("import sys; sys.modules['devresolve.compatibility'] = None\n"
            "from evals.benchmark.__main__ import main\n"
            "from evals.benchmark.systems import SYSTEMS\n"
            "print(*SYSTEMS, flush=True)\n"
            "sys.exit(main(sys.argv[1:]))")

    def run_without(self, *arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-c", self.CODE, *arguments], capture_output=True, text=True, timeout=120)

    def test_the_other_systems_still_run_in_their_order(self):
        done = self.run_without("--system", "always-flag")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.splitlines()[0].split(), [name for name in SYSTEMS if name != SERVICE])

    def test_the_page_is_not_replaced_by_a_smaller_one(self):
        before = RESULTS.read_bytes()
        done = self.run_without("--write-results")
        self.assertEqual(done.returncode, 2)
        self.assertIn(f"error: The page also holds {SERVICE}", done.stderr)
        self.assertEqual(RESULTS.read_bytes(), before)


def cells(page: str) -> dict[tuple[str, str, str], str]:
    """Every value of the page by its heading, its row and its column."""
    found, title, header = {}, "", []
    for line in page.splitlines():
        row = [cell.strip() for cell in line.strip("|").split("|")] if line.startswith("|") else []
        title = line if line.startswith("#") else title
        if not row or set(row) == {"---"}:
            header = header if row else []
        elif not header:
            header = row
        else:
            found |= {(title, row[0], name): value for name, value in zip(header[1:], row[1:], strict=True)}
    return found


class ResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.content = load_cases()
        cls.reports = {name: report(cls.content, name, system) for name, system in SYSTEMS.items()}
        cls.page = render(cls.content, cls.reports)

    def test_tracked_page_holds_the_values_of_every_system(self):
        saved, missing = cells(RESULTS.read_text(encoding="utf-8")), {SERVICE} - set(SYSTEMS)
        # The name of a system is a column of the comparing tables, and it is in the heading of its own tables.
        wanted = {key: value for key, value in saved.items()
                  if not any(key[2] == name or re.search(rf": {name}$|^### {name}:", key[0]) for name in missing)}
        self.assertGreater(len(wanted), 100)
        self.assertEqual(cells(self.page), wanted)

    @WITH_SERVICE
    def test_tracked_page_matches_the_command(self):
        self.assertEqual(RESULTS.read_text(encoding="utf-8"), self.page,
                         "Run python -m evals.benchmark --write-results and review the difference.")

    def test_page_is_complete(self):
        self.assertIn(self.content.digest, self.page)
        self.assertIn(systems.catalog().digest, self.page)
        self.assertIn("not evidence of general accuracy", self.page)
        self.assertIsNone(LOCAL_PATH.search(self.page))
        for name in {"checker", SERVICE, "catalog-comparison"} & set(SYSTEMS):
            section = self.page.split(f"### {name}: ")[1].split("###")[0]
            for miss in self.reports[name]["misses"]:
                self.assertIn(f"| {miss['id']} |", section)
                self.assertTrue(miss["reason"])

    def test_no_system_error(self):
        self.assertEqual({name: item["errors"] for name, item in self.reports.items()}, dict.fromkeys(self.reports, 0))

    @WITH_SERVICE
    def test_command_writes_the_same_page_again(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder) / "results.md"
            with mock.patch.object(command, "RESULTS", path):
                self.assertEqual(command.main(["--write-results"]), 0)
            self.assertEqual(path.read_bytes(), self.page.encode("utf-8"))

    def test_other_cases_cannot_become_the_tracked_results(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
            command.main(["--write-results", "--cases", "other.json"])
        self.assertEqual(stopped.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
