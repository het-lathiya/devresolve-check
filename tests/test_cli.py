"""The devresolve command: exit codes, refusals, formats and what it must never print."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from devresolve import cli
from devresolve.catalog.loader import DATA
from devresolve.catalog.result import CheckResult
from devresolve.sarif import NOTES, REASONS

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CATALOG = FIXTURES / "catalog"
# To accept a wanted change, write cli.FORMATS[name](sample()) to the golden file and read the difference.
GOLDEN = {"text": "report.txt", "json": "report.json", "markdown": "report.md", "sarif": "report.sarif"}
SECRET = "sk-planted0secret"
EMPTY = dict(findings=[], not_analysed=[], status="complete")


def sample(**change) -> CheckResult:
    data = json.loads((FIXTURES / "cli" / "result.json").read_text(encoding="utf-8"))
    return CheckResult.model_validate_json(json.dumps({**data, **change}))


class CommandCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.root = self.folder / "project"
        self.root.mkdir()

    def command(self, *arguments) -> tuple[int, str, str]:
        out, err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", newline="\r\n"), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = cli.main([str(argument) for argument in arguments])
            except SystemExit as stop:
                code = stop.code
        out.flush()
        return code, out.buffer.getvalue().decode("utf-8"), err.getvalue()

    def check(self, *arguments, root=None, prior="1.3.2", target="1.8.0", catalog=CATALOG):
        return self.command("check", root or self.root, "--prior", prior, "--target", target,
                            "--catalog", catalog, *arguments)

    def check_result(self, result: CheckResult, *arguments):
        with patch.object(cli, "check_path", return_value=result):
            return self.check(*arguments)

    def refused(self, answer: tuple[int, str, str], message: str):
        code, out, err = answer
        self.assertEqual((code, out), (2, ""))
        self.assertIn(message, err)
        self.assertNotIn("Traceback", err)
        self.private(err)

    def private(self, output: str):
        for value in (str(self.folder), self.folder.as_posix(), self.folder.name, str(FIXTURES), SECRET):
            self.assertNotIn(value.casefold(), output.casefold())
            self.assertNotIn(json.dumps(value)[1:-1].casefold(), output.casefold())


class ExitCodeTests(CommandCase):
    def test_nothing_found(self):
        code, out, err = self.check_result(sample(**EMPTY))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("No listed change was found.", out)

    def test_excluded_folders_are_not_hidden(self):
        coverage = sample().coverage.model_dump()
        for name in ("text", "markdown"):
            for count, stated in ((0, False), (2, True)):
                with self.subTest(format=name, count=count):
                    result = sample(**EMPTY, coverage={**coverage, "folders_excluded": count})
                    code, out, _ = self.check_result(result, "--format", name)
                    self.assertEqual(code, 0)
                    self.assertNotIn("Nothing was left out", out)
                    self.assertIn("No undecided call or unread file to report.", out)
                    self.assertEqual("Excluded folders were not read" in out, stated)
                    self.assertRegex(out, rf"Folders excluded \\?\(environments, caches, version control\\?\)\W+{count}\b")

    def test_findings(self):
        self.assertEqual(self.check_result(sample())[0], 1)
        self.assertEqual(self.check_result(sample(status="complete", not_analysed=[]))[0], 1)

    def test_failed_check_still_reports_why(self):
        code, out, _ = self.check_result(sample(status="failed", findings=[]))
        self.assertEqual(code, 2)
        self.assertIn(REASONS["unreadable_file"], out)

    def test_only_unanalysed_items(self):
        self.assertEqual(self.check_result(sample(findings=[]))[0], 3)

    def test_help_documents_every_code(self):
        for arguments in (("--help",), ("check", "--help")):
            code, out, _ = self.command(*arguments)
            self.assertEqual(code, 0)
            for number in range(4):
                self.assertRegex(out, rf"(?m)^  {number}  \w")
            self.assertIn("does not mean that a project is safe", out)
            self.assertIn("no Python file or notebook", out.split("\n  3  ")[1])
            self.assertIn("never read", out.split("\n  0  ")[1].split("\n  1  ")[0])


class RefusalTests(CommandCase):
    def test_unsupported_versions_are_never_mapped(self):
        with patch.object(cli, "check_path") as checker:
            for prior, target in (("1.3.1", "1.8.0"), ("1.3", "1.8"), ("1.3.2", "1.8.1"), ("1.8.0", "1.3.2"),
                                  ("1.3.2", "1.3.2"), ("", ""), ("latest", "1.8.0"), ("1.3.2 ", "1.8.0")):
                with self.subTest(prior=prior, target=target):
                    self.refused(self.check(prior=prior, target=target), "Only the exact upgrade")
            checker.assert_not_called()

    def test_versions_are_required(self):
        self.refused(self.command("check", self.root), "--prior, --target")
        self.refused(self.command("check", self.root, "--prior", "1.3.2"), "--target")

    def test_wrong_use_does_not_repeat_the_input(self):
        private = str(self.folder / "x")
        for arguments, message in (((), "command"), ((private,), "invalid choice"),
                                   (("check", self.root, private, "--prior", "1.3.2", "--target", "1.8.0"),
                                    "unrecognized arguments"),
                                   (("check", self.root, "--prior", "1.3.2", "--target", "1.8.0", "--format", private),
                                    "argument --format: invalid choice")):
            with self.subTest(message=message):
                self.refused(self.command(*arguments), message)

    def test_missing_path(self):
        self.refused(self.check(root=self.folder / "missing"), "does not exist")

    def test_empty_path_is_not_the_current_folder(self):
        with patch.object(cli, "check_path", return_value=sample()) as checker:
            for empty in ("", " "):
                with self.subTest(empty=empty):
                    self.refused(self.command("check", empty, "--prior", "1.3.2", "--target", "1.8.0"),
                                 "argument path: must not be empty")
                    self.refused(self.check("--output", empty), "argument --output: must not be empty")
                    self.refused(self.check(catalog=empty), "argument --catalog: must not be empty")
            checker.assert_not_called()

    def test_broken_catalog(self):
        self.refused(self.check(catalog=self.folder), "changes.json is missing")
        (self.folder / "changes.json").write_text("{", encoding="utf-8")
        self.refused(self.check(catalog=self.folder), "could not be read")

    def test_unexpected_failure_is_not_a_finding(self):
        with patch.object(cli, "check_path", side_effect=RuntimeError(f"{self.folder} {SECRET}")):
            self.refused(self.check(), "failed unexpectedly (RuntimeError)")

    def test_interruption(self):
        with patch.object(cli, "check_path", side_effect=KeyboardInterrupt):
            self.refused(self.check(), "was stopped")


class OutputFileTests(CommandCase):
    def test_same_bytes_as_printed(self):
        for name in cli.FORMATS:
            with self.subTest(format=name):
                output = self.folder / f"report.{name}"
                code, out, err = self.check_result(sample(), "--format", name, "--output", output)
                self.assertEqual((code, out, err), (1, "", ""))
                saved = output.read_bytes()
                self.assertEqual(saved.decode("utf-8"), self.check_result(sample(), "--format", name)[1])
                self.assertNotIn(b"\r", saved)

    def test_replaces_an_earlier_report(self):
        output = self.folder / "report.txt"
        output.write_text("old", encoding="utf-8")
        self.check_result(sample(), "--output", output)
        self.assertTrue(output.read_text(encoding="utf-8").startswith("DevResolve check"))
        self.assertEqual({path.name for path in self.folder.iterdir()}, {"project", "report.txt"})

    def test_failed_write_keeps_the_earlier_report(self):
        output = self.folder / "report.txt"
        output.write_text("old", encoding="utf-8")
        with patch.object(Path, "replace", side_effect=PermissionError(str(output))):
            self.refused(self.check_result(sample(), "--output", output), "could not be written")
        self.assertEqual(output.read_text(encoding="utf-8"), "old")
        self.assertEqual({path.name for path in self.folder.iterdir()}, {"project", "report.txt"})

    def test_refuses_the_inspected_project(self):
        source = self.root / "model.py"
        source.write_text("value = 1\n", encoding="utf-8")
        for output in (source, self.root / "report.txt", self.root / ".." / "project" / "report.txt", self.root):
            with self.subTest(output=output.name):
                self.refused(self.check_result(sample(), "--output", output), "outside the inspected project")
        self.refused(self.check("--output", source, root=source), "outside the inspected project")
        self.assertEqual([path.name for path in self.root.iterdir()], ["model.py"])
        self.assertEqual(source.read_text(encoding="utf-8"), "value = 1\n")

    def test_refuses_a_missing_folder_and_a_folder_as_file(self):
        self.refused(self.check_result(sample(), "--output", self.folder / "none" / "report.txt"), "does not exist")
        (self.folder / "reports").mkdir()
        self.refused(self.check_result(sample(), "--output", self.folder / "reports"), "regular file")

    @unittest.skipUnless(os.name == "nt", "Only Windows gives these file names another meaning")
    def test_refuses_names_that_windows_reads_differently(self):
        (self.folder / "x.txt").write_text("old", encoding="utf-8")
        before = {path.name for path in self.folder.iterdir()}
        for name in ("x.txt:ads", "new.txt:ads", "x.txt::$DATA", "NUL", "nul.txt", "CON", "x.txt.", "x.txt ", "a?b", "a|b"):
            with self.subTest(name=name):
                self.refused(self.check_result(sample(), "--output", self.folder / name), "The output")
                self.assertEqual({path.name for path in self.folder.iterdir()}, before)
        self.assertEqual((self.folder / "x.txt").read_text(encoding="utf-8"), "old")

    def test_refuses_a_link(self):
        target, link = self.folder / "target.txt", self.folder / "link.txt"
        target.write_text("old", encoding="utf-8")
        try:
            link.symlink_to(target)
        except OSError:
            # Windows needs a special right for links. The refusal itself is still checked.
            with patch.object(Path, "is_symlink", return_value=True):
                self.refused(self.check_result(sample(), "--output", target), "must not be a link")
        else:
            self.refused(self.check_result(sample(), "--output", link), "must not be a link")
        self.assertEqual(target.read_text(encoding="utf-8"), "old")


class FormatTests(CommandCase):
    def test_golden_files(self):
        for name, file in GOLDEN.items():
            with self.subTest(format=name):
                # Reading as text accepts a checkout with CRLF. The bytes of a report are checked above.
                expected = (FIXTURES / "cli" / file).read_text(encoding="utf-8")
                self.assertEqual(cli.FORMATS[name](sample()), expected)

    def test_every_format_states_the_limits(self):
        for name in cli.FORMATS:
            for result in (sample(), sample(**EMPTY)):
                with self.subTest(format=name):
                    report = cli.FORMATS[name](result)
                    for note in NOTES:
                        self.assertIn(note, report)

    def test_json_contains_the_unchanged_result(self):
        report = json.loads(cli.render_json(sample()))
        self.assertEqual(CheckResult.model_validate_json(json.dumps(report["result"])), sample())
        self.assertEqual(report["exit_code"], 1)
        self.assertEqual(set(report["reasons"]), {item.reason for item in sample().not_analysed})

    def test_hostile_text(self):
        data = sample().model_dump(mode="json")
        finding, item = data["findings"][0], data["not_analysed"][0]
        hostile = "a|b `c` <script>x</script> [l](http://e.invalid) **b**\n# h \x1b[31m\u202e&"
        finding.update(path=hostile, new_behaviour=hostile, action=hostile)
        item.update(path=hostile, detail=hostile)
        result = CheckResult.model_validate_json(json.dumps(data))
        for name in cli.FORMATS:
            with self.subTest(format=name):
                report = cli.FORMATS[name](result)
                self.assertTrue(all(char.isprintable() or char == "\n" for char in report))
        report = cli.render_markdown(result)
        self.assertNotIn("<script", report)
        self.assertNotRegex(report, r"(?<!\\)[`\[\]]|http:")
        self.assertNotRegex(report, r"a\|b")
        self.assertNotRegex(report, r"(?m)^# h")


    def test_repeated_finding_points_to_its_first_explanation(self):
        first, other = sample().model_dump(mode="json")["findings"]
        again = {**first, "id": "f" * 24, "line": 30}
        result = sample(findings=[first, other, again])
        for name in ("text", "markdown"):
            with self.subTest(format=name):
                report = cli.FORMATS[name](result)
                self.assertEqual(report.count("same as finding 1"), 1)
                self.assertEqual(report.count(first["new_behaviour"]), 1)
                self.assertIn("line 30", report)
        for name in ("json", "sarif"):
            with self.subTest(format=name):
                self.assertGreaterEqual(cli.FORMATS[name](result).count(first["new_behaviour"]), 2)

    def test_entries_without_a_condition(self):
        base = {**sample().model_dump(mode="json")["findings"][0], "parameter": None, "condition": "any call"}
        for change, wording, condition in (
                (dict(kind="removed"), "removed, its import or use breaks", "every import or use of this name"),
                (dict(kind="deprecated", verdict="warns"), "deprecated, its import or use gives a warning",
                 "every import or use of this name"),
                (dict(kind="behaviour", verdict="behaviour_change"), "behaviour changed",
                 "every call, whatever its arguments")):
            result = sample(findings=[{**base, **change}])
            for name in ("text", "markdown", "sarif"):
                with self.subTest(format=name, kind=change["kind"]):
                    report = cli.FORMATS[name](result)
                    self.assertIn(wording, report)
                    self.assertIn(condition, report)
                    self.assertNotIn("changed, the", report)


class RealCheckTests(CommandCase):
    """The checker itself runs here, with the example entries or the product catalog."""

    def test_product_catalog(self):
        # Texts of entries can improve, so only places, symbols and parameters are compared.
        (self.root / "model.py").write_text(
            "from sklearn.covariance import EllipticEnvelope\n"
            "from sklearn.manifold import MDS\n"
            "from sklearn.metrics import mean_squared_error\n"
            "EllipticEnvelope()\n"
            "MDS(metric=False)\n"
            "mean_squared_error([1], [2], squared=False)\n"
            "mean_squared_error([1], [2])\n", encoding="utf-8")
        code, out, err = self.check("--format", "json", catalog=DATA)
        self.assertEqual((code, err), (1, ""))
        findings = json.loads(out)["result"]["findings"]
        self.assertEqual({(item["line"], item["symbol"].rsplit(".", 1)[1], item["parameter"]) for item in findings},
                         {(4, "EllipticEnvelope", None), (5, "MDS", "metric"), (5, "MDS", "normalized_stress"),
                          (5, "MDS", "n_init"), (5, "MDS", "init"), (6, "mean_squared_error", "squared")})
        for name in ("text", "markdown", "sarif"):
            with self.subTest(format=name):
                report = self.check("--format", name, catalog=DATA)[1]
                for item in findings:
                    self.assertIn(item["entry_id"], report)
                self.private(report)

    def test_no_source_text_or_local_path_in_any_format(self):
        (self.root / "model.py").write_text(
            "from sklearn.cluster import KMeans\n"
            "from sklearn.metrics import mean_squared_error\n"
            f"password = '{SECRET}'\n"
            "score = mean_squared_error([1], [2], squared=False)\n"
            f"other = mean_squared_error([1], [2], squared='{SECRET}')\n"
            f"groups = KMeans(3, init='{SECRET}')  # {SECRET}\n", encoding="utf-8")
        (self.root / "broken.py").write_text(f"def {SECRET}(:\n", encoding="utf-8")
        for name in cli.FORMATS:
            with self.subTest(format=name):
                code, out, err = self.check("--format", name)
                self.assertEqual((code, err), (1, ""))
                self.assertIn("model.py", out)
                self.assertIn("broken.py", out)
                self.assertIn("example-mse-squared-false", out)
                self.assertIn("example-kmeans-n-init-default", out)
                self.private(out)
                user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
                if len(user) > 3:
                    self.assertIsNone(re.search(rf"\b{re.escape(user)}\b", out, re.IGNORECASE))

    def test_exit_codes_without_a_finding(self):
        source = self.root / "model.py"
        source.write_text("from sklearn.metrics import mean_squared_error\nmean_squared_error([1], [2])\n",
                          encoding="utf-8")
        self.assertEqual(self.check()[0], 0)
        source.write_text("from sklearn.metrics import mean_squared_error\n"
                          "def score(options):\n    return mean_squared_error([1], [2], **options)\n", encoding="utf-8")
        self.assertEqual(self.check()[0], 3)


if __name__ == "__main__":
    unittest.main()
