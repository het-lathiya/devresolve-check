"""devresolve check --before --after: exit codes, refusals and the four formats."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from devresolve import cli
from devresolve.catalog.loader import DATA
from devresolve.catalog.result import CheckResult
from devresolve.repair_report import PAIR_FORMATS, PAIR_NOTES
from devresolve.repairs import PairResult
from tests.test_cli import SECRET, CommandCase

FIXTURES = Path(__file__).resolve().parent / "fixtures"
# To accept a wanted change, write PAIR_FORMATS[name](sample()) to the golden file and read the difference.
GOLDEN = {"text": "report.txt", "json": "report.json", "markdown": "report.md", "sarif": "report.sarif"}
KMEANS = "from sklearn.cluster import KMeans\n"


def sample(**change) -> PairResult:
    data = json.loads((FIXTURES / "repairs" / "result.json").read_text(encoding="utf-8"))
    return PairResult.model_validate_json(json.dumps({**data, **change}))


class PairCommandCase(CommandCase):
    def setUp(self):
        super().setUp()
        self.before, self.after = self.folder / "before", self.folder / "after"
        self.before.mkdir(), self.after.mkdir()

    def pair(self, *arguments, before=None, after=None, prior="1.3.2", target="1.8.0", catalog=DATA):
        return self.command("check", "--before", before or self.before, "--after", after or self.after,
                            "--prior", prior, "--target", target, "--catalog", catalog, *arguments)

    def write(self, old: str, new: str):
        (self.before / "model.py").write_text(old, encoding="utf-8")
        (self.after / "model.py").write_text(new, encoding="utf-8")


class ExitCodeTests(PairCommandCase):
    def test_exit_codes(self):
        for new, expected in (("KMeans(15, n_init=10)", 0), ("KMeans(15, n_init='auto')", 1),
                              ("KMeans(15, n_init=runs)", 3), ("KMeans(15, n_init=10", 2)):
            with self.subTest(new=new):
                self.write(KMEANS + "KMeans(15)\n", KMEANS + new + "\n")
                code, out, err = self.pair()
                self.assertEqual((code, err), (expected, ""))
                self.assertTrue(out.startswith("DevResolve comparison\n"))

    def test_documentation_alone_does_not_pass(self):
        header = "from sklearn.manifold import TSNE\n"
        self.write(header + "TSNE(n_iter=500)\n", header + "TSNE(max_iter=500)\n")
        code, out, _ = self.pair()
        self.assertEqual(code, 3)
        self.assertIn("Documented, not verified: 1", out)
        self.assertIn("Preserved: 0", out)

    def test_help_documents_both_modes(self):
        code, out, _ = self.command("check", "--help")
        self.assertEqual(code, 0)
        pair_part = out.split("exit codes with --before and --after:")[1]
        for number in range(4):
            self.assertRegex(pair_part, rf"(?m)^  {number}  \w")

    def test_empty_folders(self):
        code, out, _ = self.pair()
        self.assertEqual(code, 3)
        self.assertIn("There is no Python file or notebook to read at this path.", out)


class RefusalTests(PairCommandCase):
    def test_one_way_to_name_the_code(self):
        versions = "--prior", "1.3.2", "--target", "1.8.0"
        for paths in ((), ("--before", self.before), ("--after", self.after), (self.root, "--before", self.before),
                      (self.root, "--before", self.before, "--after", self.after)):
            with self.subTest(count=len(paths)):
                self.refused(self.command("check", *paths, *versions),
                             "Give either a path, or both --before and --after.")

    def test_bad_paths_and_versions(self):
        self.refused(self.pair(before=self.folder / "missing"), "does not exist")
        self.refused(self.pair(after=self.folder / "missing"), "does not exist")
        self.refused(self.pair(target="1.8.1"), "Only the exact upgrade")
        self.refused(self.command("check", "--before", "", "--after", self.after),
                     "argument --before: must not be empty")
        self.write("", "")
        self.refused(self.pair(before=self.before / "model.py"), "two files or two folders")

    def test_output_stays_outside_both_copies(self):
        self.write(KMEANS + "KMeans(3)\n", KMEANS + "KMeans(3, n_init=10)\n")
        for folder in (self.before, self.after):
            self.refused(self.pair("--output", folder / "report.txt"), "outside the inspected project")
            self.assertEqual([path.name for path in folder.iterdir()], ["model.py"])
        output = self.folder / "report.txt"
        self.assertEqual(self.pair("--output", output), (0, "", ""))
        self.assertEqual(output.read_bytes().decode("utf-8"), self.pair()[1])

    def test_unexpected_failure_is_not_a_change(self):
        with patch.object(cli, "compare_paths", side_effect=RuntimeError(f"{self.folder} {SECRET}")):
            self.refused(self.pair(), "failed unexpectedly (RuntimeError)")


class FormatTests(PairCommandCase):
    def test_golden_files(self):
        for name, file in GOLDEN.items():
            with self.subTest(format=name):
                expected = (FIXTURES / "repairs" / file).read_text(encoding="utf-8")
                self.assertEqual(PAIR_FORMATS[name](sample()), expected)

    def test_same_formats_and_notes(self):
        self.assertEqual(list(PAIR_FORMATS), list(cli.FORMATS))
        for name, render in PAIR_FORMATS.items():
            for result in (sample(), sample(pairs=[], entries=[], unread=[])):
                with self.subTest(format=name):
                    for note in PAIR_NOTES:
                        self.assertIn(note, render(result))

    def test_no_source_text_or_local_path(self):
        code = (KMEANS + f"key = '{SECRET}'\nm = KMeans(3, init='{SECRET}'{{}})\n"
                "from sklearn.preprocessing import OneHotEncoder\n")
        self.write(code.format("") + "e = OneHotEncoder(sparse=False)\n",
                   code.format(f", n_init='{SECRET}'") + "e = OneHotEncoder(sparse_output=False)\n")
        (self.after / "broken.py").write_text(f"def {SECRET}(:\n", encoding="utf-8")
        for name in PAIR_FORMATS:
            with self.subTest(format=name):
                code, out, err = self.pair("--format", name)
                self.assertEqual((code, err), (3, ""))
                self.assertIn("model.py", out)
                self.assertIn("broken.py", out)
                self.private(out)

    def test_hostile_text(self):
        data = sample().model_dump(mode="json")
        hostile = "a|b `c` <script>x</script> [l](http://e.invalid) **b**\n# h \x1b[31m\u202e&"
        data["pairs"][1]["after"]["path"] = data["pairs"][1]["detail"] = hostile
        data["pairs"][3]["detail"] = data["unread"][0]["item"]["path"] = data["entries"][0]["new_behaviour"] = hostile
        result = PairResult.model_validate_json(json.dumps(data))
        for name, render in PAIR_FORMATS.items():
            with self.subTest(format=name):
                self.assertTrue(all(char.isprintable() or char == "\n" for char in render(result)))
        report = PAIR_FORMATS["markdown"](result)
        self.assertNotIn("<script", report)
        self.assertNotRegex(report, r"(?<!\\)[`\[\]]|http:|a\|b|(?m:^# h)")

    def test_sarif_structure(self):
        log = json.loads(PAIR_FORMATS["sarif"](sample()))
        run, = log["runs"]
        self.assertEqual((log["version"], run["columnKind"]), ("2.1.0", "unicodeCodePoints"))
        rules, found = [item["id"] for item in run["tool"]["driver"]["rules"]], run["results"]
        changed = [pair for pair in sample().pairs if pair.status == "changed"]
        self.assertEqual([item["ruleId"] for item in found], [pair.entry_ids[0] for pair in changed])
        for item in found:
            self.assertEqual(rules[item["ruleIndex"]], item["ruleId"])
        invocation, = run["invocations"]
        self.assertEqual((invocation["exitCode"], invocation["executionSuccessful"]), (1, True))
        described = [item["id"] for item in run["tool"]["driver"]["notifications"]]
        notes = invocation["toolExecutionNotifications"]
        self.assertEqual(len(notes), 4)
        for item in notes:
            self.assertEqual(described[item["descriptor"]["index"]], item["descriptor"]["id"])
        self.assertEqual({item["descriptor"]["id"] for item in notes}, {"documented", "dynamic_value", "notebook_cell"})
        self.assertEqual(run["properties"]["pairs"], {"preserved": 1, "changed": 1, "documented": 1, "undecided": 1})

    def test_repeated_changes_have_their_own_fingerprint(self):
        data = sample().model_dump(mode="json")
        pair = data["pairs"][1]
        data["pairs"] += [{**pair, "id": f"{number:024x}"} for number in (1, 2)]
        run, = json.loads(PAIR_FORMATS["sarif"](PairResult.model_validate_json(json.dumps(data))))["runs"]
        marks = [item["partialFingerprints"]["devresolvePair/v1"] for item in run["results"]]
        self.assertEqual(len(set(marks)), len(marks))


class SingleModeTests(unittest.TestCase):
    """The report of one project keeps its version, and an older saved one is still read."""

    def test_stored_single_reports_still_validate(self):
        stored = json.loads((FIXTURES / "cli" / "result.json").read_text(encoding="utf-8"))
        report = json.loads((FIXTURES / "cli" / "report.json").read_text(encoding="utf-8"))
        for data in (stored, report["result"]):
            self.assertEqual(data["result_version"], 1)
            result = CheckResult.model_validate_json(json.dumps(data))
            self.assertEqual(result.model_dump(mode="json"), data)
        self.assertEqual(cli.render_json(result), (FIXTURES / "cli" / "report.json").read_text(encoding="utf-8"))

    def test_the_two_results_cannot_be_mixed_up(self):
        stored = json.loads((FIXTURES / "cli" / "result.json").read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            PairResult.model_validate_json(json.dumps(stored))
        with self.assertRaises(ValueError):
            CheckResult.model_validate_json(sample().model_dump_json())


if __name__ == "__main__":
    unittest.main()
