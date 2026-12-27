"""Code that only runs on older versions, and a finding on a call that another argument already breaks."""

import json
from pathlib import Path
import tempfile
import unittest

from devresolve import cli
from devresolve.catalog.loader import SOURCE, load_catalog
from devresolve.catalog.result import CheckResult
from devresolve.checker import check_path
from devresolve.repairs import compare_paths

CATALOG = load_catalog()
OLDER = "older_version_only"
BLOCKED = "This applies once the call works again."
PARSED = "import sklearn\nfrom packaging.version import parse\nfrom sklearn.cluster import KMeans\n"
OLD = "parse(sklearn.__version__) < parse('1.4')"
RMSE = "from sklearn.metrics import mean_squared_error as mse\n"


class GuardCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def check(self, code: str) -> CheckResult:
        path = self.root / "case.py"
        path.write_text(code, encoding="utf-8", newline="\n")
        return check_path(path, CATALOG, "1.3.2", "1.8.0")

    def reports(self, result: CheckResult) -> dict[str, str]:
        return {name: render(result) for name, render in cli.FORMATS.items()}


class OlderVersionTests(GuardCase):
    def test_the_example_is_listed_and_no_finding(self):
        result = self.check(f"{PARSED}if {OLD}:\n    a = KMeans(3)\nelse:\n    a = KMeans(3, n_init=10)\n")
        item, = result.not_analysed
        self.assertEqual((result.findings, item.line, item.reason, item.symbol, result.exit_code),
                         ((), 5, OLDER, "sklearn.cluster.KMeans", 3))
        self.assertTrue(item.entry_ids)
        for name, report in self.reports(result).items():
            with self.subTest(format=name):
                self.assertIn(OLDER if name in ("json", "sarif") else "older version", report)

    def test_certain_guards(self):
        call = "    a = KMeans(3)\n"
        for name, code in {
            "else": f"if parse(sklearn.__version__) >= parse('1.4'):\n    pass\nelse:\n{call}",
            "elif": f"if parse(sklearn.__version__) >= parse('1.4'):\n    pass\nelif x:\n{call}",
            "reversed": f"if parse('1.8.0') > parse(sklearn.__version__):\n{call}",
            "not": f"if not parse(sklearn.__version__) >= parse('1.8.0rc1'):\n{call}",
            "and": f"if x and {OLD}:\n{call}",
            "equal": f"if parse(sklearn.__version__) == parse('1.3.2'):\n{call}",
            "other names": f"import sklearn as sk\nimport packaging.version as pv\nv = pv.Version(sk.__version__)\n"
                           f"if v <= pv.Version('1.5'):\n{call}",
            "base version": f"from sklearn import __version__ as v\nV = parse(parse(v).base_version)\nLOW = V < parse('1.4')\n"
                            f"if LOW:\n{call}",
            "loose": f"from distutils.version import LooseVersion\nif LooseVersion(sklearn.__version__) < '1.4':\n{call}",
            "function": f"if {OLD}:\n    def f():\n        return KMeans(3)\n",
            "expression": f"a = KMeans(3) if {OLD} else None\n",
        }.items():
            with self.subTest(name=name):
                result = self.check(PARSED + code)
                self.assertEqual((result.findings, [item.reason for item in result.not_analysed]), ((), [OLDER]))

    def test_uncertain_guards_and_newer_code_stay_findings(self):
        call = "    a = KMeans(3)\n"
        for name, code in {
            "plain texts": f"if sklearn.__version__ < '1.4':\n{call}",
            "unknown parser": f"from other import parse as p\nif p(sklearn.__version__) < p('1.4'):\n{call}",
            "second value of the parser": f"def parse(x):\n    return x\nif {OLD}:\n{call}",
            "second value of the version": f"v = parse(sklearn.__version__)\nv = other\nif v < parse('1.4'):\n{call}",
            "loop over the version": f"v = parse(sklearn.__version__)\nfor v in x:\n    pass\nif v < parse('1.4'):\n{call}",
            "replaced version": f"sklearn.__version__ = x\nif {OLD}:\n{call}",
            "patched version": f"patch('sklearn.__version__', '1.2')\nif {OLD}:\n{call}",
            "star import": f"from other import *\nfrom sklearn.cluster import KMeans\nif {OLD}:\n{call}",
            "another package": f"import numpy\nif parse(numpy.__version__) < parse('1.4'):\n{call}",
            "or": f"if x or {OLD}:\n{call}",
            "else of and": f"if x and parse(sklearn.__version__) >= parse('1.4'):\n    pass\nelse:\n{call}",
            "the target itself": f"if parse(sklearn.__version__) <= parse('1.8'):\n{call}",
            "newer": f"if parse(sklearn.__version__) >= parse('1.9'):\n{call}",
            "not one version": f"if parse(sklearn.__version__) != parse('1.8.0'):\n{call}",
            "unreadable version": f"if parse(sklearn.__version__) < parse('1.x'):\n{call}",
            "names in a circle": f"A = B\nB = A\nv = parse(v)\nif A or v < parse('1.4'):\n{call}",
            "early return": f"def f():\n    if parse(sklearn.__version__) >= parse('1.4'):\n        return\n{call}",
        }.items():
            with self.subTest(name=name):
                result = self.check(PARSED + code)
                self.assertEqual((len(result.findings), result.not_analysed), (1, ()))

    def test_failed_imports(self):
        fallback = "except ImportError:\n    def rmse(a, b):\n        return mse(a, b, squared=False)\n"
        new = "try:\n    from sklearn.metrics import root_mean_squared_error as rmse\n"
        for name, code, older in (
                ("new name", new + fallback, True),
                ("new name with a note", new + "    NEW = True\n" + fallback, True),
                ("two errors", new + fallback.replace("ImportError", "(ImportError, ModuleNotFoundError)"), True),
                ("unknown name", new.replace("root_mean_squared_error", "unheard_of") + fallback, False),
                ("one of two names is unknown", new + "    from sklearn.metrics import unheard_of\n" + fallback, False),
                ("another package first", new.replace("try:\n", "try:\n    import other\n") + fallback, False),
                ("a call in the block", new + "    rmse(x, y)\n" + fallback, False),
                ("another error", new + fallback.replace("ImportError", "ValueError"), False)):
            with self.subTest(name=name):
                result = self.check(RMSE + code)
                self.assertEqual((len(result.findings), [item.reason for item in result.not_analysed]),
                                 (0, [OLDER]) if older else (1, []))
        result = self.check("try:\n    from sklearn.utils.parallel import delayed\nexcept ImportError:\n"
                            "    from sklearn.utils.fixes import delayed\n")
        self.assertEqual((result.findings, [item.reason for item in result.not_analysed]), ((), [OLDER]))

    def test_known_names_exist_on_the_target(self):
        from devresolve.scanner import ADDED
        candidates = json.loads((SOURCE / "candidates.json").read_text(encoding="utf-8"))["candidates"]
        added = {item["symbol"] for item in candidates if item["change"] == "name_added" and not item["target"]["deprecated"]}
        self.assertEqual(ADDED - added, {"sklearn.utils.parallel.delayed"})
        self.assertIn("Import delayed from sklearn.utils.parallel.", {entry.action for entry in CATALOG.entries})

    def test_a_comparison_does_not_call_such_a_place_changed(self):
        old, new = self.root / "old.py", self.root / "new.py"
        old.write_text(f"{RMSE}e = mse(a, b, squared=False)\n", encoding="utf-8")
        new.write_text(f"{PARSED}{RMSE}if {OLD}:\n    e = mse(a, b, squared=False)\n    m = KMeans(3)\n", encoding="utf-8")
        for before in (old, new):
            with self.subTest(before=before.name):
                result = compare_paths(before, new, CATALOG, "1.3.2", "1.8.0")
                self.assertEqual({pair.status for pair in result.pairs}, {"undecided"})
                self.assertIn(OLDER, {pair.reason for pair in result.pairs})
                self.assertEqual(result.exit_code, 3)


class BlockedFindingTests(GuardCase):
    CALL = "from sklearn.linear_model import LogisticRegression\nLogisticRegression(penalty='l1', multi_class='ovr')\n"

    def test_the_second_finding_says_when_it_applies(self):
        result = self.check(self.CALL)
        found = {item.parameter: item for item in result.findings}
        self.assertEqual((set(found), result.exit_code), ({"penalty", "multi_class"}, 1))
        self.assertEqual((found["penalty"].blocked_by, found["penalty"].note), (found["multi_class"].id, BLOCKED))
        self.assertIsNone(found["multi_class"].blocked_by)
        for name, report in self.reports(result).items():
            with self.subTest(format=name):
                self.assertEqual(report.count(BLOCKED), 1)
        saved = result.model_dump(mode="json")
        self.assertEqual(CheckResult.model_validate_json(json.dumps(saved)), result)
        older = [{key: value for key, value in item.items() if key not in ("blocked_by", "note")}
                 for item in saved["findings"]]
        self.assertEqual(CheckResult.model_validate_json(json.dumps({**saved, "findings": older})).exit_code, 1)
        self.assertIn(older[1], saved["findings"], "A finding without a link has the fields of before.")

    def test_only_an_argument_of_the_same_call_blocks(self):
        for code in ("LogisticRegression(penalty='l1')\nLogisticRegression(multi_class='ovr')\n",
                     "LogisticRegression(penalty='l1', n_jobs=2)\n"):
            with self.subTest(code=code):
                result = self.check(self.CALL.partition("\n")[0] + "\n" + code)
                self.assertTrue(result.findings)
                self.assertEqual({item.note for item in result.findings}, {None})


if __name__ == "__main__":
    unittest.main()
