"""Safety and resolution checks for static local source inspection."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import os
import subprocess
import tempfile
import time
import unittest

from devresolve.scanner import ScanLimits, scan
from evals.scanner_dev_eval import ROOT, evaluate


class ScannerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, text: str, name="test.py"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def test_authored_precision_and_nonexecution(self):
        shutil.copytree(ROOT, self.root, dirs_exist_ok=True)
        first = scan(self.root)
        self.assertEqual(first.status, "complete")
        self.assertEqual(first.coverage.calls_recognized, 7)
        self.assertEqual(first.coverage.calls_unresolved, 2)
        self.assertFalse((self.root / "scan-side-effect.txt").exists())
        self.assertEqual(asdict(first), asdict(scan(self.root)))
        score = evaluate()
        self.assertEqual((score["true_positives"], score["false_positives"], score["missed"]), (7, 0, 0))
        self.assertEqual(score["negative_file_matches"], 0)

    def test_aliases_and_nested_calls(self):
        self.write("from sklearn.metrics import mean_squared_error as m\n"
                   "import sklearn.preprocessing as prep\n"
                   "def work():\n    return [m([], [], squared=False), prep.OneHotEncoder(sparse=True)]\n")
        calls = scan(self.root).calls
        self.assertEqual([call.symbol for call in calls], ["sklearn.metrics.mean_squared_error",
                                                           "sklearn.preprocessing.OneHotEncoder"])
        self.assertIs(calls[0].arguments["squared"], False)
        self.assertEqual(calls[0].scope, "<module>.work")

    def test_columns_count_characters(self):
        lines = ("é = 1; x = mean_squared_error(a, b)", "é = '😀'; x = mean_squared_error(a, b)",
                 "x = mean_squared_error(a, b)")
        for encoding, start in (("utf-8", ""), ("utf-8-sig", ""), ("utf-8", '"\x0cé"\r\n')):
            with self.subTest(encoding=encoding, start=start):
                text = start + "from sklearn.metrics import mean_squared_error\n" + "\n".join(lines) + "\n"
                (self.root / "test.py").write_bytes(text.encode(encoding))
                self.assertEqual([call.column for call in scan(self.root).calls],
                                 [line.index("mean_squared_error") + 1 for line in lines])

    def test_long_dotted_imports_are_bounded(self):
        names = ", ".join(f"n{number}" for number in range(4_000))
        for name, line in {"refused.py": "import " + "a." * 120_000 + "a",
                           "spaced.py": "from " + "a . \\\n" * 20_000 + "a import b",
                           "wide.py": "from " + "a" * 200_000 + " import " + names}.items():
            self.write(line + "\nfrom sklearn.metrics import mean_squared_error\nmean_squared_error(a, b)\n", name)
        started = time.perf_counter()
        result = scan(self.root)
        self.assertLess(time.perf_counter() - started, 10)
        self.assertEqual(result.diagnostics, [{"path": "refused.py", "code": "name_limit"},
                                              {"path": "spaced.py", "code": "name_limit"}])
        self.assertEqual([call.path for call in result.calls], ["wide.py"])

    def test_long_attribute_chains_are_followed(self):
        long = ".a" * 1_900
        self.write(f"import sklearn\nq = np{long}\nnp{long} = 1\nsklearn{long}()\ndef f():\n    np{long} = 1\n"
                   "from sklearn.metrics import mean_squared_error\nmean_squared_error(a, b)\n")
        result = scan(self.root)
        self.assertEqual((result.status, [call.resolution for call in result.calls]),
                         ("complete", ["unresolved", "resolved"]))

    def test_long_dotted_text_is_not_refused(self):
        self.write("text = '" + "a." * 20_000 + "a'\n# " + "b." * 20_000 + "b\nfrom sklearn.metrics import mean_squared_error\n"
                   "mean_squared_error(a, b)\n")
        result = scan(self.root)
        self.assertEqual((result.status, len(result.calls)), ("complete", 1))

    def test_shadowed_function_parameter_and_later_binding(self):
        self.write("from sklearn.metrics import mean_squared_error as m\n"
                   "def f(m):\n    return m([], [])\n"
                   "def g():\n    return m([], [])\n"
                   "m = local\n")
        self.assertEqual(scan(self.root).coverage.calls_recognized, 0)

    def test_class_scope_not_inherited(self):
        self.write("class C:\n    from sklearn.metrics import mean_squared_error as m\n"
                   "    def f(self):\n        return m([], [])\n")
        self.assertEqual(scan(self.root).coverage.calls_recognized, 0)

    def test_conditional_alias_is_uncertain(self):
        self.write("if condition:\n    from sklearn.metrics import mean_squared_error as m\n"
                   "m([], [], squared=False)\n")
        self.assertEqual(scan(self.root).coverage.calls_unresolved, 1)

    def test_dynamic_kwargs_and_literal_values(self):
        self.write("from sklearn.cluster import AgglomerativeClustering as C\n"
                   "C(affinity='manhattan', linkage=None, n_clusters=-2, **kwargs)\n"
                   "C(affinity=expr(), metric='sensitive-token-value')\n")
        first, second = scan(self.root).calls
        self.assertEqual(first.arguments, {"affinity": "manhattan", "linkage": None, "n_clusters": -2})
        self.assertTrue(first.dynamic_kwargs)
        self.assertEqual(second.unknown_arguments, ["affinity", "metric"])
        self.assertNotIn("sensitive-token-value", json.dumps(asdict(second)))

    def test_syntax_binary_and_encoding(self):
        self.write("def (", "bad.py")
        (self.root / "binary.py").write_bytes(b"\x00")
        (self.root / "latin.py").write_bytes(b"# coding: latin-1\n# caf\xe9\n"
                                            b"from sklearn.metrics import mean_squared_error\nmean_squared_error([], [])\n")
        result = scan(self.root)
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.coverage.parse_failures, 2)
        self.assertEqual(result.coverage.files_inspected, 1)

    def test_zero_matches_differs_from_failure(self):
        self.write("print('example')")
        self.assertEqual(scan(self.root).status, "complete")
        self.assertEqual(scan(self.root / "missing").status, "failed")

    def test_limits(self):
        self.write("x = 1", "a.py")
        self.write("x = 2", "b.py")
        self.write("x = 3", "nested/more/c.py")
        self.assertEqual(scan(self.root, ScanLimits(max_files=1)).coverage.files_inspected, 1)
        self.assertEqual(scan(self.root, ScanLimits(max_file_bytes=1)).status, "failed")
        bounded = scan(self.root, ScanLimits(max_total_bytes=5))
        self.assertEqual(bounded.status, "partial")
        self.assertEqual(bounded.coverage.files_inspected, 1)
        self.assertEqual(scan(self.root, ScanLimits(max_depth=1)).status, "partial")
        self.assertEqual(scan(self.root, ScanLimits(max_entries=1)).status, "failed")
        self.assertEqual(scan(self.root, ScanLimits(max_nodes=1)).status, "failed")

    def test_generated_directory_excluded(self):
        self.write("bad syntax!", "vendor/bad.py")
        self.write("x = 1", "ok.py")
        result = scan(self.root)
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.coverage.directories_skipped, 1)

    def test_symlink_escape(self):
        with tempfile.TemporaryDirectory() as outside:
            path = Path(outside) / "outside.py"
            path.write_text("from sklearn.metrics import mean_squared_error\nmean_squared_error([], [])")
            link = self.root / "linked.py"
            try:
                link.symlink_to(path)
            except OSError:
                self.skipTest("Symlink creation unavailable on this host")
            result = scan(self.root)
            self.assertEqual(result.status, "failed")
            self.assertEqual(result.calls, [])
            self.assertEqual(result.diagnostics[0]["code"], "unsafe_link")

    @unittest.skipUnless(os.name == "nt", "Windows junction test")
    def test_windows_junction_escape(self):
        with tempfile.TemporaryDirectory() as outside:
            path = Path(outside) / "outside.py"
            path.write_text("from sklearn.metrics import mean_squared_error\nmean_squared_error([], [])")
            junction = self.root / "junction"
            created = subprocess.run(["cmd", "/c", "mklink", "/J", str(junction), outside],
                                     capture_output=True)
            if created.returncode:
                self.skipTest("Junction creation unavailable")
            try:
                self.assertTrue(junction.is_junction())
                result = scan(self.root)
                self.assertEqual(result.status, "failed")
                self.assertEqual(result.calls, [])
                self.assertEqual(result.diagnostics[0]["code"], "unsafe_link")
            finally:
                junction.rmdir()

    def test_oversized_and_deeply_nested(self):
        self.write("x = " + "(" * 400 + "1" + ")" * 400, "depth.py")
        self.write("x = 1", "ok.py")
        self.assertEqual(scan(self.root).status, "partial")

    def test_diagnostics_bound_and_privacy(self):
        self.write("def (", "credential-canary.py")
        self.write("def (", "bad2.py")
        result = scan(self.root, ScanLimits(max_diagnostics=1))
        payload = json.dumps(asdict(result))
        self.assertEqual(result.coverage.diagnostics_omitted, 1)
        self.assertNotIn(str(self.root), payload)
        self.assertNotIn("credential-canary", payload)

    def test_invalid_limits(self):
        with self.assertRaises(ValueError):
            ScanLimits(max_files=0)
        with self.assertRaises(ValueError):
            ScanLimits(max_calls=10**8)
