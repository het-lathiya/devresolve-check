"""Conditions, coverage, privacy and bounds of the catalog checker. Nothing scanned is run."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from devresolve.catalog.loader import UnsupportedVersion, load_catalog
from devresolve.checker import DETAILS, GAPS, check_path
from devresolve.sarif import render_sarif
from devresolve.scanner import ScanLimits, scan
from tests.test_scanner_catalog import (CATALOG, CURVE, IMPORTS, KMEANS, MLP, MSE, N_INIT, SQUARED,
                                                CatalogScanCase, catalog, condition, entry)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "catalog"
MODEL = "from sklearn.neural_network import MLPRegressor\n"


class ConditionTests(CatalogScanCase):
    def outcome(self, code: str, *entries: dict):
        self.write(code + "\n")
        result = self.check(catalog(*entries))
        return [item.entry_id for item in result.findings], self.reasons(result)

    def test_example_catalog(self):
        self.write("from sklearn.metrics import mean_squared_error\nfrom sklearn.cluster import KMeans\n"
                   "mean_squared_error([1], [2], squared=False)\nKMeans(n_clusters=2)\n")
        result = self.check(load_catalog(EXAMPLE))
        self.assertEqual([(item.line, item.basis, bool(item.run_ids)) for item in result.findings],
                         [(3, "verified", True), (4, "documented_only", False)])
        self.assertEqual((result.exit_code, result.catalog_digest), (1, load_catalog(EXAMPLE).digest))

    def test_positional_condition(self):
        moved = entry("moved", MLP, "loss", condition("loss", "positional"), position=1)
        for call, expected in (("(5, 'poisson')", (["moved"], [])), ("(5, x)", (["moved"], [])), ("(5)", ([], [])),
                               ("(5, loss='poisson')", ([], [])), ("()", ([], [])), ("(**options)", ([], [])),
                               ("(*options)", ([], ["dynamic_arguments"])),
                               ("(5, 'poisson', *options)", (["moved"], [])),
                               ("(5, *options)", ([], ["dynamic_arguments"]))):
            with self.subTest(call=call):
                self.assertEqual(self.outcome(MODEL + "MLPRegressor" + call, moved), expected)

    def test_known_position_decides_the_other_states(self):
        states = {"present": condition("loss", "present"), "absent": condition("loss", "absent"),
                  "equals": condition("loss", "equals", "poisson")}
        for state, call, expected in (
                ("present", "(5, x)", (["one"], [])), ("present", "(5)", ([], [])),
                ("absent", "(5, x)", ([], [])), ("absent", "(5)", (["one"], [])),
                ("absent", "(**options)", ([], ["dynamic_arguments"])),
                ("equals", "(5, 'poisson')", (["one"], [])), ("equals", "(5, 'private-text')", ([], [])),
                ("equals", "(5, x)", ([], ["positional_argument"])), ("equals", "(loss=x)", ([], ["dynamic_value"]))):
            with self.subTest(state=state, call=call):
                self.assertEqual(self.outcome(MODEL + "MLPRegressor" + call,
                                              entry("one", MLP, "loss", states[state], position=1)), expected)

    def test_second_parameter_that_is_keyword_only(self):
        default = entry("default", KMEANS, "n_init", condition("n_init", "absent"), condition("init", "absent"))
        random = entry("random", KMEANS, "n_init", condition("n_init", "absent"), condition("init", "equals", "random"))
        prefix = "from sklearn.cluster import KMeans\nKMeans"
        for call, expected in (("(3)", (["default"], [])), ("(3, x, y)", (["default"], [])), ("()", (["default"], [])),
                               ("(3, init='random')", (["random"], [])), ("(3, n_init=5)", ([], [])),
                               ("(3, init=x)", ([], ["dynamic_value"])), ("(*options)", ([], ["dynamic_arguments"])),
                               ("(3, **options)", ([], ["dynamic_arguments"]))):
            with self.subTest(call=call):
                self.assertEqual(self.outcome(prefix + call, default, random), expected)

    def test_second_parameter_with_a_position(self):
        place = {"position": 1}
        svc = "sklearn.svm.LinearSVC"
        default = entry("default", svc, "dual", condition("dual", "absent"), {**condition("loss", "absent"), **place})
        hinge = entry("hinge", svc, "dual", condition("dual", "absent"), {**condition("loss", "equals", "hinge"), **place})
        prefix = "from sklearn.svm import LinearSVC\nLinearSVC"
        for call, expected in (("('l2')", (["default"], [])), ("('l2', 'hinge')", (["hinge"], [])),
                               ("('l2', loss='hinge')", (["hinge"], [])), ("('l2', 'squared_hinge')", ([], [])),
                               ("('l2', x)", ([], ["positional_argument"])), ("('l2', 'hinge', dual=x)", ([], [])),
                               ("('l2', 'hinge', *options)", ([], ["dynamic_arguments"])),
                               ("('l2', *options)", ([], ["dynamic_arguments"]))):
            with self.subTest(call=call):
                self.assertEqual(self.outcome(prefix + call, default, hinge), expected)

    def test_equal_number_of_another_type_is_visible(self):
        sgd = "sklearn.linear_model.SGDClassifier"
        prefix = "from sklearn.linear_model import SGDClassifier\nSGDClassifier"
        zero = entry("zero", sgd, "eta0", condition("eta0", "equals", 0.0))
        whole = entry("whole", sgd, "eta0", condition("eta0", "equals", 0))
        pair = entry("pair", sgd, "eta0", condition("eta0", "equals", 0.0), condition("average", "present"))
        for call, entries, expected in (
                ("(eta0=0)", [zero], ([], ["dynamic_value"])), ("(eta0=0.0)", [zero], (["zero"], [])),
                ("(eta0=-0)", [zero], ([], ["dynamic_value"])), ("(eta0=0.0)", [whole], ([], ["dynamic_value"])),
                ("(eta0=0)", [zero, whole], (["whole"], [])), ("(eta0=0.0)", [zero, whole], (["zero"], [])),
                ("(eta0=False)", [zero, whole], ([], [])), ("(eta0=1)", [zero, whole], ([], [])),
                ("(eta0=0)", [pair], ([], [])), ("(eta0=0, average=x)", [pair], ([], ["dynamic_value"]))):
            with self.subTest(call=call, entries=[item["id"] for item in entries]):
                self.assertEqual(self.outcome(prefix + call, *entries), expected)

    def test_types_are_exact(self):
        for literal, value in ((1, "True"), (True, "1"), (0, "False"), (0.0, "False"), (None, "False"), (-1, "1"), ("a", "b'a'")):
            with self.subTest(literal=literal, value=value):
                one = entry("one", MSE, "squared", condition("squared", "equals", literal))
                self.assertEqual(self.outcome(IMPORTS + f"mse(squared={value})", one), ([], []))
        for literal, value in ((-1, "-1"), (None, "None"), (0.5, "+0.5"), ("a", "'a'")):
            with self.subTest(literal=literal, value=value):
                one = entry("one", MSE, "squared", condition("squared", "equals", literal))
                self.assertEqual(self.outcome(IMPORTS + f"mse(squared={value})", one), (["one"], []))

    def test_dispositions(self):
        def squared(name, **change):
            return entry(name, MSE, "squared", condition("squared", "equals", False), **change)
        entries = [squared("a-finding"), squared("b-new", kind="added"),
                   squared("c-open", status="untriaged", reason="Not reviewed."),
                   squared("d-same", status="verified", verdict="same_on_tested_inputs", run_ids=["0" * 16]),
                   squared("e-unclear", status="verified", verdict="unresolved", run_ids=["0" * 16])]
        self.assertEqual(self.outcome(IMPORTS + "mse([1], [2], squared=False)", *entries),
                         (["a-finding"], ["unresolved_change", "untriaged_change"]))
        # A change without an effect cannot make an unclear call relevant.
        self.assertEqual(self.outcome(IMPORTS + "run(mse)\nmse(squared=x)", entries[1], entries[3]), ([], []))

    def test_aliases_report_the_canonical_symbol(self):
        distances = "sklearn.metrics.pairwise_distances"
        other = "sklearn.metrics.pairwise.pairwise_distances"
        first = entry("first", distances, "metric", condition("metric", "present"), aliases=[other])
        second = entry("second", other, "force", condition("force", "absent"))
        for text in ("from sklearn.metrics import pairwise_distances", "from sklearn.metrics.pairwise import pairwise_distances"):
            with self.subTest(text=text):
                self.write(text + "\npairwise_distances(x, metric='l1')\n")
                self.assertEqual([(item.entry_id, item.symbol) for item in self.check(catalog(first)).findings],
                                 [("first", distances)])
                self.assertEqual([item.entry_id for item in self.check(catalog(first, second)).findings],
                                 ["first", "second"])

    def test_removed_name_breaks_once_where_it_is_read(self):
        hinge = "sklearn.linear_model.Hinge"
        gone = catalog(entry("gone", hinge, None))
        for code, places in (
                ("from sklearn.linear_model import Ridge, Hinge\nHinge()\nHinge()\nrun(Hinge)\nclass A(Hinge): pass\n", [(1, 41)]),
                ("import sklearn.linear_model as m\nm.Hinge()\nrun(m.Hinge)\nisinstance(x, m.Hinge)\n",
                 [(2, 1), (3, 5), (4, 15)]),
                ("from sklearn.linear_model import Ridge\nRidge()\n", [])):
            with self.subTest(code=code):
                self.write(code)
                result = self.check(gone)
                self.assertEqual([(item.line, item.column) for item in result.findings], places)
                self.assertEqual(result.not_analysed, ())
        for code, reason in (
                ("try:\n    from sklearn.linear_model import Hinge\nexcept ImportError:\n    Hinge = None\n", "unresolved_name"),
                ("from sklearn.linear_model._sgd_fast import Hinge\n", "unresolved_name"),
                ("from sklearn.linear_model import *\nHinge()\n", "unresolved_name"),
                ("import sklearn.linear_model as m\ngetattr(m, 'Hinge')()\n", "dynamic_lookup")):
            with self.subTest(code=code):
                self.write(code)
                result = self.check(gone)
                self.assertEqual((result.findings, self.reasons(result)), ((), [reason]))

    def test_new_home_of_a_moved_name_is_quiet(self):
        moved = catalog(entry("moved", "sklearn.utils.fixes.delayed", None, kind="renamed"))
        self.write("from sklearn.utils.parallel import delayed\ndelayed(work)(1)\n")
        self.assertEqual(self.check(moved).exit_code, 0)
        self.write("from sklearn.utils.fixes import delayed\ndelayed(work)(1)\n")
        self.assertEqual([item.line for item in self.check(moved).findings], [1])

    def test_removed_module(self):
        gone = catalog(entry("gone", "sklearn.utils.old_module", None, kind="renamed"))
        for code in ("import sklearn.utils.old_module", "import sklearn.utils.old_module as m\nm.thing()",
                     "from sklearn.utils.old_module import thing\nthing()", "from sklearn.utils import old_module",
                     "import sklearn\nsklearn.utils.old_module.thing()"):
            with self.subTest(code=code):
                self.write(code + "\n")
                result = self.check(gone)
                self.assertEqual((len(result.findings), result.not_analysed), (1, ()))

    def test_deprecated_name_counts_where_it_is_called_or_subclassed(self):
        name = "sklearn.linear_model.PassiveAggressiveClassifier"
        old = catalog(entry("old", name, None, kind="deprecated"))
        prefix = "from sklearn.linear_model import PassiveAggressiveClassifier as P\n"
        for code, findings, reasons in (("P()\nclass A(P): pass\n", [2, 3], []), ("run(P)\n", [], ["indirect_reference"]),
                                        ("", [], ["indirect_reference"]), ("isinstance(x, P)\n", [], ["indirect_reference"])):
            with self.subTest(code=code):
                self.write(prefix + code)
                result = self.check(old)
                self.assertEqual(([item.line for item in result.findings], self.reasons(result)), (findings, reasons))

    def test_keyword_only_entry_ignores_positions(self):
        renamed = entry("renamed", "sklearn.metrics.brier_score_loss", "y_prob", condition("y_prob", "present"),
                        kind="renamed")
        moved = entry("moved", "sklearn.metrics.brier_score_loss", "y_prob", condition("y_prob", "positional"), position=1)
        prefix = "from sklearn.metrics import brier_score_loss as b\n"
        for call, expected in (("b(y, p)", ([], [])), ("b(y, y_prob=p)", (["renamed"], [])), ("b(*data)", ([], [])),
                               ("b(y, **options)", ([], ["dynamic_arguments"]))):
            with self.subTest(call=call):
                self.assertEqual(self.outcome(prefix + call, renamed), expected)
        self.assertEqual(self.outcome(prefix + "b(y, p)", renamed, moved), (["moved"], []))

    def test_one_false_condition_is_enough(self):
        both = entry("both", "sklearn.manifold.MDS", "normalized_stress", condition("normalized_stress", "absent"),
                     condition("metric", "equals", False))
        prefix = "from sklearn.manifold import MDS\nMDS"
        for call, expected in (("(metric=False)", (["both"], [])), ("(metric=True, **options)", ([], [])),
                               ("(normalized_stress=x, **options)", ([], [])), ("(metric=False, **options)", ([], ["dynamic_arguments"])),
                               ("(metric=x)", ([], ["dynamic_value"])), ("()", ([], []))):
            with self.subTest(call=call):
                self.assertEqual(self.outcome(prefix + call, both), expected)

    def test_class_function(self):
        self.write("import sklearn.metrics as m\nfrom sklearn.metrics import DetCurveDisplay\n"
                   "m.DetCurveDisplay.from_predictions(a, b, name='x')\nDetCurveDisplay.from_predictions(a, b)\n"
                   "DetCurveDisplay.from_estimator(a)\ngetattr(DetCurveDisplay, method)\n")
        result = self.check()
        self.assertEqual([(item.line, item.symbol) for item in result.findings], [(3, CURVE)])
        self.assertEqual([(item.line, item.reason) for item in result.not_analysed], [(6, "dynamic_lookup")])
        self.assertEqual((result.coverage.calls_checked, result.coverage.calls_outside_catalog), (2, 1))

    def test_large_catalog_stays_fast(self):
        entries = [entry(f"entry-{number}", f"sklearn.area{number % 40}.function_{number}", "option",
                         condition("option", "present")) for number in range(1900)]
        self.write("".join(f"from sklearn.area{n % 40} import function_{n}\nfunction_{n}(option=1)\n" for n in range(1500)))
        started = time.perf_counter()
        self.assertEqual(len(self.check(catalog(*entries)).findings), 1500)
        self.assertLess(time.perf_counter() - started, 20)


class ResultTests(CatalogScanCase):
    def test_only_the_exact_versions(self):
        for pair in (("1.3.1", "1.8.0"), ("1.3.2", "1.8"), ("1.8.0", "1.3.2")):
            with self.subTest(pair=pair), self.assertRaises(UnsupportedVersion):
                check_path(self.root / "missing", CATALOG, *pair)

    def test_columns_count_characters(self):
        self.write(IMPORTS + 'é = "ü"; mean_squared_error([1], [2], squared=False)\n'
                             "é = '😀'; run(mse)\n")
        result = self.check()
        self.assertEqual([item.column for item in result.findings], [10])
        self.assertEqual([item.column for item in result.not_analysed], [14])

    def test_columns_in_every_kind_of_text(self):
        """Letters of two to four bytes, combined and joined signs and tabs, in files and in notebook cells."""
        call = "mean_squared_error([1], [2], squared=False)"
        lines = ["\u6f22\u5b57 = 1; " + call, "'\U0001f600\U0001f3f3\ufe0f\u200d\U0001f308'; " + call,
                 "'e\u0301\u2028\x85'; " + call, "'\t\u00e9\t';\t" + call,
                 "f'\u00e9{ " + call + " }\u6f22{ " + call + " }'", "'''\u6f22\n\u6f22'''; " + call]
        text = IMPORTS + "\n".join(lines) + "\n"
        places = [(number, index + 1) for number, line in enumerate(text.split("\n"), 1)
                  for index in range(len(line)) if line.startswith(call, index)]
        self.assertEqual(len(places), len(lines) + 1)
        self.write(text)
        result = self.check()
        self.assertEqual([(item.line, item.column) for item in result.findings], places)
        run = json.loads(render_sarif(result))["runs"][0]
        regions = [item["locations"][0]["physicalLocation"]["region"] for item in run["results"]]
        self.assertEqual([(item["startLine"], item["startColumn"]) for item in regions], places)
        self.assertEqual(run["columnKind"], "unicodeCodePoints")
        self.root.joinpath("case.py").unlink()
        timed = "\t%time '\u6f22'; " + call
        self.notebook(text, IMPORTS + "if 1:\n" + timed)
        found = [(item.cell, item.line, item.column) for item in self.check().findings]
        self.assertEqual(found, [*((1, *place) for place in places),
                                 (2, IMPORTS.count("\n") + 2, timed.index(call) + 1)])

    def test_line_ends_and_encodings(self):
        code = "from sklearn.metrics import mean_squared_error as m\n# caf\xe9 \x0c\nm(squared=False)\n"
        for name, data in (("bom.py", b"\xef\xbb\xbf" + code.encode()), ("windows.py", code.replace("\n", "\r\n").encode()),
                           ("mac.py", code.replace("\n", "\r").encode()), ("latin.py", b"# coding: latin-1\n" + code.encode("latin-1"))):
            self.write(data, name)
        self.assertEqual([(item.path, item.line) for item in self.check().findings],
                         [("bom.py", 3), ("latin.py", 4), ("mac.py", 3), ("windows.py", 3)])

    def test_ids_are_unique_and_survive_moved_lines(self):
        call = "mse([1], [2], squared=False)\n"
        self.write(IMPORTS + call + call)
        first = self.check()
        self.assertEqual(first, self.check())
        self.write(IMPORTS + "\n\nx = 1\n" + call + call)
        self.assertEqual([item.id for item in first.findings], [item.id for item in self.check().findings])
        self.assertEqual(len({item.id for item in first.findings}), 2)

    def test_equal_items_are_listed_once(self):
        self.write(IMPORTS + "class A:\n    first = second = mse\n")
        self.assertEqual(len(self.check().not_analysed), 1)

    def test_text_that_only_names_the_library_is_followed(self):
        self.write("from sklearn.preprocessing import scale\nscale(x)\n")
        self.assertEqual(self.check().coverage.calls_outside_catalog, 1)
        self.write("import importlib\nimportlib.import_module('sklearn')\n")
        self.assertEqual(self.reasons(self.check()), ["dynamic_lookup"])

    def test_coverage_adds_up(self):
        self.write(IMPORTS + "mse(squared=False)\nmse(squared=x)\nmse()\nKMeans(n_init=1)\nrun(mse)\n"
                             "from sklearn.metrics import accuracy_score\naccuracy_score(a, b)\nprint(1)\n", "folder/a.py")
        self.write("def (", "b.py")
        self.notebook("x = 1", "y = 2")
        result = self.check()
        self.assertEqual(result.coverage.model_dump(), {
            "files_inspected": 2, "files_skipped": 1, "notebooks_inspected": 1, "cells_inspected": 2, "calls_checked": 4,
            "calls_without_known_change": 2, "calls_outside_catalog": 1, "folders_excluded": 0})
        self.assertEqual(result.findings[0].path, "folder/a.py")
        self.assertEqual((result.status, result.exit_code), ("partial", 1))

    def test_single_file_and_wrong_roots(self):
        path = self.write(IMPORTS + "mse(squared=False)\n")
        self.write("def (", "other.py")
        result = check_path(path, CATALOG, "1.3.2", "1.8.0")
        self.assertEqual((result.status, [item.path for item in result.findings]), ("complete", ["case.py"]))
        notebook = self.notebook(IMPORTS + "mse(squared=False)")
        self.assertEqual(len(check_path(notebook, CATALOG, "1.3.2", "1.8.0").findings), 1)
        for wrong in (self.root / "missing", self.write("x", "notes.txt")):
            with self.subTest(wrong=wrong.name):
                result = check_path(wrong, CATALOG, "1.3.2", "1.8.0")
                self.assertEqual((result.status, result.exit_code, self.reasons(result)), ("failed", 2, ["unreadable_file"]))

    def test_file_names_stay_readable(self):
        names = ["api_key_store.py", "credential_secret.py", "password_utils.py", "sk-learn-example-2024.py",
                 "task-list-2024-report.py", "tokenizer.py"]
        secrets = ["ghp_0123456789abcdefABCD.py", "sk-0123456789abcdefABCD.py", "someone@example.org.py",
                   "github_pat_0123456789abcdefABCD.py"]
        for name in names + secrets:
            self.write(IMPORTS + "mse(squared=False)\n", name)
        paths = [item.path for item in self.check().findings]
        self.assertEqual([path for path in paths if not path.startswith("redacted-")], names)
        self.assertEqual(len(paths), len(names) + len(secrets))
        for name in names + secrets:
            result = check_path(self.root / name, CATALOG, "1.3.2", "1.8.0")
            self.assertEqual(result.findings[0].path.startswith("redacted-"), name in secrets)
        # The default scan keeps its wider rule.
        self.assertEqual(sum(call.path.startswith("redacted-") for call in scan(self.root).calls), len(paths))

    def test_nothing_private_is_returned(self):
        self.write(IMPORTS + "def secret_scope():\n    mse(squared='private-value')\n    mse(squared=False, x='private-value')\n"
                             "    mse(squared=private_name)\n", "ghp_0123456789abcdefABCD/case.py")
        self.write("def private-name(", "someone@example.org.py")
        text = self.check().model_dump_json()
        for private in ("private", "secret_scope", "ghp_", "someone", str(self.root), self.root.name,
                        str(self.root).replace("\\", "\\\\")):
            self.assertNotIn(private, text)
        self.assertEqual(text.count("redacted-"), 3)

    def test_scanned_code_never_runs(self):
        marker = self.root / "ran.txt"
        effect = f"open({str(marker)!r}, 'w').write('x')\n"
        self.write(effect + IMPORTS + "mse(squared=False)\n", "sklearn.py")
        self.notebook("!echo x > ran.txt\n" + effect + IMPORTS + "mse(squared=False)")
        self.assertEqual(len(self.check().findings), 2)
        self.assertFalse(marker.exists())
        self.assertFalse((self.root / "__pycache__").exists())

    def test_every_code_has_a_text(self):
        reasons = {reason for reason, _ in GAPS.values()} | set(DETAILS)
        from devresolve.catalog.result import Reason
        self.assertEqual(reasons, set(Reason.__args__))

    def test_imports_stay_light(self):
        code = ("import sys, devresolve.checker\n"
                "print(sorted({name.split('.')[0] for name in sys.modules} & {'sklearn', 'numpy', 'scipy', 'fastapi', 'langgraph'}),"
                " *sorted(name for name in sys.modules if name.startswith(sys.argv[1])))")
        used = {"devresolve.sources", "devresolve.catalog.files", "devresolve.catalog.loader",
                "devresolve.catalog.result", "devresolve.catalog.schema", "devresolve.checker",
                "devresolve.scanner", "devresolve.uses"}
        first = min(used).split(".")[0] + "."
        done = subprocess.run([sys.executable, "-c", code, first], cwd=ROOT, capture_output=True, text=True, timeout=60)
        # A module also loads the packages that it stands in.
        packages = {name.rsplit(".", depth)[0] for name in used for depth in range(1, name.count("."))}
        self.assertEqual(done.stdout.split(), ["[]", *sorted(used | packages)])


class FolderTests(CatalogScanCase):
    CALL = IMPORTS + "mse(squared=False)\n"

    def listed(self, limits: ScanLimits = ScanLimits()):
        result = self.check(limits=limits)
        return [(item.path, item.reason) for item in result.not_analysed], result.coverage.folders_excluded

    def test_suffixes(self):
        for name in ("A.PY", "b.pyw", "c.Py", "stub.pyi", "text.txt"):
            self.write(self.CALL, name)
        self.notebook(self.CALL, name="d.IPYNB")
        result = self.check()
        self.assertEqual([item.path for item in result.findings], ["A.PY", "b.pyw", "c.Py", "d.IPYNB"])
        self.assertEqual((result.coverage.notebooks_inspected, result.not_analysed), (1, ()))
        self.assertEqual(len(check_path(self.root / "A.PY", CATALOG, "1.3.2", "1.8.0").findings), 1)
        self.assertEqual(scan(self.root).coverage.files_considered, 0)

    def test_folders_that_are_not_project_code_are_counted(self):
        for name in (".git", ".venv", ".Tox", ".ipynb_checkpoints", ".mypy_cache", "__pycache__", "node_modules", "Site-Packages"):
            self.write(self.CALL, f"{name}/a.py")
        for name in ("env", "my-python"):
            self.write(self.CALL, f"{name}/lib/a.py")
            self.write("home = x", f"{name}/pyvenv.cfg")
        self.write("x = 1")
        self.assertEqual(self.listed(), ([], 10))
        self.assertEqual((self.check().status, self.check().exit_code), ("complete", 0))

    def test_a_hidden_folder_is_named_when_it_holds_code(self):
        self.write(self.CALL, ".github/scripts/a.py")
        self.write(self.CALL, "tools/.own/a.py")
        self.write("x", ".github/workflows/a.yml")
        self.write("x", ".empty/readme.txt")
        self.write("x = 1")
        self.assertEqual(self.listed(), ([(".github", "excluded_folder"), ("tools/.own", "excluded_folder")], 3))
        self.assertEqual(self.check().exit_code, 3)

    def test_other_excluded_folders_are_named_when_they_hold_code(self):
        for name in ("build", "dist", "env", "generated", "src/vendor"):
            self.write(self.CALL, f"{name}/deep/a.py")
        self.write("x", "venv/readme.txt")
        self.write(self.CALL, "vendors/node_modules/a.py")
        self.write("x = 1")
        self.assertEqual(self.listed(), ([(name, "excluded_folder") for name in ("build", "dist", "env", "generated", "src/vendor")], 7))
        result = self.check()
        self.assertEqual((result.findings, result.status, result.exit_code), ((), "partial", 3))

    def test_search_of_an_excluded_folder_is_bounded(self):
        self.write("x = 1")
        self.write("x", "build/a/b/c/readme.txt")
        self.assertEqual(self.listed(), ([], 1))
        self.assertEqual(self.listed(ScanLimits(max_depth=2)), ([("build", "excluded_folder")], 1))
        for number in range(30):
            self.write("x", f"build/{number}.txt")
        self.assertEqual(self.listed(ScanLimits(max_entries=10)), ([("build", "excluded_folder")], 1))

    def test_nothing_to_read(self):
        for name in (None, "readme.txt", "types.pyi", ".venv/a.py", "build/readme.txt"):
            with self.subTest(name=name):
                if name:
                    self.write("x = 1", name)
                result = self.check()
                self.assertEqual([(item.path, item.reason) for item in result.not_analysed], [(".", "no_source_file")])
                self.assertEqual((result.status, result.exit_code), ("partial", 3))
        self.write("x = 1", "build/a.py")
        self.assertEqual(self.listed()[0], [("build", "excluded_folder")])


class HostileInputTests(CatalogScanCase):
    def check_in_time(self, seconds: int = 30) -> dict:
        """Check in a child process, so that endless work fails this test and does not stop the suite."""
        code = ("import sys; from pathlib import Path; from devresolve.checker import check_path; "
                "from tests.test_scanner_catalog import CATALOG; "
                "print(check_path(Path(sys.argv[1]), CATALOG, '1.3.2', '1.8.0').model_dump_json())")
        try:
            done = subprocess.run([sys.executable, "-c", code, str(self.root)], cwd=ROOT, capture_output=True, text=True,
                                  timeout=seconds)
        except subprocess.TimeoutExpired:
            self.fail(f"The check did not finish within {seconds} seconds.")
        self.assertEqual(done.stderr, "")
        return json.loads(done.stdout)

    def test_notebook_commands_are_matched_in_linear_time(self):
        many = 20_000
        for number, line in enumerate(("%timeit " + "-a  " * many, "%timeit " + "-a 1  " * many, "%timeit " + "-" + "a" * many,
                                       "%timeit" + " " * many, " " * many + "%x", "a, " * many + "x", "a[" * many, "= " * many,
                                       "%%timeit " + "-a  " * many, "x" + " " * many + "?")):
            self.notebook(line + "\nx y", name=f"n{number}.ipynb")
        self.assertEqual({item["reason"] for item in self.check_in_time()["not_analysed"]}, {"notebook_cell"})

    def test_growing_names_are_bounded_and_visible(self):
        start = "from sklearn import cluster as c\nfrom sklearn.cluster import KMeans\nKMeans()\n"
        cases = {"loop.py": "for i in x:\n" + "    c=c.a\n" * 100, "branch.py": "if x: c=c.a\n" * 400, "plain.py": "c=c.a\n" * 1500,
                 "nested.py": "".join(" " * depth + "for i in x:\n" + " " * depth + " c=c.a\n" for depth in range(60)),
                 "many.py": "".join(f"if x: c=c.a{number}\n" for number in range(400)),
                 "long.py": "import sklearn" + ".a" * 4_000 + " as d\n"}
        for name, code in cases.items():
            self.write(start + code, name)
        result = self.check_in_time()
        self.assertEqual({item["path"] for item in result["not_analysed"] if item["reason"] == "scan_limit"}, set(cases))
        self.assertEqual(len({item["path"] for item in result["findings"]}), len(cases))
        self.assertEqual(result["status"], "partial")

    def test_long_dotted_imports_are_bounded_and_visible(self):
        after = "\nfrom sklearn.metrics import mean_squared_error\nmean_squared_error([1], [2], squared=False)\n"
        names = ", ".join(f"n{number}" for number in range(3_000))
        long, read = "a" + ".a" * 100_000, "a" + ".a" * 4_000
        for name, code in {"import.py": f"import {long}", "from.py": f"from {long} import b",
                           "alias.py": f"import {long} as sklearn", "many.py": f"from {read} import {names}",
                           "library.py": f"from sklearn.{read} import {names}",
                           "wide.py": f"from sklearn.{'a' * 200_000} import {names}",
                           "lines.py": f"import {read[:3999]}\n" * 50}.items():
            self.write(code + after, name)
        self.notebook(f"import {long}", after)
        result = self.check_in_time()
        limited = {item["path"] for item in result["not_analysed"] if item["reason"] == "scan_limit"}
        self.assertEqual(limited, {"import.py", "from.py", "alias.py", "library.py", "wide.py", "case.ipynb"})
        self.assertEqual({item["path"] for item in result["findings"]},
                         {"many.py", "library.py", "wide.py", "lines.py", "case.ipynb"})

    def test_long_attribute_chains_are_bounded_and_visible(self):
        """A chain hides nothing else in its file. Only what the parser itself refuses is left out, with its reason."""
        after = "\nfrom sklearn.metrics import mean_squared_error\nmean_squared_error([1], [2], squared=False)\n"
        long = ".a" * 1_900
        for name, code in {"read.py": f"q = np{long}", "called.py": f"np{long}(1)", "stored.py": f"np{long} = 1",
                           "function.py": f"def f():\n    np{long} = 1\n    return np{long}",
                           "library.py": f"import sklearn\nq = sklearn{long}", "loop.py": f"for i in x:\n    c = i{long}",
                           "refused.py": "np" + ".a" * 60_000}.items():
            self.write(code + after, name)
        result = self.check_in_time()
        self.assertEqual({item["path"]: item["reason"] for item in result["not_analysed"]},
                         {"library.py": "scan_limit", "refused.py": "unreadable_file"})
        self.assertIn("nested too deeply", result["not_analysed"][-1]["detail"])
        self.assertEqual({item["path"] for item in result["findings"]},
                         {"read.py", "called.py", "stored.py", "function.py", "library.py", "loop.py"})

    def test_many_calls_in_one_long_line_finish(self):
        """The place of a call must not cost a pass over its whole line."""
        call = "mean_squared_error(squared=False);"
        line = "'" + "\u00e9" * 330_000 + "';" + call * 9_000
        self.write("from sklearn.metrics import mean_squared_error\n" + line)
        limits = ScanLimits(max_file_bytes=1_048_576, max_nodes=100_000, max_calls=20_000)
        for read in (lambda: self.check(limits=limits).findings, lambda: scan(self.root, limits).calls):
            started = time.perf_counter()
            found = read()
            self.assertLess(time.perf_counter() - started, 15)
            self.assertEqual((len(found), found[-1].column), (9_000, line.rindex(call) + 1))

    def test_many_cases_and_shared_names_finish(self):
        self.write(IMPORTS + "match x:\n" + "".join(f"    case {n}:\n        n{n} = 1\n" for n in range(1800)), "cases.py")
        self.write("def f():\n    global g\n" + "".join(f"    from sklearn.a{n} import b as g\n" for n in range(3000)), "shared.py")
        self.write("".join(f"from sklearn.a{n} import *\n" for n in range(3000)) + "x\n" * 1000, "stars.py")
        self.check_in_time()

    def test_broken_and_oversized_files(self):
        self.write("def (", "a.py")
        self.write(b"\x00", "b.py")
        self.write(b"# coding: no-such-codec\n", "c.py")
        self.write("x = " + "(" * 400 + "1" + ")" * 400, "d.py")
        self.write("x = " + "-" * 50_000 + "1", "e.py")
        self.write("#" * 300_000, "f.py")
        self.write("x\n" * 15_000, "g.py")
        self.write(IMPORTS + "mse(squared=False)\n", "h.py")
        result = self.check()
        self.assertEqual([item.path for item in result.not_analysed], [f"{name}.py" for name in "abcdefg"])
        self.assertEqual(self.reasons(result), ["unreadable_file"] * 6 + ["scan_limit"])
        self.assertEqual((len(result.findings), result.status), (1, "partial"))

    def test_deep_code_is_bounded(self):
        self.write(IMPORTS + "x = " + "+ ".join(["1 "] * 2000) + "\nmse(squared=False)\n", "sum.py")
        self.write(IMPORTS + "x" + ".a()" * 3000, "chain.py")
        self.write(IMPORTS + "if a:\n    pass\n" + "elif a:\n    pass\n" * 1500, "branches.py")
        result = self.check()
        self.assertEqual([item.path for item in result.findings], ["sum.py"])
        self.assertEqual(self.reasons(result), ["unreadable_file"] * 2)

    def test_costly_patterns_finish(self):
        self.write(IMPORTS + "".join(f"from sklearn.metrics import mean_squared_error as n{n}\n" for n in range(1500))
                   + "from helpers import *\nif a:\n    from helpers import *\n" * 600, "stars.py")
        self.write(IMPORTS + "".join(" " * depth + f"for i{depth} in a:\n" for depth in range(90)) + " " * 90 + "mse = 1\n", "loops.py")
        self.notebook(" " * 100_000 + "\n%" + " " * 50_000 + "\n" + "a " * 20_000 + "\n!x")
        started = time.perf_counter()
        self.check()
        self.assertLess(time.perf_counter() - started, 30)

    def test_limits_are_reported(self):
        for number in range(4):
            self.write(IMPORTS + "mse(squared=False)\nmse(squared=False)\n", f"f{number}.py")
        for limits, findings in ((ScanLimits(max_files=1), 2), (ScanLimits(max_calls=3), 3), (ScanLimits(max_total_bytes=400), 2),
                                 (ScanLimits(max_nodes=5), 0), (ScanLimits(max_entries=2), 0)):
            with self.subTest(limits=limits):
                result = self.check(limits=limits)
                self.assertEqual(len(result.findings), findings)
                self.assertIn("scan_limit", self.reasons(result))
                self.assertEqual(result.status, "partial" if findings else "failed")
        self.write("x = 1", "deep/deeper/x.py")
        self.assertIn("scan_limit", self.reasons(self.check(limits=ScanLimits(max_depth=1))))

    def test_long_lists_of_problems_are_summarized(self):
        for number in range(6):
            self.write("def (", f"f{number}.py")
        result = self.check(limits=ScanLimits(max_diagnostics=2))
        self.assertEqual([item.path for item in result.not_analysed], [".", "f0.py", "f1.py"])
        self.assertIn("4 more", result.not_analysed[0].detail)

    def test_links_are_not_followed(self):
        with tempfile.TemporaryDirectory() as outside:
            Path(outside, "case.py").write_text(IMPORTS + "mse(squared=False)\n")
            link = self.root / "linked"
            if os.name == "nt":
                created = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), outside], capture_output=True).returncode == 0
            else:
                link.symlink_to(outside, target_is_directory=True)
                created = True
            if not created:
                self.skipTest("Links are unavailable on this computer")
            try:
                self.write("x = 1")
                result = self.check()
                self.assertEqual((result.findings, result.status), ((), "partial"))
                self.assertEqual([(item.path, item.reason) for item in result.not_analysed], [("linked", "unreadable_file")])
                self.assertEqual(check_path(link, CATALOG, "1.3.2", "1.8.0").status, "failed")
            finally:
                link.rmdir() if os.name == "nt" else link.unlink()


if __name__ == "__main__":
    unittest.main()
