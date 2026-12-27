"""Forms that the catalog scan resolves, and forms that it must name as undecided. Nothing scanned is run."""

import json
from pathlib import Path
import tempfile
import unittest

from devresolve.catalog.schema import Catalog
from devresolve.checker import check_path
from devresolve.scanner import ScanLimits, scan

MSE = "sklearn.metrics.mean_squared_error"
KMEANS = "sklearn.cluster.KMeans"
MLP = "sklearn.neural_network.MLPRegressor"
CURVE = "sklearn.metrics.DetCurveDisplay.from_predictions"
IMPORTS = ("from functools import partial\nimport functools\nimport sklearn.metrics\nimport sklearn.metrics as metrics\n"
           "from sklearn.metrics import make_scorer, mean_squared_error, mean_squared_error as mse\n"
           "from sklearn.cluster import KMeans\n")
FIRST = IMPORTS.count("\n") + 1


def entry(identifier: str, symbol: str, parameter: str | None, *conditions: dict, **change) -> dict:
    return {"id": identifier, "family": "authored-example", "symbol": symbol, "parameter": parameter, "position": None,
            "kind": "removed", "prior": "1.3.2", "target": "1.8.0", "conditions": list(conditions),
            "old_behaviour": "Authored old text.", "new_behaviour": "Authored new text.", "action": None,
            "verdict": "not_tested", "run_ids": [], "status": "documented_only", "reason": None,
            "evidence": [{"version": "1.8.0", "source": "signature", "object": symbol, "section": "signature",
                          "summary": "Authored test example."}], **change}


def condition(parameter: str, state: str, *value) -> dict:
    return {"parameter": parameter, "state": state, **({"value": value[0]} if value else {})}


def catalog(*entries: dict) -> Catalog:
    return Catalog.model_validate_json(json.dumps(
        {"catalog_version": 1, "prior": "1.3.2", "target": "1.8.0", "entries": list(entries)}))


SQUARED = entry("squared-false", MSE, "squared", condition("squared", "equals", False))
N_INIT = entry("n-init-default", KMEANS, "n_init", condition("n_init", "absent"), kind="default_changed")
LAYERS = entry("layers-by-position", MLP, "hidden_layer_sizes", condition("hidden_layer_sizes", "positional"),
               position=0, kind="behaviour")
LOSS = entry("loss-position", MLP, "loss", condition("loss", "equals", "poisson"), position=1)
DISPLAY = entry("curve-keyword", CURVE, "name", condition("name", "present"))
CATALOG = catalog(SQUARED, N_INIT, LAYERS, LOSS, DISPLAY)

# Each code block follows IMPORTS and must give one finding on its last line.
RESOLVED = {
    "scorer": "make_scorer(mse, squared=False)",
    "scorer with its own keywords": "make_scorer(mse, greater_is_better=False, needs_proba=False, squared=False)",
    "scorer with a named metric": "metrics.make_scorer(score_func=metrics.mean_squared_error, squared=False)",
    "scorer of a partial": "make_scorer(partial(mse, squared=False))",
    "alias": "f = mean_squared_error\nf([1], [2], squared=False)",
    "alias of an alias": "f = metrics.mean_squared_error\ng = f\ng([1], [2], squared=False)",
    "alias of a module": "m = sklearn.metrics\nm.mean_squared_error([1], [2], squared=False)",
    "alias used in a function": "def work():\n    return f([1], [2], squared=False)\nf = mse",
    "alias inside a function": "def work():\n    f = mse\n    return f([1], [2], squared=False)",
    "partial that is called": "f = partial(mse, squared=False)\nf([1], [2])",
    "partial with positional data": "f = functools.partial(mse, [1])\nf([2], squared=False)",
    "partial called at once": "partial(mse)([1], [2], squared=False)",
    "later call overrides a partial": "f = partial(mse, squared=True)\nf([1], [2], squared=False)",
    "data keywords": "mean_squared_error(y_true=[1], y_pred=[2], sample_weight=[1], squared=False)",
    "literal dictionary": "mse([1], [2], **{'squared': False})",
    "private module": "from sklearn.metrics._regression import mean_squared_error as p\np([1], [2], squared=False)",
    "import after the function": "def work():\n    return late([1], [2], squared=False)\n"
                                 "from sklearn.metrics import mean_squared_error as late",
    "repeated import": "from sklearn.metrics import mean_squared_error as mse\nmse([1], [2], squared=False)",
    "lambda": "score = lambda a, b: mse(a, b, squared=False)",
    "default argument value": "def work(score=mse([1], [2], squared=False)):\n    pass",
    "class body": "class A:\n    value = mse([1], [2], squared=False)",
    "method": "class A:\n    def work(self):\n        return mse([1], [2], squared=False)",
    "comprehension": "[mse(a, b, squared=False) for a, b in []]",
    "guarded import": "try:\n    from sklearn.metrics import mean_squared_error as g\nexcept ImportError:\n    raise\n"
                      "g([1], [2], squared=False)",
    "nested in an unknown call": "print(mse([1], [2], squared=False))",
    "inside a comparison": "if unknown(mse([1], [2], squared=False)) > 1:\n    pass",
    "missing keyword": "KMeans(n_clusters=3).fit([[1]])",
    "class function": "from sklearn.metrics import DetCurveDisplay as D\nD.from_predictions([0], [1], name='a')",
    "loop": "for seed in range(3):\n    KMeans(random_state=seed)",
    "partial of a scorer": "s = partial(make_scorer, squared=False)\ns(mean_squared_error)",
    "partial of a partial of a scorer": "partial(partial(make_scorer, squared=True), squared=False)(score_func=mse)",
    "async function": "async def work():\n    mse([1], [2], squared=False)",
    "async loop": "async def work():\n    async for a in b:\n        mse([1], [2], squared=False)",
    "async context": "async def work():\n    async with a:\n        mse([1], [2], squared=False)",
    "exception group": "try:\n    pass\nexcept* ValueError:\n    mse([1], [2], squared=False)",
    "finally": "try:\n    pass\nfinally:\n    mse([1], [2], squared=False)",
    "else of a try": "try:\n    pass\nexcept ValueError:\n    pass\nelse:\n    mse([1], [2], squared=False)",
    "else of a for loop": "for a in b:\n    pass\nelse:\n    mse([1], [2], squared=False)",
    "else of a while loop": "while a:\n    pass\nelse:\n    mse([1], [2], squared=False)",
    "match guard": "match a:\n    case 1 if mse([1], [2], squared=False):\n        pass",
    "comprehension condition": "[a for a in b if mse([1], [2], squared=False)]",
    "keyword-only default": "def work(*, score=mse([1], [2], squared=False)):\n    pass",
    "class keyword": "class A(metaclass=mse([1], [2], squared=False)):\n    pass",
}
# Each code block must give the reason, and no finding.
UNDECIDED = {
    "getattr": ("getattr(sklearn.metrics, 'mean_squared_error')([1], [2], squared=False)", "dynamic_lookup"),
    "getattr with a computed name": ("getattr(metrics, name)([1], [2], squared=False)", "dynamic_lookup"),
    "getattr on an unknown object": ("getattr(module, 'mean_squared_error')([1], [2])", "dynamic_lookup"),
    "module dictionary": ("metrics.__dict__[name]([1], [2], squared=False)", "dynamic_lookup"),
    "module passed on": ("work(metrics)", "dynamic_lookup"),
    "import by name": ("import importlib\nimportlib.import_module('sklearn.metrics')", "dynamic_lookup"),
    "alias assigned twice": ("f = mse\nf = other\nf([1], [2], squared=False)", "unresolved_name"),
    "alias assigned in a branch": ("f = other\nif flag:\n    f = mse\nf([1], [2], squared=False)", "unresolved_name"),
    "alias assigned later in a loop": ("f = other\nfor _ in range(2):\n    f([1], [2], squared=False)\n    f = mse",
                                       "unresolved_name"),
    "conditional import": ("if flag:\n    from sklearn.metrics import mean_squared_error as g\n"
                           "g([1], [2], squared=False)", "unresolved_name"),
    "fallback import": ("try:\n    from sklearn.metrics import mean_squared_error as g\nexcept ImportError:\n"
                        "    from other import error as g\ng([1], [2], squared=False)", "unresolved_name"),
    "global name": ("def change():\n    global mse\n    mse = other\nmse([1], [2], squared=False)", "unresolved_name"),
    "replaced library function": ("metrics.mean_squared_error = other\nmetrics.mean_squared_error([1], [2], squared=False)",
                                  "unresolved_name"),
    "star import over a name": ("from helpers import *\nmse([1], [2], squared=False)", "unresolved_name"),
    "list": ("[mse][0]([1], [2], squared=False)", "indirect_reference"),
    "dictionary": ("table = {'mse': mse}\ntable['mse']([1], [2], squared=False)", "indirect_reference"),
    "passed to a function": ("run(mse, squared=False)", "indirect_reference"),
    "passed inside a condition": ("if run(mse) == 3:\n    pass", "indirect_reference"),
    "returned": ("def pick():\n    return mse", "indirect_reference"),
    "default argument": ("def work(metric=mse):\n    return metric([1], [2], squared=False)", "indirect_reference"),
    "instance attribute": ("model.metric = mse\nmodel.metric([1], [2], squared=False)", "indirect_reference"),
    "class attribute": ("class A:\n    metric = mse", "indirect_reference"),
    "class attribute with two names": ("class A:\n    first = second = mse", "indirect_reference"),
    "module as a class attribute": ("class A:\n    m = metrics\n    def work(self):\n"
                                    "        return self.m.mean_squared_error([1], [2], squared=False)", "dynamic_lookup"),
    "module imported in a class": ("class A:\n    from sklearn import metrics", "dynamic_lookup"),
    "module kept in a global name": ("def load():\n    global M\n    M = sklearn.metrics\n"
                                     "def work():\n    return M.mean_squared_error([1], [2], squared=False)", "dynamic_lookup"),
    "module kept in an outer name": ("def outer():\n    m = None\n    def load():\n        nonlocal m\n        m = metrics\n"
                                     "    return m.mean_squared_error([1], [2], squared=False)", "dynamic_lookup"),
    "subclass": ("class Mine(KMeans):\n    pass", "indirect_reference"),
    "class made with type()": ("type('Mine', (KMeans,), {})", "indirect_reference"),
    "constructor of a class": ("KMeans.__init__(model, 3)", "indirect_reference"),
    "loop over functions": ("for f in (mse, other):\n    f([1], [2], squared=False)", "indirect_reference"),
    "class with a class function passed on": ("from sklearn.metrics import DetCurveDisplay\nrun(DetCurveDisplay)",
                                              "indirect_reference"),
    "partial passed on": ("run(partial(mse, squared=False))", "dynamic_arguments"),
    "partial without arguments passed on": ("run(partial(mse))", "dynamic_arguments"),
    "partial of a class passed on": ("run(partial(KMeans))", "dynamic_arguments"),
    "partial stored and never called": ("f = partial(mse, squared=False)", "dynamic_arguments"),
    "expanded keywords": ("mse([1], [2], **options)", "dynamic_arguments"),
    "expanded keywords and a default": ("KMeans(3, **options)", "dynamic_arguments"),
    "expanded positions and a default": ("KMeans(*options)", "dynamic_arguments"),
    "scorer with expanded keywords": ("make_scorer(mse, **options)", "dynamic_arguments"),
    "computed value": ("mse([1], [2], squared=flag)", "dynamic_value"),
}
QUIET = {
    "same names from elsewhere": "from other import mean_squared_error, KMeans\nmean_squared_error([1], [2], squared=False)\nKMeans()",
    "local definition": "def mean_squared_error(a, b, squared=True):\n    return 0\nmean_squared_error([1], [2], squared=False)",
    "parameter": "from sklearn.cluster import KMeans\ndef work(KMeans):\n    return KMeans()",
    "comprehension variable": "from sklearn.cluster import KMeans\n[KMeans() for KMeans in []]\n[lambda: KMeans() for KMeans in []]",
    "relative import": "from .metrics import mean_squared_error\nmean_squared_error([1], [2], squared=False)",
    "unrelated getattr": "getattr(thing, 'mean_squared_error')\ngetattr(thing, name)",
    "inspection": "from sklearn.cluster import KMeans\nisinstance(x, (int, KMeans))\ntype(x) is KMeans\n"
                  "def f(m: KMeans) -> KMeans: ...\nKMeans\nm: KMeans\nKMeans.__name__",
    "unmet conditions": "from sklearn.cluster import KMeans\nfrom sklearn.metrics import mean_squared_error as m\n"
                        "KMeans(n_init=10)\nm([1], [2])\nm([1], [2], squared=True)\nm([1], [2], squared=0)\n"
                        "from sklearn.metrics import make_scorer\nmake_scorer(m, greater_is_better=False)",
    "module import": "import sklearn.metrics as m\nimport sklearn\nfrom sklearn import metrics\n"
                     "def work():\n    from sklearn import cluster\n    return cluster.DBSCAN()",
    "other library functions": "from sklearn.metrics import accuracy_score\naccuracy_score([1], [1])\nrun(accuracy_score)",
}


class CatalogScanCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, text, name: str = "case.py") -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
        return path

    def notebook(self, *cells, name: str = "case.ipynb", **extra) -> Path:
        cells = [cell if isinstance(cell, dict) else {"cell_type": "code", "source": cell} for cell in cells]
        return self.write(json.dumps({"nbformat": 4, "cells": cells, **extra}), name)

    def check(self, catalog: Catalog = CATALOG, limits: ScanLimits = ScanLimits()):
        return check_path(self.root, catalog, "1.3.2", "1.8.0", limits)

    def places(self, result) -> list[tuple]:
        return [(item.cell, item.line, item.column, item.entry_id) for item in result.findings]

    def reasons(self, result) -> list[str]:
        return [item.reason for item in result.not_analysed]


class FormTests(CatalogScanCase):
    def test_resolved_forms(self):
        for name, code in RESOLVED.items():
            with self.subTest(name=name):
                self.write(IMPORTS + code + "\n")
                result = self.check()
                self.assertEqual((len(result.findings), result.not_analysed, result.status), (1, (), "complete"))
                self.assertGreaterEqual(result.findings[0].line, FIRST)

    def test_undecided_forms_are_visible(self):
        for name, (code, reason) in UNDECIDED.items():
            with self.subTest(name=name):
                self.write(IMPORTS + code + "\n")
                result = self.check()
                self.assertEqual(self.reasons(result), [reason])
                self.assertEqual((result.findings, result.status, result.exit_code), ((), "complete", 3))
                self.assertGreaterEqual(result.not_analysed[0].line, FIRST)

    def test_unrelated_code_is_quiet(self):
        for name, code in QUIET.items():
            with self.subTest(name=name):
                self.write(code + "\n")
                result = self.check()
                self.assertEqual((result.findings, result.not_analysed, result.exit_code), ((), (), 0))

    def test_star_import_and_undefined_names(self):
        for code in ("from sklearn.metrics import *\n", "from helpers import *\n", ""):
            with self.subTest(code=code):
                self.write(code + "mean_squared_error([1], [2], squared=False)\n")
                item, = self.check().not_analysed
                self.assertEqual((item.reason, item.symbol), ("unresolved_name", MSE))

    def test_earlier_call_of_a_reassigned_alias_is_resolved(self):
        self.write(IMPORTS + "f = mse\nf([1], [2], squared=False)\nf = other\nf([1], [2], squared=False)\n")
        result = self.check()
        self.assertEqual([item.line for item in result.findings], [FIRST + 1])
        self.assertEqual([(item.line, item.reason) for item in result.not_analysed], [(FIRST + 3, "unresolved_name")])

    def test_partial_positions_add_up(self):
        self.write("from functools import partial\nfrom sklearn.neural_network import MLPRegressor as M\n"
                   "f = partial(M, hidden_layer_sizes=(5,))\nf()\ng = partial(M, (5,))\ng('poisson')\n")
        self.assertEqual([(item.line, item.entry_id) for item in self.check().findings],
                         [(6, "layers-by-position"), (6, "loss-position")])

    def test_open_partial_still_proves_a_present_argument(self):
        present = entry("squared-present", MSE, "squared", condition("squared", "present"))
        self.write(IMPORTS + "run(partial(mse, squared=flag))\n")
        result = self.check(catalog(present))
        self.assertEqual(len(result.findings), 1)

    def test_default_scan_is_unchanged_by_the_new_forms(self):
        self.write(IMPORTS + "f = mse\nf([1], [2], squared=False)\nmake_scorer(mse, squared=False)\n")
        self.notebook("from sklearn.metrics import mean_squared_error as m\nm([1], [2], squared=False)")
        result = scan(self.root)
        self.assertEqual((result.calls, result.diagnostics, result.coverage.files_considered), ([], [], 1))

    def test_data_keywords_option(self):
        self.write(IMPORTS + "mse(y_true=a, y_pred=b, squared=False)\nmse(a, y_pred=b, sample_weight=w)\n"
                             "mse(a, b, y_pred=b)\nmse(y_pred=b)\nmse(a, b, other=1)\n")
        old = [(call.positional_count, call.unsupported_keywords) for call in scan(self.root).calls]
        new = [(call.positional_count, call.unsupported_keywords) for call in scan(self.root, data_keywords=True).calls]
        self.assertEqual(old, [(0, 2), (1, 2), (2, 1), (0, 1), (2, 1)])
        self.assertEqual(new, [(2, 0), (2, 0), (2, 1), (0, 1), (2, 1)])


class NotebookTests(CatalogScanCase):
    CALL = "mse([1], [2], squared=False)"
    IMPORT = "from sklearn.metrics import mean_squared_error as mse\n"

    def test_names_flow_between_cells(self):
        self.notebook({"cell_type": "markdown", "source": ["# Title"]}, self.IMPORT + "f = mse", ["\n", "x = 1\n",
                      "f([1], [2], squared=False)"], "def late():\n    return " + self.CALL)
        result = self.check()
        self.assertEqual(self.places(result), [(3, 3, 1, "squared-false"), (4, 2, 12, "squared-false")])
        self.assertEqual((result.coverage.notebooks_inspected, result.coverage.cells_inspected,
                          result.coverage.files_inspected), (1, 3, 1))

    def test_commands_keep_lines_and_columns(self):
        self.notebook("%matplotlib inline\n!pip install 'it\nfiles = !ls\n" + self.IMPORT + "mse?\n?mse\nif True:\n    %cd ..\n"
                      "text = '''\n%not a command\n'''\nrest = (7\n  % 4)\n!echo a \\\n  b\n" + self.CALL + "\n"
                      "%time score = " + self.CALL + "\n%timeit -n 10 -r3 " + self.CALL,
                      "%%time\n" + self.CALL)
        result = self.check()
        self.assertEqual(self.places(result), [(1, 16, 1, "squared-false"), (1, 17, 15, "squared-false"),
                                               (1, 18, 19, "squared-false"), (2, 2, 1, "squared-false")])
        self.assertEqual((result.status, result.not_analysed), ("complete", ()))

    def test_commands_that_name_a_relevant_function_are_visible(self):
        self.notebook("%%writefile case.py\n" + self.IMPORT + self.CALL, "%%bash\necho hello", "x = 1\n%run -c mean_squared_error")
        result = self.check()
        self.assertEqual([(item.cell, item.line, item.reason) for item in result.not_analysed],
                         [(1, 1, "notebook_cell"), (3, 2, "notebook_cell")])
        self.assertEqual((result.findings, result.exit_code), ((), 3))

    def test_broken_cell_does_not_hide_the_others(self):
        self.notebook(self.IMPORT, "x = 1\ndef (", self.CALL)
        result = self.check()
        self.assertEqual(self.places(result), [(3, 1, 1, "squared-false")])
        self.assertEqual([(item.cell, item.line, item.reason) for item in result.not_analysed], [(2, 2, "notebook_cell")])
        self.assertEqual(result.status, "partial")

    def test_repeated_imports_stay_certain(self):
        self.notebook(self.IMPORT, self.IMPORT, "def work():\n    return " + self.CALL)
        self.assertEqual(self.places(self.check()), [(3, 2, 12, "squared-false")])

    def test_name_used_in_an_earlier_cell_than_its_import(self):
        self.notebook(self.CALL, "f([1], [2], squared=False)\nf = mse", self.IMPORT, "x = unknown\ny = later\nlater = 1")
        result = self.check()
        self.assertEqual([(item.cell, item.line, item.reason) for item in result.not_analysed],
                         [(1, 1, "unresolved_name"), (2, 1, "unresolved_name")])
        self.assertEqual(result.findings, ())

    def test_older_format_and_other_languages(self):
        cells = [{"cell_type": "code", "input": [self.IMPORT, self.CALL]}]
        self.write(json.dumps({"nbformat": 3, "worksheets": [{"cells": cells}]}), "old.ipynb")
        self.notebook("x <- 1", name="r.ipynb", metadata={"kernelspec": {"language": "R"}})
        result = self.check()
        self.assertEqual((len(result.findings), result.not_analysed), (1, ()))

    def test_python_under_another_name_is_read(self):
        for number, name in enumerate(("pyspark", "sage", "sagemath", "ipython3")):
            self.notebook(self.IMPORT + self.CALL, name=f"{number}.ipynb", metadata={"language_info": {"name": name}})
        result = self.check()
        self.assertEqual((len(result.findings), result.not_analysed), (4, ()))

    def test_a_cell_of_another_language_that_names_a_function_is_listed(self):
        for name in ("R", "scala"):
            with self.subTest(name=name):
                self.notebook("x <- 1", "%python\n" + self.IMPORT + self.CALL, {"cell_type": "markdown", "source": "KMeans"},
                              "library(reticulate); s <- import('sklearn')",
                              metadata={"language_info": {"name": name}})
                result = self.check()
                self.assertEqual([(item.cell, item.reason) for item in result.not_analysed],
                                 [(2, "notebook_cell"), (4, "notebook_cell")])
                self.assertEqual((result.findings, result.exit_code), ((), 3))

    def test_a_command_with_another_name_of_a_function_is_listed(self):
        self.notebook("from sklearn.preprocessing import OneHotEncoder as E\nimport sklearn.metrics as sm\nF = E",
                      "%%snakeviz\nE(sparse=False)", "%lprun -f f sm.mean_squared_error(a, b)", "%lprun F()", "%time x = 1\n%matplotlib inline")
        self.assertEqual([(item.cell, item.reason) for item in self.check().not_analysed],
                         [(2, "notebook_cell"), (3, "notebook_cell"), (4, "notebook_cell")])

    def test_invalid_notebooks_are_reported(self):
        for text in ("{", "[]", "{}", '{"cells": {}}', '{"cells": null}', '{"cells": 3}', '{"worksheets": [1]}',
                     '{"cells": [], "metadata": 3}', '{"cells": [], "metadata": {"language_info": {"name": 1}}}',
                     "[" * 50_000, '{"cells": ' + "9" * 6000 + "}", b"\xff\xfe\x00"):
            with self.subTest(text=text[:40]):
                self.write(text, "case.ipynb")
                result = self.check()
                self.assertEqual((result.status, self.reasons(result)), ("failed", ["unreadable_file"]))

    def test_wrong_cell_types_and_enormous_counts(self):
        wrong = [3, None, {}, {"cell_type": 1}, {"cell_type": "code"}, {"cell_type": "code", "source": [1]},
                 {"cell_type": "code", "source": "\ud800"}]
        self.notebook(*[{"cell_type": "code", "source": self.IMPORT + self.CALL}],
                      *[cell if isinstance(cell, dict) else {"cell_type": cell} for cell in wrong])
        result = self.check()
        self.assertEqual(len(result.findings), 1)
        self.assertEqual(self.reasons(result), ["notebook_cell", "notebook_cell"])
        self.write(json.dumps({"cells": [3] * 60_000}), "case.ipynb")
        self.assertEqual(self.reasons(self.check()), ["scan_limit"])


if __name__ == "__main__":
    unittest.main()
