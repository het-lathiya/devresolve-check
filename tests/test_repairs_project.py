"""What the rest of a project does with a compared call: other files, the version, random numbers and result types."""

from importlib import import_module
from importlib.util import find_spec
from inspect import signature
import os
from pathlib import Path
import re
import subprocess
import unittest

from devresolve.evidence import DRAWING, DRAWING_ELSEWHERE, LOST
from devresolve.uses import FLOATS
from tests.test_repairs import BOOST, ENCODER, KMEANS, MSE, RMSE, PairCase

ROOT = Path(__file__).resolve().parents[1]
CALL = "m = KMeans(3, random_state=0)\n"


def edited(text: str) -> str:
    """The repair of every KMeans call that leaves n_init out."""
    return re.sub(r"(\bKMeans\([^\n]*?)random_state=", r"\1n_init=10, random_state=", text).replace(
        "KMeans(3)", "KMeans(3, n_init=10)")


class ProjectCase(PairCase):
    def repaired(self, code: str | dict[str, str]) -> set[str]:
        """The answers for a project in which only the KMeans calls were repaired."""
        files = {"m.py": code} if isinstance(code, str) else code
        return set(self.answers(files, {name: edited(text) for name, text in files.items()}))

    def rows(self, expected: str, *projects: str | dict[str, str]):
        for project in projects:
            with self.subTest(project=project):
                found = self.repaired(project)
                self.assertIn(expected, found)
                self.assertEqual("preserved" in found, expected == "preserved")


class ResultTypeTests(ProjectCase):
    """The metric gives numpy.float64 on 1.3.2 and float on 1.8.0. The value is the same."""

    def rmse(self, code: str, **files: str) -> set[str]:
        old = MSE + code.replace("RMSE", "mean_squared_error(y, p, squared=False)")
        new = RMSE + code.replace("RMSE", "root_mean_squared_error(y, p)")
        others = {f"{name}.py": text for name, text in files.items()}
        return set(self.answers({"m.py": old, **others}, {"m.py": new, **others}))

    def test_what_a_float_cannot_do(self):
        for code in ("e = RMSE\nprint(e.round(3))\n", "print(RMSE.item())\n", "e = RMSE\ne = e.astype('float32')\n",
                     "w = 1 / RMSE\n", "w = RMSE ** -1\n", "w = a // RMSE\n", "w = RMSE / b\n",
                     "e = RMSE\nw = e * [1, 2]\n",
                     "def f():\n    return RMSE\nf().round(2)\n", "def f():\n    return RMSE\nx = 1 / f()\n",
                     "f = lambda y, p: RMSE\nprint(f(y, p).round(2))\n",
                     "class A:\n    def run(self):\n        self.e = RMSE\n    def show(self):\n        return self.e.item()\n",
                     "class A:\n    @property\n    def e(self):\n        return RMSE\nprint(A().e.round(1))\n",
                     "all_ = []\nall_.append(RMSE)\nprint(all_[0].round(2))\n",
                     "r = {'e': RMSE}\nprint(r['e'].round(2))\n",
                     "r = {}\nr['e'] = RMSE\nfor e in r.values():\n    print(e.round(2))\n",
                     "def show(e):\n    print(e.round(2))\nshow(RMSE)\n",
                     "def show(e):\n    print(e.round(2))\nshow(e=RMSE)\n",
                     "e = round(RMSE, 5)\nprint(e.item())\n", "e = max(RMSE, 0)\nprint(e.item())\n",
                     "good = RMSE < 3\nprint(good is True)\n",
                     "print((RMSE < 3).sum())\n", "print(isinstance(RMSE, np.floating))\n",
                     "print(type(RMSE).__name__)\n",
                     "print(getattr(RMSE, 'round')(2))\n", "report(RMSE)\n"):
            with self.subTest(code=code):
                found = self.rmse(code)
                self.assertEqual(found, {"result_type"})

    def test_what_both_can_do(self):
        for code in ("e = RMSE\nprint(round(e, 3), f'{e:.2f}', '%.1f' % e, '{:.3f}'.format(e))\n",
                     "return_ = float(RMSE)\n",
                     "def f():\n    return RMSE\n", "def f():\n    return RMSE\nprint(f())\n",
                     "if RMSE < 3:\n    print('good')\n",
                     "e = RMSE\nprint(e / 2, e * 100, e - 1, -e)\n", "e = np.round(RMSE, 3)\nprint(e.item())\n",
                     "import numpy as np\ne = np.round(RMSE, 3)\nprint(e.item())\n",
                     "import math\ne = math.log(RMSE)\n",
                     "import pandas as pd\nt = pd.DataFrame({'e': [RMSE]})\n",
                     "import logging\nlogging.info('%s', RMSE)\n",
                     "best = min(RMSE, best)\n", "assert RMSE < 1\n",
                     "errors = []\nerrors.append(RMSE)\nprint(sum(errors))\n",
                     "import json\nprint(json.dumps({'e': RMSE}))\n"):
            with self.subTest(code=code):
                unknown = "np.round" in code and "import" not in code
                self.assertEqual(self.rmse(code), {"result_type"} if unknown else {"preserved"})

    def test_other_files(self):
        code = "def rmse(y, p):\n    return RMSE\n"
        self.assertEqual(self.rmse(code, use="from m import rmse\nprint(rmse(a, b).round(2))\n"), {"result_type"})
        self.assertEqual(self.rmse(code, use="from m import rmse as r\nprint(1 / r(a, b))\n"), {"result_type"})
        self.assertEqual(self.rmse(code, use="import m\nprint(m.rmse(a, b).round(2))\n"), {"result_type"})
        self.assertEqual(self.rmse(code, use="from m import *\nprint(rmse(a, b).round(2))\n"), {"result_type"})
        self.assertEqual(self.rmse(code, use="from m import rmse\nprint(round(rmse(a, b), 2))\n"), {"preserved"})
        self.assertEqual(self.rmse(code, use="from other import rmse\nprint(rmse(a, b).round(2))\n"), {"preserved"})

    def test_a_call_that_was_not_edited(self):
        """It has no entry, so it would only be counted."""
        for code, expected in (("print(mean_squared_error(y, p).round(3))\n", {"result_type"}),
                               ("print(round(mean_squared_error(y, p), 3))\n", set()),
                               ("e = mean_squared_error(y, p, multioutput='raw_values')\nprint(e.round(3))\n", set())):
            self.assertEqual(set(self.answers(MSE + code, MSE + code)), expected)

    def test_scores_and_scorers(self):
        code = "from sklearn.svm import LinearSVC\nm = LinearSVC(loss='hinge', random_state=0).fit(X, y)\n"
        self.assertEqual(self.answers(code + "print(m.score(X, y))\n", code + "print(m.score(X, y))\n"), ["preserved"])
        code += "print(m.score(X, y).round(2))\n"
        self.assertEqual(self.answers(code, code), ["result_type"])
        head = "from sklearn.metrics import make_scorer, mean_squared_error\ns = make_scorer(mean_squared_error)\n"
        self.assertEqual(self.answers(*[head + "print(s(m, X, y))\n"] * 2), [])
        self.assertEqual(set(self.answers(*[head + "print(s(m, X, y).round(2))\n"] * 2)), {"result_type"})

    @unittest.skipUnless(os.environ.get("DEVRESOLVE_DIFFERENTIAL_TEST") == "1", "needs both comparison environments")
    def test_the_types_on_both_versions(self):
        """fowlkes_mallows_score and entropy give the float 0.0 on 1.3.2 for some data, so the groups here overlap."""
        code = ("import warnings; warnings.simplefilter('ignore')\nfrom importlib import import_module\nfor name in %r:\n"
                "    m, _, n = name.rpartition('.')\n    f = getattr(import_module(m), n, None)\n"
                "    a = ([0, 0, 1, 1],) if n == 'entropy' else ([0, 0, 1, 1], [0, 0, 0, 1])\n"
                "    if f is not None: print(name, type(f(*a)).__name__)\n") % sorted(FLOATS)
        found = []
        for version in ("sk132", "sk180"):
            python = ROOT / ".local" / "envs" / version / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            done = subprocess.run([str(python), "-I", "-c", code], capture_output=True, text=True, timeout=300,
                                  check=True)
            found.append(dict(line.split() for line in done.stdout.splitlines()))
        self.assertEqual((set(found[0].values()), set(found[1].values())), ({"float64"}, {"float"}))
        self.assertEqual(found[1].keys(), FLOATS)


class NameTests(ProjectCase):
    """The repair renames an import, and something in the project still asks this file for the old name."""

    OLD = MSE + "def rmse(y, p):\n    return mean_squared_error(y, p, squared=False)\n"
    NEW = RMSE + "def rmse(y, p):\n    return root_mean_squared_error(y, p)\n"

    def with_file(self, text: str) -> set[str]:
        return set(self.answers({"pkg/m.py": self.OLD, "use.py": text}, {"pkg/m.py": self.NEW, "use.py": text}))

    def test_the_old_name_is_still_needed(self):
        for text in ("from pkg.m import mean_squared_error\n", "from pkg.m import mean_squared_error as mse\n",
                     "import pkg.m\npkg.m.mean_squared_error(a, b)\n",
                     "from pkg import m\nprint(m.mean_squared_error)\n",
                     "import pkg.m as other\nother.mean_squared_error(a, b)\n",
                     "from pkg import m\npatch.object(m, 'mean_squared_error')\n",
                     "from pkg import m\nf = getattr(m, 'mean_squared_error')\n",
                     "from pkg.m import *\nprint(mean_squared_error(a, b))\n", "eval('mean_squared_error(a, b)')\n"):
            with self.subTest(text=text):
                self.assertEqual(self.with_file(text), {"name_still_used"})
        # The scan reads this text as a replaced function already.
        self.assertEqual(self.with_file("patch('pkg.m.mean_squared_error')\n"), {"changed_elsewhere"})
        tail = "__all__ = ['rmse', 'mean_squared_error']\n"
        self.assertEqual(self.answers(self.OLD + tail, self.NEW + tail), ["name_still_used"])
        tail = "def mse(y, p):\n    return mean_squared_error(y, p)\n"
        self.assertNotIn("preserved", self.answers(self.OLD + tail, self.NEW + tail))

    def test_a_name_that_is_looked_up_in_a_table(self):
        look = "import pkg.m as m\nfor name in ('rmse', 'mean_squared_error'):\n    print({})\n"
        for text in (look.format("getattr(m, name)"), look.format("vars(m)[name]"), look.format("m.__dict__[name]"),
                     "import pkg.m as m\nprint(getattr(m, f'{kind}_squared_error'))\n"):
            with self.subTest(text=text):
                self.assertEqual(self.with_file(text), {"name_still_used"})

    def test_the_name_is_only_a_word(self):
        for text in ("from pkg.m import rmse\nprint('mean_squared_error', rmse(a, b))\n",
                     "'''Uses mean_squared_error(y, p).'''\n",
                     "from sklearn.metrics import mean_squared_error\nmean_squared_error(a, b)\n",
                     "import sklearn.metrics\nsklearn.metrics.mean_squared_error(a, b)\n",
                     "log({'mean_squared_error': 1})\n"):
            with self.subTest(text=text):
                self.assertEqual(self.with_file(text), {"preserved"})

    def test_an_imported_file_is_gone(self):
        old = {"m.py": KMEANS + "from h import X\n" + CALL, "h.py": "X = 1\n"}
        new = {"m.py": edited(old["m.py"])}
        self.assertEqual(self.answers(old, new), ["cannot_run"])
        self.assertEqual(self.answers(old, {**new, "h/__init__.py": "X = 1\n"}), ["preserved"])


class VersionTests(ProjectCase):
    HEAD = KMEANS + "import sklearn\n"

    def test_the_answer_depends_on_the_version(self):
        call = "m = KMeans(k, random_state=0)\n"
        ask = "k = 5 if {} else 3\n" + call
        self.rows("version_dependent", *(self.HEAD + ask.format(text) for text in (
            "sklearn.__version__ >= '1.4'", "getattr(sklearn, '__version__') >= '1.4'",
            "vars(sklearn)['__version__'] > '1.4'",
            "Version(sklearn.__version__) >= Version('1.4')", "sklearn.__version__.startswith('1.8')",
            "tuple(map(int, sklearn.__version__.split('.')[:2])) >= (1, 4)", "hasattr(sklearn, 'frozen')",
            "'squared' in inspect.signature(sklearn.metrics.mean_squared_error).parameters",
            "'frozen' in dir(sklearn)", "attrgetter('__version__')(sklearn) > '1.4'")),
            self.HEAD + "sk = sklearn\n" + ask.format("sk.__version__ > '1.4'"),
            KMEANS + "import sys\n" + ask.format("sys.modules['sklearn'].__version__ > '1.4'"),
            KMEANS + "from importlib import metadata\n" + ask.format("metadata.version('scikit-learn') > '1.4'"),
            KMEANS + "import importlib.metadata\n" + ask.format("importlib.metadata.version('scikit-learn') > '1.4'"),
            KMEANS + "from importlib.metadata import version as v\nNAME = 'scikit-learn'\n" + ask.format("v(NAME) > '1.4'"),
            KMEANS + "from importlib.metadata import version as v\ndef f(name):\n    k = v(name)\n    return KMeans(k, random_state=0)\n",
            KMEANS + "import pkgutil\n" + ask.format("pkgutil.find_loader('sklearn.frozen')"),
            KMEANS + "try:\n    from sklearn.frozen import FrozenEstimator\n    k = 5\nexcept ImportError:\n    k = 3\n" + call,
            KMEANS + "from sklearn.preprocessing import OneHotEncoder\ntry:\n    OneHotEncoder(sparse=True)\n    k = 5\n"
                     "except TypeError:\n    k = 3\n" + call)

    def test_the_call_runs_on_one_version_only(self):
        new = "sklearn.__version__ >= '1.4'"
        self.rows("version_dependent", *(self.HEAD + text for text in (
            f"assert not {new}\n" + CALL, f"if {new}:\n    raise SystemExit\n" + CALL,
            f"if {new}:\n    import sys\n    sys.exit(1)\n" + CALL,
            f"{new} and exit()\n" + CALL, f"def check():\n    if {new}:\n        raise RuntimeError\ncheck()\n" + CALL,
            f"def f():\n    if {new}:\n        return None\n    return KMeans(3, random_state=0)\n",
            f"def f():\n    return KMeans(3, random_state=0)\nif {new}:\n    f()\n",
            f"def g():\n    return f()\ndef f():\n    return KMeans(3, random_state=0)\nif {new}:\n    g()\n",
            f"def f(k):\n    return KMeans(k, random_state=0)\nf({new})\n",
            f"@skip({new})\ndef f():\n    return KMeans(3, random_state=0)\n")))

    def test_other_files(self):
        compat = "import sklearn\nNEW = sklearn.__version__ >= '1.4'\ndef pick():\n    return 5 if NEW else 3\n"
        self.rows("version_dependent", *(
            {"compat.py": compat, "between.py": "from compat import NEW\nK = 5 if NEW else 3\n", "m.py": KMEANS + text}
            for text in ("from compat import NEW\nm = KMeans(5 if NEW else 3, random_state=0)\n",
                         "from compat import NEW as n\nm = KMeans(5 if n else 3, random_state=0)\n",
                         "import compat\nm = KMeans(5 if compat.NEW else 3, random_state=0)\n",
                         "from compat import *\nfrom sklearn.cluster import KMeans\nm = KMeans(5 if NEW else 3, random_state=0)\n",
                         "from compat import pick\nm = KMeans(pick(), random_state=0)\n",
                         "from between import K\nm = KMeans(K, random_state=0)\n",
                         "import between as b\nm = KMeans(b.K, random_state=0)\n")),
            {"m.py": KMEANS + "def f():\n    return KMeans(3, random_state=0)\n",
             "main.py": "import sklearn\nimport m\nassert sklearn.__version__ < '1.4'\nm.f()\n"})

    def test_the_version_does_not_matter(self):
        self.rows("preserved", *(self.HEAD + text for text in (
            "print(sklearn.__version__)\n" + CALL, "assert sklearn.__version__ >= '1.0'\n" + CALL,
            "assert '0.24' < sklearn.__version__\n" + CALL,
            "if Version(sklearn.__version__) < Version('1.2'):\n    raise RuntimeError\n" + CALL)),
            KMEANS + "import numpy\nk = 5 if numpy.__version__ > '2' else 3\nm = KMeans(k, random_state=0)\n",
            KMEANS + "from importlib.metadata import version\nk = 5 if version('numpy') > '2' else 3\nm = KMeans(k, random_state=0)\n",
            KMEANS + "try:\n    from sklearn.cluster import KMeans\nexcept ImportError:\n    raise SystemExit('install')\n" + CALL,
            KMEANS + "try:\n    import tqdm\nexcept ImportError:\n    tqdm = None\n" + CALL,
            {"compat.py": "import sklearn\nNEW = sklearn.__version__ >= '1.4'\nSIZE = 3\n",
             "m.py": KMEANS + "from compat import SIZE\nm = KMeans(SIZE, random_state=0)\n"})


class GroupTests(ProjectCase):
    """The short list of what may be done with a clustering. Everything else may need the numbers."""

    def test_uses(self):
        for text in ("m.labels_.tofile('a')\n", "for n in ('labels_', 'inertia_'):\n    print(getattr(m, n))\n",
                     "print(m)\nsave(X, m.labels_)\n", "np.savetxt('a', m.labels_)\n",
                     "df = df.assign(group=m.labels_)\n", "a, b = X, m.labels_\nprint(b[0])\n",
                     "print(f'{m.labels_}')\n",
                     "for k in range(1, 3):\n    print(X[m.labels_ == k])\n",
                     "for k in range(2):\n    print(X[m.labels_ == k])\n",
                     "for k in range(3):\n    print(X[m.labels_ == k])\n    break\n",
                     "for k in range(3):\n    print(k, X[m.labels_ == k])\n",
                     "names = iter('abc')\nfor k in range(3):\n    print(next(names), X[m.labels_ == k])\n",
                     "ids = [2, 0, 1]\nfor k in range(3):\n    print(X[ids == k], X[m.labels_ == k])\n",
                     "means = []\nfor k in range(3):\n    means.append(X[m.labels_ == k].mean())\n",
                     "print([X[m.labels_ == k] for k in range(3)][0:1], [m.labels_])\n",
                     "p = make_pipeline(m, other).fit(X, y)\n", "p = Pipeline([('km', m), ('clf', other)])\n",
                     "steps = [('km', m), ('clf', other)]\np = Pipeline(steps)\n", "u = FeatureUnion([('km', m)])\n",
                     "p = Pipeline([('scale', other), ('km', m)])\nprint(p.fit_predict(X)[0])\n",
                     "s = GridSearchCV(m, grid).fit(X)\nprint(s.best_estimator_.labels_[0])\n",
                     "print(vars(m)['labels_'])\n",
                     "dump(m, 'a')\nother = load('a')\nprint(other.labels_[0])\n", "print(m.predict(Z))\n"):
            with self.subTest(text=text):
                self.assertNotIn("preserved", self.repaired(KMEANS + CALL + text))

    def test_harmless(self):
        self.rows("preserved", *(KMEANS + CALL + text for text in (
            "m.fit(X)\n", "print(m.fit(X).inertia_)\n", "print(cross_val_score(m, X))\n",
            "print(m.score(X), m.n_clusters)\n",
            "p = make_pipeline(other, m).fit(X)\n", "p = Pipeline([('scale', other), ('km', m)]).fit(X)\n",
            "labels = m.fit_predict(X)\nprint(len(labels), labels.shape, silhouette_score(X, labels))\n",
            "models = [m]\nfor one in models:\n    print(one.fit(X).inertia_)\n", "dump(m, 'a')\n",
            "for k in np.unique(m.labels_):\n    print(X[m.labels_ == k].mean())\n",
            "print(len(np.unique(m.labels_)))\n",
            "for k in range(3):\n    print((m.labels_ == k).sum())\n")),
            KMEANS + "SIZE = 3\nm = KMeans(SIZE, random_state=0).fit(X)\nfor k in range(SIZE):\n    print(X[m.labels_ == k].mean())\n",
            KMEANS + "def f(X):\n    return KMeans(3, random_state=0).fit_predict(X)\n")

    def test_other_files(self):
        code = KMEANS + "def f(X):\n    return KMeans(3, random_state=0).fit(X)\n"
        for text, expected in (("print(m.f(X).labels_[0])\n", "group_numbers"),
                               ("print(m.f(X).inertia_)\n", "preserved"),
                               ("g = m.f(X)\nh = g\nprint(X[h.labels_ == 0])\n", "group_numbers"),
                               ("def show(model):\n    print(model.cluster_centers_[0])\nshow(m.f(X))\n",
                                "group_numbers")):
            self.rows(expected, {"m.py": code, "use.py": "import m\n" + text})
        self.rows("group_numbers", {"test_m.py": KMEANS + "import pytest\n@pytest.fixture\ndef fitted():\n"
                                                 "    return KMeans(3, random_state=0).fit(X)\n"
                                                 "def test_a(fitted):\n    assert fitted.labels_[0] == 0\n"})


class RandomTests(ProjectCase):
    PCA = "from sklearn.decomposition import PCA\n"

    def test_another_call_draws_from_the_same_numbers(self):
        self.rows("shared_random_state", *(KMEANS + self.PCA + text for text in (
            "rng = np.random.RandomState(0)\nPCA(2, random_state=rng)\nm = KMeans(3, random_state=rng)\n",
            "rng = np.random.RandomState(0)\nsame = rng\nPCA(2, random_state=same)\nm = KMeans(3, random_state=rng)\n",
            "def f(rng):\n    PCA(2, random_state=rng)\n    return KMeans(3, random_state=rng)\n",
            "def f(self):\n    PCA(2, random_state=self.rng)\n    return KMeans(3, random_state=self.rng)\n",
            "np.random.seed(0)\nPCA(2)\nm = KMeans(3)\n", "set_seed(0)\nPCA(2)\nm = KMeans(3)\n",
            "from numpy.random import seed\nseed(0)\nPCA(2, random_state=None)\nm = KMeans(3)\n")),
            {"m.py": KMEANS + "def f(rng):\n    return KMeans(3, random_state=rng)\n",
             "use.py": self.PCA + "import m\nrng = np.random.RandomState(0)\nPCA(2, random_state=rng)\nm.f(rng)\n"},
            {"start.py": "import numpy as np\nnp.random.seed(0)\n",
             "m.py": KMEANS + self.PCA + "PCA(2)\nm = KMeans(3)\n"})

    def test_own_numbers(self):
        self.rows("preserved", *(KMEANS + self.PCA + text for text in (
            "PCA(2, random_state=0)\nm = KMeans(3, random_state=0)\n",
            "SEED = 7\nPCA(2, random_state=SEED)\nm = KMeans(3, random_state=SEED)\n",
            "one = np.random.RandomState(0)\ntwo = np.random.RandomState(0)\nPCA(2, random_state=one)\nm = KMeans(3, random_state=two)\n",
            "np.random.seed(0)\nPCA(2)\nm = KMeans(3, random_state=0)\n", "PCA(2)\nm = KMeans(3)\n",
            "import random\nrandom.seed(0)\nPCA(2)\nm = KMeans(3)\n",
            "import torch\ntorch.manual_seed(0)\nPCA(2)\nm = KMeans(3)\n",
            "from sklearn.preprocessing import StandardScaler\nrng = np.random.RandomState(0)\nStandardScaler()\nm = KMeans(3, random_state=rng)\n")),
            {"conf.py": "SEED = 7\n", "m.py": KMEANS + self.PCA + "from conf import SEED\nPCA(2, random_state=SEED)\nm = KMeans(3, random_state=SEED)\n"})

    def test_a_seed_that_was_edited_in_another_file(self):
        code = KMEANS + "def f():\n    return KMeans(3)\n"
        for old, new in (("np.random.seed(0)", "np.random.seed(1)"),
                         ("SEED = 0\nnp.random.seed(SEED)", "SEED = 1\nnp.random.seed(SEED)"),
                         ("set_seed(0)", "set_seed(1)")):
            with self.subTest(new=new):
                head = "import numpy as np\nimport m\n"
                self.assertEqual(self.answers({"a.py": head + old + "\n", "m.py": code},
                                              {"a.py": head + new + "\n", "m.py": edited(code)}),
                                 ["changed_definition"])

    @unittest.skipUnless(find_spec("sklearn"), "scikit-learn is not installed")
    def test_the_lists_are_complete(self):
        """Every public name of the installed release that takes a random_state is on one of the two lists."""
        import sklearn.experimental.enable_halving_search_cv  # noqa: F401
        import sklearn.experimental.enable_iterative_imputer  # noqa: F401
        known = DRAWING_ELSEWHERE | {symbol.split(".")[2] for symbol in DRAWING}
        found = set()
        for module in ("cluster covariance datasets decomposition dummy ensemble feature_selection gaussian_process impute "
                       "inspection kernel_approximation linear_model manifold metrics mixture model_selection multiclass "
                       "multioutput neural_network preprocessing random_projection svm tree utils").split():
            package = import_module(f"sklearn.{module}")
            for name in getattr(package, "__all__", ()):
                try:
                    if "random_state" in signature(getattr(package, name)).parameters:
                        found.add(name)
                except (TypeError, ValueError):
                    continue
        self.assertEqual(found - known, set())


class MemberTests(ProjectCase):
    @unittest.skipUnless(find_spec("sklearn"), "scikit-learn is not installed")
    def test_members_that_are_gone(self):
        """Every listed member is gone from the installed release."""
        for symbol, names in LOST.items():
            module, _, name = symbol.rpartition(".")
            item = getattr(import_module(module), name)
            for member in names:
                with self.subTest(symbol=symbol, member=member):
                    if member == "predict(sample_weight)":
                        self.assertNotIn("sample_weight", signature(item.predict).parameters)
                    else:
                        self.assertFalse(hasattr(item, member) or member in signature(item).parameters)

    def test_reads_of_such_a_member(self):
        old, new = BOOST + "def make():\n    return AdaBoostClassifier(algorithm='SAMME', random_state=0)\n", (
            BOOST + "def make():\n    return AdaBoostClassifier(random_state=0)\n")
        for text, expected in (("print(m.make().base_estimator_)\n", "old_name_read"),
                               ("x = getattr(a, 'base_estimator_')\n", "old_name_read"),
                               ("KEEP = ['base_estimator_']\nx = [getattr(a, name) for name in KEEP]\n",
                                "old_name_read"),
                               ("def f(model):\n    return model.base_estimator_\n", "old_name_read"),
                               ("print(m.make().estimator_)\n", "preserved")):
            with self.subTest(text=text):
                self.assertEqual(self.answers({"m.py": old, "a.py": "import m\n" + text},
                                              {"m.py": new, "a.py": "import m\n" + text}), [expected])
        for text, expected in (("e = f\nprint(e.sparse)\n", "old_name_read"),
                               ("from scipy import sparse\nprint(sparse.eye(3))\n", "preserved"),
                               ("import scipy\nprint(scipy.sparse)\n", "preserved"),
                               ("print(e.get_params()['sparse'])\n", "changed_elsewhere")):
            with self.subTest(text=text):
                self.assertEqual(self.answers(ENCODER + "f = OneHotEncoder(sparse=False)\n" + text,
                                              ENCODER + "f = OneHotEncoder(sparse_output=False)\n" + text), [expected])
        self.rows("old_name_read", KMEANS + CALL + "p = m\np.predict(X, w)\n",
                  KMEANS + CALL + "p = m\np.predict(X, sample_weight=w)\n")

    def test_a_setting_that_is_read_back(self):
        self.rows("setting_read", *(KMEANS + CALL + text for text in (
            "print(m.n_init)\n", "save(m.get_params())\n", "print(vars(m))\n",
            "p = m\nif p.n_init == 'warn':\n    x = 1\n")))
        self.rows("preserved", KMEANS + CALL + "print(m.n_clusters)\n", KMEANS + CALL + "print(args.n_init)\n")


class ElsewhereTests(ProjectCase):
    def both(self, old: dict[str, str], new: dict[str, str]) -> set[str]:
        return set(self.answers(old, {name: edited(text) for name, text in new.items()}))

    def test_settings_in_another_file(self):
        code = KMEANS + "def make():\n    return KMeans(3, random_state=0)\n"
        self.rows("changed_elsewhere", *({"m.py": code, "use.py": "import m\n" + text} for text in (
            "m.make().set_params(init='random')\n", "search(m.make(), {'init': ['random']})\n",
            "k = m.make()\nk.init = 'random'\n",
            "setattr(m.make(), 'init', 'random')\n")))

    def test_a_value_that_another_file_now_sets(self):
        files = {"conf.py": "K = 3\n", "start.py": "import conf\nVALUE = 3\n",
                 "m.py": KMEANS + "import conf\nm = KMeans(conf.K, random_state=0)\n"}
        for line in ("conf.K = 5", "setattr(conf, 'K', 5)", "conf.__dict__['K'] = 5", "change(conf)",
                     "vars(conf).update(K=5)"):
            with self.subTest(line=line):
                self.assertEqual(self.both(files, {**files, "start.py": files["start.py"] + line + "\n"}),
                                 {"changed_definition"})
        old = {**files, "start.py": "import conf\nVALUE = 3\nconf.K = VALUE\n"}
        self.assertEqual(self.both(old, {**old, "start.py": "import conf\nVALUE = 5\nconf.K = VALUE\n"}),
                         {"changed_definition"})
        own = {**files, "conf.py": KMEANS + "K = 3\ndef f():\n    return KMeans(K, random_state=0)\n",
               "m.py": "x = 1\n"}
        self.assertEqual(self.both(own, {**own, "start.py": files["start.py"] + "conf.K = 5\n"}),
                         {"changed_definition"})
        self.assertEqual(self.both(files, {**files, "start.py": files["start.py"] + "print(conf)\n"}), {"preserved"})

    def test_code_that_runs_without_being_named(self):
        start = KMEANS + "class C:\n    def {}:\n        return 3\n    def f(self):\n        return KMeans(self.k, random_state=0)\n"
        for name in ("__getattr__(self, name)", "__getattribute__(self, name)", "__get__(self, a, b)",
                     "__call__(self)"):
            code = start.format(name)
            with self.subTest(name=name):
                self.assertEqual(self.both({"m.py": code}, {"m.py": code.replace("return 3", "return 5")}),
                                 {"changed_definition"})
        code = start.format("other(self)")
        self.assertEqual(self.both({"m.py": code}, {"m.py": code.replace("return 3", "return 5")}), {"preserved"})

    def test_what_decides_whether_the_call_runs(self):
        for code in (KMEANS + "ON = 3\nif ON == 3:\n    m = KMeans(3, random_state=0)\n",
                     KMEANS + "ON = 3\nfor i in range(ON):\n    m = KMeans(3, random_state=0)\n",
                     KMEANS + "ON = 3\n@wrap(ON)\ndef f():\n    return KMeans(3, random_state=0)\n"):
            with self.subTest(code=code):
                self.assertEqual(self.both({"m.py": code}, {"m.py": code.replace("ON = 3", "ON = 5")}),
                                 {"changed_definition"})

    def test_warnings(self):
        self.rows("warning_watched", *(KMEANS + text for text in (
            "with pytest.warns(FutureWarning):\n    m = KMeans(3, random_state=0)\n",
            "with warnings.catch_warnings(record=True) as seen:\n    m = KMeans(3, random_state=0)\n",
            "warnings.simplefilter('error')\n" + CALL)),
            {"m.py": KMEANS + "def f():\n    return KMeans(3, random_state=0)\n",
             "test_m.py": "import m\nclass T(TestCase):\n    def test(self):\n        with self.assertWarns(FutureWarning):\n            m.f()\n"})
        self.rows("preserved", KMEANS + "warnings.filterwarnings('ignore')\n" + CALL)


if __name__ == "__main__":
    unittest.main()
