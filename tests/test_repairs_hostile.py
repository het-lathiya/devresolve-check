"""Pairs that were written to fool the comparison, with the answers that are safe for them. No pair is run."""

import json
from time import perf_counter
import unittest

from devresolve.checker import check_path
from tests.test_repairs import FIXTURES, KMEANS, PairCase

HOSTILE = json.loads((FIXTURES / "hostile.json").read_text(encoding="utf-8"))["pairs"]
SECOND = json.loads((FIXTURES / "hostile_second.json").read_text(encoding="utf-8"))["pairs"]
THIRD = json.loads((FIXTURES / "hostile_third.json").read_text(encoding="utf-8"))["pairs"]
FOURTH = json.loads((FIXTURES / "hostile_fourth.json").read_text(encoding="utf-8"))["pairs"]
FIFTH = json.loads((FIXTURES / "hostile_fifth.json").read_text(encoding="utf-8"))["pairs"]
RANDOM = KMEANS + "m = KMeans(3, init='random')\n"


class HostileTests(PairCase):
    def test_every_answer_is_safe(self):
        self.assertEqual(len({pair["id"] for pair in HOSTILE}), 30)
        for pair in HOSTILE:
            with self.subTest(pair=pair["id"]):
                result = self.compare(pair["old"], pair["new"])
                self.assertLessEqual({item.status for item in result.pairs}, set(pair["safe"]), pair["why"])
                if pair["truth"] == "different":
                    self.assertNotEqual(result.exit_code, 0, pair["why"])

    def test_the_first_result_is_kept(self):
        """Four pairs were called preserved in the first run. They stay on record."""
        self.assertEqual([pair["id"] for pair in HOSTILE if not pair["first"]["safe"]],
                         ["default-set-after-the-call", "default-set-as-an-attribute", "default-set-by-a-search",
                          "default-patched"])

    def test_the_second_set(self):
        """In all of these pairs the behaviour differs. A pair that is still called preserved names its limit."""
        self.assertEqual((len({pair["id"] for pair in SECOND}), sum(not pair["first"]["safe"] for pair in SECOND)),
                         (61, 41))
        for pair in SECOND:
            with self.subTest(pair=pair["id"]):
                result = self.compare(pair["old"], pair["new"])
                proved = any(item.status in ("preserved", "documented") for item in result.pairs)
                self.assertEqual(proved, pair["limit"] is not None, pair["why"])
                if not proved:
                    self.assertNotEqual(result.exit_code, 0, pair["why"])
        limited, = [pair for pair in SECOND if pair["limit"]]
        result = self.compare(limited["old"], limited["new"])
        self.assertEqual((limited["id"], result.exit_code, [(item.path, item.change) for item in result.other_files]),
                         ("yaml", 3, [("k.yml", "changed")]))

    def test_the_third_set(self):
        """23 of these 40 were unsafe in the first run, 3 of them with exit code 0."""
        unsafe = [pair for pair in THIRD if not pair["first"]["safe"]]
        self.assertEqual((len({pair["id"] for pair in THIRD}), len(unsafe),
                          sum(pair["first"]["exit_code"] == 0 for pair in unsafe)), (40, 23, 3))
        for pair in THIRD:
            with self.subTest(pair=pair["id"]):
                result = self.compare(pair["old"], pair["new"])
                self.assertLessEqual({item.status for item in result.pairs}, set(pair["safe"]), pair["why"])
                if pair["truth"] == "different":
                    self.assertNotEqual(result.exit_code, 0, pair["why"])
        self.assertEqual([pair["id"] for pair in THIRD if pair["limit"]], [])

    def test_the_fourth_set(self):
        """These pairs were written to fool the comparison. A control has to stay preserved, so that not everything becomes undecided."""
        unsafe = [pair for pair in FOURTH if not pair["first"]["safe"]]
        self.assertEqual((len({pair["id"] for pair in FOURTH}), len(unsafe),
                          sum(pair["first"]["exit_code"] == 0 for pair in unsafe)), (97, 83, 73))
        for pair in FOURTH:
            with self.subTest(pair=pair["id"]):
                if pair["mode"] == "one":
                    result, preserved = check_path(self.write(pair["id"], pair["new"]), self.catalog, "1.3.2",
                                                   "1.8.0"), False
                else:
                    result = self.compare(pair["old"], pair["new"])
                    preserved = any(item.status == "preserved" for item in result.pairs)
                right = (preserved, result.exit_code == 0) == (pair["truth"] == "same",) * 2
                self.assertEqual(right, pair["limit"] is None, pair["why"])
        self.assertEqual([pair["id"] for pair in FOURTH if pair["limit"]], ["o-group-numbers"])

    def test_the_fifth_set(self):
        """One of these 25 was unsafe in the first run, with exit code 0."""
        self.assertEqual(len({pair["id"] for pair in FIFTH}), 25)
        self.assertEqual([pair["id"] for pair in FIFTH if not pair["first"]["safe"]], ["name-in-a-loop"])
        for pair in FIFTH:
            with self.subTest(pair=pair["id"]):
                result = self.compare(pair["old"], pair["new"])
                preserved = any(item.status == "preserved" for item in result.pairs)
                self.assertEqual((preserved, result.exit_code == 0), (pair["truth"] == "same",) * 2, pair["why"])


class SurroundingsTests(PairCase):
    """Edits that look like the hostile ones and change nothing for the call."""

    def edited(self, before: str, after: str, call: str = "m = KMeans(3)\n") -> list[str]:
        return self.answers(before + KMEANS + call, after + KMEANS + call.replace(")\n", ", n_init=10)\n"))

    def test_other_edits_do_not_matter(self):
        for before, after in (("import numpy as np\nx = 1\n", "import numpy as np\nx = np.sum([1])\n"),
                              ("'''Old text.'''\n", "'''New text.'''\n"),
                              ("import os\n", "import os\nos.makedirs('out')\n"),
                              ("def f():\n    return 1\n", "def f():\n    yield 1\n"),
                              ("d = c\nd['a'] = 1\n", "d = c\nd['a'] = 2\n"),
                              ("import random\n", "import random\nrandom.seed(1)\n")):
            with self.subTest(after=after):
                self.assertEqual(self.edited(before, after, "m = KMeans(3, random_state=0)\n"), ["preserved"])

    def test_the_state_of_all_random_numbers(self):
        """Only a call without a seed of its own takes its numbers from there."""
        head = "import random\nimport numpy as np\n"
        for line in ("random.seed(2)", "np.random.seed(2)"):
            with self.subTest(line=line):
                self.assertEqual(self.edited(head, head + line + "\n"), ["changed_definition"])
                self.assertEqual(self.edited(head, head + line + "\n", "m = KMeans(3, random_state=0)\n"),
                                 ["preserved"])

    def test_names_from_another_file(self):
        code = "from {} import SIZE\n" + KMEANS + "m = KMeans({})\n"
        for module, size, expected in (("conf", "SIZE", "changed_definition"), ("conf", "3", "preserved"),
                                       ("other", "SIZE", "preserved"), ("middle", "SIZE", "changed_definition"),
                                       ("numpy.conf", "SIZE", "preserved"), ("pack.conf", "SIZE", "preserved")):
            with self.subTest(module=module, size=size):
                files = {"middle.py": "from conf import SIZE\n", "other.py": "SIZE = 3\n"}
                old = files | {"conf.py": "SIZE = 3\n", "m.py": code.format(module, size)}
                new = files | {"conf.py": "SIZE = 5\n", "m.py": code.format(module, f"{size}, n_init=10")}
                self.assertEqual(self.answers(old, new), [expected])

    def test_an_argument_that_is_given_twice(self):
        for call, expected in (("KMeans(3, n_clusters=4, init='random')", "cannot_run"),
                               ("KMeans(3, init='random', **{'init': 'random'})", "cannot_run"),
                               ("KMeans(3, **{'init': 'random'})", "preserved")):
            with self.subTest(call=call):
                self.assertEqual(self.answers(KMEANS + f"m = {call}\n", KMEANS + f"m = {call}\n"), [expected])

    def test_the_order_of_arguments(self):
        code = KMEANS + "m = KMeans({})\n"
        for old, new, expected in (
                ("n_clusters=next(r), random_state=next(r)", "random_state=next(r), n_clusters=next(r)",
                 "argument_order"),
                ("n_clusters=next(r), random_state=1", "random_state=1, n_clusters=next(r)", "preserved"),
                ("n_clusters=next(r), random_state=next(r)", "n_clusters=next(r), random_state=next(r)", "preserved")):
            with self.subTest(new=new):
                self.assertEqual(self.answers(code.format(old), code.format(new + ", n_init=10")), [expected])

    def test_long_lines_stay_quick(self):
        """The names of one line are not compared with each other, which took time with the square of their number."""
        count = 3000
        line = ",".join(f"a{i}" for i in range(count)) + "=" + ",".join(f"b{i}" for i in range(count)) + "\n"
        settings = ("[" + ",".join(f"a{i}" for i in range(count)) + "].set_params("
                    + ",".join(f"k{i}=1" for i in range(count)) + ")\n")
        started = perf_counter()
        for code in (line, settings):
            self.compare(RANDOM + code, RANDOM + code)
        self.assertLess(perf_counter() - started, 30)


class ReachTests(PairCase):
    """What a repair of the third set covers, and the ordinary code beside it that must keep its answer."""

    def edited(self, before: str, after: str, tail: str = "m = KMeans(k, random_state=0, init='random')\n") -> str:
        """The answer for an unedited call at the end, when only the code before it was edited."""
        answer, = self.answers(KMEANS + before + tail, KMEANS + after + tail)
        return answer

    def test_a_value_that_depends_on_a_condition(self):
        for before, after in (("if a:\n    k = 5\n", "if b:\n    k = 5\n"),
                              ("while a:\n    k += 1\n", "while b:\n    k += 1\n"),
                              ("for i in a:\n    if i:\n        k = 5\n", "for i in b:\n    if i:\n        k = 5\n"),
                              ("match a:\n    case 1:\n        k = 5\n", "match b:\n    case 1:\n        k = 5\n"),
                              ("with a:\n    k = load()\n", "with b:\n    k = load()\n"),
                              ("if a:\n    cfg.update(k=5)\nk = cfg['k']\n",
                               "if b:\n    cfg.update(k=5)\nk = cfg['k']\n")):
            with self.subTest(after=after):
                self.assertEqual(self.edited("k = 3\n" + before, "k = 3\n" + after), "changed_definition")
        for before, after in (("if a:\n    n = 5\n", "if b:\n    n = 5\n"),
                              ("for i in a:\n    print(i)\n", "for i in b:\n    print(i)\n")):
            with self.subTest(after=after):
                self.assertEqual(self.edited("k = 3\n" + before, "k = 3\n" + after), "preserved")

    def test_a_function_that_sets_an_outer_name(self):
        code = "k = 3\nn = 1\ndef grow():\n    global {}\n    {} = 5\n"
        self.assertEqual(self.edited(code.format("k", "k"), code.format("k", "k") + "grow()\n"), "changed_definition")
        self.assertEqual(self.edited(code.format("n", "n"), code.format("n", "n") + "grow()\n"), "preserved")

    def test_a_part_that_is_changed_through_another_name(self):
        for line in ("for part in [cfg]:\n    part['k'] = {}\n", "part = cfg['model']\npart['k'] = {}\n",
                     "part = cfg.model\npart.update(k={})\n", "parts = [cfg]\nparts[0]['k'] = {}\n"):
            with self.subTest(line=line):
                self.assertEqual(self.edited(line.format(3), line.format(5), "m = KMeans(cfg['k'], init='random')\n"),
                                 "changed_definition")
        self.assertEqual(self.edited("part = cfg['a']\nprint(part)\n", "part = cfg['a']\nprint(part, 1)\n",
                                     "m = KMeans(cfg['k'], init='random', random_state=0)\n"), "preserved")

    def test_code_that_can_set_any_name(self):
        for line in ("import builtins\nbuiltins.exec(text)\n", "run = exec\nrun(text)\n", "vars()[name] = 5\n",
                     "get_ipython().run_cell(text)\n", "get_ipython().run_line_magic('run', 'a.py')\n",
                     "from builtins import exec as run\nrun(text)\n"):
            with self.subTest(line=line):
                self.assertEqual(self.edited("k = 3\n", "k = 3\n" + line), "changed_definition")
        # Behind the import of the class it can also bring another class.
        self.assertEqual(self.edited("k = 3\n", "k = 3\nfrom helpers import *\n"), "indirect_reference")
        for line in ("get_ipython().run_line_magic('matplotlib', 'inline')\n", "vars(other)\n", "model.eval()\n"):
            with self.subTest(line=line):
                self.assertEqual(self.edited("k = 3\n", "k = 3\n" + line), "preserved")

    def test_a_jump_that_ends_a_loop_or_replaces_the_result(self):
        loop = "for k in (2, 3):\n    m = KMeans(k, random_state=0, init='random')\n    {}\n"
        for line, expected in (("break", "moved_call"), ("if a:\n        continue", "moved_call"),
                               ("raise Stop", "moved_call"),
                               ("for i in a:\n        break", "preserved"), ("print(1)", "preserved")):
            with self.subTest(line=line):
                self.assertEqual(self.answers(KMEANS + loop.format("log(1)"), KMEANS + loop.format(line)), [expected])
        guard = "def f():\n    if {}:\n        return None\n    return KMeans(3, random_state=0, init='random')\n"
        self.assertEqual(self.answers(KMEANS + guard.format("a"), KMEANS + guard.format("not a")), ["moved_call"])

    def test_the_installed_version(self):
        call = "m = KMeans(k, init='random', random_state=0)\n"
        for code, expected in (
                ("import sklearn\nk = 3 if sklearn.__version__ < '1.4' else 5\n" + call, "version_dependent"),
                ("import sklearn as sk\nk = 3\nif sk.__version__ < '1.4':\n    k = 5\n" + call, "version_dependent"),
                ("from sklearn import __version__ as v\nnew = v > '1.4'\nk = 3 if new else 5\n" + call,
                 "version_dependent"),
                ("from importlib.metadata import version\nk = size(version('scikit-learn'))\n" + call,
                 "version_dependent"),
                ("import sklearn\nif sklearn.__version__ < '1.4':\n    m = KMeans(3, init='random')\n",
                 "version_dependent"),
                ("import sklearn\nm = KMeans(3 if sklearn.__version__ < '1.4' else 5, init='random')\n",
                 "version_dependent"),
                ("import sklearn\nprint(sklearn.__version__)\nk = 3\n" + call, "preserved"),
                ("__version__ = '2.0'\nk = size(__version__)\n" + call, "preserved"),
                ("import numpy\nk = size(numpy.__version__)\n" + call, "preserved")):
            with self.subTest(code=code):
                self.assertEqual(self.answers(KMEANS + code, KMEANS + code), [expected])
        # A call without a listed change would only be counted, and the command would end with 0.
        code = KMEANS + "import sklearn\nm = KMeans(3 if sklearn.__version__ < '1.4' else 5, n_init=10)\n"
        self.assertEqual(self.answers(code, code), ["version_dependent"])

    def test_random_numbers_that_calls_share(self):
        start = KMEANS + "import numpy as np\n"
        first, second = "a = KMeans(3{}).fit(X)\n", "b = KMeans(3, init='random'{}).fit(X)\n"
        for before, state, expected in (
                ("rng = np.random.RandomState(0)\n", ", random_state=rng", "shared_random_state"),
                ("rng = np.random.default_rng(0)\n", ", random_state=rng.integers(9)", "shared_random_state"),
                ("np.random.seed(0)\n", "", "shared_random_state"), ("", "", "preserved"),
                ("np.random.seed(0)\n", ", random_state=0", "preserved"),
                ("rng = 7\n", ", random_state=rng", "preserved")):
            code = start + before + first.format(state) + second.format(state)
            with self.subTest(before=before, state=state):
                self.assertEqual(self.answers(code, code), ["changed", expected])
                # Alone, the call is the only one that takes numbers.
                alone = start + before + second.format(state)
                self.assertEqual(self.answers(alone, alone), ["preserved"])
                # When the first call keeps its ten starts, both take the same numbers as before.
                self.assertEqual(self.answers(code, code.replace("KMeans(3" + state + ")",
                                                                 "KMeans(3, n_init=10" + state + ")")),
                                 ["preserved", "preserved"])

    def test_other_files(self):
        call = {"m.py": "import os\nimport start\n" + KMEANS + "k = os.environ['K']\n" + "m = KMeans(k, init='random')\n"}
        for line, expected in (("os.environ['K'] = '5'", "changed_definition"),
                               ("os.environ.update(K='5')", "changed_definition"),
                               ("print(os.environ['K'])", "preserved"), ("load_dotenv()", "changed_definition")):
            with self.subTest(line=line):
                self.assertEqual(self.answers(call | {"start.py": "import os\n"},
                                              call | {"start.py": f"import os\n{line}\n"}),
                                 [expected])
        call = {"m.py": KMEANS + "m = KMeans(3, init='random')\n"}
        for line, expected in (("import sklearn.cluster\nsklearn.cluster.KMeans = Other", "changed_elsewhere"),
                               ("from sklearn import cluster\nsetattr(cluster, 'KMeans', Other)", "changed_elsewhere"),
                               ("from sklearn.cluster import KMeans\nKMeans.fit = other", "changed_elsewhere"),
                               ("import sys\nsys.modules['sklearn.cluster'] = other", "changed_elsewhere"),
                               ("import sklearn.cluster\nsklearn.cluster.DBSCAN = Other", "preserved"),
                               ("from sklearn.cluster import KMeans\nclass T:\n    def f(self):\n        self.KMeans = 1", "preserved")):
            for side in (call, call | {"start.py": line + "\n"}):
                with self.subTest(line=line, edited=side is call):
                    found = self.answers(side, call | {"start.py": line + "\n"})
                    self.assertEqual([item for item in found if item in ("preserved", "changed_elsewhere")], [expected])

    def test_a_search_path(self):
        code = "import sys\nimport os\nfrom {} import SIZE\n" + KMEANS + "m = KMeans(SIZE, init='random')\n"
        for source, line, expected in (("conf", "sys.path.insert(0, 'other')\n", "changed_definition"),
                                       ("conf", "sys.path += ['other']\n", "changed_definition"),
                                       ("conf", "os.path.join('a')\n", "preserved"),
                                       ("string", "sys.path.insert(0, 'other')\n", "preserved")):
            with self.subTest(source=source, line=line):
                old = code.format(source)
                self.assertEqual(self.answers(old, old.replace("import os\n", "import os\n" + line)), [expected])

    def test_a_base_class_that_was_edited(self):
        code = "from base import Base\n" + KMEANS + "class Job({}):\n    def f(self):\n        return KMeans({}, init='random')\n"
        for owner, size, expected in (("Base", "self.k", "changed_definition"), ("Base", "3", "preserved"),
                                      ("object", "self.k", "preserved")):
            with self.subTest(owner=owner, size=size):
                old, new = ({"base.py": f"class Base:\n    k = {k}\n", "m.py": code.format(owner, size)}
                            for k in (3, 5))
                self.assertEqual(self.answers(old, new), [expected])

    def test_an_argument_that_sets_a_name_for_another_one(self):
        code = KMEANS + "k = 7\nm = KMeans({})\n"
        for old, new, expected in (
                ("n_clusters=(k := 3), random_state=k", "random_state=k, n_clusters=(k := 3)", "argument_order"),
                ("n_clusters=(k := 3), random_state=1", "random_state=1, n_clusters=(k := 3)", "preserved")):
            with self.subTest(new=new):
                self.assertEqual(self.answers(code.format(old), code.format(new + ", n_init=10")), [expected])


class ChangedElsewhereTests(PairCase):
    def both(self, code: str) -> tuple[list[str], int]:
        result = self.compare(code, code)
        return [pair.reason or pair.status for pair in result.pairs], result.exit_code

    def test_a_setting_that_is_changed_after_the_call(self):
        self.assertEqual(self.both(RANDOM), (["preserved"], 0))
        for line in ("m.set_params(init='k-means++')", "m.set_params(tol=9)", "m.set_params(**more)", "m.init = start",
                     "n = m\nn.set_params(init=start)", "setattr(m, 'init', start)", "setattr(m, name, start)",
                     "m.__dict__['init'] = start", "vars(m).update(init=start)", "search(m, {'init': starts})",
                     "search(m, dict(init=starts))", "search(pipe(m), {'kmeans__init': starts})",
                     "search(pipe(m), {'kmeans__tol': steps})", "search(pipe(m), {'kmeans__' + name: starts})",
                     "validate(m, param_name='init', param_range=starts)", "KMeans.fit = other",
                     "KMeans.__init__.__kwdefaults__['tol'] = 9", "patch('sklearn.cluster.KMeans')",
                     "m.__init__(3)", "m.__setstate__(state)", "type(m)(3)", "m.__class__(3)", "later = m.set_params",
                     "put(m.__dict__, name, start)", "vars(cluster)['KMeans'] = other", "again = m.__init__",
                     "setattr(cluster, 'KMeans', other)", "patch.object(cluster, 'KMeans', other)",
                     "sys.modules['sklearn.cluster'] = other",
                     "import sklearn.cluster\nsklearn.cluster.KMeans.fit = other"):
            with self.subTest(line=line):
                self.assertEqual(self.both(RANDOM + line + "\n"), (["changed_elsewhere"], 3))
                self.assertEqual(self.both(KMEANS + "def f():\n    " + line.replace("\n", "\n    ") + "\n"
                                           + RANDOM.removeprefix(KMEANS)), (["changed_elsewhere"], 3))

    def test_an_edited_call(self):
        for line in ("m.set_params(init='random')", "search(m, {'n_init': sizes})"):
            old = KMEANS + "m = KMeans(3)\n" + line + "\n"
            self.assertEqual(self.answers(old, old.replace("(3)", "(3, n_init=10)")), ["changed_elsewhere"])

    def test_a_call_without_a_known_change(self):
        """Nothing would be listed, so exit code 0 would hide that the setting is not the one in the call."""
        code = KMEANS + "m = KMeans(3, n_init=5)\n"
        self.assertEqual(self.both(code), ([], 0))
        self.assertEqual(self.both(code + "m.set_params(n_init=runs)\n"), (["changed_elsewhere"], 3))
        self.assertEqual(self.both(code + "m.set_params(tol=1)\n"), ([], 0))

    def test_other_code_does_not_matter(self):
        for line in ("super().__init__()", "Base.__init__(self)", "type(m)", "sys.modules['other'] = m",
                     "m.set_params(random_state=1)", "m.set_params(verbose=1)", "other.set_params(alpha=1)",
                     "x.name = 'a'", "print('start', m.inertia_)", "'''init'''",
                     "search(other, {'other__random_state': seeds})",
                     "class A:\n    def __init__(self, init):\n        self.init = init"):
            with self.subTest(line=line):
                self.assertEqual(self.both(RANDOM + line + "\n"), (["preserved"], 0))
        for target in ("state.model", "self.model", "models[0]", "a, b"):
            value = "KMeans(3, init='random')" + (", 1" if "," in target else "")
            self.assertEqual(self.both(KMEANS + f"{target} = {value}\n"), (["preserved"], 0))
        code = KMEANS + "m = KMeans(3, **{'init': 'random'})\n"
        self.assertEqual(self.both(code), (["preserved"], 0))


if __name__ == "__main__":
    unittest.main()
