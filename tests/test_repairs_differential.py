"""Every "preserved" of a large grid of settings is checked by running the two calls on both versions.

The grid and the calls are written here. The compared text is made from them, is only read, and is never run.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
from random import Random
import subprocess
import time
import unittest

from devresolve.evidence import HARMLESS
from devresolve.repairs import GROUPED
from tests.test_repairs import PairCase

ROOT = Path(__file__).resolve().parents[1]
RUNNER = Path(__file__).resolve().parent / "fixtures" / "repairs" / "run_calls.py"
PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"
ENVIRONMENTS = [ROOT / ".local" / "envs" / name / PYTHON for name in ("sk132", "sk180")]
SWITCH = "DEVRESOLVE_DIFFERENTIAL_TEST"
PARTS = 3
BATCH = 1000
DATA = ("near", "far", "flat", "counts")
# Added after the rules were finished. The first run on them showed two gaps: the numbers of equal groups, see
# renumbered(), and an unedited call with an untested number, which led to more rules. So this data is now used.
LATER_DATA = ("iris", "wine", "digits", "copies", "outliers", "wide")
NEW_DATA = ("repeats", "few")
# The data with fewer different rows than many calls have groups, and its columns: 6 different rows and 9.
REPEATED = {"copies": 4, "few": 3}
# Finished parts of the long run. A second start goes on where the first one stopped.
SAVED = ROOT / ".local" / "differential"
# The run stops after this many seconds, says what is missing, and can be started again.
SECONDS = "DEVRESOLVE_DIFFERENTIAL_SECONDS"
DRAWN = 20_000
SEED = 20261223
SECOND_SEED = 20261224
CHUNK = 600
OUT = object()  # the setting is left out
C, L, S, P = "sklearn.cluster.", "sklearn.linear_model.", "sklearn.svm.", "sklearn.metrics."
# The edits as (settings before, settings after), or with the new function in the middle.
STARTS = ({}, {"n_init": 10}), ({}, {"n_init": 3}), ({}, {"n_init": 1}), ({}, {"n_init": "auto"}), ({}, {}), (
    {"n_init": 10}, {}), ({"n_init": 10}, {"n_init": 10})
GROUPS = {"n_clusters": (2, 3, 8), "random_state": (OUT, 7, 41), "init": (OUT, "k-means++", "random"),
          "verbose": (OUT, 1)}
MERGES = {"n_clusters": (OUT, 2, 3, 5), "linkage": (OUT, "ward", "average", "complete", "single")}
DISTANCES = [({}, {}), ({"metric": None}, {})] + [
    ({"affinity": name}, new) for name in ("euclidean", "manhattan", "cosine", "l1") for new in ({"metric": name}, {})]
STEPS = {"max_iter": (OUT, 20, 200), "tol": (OUT, None, 1e-3)}
SPEEDS = [({}, {}), ({"average": 0}, {"average": False}), ({"average": 0}, {}), ({"eta0": 0.0}, {}), ({"eta0": 0}, {})]
SLOPES = {"random_state": (0,), "alpha": (0.01,), "penalty": ("l1",)}
DUALS = ({}, {}), ({}, {"dual": True}), ({}, {"dual": False})
ERRORS = {"multioutput": (OUT, "raw_values", "uniform_average", [0.3, 0.7])}
# Per function: settings in every combination, more settings that are each added alone, and the edits.
GRID = {
    C + "KMeans": (GROUPS, {"tol": (1e-2,), "max_iter": (2,), "copy_x": (False, True)}, STARTS),
    C + "MiniBatchKMeans": (GROUPS, {"tol": (1e-2,), "batch_size": (30,)}, STARTS),
    C + "k_means": (GROUPS, {"tol": (1e-2,), "copy_x": (False, True)}, STARTS),
    C + "AgglomerativeClustering": (MERGES, {"compute_distances": (True,)}, DISTANCES),
    C + "FeatureAgglomeration": (MERGES, {"compute_distances": (True,)}, DISTANCES),
    "sklearn.ensemble.AdaBoostClassifier": (
        {"n_estimators": (OUT, 5, 40, 80), "random_state": (OUT, 0, 7, 41)}, {"learning_rate": (0.3, 2.0)},
        (({"algorithm": "SAMME"}, {}), ({"algorithm": "SAMME.R"}, {}), ({}, {}))),
    L + "SGDClassifier": (STEPS, {**SLOPES, "loss": ("log_loss",), "learning_rate": ("constant",)}, SPEEDS),
    L + "SGDRegressor": ({**STEPS, "learning_rate": (OUT, "optimal")}, {**SLOPES, "loss": ("huber",)}, SPEEDS),
    L + "SGDOneClassSVM": (STEPS, {"random_state": (0,), "nu": (0.2,)}, SPEEDS),
    S + "LinearSVC": ({"loss": (OUT, "hinge", "squared_hinge"), "random_state": (OUT, 0, 7, 41),
                       "verbose": (OUT, 0, 1)},
                      {"C": (9.0,), "max_iter": (50,), "tol": (0.1,)}, DUALS),
    S + "LinearSVR": ({"loss": (OUT, "epsilon_insensitive", "squared_epsilon_insensitive"),
                       "random_state": (OUT, 0, 7, 41), "verbose": (OUT, 0, 1)},
                      {"C": (9.0,), "epsilon": (0.5,), "tol": (0.1,)}, DUALS),
    "sklearn.preprocessing.OneHotEncoder": (
        {"handle_unknown": (OUT, "error", "ignore", "infrequent_if_exist")},
        {"drop": ("first",), "min_frequency": (9,)},
        (({"sparse": False}, {"sparse_output": False}), ({"sparse": True}, {"sparse_output": True}),
         ({"sparse": False}, {}), ({"sparse": True}, {}), ({}, {}))),
    P + "mean_squared_error": (ERRORS, {}, (
        ({"squared": False}, P + "root_mean_squared_error", {}), ({"squared": True}, {}), ({"squared": False}, {}),
        ({}, P + "root_mean_squared_error", {}))),
    P + "mean_squared_log_error": (ERRORS, {}, (
        ({"squared": False}, P + "root_mean_squared_log_error", {}), ({"squared": True}, {}), ({"squared": False}, {}),
        ({"squared": False}, P + "root_mean_squared_error", {}))),
}


def combinations() -> list[tuple[tuple[str, dict], tuple[str, dict]]]:
    found = []
    for symbol, (kept, alone, edits) in GRID.items():
        for more in ({}, *({name: value} for name, values in alone.items() for value in values)):
            for values in product(*kept.values()):
                stays = {name: value for name, value in zip(kept, values, strict=True) if value is not OUT} | more
                found += [((symbol, stays | edit[0]), (edit[1] if len(edit) == 3 else symbol, stays | edit[-1]))
                          for edit in edits]
    return found


# Settings to draw from. The first part is stated often, the second one rarely, because one setting that no run had
# leaves a pair open. Values are defaults, tested values, their neighbours and equal numbers of another type.
SEEDS = tuple(range(40))
CENTRES = {"init": ("k-means++", "random"), "n_init": (1, 2, 3, 5, 10, 10, 3, "auto", 10.0), "random_state": SEEDS,
           "verbose": (0, 1), "n_clusters": tuple(range(2, 13))}
TREES = {"n_clusters": tuple(range(2, 13)), "linkage": ("ward", "average", "complete", "single"),
         "affinity": ("euclidean", "manhattan", "cosine", "l1", "l2"),
         "metric": ("euclidean", "manhattan", "cosine", "l1", "l2", None)}
TREE_DETAILS = {"compute_distances": (True, False), "compute_full_tree": (True, "auto")}
GRADIENT = {"average": (0, False, 0, True, 5), "eta0": (0.0, 0, 0.0, 0.01, 0.1), "tol": (None, None, 1e-3, 1e-4),
            "max_iter": (20, 20, 7, 1000), "learning_rate": ("optimal", "invscaling", "constant", "adaptive")}
GRADIENT_DETAILS = {"random_state": SEEDS, "alpha": (1e-4, 0.01), "penalty": ("l2", "l1"), "shuffle": (True, False),
                    "power_t": (0.25, 0.5), "early_stopping": (False, True), "fit_intercept": (True, False)}
VECTORS = {"dual": (True, False, "auto"), "random_state": SEEDS, "verbose": (0, 1)}
VECTOR_DETAILS = {"C": (1.0, 9.0), "tol": (1e-4, 0.1), "max_iter": (1000, 60), "fit_intercept": (True, False),
                  "intercept_scaling": (1, 1.0, 3)}
WEIGHTS = tuple([share / 10, 1 - share / 10] for share in range(1, 10))
MEASURE = {"squared": (True, False, 1, 0), "multioutput": ("raw_values", "uniform_average", *WEIGHTS)}
POOLS: dict[str, tuple[int, dict, dict]] = {
    C + "KMeans": (3600, CENTRES, {"tol": (1e-4, 1e-2, 0), "max_iter": (300, 4), "algorithm": ("lloyd", "elkan"),
                                   "copy_x": (True, False)}),
    C + "MiniBatchKMeans": (2600, CENTRES, {"tol": (0.0, 1e-2), "batch_size": (1024, 30), "max_no_improvement": (10, 3),
                                            "reassignment_ratio": (0.01, 0.1), "init_size": (None, 60)}),
    C + "k_means": (2600, CENTRES, {"tol": (1e-4, 1e-2), "max_iter": (300, 4), "algorithm": ("lloyd", "elkan"),
                                    "copy_x": (True, False)}),
    C + "AgglomerativeClustering": (1800, TREES, TREE_DETAILS),
    C + "FeatureAgglomeration": (1400, TREES, TREE_DETAILS),
    "sklearn.ensemble.AdaBoostClassifier": (1200, {"algorithm": ("SAMME", "SAMME", "SAMME.R"), "random_state": SEEDS,
                                                   "n_estimators": (1, 4, 17, 50, 70)}, {"learning_rate": (1.0, 0.5)}),
    L + "SGDClassifier": (1000, GRADIENT, {**GRADIENT_DETAILS, "loss": ("hinge", "log_loss")}),
    L + "SGDRegressor": (1000, GRADIENT, {**GRADIENT_DETAILS, "loss": ("squared_error", "huber")}),
    L + "SGDOneClassSVM": (600, GRADIENT, {"random_state": SEEDS, "nu": (0.5, 0.2), "shuffle": (True, False)}),
    S + "LinearSVC": (1300, {**VECTORS, "loss": ("hinge", "hinge", "squared_hinge")},
                      {**VECTOR_DETAILS, "class_weight": (None, "balanced"), "penalty": ("l2", "l1")}),
    S + "LinearSVR": (1300, {**VECTORS, "loss": ("epsilon_insensitive", "squared_epsilon_insensitive")},
                      {**VECTOR_DETAILS, "epsilon": (0.0, 0.5)}),
    "sklearn.preprocessing.OneHotEncoder": (500, {
        "sparse": (True, False), "sparse_output": (True, False),
        "handle_unknown": ("error", "ignore", "infrequent_if_exist")},
        {"drop": (None, "first", "if_binary"), "min_frequency": (None, 3, 0.1), "max_categories": (None, 2),
         "feature_name_combiner": ("concat",)}),
    P + "mean_squared_error": (450, MEASURE, {}), P + "mean_squared_log_error": (450, MEASURE, {}),
    "sklearn.manifold.MDS": (120, {"eps": (1e-3, 1e-6), "n_init": (1, 4), "random_state": SEEDS,
                                   "metric": (True, False), "init": ("random",), "normalized_stress": (True, False)},
                              {"max_iter": (300, 40)}),
    "sklearn.covariance.MinCovDet": (40, {"random_state": SEEDS}, {"support_fraction": (None, 0.9)}),
    "sklearn.covariance.EllipticEnvelope": (40, {"random_state": SEEDS}, {"contamination": (0.1, 0.2)}),
}
# The second draw has every kind of stopping rule and of first step for the gradient functions. The first one had two
# numbers for tol and found calls that differ although nothing was listed for them.
STOPS = {**GRADIENT, "tol": (None, 0, 0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0), "eta0": (0.0, 0, 0.001, 0.01, 0.1, 1),
         "max_iter": (20, 7, 1000, 60)}
SECOND_POOLS = {**POOLS,
                L + "SGDClassifier": (2200, STOPS, {**GRADIENT_DETAILS, "loss": ("hinge", "log_loss", "modified_huber"),
                                                    "n_iter_no_change": (5, 2)}),
                L + "SGDRegressor": (1900, STOPS, {**GRADIENT_DETAILS, "loss": ("squared_error", "huber"),
                                                   "n_iter_no_change": (5, 2)}),
                L + "SGDOneClassSVM": (1500, STOPS,
                                       {"random_state": SEEDS, "nu": (0.5, 0.2), "shuffle": (True, False)})}
# An argument with its new name, and a function with those that can replace it.
NEW_NAMES = {"sparse": "sparse_output", "affinity": "metric"}
NEW_FUNCTIONS = {P + name: (P + name, P + "root_" + name, P + "root_" + name) for name in (
    "mean_squared_error", "mean_squared_log_error")}


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True)


def drawn(seed: int = SEED, pools: dict[str, tuple[int, dict, dict]] = POOLS,
          earlier: frozenset[str] = frozenset()) -> list[tuple[tuple[str, dict], tuple[str, dict]]]:
    """Different pairs with a fixed seed.

    One part are plausible repairs: an edit of the first grid, with other seeds, sizes and one more setting. The other
    part are unedited calls, a renamed or dropped argument, and one or two edits of any setting. Pairs of an earlier
    draw are left out.
    """
    generator, found = Random(seed), []
    for symbol, (wanted, often, rarely) in pools.items():
        seen: set[str] = set(earlier)
        while len(seen) < wanted + len(earlier):
            if symbol in GRID and generator.random() < 0.6:
                known = [name for name in often if name in HARMLESS.get(symbol, {})]
                stays = {name: generator.choice(often[name]) for name in known if generator.random() < 0.7}
                if symbol.endswith("k_means"):
                    stays.setdefault("n_clusters", 3)
                if generator.random() < 0.5:
                    name = generator.choice(list(often))
                    stays[name] = generator.choice(often[name])
                edit = generator.choice(GRID[symbol][2])
                pair = (symbol, stays | edit[0]), (edit[1] if len(edit) == 3 else symbol, stays | edit[-1])
                if canonical(pair) not in seen:
                    seen.add(canonical(pair))
                    found.append(pair)
                    continue
            old = {name: generator.choice(values) for name, values in often.items() if generator.random() < 0.4}
            old |= {name: generator.choice(values) for name, values in rarely.items() if generator.random() < 0.05}
            new, target = dict(old), symbol
            for name in set(NEW_NAMES) & set(old):
                value = new.pop(name)
                if generator.random() < 0.7:
                    new[NEW_NAMES[name]] = value
            if symbol in NEW_FUNCTIONS and generator.random() < 0.6:
                target = generator.choice(NEW_FUNCTIONS[symbol])
                new.pop("squared", None)
            for _ in range(generator.choice((0, 0, 1, 1, 1, 2))):
                name = generator.choice([*often, *often, *rarely])
                if name in new and generator.random() < 0.5:
                    del new[name]
                else:
                    new[name] = generator.choice((often | rarely)[name])
            if symbol.endswith("k_means"):
                old["n_clusters"] = old.get("n_clusters", 3)
                new["n_clusters"] = new.get("n_clusters", old["n_clusters"])
            pair = (symbol, old), (target, new)
            if canonical(pair) not in seen:
                seen.add(canonical(pair))
                found.append(pair)
    return found


def second_draw() -> list[tuple[tuple[str, dict], tuple[str, dict]]]:
    return drawn(SECOND_SEED, SECOND_POOLS, frozenset(map(canonical, drawn())))


def text(number: int, call: tuple[str, dict]) -> str:
    symbol, given = call
    given = dict(given)
    first = ["rows", str(given.pop("n_clusters"))] if symbol.endswith("k_means") else (
        ["wanted", "found"] if symbol.startswith(P) else [])
    if number % 3 == 0 and "n_clusters" in given:
        first = [str(given.pop("n_clusters"))]
    return f"r{number} = {symbol}({', '.join(first + [f'{name}={value!r}' for name, value in given.items()])})\n"


def near(one: list[float], two: list[float]) -> bool:
    # The same code can add numbers in another order when it uses several threads.
    return len(one) == len(two) and all(
        a == b or math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-9) or a != a and b != b for a, b in zip(one, two))


def compared(old: dict, new: dict) -> str:
    """same, refused (both versions raise the same error) or wrong. A message that only 1.8.0 gives is wrong as well."""
    parts = [{name: value for name, value in side.items() if not name.startswith("warned")} for side in (old, new)]
    warned = [{name for name in side if name.startswith("warned")} for side in (old, new)]
    if parts[0].keys() != parts[1].keys() or warned[1] - warned[0] or not all(
            near(parts[0][name], parts[1][name]) for name in parts[0]):
        return "wrong"
    return "refused" if any(name.startswith("failed") for name in parts[0]) else "same"


def refused_by_both(old: dict, new: dict) -> bool:
    """Both versions refuse the call, and 1.8.0 names the error more exactly. It is still a ValueError."""
    return "failed ValueError" in old and "failed InvalidParameterError" in new


def renumbered(old: dict, new: dict, columns: int) -> bool:
    """Whether two clusterings are the same, apart from the numbers of equal groups. The raw results differ.

    With more groups than different rows, some centres are equal. 1.8.0 no longer moves an empty group when every row
    already lies on a centre, so another one of the equal centres gets the rows, or a centre is repeated another number
    of times, after another number of rounds. Everything else has to agree: the set of the centres, which rows form a
    group, the centre of every fitted and every other row with its distance, the inertia and the scores. Both versions
    have to warn about it.
    """
    warned = [{name for name in side if name.startswith("warned")} for side in (old, new)]
    old, new = ({name: value for name, value in side.items() if not name.startswith("warned")} for side in (old, new))
    names = next((item for item in (("cluster_centers_", "labels_"), ("centres", "labels")) if item[0] in old), None)
    # 1.3.2 alone also warns that the default of n_init will change.
    if names is None or old.keys() != new.keys() or not {"warned ConvergenceWarning"} <= warned[1] <= warned[0]:
        return False
    centres, labels = names

    def places(side: dict) -> list[tuple[float, ...]]:
        values = side[centres]
        return [tuple(round(value, 6) + 0.0 for value in values[start:start + columns])
                for start in range(0, len(values), columns)]

    def split(numbers: list[float]) -> list[int]:
        first: dict[float, int] = {}
        return [first.setdefault(number, len(first)) for number in numbers]

    def distances(side: dict, name: str, own: list[tuple[float, ...]]) -> list[float]:
        """The squared distance of every row to every different centre, in an order without numbers.

        A row on its own centre has the root of a rounding error as its distance: 0 or 3e-8. The square is what the
        library adds up, so the same tolerance as everywhere applies to it.
        """
        numbers = sorted({place: number for number, place in enumerate(own)}.items())
        return [side[name][start + number] ** 2 for start in range(0, len(side[name]), len(own)) for _,
                number in numbers]

    one, two = places(old), places(new)
    if len(one) != len(two) or set(one) != set(two) or len(set(one)) == len(one):
        return False
    if split(old[labels]) != split(new[labels]) or split(old.get("predict", [])) != split(new.get("predict", [])):
        return False
    for name in {labels, "predict", "predict_others"} & old.keys():
        if [one[int(number)] for number in old[name]] != [two[int(number)] for number in new[name]]:
            return False
    if not all(near(distances(old, name, one), distances(new, name, two))
               for name in {"transform", "transform_others"} & old.keys()):
        return False
    free = {centres, labels, "predict", "predict_others", "transform", "transform_others", "n_iter_", "rounds"}
    return all(near(old[name], new[name]) for name in old.keys() - free)


def seeded(call: tuple[str, dict], seed: int) -> tuple[str, dict]:
    """Without a seed both runs would start at another place."""
    symbol, given = call
    free = symbol.startswith(P) or symbol.endswith(("OneHotEncoder", "Clustering", "Agglomeration"))
    return (symbol, given) if free else (symbol, {"random_state": seed} | given)


def run_calls(side: int, asked: list) -> list[dict]:
    done = subprocess.run([str(ENVIRONMENTS[side]), "-I", str(RUNNER)], input=json.dumps(asked), text=True,
                          capture_output=True, timeout=600, encoding="utf-8",
                          env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    if done.returncode:
        raise AssertionError(done.stderr[-1000:])
    return json.loads(done.stdout.rsplit("\nRESULT", 1)[1])


def saved_run(side: int, asked: list) -> list[dict]:
    """The results of one part, from its file when the same calls already ran with the same code and packages."""
    versions = [path.name for path in sorted((ENVIRONMENTS[side].parents[1]).rglob("*.dist-info"))]
    key = sha256(canonical([asked, versions, RUNNER.read_text(encoding="utf-8")]).encode()).hexdigest()[:32]
    path = SAVED / f"{key}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    answers = run_calls(side, asked)
    SAVED.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part")
    unfinished.write_text(json.dumps(answers), encoding="utf-8")
    unfinished.replace(path)
    return answers


class DifferentialTests(PairCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.found: list[tuple[tuple[str, dict], tuple[str, dict]]] = []

    def preserved(self) -> list[tuple[tuple[str, dict], tuple[str, dict]]]:
        """All tests of this class share the answer."""
        if not self.found:
            self.found.extend(pair for pair, answer in self.answered(combinations()) if answer == "preserved")
        return self.found

    def answered(self, calls: list) -> list[tuple[tuple, str]]:
        """Every pair with its answer, in parts, so that none reaches the limit of one scan."""
        head = "".join(f"import sklearn.{name}\n" for name in (
            "cluster", "covariance", "ensemble", "linear_model", "manifold", "metrics", "preprocessing", "svm"))
        first, found = head.count("\n") + 1, []
        for start in range(0, len(calls), BATCH):
            part = calls[start:start + BATCH]
            old, new = (head + "".join(text(number, pair[side]) for number, pair in enumerate(part))
                        for side in range(2))
            result = self.compare(old, new)
            self.assertEqual((result.status, result.unread, result.coverage.other_edits), ("complete", (), 0))
            self.assertEqual(result.coverage.pairs_edited + result.coverage.pairs_unedited, len(part))
            answers = {pair.after.line - first: pair.status for pair in result.pairs}
            # An unedited call that meets no known change is only counted by the command.
            found += [(pair, answers.get(number, "nothing listed")) for number, pair in enumerate(part)]
        return found

    def test_the_grid_reaches_every_listed_setting(self):
        """Each reviewed setting occurs in at least one preserved pair, so its line is really checked."""
        seen = {(call[0], name, value if isinstance(value, (str, int, bool)) else None)
                for pair in self.preserved() for call in pair for name, value in call[1].items()}
        for symbol, settings in HARMLESS.items():
            for name, setting in settings.items():
                if name in ("X", "y_true", "y_pred"):
                    continue
                for value in setting.values or (OUT,):
                    with self.subTest(symbol=symbol, setting=name):
                        self.assertTrue(any(one[:2] == (symbol, name) and value in (OUT, one[2]) for one in seen))

    def test_no_setting_of_the_gradient_functions_is_listed(self):
        self.assertFalse([symbol for symbol in HARMLESS if ".SGD" in symbol])
        for settings in HARMLESS.values():
            self.assertTrue(all(len(setting.reason) > 15 for setting in settings.values()))

    @unittest.skipUnless(os.environ.get(SWITCH) == "1" and all(path.is_file() for path in ENVIRONMENTS),
                         f"Needs both scikit-learn environments and about a minute. Set {SWITCH}=1 to run it")
    def test_preserved_pairs_agree_when_they_run(self):
        pairs = self.preserved()
        # Without a seed both runs would start at another place.
        work = [(number, [[*seeded(call, 5), data] for call in pair]) for number, pair in enumerate(pairs)
                for data in DATA]
        parts = [(part, side) for part in range(PARTS) for side in range(2)]

        def run(job):
            part, side = job
            asked = [calls[side] for _, calls in work[part::PARTS]]
            return run_calls(side, asked)

        with ThreadPoolExecutor(PARTS) as pool:
            answers = dict(zip(parts, pool.map(run, parts), strict=True))
        wrong = {}
        for part in range(PARTS):
            for (number, calls), old, new in zip(work[part::PARTS], answers[part, 0], answers[part, 1], strict=True):
                if compared(old, new) != "same":
                    wrong.setdefault(number, calls)
        by_function = {name: sum(pair[0][0] == name for pair in pairs) for name in GRID}
        print(f"\n{len(pairs)} preserved of {len(combinations())} pairs, {len(work)} compared results, "
              f"{len(wrong)} wrong: {by_function}")
        self.assertGreater(len(pairs), 500)
        self.assertEqual(list(wrong.values())[:5], [])

    def test_the_drawn_pairs_are_many_and_repeatable(self):
        calls = drawn()
        self.assertGreaterEqual(len(calls), DRAWN)
        self.assertEqual(len({canonical(pair) for pair in calls}), len(calls))
        self.assertEqual(calls, drawn())
        self.assertFalse(set(LATER_DATA) & set(DATA))

    def test_the_second_draw_is_another_one(self):
        calls = second_draw()
        self.assertGreaterEqual(len(calls), DRAWN)
        self.assertEqual(len({canonical(pair) for pair in calls}), len(calls))
        self.assertEqual(calls, second_draw())
        self.assertFalse(set(map(canonical, calls)) & set(map(canonical, drawn())))
        stated = {(call[0], canonical(call[1]["tol"])) for pair in calls for call in pair
                  if ".SGD" in call[0] and "tol" in call[1]}
        self.assertEqual(len(stated), 3 * len(STOPS["tol"]))

    def test_only_the_numbers_of_equal_groups_may_differ(self):
        one, two, warned = [0.0, 0, 0, 0], [1.0, 1, 1, 1], {"warned ConvergenceWarning": [1.0]}
        old = {"cluster_centers_": one + two + two, "labels_": [0, 1, 1], "inertia_": [0.0], "n_iter_": [2.0],
               "predict_others": [1], "transform": [0, 2, 2, 2, 0, 0, 2, 0, 0], "score": [0.0], **warned}
        new = {"cluster_centers_": two + one + two, "labels_": [1, 2, 2], "inertia_": [0.0], "n_iter_": [1.0],
               "predict_others": [2], "transform": [2, 0, 2, 0, 2, 0, 0, 2, 0], "score": [0.0], **warned}
        self.assertTrue(renumbered(old, new, 4))
        self.assertTrue(renumbered(old | {"warned FutureWarning": [1.0]}, new, 4))
        for change in ({"labels_": [1, 1, 2]}, {"labels_": [2, 1, 1]}, {"inertia_": [0.1]}, {"predict_others": [1]},
                       {"cluster_centers_": one + two + [2.0, 0, 0, 0]}, {"score": [1.0]}, {"warned X": [1.0]},
                       {"transform": [2, 0, 2, 0, 2, 0, 0, 1, 0]}):
            with self.subTest(change=change):
                self.assertFalse(renumbered(old, new | change, 4))
        quiet = [{name: value for name, value in side.items() if not name.startswith("warned")} for side in (old, new)]
        self.assertFalse(renumbered(*quiet, 4))
        apart = {"cluster_centers_": one + two, "labels_": [0, 1], "inertia_": [0.0], **warned}
        self.assertFalse(renumbered(apart, apart | {"cluster_centers_": two + one, "labels_": [1, 0]}, 4))

    @unittest.skipUnless(os.environ.get(SWITCH) == "1" and all(path.is_file() for path in ENVIRONMENTS),
                         f"Needs both scikit-learn environments and several minutes. Set {SWITCH}=1 to run it")
    def test_drawn_pairs_agree_on_later_data(self):
        self.check_draw(drawn(), LATER_DATA, 1000)

    @unittest.skipUnless(os.environ.get(SWITCH) == "1" and all(path.is_file() for path in ENVIRONMENTS),
                         f"Needs both scikit-learn environments and several minutes. Set {SWITCH}=1 to run it")
    def test_a_second_draw_agrees_on_more_data(self):
        # Fewer are preserved than in the first draw: the easy pairs are used up, and more of them are SGD calls.
        self.check_draw(second_draw(), LATER_DATA + NEW_DATA, 800)

    def check_draw(self, pairs: list, tables: tuple[str, ...], least: int):
        """Every preserved answer runs on all tables, and so does every call with nothing listed."""
        started, limit = time.monotonic(), float(os.environ.get(SECONDS, "inf"))
        answered = self.answered(pairs)
        kinds = Counter(answer for _, answer in answered)
        ran = {answer: [pair for pair, given in answered if given == answer]
               for answer in ("preserved", "nothing listed")}
        # The same call occurs in many pairs. It runs once for each version and data set.
        needed: list[dict[str, list]] = [{}, {}]
        for pair in (pair for pairs in ran.values() for pair in pairs):
            for number, data in enumerate(tables):
                for side in range(2):
                    asked = [*seeded(pair[side], 50 + number), data]
                    needed[side][canonical(asked)] = asked
        parts = [(side, list(calls.items())[start:start + CHUNK]) for side, calls in enumerate(needed)
                 for start in range(0, len(calls), CHUNK)]

        def run(job):
            side, part = job
            if time.monotonic() - started > limit:
                return None
            return dict(zip((key for key, _ in part), saved_run(side, [asked for _, asked in part]), strict=True))

        with ThreadPoolExecutor(PARTS) as pool:
            finished = list(pool.map(run, parts))
        missing = finished.count(None)
        print(f"\n{len(answered)} pairs: {dict(kinds)}. {sum(map(len, needed))} calls in {len(parts)} parts, "
              f"{missing} parts still to run")
        if missing:
            self.skipTest(f"{missing} of {len(parts)} parts did not run in the given time. Start again to go on")
        results: list[dict[str, dict]] = [{}, {}]
        for (side, _), found in zip(parts, finished, strict=True):
            results[side].update(found)
        wrong: dict[str, list] = {}
        for answer, pairs in ran.items():
            outcomes, wrong[answer], renamed = Counter(), [], 0
            raw: Counter[str] = Counter()  # results that are equal only when equal groups lose their numbers
            parts_that_differ: Counter[str] = Counter()
            for pair in pairs:
                for number, data in enumerate(tables):
                    old, new = (results[side][canonical([*seeded(pair[side], 50 + number), data])] for side in range(2))
                    outcomes[compared(old, new)] += 1
                    if compared(old, new) != "wrong":
                        continue
                    if data in REPEATED and pair[0][0] in GROUPED and renumbered(old, new, REPEATED[data]):
                        raw[pair[0][0].rsplit(".", 1)[1]] += 1
                        parts_that_differ.update(name for name in old.keys() & new.keys()
                                                 if not near(old[name], new[name]))
                    elif answer == "nothing listed" and refused_by_both(old, new):
                        renamed += 1
                    else:
                        wrong[answer].append((pair, data))
            functions = Counter(pair[0][0].rsplit(".", 1)[1] for pair in pairs)
            print(f"{answer}: {len(pairs)} pairs, {sum(outcomes.values())} compared results. "
                  f"Raw: {outcomes['same']} same, {outcomes['refused']} refused by both, {outcomes['wrong']} differ, "
                  f"of them {renamed} refused by both with another name of the error. "
                  f"Without the numbers of equal groups: {len(wrong[answer])} differ, in "
                  f"{len({canonical(pair) for pair, _ in wrong[answer]})} pairs. "
                  f"Only other numbers: {dict(raw)}, in {dict(parts_that_differ)}; {dict(functions)}")
        for answer, items in wrong.items():
            for pair, data in items[:40]:
                print("  DIFFERS:", answer, data, canonical(pair))
        self.assertGreater(len(ran["preserved"]), least)
        self.assertEqual(wrong, {"preserved": [], "nothing listed": []})


if __name__ == "__main__":
    unittest.main()
