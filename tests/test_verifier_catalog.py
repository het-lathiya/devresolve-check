"""The runs that a verified entry cites really call its function, with the arguments that it describes.

The loader proves that the runs exist, are unedited and support the verdict. It cannot know which
function a fixture calls, so the table below says it.
"""

import unittest

from devresolve.catalog.loader import SOURCE, load_catalog, load_run
from devresolve.verifier.registry import FIXTURES

# Inputs that choose the function or the data, and are not arguments of the tested call.
NOT_ARGUMENTS = {"estimator", "call", "data", "weighted"}
MODULES = {"LinearSVC": "svm", "LinearSVR": "svm", "SGDClassifier": "linear_model", "SGDRegressor": "linear_model"}
# For each fixture: the function that one side calls, and the arguments that the fixture always passes.
CALLS = {
    "squared-error-metric": (lambda given: "metrics." + given["call"].removeprefix("sqrt_of_"), set()),
    "one-hot-encoder": (lambda given: "preprocessing.OneHotEncoder", set()),
    "agglomerative": (lambda given: "cluster." + given["estimator"], {"compute_distances"}),
    "kmeans": (lambda given: "cluster." + given["estimator"], {"n_clusters", "random_state"}),
    "kmeans-blobs": (lambda given: "cluster." + given["call"], {"n_clusters", "random_state"}),
    "adaboost-classifier": (lambda given: "ensemble.AdaBoostClassifier", {"n_estimators", "random_state"}),
    "linear-svm": (lambda given: "svm." + given["estimator"], {"random_state"}),
    "sgd": (lambda given: "linear_model." + given["estimator"], {"random_state"}),
    "sgd-schedules": (lambda given: "linear_model." + given["estimator"], {"random_state"}),
    "kinds-of-data": (lambda given: f"{MODULES.get(given['estimator'], 'cluster')}.{given['estimator']}",
                      {"n_clusters", "random_state"}),
    "robust-covariance": (lambda given: "covariance." + given["estimator"], {"random_state"}),
    "mds": (lambda given: "manifold.MDS", {"random_state"}),
    "noisy-line": (lambda given: "linear_model.SGDRegressor", {"random_state"}),
    "noisy-line-one-state": (lambda given: "linear_model.SGDRegressor", set()),
}

# These runs state another value on purpose, to show what causes the change. They support no verdict.
SHOWS_THE_CAUSE = ("-fixed-epochs", "-to-smaller-eps")

# From weak to strong. An entry states the strongest change that its described calls show.
STRENGTH = ("same_on_tested_inputs", "same_after_alignment", "unresolved", "within_random_variation", "warns",
            "changed_default", "behaviour_change", "breaks")


def called(run):
    return "sklearn." + CALLS[run.fixture][0](run.prior_inputs)


def meets(run, condition):
    """Whether the earlier side of the run makes a call that the condition describes."""
    given = {name: value for name, value in run.prior_inputs.items() if name not in NOT_ARGUMENTS}
    stated = condition.parameter in given or condition.parameter in CALLS[run.fixture][1]
    if condition.state == "absent":
        return not stated
    if condition.state == "equals":
        value = given.get(condition.parameter)
        # Compare types too, because 0 == 0.0 and True == 1 in Python.
        return stated and type(value) is type(condition.value) and value == condition.value
    return stated


def problems(entry, runs):
    """Facts that keep the runs from supporting the entry. An empty list means that they do."""
    found = [f"{run.id} calls {called(run)}" for run in runs if called(run) not in {entry.symbol, *entry.aliases}]
    described = [run for run in runs if all(meets(run, item) for item in entry.conditions)]
    found += [f"{run.id} makes another call than the entry describes" for run in runs
              if run not in described and not run.comparison["name"].endswith(SHOWS_THE_CAUSE)]
    if entry.verdict not in {run.verdict for run in described}:
        found.append("no described call has the verdict of the entry")
    if any(STRENGTH.index(run.verdict) > STRENGTH.index(entry.verdict) for run in described):
        found.append("a described call shows a stronger change than the entry says")
    return found


class CitedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = {entry.id: entry for entry in load_catalog(SOURCE).entries if entry.status == "verified"}
        cls.runs = {name: [load_run(SOURCE / "runs", run) for run in entry.run_ids] for name, entry in cls.entries.items()}

    def check(self, name, **change):
        return problems(self.entries[name].model_copy(update=change), self.runs[name])

    def test_every_verified_entry(self):
        self.assertGreater(len(self.entries), 40)
        for name in self.entries:
            with self.subTest(entry=name):
                self.assertEqual(self.check(name), [])

    def test_a_swapped_symbol_is_found_for_every_entry(self):
        symbols = sorted({entry.symbol for entry in self.entries.values()})
        for name, entry in self.entries.items():
            for other in symbols:
                if other != entry.symbol:
                    with self.subTest(entry=name, other=other):
                        self.assertIn("calls " + entry.symbol, " ".join(self.check(name, symbol=other)))

    def test_another_condition_is_found(self):
        def conditions(name, **change):
            first, *rest = self.entries[name].conditions
            return (first.model_copy(update=change), *rest)
        for name, change in (("sgd-classifier-tol-default", {"state": "present"}),
                             ("sgd-classifier-tol-stated", {"state": "absent"}),
                             ("sgd-classifier-tol-stated", {"value": 0.01}),
                             ("sgd-classifier-eta0-zero", {"value": 0}),
                             ("sgd-classifier-eta0-integer-zero", {"value": 0.0}),
                             ("sgd-classifier-average-zero", {"value": False}),
                             ("one-hot-encoder-sparse", {"parameter": "sparse_output"}),
                             # Every run of this fixture sets the number of clusters.
                             ("kmeans-n-init-init-default", {"parameter": "n_clusters"})):
            with self.subTest(entry=name, change=change):
                self.assertTrue(self.check(name, conditions=conditions(name, **change)))

    def test_a_verdict_that_only_another_call_has_is_found(self):
        entry = self.entries["sgd-one-class-svm-tol-default"]
        self.assertIn("same_on_tested_inputs", {run.verdict for run in self.runs[entry.id]})
        self.assertIn("no described call has the verdict of the entry",
                      self.check(entry.id, verdict="same_on_tested_inputs"))

    def test_a_weaker_verdict_than_the_runs_show_is_found(self):
        # The first catalog called this change random, because only one of its data sets was tested.
        self.assertEqual(self.check("sgd-classifier-tol-default", verdict="within_random_variation"),
                         ["a described call shows a stronger change than the entry says"])

    def test_every_fixture_that_can_support_an_entry_is_in_the_table(self):
        self.assertEqual(set(CALLS), {name for name in FIXTURES if not name.startswith("selftest-")})


if __name__ == "__main__":
    unittest.main()
