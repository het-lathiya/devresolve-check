"""The tables that turn saved runs and documented replacements into facts about calls."""

from importlib import import_module
from importlib.util import find_spec
from inspect import signature
import json
from pathlib import Path
import unittest

from devresolve.catalog.loader import DATA, load_catalog
from devresolve.evidence import (DRAWING, FIXTURES, KEPT, RENAMED, UNSTATED, Evidence, Side, literal, other_setting,
                                    read_side, same_results, same_setting)

ROOT = Path(__file__).resolve().parents[1]
SIGNATURES = ROOT / ".local" / "inventory" / "1.8.0.json"
KMEANS = "sklearn.cluster.KMeans"
MSE = "sklearn.metrics.mean_squared_error"


def side(symbol: str, root: bool = False, **given) -> Side:
    return Side(symbol, {name: literal(value) for name, value in given.items()}, root)


class DrawingTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("sklearn"), "scikit-learn is not installed")
    def test_every_listed_function_that_takes_a_random_state(self):
        """The list is compared with the installed release, so that a new entry cannot be forgotten."""
        found = set()
        for symbol in {entry.symbol for entry in load_catalog().entries}:
            parts = symbol.split(".")
            for size in range(len(parts) - 1, 0, -1):
                try:
                    item = import_module(".".join(parts[:size]))
                    for name in parts[size:]:
                        item = getattr(item, name)
                    if "random_state" in signature(item).parameters:
                        found.add(symbol)
                except (ImportError, AttributeError, TypeError, ValueError):
                    continue
                break
        self.assertEqual(found, DRAWING)


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.evidence = Evidence.load(cls.catalog)

    def answer(self, old: Side, new: Side, *relevant: str, several: bool = False) -> str:
        return self.evidence.compare(old, new, set(relevant), several).answer

    def test_every_saved_run_input_is_mapped(self):
        """A new fixture or input must be placed in the table before its runs count as evidence."""
        for path in sorted((DATA / "runs").glob("*.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(run=path.stem):
                self.assertIn(run["fixture"], FIXTURES)
                for inputs in (run["prior_inputs"], run["target_inputs"]):
                    known = FIXTURES[run["fixture"]]
                    self.assertLessEqual(set(inputs), known.arguments | {"data", "weighted", known.called})
                    if inputs.get("init") != "first_rows":
                        self.assertIsNotNone(read_side(run["fixture"], inputs))

    def test_mapped_symbols_are_catalog_symbols(self):
        symbols = {entry.symbol for entry in self.catalog.entries}
        self.assertLessEqual(set(self.evidence.observations), symbols | {name for pair in self.evidence.partners
                                                                         for name in pair})
        for item in (one for items in self.evidence.observations.values() for one in items):
            cited = {entry.symbol for entry in self.catalog.entries if entry.id in item.entries}
            self.assertIn(item.prior.symbol, cited)

    def test_unknown_input_or_fixture_gives_no_evidence(self):
        self.assertIsNone(read_side("kmeans", {"estimator": "KMeans", "tolerance": 1}))
        self.assertIsNone(read_side("another", {"estimator": "KMeans"}))
        self.assertIsNone(read_side("kmeans", {"n_init": 3}))

    def test_data_inputs_are_no_arguments(self):
        for items in self.evidence.observations.values():
            for item in items:
                for given in (item.prior.given, item.target.given):
                    self.assertFalse(set(given) & {"data", "weighted", "estimator", "call"})

    def test_only_the_tested_values_are_proved(self):
        relevant = "n_init", "init"
        self.assertEqual(self.answer(side(KMEANS), side(KMEANS, n_init=10), *relevant), "preserved")
        self.assertEqual(self.answer(side(KMEANS), side(KMEANS), *relevant), "changed")
        self.assertEqual(self.answer(side(KMEANS), side(KMEANS, n_init=11), *relevant), "none")
        self.assertEqual(self.answer(side(KMEANS), side(KMEANS, n_init=10.0), *relevant), "none")
        self.assertEqual(self.answer(side(KMEANS), side(KMEANS, n_init=True), *relevant), "none")

    def test_a_flagged_run_outweighs_agreeing_runs(self):
        for items in self.evidence.observations.values():
            for item in items:
                support = self.evidence.compare(item.prior, item.target, set(item.prior.given) | set(item.target.given),
                                                True)
                if item.run.verdict in ("changed_default", "behaviour_change", "breaks", "warns"):
                    self.assertEqual(support.answer, "changed", item.run.id)
                    self.assertIn(item.run.id, support.runs)
                elif item.run.verdict == "unresolved":
                    self.assertNotEqual(support.answer, "preserved", item.run.id)

    def test_results_of_different_data_are_never_equal(self):
        """Two runs are only held against each other when their data has the same fingerprint."""
        item = next(one for one in self.evidence.observations[KMEANS] if one.run.verdict == "same_on_tested_inputs")
        equal = item.run.model_copy(update={"target_result": item.run.prior_result})
        self.assertIs(same_results(equal, equal), True)
        other = equal.model_copy(update={"target_result": {**equal.target_result, "data": "0" * 64}})
        self.assertIsNone(same_results(equal, other))
        nothing = {key: value for key, value in equal.target_result.items() if key != "data"}
        self.assertIsNone(same_results(equal, equal.model_copy(update={"target_result": nothing})))

    def test_root_needs_visible_outputs(self):
        old, new = side(MSE, squared=False), side(MSE, True)
        self.assertEqual(self.answer(old, new, "squared"), "data")
        self.assertEqual(self.answer(old, new, "squared", several=True), "changed")
        self.assertEqual(self.answer(old, side(MSE), "squared"), "changed")


class DocumentedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        content = json.loads((DATA / "candidates.json").read_text(encoding="utf-8"))["candidates"]
        cls.by_id = {item["id"]: item for item in content}
        cls.by_name: dict[tuple, list] = {}
        for item in content:
            cls.by_name.setdefault((item["symbol"], item["parameter"]), []).append(item)

    def test_every_replacement_was_reviewed(self):
        for (symbol, old), new in RENAMED.items():
            with self.subTest(symbol=symbol, parameter=old):
                stated = [item["triage"]["replacement"] for item in self.by_name[symbol, old]]
                self.assertIn(True, [text == new.name or text == f"parameter_added:{symbol}:{new.name}"
                                     for text in stated if text])
                added = self.by_id.get(f"parameter_added:{symbol}:{new.name}")
                if added is not None:
                    self.same_default(new.default, added["target"])

    def same_default(self, expected, stated: dict):
        default = stated.get("default")
        if expected is UNSTATED:
            self.assertTrue(stated["required"] or default["type"] not in ("bool", "int", "float", "none"))
        elif expected is None:
            self.assertEqual(default["type"], "none")
        else:
            self.assertEqual((default["type"], default["value"]), (type(expected).__name__, expected))

    @unittest.skipUnless(SIGNATURES.is_file(), "Needs the collected signatures of 1.8.0")
    def test_defaults_equal_the_signatures(self):
        names = json.loads(SIGNATURES.read_text(encoding="utf-8"))["names"]
        for (symbol, old), new in RENAMED.items():
            with self.subTest(symbol=symbol, parameter=old):
                stated = {item["name"]: item for item in names[symbol]["parameters"]}
                self.same_default(new.default, stated[new.name])

    def test_every_kept_setting_is_in_the_review(self):
        for (symbol, name), value in KEPT.items():
            with self.subTest(symbol=symbol, parameter=name):
                item, = [one for one in self.by_name[symbol, name] if one["change"] == "default_changed"]
                self.assertIn(str(value), f"{item['triage']['old_behaviour']} {item['triage']['action']}")

    def test_settings(self):
        self.assertTrue(same_setting(literal(1), literal(1.0)))
        self.assertTrue(same_setting(literal([1, 2]), literal((1, 2))))
        self.assertFalse(same_setting(literal(1), literal(True)))
        self.assertTrue(other_setting(literal(1), literal(2)))
        self.assertTrue(other_setting(literal(True), literal(False)))
        self.assertFalse(other_setting(literal("l1"), literal("manhattan")))
        self.assertTrue(other_setting(literal("a"), literal("b"), texts=True))
        self.assertFalse(other_setting(literal(None), literal(1)))


if __name__ == "__main__":
    unittest.main()
