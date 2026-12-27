import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from devresolve.catalog.build import derive, expected, merge, render
from devresolve.catalog.loader import SOURCE, CatalogError, load_catalog
from devresolve.catalog.schema import Entry

FIXTURE = Path(__file__).parent / "fixtures" / "catalog"
EVIDENCE = [{"version": "1.8.0", "source": "docstring", "object": "sklearn.example.Model", "section": "Parameters",
             "summary": "The parameter is described with its new default."}]


def candidate(change="default_changed", status="changes_results", **changes):
    triage = {"status": status, "reason": "The two docstrings state different defaults.", "conditions": [],
              "evidence": EVIDENCE, "old_behaviour": "The default is 1.", "new_behaviour": "The default is 2.",
              "action": None, "replacement": None, **changes.pop("triage", {})}
    return {"id": f"{change}:sklearn.example.Model:size", "change": change, "area": "core",
            "symbol": "sklearn.example.Model", "aliases": [], "parameter": "size",
            "prior": {"kind": "positional_or_keyword", "position": 2}, "target": None, **changes, "triage": triage}


class DeriveTests(unittest.TestCase):
    def test_documented_change_keeps_its_condition_and_is_never_called_tested(self):
        entry = derive(candidate(triage={"conditions": [{"parameter": "size", "state": "absent"}]}))
        self.assertEqual((entry.status, entry.verdict, entry.run_ids), ("documented_only", "not_tested", ()))
        self.assertEqual([item.text for item in entry.conditions], ["size is not set"])
        self.assertEqual((entry.kind, entry.position, entry.disposition), ("default_changed", 2, "finding"))

    def test_unknown_effect_stays_a_review_item_for_the_calls_it_can_reach(self):
        for change, state in (("parameter_removed", "present"), ("default_changed", "absent"),
                              ("kind_changed", "positional"), ("position_changed", "positional")):
            with self.subTest(change=change):
                entry = derive(candidate(change, "untriaged", triage={
                    "evidence": [], "old_behaviour": None, "new_behaviour": None}))
                self.assertEqual([item.state for item in entry.conditions], [state])
                self.assertEqual((entry.status, entry.disposition), ("untriaged", "review"))
                self.assertEqual(entry.old_behaviour, "Not established.")

    def test_addition_and_absent_effect_make_no_entry(self):
        self.assertIsNone(derive(candidate("parameter_added", "adds")))
        self.assertIsNone(derive(candidate(status="no_effect")))

    def test_new_parameter_that_affects_old_calls_is_a_finding(self):
        entry = derive(candidate("parameter_added", "warns", prior=None, triage={
            "conditions": [{"parameter": "size", "state": "absent"}]}))
        self.assertEqual((entry.kind, entry.position, entry.disposition), ("behaviour", None, "finding"))

    def test_change_that_only_reaches_the_keyword_has_no_position(self):
        entry = derive(candidate("parameter_removed", "breaks", triage={
            "conditions": [{"parameter": "size", "state": "keyword"}]}))
        self.assertEqual((entry.conditions[0].state, entry.position), ("present", None))

    def test_replacement_turns_a_removal_into_a_rename(self):
        self.assertEqual(derive(candidate("parameter_removed", "breaks")).kind, "removed")
        self.assertEqual(derive(candidate("parameter_removed", "breaks", triage={"replacement": "count"})).kind,
                         "renamed")

    def test_documented_entry_without_evidence_is_refused(self):
        with self.assertRaises(ValidationError):
            derive(candidate(triage={"evidence": []}))

    def test_alternatives_give_one_entry_each(self):
        # "uniform or kmeans" cannot be one entry, because its conditions must all hold.
        first, second = ([{"parameter": "size", "state": "absent"}, {"parameter": "mode", "state": "equals", "value": mode}]
                         for mode in ("uniform", "kmeans"))
        entries = merge([], [candidate(triage={"conditions": first, "alternatives": [second]})]).entries
        self.assertEqual([entry.conditions[1].value for entry in entries], ["uniform", "kmeans"])
        self.assertEqual([entry.id for entry in entries], ["default-changed-sklearn-example-model-size",
                                                           "default-changed-sklearn-example-model-size-2"])
        self.assertEqual(len({entry.family for entry in entries}), 1)

    def test_collected_keywords_are_no_parameter_of_a_call(self):
        # density(w, **kwargs) accepted any other name, so no call ever passes "kwargs".
        removed = candidate("parameter_removed", "breaks", prior={"kind": "var_keyword", "position": None},
                            triage={"conditions": [{"parameter": "size", "state": "present"}]})
        self.assertEqual(merge([], [removed]).entries, ())


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.verified = [entry for entry in load_catalog(FIXTURE).entries if entry.status == "verified"]
        self.assertTrue(self.verified)

    def test_verified_entry_replaces_the_triage_of_the_same_parameter(self):
        entry = self.verified[0]
        same = candidate("parameter_removed", "breaks", symbol=entry.symbol, parameter=entry.parameter, triage={
            "conditions": [{"parameter": entry.parameter, "state": entry.conditions[0].state,
                            **({"value": entry.conditions[0].value} if entry.conditions[0].state == "equals" else {})}]})
        self.assertEqual(merge([entry], [same]).entries, (entry,))
        alias = {**same, "symbol": "sklearn.example.other", "aliases": [entry.symbol]}
        self.assertEqual(merge([entry], [alias]).entries, (entry,))

    def test_another_parameter_of_the_same_symbol_is_kept(self):
        entry = self.verified[0]
        merged = merge([entry], [candidate(symbol=entry.symbol, parameter="unrelated")])
        self.assertEqual(len(merged.entries), 2)

    def test_change_for_other_calls_of_the_same_parameter_is_kept(self):
        base = self.verified[0].model_dump(mode="json", exclude_unset=True)
        absent = Entry.model_validate_json(json.dumps({**base, "conditions": [
            {"parameter": base["parameter"], "state": "absent"}]}))
        passed = candidate("parameter_removed", "breaks", symbol=absent.symbol, parameter=absent.parameter,
                           triage={"conditions": [{"parameter": absent.parameter, "state": "present"}]})
        self.assertEqual(len(merge([absent], [passed]).entries), 2)

    def test_order_of_the_candidates_does_not_change_the_file(self):
        items = [candidate(), candidate(symbol="sklearn.example.Other", id="default_changed:sklearn.example.Other:size")]
        self.assertEqual(render(merge(self.verified, items)), render(merge(self.verified, items[::-1])))

    def test_building_twice_gives_the_same_file(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "runs").mkdir()
            for path in (FIXTURE / "runs").glob("*.json"):
                (root / "runs" / path.name).write_bytes(path.read_bytes())
            first = (FIXTURE / "changes.json").read_bytes()
            (root / "changes.json").write_bytes(first)
            listed = {"prior": "1.3.2", "target": "1.8.0", "candidates": [candidate()]}
            (root / "candidates.json").write_text(json.dumps(listed), encoding="utf-8")
            once = render(expected(root))
            (root / "changes.json").write_bytes(once)
            self.assertEqual(render(expected(root)), once)
            self.assertIn(b"documented_only", once)
            listed["target"] = "1.7.0"
            (root / "candidates.json").write_text(json.dumps(listed), encoding="utf-8")
            with self.assertRaises(CatalogError):
                expected(root)


class ProductTests(unittest.TestCase):
    def test_product_catalog_matches_its_sources(self):
        self.assertEqual((SOURCE / "changes.json").read_bytes(), render(expected()))


if __name__ == "__main__":
    unittest.main()
