"""The catalog contract refuses claims that its saved runs do not support."""

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from pydantic import ValidationError

from devresolve.catalog.loader import (DATA, MAX_BYTES, CatalogError, UnsupportedVersion, load_catalog, load_run,
                                          require_versions)
from devresolve.catalog.result import CheckResult
from devresolve.catalog.schema import Catalog, Condition, Entry, Run, run_id

EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "catalog"


def content(path: Path = EXAMPLE / "changes.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class CatalogSchemaTests(unittest.TestCase):
    def setUp(self):
        self.verified, self.documented = content()["entries"]

    def refused(self, entry: dict, message: str = ""):
        with self.assertRaises(ValidationError) as caught:
            Entry.model_validate_json(json.dumps(entry))
        self.assertIn(message, str(caught.exception))

    def test_example_catalog_loads(self):
        catalog = load_catalog(EXAMPLE)
        self.assertEqual([entry.status for entry in catalog.entries], ["verified", "documented_only"])
        self.assertEqual(catalog.digest, load_catalog(EXAMPLE).digest)
        self.assertEqual(len(catalog.for_symbol("sklearn.cluster.KMeans")), 1)
        self.assertEqual(catalog.for_symbol("sklearn.cluster.DBSCAN"), ())

    def test_refuses_verified_without_a_run(self):
        self.refused({**self.verified, "run_ids": []}, "needs a saved run")

    def test_refuses_verified_without_a_test(self):
        self.refused({**self.verified, "verdict": "not_tested"}, "cannot be untested")

    def test_refuses_untested_claims(self):
        self.refused({**self.documented, "verdict": "breaks"}, "Only a verified entry")
        self.refused({**self.documented, "run_ids": self.verified["run_ids"]}, "Only a verified entry")
        self.refused({**self.documented, "evidence": []}, "documentation evidence")
        self.refused({**self.documented, "status": "untriaged"}, "needs a reason")

    def test_refuses_unknown_fields_versions_and_verdicts(self):
        for change in ({"note": "x"}, {"prior": "1.3.1"}, {"target": "1.8.1"}, {"prior": "1.8.0"},
                       {"verdict": "safe"}, {"status": "reviewed"}, {"kind": "moved"}, {"symbol": "numpy.array"}):
            with self.subTest(change=change):
                self.refused({**self.verified, **change})

    def test_refuses_duplicate_ids(self):
        data = content()
        data["entries"].append(copy.deepcopy(data["entries"][0]))
        with self.assertRaises(ValidationError):
            Catalog.model_validate_json(json.dumps(data))

    def test_refuses_local_paths(self):
        for text in ("See C:\\Users\\someone\\file.py", "See /home/someone/file.py", "in lib/site-packages/sklearn"):
            with self.subTest(text=text):
                self.refused({**self.verified, "old_behaviour": text}, "local path")

    def test_conditions_are_typed(self):
        no = Condition(parameter="squared", state="equals", value=False)
        self.assertTrue(no.met_by(False))
        self.assertFalse(no.met_by(0))
        self.assertFalse(no.met_by(None))
        self.assertTrue(Condition(parameter="n_init", state="equals", value=None).met_by(None))
        self.assertFalse(Condition(parameter="n_init", state="absent").met_by(None))
        for bad in ({"state": "absent", "value": None}, {"state": "equals"},
                    {"state": "equals", "value": float("nan")}, {"state": "equals", "value": [1]}):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                Condition(parameter="squared", **bad)

    def test_positional_conditions_and_aliases(self):
        moved = {**self.documented, "conditions": [{"parameter": "n_init", "state": "positional"}]}
        self.refused(moved, "needs the position")
        entry = Entry.model_validate_json(json.dumps({**moved, "position": 1}))
        self.assertEqual(entry.conditions[0].text, "n_init is passed by position")
        own = {**self.documented, "conditions": [{"parameter": "n_init", "state": "absent", "position": 1}]}
        self.refused(own, "states the position of its own parameter")
        other = {**self.documented, "conditions": [{"parameter": "init", "state": "absent", "position": 1}]}
        self.assertEqual(Entry.model_validate_json(json.dumps(other)).conditions[0].position, 1)
        self.refused({**self.verified, "aliases": [self.verified["symbol"]]}, "Aliases")
        data = content()
        data["entries"][1]["aliases"] = ["sklearn.cluster.public.KMeans"]
        catalog = Catalog.model_validate_json(json.dumps(data))
        self.assertEqual(len(catalog.for_symbol("sklearn.cluster.public.KMeans")), 1)

    def test_disposition(self):
        def disposition(entry, **change):
            return Entry.model_validate_json(json.dumps({**entry, **change})).disposition
        self.assertEqual(disposition(self.verified), "finding")
        self.assertEqual(disposition(self.documented), "finding")
        self.assertEqual(disposition(self.documented, kind="added"), "none")
        self.assertEqual(disposition(self.verified, verdict="unresolved"), "review")
        self.assertEqual(disposition(self.verified, verdict="within_random_variation"), "none")
        self.assertEqual(disposition(self.documented, status="untriaged", reason="No text."), "review")


class CatalogLoaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "catalog"
        shutil.copytree(EXAMPLE, self.root)
        self.run_file = next((self.root / "runs").glob("*.json"))

    def refused(self, message: str):
        with self.assertRaises(CatalogError) as caught:
            load_catalog(self.root)
        self.assertIn(message, str(caught.exception))
        self.assertNotIn(str(self.root), str(caught.exception))

    def save(self, path: Path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_missing_run(self):
        self.run_file.unlink()
        self.refused("is missing")

    def test_edited_run(self):
        run = content(self.run_file)
        run["prior_result"] = {"value": 8.0}
        self.save(self.run_file, run)
        self.refused("does not match its id")

    def test_renamed_run(self):
        other = self.root / "runs" / ("0" * 16 + ".json")
        self.run_file.rename(other)
        with self.assertRaisesRegex(CatalogError, "another name"):
            load_run(self.root / "runs", "0" * 16)

    def test_run_that_does_not_support_the_verdict(self):
        data = content(self.root / "changes.json")
        data["entries"][0]["verdict"] = "warns"
        self.save(self.root / "changes.json", data)
        self.refused("supports its verdict")

    def test_run_between_equal_versions_supports_no_entry(self):
        run = content(self.run_file)
        run["target_environment"] = run["prior_environment"]
        run["id"] = run_id(run)
        self.save(self.root / "runs" / f"{run['id']}.json", run)
        data = content(self.root / "changes.json")
        data["entries"][0]["run_ids"] = [run["id"]]
        self.save(self.root / "changes.json", data)
        self.refused("other versions")

    def test_run_refuses_local_paths_and_untested(self):
        for change in ({"prior_result": {"file": "C:\\Users\\someone\\x"}}, {"verdict": "not_tested"}):
            run = {**content(self.run_file), **change}
            run["id"] = run_id(run)
            with self.subTest(change=change), self.assertRaises(ValidationError):
                Run.model_validate_json(json.dumps(run))

    def test_broken_files(self):
        path = self.root / "changes.json"
        for text, message in (("{", "could not be read"), ('{"entries":[],"entries":[]}', "repeats a key"),
                              ('{"catalog_version":NaN}', "not valid JSON")):
            path.write_text(text, encoding="utf-8")
            with self.subTest(text=text):
                self.refused(message)

    def test_oversized_file_is_refused_before_it_is_parsed(self):
        path = self.root / "changes.json"
        path.write_bytes(path.read_bytes().rstrip() + b" " * MAX_BYTES)
        self.refused("too large")

    def test_only_the_exact_upgrade_is_supported(self):
        require_versions("1.3.2", "1.8.0")
        for pair in (("1.3.1", "1.8.0"), ("1.3.2", "1.8.1"), ("1.8.0", "1.3.2"), ("1.3.2", "1.3.2"), ("1.3", "1.8")):
            with self.subTest(pair=pair), self.assertRaises(UnsupportedVersion):
                require_versions(*pair)

    def test_product_catalog_is_intact(self):
        catalog = load_catalog()
        cited = {run for entry in catalog.entries for run in entry.run_ids}
        stored = {path.stem for path in (DATA / "runs").glob("*.json")}
        self.assertEqual(cited, stored, "Every saved run is cited, and every cited run is saved.")


class CheckResultTests(unittest.TestCase):
    def result(self, **change):
        data = dict(result_version=1, status="complete", prior="1.3.2", target="1.8.0", catalog_digest="0" * 64,
                    findings=[], not_analysed=[], coverage=dict.fromkeys(
                        ("files_inspected", "files_skipped", "notebooks_inspected", "cells_inspected", "calls_checked",
                         "calls_without_known_change", "calls_outside_catalog"), 0))
        return CheckResult.model_validate_json(json.dumps({**data, **change}))

    def test_exit_codes(self):
        skipped = dict(path="a.py", cell=None, line=None, column=None, reason="unreadable_file", symbol=None,
                       detail="The file could not be parsed.", entry_ids=[])
        self.assertEqual(self.result().exit_code, 0)
        self.assertEqual(self.result(status="failed").exit_code, 2)
        self.assertEqual(self.result(status="partial", not_analysed=[skipped]).exit_code, 3)
        with self.assertRaises(ValidationError):
            self.result(status="partial")


if __name__ == "__main__":
    unittest.main()
