import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from devresolve_server.retrieval import SOURCE, build_index, search


OLD_QUERY = "mean_squared_error(y_true, y_pred, squared=False)"
NEW_QUERY = "mean_squared_error() got an unexpected keyword argument 'squared'. I need RMSE."
OLD_ID = "sklearn-1.3.2-mean_squared_error-signature"
NEW_IDS = ["sklearn-1.8.0-mean_squared_error-signature", "sklearn-1.8.0-root_mean_squared_error-signature"]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.index = Path(self.directory.name) / "metrics.sqlite"
        self.count = build_index(SOURCE, self.index)

    def test_build(self):
        self.assertEqual(self.count, 3)
        self.assertTrue(self.index.is_file())

    def test_old_target(self):
        result = search(OLD_QUERY, "1.3.2", self.index)
        self.assertEqual(result["status"], "retrieved")
        self.assertEqual([source["id"] for source in result["sources"]], [OLD_ID])
        passage = result["sources"][0]
        self.assertEqual(passage["version"], "1.3.2")
        self.assertIn("squared=False", passage["text"])
        self.assertIn("/1.3/", passage["url"])
        self.assertIn("RMSE", passage["text"])

    def test_new_target(self):
        result = search(NEW_QUERY, "1.8.0", self.index)
        self.assertEqual(result["status"], "retrieved")
        self.assertEqual([source["id"] for source in result["sources"]], NEW_IDS)
        self.assertEqual([source["rank"] for source in result["sources"]], [1, 2])
        for source in result["sources"]:
            self.assertEqual(source["version"], "1.8.0")
            self.assertIn("/1.8/", source["url"])
        self.assertIn("no squared keyword", result["sources"][0]["text"])
        self.assertIn("computes root mean squared error", result["sources"][1]["text"])

    def test_stable_rank_after_rebuild(self):
        first = search(NEW_QUERY, "1.8.0", self.index)
        self.assertEqual(first, search(NEW_QUERY, "1.8.0", self.index))
        build_index(SOURCE, self.index)
        self.assertEqual(first, search(NEW_QUERY, "1.8.0", self.index))

    def test_missing_target(self):
        result = search(NEW_QUERY, None, self.index)
        self.assertEqual(result["status"], "ask")
        self.assertEqual(result["question"].count("?"), 1)
        self.assertIn("failing Python interpreter", result["question"])
        self.assertEqual(result["sources"], [])

    def test_unsupported_target(self):
        result = search(OLD_QUERY, "1.3.1", self.index)
        self.assertEqual(result["status"], "abstain")
        self.assertEqual(result["sources"], [])
        self.assertIn("Unsupported", result["reason"])

    def test_unrelated_or_empty_report(self):
        for report in ("", "  ", "My OneHotEncoder has an unexpected keyword argument", "How do I deploy a server?"):
            with self.subTest(report=report):
                result = search(report, "1.8.0", self.index)
                self.assertEqual(result["status"], "abstain")
                self.assertEqual(result["sources"], [])

    def test_query_special_characters(self):
        result = search('"mean_squared_error" (squared=False); * OR - \' DROP TABLE passages; --', "1.8.0", self.index)
        self.assertEqual([source["id"] for source in result["sources"]], NEW_IDS)
        self.assertEqual(search('" OR * ( - )', "1.8.0", self.index)["sources"], [])
        self.assertEqual(search(NEW_QUERY, "1.8.0' OR 1=1 --", self.index)["sources"], [])

    def test_missing_evidence_does_not_replace_index(self):
        manifest = Path(self.directory.name) / "incomplete.json"
        rows = json.loads(SOURCE.read_text(encoding="utf-8"))
        manifest.write_text(json.dumps(rows[:-1]), encoding="utf-8")
        previous = self.index.read_bytes()
        with self.assertRaisesRegex(ValueError, "Missing required evidence"):
            build_index(manifest, self.index)
        self.assertEqual(previous, self.index.read_bytes())

    def test_reject_wrong_version_and_changed_text(self):
        manifest = Path(self.directory.name) / "invalid.json"
        rows = json.loads(SOURCE.read_text(encoding="utf-8"))
        rows[0]["version"] = "1.3.1"
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unexpected or duplicate evidence"):
            build_index(manifest, self.index)
        rows[0]["version"] = "1.3.2"
        rows[0]["text"] = "changed evidence"
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            build_index(manifest, self.index)

    def test_missing_or_incomplete_index(self):
        missing = self.index.with_name("absent.sqlite")
        with self.assertRaisesRegex(ValueError, "Index|index"):
            search(NEW_QUERY, "1.8.0", missing)
        self.assertFalse(missing.exists())
        with sqlite3.connect(self.index) as db:
            db.execute("DELETE FROM passages WHERE symbol = 'root_mean_squared_error'")
        db.close()
        with self.assertRaisesRegex(ValueError, "missing required evidence"):
            search(NEW_QUERY, "1.8.0", self.index)

    def test_numerical_migration(self):
        self.assertEqual(search(NEW_QUERY, "1.8.0", self.index)["sources"][1]["symbol"], "root_mean_squared_error")
        truth, predicted = [0, 0], [0, 4]
        mse = sum((a - b) ** 2 for a, b in zip(truth, predicted)) / len(truth)
        self.assertEqual(mse, 8.0)
        self.assertTrue(math.isclose(math.sqrt(mse), 2.8284271247461903, rel_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
