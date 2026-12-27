from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from devresolve_server.retrieval import (CORPUS, _candidate_rows, _prefer_module, build_index,
                                   exact_symbols, query_terms, search)


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.index = Path(self.directory.name) / "retrieval.sqlite"
        build_index(CORPUS, self.index)

    def test_global_top_five_loses_exact_target_and_ties_are_stable(self):
        with sqlite3.connect(":memory:") as db:
            db.row_factory = sqlite3.Row
            db.execute("""CREATE VIRTUAL TABLE passages USING fts5(
                passage_id UNINDEXED, source_id UNINDEXED, version UNINDEXED,
                symbol, module UNINDEXED, section UNINDEXED, url UNINDEXED, anchor UNINDEXED,
                text, verification UNINDEXED, historical_version UNINDEXED,
                tokenize = "unicode61 tokenchars '_'")""")
            for number in reversed(range(7)):
                version = "1.8.0" if number == 6 else "1.3.2"
                db.execute("INSERT INTO passages VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (f"p{number}", f"source{number}", version, "SyntheticApi", "sklearn.metrics",
                            "signature", "https://example.com", "test", "SyntheticApi equal terms", "verified", ""))
            global_pool = _candidate_rows(db, ["syntheticapi"], {"syntheticapi"}, None)
            safe_pool = _candidate_rows(db, ["syntheticapi"], {"syntheticapi"}, "1.8.0")
        self.assertEqual([row["id"] for row in global_pool], [f"p{i}" for i in range(7)])
        self.assertEqual(len({row["bm25"] for row in global_pool}), 1)
        self.assertEqual([row for row in global_pool[:5] if row["version"] == "1.8.0"], [])
        self.assertEqual([row["id"] for row in safe_pool[:5]], ["p6"])

    def test_fully_qualified_and_short_symbols_are_exact(self):
        self.assertEqual(exact_symbols("sklearn.metrics.mean_squared_error"), {"mean_squared_error"})
        self.assertEqual(exact_symbols("OneHotEncoder, AgglomerativeClustering"), {"onehotencoder", "agglomerativeclustering"})
        self.assertEqual(exact_symbols("sklearn.metrics.root_mean_squared_error"), {"root_mean_squared_error"})
        self.assertEqual(exact_symbols("numpy.mean_squared_error root_mean_squared_error_extra"), set())
        result = search("sklearn.metrics.root_mean_squared_error", "1.8.0", self.index)
        self.assertEqual(result["diagnostics"]["exact_symbols"], ["root_mean_squared_error"])
        self.assertEqual(result["sources"][0]["symbol"], "root_mean_squared_error")

    def test_safe_terms_preserve_parameters_and_values(self):
        terms = query_terms("'sparse_output=False' OR *; affinity='manhattan' --", set())
        self.assertIn("sparse_output false", terms)
        self.assertIn("affinity manhattan", terms)
        self.assertNotIn("or", terms)
        result = search("\"OneHotEncoder\" sparse_output=False * - : ( )", "1.8.0", self.index)
        self.assertEqual(result["status"], "retrieved")
        self.assertTrue(all(row["version"] == "1.8.0" for row in result["sources"]))

    def test_migration_evidence_and_source_metadata(self):
        queries = [("mean_squared_error squared=False RMSE", {"mean_squared_error-signature", "root_mean_squared_error-signature"}),
                   ("OneHotEncoder sparse=False dense output", {"OneHotEncoder-signature", "OneHotEncoder-sparse_output"}),
                   ("AgglomerativeClustering affinity=manhattan linkage=average", {"AgglomerativeClustering-signature", "AgglomerativeClustering-metric", "AgglomerativeClustering-linkage"})]
        for report, required in queries:
            with self.subTest(report=report):
                sources = search(report, "1.8.0", self.index)["sources"]
                self.assertTrue({f"sklearn-1.8.0-{suffix}" for suffix in required}.issubset({row["id"] for row in sources}))
                for row in sources:
                    self.assertEqual(row["version"], "1.8.0")
                    self.assertTrue(row["module"].startswith("sklearn."))
                    self.assertTrue(row["section"])
                    self.assertEqual(row["url"], row["canonical_url"] + "#" + row["anchor"])
                    self.assertEqual(row["retrieval_method"], "lexical")

    def test_natural_language_rebuild_stability_and_no_model_default(self):
        report = "Categorical features encoded as a dense array rather than sparse matrix"
        with patch("devresolve_server.module_routing.trusted_metadata", side_effect=AssertionError("default must not access model")):
            before = search(report, "1.8.0", self.index)
            self.assertEqual(before, search(report, "1.8.0", self.index))
            build_index(CORPUS, self.index)
            self.assertEqual(before, search(report, "1.8.0", self.index))
        self.assertTrue(any(row["id"] == "sklearn-1.8.0-OneHotEncoder-sparse_output" for row in before["sources"]))

    def test_synthetic_wrong_module_preference_preserves_pool_and_bound(self):
        rows = [{"id": "a", "module": "sklearn.metrics", "historical_version": ""},
                {"id": "b", "module": "sklearn.preprocessing", "historical_version": ""},
                {"id": "c", "module": "sklearn.cluster", "historical_version": ""},
                {"id": "d", "module": "sklearn.metrics", "historical_version": ""},
                {"id": "e", "module": "sklearn.cluster", "historical_version": ""},
                {"id": "f", "module": "sklearn.cluster", "historical_version": "1.4"}]
        reranked = _prefer_module(rows, "cluster", set())
        ids = [row["id"] for row in reranked]
        self.assertEqual(ids, ["a", "c", "b", "e", "d", "f"])
        self.assertEqual({row["id"] for row in rows}, set(ids))
        self.assertEqual(_prefer_module(rows, "unsupported", set()), rows)
        self.assertEqual(_prefer_module(rows, "cluster", {"mean_squared_error"}), rows)

    def test_missing_or_invalid_preference_fallback(self):
        report = "metric linkage Manhattan distance average"
        baseline = search(report, "1.8.0", self.index)
        for prediction in ({"module": None, "model_available": False}, {"module": "unknown", "model_available": True},
                           {"module": ["invalid"], "model_available": True}, None):
            with self.subTest(prediction=prediction):
                assisted = search(report, "1.8.0", self.index, module_predictor=lambda _: prediction)
                self.assertEqual(assisted["sources"], baseline["sources"])
                self.assertFalse(assisted["diagnostics"]["preference_applied"])

    def test_exact_symbol_preference_ineligible(self):
        report = "mean_squared_error squared=False RMSE"
        def unexpected(_):
            raise AssertionError("Model must not run on explicit symbols")
        before = search(report, "1.8.0", self.index)
        after = search(report, "1.8.0", self.index, module_predictor=unexpected)
        self.assertEqual(before["sources"], after["sources"])
        self.assertFalse(after["diagnostics"]["preference_eligible"])

    def test_safety_missing_unsupported_and_conflicting_runtime(self):
        cases = [("OneHotEncoder", None, "ask"), ("OneHotEncoder sparse=False", "1.3.1", "abstain"),
                 ("pandas.DataFrame.sparse returns a dense array", "1.8.0", "abstain"),
                 ("Running scikit-learn 1.3.2 and mean_squared_error fails", "1.8.0", "ask"),
                 ("OneHotEncoder rejects sparse as an unexpected keyword", "1.3.2", "ask"),
                 ("", "1.8.0", "abstain"), ("How do I deploy a server?", "1.8.0", "abstain"),
                 ("x" * 4001, "1.8.0", "abstain")]
        for report, target, status in cases:
            with self.subTest(report=report[:100], target=target):
                response = search(report, target, self.index)
                self.assertEqual(response["status"], status)
                self.assertEqual(response["sources"], [])


if __name__ == "__main__":
    unittest.main()
