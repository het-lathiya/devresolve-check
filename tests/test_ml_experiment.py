from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from devresolve_server.ml_data import split_dataset
from devresolve_server.ml_experiment import (CONFIGS, ABSTAIN, baseline_predictions, evaluate,
                                       make_model, metrics, no_symbol_indices, partition_data,
                                       save_model, train)
from devresolve_server.module_routing import package_versions, recognized_modules, route, rule_module
from devresolve_server.retrieval import CORPUS, build_index, search
from tests.test_ml_data import synthetic_snapshot


class ModelTests(unittest.TestCase):
    def test_symbol_and_conflict_rules(self):
        self.assertEqual(rule_module("sklearn.metrics.mean_squared_error()"), "metrics")
        self.assertEqual(rule_module("OneHotEncoder and OrdinalEncoder"), "preprocessing")
        self.assertEqual(rule_module("AgglomerativeClustering()"), "cluster")
        self.assertIsNone(rule_module("unknown_api and vague text"))
        self.assertIsNone(rule_module("KMeans and OneHotEncoder"))
        self.assertEqual(recognized_modules("KMeans and OneHotEncoder"), {"cluster", "preprocessing"})

    def test_majority_and_rule_fallback(self):
        result = baseline_predictions(["metrics", "cluster", "cluster"], ["OneHotEncoder", "ambiguous text", "KMeans and mean_squared_error"])
        self.assertEqual(result["majority"], ["cluster"] * 3)
        self.assertEqual(result["exact_symbol"], ["preprocessing", ABSTAIN, ABSTAIN])
        self.assertEqual(result["exact_symbol_majority"], ["preprocessing", "cluster", "cluster"])

    def test_per_class_order_and_abstention(self):
        result = metrics(["metrics", "preprocessing", "cluster", "metrics"], ["metrics", ABSTAIN, "metrics", ABSTAIN])
        self.assertEqual(result["rows"], ["metrics", "preprocessing", "cluster"])
        self.assertEqual(result["columns"], ["metrics", "preprocessing", "cluster", ABSTAIN])
        self.assertEqual(result["matrix"], [[1, 0, 0, 1], [0, 0, 0, 1], [1, 0, 0, 0]])
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["accuracy"], 0.25)
        self.assertEqual(metrics([], [])["macro_f1"], None)

    def test_no_symbol_slice(self):
        self.assertEqual(no_symbol_indices(["loss changes", "OneHotEncoder", "KMeans and mean_squared_error", "unknown_api"]), [0, 3])

    def test_training_only_word_and_character_vocabulary(self):
        config = next(config for config in CONFIGS if config["family"] == "logistic" and config["feature"] == "combined")
        texts = ["loss score residual", "loss score calculation", "categorical encode shape", "categorical encode array", "cluster distance centroid", "cluster distance linkage"]
        labels = ["metrics", "metrics", "preprocessing", "preprocessing", "cluster", "cluster"]
        model = make_model(config).fit(texts, labels)
        word, char = (vectorizer for _, vectorizer in model.named_steps["tfidf"].transformer_list)
        self.assertNotIn("validationonly", word.vocabulary_)
        self.assertNotIn("testonly", word.vocabulary_)
        self.assertNotIn("zzz", char.vocabulary_)
        idf = word.idf_.copy()
        model.predict(["validationonly zzz", "testonly zzz"])
        self.assertNotIn("validationonly", word.vocabulary_)
        self.assertTrue((idf == word.idf_).all())

    def test_both_model_families_train_and_predict(self):
        snapshot = synthetic_snapshot()
        split = split_dataset(snapshot)
        train_text, train_labels = partition_data(snapshot, split, "train")
        validation_text, validation_labels = partition_data(snapshot, split, "validation")
        for family in ("logistic", "svm"):
            config = next(config for config in CONFIGS if config["family"] == family and config["feature"] == "word")
            model = make_model(config).fit(train_text, train_labels)
            predictions = model.predict(validation_text).tolist()
            self.assertEqual(len(predictions), len(validation_labels))
            self.assertTrue(set(predictions).issubset(set(train_labels)))

    def test_validation_selection_precedes_test_and_repeatability(self):
        snapshot = synthetic_snapshot()
        split = split_dataset(snapshot)
        with patch("devresolve_server.ml_experiment.partition_data", wraps=partition_data) as calls:
            selection = train(snapshot, split)
            self.assertEqual([call.args[2] for call in calls.call_args_list], ["train", "validation"])
        repeated = train(snapshot, split)
        self.assertEqual(selection, repeated)
        report, _ = evaluate(snapshot, split, selection)
        report_again, _ = evaluate(snapshot, split, repeated)
        self.assertEqual(report, report_again)
        self.assertEqual(len(report["test"]), 5)
        self.assertFalse(report["enabled_by_default"])

    def test_missing_or_tampered_model_fallback_and_explicit_score(self):
        snapshot = synthetic_snapshot()
        split = split_dataset(snapshot)
        texts, labels = partition_data(snapshot, split, "train")
        config = next(config for config in CONFIGS if config["family"] == "svm" and config["feature"] == "word")
        fitted = make_model(config).fit(texts, labels)
        selection = {"digest": "a" * 64, "dataset_digest": snapshot["digest"], "split_digest": split["digest"],
                     "versions": package_versions(), "candidate": config}
        with TemporaryDirectory() as directory:
            artifact = Path(directory) / "model.joblib"
            metadata = artifact.with_suffix(".json")
            with patch("devresolve_server.module_routing.ARTIFACT", artifact), patch("devresolve_server.module_routing.METADATA", metadata), \
                 patch("devresolve_server.ml_experiment.ARTIFACT", artifact), patch("devresolve_server.ml_experiment.METADATA", metadata):
                self.assertFalse(route("vague report", True)["model_available"])
                self.assertEqual(route("KMeans", True)["module"], "cluster")
                save_model(fitted, selection)
                self.assertEqual(route("mean_squared_error", True)["method"], "exact_symbol")
                self.assertEqual(route("vague distance partition", False)["method"], "abstain")
                result = route("distance centroid partition hierarchy", True)
                self.assertEqual(result["method"], "svm")
                self.assertEqual(result["score_type"], "decision_function_margin")
                artifact.write_bytes(b"tampered")
                self.assertFalse(route("vague report", True)["model_available"])

    def test_search_independent_of_model(self):
        with TemporaryDirectory() as directory:
            index = Path(directory) / "index.sqlite"
            build_index(CORPUS, index)
            with patch("devresolve_server.module_routing.ARTIFACT", Path(directory) / "absent.joblib"):
                self.assertEqual(route("unknown report", True)["method"], "abstain")
                for version in ("1.3.2", "1.8.0"):
                    result = search("mean_squared_error squared=False RMSE", version, index)
                    self.assertTrue(all(row["version"] == version for row in result["sources"]))
                self.assertEqual(search("mean_squared_error", "1.3.1", index)["sources"], [])
                self.assertTrue(any(row["symbol"] == "root_mean_squared_error" for row in search("mean_squared_error RMSE", "1.8.0", index)["sources"]))


if __name__ == "__main__":
    unittest.main()
