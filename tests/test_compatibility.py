"""Verified behavior from scanned, never-executed authored calls."""

from pathlib import Path
import tempfile
import unittest

from scipy.sparse import issparse
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder

from devresolve_server.investigation_schemas import Explain, RenameArg
from devresolve_server.retrieval import CORPUS, build_index
from devresolve.compatibility import CompatibilityReviewer, Finding
from devresolve.scanner import scan
from evals.action_checks import preserve_rmse, dense_categories, cluster_membership


class CompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.index = Path(cls.temp.name) / "review.sqlite"
        build_index(CORPUS, cls.index)
        cls.reviewer = CompatibilityReviewer(cls.index)

    def finding(self, expression, *, prior="1.3.2", target="1.8.0", reviewer=None):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "case.py").write_text(
                "from sklearn.metrics import mean_squared_error, root_mean_squared_error\n"
                "from sklearn.preprocessing import OneHotEncoder\n"
                "from sklearn.cluster import AgglomerativeClustering\n" + expression + "\n")
            result = scan(root)
            self.assertEqual(result.status, "complete")
            self.assertEqual(len(result.calls), 1)
            return (reviewer or self.reviewer).review(result.calls[0], prior, target)

    def test_rmse_and_ordinary_mse(self):
        root = self.finding("mean_squared_error([], [], squared=False)")
        self.assertEqual(root.status, "migration_required")
        self.assertTrue(preserve_rmse(root.action))
        ordinary = self.finding("mean_squared_error([], [], squared=True)")
        self.assertEqual(ordinary.status, "migration_required")
        self.assertIsInstance(ordinary.action, Explain)
        self.assertEqual(ordinary.action.drop, ["squared"])
        self.assertEqual(mean_squared_error([0, 0], [0, 4]), 8)
        self.assertFalse(preserve_rmse(ordinary.action))
        self.assertEqual(Finding.model_validate_json(root.model_dump_json()), root)

    def test_encoder_boolean_intent(self):
        dense = self.finding("OneHotEncoder(sparse=False)")
        self.assertTrue(dense_categories(dense.action))
        sparse = self.finding("OneHotEncoder(sparse=True)")
        self.assertIsInstance(sparse.action, RenameArg)
        self.assertIs(sparse.action.value, True)
        self.assertTrue(issparse(OneHotEncoder(sparse_output=sparse.action.value).fit_transform([["a"], ["b"]])))
        self.assertFalse(dense_categories(sparse.action))

    def test_cluster_preserves_metric_linkage(self):
        finding = self.finding("AgglomerativeClustering(affinity='manhattan', linkage='average')")
        self.assertTrue(cluster_membership(finding.action))
        bad = self.finding("AgglomerativeClustering(affinity='euclidean', linkage='average')")
        self.assertFalse(cluster_membership(bad.action))

    def test_older_version_and_deprecation(self):
        old = self.finding("mean_squared_error([], [], squared=False)", target="1.3.2")
        self.assertEqual(old.status, "compatible")
        self.assertEqual(old.action.arguments, {"squared": False})
        self.assertEqual(self.finding("OneHotEncoder(sparse=False)", target="1.3.2").status, "deprecated")
        self.assertEqual(self.finding("AgglomerativeClustering(affinity='manhattan', linkage='average')",
                                      target="1.3.2").status, "deprecated")

    def test_already_correct_and_default(self):
        for expression in ("root_mean_squared_error([], [])", "OneHotEncoder(sparse_output=False)",
                           "AgglomerativeClustering(metric='manhattan', linkage='average')",
                           "mean_squared_error([], [])", "OneHotEncoder()", "AgglomerativeClustering()"):
            with self.subTest(expression=expression):
                finding = self.finding(expression)
                self.assertEqual(finding.status, "compatible")
                self.assertEqual(finding.impact, "none")
                self.assertTrue(all(source.version == "1.8.0" for source in finding.sources))

    def test_dynamic_conflicting_and_invalid(self):
        for expression in ("mean_squared_error([], [], squared=flag)", "OneHotEncoder(sparse=False, sparse_output=True)",
                           "OneHotEncoder(**kwargs)", "AgglomerativeClustering(affinity='manhattan', linkage='ward')",
                           "OneHotEncoder(False)", "mean_squared_error([], [], squared=1)",
                           "AgglomerativeClustering(metric=None)", "OneHotEncoder(sparse=flag)"):
            with self.subTest(expression=expression):
                finding = self.finding(expression)
                self.assertEqual(finding.certainty, "uncertain")
                self.assertIsNone(finding.action)
                self.assertFalse(finding.sources)

    def test_unreviewed_arguments_and_missing_metric_inputs(self):
        for expression in (
            "mean_squared_error(squared=False)",
            "mean_squared_error(y, squared=False)",
            "mean_squared_error(y, p, squared=False, unexpected=True)",
            "OneHotEncoder(sparse_output=False, unexpected=True)",
            "AgglomerativeClustering(metric='manhattan', linkage='average', unexpected=True)",
        ):
            with self.subTest(expression=expression):
                finding = self.finding(expression)
                self.assertEqual(finding.status, "unresolved")
                self.assertIsNone(finding.action)

    def test_named_data_arguments(self):
        def review(expression):
            with tempfile.TemporaryDirectory() as folder:
                (Path(folder) / "case.py").write_text(
                    "from sklearn.metrics import mean_squared_error, root_mean_squared_error\n" + expression + "\n")
                call, = scan(Path(folder), data_keywords=True).calls
                return self.reviewer.review(call, "1.3.2", "1.8.0")

        for expression in ("mean_squared_error(y_true=a, y_pred=b, squared=False)",
                           "mean_squared_error(a, y_pred=b, squared=False, sample_weight=w)"):
            with self.subTest(expression=expression):
                finding = review(expression)
                self.assertEqual(finding.status, "migration_required")
                self.assertTrue(preserve_rmse(finding.action))
        self.assertEqual(review("root_mean_squared_error(y_true=a, y_pred=b)").status, "compatible")
        for expression in ("mean_squared_error(y_pred=b, squared=False)", "mean_squared_error(a, y_true=a, squared=False)",
                           "mean_squared_error(y_true=a, y_pred=b, squared=False, unexpected=True)"):
            with self.subTest(expression=expression):
                self.assertEqual(review(expression).status, "unresolved")

    def test_unsupported_missing_target_and_evidence(self):
        expression = "mean_squared_error([], [], squared=False)"
        self.assertEqual(self.finding(expression, target="1.3.1").status, "unsupported")
        self.assertEqual(self.finding(expression, target=None).status, "unresolved")
        missing = self.finding(expression, reviewer=CompatibilityReviewer(self.index.with_name("missing.sqlite")))
        self.assertEqual(missing.status, "insufficient_evidence")
        self.assertIsNone(missing.action)
        self.assertEqual(missing.sources, [])
