from pathlib import Path
import tempfile
import unittest

from devresolve_server.retrieval import CORPUS, build_index
from devresolve.comparison import compare
from devresolve.compatibility import CompatibilityReviewer


IMPORTS = ("from sklearn.metrics import mean_squared_error, root_mean_squared_error\n"
           "from sklearn.preprocessing import OneHotEncoder\n"
           "from sklearn.cluster import AgglomerativeClustering\n")


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.index = Path(cls.temp.name) / "index.sqlite"
        build_index(CORPUS, cls.index)
        cls.reviewer = CompatibilityReviewer(cls.index)

    def paired(self, before, after, *, before_name="pipeline.py", after_name="pipeline.py",
               prior="1.3.2", target="1.8.0"):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old, new = root / "before", root / "after"
            old.mkdir()
            new.mkdir()
            (old / before_name).write_text(IMPORTS + before, encoding="utf-8")
            (new / after_name).write_text(IMPORTS + after, encoding="utf-8")
            return compare(old, new, prior, target, self.reviewer)

    def single(self, before, after):
        result = self.paired("value = " + before, "# inserted line\n\nvalue = " + after)
        self.assertEqual(result.status, "complete")
        self.assertEqual(len(result.findings), 1)
        return result.findings[0]

    def test_silent_rmse_loss(self):
        row = self.single("mean_squared_error(y,p,squared=False)", "mean_squared_error(y,p)")
        self.assertEqual(row.status, "behavior_change")
        self.assertIn("2.828427", row.expected_behavior)
        self.assertIn("8", row.observed_change)
        self.assertEqual(row.action.new, "root_mean_squared_error")
        self.assertNotEqual(row.before.line, row.after.line)
        self.assertTrue(all(source.version == "1.8.0" for source in row.sources))

    def test_correct_rmse_and_ordinary_mse(self):
        for before, after in (("mean_squared_error(y,p,squared=False)", "root_mean_squared_error(y,p)"),
                              ("mean_squared_error(y,p,squared=True)", "mean_squared_error(y,p)")):
            self.assertEqual(self.single(before, after).status, "preserved")

    def test_encoder_boolean_changes(self):
        self.assertEqual(self.single("OneHotEncoder(sparse=False)", "OneHotEncoder(sparse_output=False)").status, "preserved")
        changed = self.single("OneHotEncoder(sparse=False)", "OneHotEncoder(sparse_output=True)")
        self.assertEqual(changed.status, "behavior_change")
        self.assertIs(changed.action.value, False)

    def test_clustering_metric_changes(self):
        before = "AgglomerativeClustering(affinity='manhattan', linkage='average')"
        preserved = self.single(before, "AgglomerativeClustering(metric='manhattan', linkage='average')")
        changed = self.single(before, "AgglomerativeClustering(metric='euclidean', linkage='average')")
        self.assertEqual(preserved.status, "preserved")
        self.assertEqual(changed.status, "behavior_change")
        self.assertEqual(changed.action.value, "manhattan")
        self.assertEqual(changed.action.linkage, "average")

    def test_ambiguous_same_context(self):
        result = self.paired("values = [mean_squared_error(y,p,squared=False), mean_squared_error(y,p,squared=True)]",
                             "values = [mean_squared_error(y,p), root_mean_squared_error(y,p)]")
        self.assertEqual(len(result.findings), 2)
        self.assertTrue(all(row.status == "ambiguous" and row.candidate_count == 2
                            and row.action is None for row in result.findings))

    def test_moved_call_requires_review(self):
        result = self.paired("value = mean_squared_error(y,p,squared=False)",
                             "value = root_mean_squared_error(y,p)", after_name="moved.py")
        self.assertEqual(len(result.findings), 1)
        self.assertEqual(result.findings[0].status, "ambiguous")
        self.assertEqual(result.findings[0].candidate_after[0].path, "moved.py")

    def test_added_removed_and_target_only(self):
        result = self.paired("value = OneHotEncoder(sparse=False)", "value = mean_squared_error(y,p)")
        self.assertEqual({row.status for row in result.findings}, {"added", "removed"})
        self.assertTrue(all(row.action is None for row in result.findings))

    def test_dynamic_and_partial(self):
        row = self.single("OneHotEncoder(sparse=flag)", "OneHotEncoder(sparse_output=False)")
        self.assertEqual(row.status, "unresolved")
        result = self.paired("value = mean_squared_error(y,p,squared=False)", "def (")
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.findings[0].status, "unresolved")

    def test_changed_extra_arguments_require_review(self):
        self.assertEqual(self.single("mean_squared_error(y,p,squared=False,sample_weight=w)",
                                     "root_mean_squared_error(y,p,sample_weight=w)").status, "unresolved")

    def test_unsupported_prior(self):
        result = self.paired("x = mean_squared_error(y,p,squared=False)",
                             "x = root_mean_squared_error(y,p)", prior="1.3.1")
        self.assertEqual(result.findings[0].status, "unsupported")

    def test_unchanged_and_still_removed(self):
        self.assertEqual(self.single("mean_squared_error(y,p)", "mean_squared_error(y,p)").title,
                         "Unchanged protected behavior")
        self.assertEqual(self.single("mean_squared_error(y,p,squared=False)",
                                     "mean_squared_error(y,p,squared=False)").status, "migration_required")
