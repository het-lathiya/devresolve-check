"""Two copies of a project: what counts as preserved, changed, documented or undecided. No code is run."""

import json
from pathlib import Path
import tempfile
import time
import unittest

from pydantic import ValidationError

from devresolve.catalog.loader import UnsupportedVersion, load_catalog
from devresolve.evidence import UNSEEN, Evidence
from devresolve.repairs import PAIR_DETAILS, Pair, PairResult, compare_paths, fails
from devresolve.scanner import ScanLimits
from evals.benchmark.schema import load_cases, shape

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "repairs"
SECRET = "sk-planted0secret"
KMEANS = "from sklearn.cluster import KMeans\n"
BATCHES = "from sklearn.cluster import MiniBatchKMeans\n"
MSE = "from sklearn.metrics import mean_squared_error\n"
RMSE = "from sklearn.metrics import root_mean_squared_error\n"
MSLE = "from sklearn.metrics import mean_squared_log_error\n"
BOOST = "from sklearn.ensemble import AdaBoostClassifier\n"
ENCODER = "from sklearn.preprocessing import OneHotEncoder\n"
LOGISTIC = "from sklearn.linear_model import LogisticRegression\n"
SCORER = ("from sklearn.metrics import fbeta_score, make_scorer, mean_squared_error, root_mean_squared_error\n")


class PairCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.evidence = Evidence.load(cls.catalog)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, side: str, files: str | dict[str, str]) -> Path:
        folder = self.root / side
        for name, text in ({"model.py": files} if isinstance(files, str) else files).items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        return folder

    def compare(self, old: str | dict, new: str | dict, limits: ScanLimits = ScanLimits()) -> PairResult:
        for side in ("old", "new"):
            for path in sorted((self.root / side).rglob("*"), reverse=True):
                path.unlink() if path.is_file() else path.rmdir()
        result = compare_paths(self.write("old", old), self.write("new", new), self.catalog, "1.3.2", "1.8.0", limits,
                               evidence=self.evidence)
        # Every result survives a round trip through its own model.
        self.assertEqual(PairResult.model_validate_json(result.model_dump_json()), result)
        return result

    def answers(self, old, new) -> list[str]:
        return [pair.reason or pair.status for pair in self.compare(old, new).pairs]

    def table(self, header: str, *rows: tuple[str, str, str]):
        for old, new, expected in rows:
            with self.subTest(old=old, new=new):
                self.assertEqual(self.answers(header + old + "\n", header + new + "\n"), [expected])


class DecisionTests(PairCase):
    def test_preserved_by_saved_runs(self):
        result = self.compare(KMEANS + "model = KMeans(15)\n", KMEANS + "model = KMeans(15, n_init=10)\n")
        pair, = result.pairs
        self.assertEqual((pair.status, pair.basis, pair.edited, result.exit_code), ("preserved", "verified", True, 0))
        verdicts = {item.run.id: item.run.verdict for item in self.evidence.observations["sklearn.cluster.KMeans"]}
        self.assertLessEqual({verdicts[name] for name in pair.run_ids},
                             {"same_on_tested_inputs", "same_after_alignment", "within_random_variation"})
        self.assertEqual((pair.settings_before, pair.settings_after), (("n_init is not set",), ("n_init is 10",)))

    def test_silent_change(self):
        result = self.compare(KMEANS + "model = KMeans(15)\n", KMEANS + "model = KMeans(15, n_init='auto')\n")
        pair, = result.pairs
        self.assertEqual((pair.status, pair.basis, result.exit_code), ("changed", "verified", 1))
        self.assertEqual({entry.id for entry in result.entries}, set(pair.entry_ids))

    def test_initial_centres(self):
        self.table(
            KMEANS + BATCHES,
            ("KMeans(4)", "KMeans(4)", "changed"),
            ("KMeans(4)", "KMeans(4, n_init=3)", "changed"),
            ("KMeans(4)", "KMeans(4, n_init=7.5)", "changed"),
            ("KMeans(4)", "KMeans(4, n_init=True)", "untested_value"),
            ("KMeans(4)", "KMeans(4, n_init=runs)", "dynamic_value"),
            ("KMeans(4)", "KMeans(4, 10)", "changed"),
            ("KMeans(4)", "KMeans(5, n_init=10)", "edited_argument"),
            ("KMeans(4)", "KMeans(4, n_init=10, tol=1)", "edited_argument"),
            ("KMeans(4)", "KMeans(4, n_init=10, **more)", "dynamic_arguments"),
            ("KMeans(4)", "MiniBatchKMeans(4, n_init=10)", "another_function"),
            ("KMeans(4, random_state=seed)", "KMeans(4, random_state=seed, n_init=10)", "preserved"),
            ("KMeans(4, random_state=1)", "KMeans(4, random_state=2, n_init=10)", "edited_argument"),
        )

    def test_order_matters_for_the_new_default(self):
        """The new default is the right form of the old setting. Only the old call shows that."""
        self.table(BOOST, ("AdaBoostClassifier(algorithm='SAMME')", "AdaBoostClassifier()", "preserved"),
                   ("AdaBoostClassifier()", "AdaBoostClassifier()", "changed"),
                   ("AdaBoostClassifier(algorithm='SAMME.R')", "AdaBoostClassifier()", "changed"))

    def test_encoder(self):
        self.table(ENCODER, ("OneHotEncoder(sparse=False)", "OneHotEncoder(sparse_output=False)", "preserved"),
                   ("OneHotEncoder(sparse=False)", "OneHotEncoder()", "changed"),
                   ("OneHotEncoder(sparse=False)", "OneHotEncoder(sparse=False)", "changed"),
                   ("OneHotEncoder(sparse=dense)", "OneHotEncoder(sparse_output=dense)", "documented"),
                   ("OneHotEncoder(sparse=dense)", "OneHotEncoder(sparse_output=other)", "dynamic_value"))

    def test_error_metrics(self):
        self.table(
            MSE + RMSE + MSLE + "import numpy as np\nimport math\n",
            ("mean_squared_error(a, b, squared=False)", "root_mean_squared_error(a, b)", "preserved"),
            ("mean_squared_error(a, b, squared=False)", "mean_squared_error(a, b)", "changed"),
            ("mean_squared_error(a, b, squared=False)", "root_mean_squared_error(b, a)", "edited_argument"),
            ("mean_squared_error(a, b)", "root_mean_squared_error(a, b)", "another_function"),
            ("mean_squared_error(a, b, squared=False)", "root_mean_squared_error(a, c)", "edited_argument"),
            ("mean_squared_error(a, b, squared=False)", "root_mean_squared_error(a, b, sample_weight=w)",
             "edited_argument"),
            ("mean_squared_error(y_true=a, y_pred=b, squared=False)", "root_mean_squared_error(y_pred=b, y_true=a)",
             "preserved"),
            ("mean_squared_log_error(a, b, squared=False)", "root_mean_squared_error(a, b)", "another_function"),
            ("-mean_squared_error(a, b, squared=False)", "root_mean_squared_error(a, b)", "surrounding_code"),
            ("-mean_squared_error(a, b, squared=False)", "-root_mean_squared_error(a, b)", "preserved"),
            ("mean_squared_error(a, b, squared=False)", "mean_squared_error(a, b) ** 2", "surrounding_code"),
        )

    def test_root_around_the_call(self):
        weights = "multioutput=[.3, .7]"
        header = MSE + "import numpy as np\nimport math\n"
        for root in ("np.sqrt({})", "math.sqrt({})", "{} ** 0.5"):
            for options, expected in (("", "data_dependent"), (", " + weights, "changed")):
                with self.subTest(root=root, options=options):
                    self.assertEqual(self.answers(
                        header + f"mean_squared_error(a, b, squared=False{options})\n",
                        header + root.format(f"mean_squared_error(a, b{options})") + "\n"), [expected])
        self.assertEqual(self.answers(MSE + "mean_squared_error(a, b, squared=False)\n",
                                      MSE + "from mine import sqrt\nsqrt(mean_squared_error(a, b))\n"),
                         ["surrounding_code"])

    def test_documentation_is_never_a_proof(self):
        header = "from sklearn.manifold import TSNE\nfrom sklearn.ensemble import BaggingClassifier\n"
        for old, new in (("TSNE(n_iter=500)", "TSNE(max_iter=500)"), ("TSNE(n_iter=1000)", "TSNE()"),
                         ("TSNE(n_iter=steps)", "TSNE(max_iter=steps)"),
                         ("BaggingClassifier(base_estimator=tree())", "BaggingClassifier(estimator=tree())")):
            with self.subTest(old=old):
                result = self.compare(header + old + "\n", header + new + "\n")
                pairs = [pair for pair in result.pairs if pair.edited]
                self.assertNotIn("preserved", [pair.status for pair in pairs])
                self.assertNotIn("verified", [pair.basis for pair in pairs])
                self.assertIn(result.exit_code, (1, 3))
        result = self.compare(header + "TSNE(n_iter=500)\n", header + "TSNE(max_iter=500)\n")
        pair, = result.pairs
        self.assertEqual((pair.status, pair.basis, pair.run_ids, result.exit_code),
                         ("documented", "documented_only", (), 3))

    def test_documented_changes(self):
        self.table("from sklearn.manifold import TSNE\n",
                   ("TSNE(n_iter=500)", "TSNE()", "changed"), ("TSNE(n_iter=500)", "TSNE(max_iter=600)", "changed"),
                   ("TSNE(n_iter=500)", "TSNE(n_iter=500)", "changed"),
                   ("TSNE(n_iter=steps)", "TSNE(max_iter=more)", "dynamic_value"),
                   ("TSNE(n_iter=500)", "TSNE(max_iter=500, perplexity=9)", "edited_argument"))

    def test_scorers(self):
        found = self.answers(SCORER + "make_scorer(mean_squared_error, squared=False)\n",
                             SCORER + "make_scorer(root_mean_squared_error)\n")
        self.assertEqual(found, ["preserved"])
        found = self.answers(SCORER + "make_scorer(mean_squared_error, squared=False, greater_is_better=False)\n",
                             SCORER + "make_scorer(root_mean_squared_error)\n")
        self.assertCountEqual(found, ["preserved", "edited_argument"])
        found = self.answers(SCORER + "make_scorer(fbeta_score, needs_threshold=True, beta=2)\n",
                             SCORER + "make_scorer(fbeta_score, beta=2)\n")
        self.assertIn("changed", found)
        found = self.answers(SCORER + "make_scorer(fbeta_score, needs_proba=True, beta=2)\n",
                             SCORER + "make_scorer(fbeta_score, response_method='predict_proba', beta=2)\n")
        self.assertEqual(found, ["documented"])

    def test_an_uncovered_edit_is_undecided(self):
        header = LOGISTIC + "from sklearn.metrics import median_absolute_error\n"
        self.table(header, ("LogisticRegression(C=1.0)", "LogisticRegression(C=2.0)", "edited_argument"),
                   ("median_absolute_error(a, b)", "median_absolute_error(a, c)", "outside_catalog"))

    def test_no_known_change_is_not_called_preserved(self):
        for code in ("KMeans(4, n_init=5)", "KMeans(4, n_init=5, tol=1)"):
            result = self.compare(KMEANS + code + "\n", KMEANS + code + "\n")
            self.assertEqual((result.pairs, result.coverage.unedited_without_known_change, result.exit_code),
                             ((), 1, 0))

    def test_every_reason_has_a_text_and_every_undecided_pair_a_reason(self):
        for name, value in PAIR_DETAILS.items():
            self.assertTrue(value.endswith("."), name)
        result = self.compare(KMEANS + "KMeans(4)\n", KMEANS + "KMeans(4, n_init=n)\n")
        pair, = result.pairs
        self.assertEqual((pair.status, pair.detail), ("undecided", PAIR_DETAILS[pair.reason]))


class UncoveredSettingTests(PairCase):
    """Saved runs prove a setting only as it was tested. Anything else that is stated leaves the pair open."""

    def test_unedited_calls(self):
        header = ("from sklearn.linear_model import SGDRegressor\nfrom sklearn.svm import LinearSVC, LinearSVR\n"
                  "from sklearn.cluster import AgglomerativeClustering, KMeans\n")
        self.table(header, *((call, call, expected) for call, expected in (
            ("SGDRegressor()", "random_variation"), ("SGDRegressor(tol=0.001)", "random_variation"),
            ("SGDRegressor(alpha=0.01)", "untested_setting"), ("SGDRegressor(penalty='l1')", "untested_setting"),
            ("SGDRegressor(tol=0.001, eta0=0.1)", "untested_setting"), ("SGDRegressor('huber')", "untested_setting"),
            ("SGDRegressor(random_state=0)", "changed"), ("LinearSVR(C=100)", "untested_setting"),
            ("LinearSVC(loss='hinge', C=9)", "untested_setting"), ("LinearSVC(loss='hinge')", "preserved"),
            ("KMeans(3, init='random')", "preserved"), ("KMeans(3, init='random', tol=9)", "untested_setting"),
            ("AgglomerativeClustering(3)", "preserved"),
            ("AgglomerativeClustering(3, linkage='single')", "untested_setting"))))

    def test_edited_calls(self):
        header = "from sklearn.linear_model import SGDClassifier\n"
        stated = "max_iter=20, tol=None"
        self.table(header, *((f"SGDClassifier({old}{stated})", f"SGDClassifier({new}{stated})", expected)
                             for old, new, expected in (
            ("average=0, ", "average=False, ", "preserved"), ("eta0=0.0, ", "", "preserved"),
            ("loss='log_loss', average=0, ", "loss='log_loss', ", "untested_setting"),
            ("loss='log_loss', average=0, ", "loss='log_loss', average=False, ", "untested_setting"),
            ("loss='log_loss', eta0=0.0, ", "loss='log_loss', ", "untested_setting"),
            ("alpha=0.1, eta0=0.0, ", "alpha=0.1, ", "untested_setting"))))
        self.table(KMEANS + BOOST + ENCODER + MSE + RMSE,
                   ("KMeans(3, tol=9)", "KMeans(3, tol=9, n_init=10)", "untested_setting"),
                   ("KMeans(3, verbose=1)", "KMeans(3, verbose=1, n_init=10)", "preserved"),
                   ("AdaBoostClassifier(tree(), algorithm='SAMME')", "AdaBoostClassifier(tree())", "untested_setting"),
                   ("AdaBoostClassifier(learning_rate=9, algorithm='SAMME')", "AdaBoostClassifier(learning_rate=9)",
                    "untested_setting"),
                   ("OneHotEncoder(sparse=False, drop='first')", "OneHotEncoder(sparse_output=False, drop='first')",
                    "untested_setting"),
                   ("mean_squared_error(a, b, squared=False, multioutput=w)",
                    "root_mean_squared_error(a, b, multioutput=w)", "untested_setting"),
                   ("mean_squared_error(a, b, squared=False, multioutput='raw_values')",
                    "root_mean_squared_error(a, b, multioutput='raw_values')", "preserved"))

    def test_another_tested_setting_is_said(self):
        header = "from sklearn.cluster import FeatureAgglomeration\n"
        for linkage, same in ((", linkage='average'", True), (", linkage='complete'", False)):
            result = self.compare(header + f"FeatureAgglomeration(2, affinity='manhattan'{linkage})\n",
                                  header + f"FeatureAgglomeration(2{linkage})\n")
            pair, = result.pairs
            self.assertEqual(pair.status, "changed")
            self.assertEqual("exactly this edit" in pair.detail, same, pair.detail)


class UnseenConditionTests(PairCase):
    """A documented change that only some data or some later calls meet is not settled by the text of the call."""

    HEADER = ("from sklearn.ensemble import BaggingClassifier, BaggingRegressor, HistGradientBoostingClassifier\n"
              "from sklearn.ensemble import HistGradientBoostingRegressor\nfrom sklearn.datasets import fetch_openml\n"
              "from sklearn.preprocessing import KBinsDiscretizer\nfrom sklearn.metrics import DetCurveDisplay\n"
              "from sklearn.metrics.pairwise import check_pairwise_arrays\n")

    def test_unedited_calls_are_open(self):
        for call in ("BaggingClassifier(random_state=0)", "BaggingRegressor(max_samples=0.5)",
                     "HistGradientBoostingClassifier()", "HistGradientBoostingRegressor(max_iter=9)",
                     "fetch_openml('iris', version=1)", "KBinsDiscretizer(strategy='uniform')",
                     "check_pairwise_arrays(a, b, dtype=None)", "DetCurveDisplay.from_estimator(m, a, b)"):
            with self.subTest(call=call):
                result = self.compare(self.HEADER + call + "\n", self.HEADER + call + "\n")
                pair, = result.pairs
                self.assertEqual((pair.status, pair.reason, pair.basis), ("undecided", "unseen_condition", None))
                self.assertTrue(pair.entry_ids)
                self.assertEqual(result.exit_code, 3)

    def test_edited_calls_are_open_as_well(self):
        self.table(self.HEADER,
                   ("BaggingClassifier(base_estimator=m)", "BaggingClassifier(estimator=m)", "unseen_condition"),
                   ("BaggingRegressor()", "BaggingRegressor(n_estimators=5)", "edited_argument"),
                   ("fetch_openml('iris')", "fetch_openml('iris', parser='auto')", "unseen_condition"),
                   ("HistGradientBoostingClassifier()", "HistGradientBoostingClassifier(categorical_features='from_dtype')",
                    "untested_value"),
                   # The setting that keeps the old behaviour for all data settles it.
                   ("HistGradientBoostingClassifier()", "HistGradientBoostingClassifier(categorical_features=None)",
                    "documented"))

    def test_a_certain_change_beside_it_still_counts(self):
        self.table(self.HEADER,
                   ("BaggingClassifier(base_estimator=m)", "BaggingClassifier(base_estimator=m)", "changed"),
                   ("BaggingClassifier(base_estimator=m())", "BaggingClassifier()", "changed"),
                   ("BaggingClassifier(estimator=m)", "BaggingClassifier(base_estimator=m)", "changed"))
        # Its entries are the certain ones only.
        code = self.HEADER + "BaggingClassifier(base_estimator=m)\n"
        pair, = self.compare(code, code).pairs
        self.assertFalse([name for name in pair.entry_ids if "max-samples" in name])

    def test_every_documented_change_was_reviewed(self):
        """Certain means: the call as written meets another default, a new message or an error, whatever the data."""
        certain = {
            "HDBSCAN copy", "dict_learning_online max_iter", "MiniBatchDictionaryLearning max_iter",
            "MiniBatchSparsePCA max_iter", "ARDRegression max_iter", "BayesianRidge max_iter", "ElasticNetCV alphas",
            "ElasticNetCV n_alphas", "LassoCV alphas", "LassoCV n_alphas", "MultiTaskElasticNetCV alphas",
            "MultiTaskElasticNetCV n_alphas", "MultiTaskLassoCV alphas", "MultiTaskLassoCV n_alphas",
            "LogisticRegressionCV l1_ratios", "LogisticRegressionCV penalty", "LogisticRegressionCV use_legacy_attributes",
            "LogisticRegression l1_ratio", "LogisticRegression penalty", "QuantileRegressor solver", "MDS metric",
            "MDS n_init", "MDS init", "smacof eps", "smacof n_init", "smacof normalized_stress",
            "class_likelihood_ratios raise_warning", "fowlkes_mallows_score sparse",
            "PrecisionRecallDisplay estimator_name", "RocCurveDisplay estimator_name", "BernoulliNB force_alpha",
            "CategoricalNB force_alpha", "ComplementNB force_alpha", "MultinomialNB force_alpha",
            "from_predictions y_pred", "ClassifierChain base_estimator", "RegressorChain base_estimator",
            "KBinsDiscretizer quantile_method", "MLPRegressor activation", "MLPRegressor hidden_layer_sizes"}
        found = {}
        for entry in self.catalog.entries:
            if entry.status == "documented_only" and entry.disposition == "finding" and not fails(entry):
                found.setdefault((entry.symbol, entry.parameter), entry)
        self.assertLessEqual(set(UNSEEN), set(found), "A line without an entry has no effect.")
        for (symbol, parameter), entry in found.items():
            with self.subTest(entry=entry.id):
                self.assertNotEqual((symbol, parameter) in UNSEEN, f"{symbol.rsplit('.', 1)[1]} {parameter}" in certain)


class RandomVariationTests(PairCase):
    def test_agreement_on_average_proves_no_call(self):
        """A seed that the program sets elsewhere fixes the result, and single seeds did differ."""
        header = "from sklearn.linear_model import SGDRegressor\n"
        for call in ("SGDRegressor()", "SGDRegressor(tol=0.001)"):
            self.table(header, (call, call, "random_variation"))

    def test_edits_around_a_fixed_seed(self):
        header = "from sklearn.linear_model import SGDRegressor\n"
        calls = ["SGDRegressor(" + ", ".join(item) + ")" for item in (
            (), ("random_state=0",), ("random_state=3",), ("random_state=None",), ("random_state=seed",), ("tol=0.001",),
            ("tol=0.001", "random_state=3"), ("tol=None", "max_iter=20"), ("tol=None", "max_iter=20", "random_state=3"),
            ("average=0", "random_state=3"), ("average=False", "random_state=3"), ("eta0=0.01", "random_state=3"),
            ("max_iter=1000", "random_state=3"))]
        stopped = {call for call in calls if "tol=None" in call}
        for old in calls:
            for new in calls:
                with self.subTest(old=old, new=new):
                    if not {old, new} <= stopped:
                        self.assertNotIn("preserved", self.answers(header + old + "\n", header + new + "\n"))


class OtherNumberTests(PairCase):
    """The runs saw a change at one number of a setting. An unedited call with another number is not known to agree."""

    def test_another_number_of_a_setting_that_changed(self):
        for name in ("SGDClassifier", "SGDOneClassSVM", "SGDRegressor"):
            header = f"from sklearn.linear_model import {name}\n"
            for given in ("tol=0.0002", "tol=0.01, random_state=3", "tol=1", "tol=0", "tol=0.0002, max_iter=20"):
                call = f"{name}({given})"
                with self.subTest(call=call):
                    self.table(header, (call, call, "untested_value"))
                    self.assertEqual(self.compare(header + call + "\n", header + call + "\n").exit_code, 3)

    def test_two_numbers_that_were_tested(self):
        for given in ("tol=0.001", "tol=0.0001", "tol=0.0001, max_iter=20"):
            for name in ("SGDClassifier", "SGDOneClassSVM"):
                call = f"{name}({given})"
                self.table(f"from sklearn.linear_model import {name}\n", (call, call, "changed"))
        self.table("from sklearn.linear_model import SGDRegressor\n",
                   ("SGDRegressor(tol=0.0001)", "SGDRegressor(tol=0.0001)", "untested_value"),
                   ("SGDRegressor(tol=limit)", "SGDRegressor(tol=limit)", "dynamic_value"))

    def test_other_kinds_of_values_stay_quiet(self):
        """None turns the stopping rule off, and 0 is another setting than True and False for average."""
        header = "from sklearn.linear_model import SGDClassifier\n"
        for given in ("tol=None", "tol=None, average=True", "tol=None, average=5"):
            code = header + f"SGDClassifier({given})\n"
            with self.subTest(given=given):
                self.assertEqual(self.answers(code, code), [])


class GroupNumberTests(PairCase):
    """With more groups than different rows, 1.8.0 can give equal groups other numbers. The groups are the same."""

    EDIT = (KMEANS + "model = KMeans(3, random_state=0)\n",
            KMEANS + "model = KMeans(3, random_state=0, n_init=10)\n")
    FUNCTION = "from sklearn.cluster import k_means\n"

    def uses(self, tail: str) -> list[str]:
        return self.answers(*(code + tail for code in self.EDIT))

    def test_every_preserved_clustering_says_what_it_means(self):
        for old, new, says in ((*self.EDIT, True),
                               (self.FUNCTION + "k_means(X, 3, init='random')\n",) * 2 + (True,),
                               (BATCHES + "MiniBatchKMeans(3, init='random')\n",) * 2 + (False,),
                               (MSE + "error = mean_squared_error(a, b, squared=False)\n",
                                RMSE + "error = root_mean_squared_error(a, b)\n", False)):
            with self.subTest(new=new):
                pair, = self.compare(old, new).pairs
                self.assertEqual((pair.status, "not always the same group numbers" in pair.detail), ("preserved", says))

    def test_code_that_uses_the_number_of_a_group(self):
        for tail in ("first = X[model.labels_ == 0]\n", "print(model.labels_ != 1)\n",
                     "labels = model.fit_predict(X)\nfirst = X[labels == 0]\n",
                     "labels = model.fit(X).predict(Y)\nprint(labels[0] == 2)\n",
                     "data['group'] = model.fit_predict(X)\nfirst = data[data['group'] == 0]\n",
                     "data['group'] = model.fit_predict(X)\nfirst = data[data.group == 0]\n",
                     "data['group'] = model.fit_predict(X)\ndata['name'] = data['group'].map({0: 'low', 1: 'high'})\n",
                     "data['group'] = model.fit_predict(X)\nfirst = data.groupby('group').mean().loc[0]\n",
                     "names = ['low', 'high']\nprint([names[label] for label in model.labels_])\n",
                     "names = {0: 'low'}\nprint([names.get(int(label)) for label in model.labels_])\n",
                     "colors = np.array(['r', 'g'])\nplot(X, color=colors[model.labels_])\n",
                     "for row, label in zip(X, model.labels_):\n    if label == 0:\n        print(row)\n",
                     "for i, label in enumerate(model.labels_):\n    if label in (0, 2):\n        print(i)\n",
                     "WANTED = 1\nfirst = X[model.labels_ == WANTED]\n",
                     "print(model.cluster_centers_[0])\n", "print(model.cluster_centers_[-1, 2])\n",
                     "print(model.cluster_centers_[:2])\n", "a, b, c = model.cluster_centers_\n",
                     "centers = model.cluster_centers_\nprint(centers[0][1])\n",
                     "print(np.bincount(model.labels_)[0])\n",
                     "_, sizes = np.unique(model.labels_, return_counts=True)\nprint(sizes[0])\n",
                     "print(accuracy_score(y, model.labels_))\n", "print(y == model.labels_)\n",
                     "print(model.n_iter_)\n", "Z = model.transform(X)\n", "Z = model.fit_transform(X)\n",
                     "data['group'] = model.fit_predict(X)\nfirst = data[data['group'].isin([0, 1])]\n",
                     "first = X[np.isin(model.labels_, [0, 1])]\n", "print(np.equal(model.labels_, 0))\n",
                     "print(np.choose(model.labels_, ['low', 'middle', 'high']))\n",
                     "print(getattr(model, 'labels_') == 0)\n", "print(getattr(model, 'n_iter_'))\n",
                     "data['group'] = model.fit_predict(X)\nprint(data.query('group == 0'))\n",
                     "models = [model]\nfor item in models:\n    print(item.fit(X).predict(X) == 0)\n",
                     "def make():\n    return model\nmade = make()\nprint(made.transform(X))\n",
                     "def show(fitted):\n    print(fitted.labels_ == 0)\nshow(model)\n",
                     # Nothing here asks for one certain group, but the order of what is shown or stored can differ.
                     "print(model.labels_)\n", "near = model.cluster_centers_[model.labels_]\n",
                     "print(model.cluster_centers_[:, 0])\n", "print(model.cluster_centers_.mean(axis=0)[0])\n",
                     "data['group'] = model.fit_predict(X)\nprint(data.groupby('group').size())\n"):
            with self.subTest(tail=tail):
                self.assertEqual(self.uses(tail), ["group_numbers"])

    def test_code_that_only_uses_the_groups(self):
        for tail in ("print(model.inertia_)\n", "labels = model.fit_predict(X)\nprint(silhouette_score(X, labels))\n",
                     "print(adjusted_rand_score(y, model.labels_))\n", "print(model.inertia_ > 3)\n",
                     "labels = model.fit_predict(X)\nfor k in range(3):\n    print(X[labels == k])\n",
                     "print([X[model.labels_ == k].mean() for k in np.unique(model.labels_)])\n",
                     "print(model.cluster_centers_.shape[0] == 3)\n",
                     "print(len(set(model.labels_)) == 3)\n", "assert model.labels_ is not None\n",
                     # Other objects may use the same names.
                     "scaler = StandardScaler()\nZ = scaler.fit_transform(X)\nZ = scaler.transform(X)\n",
                     "Z = StandardScaler().fit_transform(X)\n",
                     "clf = LogisticRegression().fit(X, y)\nprint(clf.predict(X) == 1, clf.n_iter_)\n",
                     "noise = DBSCAN().fit(X).labels_ == -1\n",
                     "other = DBSCAN()\nother.fit(X)\nnoise = other.labels_ == -1\n"):
            with self.subTest(tail=tail):
                self.assertEqual(self.uses(tail), ["preserved"])

    def test_the_function(self):
        for tail, expected in (
                ("centers, labels, inertia = k_means(X, 3, init='random')\nprint(labels == 0)\n", "group_numbers"),
                ("centers, labels, inertia = k_means(X, 3, init='random')\nprint(centers[0])\n", "group_numbers"),
                ("result = k_means(X, 3, init='random')\nprint(result[1] == 0)\n", "group_numbers"),
                ("print(k_means(X, 3, init='random')[0][0])\n", "group_numbers"),
                ("centers, labels, inertia = k_means(X, 3, init='random')\nprint(inertia > 1)\n", "preserved"),
                ("result = k_means(X, 3, init='random')\nprint(result[2])\n", "preserved")):
            with self.subTest(tail=tail):
                self.assertEqual(self.answers(self.FUNCTION + tail, self.FUNCTION + tail), [expected])

    def test_a_call_without_a_listed_change_is_shown_as_well(self):
        """It would only be counted, and the command would end with 0."""
        code = KMEANS + "model = KMeans(3, n_init=10).fit(X)\n"
        self.assertEqual((self.answers(code, code), self.compare(code, code).exit_code), ([], 0))
        code += "print(X[model.labels_ == 0])\n"
        self.assertEqual((self.answers(code, code), self.compare(code, code).exit_code), (["group_numbers"], 3))
        code = BATCHES + "model = MiniBatchKMeans(3, n_init=3).fit(X)\nprint(X[model.labels_ == 0])\n"
        self.assertEqual(self.answers(code, code), [])

    def test_a_long_file(self):
        """The search for these uses stays linear in the length of the file."""
        names = "".join(f"a{index} = a{index + 1}\n" for index in range(1500))
        many = "".join(f"m{index} = KMeans(3, n_init=10).fit(X)\n" for index in range(300))
        code = KMEANS + many + names + "a1500 = m0.labels_\nprint(a0 == 0)\n"
        started = time.perf_counter()
        self.assertEqual(set(self.answers(code, code)), {"group_numbers"})
        self.assertLess(time.perf_counter() - started, 20)


class MatchingTests(PairCase):
    def test_lines_and_order_do_not_matter(self):
        old = KMEANS + "first = KMeans(3)\nsecond = KMeans(4)\n"
        new = '"""Text."""\n\n\n' + KMEANS + "\nsecond = KMeans(4, n_init='auto')\nfirst = KMeans(3, n_init=10)\n"
        found = {pair.before.line: pair.status for pair in self.compare(old, new).pairs}
        self.assertEqual(found, {2: "preserved", 3: "changed"})

    def test_two_calls_on_one_line(self):
        self.assertEqual(self.answers(KMEANS + "use(KMeans(3), KMeans(4))\n",
                                      KMEANS + "use(KMeans(3, n_init=10), KMeans(4, n_init='auto'))\n"),
                         ["preserved", "changed"])

    def test_nested_calls_are_judged_on_their_own(self):
        header = KMEANS + ENCODER + "from sklearn.pipeline import make_pipeline\n"
        self.assertEqual(self.answers(
            header + "make_pipeline(OneHotEncoder(sparse=False), KMeans(3))\n",
            header + "make_pipeline(OneHotEncoder(sparse_output=False), KMeans(3, n_init='auto'))\n"),
            ["preserved", "changed"])

    def test_unclear_matches_are_not_guessed(self):
        old = KMEANS + "use(KMeans(3))\nuse(KMeans(3))\n"
        new = KMEANS + "use(KMeans(3, n_init=10))\nuse(KMeans(3, n_init='auto'))\n"
        self.assertEqual(set(self.answers(old, new)), {"ambiguous_match"})
        self.assertEqual(set(self.answers(old, old)), {"changed"})
        new = KMEANS + "def f():\n    m = KMeans(3, n_init=10)\n"
        self.assertEqual(set(self.answers(KMEANS + "m = KMeans(3)\n", new)), {"ambiguous_match"})

    def test_calls_on_one_side(self):
        self.assertEqual(self.answers(KMEANS + "m = KMeans(3)\n", KMEANS + "m = None\n"), ["no_counterpart"])
        self.assertEqual(self.answers(KMEANS + "m = None\n", KMEANS + "m = KMeans(3)\n"), ["no_counterpart"])
        # A new call that fails on the target version is a change, whatever was there before.
        self.assertEqual(self.answers(ENCODER + "m = None\n", ENCODER + "m = OneHotEncoder(sparse=True)\n"),
                         ["changed"])

    def test_files_are_matched_by_name(self):
        old, new = KMEANS + "m = KMeans(3)\n", KMEANS + "m = KMeans(3, n_init=10)\n"
        self.assertEqual(self.answers({"a/x.py": old}, {"a/x.py": new}), ["preserved"])
        self.assertEqual(set(self.answers({"a/x.py": old}, {"b/x.py": new})), {"ambiguous_match"})

    def test_single_files_may_have_other_names(self):
        self.write("old", {"before.py": KMEANS + "m = KMeans(3)\n"})
        self.write("new", {"after.py": KMEANS + "m = KMeans(3, n_init=10)\n"})
        result = compare_paths(self.root / "old" / "before.py", self.root / "new" / "after.py", self.catalog, "1.3.2",
                               "1.8.0", evidence=self.evidence)
        pair, = result.pairs
        self.assertEqual((pair.status, pair.before.path, pair.after.path), ("preserved", "before.py", "after.py"))

    def test_notebook_cells(self):
        def notebook(*cells: str) -> dict[str, str]:
            return {"book.ipynb": json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [
                {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": cell}
                for cell in cells]})}
        result = self.compare(notebook(KMEANS, "m = KMeans(3)"), notebook("n = 0", KMEANS, "m = KMeans(3, n_init=10)"))
        pair, = result.pairs
        self.assertEqual((pair.status, pair.before.cell, pair.after.cell), ("preserved", 2, 3))
        self.assertEqual((result.coverage.other_edits, result.exit_code), (1, 3))


class SurroundingTests(PairCase):
    def test_changed_definitions(self):
        old, new = "x = mean_squared_error(a, b, squared=False)\n", "x = root_mean_squared_error(a, b)\n"
        for before, after in (("b = load()\n", "b = load() * 2\n"), ("n = 1\nb = load(n)\n", "n = 2\nb = load(n)\n"),
                              ("from q import b\n", "from z import b\n"),
                              ("def load():\n    return 1\nb = load()\n", "def load():\n    return 2\nb = load()\n"),
                              ("for b in rows:\n    pass\n", "for b in others:\n    pass\n"),
                              ("with f() as b:\n    pass\n", "with g() as b:\n    pass\n"),
                              ("", "b += 1\n"), ("", "b: int = 2\n"), ("", "b.append(3)\n"),
                              ("f = lambda b=1: b\n", "f = lambda b=2: b\n")):
            with self.subTest(before=before, after=after):
                result = self.compare(MSE + RMSE + before + old, MSE + RMSE + after + new)
                self.assertEqual([pair.reason for pair in result.pairs], ["changed_definition"])

    def test_changed_parameter_default(self):
        code = KMEANS + "def f(k={}):\n    return KMeans(k{})\n"
        self.assertEqual(self.answers(code.format(3, ""), code.format(4, ", n_init=10")), ["changed_definition"])
        self.assertEqual(self.answers(code.format(3, ""), code.format(3, ", n_init=10")), ["preserved"])

    def test_edited_result(self):
        made, kept = KMEANS + "m = KMeans(3)\n", KMEANS + "m = KMeans(3, n_init=10)\n"
        self.assertEqual(self.answers(made, kept + "m.set_params(n_init=3)\n"), ["result_edited"])
        self.assertEqual(self.answers(made, made + "m.set_params(n_init=10)\n"), ["result_edited"])
        self.assertEqual(self.answers(MSE + "import math\nx = mean_squared_error(a, b, squared=False)\nprint(x)\n",
                                      MSE + "import math\nx = mean_squared_error(a, b)\nprint(math.sqrt(x))\n"),
                         ["result_edited"])
        # An attribute of an object counts by its own name.
        owner = KMEANS + "class A:\n    def f(self):\n        self.m = KMeans({})\n{}"
        self.assertEqual(self.answers(owner.format("3", ""),
                                      owner.format("3, n_init=10", "        self.m.n_init = 1\n")), ["result_edited"])

    def test_other_edits_keep_the_answer_and_are_reported(self):
        result = self.compare(KMEANS + "m = KMeans(3)\nprint(1)\n", KMEANS + "m = KMeans(3, n_init=10)\nprint(2)\n")
        self.assertEqual([pair.status for pair in result.pairs], ["preserved"])
        self.assertEqual((result.coverage.other_edits, result.exit_code), (2, 3))
        result = self.compare({"model.py": KMEANS + "m = KMeans(3)\n", "data.py": "n = 1\n"},
                              {"model.py": KMEANS + "m = KMeans(3, n_init=10)\n", "data.py": "n = 2\n"})
        self.assertEqual((result.coverage.other_edits, result.exit_code), (2, 3))

    def test_reordered_statements_count_as_an_edit(self):
        result = self.compare(KMEANS + "a()\nb()\nKMeans(3)\n", KMEANS + "b()\na()\nKMeans(3, n_init=10)\n")
        self.assertEqual(result.coverage.other_edits, 1)

    def test_comments_and_layout_are_no_edit(self):
        result = self.compare(KMEANS + "m = KMeans(3)\nprint( 1 )\n",
                              KMEANS + "# note\nm = KMeans(\n    3,\n    n_init=10,\n)\nprint(1)\n")
        self.assertEqual((result.coverage.other_edits, result.exit_code), (0, 0))


class SafetyTests(PairCase):
    def test_exact_versions_only(self):
        self.write("old", ""), self.write("new", "")
        for prior, target in (("1.3.1", "1.8.0"), ("1.3.2", "1.8"), ("1.8.0", "1.3.2")):
            with self.subTest(prior=prior), self.assertRaises(UnsupportedVersion):
                compare_paths(self.root / "old", self.root / "new", self.catalog, prior, target, evidence=self.evidence)

    def test_no_source_text_or_path(self):
        code = (KMEANS + MSE + f"key = '{SECRET}'\nm = KMeans(3, init='{SECRET}'{{}})\n"
                f"x = {{}}(a, '{SECRET}'{{}})\n")
        result = self.compare(code.format("", "mean_squared_error", ", squared=False"),
                              code.format(", n_init=10", "mean_squared_error", f", squared='{SECRET}'"))
        self.assertTrue(result.pairs)
        text = result.model_dump_json()
        for private in (SECRET, self.root.name, str(self.root), "key ="):
            self.assertNotIn(private, text)

    def test_unknown_function_names_stay_private(self):
        header = f"from sklearn.metrics import median_absolute_error as {'k' * 9}\n"
        result = self.compare(header + "x = kkkkkkkkk(a, b)\n", header + "x = kkkkkkkkk(a, c)\n")
        self.assertNotIn("kkkk", result.model_dump_json())
        self.assertNotIn("median_absolute_error", result.model_dump_json())

    def test_unreadable_sides(self):
        good = KMEANS + "m = KMeans(3)\n"
        result = self.compare(good, "def broken(:\n")
        self.assertEqual((result.status, result.exit_code), ("failed", 2))
        self.assertEqual({item.side for item in result.unread}, {"after"})
        result = self.compare({"a.py": good, "b.py": "def broken(:\n"},
                              {"a.py": KMEANS + "m = KMeans(3, n_init=10)\n", "b.py": "x = 1\n"})
        self.assertEqual((result.status, [item.side for item in result.unread], result.exit_code),
                         ("partial", ["before"], 3))

    def test_nothing_is_run(self):
        marker = self.root / "ran"
        code = f"open({str(marker)!r}, 'w')\n" + KMEANS + "m = KMeans(3)\n"
        self.compare(code, code)
        self.assertFalse(marker.exists())

    def test_deep_nesting(self):
        deep = "(" * 150 + "KMeans(3{})" + ",)" * 150
        found = self.answers(KMEANS + f"m = {deep.format('')}\n", KMEANS + f"m = {deep.format(', n_init=10')}\n")
        self.assertEqual(len(found), 1)
        chain = "x = " + " + ".join(["1"] * 3000) + "\n"
        result = self.compare(KMEANS + chain + "m = KMeans(3)\n", KMEANS + chain + "m = KMeans(3, n_init=10)\n")
        self.assertIn(result.status, ("complete", "partial", "failed"))
        self.assertFalse(result.status == "failed" and result.exit_code != 2)

    def test_large_input_is_bounded(self):
        """Many calls in one statement, and one name that many lines read, must not need quadratic time."""
        count = 1500
        wide = KMEANS + "use([\n" + "    KMeans(3{}),\n" * 3000 + "])\n"
        chain = "v0 = 1\n" + "".join(f"v{n + 1} = v{n} + 1\n" for n in range(count)) + f"m = KMeans(v{count}{{}})\n"
        for code in (wide, KMEANS + chain):
            started = time.perf_counter()
            result = self.compare(code.replace("{}", ""), code.replace("{}", ", n_init=10"))
            self.assertLess(time.perf_counter() - started, 40)
            self.assertEqual({pair.status for pair in result.pairs}, {"preserved"})


class ModelTests(PairCase):
    def pair(self, **change) -> dict:
        return {**json.loads((FIXTURES / "result.json").read_text(encoding="utf-8"))["pairs"][0], **change}

    def refuse(self, **change):
        with self.assertRaises(ValidationError):
            Pair.model_validate_json(json.dumps(self.pair(**change)))

    def test_a_stored_result_still_validates(self):
        text = (FIXTURES / "result.json").read_text(encoding="utf-8")
        result = PairResult.model_validate_json(text)
        self.assertEqual({pair.status for pair in result.pairs}, {"preserved", "changed", "documented", "undecided"})
        self.assertEqual(json.loads(result.model_dump_json()), json.loads(text))

    def test_only_runs_prove_a_preserved_pair(self):
        self.assertEqual(self.pair()["status"], "preserved")
        Pair.model_validate_json(json.dumps(self.pair()))
        self.refuse(run_ids=[])
        self.refuse(basis="documented_only")
        self.refuse(basis="documented_only", run_ids=[])
        self.refuse(before=None)
        self.refuse(reason="dynamic_value")
        self.refuse(status="undecided")
        self.refuse(status="documented")
        self.refuse(entry_ids=[])


class PairFileTests(unittest.TestCase):
    def test_the_written_pairs_are_valid_and_new(self):
        """They were written before the rules. This only checks the file, it does not score it."""
        pairs, known = load_cases(FIXTURES / "pairs.json"), load_cases()
        self.assertEqual(len(pairs.cases), 20)
        self.assertFalse({case.id for case in pairs.cases} & {case.id for case in known.cases})
        self.assertFalse({shape(case.new) for case in pairs.cases} & {shape(case.new) for case in known.cases})


if __name__ == "__main__":
    unittest.main()
