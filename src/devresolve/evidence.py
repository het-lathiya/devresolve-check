"""What the saved runs and the documentation say about an edited call.

A saved run compares one call on the prior version with one call on the target version. Its inputs are
named by the test fixture and not by scikit-learn, so the table below states for every fixture which
inputs are arguments of the call. An input that only chooses the test data is no argument.

Two kinds of support stay apart. A saved run can prove that an edit keeps or changes the behaviour. A
documented replacement can only say so: it is never counted as a proof.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from .catalog.loader import DATA, load_run
from .catalog.schema import FLAGGED, UNCHANGED, Catalog, Entry, Run, canonical


class Value(NamedTuple):
    """An argument: a literal with its exact type, or an expression that is only compared as a whole."""

    kind: str  # "literal", "built" (an object made in place, such as a call or a list) or "expression"
    type: str
    value: Any


def literal(value: Any) -> Value:
    """True, 1 and 1.0 are three values. A list and a tuple with equal items are two."""
    if isinstance(value, (list, tuple)):
        return Value("literal", type(value).__name__, tuple(literal(item) for item in value))
    return Value("literal", type(value).__name__, value)


@dataclass(frozen=True)
class Fixture:
    """How to read the inputs of one fixture."""

    module: str
    # The input that names the function or class, or the one symbol that the fixture always calls.
    called: str
    arguments: frozenset[str]
    fixed: bool = False


def fixture(module: str, called: str, *arguments: str, fixed: bool = False) -> Fixture:
    return Fixture(module, called, frozenset(arguments), fixed)


LINEAR = ("LinearSVC", "LinearSVR")
CLUSTERING = ("KMeans", "MiniBatchKMeans", "k_means")
FIXTURES = {
    "adaboost-classifier": fixture("ensemble", "AdaBoostClassifier", "algorithm", fixed=True),
    "agglomerative": fixture("cluster", "estimator", "affinity", "metric", "linkage", "n_clusters"),
    "kinds-of-data": fixture("", "estimator", "init", "loss", "tol", "max_iter"),
    "kmeans": fixture("cluster", "estimator", "init", "n_init"),
    "kmeans-blobs": fixture("cluster", "call", "init", "n_init"),
    "linear-svm": fixture("svm", "estimator", "loss", "dual"),
    "mds": fixture("manifold", "MDS", "dissimilarity", "eps", "init", "metric", "metric_mds", "n_init",
                   "normalized_stress", fixed=True),
    "noisy-line": fixture("linear_model", "SGDRegressor", "max_iter", "tol", fixed=True),
    "noisy-line-one-state": fixture("linear_model", "SGDRegressor", "max_iter", "random_state", "tol", fixed=True),
    "one-hot-encoder": fixture("preprocessing", "OneHotEncoder", "sparse", "sparse_output", fixed=True),
    "robust-covariance": fixture("covariance", "estimator"),
    "sgd": fixture("linear_model", "estimator", "average", "eta0", "learning_rate", "max_iter", "tol"),
    "sgd-schedules": fixture("linear_model", "estimator", "eta0", "learning_rate", "max_iter", "tol"),
    "squared-error-metric": fixture("metrics", "call", "squared", "multioutput"),
}
# These inputs choose or shape the test data.
DATA_INPUTS = frozenset({"data", "weighted"})
# A root that is written around the call, and not an argument of it.
ROOT = "sqrt_of_"
# Over many seeds such a run shows no shift, but single seeds can differ. Whoever fixes the seed, in the call or
# somewhere else in the program, gets one of them. The runs therefore prove nothing about one program.
ON_AVERAGE = "within_random_variation"
# This test table has two outputs. An average over outputs only matters when there are several.
SEVERAL_OUTPUTS = "two_outputs"


@dataclass(frozen=True)
class Side:
    """One side of a run, in terms of a call. A root around the call is part of what was compared."""

    symbol: str
    given: dict[str, Value]
    root: bool = False


@dataclass(frozen=True)
class Observation:
    run: Run
    entries: tuple[str, ...]
    prior: Side
    target: Side


def read_side(name: str, inputs: dict[str, Any]) -> Side | None:
    """Translate fixture inputs into a call. An input that the table does not know gives no evidence."""
    source = FIXTURES.get(name)
    if source is None or not set(inputs) <= source.arguments | DATA_INPUTS | {source.called}:
        return None
    called = source.called if source.fixed else inputs.get(source.called)
    if not isinstance(called, str):
        return None
    root = called.startswith(ROOT)
    called = called.removeprefix(ROOT)
    module = source.module or ("cluster" if called in CLUSTERING else "svm" if called in LINEAR else "linear_model")
    given = {key: literal(value) for key, value in inputs.items() if key in source.arguments}
    # This word stands for an array of starting centres.
    if given.get("init") == literal("first_rows"):
        return None
    return Side(f"sklearn.{module}.{called}", given, root)


def signature_default(run: Run, target: bool, parameter: str) -> Value | None:
    """The default that the installed version reported for an argument which the run left out."""
    result = run.target_result if target else run.prior_result
    stated = (result.get("defaults") or {}).get(parameter) if isinstance(result, dict) else None
    return literal(stated["value"]) if stated and stated.get("kind") == "scalar" else None


def same_results(prior: Run, target: Run) -> bool | None:
    """Whether a prior result equals a target result of another run, or None when they are not comparable.

    Both runs must have used the same fixture code, data, seeds and data-shaping inputs. Equal then means
    that every saved value is identical. A tolerance is not applied, so a doubt never counts as equal.
    """
    old, new = prior.prior_result, target.target_result
    if ((prior.fixture, prior.code_hash, prior.seeds) != (target.fixture, target.code_hash, target.seeds)
            or prior.prior_environment != target.prior_environment
            or prior.target_environment != target.target_environment
            or not (isinstance(old, dict) and isinstance(new, dict)) or old.get("data") is None
            or old["data"] != new.get("data") or old.get("outcome") != "value"):
        return None
    if any(prior.prior_inputs.get(name) != target.target_inputs.get(name) for name in DATA_INPUTS):
        return None
    warned = {canonical(item) for item in old.get("warnings", ())}
    return (new.get("outcome") == "value" and canonical(old["observations"]) == canonical(new["observations"])
            and all(canonical(item) in warned for item in new.get("warnings", ())))


class Support(NamedTuple):
    """What the runs say about one edit."""

    # "preserved", "changed", "disagree", "data" (it depends on data that is not visible), "uncovered" (the runs
    # had other settings), "average" (they agree only over many seeds) or "none"
    answer: str
    runs: tuple[str, ...] = ()
    entries: tuple[str, ...] = ()
    exact: bool = True  # whether a cited run had the settings of the call


class Evidence:
    """The saved runs of a catalog, in terms of calls."""

    def __init__(self, observations: list[Observation]):
        self.observations: dict[str, list[Observation]] = {}
        for item in observations:
            self.observations.setdefault(item.prior.symbol, []).append(item)
        self.symbols = {side.symbol for item in observations for side in (item.prior, item.target)}
        # Functions that a run compares with each other belong together.
        self.partners = {(item.prior.symbol, item.target.symbol) for item in observations}
        self.defaults: dict[tuple[bool, str], dict[str, Value]] = {}
        self.edited: dict[str, set[str]] = {}
        self.arguments: dict[str, set[str]] = {}
        for item in observations:
            keys = item.prior.given.keys() | item.target.given.keys()
            changed = {key for key in keys if item.prior.given.get(key) != item.target.given.get(key)}
            self.edited.setdefault(item.prior.symbol, set()).update(changed)
            for target, side in ((False, item.prior), (True, item.target)):
                self.arguments.setdefault(side.symbol, set()).update(side.given)
                stated = item.run.target_result if target else item.run.prior_result
                for name in (stated.get("defaults") or {}) if isinstance(stated, dict) else ():
                    if (value := signature_default(item.run, target, name)) is not None:
                        self.defaults.setdefault((target, side.symbol), {})[name] = value

    @classmethod
    def load(cls, catalog: Catalog, directory: Path = DATA) -> Evidence:
        cited: dict[str, list[str]] = {}
        for entry in catalog.entries:
            for run_id in entry.run_ids:
                cited.setdefault(run_id, []).append(entry.id)
        found = []
        for run_id, entries in sorted(cited.items()):
            run = load_run(directory / "runs", run_id)
            prior, target = (read_side(run.fixture, inputs) for inputs in (run.prior_inputs, run.target_inputs))
            if prior is not None and target is not None:
                found.append(Observation(run, tuple(entries), prior, target))
        return cls(found)

    def stated(self, side: Side, target: bool) -> dict[str, Value]:
        """The arguments without those that only repeat the default of that version."""
        defaults = self.defaults.get((target, side.symbol), {})
        return {name: value for name, value in side.given.items() if value != defaults.get(name)}

    def matches(self, call: Side, tested: Side, relevant: set[str], target: bool) -> bool:
        """Whether a tested call covers this one: every relevant argument has the same state."""
        if (call.symbol, call.root) != (tested.symbol, tested.root):
            return False
        mine, theirs = self.stated(call, target), self.stated(tested, target)
        return all(mine.get(name) == theirs.get(name) for name in relevant)

    def covers(self, call: Side, tested: Side, target: bool) -> bool:
        """Whether a run had every setting that the call states, and no other one. Only reviewed settings may differ."""
        mine, theirs = self.stated(call, target), self.stated(tested, target)
        return all(mine.get(name) == theirs.get(name) or all(
            name not in side or harmless(call.symbol, name, side[name]) for side in (mine, theirs))
            for name in mine.keys() | theirs.keys())

    def covering(self, entry_id: str, call: Side) -> Support:
        """What the runs of an entry say about the same unedited call on both versions."""
        runs = [item.run for item in self.observations.get(call.symbol, ()) if entry_id in item.entries
                and (item.prior.symbol, item.target.symbol, item.target.root) == (call.symbol, call.symbol, False)
                and self.covers(call, item.prior, False) and self.covers(call, item.target, True)]
        verdicts = {run.verdict for run in runs}
        if not runs or not verdicts <= UNCHANGED:
            return Support("uncovered")
        return Support("average" if ON_AVERAGE in verdicts else "preserved", tuple(run.id for run in runs))

    def compare(self, old: Side, new: Side, relevant: set[str], several_outputs: bool) -> Support:
        """The verdict of the runs on exactly this edit. One run that differs is enough for a change.

        First come the runs of the same edit. Without one, a prior result is held against a target result of
        another run on the same data, which can only prove that both are identical.
        """
        items = self.observations.get(old.symbol, [])
        before = [item for item in items if self.matches(old, item.prior, relevant, False)]
        direct = [item for item in before if self.matches(new, item.target, relevant, True)]
        if direct:
            exact = [item for item in direct if self.covers(old, item.prior, False)
                     and self.covers(new, item.target, True)]
            runs = tuple(item.run.id for item in exact)
            entries = tuple(sorted({entry for item in direct for entry in item.entries}))
            verdicts = {item.run.verdict for item in direct}
            if new.root and not several_outputs and any(
                    item.run.prior_inputs.get("data") == SEVERAL_OUTPUTS for item in direct):
                return Support("data", runs, entries)
            if verdicts & FLAGGED:
                flagged = [item for item in exact if item.run.verdict in FLAGGED]
                shown = flagged or [item for item in direct if item.run.verdict in FLAGGED]
                return Support("changed", tuple(item.run.id for item in shown), entries, bool(flagged))
            if not verdicts <= UNCHANGED:
                return Support("disagree", runs, entries)
            if ON_AVERAGE in verdicts:
                return Support("average", runs, entries)
            return Support("preserved" if exact else "uncovered", runs, entries)
        after = [item for item in items if self.matches(new, item.target, relevant, True)]
        pairs = [(one, two, answer) for one in before for two in after
                 if self.context(one.prior, relevant) == self.context(two.target, relevant)
                 and (answer := same_results(one.run, two.run)) is not None]
        if pairs and all(answer for _, _, answer in pairs):
            found = [item for one, two, _ in pairs for item in (one, two)
                     if self.covers(old, one.prior, False) and self.covers(new, two.target, True)]
            if not found:
                return Support("uncovered", entries=tuple(sorted({name for one, two, _ in pairs for item in (one, two)
                                                                  for name in item.entries})))
            return Support("preserved", tuple(sorted({item.run.id for item in found})),
                           tuple(sorted({entry for item in found for entry in item.entries})))
        return Support("none")

    @staticmethod
    def context(side: Side, relevant: set[str]) -> dict[str, Value]:
        return {name: value for name, value in side.given.items() if name not in relevant}

    def equal_settings(self, old: Side, relevant: set[str]) -> list[tuple[str, Value, Support]]:
        """Settings that, added to the unedited call, were proved to keep its prior behaviour."""
        found: dict[tuple[str, Value], list[Observation]] = {}
        for item in self.observations.get(old.symbol, []):
            added = item.target.given.keys() - item.prior.given.keys()
            if (len(added) == 1 and item.prior.symbol == item.target.symbol and not item.target.root
                    and item.prior.given.items() <= item.target.given.items()
                    and self.matches(old, item.prior, relevant, False)):
                name = added.pop()
                found.setdefault((name, item.target.given[name]), []).append(item)
        return [(name, value, Support("preserved", tuple(item.run.id for item in items),
                                      tuple(sorted({entry for item in items for entry in item.entries}))))
                for (name, value), items in found.items()
                if {item.run.verdict for item in items} <= UNCHANGED - {ON_AVERAGE}]


class Unstated:
    """The default on the target version is not one fixed literal, or the argument is required."""


UNSTATED = Unstated()


class Renamed(NamedTuple):
    """A parameter whose value is passed under another name on the target version."""

    name: str
    # The default of the new name on the target version, from its signature.
    default: Any
    # Old values with their documented new ones. None means that the same value is passed.
    values: dict[Any, Any] | None = None
    # Two different texts can mean the same thing, as with the distances "l1" and "manhattan".
    synonyms: bool = False


def everywhere(symbols: str, module: str, old: str, new: Renamed) -> dict[tuple[str, str], Renamed]:
    return {(f"sklearn.{module}.{symbol}", old): new for symbol in symbols.split()}


# Only replacements that keep the meaning and the unit. MiniBatchDictionaryLearning.n_iter counts batches and
# max_iter counts passes, and RidgeCV.store_cv_values also renames a fitted attribute, so neither is listed.
# A test compares every line with the reviewed candidates and with the collected signatures.
RENAMED: dict[tuple[str, str], Renamed] = {
    **everywhere("CalibratedClassifierCV", "calibration", "base_estimator", Renamed("estimator", None)),
    **everywhere("AgglomerativeClustering FeatureAgglomeration", "cluster", "affinity",
                 Renamed("metric", "euclidean", synonyms=True)),
    **everywhere("make_sparse_spd_matrix", "datasets", "dim", Renamed("n_dim", 1)),
    **everywhere("AdaBoostClassifier AdaBoostRegressor BaggingClassifier BaggingRegressor BaseEnsemble", "ensemble",
                 "base_estimator", Renamed("estimator", None)),
    **everywhere("ARDRegression BayesianRidge", "linear_model", "n_iter", Renamed("max_iter", 300)),
    **everywhere("LogisticRegression", "linear_model", "penalty", Renamed("l1_ratio", 0.0, {"l1": 1, "l2": 0})),
    **everywhere("TSNE", "manifold", "n_iter", Renamed("max_iter", 1000)),
    **everywhere("brier_score_loss", "metrics", "y_prob", Renamed("y_proba", UNSTATED)),
    **everywhere("precision_recall_curve", "metrics", "probas_pred", Renamed("y_score", UNSTATED)),
    **everywhere("make_scorer", "metrics", "needs_proba",
                 Renamed("response_method", "predict", {True: "predict_proba"})),
    **everywhere("make_scorer", "metrics", "needs_threshold",
                 Renamed("response_method", "predict", {True: ("decision_function", "predict_proba")})),
    **everywhere("pairwise_distances pairwise.check_pairwise_arrays", "metrics", "force_all_finite",
                 Renamed("ensure_all_finite", True)),
    **everywhere("check_array check_X_y as_float_array", "utils", "force_all_finite",
                 Renamed("ensure_all_finite", True)),
    **everywhere("cross_val_predict cross_val_score cross_validate learning_curve permutation_test_score "
                 "validation_curve", "model_selection", "fit_params", Renamed("params", None)),
    **everywhere("ClassifierChain RegressorChain", "multioutput", "base_estimator", Renamed("estimator", None)),
    **everywhere("OneHotEncoder", "preprocessing", "sparse", Renamed("sparse_output", True)),
}
# The documented setting that keeps what the prior version did when the argument was left out.
KEPT: dict[tuple[str, str], Any] = {
    ("sklearn.cluster.HDBSCAN", "copy"): False,
    ("sklearn.datasets.fetch_openml", "parser"): "liac-arff",
    ("sklearn.ensemble.HistGradientBoostingClassifier", "categorical_features"): None,
    ("sklearn.ensemble.HistGradientBoostingRegressor", "categorical_features"): None,
    ("sklearn.naive_bayes.BernoulliNB", "force_alpha"): False,
    ("sklearn.naive_bayes.CategoricalNB", "force_alpha"): False,
    ("sklearn.naive_bayes.ComplementNB", "force_alpha"): False,
    ("sklearn.naive_bayes.MultinomialNB", "force_alpha"): False,
    ("sklearn.preprocessing.KBinsDiscretizer", "subsample"): None,
}


# Documented changes that only some data or some later calls meet. The call alone does not show whether it is one
# of them, so such an entry leaves a pair open. A change that every such call meets has no line: another default,
# a new message or an error. The tests list those, so that each new documented entry is reviewed for this question.
UNSEEN: dict[tuple[str, str], str] = {
    **{(f"sklearn.ensemble.{name}", "max_samples"): "Only a later fit with sample_weight meets it."
       for name in ("BaggingClassifier", "BaggingRegressor")},
    **{(f"sklearn.ensemble.{name}", "categorical_features"): "Only dataframe columns of dtype category meet it."
       for name in ("HistGradientBoostingClassifier", "HistGradientBoostingRegressor")},
    ("sklearn.datasets.fetch_openml", "parser"): "Only dense data meets it. Sparse data is read as before.",
    ("sklearn.preprocessing.KBinsDiscretizer", "subsample"): "Only data with more than 200000 rows meets it.",
    ("sklearn.metrics.pairwise.check_pairwise_arrays", "dtype"): "Only arrays without a float type meet it.",
    **{(f"sklearn.metrics.DetCurveDisplay.{name}", "drop_intermediate"): "Only curves with such points meet it."
       for name in ("from_estimator", "from_predictions")},
    ("sklearn.utils.estimator_checks.check_array_api_input", "check_values"): "Only results that differ meet it.",
}


def unseen(entry: Entry) -> bool:
    return entry.status == "documented_only" and (entry.symbol, entry.parameter) in UNSEEN


def same_setting(first: Value, second: Value) -> bool:
    """Equal for the documentation, where 1 and 1.0 are one number and a list may stand for a tuple."""
    if first == second:
        return True
    if first.kind != "literal" or second.kind != "literal":
        return False
    if {first.type, second.type} <= {"int", "float"}:
        return first.value == second.value
    return {first.type, second.type} <= {"list", "tuple"} and len(first.value) == len(second.value) and all(
        map(same_setting, first.value, second.value))


def other_setting(first: Value, second: Value, texts: bool = False) -> bool:
    """Two values that certainly ask for different things. Texts count only where they have no synonyms."""
    if first.kind != "literal" or second.kind != "literal" or same_setting(first, second):
        return False
    types = {first.type, second.type}
    return types <= {"int", "float"} or types == {"bool"} or texts and types <= {"str", "tuple", "list"}


class Harmless(NamedTuple):
    """A setting that may differ from the saved runs, because it cannot affect what they prove."""

    reason: str
    place: int | None = None  # its position in the call, the same on both versions
    values: tuple[Any, ...] | None = None  # only these values, or None for any


SIZE = "Only sets how many groups are made. The start, the updates and the choice of the best start are the same code."
SEED = "The runs fix the seed on both sides, and every tested seed agrees. The same seed gives the same start."
PRINTS = "Only prints progress."
COPIES = "Only says whether the input may be overwritten while the call runs."
TABLE = "The data of the call. Both versions read it in the same way, and no answer speaks about the data."
MEAN = "States the default of both versions."
# Reviewed by reading both versions, and each line is confirmed by the calls of test_repairs_differential.py. The
# stochastic gradient functions have no line: their stopping rule and step size interact with every setting.
# Weights, tolerances, limits and penalties are missing on purpose. When in doubt, a setting is left out.
HARMLESS: dict[str, dict[str, Harmless]] = {
    "sklearn.cluster.KMeans": {"n_clusters": Harmless(SIZE, 0), "random_state": Harmless(SEED),
                               "verbose": Harmless(PRINTS), "copy_x": Harmless(COPIES)},
    "sklearn.cluster.MiniBatchKMeans": {"n_clusters": Harmless(SIZE, 0), "random_state": Harmless(SEED),
                                        "verbose": Harmless(PRINTS)},
    "sklearn.cluster.k_means": {"X": Harmless(TABLE, 0), "n_clusters": Harmless(SIZE, 1),
                                "random_state": Harmless(SEED), "verbose": Harmless(PRINTS),
                                "copy_x": Harmless(COPIES)},
    "sklearn.cluster.AgglomerativeClustering": {"n_clusters": Harmless(
        "Only says where the finished tree is cut. The merges, which the runs compare, come first.", 0)},
    "sklearn.cluster.FeatureAgglomeration": {"n_clusters": Harmless(
        "Only says where the finished tree is cut. The merges, which the runs compare, come first.", 0)},
    "sklearn.ensemble.AdaBoostClassifier": {
        "n_estimators": Harmless("Only sets how often the same step is repeated."), "random_state": Harmless(SEED)},
    "sklearn.preprocessing.OneHotEncoder": {"handle_unknown": Harmless(
        "Only decides about categories that were not seen. The kind of the output does not depend on it.",
        values=("error", "ignore"))},
    "sklearn.svm.LinearSVC": {"random_state": Harmless(SEED), "verbose": Harmless(PRINTS)},
    "sklearn.svm.LinearSVR": {"random_state": Harmless(SEED), "verbose": Harmless(PRINTS)},
    **{f"sklearn.metrics.{name}": {"y_true": Harmless(TABLE, 0), "y_pred": Harmless(TABLE, 1),
                                   "multioutput": Harmless(MEAN, values=("uniform_average",))}
       for name in ("mean_squared_error", "root_mean_squared_error", "mean_squared_log_error",
                    "root_mean_squared_log_error")},
}


# The functions of the catalog that have a random_state. The first one that makes another number of draws gives other
# numbers to all calls behind it that share its generator. A test compares the list with the installed signatures.
DRAWING = frozenset(f"sklearn.{module}.{name}" for module, names in {
    "cluster": "KMeans MiniBatchKMeans k_means",
    "covariance": "EllipticEnvelope MinCovDet",
    "datasets": "make_sparse_coded_signal make_sparse_spd_matrix",
    "decomposition": "MiniBatchDictionaryLearning MiniBatchSparsePCA dict_learning_online",
    "ensemble": "AdaBoostClassifier AdaBoostRegressor BaggingClassifier BaggingRegressor "
                "HistGradientBoostingClassifier HistGradientBoostingRegressor",
    "linear_model": "ElasticNetCV Lars LassoCV LassoLars LogisticRegression LogisticRegressionCV MultiTaskElasticNetCV "
                    "MultiTaskLassoCV PassiveAggressiveClassifier PassiveAggressiveRegressor SGDClassifier "
                    "SGDOneClassSVM SGDRegressor TheilSenRegressor",
    "manifold": "MDS TSNE smacof",
    "model_selection": "LearningCurveDisplay.from_estimator learning_curve permutation_test_score",
    "multioutput": "ClassifierChain RegressorChain",
    "neural_network": "MLPRegressor",
    "preprocessing": "KBinsDiscretizer",
    "svm": "LinearSVC LinearSVR",
}.items() for name in names.split())


# The other public functions and classes that take a random_state on one of the versions. No entry covers them, so how
# often they draw on each version is not known: PCA can choose another solver on 1.8.0 that draws nothing.
DRAWING_ELSEWHERE = frozenset("""
    AffinityPropagation BaseDecisionTree BaseShuffleSplit BayesianGaussianMixture BernoulliRBM BisectingKMeans
    DecisionTreeClassifier DecisionTreeRegressor DictionaryLearning DummyClassifier ElasticNet ExtraTreeClassifier
    ExtraTreeRegressor ExtraTreesClassifier ExtraTreesRegressor FactorAnalysis FastICA GaussianMixture
    GaussianProcessClassifier GaussianProcessRegressor GaussianRandomProjection GradientBoostingClassifier
    GradientBoostingRegressor GroupKFold GroupShuffleSplit HalvingGridSearchCV HalvingRandomSearchCV IsolationForest
    IterativeImputer KFold KernelPCA Lasso LatentDirichletAllocation LocallyLinearEmbedding MLPClassifier MiniBatchNMF
    MultiTaskElasticNet MultiTaskLasso NMF NeighborhoodComponentsAnalysis NuSVC Nystroem OutputCodeClassifier PCA
    ParameterSampler PartialDependenceDisplay Perceptron PolynomialCountSketch QuantileTransformer RANSACRegressor
    RBFSampler RandomForestClassifier RandomForestRegressor RandomTreesEmbedding RandomizedSearchCV RepeatedKFold
    RepeatedStratifiedKFold Ridge RidgeClassifier SVC ShuffleSplit SkewedChi2Sampler SparsePCA SparseRandomProjection
    SpectralBiclustering SpectralClustering SpectralCoclustering SpectralEmbedding StratifiedGroupKFold StratifiedKFold
    StratifiedShuffleSplit TargetEncoder TruncatedSVD TunedThresholdClassifierCV affinity_propagation dict_learning
    estimate_bandwidth fast_mcd fastica fetch_20newsgroups fetch_covtype fetch_kddcup99 fetch_olivetti_faces fetch_rcv1
    kmeans_plusplus load_files locally_linear_embedding make_biclusters make_blobs make_checkerboard make_circles
    make_classification make_friedman1 make_friedman2 make_friedman3 make_gaussian_quantiles make_hastie_10_2
    make_low_rank_matrix make_moons make_multilabel_classification make_regression make_s_curve make_sparse_uncorrelated
    make_spd_matrix make_swiss_roll mutual_info_classif mutual_info_regression non_negative_factorization
    permutation_importance quantile_transform randomized_svd resample ridge_regression shuffle silhouette_score
    spectral_clustering spectral_embedding train_test_split""".split())

# What the objects of a class no longer have on 1.8.0, beside the settings that the catalog lists as removed or renamed.
# A test compares it with the installed release.
LOST: dict[str, frozenset[str]] = {f"sklearn.{symbol}": frozenset(members.split()) for symbol, members in {
    "cluster.KMeans": "set_predict_request predict(sample_weight)",
    "cluster.MiniBatchKMeans": "set_predict_request predict(sample_weight)",
    "covariance.EllipticEnvelope": "set_score_request",
    "covariance.MinCovDet": "set_score_request",
    "ensemble.AdaBoostClassifier": "algorithm base_estimator_",
    "ensemble.AdaBoostRegressor": "base_estimator_",
    "ensemble.BaggingClassifier": "base_estimator_",
    "ensemble.BaggingRegressor": "base_estimator_",
    "linear_model.PassiveAggressiveClassifier": "loss_function_",
    "linear_model.SGDClassifier": "loss_function_",
    "linear_model.SGDOneClassSVM": "loss_function_",
}.items()}
# Those of them that are called. The others are settings and fitted values.
LOST_METHODS = frozenset({"set_predict_request", "set_score_request"})


def harmless(symbol: str, name: str, value: Value) -> bool:
    known = HARMLESS.get(symbol, {}).get(name)
    return known is not None and (known.values is None or value in map(literal, known.values))


def any_value(symbol: str, name: str) -> bool:
    known = HARMLESS.get(symbol, {}).get(name)
    return known is not None and known.values is None
