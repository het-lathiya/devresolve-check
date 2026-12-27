"""Reviewed triage decisions, one per candidate change.

Every decision was made by reading the installed text of both versions: docstrings with
their version notes, signatures, accepted values and warning texts. Nothing here was run.
Candidates that share the same text share one rule. A rule names its candidates one by
one, so a candidate without a decision stays untriaged and is never covered by accident.

A status describes the strongest documented effect on a call that was valid in the prior
version, and the conditions say which calls that is. When calls that leave a parameter
out are unaffected, but a value that used to be accepted now fails or warns, the
conditions name that value.
"""

from __future__ import annotations

from typing import Any

OLD, NEW = "1.3.2", "1.8.0"
DECISIONS: dict[str, dict[str, Any]] = {}


def add(change: str, symbol: str, parameter: str | None, **triage: Any):
    symbol = f"sklearn.{symbol}"
    key = ":".join(filter(None, (change, symbol, parameter)))
    if key in DECISIONS:
        raise ValueError(f"Two decisions for {key}.")
    evidence = [{**item, "object": item["object"] or symbol} for item in triage.pop("evidence", ())]
    DECISIONS[key] = {**triage, "conditions": tuple(triage.get("conditions", ())),
                      "alternatives": tuple(map(tuple, triage.get("alternatives", ()))), "evidence": tuple(evidence)}


def cite(version: str, source: str, section: str, summary: str, symbol: str | None = None) -> dict[str, Any]:
    return {"version": version, "source": source, "section": section, "summary": summary,
            "object": symbol and f"sklearn.{symbol}"}


def documented(version: str, parameter: str, summary: str, symbol: str | None = None) -> dict[str, Any]:
    return cite(version, "docstring", f"Parameters: {parameter}", summary, symbol)


def signature(version: str, summary: str, symbol: str | None = None) -> dict[str, Any]:
    return cite(version, "signature", "Signature", summary, symbol)


def when(parameter: str, state: str, *value: Any) -> dict[str, Any]:
    return {"parameter": parameter, "state": state, **({"value": value[0]} if value else {})}


def added_id(symbol: str, parameter: str) -> str:
    return f"parameter_added:sklearn.{symbol}:{parameter}"


# --- Removed parameters -------------------------------------------------------------

def removed(symbols: str, name: str, summary: str, *, reason: str, old: str, action: str,
            replacement: str | None = None, renamed: bool = False, state: str = "present",
            new: str | None = None, gone: str | None = None, evidence: tuple = ()):
    """A call that passes a removed parameter fails. `renamed` points at the added candidate."""
    for symbol in symbols.split():
        add("parameter_removed", symbol, name, status="breaks", reason=reason,
            conditions=[when(name, state)],
            evidence=[documented(OLD, name, summary), signature(NEW, gone or f"There is no parameter {name}."),
                      *evidence],
            old_behaviour=old,
            new_behaviour=new or f"The parameter {name} no longer exists, so a call that passes it by name fails.",
            action=action, replacement=added_id(symbol, replacement) if renamed else replacement)


removed("calibration.CalibratedClassifierCV ensemble.AdaBoostClassifier ensemble.AdaBoostRegressor "
        "ensemble.BaggingClassifier ensemble.BaggingRegressor ensemble.BaseEnsemble", "base_estimator",
        "Deprecated since 1.2 in favour of estimator, with removal announced for 1.4.",
        reason="The deprecated name was removed after its announced deprecation period.",
        old="base_estimator is accepted as a deprecated name for estimator.",
        action="Pass the same object as estimator.", replacement="estimator")
removed("cluster.AgglomerativeClustering cluster.FeatureAgglomeration", "affinity",
        "Deprecated since 1.2 and announced to be renamed to metric in 1.4.",
        reason="The deprecated name was removed. The parameter metric already exists in 1.3.2.",
        old="affinity is accepted as a deprecated name for metric.",
        action="Pass the same value as metric.", replacement="metric")
removed("cluster.Birch", "copy", "Chooses if the given data is copied. The default is True.",
        reason="The parameter is gone. Neither docstring names a replacement.",
        old="copy decides if the input data is copied or may be overwritten.",
        action="Remove copy from the call.")
removed("linear_model.TheilSenRegressor", "copy_X", "Chooses if X is copied. The default is True.",
        reason="The parameter is gone. Neither docstring names a replacement.",
        old="copy_X decides if X is copied or may be overwritten.", action="Remove copy_X from the call.")
removed("covariance.graphical_lasso", "cov_init",
        "Deprecated since 1.3, documented as having no effect, with removal announced for 1.5.",
        reason="The parameter had no effect in 1.3.2, but passing it now fails.",
        old="cov_init is accepted and has no effect.", action="Remove cov_init from the call.")
removed("datasets.make_sparse_coded_signal", "data_transposed",
        "Deprecated since 1.3 with default False. Removal was announced for 1.5.",
        reason="The deprecated switch was removed. Code that relied on transposed output has to transpose itself.",
        old="data_transposed chooses if Y, D and X are returned transposed.",
        action="Remove data_transposed and transpose the three returned arrays where the old layout is needed.")
removed("datasets.make_sparse_spd_matrix", "dim", "The size of the random matrix.", renamed=True, state="keyword",
        reason="Renamed to n_dim in 1.4. Both names are the first parameter, so a positional call still works.",
        old="dim sets the size of the matrix.", action="Pass the size as n_dim or by position.", replacement="n_dim",
        evidence=(documented(NEW, "n_dim", "Renamed from dim in 1.4."),))
removed("decomposition.MiniBatchDictionaryLearning decomposition.MiniBatchSparsePCA", "n_iter",
        "Deprecated in favour of max_iter, with removal announced for 1.4.", replacement="max_iter",
        reason="Removed in favour of max_iter. The two do not count the same thing: n_iter counted mini-batches, "
               "max_iter counts passes over the whole dataset.",
        old="n_iter sets the number of iterations over mini-batches.",
        action="Use max_iter and convert the number from mini-batches to passes over the dataset.",
        evidence=(documented(NEW, "max_iter", "Counts iterations over the complete dataset."),))
removed("decomposition.dict_learning_online", "n_iter",
        "Number of mini-batch iterations. Deprecated since 1.1 in favour of max_iter.", replacement="max_iter",
        reason="Removed in favour of max_iter, which counts passes over the dataset and not mini-batches.",
        old="n_iter sets the number of mini-batch iterations.",
        action="Use max_iter and convert the number from mini-batches to passes over the dataset.",
        evidence=(documented(NEW, "max_iter", "Counts iterations over the complete dataset."),))
for name, use in (("inner_stats", "passes earlier inner statistics to the algorithm"),
                  ("iter_offset", "states how many iterations were already done"),
                  ("return_inner_stats", "also returns the inner statistics")):
    removed("decomposition.dict_learning_online", name,
            "Deprecated since 1.1 as internal only, with removal announced for 1.4.",
            reason="The parameter was declared internal and was removed without a replacement.",
            old=f"{name} {use}.", action=f"Remove {name}. The docstring names no replacement.")
removed("decomposition.dict_learning_online", "return_n_iter",
        "Deprecated since 1.1. From 1.4 the number of iterations is never returned.",
        reason="The switch was removed, and the function never returns the number of iterations.",
        old="return_n_iter also returns the number of iterations.",
        action="Remove return_n_iter and unpack one value less. The class MiniBatchDictionaryLearning has n_iter_.")
removed("ensemble.AdaBoostClassifier", "algorithm",
        "Chooses SAMME.R or SAMME. The default is the real boosting algorithm SAMME.R.",
        reason="The choice was removed. Only the discrete SAMME code is left in the 1.8.0 source. A call that leaves "
               "algorithm out does not fail, but it used SAMME.R before, so its model can change without a message.",
        old="algorithm chooses between SAMME.R, the default, and SAMME.",
        new="A call that passes algorithm fails. A call without it always uses SAMME instead of SAMME.R.",
        action="Remove algorithm and check the scores again, because SAMME.R is no longer available.")
removed("linear_model.ARDRegression linear_model.BayesianRidge", "n_iter",
        "Deprecated since 1.3 in favour of max_iter, with removal announced for 1.5.", replacement="max_iter",
        reason="The deprecated name was removed. The parameter max_iter already exists in 1.3.2.",
        old="n_iter is accepted as a deprecated name for max_iter.", action="Pass the same number as max_iter.")
removed("linear_model.Lars linear_model.LarsCV linear_model.LassoLars linear_model.LassoLarsCV "
        "linear_model.LassoLarsIC linear_model.OrthogonalMatchingPursuit "
        "linear_model.OrthogonalMatchingPursuitCV", "normalize",
        "Deprecated since 1.2 with default False. StandardScaler is suggested for standardizing.",
        reason="The deprecated option was removed. StandardScaler divides by the standard deviation and not by the "
               "l2-norm, so it is not an exact replacement.",
        old="normalize=True centres each regressor and divides it by its l2-norm before the fit.",
        action="Remove normalize. If it was True, scale the data in a pipeline and check the penalty again.")
removed("linear_model.LogisticRegression linear_model.LogisticRegressionCV", "multi_class",
        "Chooses one-vs-rest or multinomial. auto takes one-vs-rest for binary data and for liblinear.",
        reason="The choice was removed. The 1.8.0 source also raises an error for liblinear with three or more "
               "classes, which the old default auto handled as one-vs-rest.",
        old="multi_class chooses between one-vs-rest and the multinomial loss.",
        new="A call that passes multi_class fails. With three or more classes, every solver except liblinear uses "
            "the multinomial loss, and liblinear needs OneVsRestClassifier around it.",
        action="Remove multi_class. For one-vs-rest, wrap the estimator in OneVsRestClassifier.",
        evidence=(cite(NEW, "docstring", "Summary",
                       "Every solver except liblinear uses the multinomial loss for three or more classes.",
                       "linear_model.LogisticRegression"),))
removed("linear_model.RidgeCV linear_model.RidgeClassifierCV", "store_cv_values",
        "Chooses if cross-validation values are stored in cv_values_.", renamed=True, replacement="store_cv_results",
        reason="Renamed to store_cv_results in 1.5. The fitted attribute was renamed as well.",
        old="store_cv_values=True stores the values in the attribute cv_values_.",
        action="Pass store_cv_results and read cv_results_ instead of cv_values_.",
        evidence=(documented(NEW, "store_cv_results", "Renamed from store_cv_values in 1.5. Fills cv_results_."),))
removed("manifold.TSNE", "n_iter", "Maximum number of optimization iterations.", renamed=True, replacement="max_iter",
        reason="Renamed to max_iter in 1.5 with the same meaning and the same default.",
        old="n_iter sets the maximum number of iterations.", action="Pass the same number as max_iter.",
        evidence=(documented(NEW, "max_iter", "Renamed from n_iter in 1.5."),))
removed("metrics.brier_score_loss", "y_prob", "Probabilities of the positive class.", renamed=True, state="keyword",
        replacement="y_proba", reason="y_proba takes the same second position, so a positional call still works.",
        old="y_prob passes the probabilities.", action="Pass the probabilities as y_proba or by position.",
        evidence=(documented(NEW, "y_proba", "Predicted probabilities. One column means the positive class."),))
removed("metrics.log_loss", "eps", "Clipping bound. Deprecated since 1.3, with removal announced for 1.5.",
        reason="Removed. The 1.8.0 source always clips with the machine epsilon of the data type, which is what "
               "the old default auto did, so only calls that pass eps are affected.",
        old="eps sets how far predicted probabilities are kept away from 0 and 1.",
        action="Remove eps. Clip the probabilities before the call if another bound is needed.")
for name, use, method in (("needs_proba", "makes the scorer use predict_proba", 'response_method="predict_proba"'),
                          ("needs_threshold", "makes the scorer use decision_function or predict_proba",
                           'response_method=("decision_function", "predict_proba")')):
    removed("metrics.make_scorer", name, f"If True, it {use}.", renamed=True, replacement="response_method",
            reason="Removed in favour of response_method. make_scorer accepts further keywords for the metric, so the "
                   "old name is not refused when the scorer is made. It is passed on to the metric function.",
            old=f"{name}=True {use}.",
            new=f"{name} is taken as a keyword for the metric. The scorer uses predict, and the metric fails when it "
                f"does not accept {name}.",
            action=f"Replace {name}=True with {method}.",
            evidence=(documented(NEW, "response_method", "Names the prediction method. The default is predict."),
                      documented(NEW, "kwargs", "Further keywords are passed to the metric function.")))
for name, new_name, value in (("mean_squared_error", "root_mean_squared_error", "MSE"),
                              ("mean_squared_log_error", "root_mean_squared_log_error", "MSLE")):
    removed(f"metrics.{name}", "squared", f"True returns the {value}, False returns its square root.",
            reason=f"The option was removed. {new_name} exists since 1.4 and returns the square root.",
            old=f"squared=False returns the square root of the {value}. The default returns the {value}.",
            action=f"Use {new_name} for squared=False. Remove squared=True.",
            replacement=f"name_added:sklearn.metrics.{new_name}",
            evidence=(cite(NEW, "docstring", "Summary", "Returns the root of the mean squared error. Added in 1.4.",
                           f"metrics.{new_name}"),))
removed("metrics.pairwise.check_pairwise_arrays utils.as_float_array utils.check_X_y utils.check_array",
        "force_all_finite", "Chooses if infinite and missing values are refused.", renamed=True,
        replacement="ensure_all_finite", reason="Renamed to ensure_all_finite in 1.6 with the same values.",
        old="force_all_finite controls the check for infinite and missing values.",
        action="Pass the same value as ensure_all_finite.",
        evidence=(documented(NEW, "ensure_all_finite", "Renamed from force_all_finite."),))
removed("metrics.pairwise_distances", "force_all_finite", "Chooses if infinite and missing values are refused.",
        renamed=True, replacement="ensure_all_finite",
        reason="Renamed to ensure_all_finite in 1.6. The function accepts further keywords for the metric, so the old "
               "name is passed on to the metric. The text shows no metric that accepts it.",
        old="force_all_finite controls the check for infinite and missing values.",
        new="force_all_finite is passed on as a metric keyword, so the metric fails when it does not accept it. "
            "With metric precomputed the keyword is ignored.",
        action="Pass the same value as ensure_all_finite.",
        evidence=(documented(NEW, "ensure_all_finite", "Renamed from force_all_finite."),
                  documented(NEW, "kwds", "Further keywords are passed to the distance function.")))
removed("metrics.pairwise.manhattan_distances", "sum_over_features",
        "Deprecated since 1.2, with removal announced for 1.4.",
        reason="The deprecated switch was removed. The default already returned the summed distances.",
        old="sum_over_features=False returns one distance per feature.",
        action="Remove sum_over_features. Compute the absolute differences directly if they are needed.")
removed("metrics.precision_recall_curve", "probas_pred", "Target scores or probabilities.", renamed=True,
        state="keyword", replacement="y_score",
        reason="y_score takes the same second position, so a positional call still works.",
        old="probas_pred passes the scores.", action="Pass the scores as y_score or by position.",
        evidence=(documented(NEW, "y_score", "Target scores, with the same meaning as before."),))
removed("model_selection.LearningCurveDisplay.from_estimator", "log_scale",
        "Deprecated since 1.3. The axis scale of the display is suggested instead.",
        reason="The deprecated option was removed as announced for 1.5.",
        old="log_scale chooses a logarithmic x-axis.", action="Set the scale on display.ax_ after plotting.")
removed("model_selection.cross_val_predict model_selection.cross_val_score model_selection.cross_validate "
        "model_selection.learning_curve model_selection.permutation_test_score model_selection.validation_curve",
        "fit_params", "Parameters for the fit method of the estimator.", renamed=True, replacement="params",
        reason="Removed. params also reaches the fit method. With metadata routing it can reach scorers and splitters.",
        old="fit_params passes extra arguments to fit.", action="Pass the same dictionary as params.",
        evidence=(documented(NEW, "params", "Parameters for the fit method, and for others when routed."),))
removed("preprocessing.OneHotEncoder", "sparse",
        "Deprecated since 1.2 in favour of sparse_output, with removal announced for 1.4.",
        reason="The deprecated name was removed. sparse_output already exists in 1.3.2.",
        old="sparse is accepted as a deprecated name for sparse_output.",
        action="Pass the same value as sparse_output. Keep False where dense output is needed.",
        replacement="sparse_output")
removed("semi_supervised.SelfTrainingClassifier", "base_estimator", "The wrapped estimator, a required parameter.",
        renamed=True, state="keyword", replacement="estimator",
        reason="Replaced by estimator, which has the same first position, so a positional call still works.",
        old="base_estimator passes the wrapped estimator. The fitted clone is base_estimator_.",
        action="Pass estimator, and read estimator_ instead of base_estimator_.",
        evidence=(documented(NEW, "estimator", "Added in 1.6 to replace base_estimator. Fills estimator_."),))
removed("utils.estimator_checks.check_estimator", "generate_only",
        "If True, a generator of estimator and check pairs is returned.",
        reason="The option was removed. The new function estimator_checks_generator yields the pairs.",
        old="generate_only=True returns the checks without running them.",
        new="The second parameter is gone and the others are keyword only, so passing it in any way fails.",
        action="Call estimator_checks_generator to get the checks.",
        replacement="name_added:sklearn.utils.estimator_checks.estimator_checks_generator",
        evidence=(cite(NEW, "docstring", "Summary", "Yields all checks for an estimator.",
                       "utils.estimator_checks.estimator_checks_generator"),))
removed("utils.extmath.density", "kwargs", "Ignored. Deprecated since 1.2, with removal announced for 1.4.",
        reason="Extra keywords were ignored in 1.3.2 and are refused now. kwargs only collects them, so the name itself "
               "never appears in a call.",
        old="Any extra keyword is accepted and ignored.",
        new="The function accepts no extra keywords, so a call with any of them fails.",
        gone="The function takes no extra keywords.", action="Remove the extra keywords.")


def removed_from_check(name: str, parameter: str, *, reason: str, old: str, new: str, action: str,
                       replacement: str | None = None, state: str = "keyword"):
    """The single estimator checks document no parameters, so both signatures are the evidence."""
    symbol = f"utils.estimator_checks.{name}"
    add("parameter_removed", symbol, parameter, status="breaks", reason=reason, conditions=[when(parameter, state)],
        evidence=[signature(OLD, f"Accepts {parameter}."), signature(NEW, f"There is no parameter {parameter}.")],
        old_behaviour=old, new_behaviour=new, action=action,
        replacement=replacement and added_id(symbol, replacement))


removed_from_check("check_array_api_input", "dtype", replacement="dtype_name",
                   reason="dtype_name takes its place with the same default float64.",
                   old="dtype names the data type of the test arrays.", new="A call that passes dtype fails.",
                   action="Pass the same name as dtype_name.")
removed_from_check("check_class_weight_balanced_linear_classifier", "Classifier", state="present",
                   replacement="estimator_orig",
                   reason="The parameter was renamed and its meaning changed. The 1.3.2 source creates an object from a "
                          "class, the 1.8.0 source clones an object.",
                   old="Classifier passes the class itself.",
                   new="The keyword Classifier fails. A class passed by position is cloned as if it were an object.",
                   action="Pass an estimator object as estimator_orig.")
removed_from_check("check_classifier_multioutput", "estimator", replacement="estimator_orig",
                   reason="Only the name changed. Both versions clone the object, and a positional call still works.",
                   old="estimator passes the estimator object.", new="A call that passes estimator by name fails.",
                   action="Pass the object as estimator_orig or by position.")
removed_from_check("check_parameters_default_constructible", "Estimator", replacement="estimator_orig",
                   reason="Only the name changed. Both sources take an object and look up its class, and a positional "
                          "call still works.",
                   old="Estimator passes the estimator object.", new="A call that passes Estimator by name fails.",
                   action="Pass the object as estimator_orig or by position.")
removed_from_check("check_estimators_fit_returns_self", "readonly_memmap", state="present",
                   reason="The option was removed. The separate check check_readonly_memmap_input covers such data.",
                   old="readonly_memmap=True repeats the check on read-only data.",
                   new="A call that passes readonly_memmap fails, by name or by position.",
                   action="Remove it and call check_readonly_memmap_input for read-only data.")


# --- Changed defaults ---------------------------------------------------------------

def default(symbols: str, name: str, status: str, reason: str, before: str, after: str, *,
            old: str | None = None, new: str | None = None, action: str | None = None,
            conditions: tuple = (), alternatives: tuple = (), replacement: str | None = None, evidence: tuple = ()):
    for symbol in symbols.split():
        add("default_changed", symbol, name, status=status, reason=reason, conditions=conditions,
            alternatives=alternatives,
            evidence=[documented(OLD, name, before), documented(NEW, name, after), *evidence],
            old_behaviour=old, new_behaviour=new, action=action, replacement=replacement)


default("calibration.CalibratedClassifierCV", "ensemble", "no_effect",
        "auto means True, except for a FrozenEstimator, and that class does not exist in 1.3.2.",
        "The default is True.", "auto uses False for a FrozenEstimator and True otherwise.")
default("cluster.AgglomerativeClustering cluster.FeatureAgglomeration", "metric", "breaks",
        "A call that leaves metric out still uses euclidean. An explicit None was documented in 1.3.2, but the "
        "accepted values in 1.8.0 no longer include it.",
        "None is the default and means euclidean.", "The default is euclidean, and None is no longer described.",
        old="metric=None is accepted and means euclidean.", new="metric=None is refused when the estimator is fitted.",
        action='Remove metric=None or write metric="euclidean".', conditions=(when("metric", "equals", None),))
default("cluster.HDBSCAN", "copy", "warns",
        "The value stays False for now. The 1.8.0 source raises a FutureWarning in fit when copy is left out.",
        "The default is False.", "The default will change from False to True in 1.10.",
        old="copy left out means False, without a message.", new="copy left out still means False, but fit warns.",
        action="Set copy explicitly.", conditions=(when("copy", "absent"),),
        evidence=(signature(NEW, "The default is the marker value warn."),))
default("cluster.KMeans cluster.k_means", "n_init", "changes_results",
        "The effective default was 10 runs. With the default init k-means++ it is now one run. For a random or "
        "callable init, auto still means 10 runs.",
        "The default is 10 and will change to auto in 1.4.",
        "The default is auto: 1 run for k-means++ or given centres, 10 for random or callable init.",
        old="n_init left out runs k-means 10 times and keeps the best result.",
        new="n_init left out runs k-means once when init is k-means++.",
        action="Set n_init=10 to keep the old number of runs.",
        conditions=(when("n_init", "absent"), when("init", "absent")),
        alternatives=((when("n_init", "absent"), when("init", "equals", "k-means++")),))
default("cluster.MiniBatchKMeans", "n_init", "changes_results",
        "The effective default was 3 initializations. With the default init k-means++ it is now one. For a random or "
        "callable init, auto still means 3.",
        "The default is 3 and will change to auto in 1.4.",
        "The default is auto: 1 for k-means++ or given centres, 3 for random or callable init.",
        old="n_init left out tries 3 random initializations.",
        new="n_init left out tries one initialization when init is k-means++.",
        action="Set n_init=3 to keep the old number of initializations.",
        conditions=(when("n_init", "absent"), when("init", "absent")),
        alternatives=((when("n_init", "absent"), when("init", "equals", "k-means++")),))
default("datasets.fetch_openml", "parser", "changes_results",
        "The effective default was liac-arff. auto chooses pandas for dense data, and the Notes list differences in "
        "data types and labels. pandas has to be installed for dense data.",
        "The default is liac-arff and will change to auto in 1.4.",
        "The default is auto: liac-arff for sparse data and pandas otherwise.",
        old="parser left out reads the file with liac-arff.",
        new="parser left out reads dense data with pandas, so types and category labels can differ.",
        action='Set parser="liac-arff" to keep the old types.', conditions=(when("parser", "absent"),),
        evidence=(cite(NEW, "docstring", "Notes", "Lists the data type and label differences of the two parsers."),))
default("decomposition.MiniBatchDictionaryLearning", "max_iter", "changes_results",
        "With None, the older rule n_iter applied, which counted 1000 mini-batches. The new default counts up to 1000 "
        "passes over the dataset, so the amount of training differs.",
        "The default is None. n_iter is ignored only when max_iter is set.",
        "The default is 1000 iterations over the complete dataset.",
        old="max_iter left out runs 1000 iterations over mini-batches.",
        new="max_iter left out runs up to 1000 passes over the dataset, unless early stopping ends them.",
        action="Set max_iter to the number of passes that is wanted.", conditions=(when("max_iter", "absent"),),
        evidence=(documented(OLD, "n_iter", "Counts iterations over data batches. The default is 1000."),))
default("decomposition.MiniBatchSparsePCA", "max_iter", "changes_results",
        "With None, the older rule n_iter applied, which counted mini-batches. The docstring gives 100 as its default, "
        "but the 1.3.2 source passes a marker on that ends up as 1000. The new default counts passes over the dataset.",
        "The default is None. n_iter is ignored only when max_iter is set.",
        "The default is 1000 iterations over the complete dataset.",
        old="max_iter left out runs a fixed number of iterations over mini-batches.",
        new="max_iter left out runs up to 1000 passes over the dataset, unless early stopping ends them.",
        action="Set max_iter to the number of passes that is wanted.", conditions=(when("max_iter", "absent"),),
        evidence=(documented(OLD, "n_iter", "Counts mini-batch iterations and is deprecated for max_iter."),))
default("decomposition.dict_learning_online", "max_iter", "changes_results",
        "With None, the older rule n_iter applied, which counted 100 mini-batches. The new default counts up to 100 "
        "passes over the dataset.",
        "The default is None. n_iter is ignored only when max_iter is set.",
        "The default is 100 iterations over the complete dataset.",
        old="max_iter left out runs 100 iterations over mini-batches.",
        new="max_iter left out runs up to 100 passes over the dataset, unless early stopping ends them.",
        action="Set max_iter to the number of passes that is wanted.", conditions=(when("max_iter", "absent"),),
        evidence=(documented(OLD, "n_iter", "Counts mini-batch iterations. The default is 100."),))
default("decomposition.NMF decomposition.MiniBatchNMF decomposition.non_negative_factorization", "n_components",
        "no_effect",
        "None kept all features. auto takes the size from given W or H and otherwise also keeps all features. In "
        "1.3.2, given matrices had to match the number of features, so calls that worked keep their size.",
        "None is the default and keeps all features.", "auto is the default since 1.6 and infers the size from W or H.")
default("ensemble.BaggingClassifier ensemble.BaggingRegressor", "max_samples", "changes_results",
        "Without sample_weight, the old 1.0 and the new None both draw as many samples as X has rows. When fit receives "
        "sample_weight, 1.8.0 draws the rows by weight for every max_samples, left out or given. A fraction, also an "
        "explicit 1.0, then counts from the sum of the weights. A constructor call does not show what fit receives.",
        "The default is 1.0, a share of the rows of X.",
        "None draws as many samples as X has rows. A fraction is a share of the sum of the weights when weights are given.",
        old="When fit receives sample_weight, rows are drawn without regard to the weights, which are then passed on to "
            "the base estimator. A fraction is a share of the rows.",
        new="When fit receives sample_weight, the weights are the probabilities for drawing rows and are not passed on. A "
            "fraction is a share of their sum. Without sample_weight nothing changes.",
        action="If fit receives sample_weight, compare the scores and keep bootstrap=True. No setting restores the old "
               "drawing.",
        conditions=(when("max_samples", "absent"),), alternatives=((when("max_samples", "present"),),),
        evidence=(documented(NEW, "bootstrap", "Strongly recommends True when fitting with sample_weight."),))
default("ensemble.HistGradientBoostingClassifier ensemble.HistGradientBoostingRegressor", "categorical_features",
        "changes_results",
        "None treated no feature as categorical. from_dtype treats dataframe columns of dtype category as categorical. "
        "Arrays and dataframes without such columns are not affected.",
        "None is the default and means no categorical features.",
        "from_dtype is the default and uses the category dtype of dataframe columns.",
        old="Without categorical_features, no column is handled as categorical.",
        new="Without categorical_features, dataframe columns of dtype category are handled as categorical.",
        action="Set categorical_features=None to keep the old handling.",
        conditions=(when("categorical_features", "absent"),))
default("linear_model.ARDRegression linear_model.BayesianRidge", "max_iter", "breaks",
        "A call that leaves max_iter out still runs at most 300 iterations. An explicit None was documented in 1.3.2, "
        "but the accepted values in 1.8.0 are integers only.",
        "None is the default and corresponds to 300.", "The default is 300, and None is no longer described.",
        old="max_iter=None is accepted and means 300.", new="max_iter=None is refused when the estimator is fitted.",
        action="Remove max_iter=None or write max_iter=300.", conditions=(when("max_iter", "equals", None),))
default("linear_model.ElasticNetCV linear_model.LassoCV linear_model.MultiTaskElasticNetCV "
        "linear_model.MultiTaskLassoCV", "alphas", "warns",
        "A call that leaves alphas out still tests 100 automatic values, and the source gives no warning for it. An "
        "explicit alphas=None is deprecated and warns.",
        "None is the default and sets the values automatically.",
        "alphas=None is deprecated since 1.7 and will be removed in 1.9. An integer is accepted.",
        old="alphas=None chooses the values automatically.",
        new="alphas=None still chooses them automatically, but fit raises a FutureWarning.",
        action="Remove alphas=None, which works in both versions.", conditions=(when("alphas", "equals", None),))
default("linear_model.ElasticNetCV linear_model.LassoCV linear_model.MultiTaskElasticNetCV "
        "linear_model.MultiTaskLassoCV", "n_alphas", "warns",
        "Leaving n_alphas out still means 100 values. Passing it is deprecated, and the source warns.",
        "The default is 100 values along the path.", "Deprecated since 1.7 in favour of alphas. Removal is in 1.9.",
        old="n_alphas sets the number of automatic values.",
        new="n_alphas still sets the number, but fit raises a FutureWarning.",
        action="Pass the same integer as alphas once only 1.8.0 has to be supported.",
        conditions=(when("n_alphas", "present"),), replacement="alphas")
default("linear_model.LogisticRegression", "l1_ratio", "warns",
        "Leaving l1_ratio out still means a pure L2 penalty with the default penalty. An explicit None is deprecated.",
        "None is the default, and the value is only used for elasticnet.",
        "The default changed to 0.0 in 1.8. None is deprecated and will be removed in 1.10.",
        old="l1_ratio=None is accepted without a message.", new="l1_ratio=None still works, but fit warns.",
        action="Remove l1_ratio=None or write l1_ratio=0.", conditions=(when("l1_ratio", "equals", None),))
default("linear_model.LogisticRegression", "penalty", "warns",
        "Leaving penalty out still means L2. Passing it is deprecated, and the source warns for every explicit value.",
        "The default is l2.", "Deprecated since 1.8 in favour of l1_ratio. Removal is in 1.10.",
        old="penalty chooses the penalty without a message.",
        new="penalty still chooses the penalty, but fit raises a FutureWarning.",
        action="Use l1_ratio=0 for l2, l1_ratio=1 for l1, a value between for elasticnet, and an infinite C for None.",
        conditions=(when("penalty", "present"),), replacement="l1_ratio")
default("linear_model.LogisticRegressionCV", "l1_ratios", "warns",
        "The value stays None for now. The 1.8.0 source raises a FutureWarning in fit when l1_ratios is left out. "
        "Passing None is deprecated as well.",
        "The default is None, and the values are only used for elasticnet.",
        "None is deprecated since 1.8. The default will change to (0.0,) in 1.10.",
        old="l1_ratios left out means None, without a message.",
        new="l1_ratios left out still means an L2 penalty by default, but fit warns.",
        action="Pass l1_ratios=(0,) once only 1.8.0 has to be supported.", conditions=(when("l1_ratios", "absent"),),
        evidence=(signature(NEW, "The default is the marker value warn."),))
default("linear_model.LogisticRegressionCV", "penalty", "warns",
        "Leaving penalty out still means L2. Passing it is deprecated, and the source warns for every explicit value.",
        "The default is l2.", "Deprecated since 1.8. Removal is in 1.10.",
        old="penalty chooses the penalty without a message.",
        new="penalty still chooses the penalty, but fit raises a FutureWarning.",
        action="Use l1_ratios=(0,) for l2, (1,) for l1, and values between for elasticnet.",
        conditions=(when("penalty", "present"),), replacement="l1_ratios")
default("linear_model.QuantileRegressor", "solver", "changes_results",
        "The effective default was interior-point, which the docstring calls unavailable from scipy 1.11. The new "
        "default is highs. The text does not say how far the fitted values differ.",
        "The default is interior-point and will change to highs in 1.4.", "The default changed to highs in 1.4.",
        old="solver left out uses interior-point, which needs a scipy version before 1.11.",
        new="solver left out uses highs.", action='Set solver="highs" to use the same solver in both versions.',
        conditions=(when("solver", "absent"),))
default("linear_model.SGDClassifier linear_model.SGDOneClassSVM", "eta0", "breaks",
        "The default schedule optimal does not use eta0, so leaving it out changes nothing there. For the other "
        "schedules 1.3.2 refused 0.0. An explicit eta0=0.0 was accepted with optimal, and 1.8.0 refuses zero.",
        "The default is 0.0, because the default schedule does not use the value.",
        "The default is 0.01, and values must be greater than 0.",
        old="eta0=0.0 is accepted with the default schedule.", new="eta0=0.0 is refused when the estimator is fitted.",
        action="Remove eta0=0.0 or pass a positive value.", conditions=(when("eta0", "equals", 0.0),),
        alternatives=((when("eta0", "equals", 0),),))
default("manifold.MDS", "dissimilarity", "warns",
        "Renamed to metric in 1.8. Leaving it out still means euclidean. Passing it warns.",
        "The default is euclidean.", "Deprecated since 1.8. The parameter was renamed to metric.",
        old="dissimilarity chooses euclidean or precomputed.",
        new="dissimilarity still works, but fit raises a FutureWarning.",
        action="Pass the value as metric once only 1.8.0 has to be supported.",
        conditions=(when("dissimilarity", "present"),), replacement="metric")
default("manifold.MDS", "metric", "warns",
        "The meaning moved: metric now names a distance, and metric_mds is the old switch. True and False still work "
        "with a FutureWarning until 1.10. Leaving metric out still means metric MDS on euclidean distances.",
        "A switch between metric and non-metric MDS, True by default.",
        "Names the distance. True and False are the old meaning and will be dropped in 1.10.",
        old="metric=True or False chooses metric or non-metric MDS.",
        new="The same values still choose it, but fit raises a FutureWarning.",
        action="Pass the switch as metric_mds once only 1.8.0 has to be supported.",
        conditions=(when("metric", "present"),), replacement=added_id("manifold.MDS", "metric_mds"))
default("manifold.MDS manifold.smacof", "eps", "changes_results",
        "The default became stricter in 1.7 together with a corrected convergence rule, so the number of iterations and "
        "the embedding can differ. An explicit value is also measured in another way now.",
        "The default is 0.001, relative to the stress.",
        "The default is 0.000001 since 1.7, after a fix of the convergence criterion.",
        old="eps left out stops at a relative change of 0.001.",
        new="eps left out stops at 0.000001, measured against the squared embedding distances.",
        action="Compare the embeddings, and set eps and max_iter explicitly.", conditions=(when("eps", "absent"),))
for symbol, runs in (("manifold.MDS", 4), ("manifold.smacof", 8)):
    default(symbol, "n_init", "warns",
            f"The value stays {runs} for now. The 1.8.0 source raises a FutureWarning when n_init is left out.",
            f"The default is {runs}.", f"The default will change from {runs} to 1 in 1.9.",
            old=f"n_init left out means {runs} runs, without a message.",
            new=f"n_init left out still means {runs} runs, but a FutureWarning is raised.",
            action=f"Set n_init={runs} to keep the value and avoid the warning.", conditions=(when("n_init", "absent"),),
            evidence=(signature(NEW, "The default is the marker value warn."),))
default("manifold.MDS manifold.smacof", "normalized_stress", "changes_results",
        "The effective default was False. auto gives the raw stress for metric MDS, as before, and the normalized stress "
        "for non-metric MDS. So only non-metric calls change.",
        "The default is False, which returns the raw stress.",
        "The default is auto since 1.4: raw stress for metric MDS and normalized stress otherwise.",
        old="Non-metric MDS returns the raw stress when normalized_stress is left out.",
        new="Non-metric MDS returns the normalized stress when normalized_stress is left out.",
        action="Set normalized_stress=False to keep the raw stress.",
        conditions=(when("normalized_stress", "absent"), when("metric", "equals", False)))
for symbol, name, version, end in (("metrics.PrecisionRecallDisplay", "estimator_name", "1.8", "1.10"),
                                   ("metrics.RocCurveDisplay", "estimator_name", "1.7", "1.9")):
    default(symbol, name, "warns",
            "Leaving the name out still shows no name. Passing it by the old name is deprecated, and the source warns.",
            "The default is None, which shows no name.",
            f"Deprecated since {version} in favour of name. Removal is in {end}.",
            old="estimator_name sets the label of the curve.",
            new="estimator_name still sets the label, but a FutureWarning is raised.",
            action="Pass the label as name once only 1.8.0 has to be supported.",
            conditions=(when(name, "present"),), replacement=added_id(symbol, "name"))
SCORE_DISPLAYS = (("metrics.DetCurveDisplay.from_predictions", "1.8", "1.10"),
                  ("metrics.PrecisionRecallDisplay.from_predictions", "1.8", "1.10"),
                  ("metrics.RocCurveDisplay.from_predictions", "1.7", "1.9"))
for symbol, version, end in SCORE_DISPLAYS:
    default(symbol, "y_pred", "no_effect",
            "y_pred is no longer required, because y_score takes the values. No earlier call left it out, so the new "
            "default changes none. The kind_changed candidate covers calls that pass y_pred by name.",
            "A required array of scores.", f"Deprecated since {version} in favour of y_score.")
default("metrics.check_scoring", "estimator", "no_effect",
        "The parameter was required and is optional now. Every earlier call passed it, so none changes.",
        "The estimator, a required parameter.", "None is accepted and is the default.")
default("metrics.class_likelihood_ratios", "raise_warning", "warns",
        "Leaving it out still warns about a division by zero. Passing it is deprecated, and the source warns.",
        "The default is True.", "Deprecated since 1.7. Removal is in 1.9.",
        old="raise_warning chooses if a division by zero gives a warning.",
        new="raise_warning still works, but every call that passes it raises a FutureWarning.",
        action="Remove raise_warning. Use replace_undefined_by to choose the value for undefined ratios.",
        conditions=(when("raise_warning", "present"),))
default("metrics.fowlkes_mallows_score", "sparse", "warns",
        "The parameter has no effect any more. Passing it is deprecated, and the source warns.",
        "Chooses a sparse matrix for internal work. The default is False.",
        "Deprecated since 1.7 and without effect. Removal is in 1.9.",
        old="sparse chooses the internal matrix type.", new="sparse is ignored, and a FutureWarning is raised.",
        action="Remove sparse from the call.", conditions=(when("sparse", "present"),))
default("metrics.pairwise.check_pairwise_arrays", "dtype", "changes_results",
        "infer_float is the old meaning of None, so leaving dtype out changes nothing. An explicit None now keeps the "
        "input type instead of choosing a float type.",
        "None is the default and chooses a suitable float type.",
        "infer_float is the default and chooses a float type. None keeps the type of the input.",
        old="dtype=None converts the arrays to a suitable float type.", new="dtype=None keeps the type of the input.",
        action='Remove dtype=None, or write dtype="infer_float" for 1.8.0.', conditions=(when("dtype", "equals", None),))
for symbol in ("multioutput.ClassifierChain", "multioutput.RegressorChain"):
    default(symbol, "base_estimator", "no_effect",
            "base_estimator is no longer required, because estimator takes the object. No earlier call left it out, so "
            "the new default changes none. The kind_changed candidate covers calls that pass it by name.",
            "The wrapped estimator, a required parameter.", "Deprecated since 1.7 in favour of estimator.")
default("naive_bayes.BernoulliNB naive_bayes.CategoricalNB naive_bayes.ComplementNB naive_bayes.MultinomialNB",
        "force_alpha", "changes_results",
        "The effective default was False. It only matters for an alpha below 1e-10, so the default alpha of 1.0 and "
        "other usual values are not affected. The conditions name zero. A tiny positive alpha, or an array that holds "
        "such a value, is affected too, but the conditions cannot express it.",
        "The default is False and will change to True in 1.4.", "The default is True since 1.4 and keeps alpha as given.",
        old="A smaller alpha is raised to 1e-10 when force_alpha is left out.",
        new="A smaller alpha, such as 0, is used as given and may cause numerical errors.",
        action="Set force_alpha=False to keep the lower bound.",
        conditions=(when("force_alpha", "absent"), when("alpha", "equals", 0.0)),
        alternatives=((when("force_alpha", "absent"), when("alpha", "equals", 0)),))
default("preprocessing.KBinsDiscretizer", "subsample", "changes_results",
        "For the default strategy quantile the value was already 200000. For uniform and kmeans all rows were used, and "
        "now at most 200000 are. Data with fewer rows is not affected.",
        "The default means 200000 for quantile and None for uniform and kmeans.",
        "The default is 200000 for every strategy since 1.5.",
        old="uniform and kmeans use every row when subsample is left out.",
        new="uniform and kmeans use a random sample of 200000 rows when there are more.",
        action="Set subsample=None to use every row.",
        conditions=(when("subsample", "absent"), when("strategy", "equals", "uniform")),
        alternatives=((when("subsample", "absent"), when("strategy", "equals", "kmeans")),))
# The table of solvers in the source of both versions says which options have a primal form.
default("svm.LinearSVC", "dual", "changes_results",
        "The effective default was True. auto solves the primal problem when there are at least as many samples as "
        "features. Only the squared hinge loss, the default, has a primal form. The hinge loss and crammer_singer are not "
        "affected. The text does not say how far the coefficients differ.",
        "The default is True and will change to auto in 1.5.",
        "The default is auto, which chooses by the shape of the data and the other options.",
        old="dual left out solves the dual problem.",
        new="dual left out solves the primal problem for the squared hinge loss when there are at least as many samples as "
            "features.",
        action="Set dual=True to keep the old solver.",
        conditions=(when("dual", "absent"), when("loss", "absent"), when("multi_class", "absent")),
        alternatives=((when("dual", "absent"), when("loss", "absent"), when("multi_class", "equals", "ovr")),
                      (when("dual", "absent"), when("loss", "equals", "squared_hinge"), when("multi_class", "absent")),
                      (when("dual", "absent"), when("loss", "equals", "squared_hinge"),
                       when("multi_class", "equals", "ovr"))))
default("svm.LinearSVR", "dual", "changes_results",
        "The effective default was True. auto solves the primal problem when there are at least as many samples as "
        "features. The default loss epsilon_insensitive has no primal form, so only squared_epsilon_insensitive is "
        "affected. The text does not say how far the coefficients differ.",
        "The default is True and will change to auto in 1.5.",
        "The default is auto, which chooses by the shape of the data and the other options.",
        old="dual left out solves the dual problem.",
        new="dual left out solves the primal problem for squared_epsilon_insensitive when there are at least as many "
            "samples as features.",
        action="Set dual=True to keep the old solver.",
        conditions=(when("dual", "absent"), when("loss", "equals", "squared_epsilon_insensitive")))


# --- Changed kinds and positions ----------------------------------------------------

for symbol, version, end in SCORE_DISPLAYS:
    add("kind_changed", symbol, "y_pred", status="warns", conditions=[when("y_pred", "keyword")],
        reason="By name, y_pred still works with a FutureWarning. By position, the second value now belongs to y_score, "
               "which has the same meaning, so a positional call gives no warning and does not change.",
        evidence=[documented(OLD, "y_pred", "A required array of scores, the second parameter."),
                  documented(NEW, "y_pred", f"Deprecated since {version}. Removal is in {end}."),
                  documented(NEW, "y_score", "The new name of y_pred, in the second position.")],
        old_behaviour="y_pred passes the scores by name or as the second value.",
        new_behaviour="y_pred by name raises a FutureWarning. The second value is taken as y_score.",
        action="Pass the scores by position, which works in both versions, or as y_score in 1.8.0.",
        replacement=added_id(symbol, "y_score"))
for symbol in ("multioutput.ClassifierChain", "multioutput.RegressorChain"):
    add("kind_changed", symbol, "base_estimator", status="warns", conditions=[when("base_estimator", "keyword")],
        reason="By name, base_estimator still works with a FutureWarning. By position, the first value now belongs to "
               "estimator, which has the same meaning, so a positional call gives no warning and does not change.",
        evidence=[documented(OLD, "base_estimator", "The wrapped estimator, the first parameter."),
                  documented(NEW, "base_estimator", "Deprecated since 1.7. Removal is in 1.9."),
                  documented(NEW, "estimator", "The wrapped estimator, now in the first position.")],
        old_behaviour="base_estimator passes the estimator by name or as the first value.",
        new_behaviour="base_estimator by name raises a FutureWarning. The first value is taken as estimator.",
        action="Pass the estimator by position, which works in both versions, or as estimator in 1.8.0.",
        replacement=added_id(symbol, "estimator"))
for name in ("array_namespace", "device"):
    add("kind_changed", "utils.estimator_checks.check_array_api_input", name, status="no_effect",
        reason=f"A keyword call with {name} works as before. A positional call failed in 1.3.2 and is accepted now.",
        evidence=[signature(OLD, f"{name} is keyword only."), signature(NEW, f"{name} also has a position.")])
for name, was, now, effect in (
    ("hidden_layer_sizes", "first", "second",
     "The first positional value is now taken as loss. A layer size is not an accepted loss, so fit refuses it."),
    ("activation", "second", "third",
     "The second positional value is now taken as hidden_layer_sizes. An activation name is not an accepted size, so "
     "fit refuses it."),
):
    add("position_changed", "neural_network.MLPRegressor", name, status="breaks", conditions=[when(name, "positional")],
        reason=f"loss was inserted before it, so {name} moved from the {was} to the {now} position. A keyword call "
               "is not affected.",
        evidence=[signature(OLD, f"{name} is the {was} parameter."), signature(NEW, f"{name} is the {now} parameter."),
                  documented(NEW, "loss", "Added in 1.7. Accepts squared_error and poisson.")],
        old_behaviour=f"The {was} positional value sets {name}.", new_behaviour=effect,
        action=f"Pass {name} by name.")


# --- Added parameters ---------------------------------------------------------------

def added(symbols: str, name: str, summary: str, reason: str, status: str = "adds", evidence: tuple = (),
          **more: Any):
    for symbol in symbols.split():
        add("parameter_added", symbol, name, status=status, reason=reason,
            evidence=[documented(NEW, name, summary), *evidence], **more)


added("compose.ColumnTransformer compose.make_column_transformer", "force_int_remainder_cols",
      "Has no effect. Deprecated since 1.7 and removed in 1.9.",
      "No 1.3.2 call uses it. It has no effect in 1.8.0 and is already deprecated, so it should not be adopted.")
FETCHERS = ("datasets.fetch_20newsgroups datasets.fetch_20newsgroups_vectorized datasets.fetch_california_housing "
            "datasets.fetch_covtype datasets.fetch_kddcup99 datasets.fetch_lfw_pairs datasets.fetch_lfw_people "
            "datasets.fetch_olivetti_faces datasets.fetch_rcv1 datasets.fetch_species_distributions")
added(FETCHERS, "n_retries", "Number of retries after HTTP errors. The default is 3.",
      "The loaded data is the same. By default a failed download is now repeated up to 3 times before the error is "
      "raised, which the 1.3.2 docstring does not describe.")
added(FETCHERS, "delay", "Seconds between retries. The default is 1.0.",
      "It only sets the pause between the new retries, so a successful download is not affected.")
added("datasets.make_classification", "return_X_y", "True returns the pair X and y. Added in 1.7.",
      "The default True keeps the pair that 1.3.2 returns. False returns a Bunch.")
added("datasets.make_sparse_spd_matrix", "n_dim", "Renamed from dim in 1.4.",
      "New name of dim with the same position and default. The removed candidate for dim covers the break.")
added("datasets.make_sparse_spd_matrix", "sparse_format", "None returns a dense array. Added in 1.4.",
      "The default None keeps the dense array.")
added("discriminant_analysis.QuadraticDiscriminantAnalysis", "solver", "svd is the default. eigen allows shrinkage.",
      "The 1.3.2 source already uses a singular value decomposition, which is the new default svd.")
added("discriminant_analysis.QuadraticDiscriminantAnalysis", "shrinkage", "None means no shrinkage.",
      "The default None applies no shrinkage, and 1.3.2 has no such option.")
added("discriminant_analysis.QuadraticDiscriminantAnalysis", "covariance_estimator",
      "None leaves the estimate to the shrinkage parameter.",
      "The default None keeps the empirical covariance, because shrinkage is None by default as well.")
added("ensemble.ExtraTreesClassifier ensemble.ExtraTreesRegressor ensemble.RandomForestClassifier "
      "ensemble.RandomForestRegressor tree.DecisionTreeClassifier tree.DecisionTreeRegressor "
      "tree.ExtraTreeClassifier tree.ExtraTreeRegressor", "monotonic_cst",
      "None applies no constraint. Added in 1.4.", "The default None applies no constraint, as in 1.3.2.")
add("parameter_added", "tree.BaseDecisionTree", "monotonic_cst", status="adds",
    reason="The abstract base class does not document its parameters. The default is None, which the docstring of "
           "DecisionTreeClassifier describes as no constraint.",
    evidence=[signature(NEW, "monotonic_cst is a keyword with default None."),
              documented(NEW, "monotonic_cst", "None applies no constraint.", "tree.DecisionTreeClassifier")])
added("ensemble.HistGradientBoostingClassifier ensemble.HistGradientBoostingRegressor", "max_features",
      "Share of features chosen at each split. The default is 1.0. Added in 1.4.",
      "The default share 1.0 considers every feature at each split, so nothing is left out by chance.")
added("feature_selection.mutual_info_classif feature_selection.mutual_info_regression", "n_jobs",
      "None means one job outside a joblib context. Added in 1.5.", "The default None runs one job and only affects speed.")
added("inspection.DecisionBoundaryDisplay", "multiclass_colors", "Colours for plots of all classes. Added in 1.7.",
      "It is ignored for binary problems and for single values per point. The text does not compare the default "
      "colours with 1.3.2, which did not plot all classes.")
added("inspection.DecisionBoundaryDisplay.from_estimator", "multiclass_colors",
      "Colours for multiclass plots of all classes. Added in 1.7.",
      "It is ignored in all other cases. Separately, the 1.8.0 docstring says that response_method auto no longer "
      "defaults to predict for multiclass problems since 1.6, which changes such plots.")
added("inspection.DecisionBoundaryDisplay.from_estimator", "class_of_interest",
      "None takes the second class for binary problems and all classes otherwise. Added in 1.4.",
      "The default keeps the positive class for binary problems. For multiclass problems, 1.3.2 refused the response "
      "methods that this option is about.")
added("inspection.PartialDependenceDisplay.from_estimator inspection.partial_dependence", "custom_values",
      "Own grid values for chosen features. Added in 1.7.",
      "The grid is overridden only for features that are listed. The default is None, so the grid stays as it was.")
added("linear_model.LinearRegression", "tol", "Tolerance of the solver for sparse data. The default is 1e-6. Added in 1.7.",
      "It has no effect on dense data. For sparse data 1.3.2 used the default of scipy, which is also 1e-6 in the "
      "installed scipy 1.11.4. The docstring does not state this for other scipy versions.")
added("linear_model.LogisticRegressionCV", "use_legacy_attributes",
      "The default is True and will change to False in 1.10. It sets the shape of fitted attributes.",
      "The fitted attributes keep their old form, but the 1.8.0 source raises a FutureWarning in fit when the new "
      "parameter is left out, and a 1.3.2 call always leaves it out.", status="warns",
      evidence=(signature(NEW, "The default is the marker value warn."),),
      old_behaviour="fit gives no message about the form of the fitted attributes.",
      new_behaviour="fit raises a FutureWarning that the form of the fitted attributes will change in 1.10.",
      action="Set use_legacy_attributes once only 1.8.0 has to be supported.",
      conditions=(when("use_legacy_attributes", "absent"),))
for symbol in ("linear_model.RidgeCV", "linear_model.RidgeClassifierCV"):
    added(symbol, "store_cv_results", "Renamed from store_cv_values in 1.5.",
          "New name of store_cv_values with the same default. The removed candidate covers the break.")
added("manifold.MDS", "init", "The default is random and will change to classical_mds in 1.10. Added in 1.8.",
      "The start stays random, but the 1.8.0 source raises a FutureWarning in fit when the new parameter is left out, "
      "and a 1.3.2 call always leaves it out.", status="warns",
      evidence=(signature(NEW, "The default is the marker value warn."),),
      old_behaviour="fit starts from random positions without a message.",
      new_behaviour="fit still starts from random positions, but raises a FutureWarning about the future default.",
      action='Set init="random" once only 1.8.0 has to be supported.', conditions=(when("init", "absent"),))
added("manifold.MDS", "metric_mds", "Renamed from metric in 1.8. The default is True.",
      "New name of the switch metric. The default True keeps metric MDS.")
added("manifold.MDS", "metric_params", "Extra arguments for the distance. The default is None. Added in 1.8.",
      "The default None passes no extra argument.")
added("manifold.TSNE", "max_iter", "Renamed from n_iter in 1.5.",
      "New name of n_iter with the same default 1000. The removed candidate covers the break.")
for name in ("from_estimator", "from_predictions"):
    symbol = f"metrics.DetCurveDisplay.{name}"
    add("parameter_added", symbol, "drop_intermediate", status="changes_results",
        reason="The default True drops thresholds. 1.3.2 has no such option, and its source stores every point that "
               "det_curve returns. The drawn curve keeps its shape, but the arrays of the display can be shorter.",
        conditions=[when("drop_intermediate", "absent")],
        evidence=[signature(OLD, "There is no parameter drop_intermediate."),
                  documented(NEW, "drop_intermediate", "True by default. Drops points with an unchanged rate.")],
        old_behaviour="The display holds every point of the curve.",
        new_behaviour="The display leaves out points between which the true positives do not change.",
        action="Set drop_intermediate=False if the stored arrays are used and only 1.8.0 has to be supported.")
for symbol, version, _ in SCORE_DISPLAYS:
    added(symbol, "y_score", f"New name of y_pred since {version}.",
          "It takes the second position and the meaning of y_pred. The kind_changed candidate covers the old name.")
added("metrics.PrecisionRecallDisplay", "name", "Replaces estimator_name since 1.8.",
      "New name of estimator_name with the same default None.")
added("metrics.RocCurveDisplay", "name", "Replaces estimator_name since 1.7 and also accepts a list.",
      "New name of estimator_name with the same default None.")
added("metrics.PrecisionRecallDisplay.from_estimator metrics.PrecisionRecallDisplay.from_predictions "
      "metrics.RocCurveDisplay.from_estimator metrics.RocCurveDisplay.from_predictions", "despine",
      "True removes the top and right lines of the plot. The default is False. Added in 1.6.",
      "The default False leaves the lines in the plot, as in 1.3.2.")
added("metrics.RocCurveDisplay.from_estimator metrics.RocCurveDisplay.from_predictions", "curve_kwargs",
      "Keywords for the plot function. The default is None. Added in 1.7.", "The default None passes no keyword.")
added("metrics.brier_score_loss", "y_proba", "Predicted probabilities, with one or several columns.",
      "New name of y_prob in the same position. It also accepts one column per class.")
added("metrics.brier_score_loss", "labels", "Class labels for several columns. The default is None. Added in 1.7.",
      "It belongs to the new support for several classes. The default takes the labels from y_true.")
added("metrics.brier_score_loss", "scale_by_half", "auto scales to the range 0 to 1 for binary data only. Added in 1.7.",
      "auto keeps the range 0 to 1 for binary data, which is the only kind that 1.3.2 describes.")
added("metrics.check_scoring", "raise_exc", "True raises the error of a failing scorer. Added in 1.6.",
      "It only applies to several scorers, and the default True raises errors.")
added("metrics.class_likelihood_ratios", "replace_undefined_by",
      "Value for a division by zero. The default is nan. Added in 1.7.",
      "The default nan is what the 1.3.2 docstring describes for a zero division.")
added("metrics.det_curve", "drop_intermediate", "The default False keeps all thresholds. Added in 1.7.",
      "The default False keeps all thresholds, as in 1.3.2.")
added("metrics.make_scorer", "response_method", "Names the prediction method. The default is predict. Added in 1.4.",
      "The default predict is what a scorer without needs_proba and needs_threshold used in 1.3.2.")
added("metrics.pairwise.check_pairwise_arrays", "ensure_2d", "True refuses arrays that are not 2-dimensional. Added in 1.5.",
      "The default True is described as raising an error. The 1.3.2 docstring does not mention other dimensions.")
added("metrics.pairwise.check_pairwise_arrays metrics.pairwise_distances utils.as_float_array utils.check_X_y "
      "utils.check_array", "ensure_all_finite", "Renamed from force_all_finite in 1.6.",
      "New name of force_all_finite with the same default True. The removed candidate covers the break.")
added("metrics.precision_recall_curve", "y_score", "Target scores or probabilities, a required parameter.",
      "New name of probas_pred in the same position. The removed candidate covers the break.")
added("model_selection.GroupKFold", "shuffle", "False does not shuffle the groups. Added in 1.6.",
      "The default False keeps the order without shuffling.")
added("model_selection.GroupKFold", "random_state", "Only used when shuffle is True. Added in 1.6.",
      "It has no effect with the default shuffle=False.")
added("model_selection.cross_val_predict model_selection.cross_val_score model_selection.cross_validate "
      "model_selection.learning_curve model_selection.permutation_test_score model_selection.validation_curve",
      "params", "Parameters for the fit method, and for others when routed. The default is None.",
      "It takes over the role of fit_params. The default None passes nothing.")
added("multioutput.ClassifierChain", "chain_method", "predict is the default. Added in 1.5.",
      "The default predict passes class predictions along the chain. The 1.3.2 docstring names no other method.")
added("multioutput.ClassifierChain multioutput.RegressorChain", "estimator", "The estimator that builds the chain.",
      "It takes the first position and the meaning of base_estimator. The kind_changed candidate covers the old name.")
added("neighbors.NearestCentroid", "priors", "uniform is the default. Added in 1.6.",
      "With uniform priors the 1.8.0 source predicts the nearest centroid, as 1.3.2 does. One sentence of the docstring "
      "says that proportions are used by default, but the signature and the code say uniform.")
added("neural_network.MLPRegressor", "loss", "squared_error is the default. poisson was added in 1.7.",
      "The default keeps the squared error. The parameter was inserted in the first position. The two position_changed "
      "candidates cover the positional calls that this breaks.")
added("pipeline.FeatureUnion", "verbose_feature_names_out", "True prefixes names with the transformer. Added in 1.5.",
      "The default True adds the prefix, which the 1.3.2 source always adds.")
added("pipeline.make_union", "verbose_feature_names_out", "True adds prefixes from the transformer names.",
      "The default True adds the prefix, which the 1.3.2 source always adds.")
added("pipeline.Pipeline pipeline.make_pipeline", "transform_input",
      "Names metadata to transform. Needs metadata routing. The default is None. Added in 1.6.",
      "The default None transforms no extra input.")
added("preprocessing.KBinsDiscretizer", "quantile_method", "Percentile method for quantile. The default is linear. Added in 1.7.",
      "The bins are still computed with linear, but the 1.8.0 source raises a FutureWarning in fit when the new parameter "
      "is left out and the strategy is quantile, which is the default. uniform and kmeans do not warn.",
      status="warns", evidence=(signature(NEW, "The default is the marker value warn."),),
      old_behaviour="fit gives no message about the percentile method.",
      new_behaviour="fit with strategy quantile raises a FutureWarning that the percentile method will change in 1.9.",
      action="Set quantile_method once only 1.8.0 has to be supported.",
      conditions=(when("quantile_method", "absent"), when("strategy", "absent")),
      alternatives=((when("quantile_method", "absent"), when("strategy", "equals", "quantile")),))
added("preprocessing.MaxAbsScaler", "clip", "True limits transformed values to -1 and 1. The default is False.",
      "The default False does not limit the values.")
added("preprocessing.SplineTransformer", "handle_missing", "error refuses missing values. zeros encodes them. Added in 1.8.",
      "The default error refuses missing values. The 1.3.2 docstring does not describe support for them.")
added("semi_supervised.SelfTrainingClassifier", "estimator", "Added in 1.6 to replace base_estimator.",
      "New name of base_estimator in the same position. The removed candidate covers the break.")
added("utils.check_X_y utils.check_array", "force_writeable", "False keeps the writeability of the input. Added in 1.6.",
      "The default False does not force a writeable copy.")
added("utils.check_array", "ensure_non_negative", "True refuses negative values. The default is False. Added in 1.6.",
      "The default False does not check the sign.")
added("utils.column_or_1d", "device", "Device for array API input. The default is None. Added in 1.6.",
      "It is only about the array API. The docstring does not describe the default in words.")
added("utils.column_or_1d", "input_name", "Name used in error messages. The default is y. Added in 1.8.",
      "It only changes the text of error messages.")
added("utils.compute_class_weight", "sample_weight", "Only used for balanced class weights. The default is None.",
      "The default None passes no weights.")
added("utils.multiclass.type_of_target", "raise_unknown", "True raises an error for unknown targets. Added in 1.6.",
      "The default False still returns the word unknown.")
added("utils.resample", "sample_weight", "Weights for drawing each sample. The default is None. Added in 1.7.",
      "The default None passes no weights. The docstring does not add that sampling stays uniform.")
CHECKER = "utils.estimator_checks.check_estimator"
MARKER = "utils.estimator_checks.parametrize_with_checks"
added(CHECKER, "callback", "Called after each check. The default is None. Added in 1.6.",
      "The default None calls nothing.")
added(CHECKER, "expected_failed_checks", "Names checks that may fail. The default is None. Added in 1.6.",
      "The default None expects no failure. It takes over the role of an estimator tag of 1.3.2.")
added(CHECKER, "on_fail", "raise stops at the first failing check. Added in 1.6.",
      "The default raise stops with the error of the failing check, as in 1.3.2.")
added(CHECKER, "on_skip", "warn gives a warning for a skipped check. Added in 1.6.",
      "The default warn gives the warning that the 1.3.2 source also gives.")
added(f"{CHECKER} {MARKER}", "legacy", "True includes the legacy checks. Added in 1.6.",
      "The default True leaves no check out.")
added(MARKER, "expected_failed_checks", "Function that names checks that may fail. The default is None. Added in 1.6.",
      "The default None expects no failure. It takes over the role of an estimator tag of 1.3.2.")
added(MARKER, "xfail_strict", "None keeps the pytest default. Added in 1.8.", "The default None keeps the pytest behaviour.")
ARRAY_CHECK = "utils.estimator_checks.check_array_api_input"
add("parameter_added", ARRAY_CHECK, "check_values", status="changes_results",
    reason="1.3.2 always compares the values. With the new default False only types and shapes are compared, so the same "
           "call checks less.",
    conditions=[when("check_values", "absent")],
    evidence=[cite(OLD, "docstring", "Summary", "Checks that array API input gives the same results as numpy arrays."),
              cite(NEW, "docstring", "Summary", "Compares only types and shapes unless check_values is True.")],
    old_behaviour="The check compares the results with those for numpy arrays.",
    new_behaviour="The check compares only the types and shapes by default.",
    action="Set check_values=True, or call check_array_api_input_and_values.")
add("parameter_added", ARRAY_CHECK, "check_sample_weight", status="adds",
    reason="The default False passes no sample weights to fit.",
    evidence=[cite(NEW, "docstring", "Summary", "Sample weights are passed to fit only on request.")])
add("parameter_added", ARRAY_CHECK, "dtype_name", status="adds",
    reason="Takes the place of dtype with the same default float64. The removed candidate covers the break.",
    evidence=[signature(NEW, "dtype_name has the default float64.")])
for name, reason in (
    ("check_class_weight_balanced_linear_classifier",
     "Takes the place of Classifier and expects an object instead of a class. The removed candidate covers the break."),
    ("check_classifier_multioutput",
     "New name of estimator in the same position. The removed candidate covers the break."),
    ("check_parameters_default_constructible",
     "New name of Estimator in the same position. The removed candidate covers the break."),
):
    add("parameter_added", f"utils.estimator_checks.{name}", "estimator_orig", status="adds", reason=reason,
        evidence=[signature(NEW, "estimator_orig is the second parameter.")])


# --- Whole names --------------------------------------------------------------------

def gone(symbol: str, summary: str, reason: str, action: str, replacement: str | None = None, documented_name: bool = True):
    module = symbol.rpartition(".")[0]
    source = (cite(OLD, "docstring", "Summary", summary) if documented_name else signature(OLD, summary))
    add("name_removed", symbol, None, status="breaks", reason=reason,
        evidence=[source, cite(NEW, "signature", "Public names", f"The module no longer has {symbol.rpartition('.')[2]}.",
                               module)],
        old_behaviour=f"The name can be imported from sklearn.{module}.",
        new_behaviour="The import fails.", action=action, replacement=replacement)


for name, summary in (("Hinge", "Hinge loss for binary classification."), ("Huber", "Huber loss for regression."),
                      ("Log", "Logistic loss for binary classification."),
                      ("ModifiedHuber", "Modified Huber loss for binary classification."),
                      ("SquaredLoss", "Squared loss for regression.")):
    gone(f"linear_model.{name}", summary,
         "The compiled loss class is no longer exported. No docstring names a replacement.",
         "Remove the import. The estimators choose a loss with their loss parameter.")
PRIVATE = "The 1.8.0 source keeps the helper only in a private module. No public replacement is documented."
for name, summary in (("axis0_safe_slice", "Slices rows with a mask that may be empty."),
                      ("check_matplotlib_support", "Raises an ImportError when matplotlib is missing."),
                      ("check_pandas_support", "Raises an ImportError when pandas is missing."),
                      ("get_chunk_n_rows", "Computes how many rows fit in the working memory."),
                      ("indices_to_mask", "Converts indices to a boolean mask."),
                      ("is_scalar_nan", "Tests if a value is NaN.")):
    gone(f"utils.{name}", summary, PRIVATE, "Copy the small helper into the project or use an own check.")
gone("utils.tosequence", "Turns an iterable into a sequence.", "The 1.8.0 source no longer has the helper.",
     "Use list or an own helper.")
gone("utils.parallel_backend", "Changes the joblib backend in a with block. joblib.parallel_config is advised.",
     "The re-export of the joblib class was removed. The class itself belongs to joblib.",
     "Import parallel_backend or parallel_config from joblib.")
gone("utils.register_parallel_backend", "Registers a joblib backend.",
     "The re-export of the joblib function was removed. The function itself belongs to joblib.",
     "Import register_parallel_backend from joblib.")
gone("utils.extmath.log_logistic", "Computes the logarithm of the logistic function.",
     "The 1.8.0 source no longer has the function, and its docstring names no replacement.",
     "Compute the value with numpy, for example as minus logaddexp of 0 and minus x.")
gone("utils.fixes.delayed", "Accepts the function to delay.",
     "The deprecation text in the 1.3.2 source says that delayed moved to sklearn.utils.parallel and that this path ends "
     "in 1.5.", "Import delayed from sklearn.utils.parallel.", "sklearn.utils.parallel.delayed", documented_name=False)
for name, summary in (("threadpool_info", "Lists the loaded thread pool libraries."),
                      ("threadpool_limits", "Limits the number of threads.")):
    gone(f"utils.fixes.{name}", summary,
         "The compatibility wrapper was removed. The 1.8.0 source imports the function from threadpoolctl.",
         f"Import {name} from threadpoolctl.")
gone("utils.estimator_checks.check_estimator_get_tags_default_keys", "Takes a name and an estimator object.",
     "The check read the old tags of _get_tags, which 1.8.0 replaced by __sklearn_tags__.",
     "Remove the call. check_valid_tag_types checks the new tags.", documented_name=False)
gone("utils.estimator_checks.check_estimator_sparse_data", "Takes a name and an estimator object.",
     "The 1.8.0 source has one check for sparse matrices and one for sparse arrays.",
     "Call check_estimator_sparse_matrix and check_estimator_sparse_array.",
     "name_added:sklearn.utils.estimator_checks.check_estimator_sparse_matrix", documented_name=False)
gone("utils.estimator_checks.check_sample_weights_invariance", "Takes a name, an estimator object and a kind.",
     "The 1.8.0 source tests the equivalence of weights and repeated samples for dense and for sparse data.",
     "Call check_sample_weight_equivalence_on_dense_data and the version for sparse data.",
     "name_added:sklearn.utils.estimator_checks.check_sample_weight_equivalence_on_dense_data", documented_name=False)

for name, loss in (("PassiveAggressiveClassifier", "SGDClassifier"), ("PassiveAggressiveRegressor", "SGDRegressor")):
    add("name_deprecated", f"linear_model.{name}", None, status="warns",
        reason=f"The class still works. Creating it raises a FutureWarning, and {loss} is named as the replacement.",
        evidence=[cite(NEW, "docstring", "Summary",
                       f"Deprecated since 1.8, removed in 1.10. {loss} with learning_rate pa1 or pa2 is suggested."),
                  cite(NEW, "signature", "Deprecation", "The class carries the deprecation wrapper of the library.")],
        old_behaviour="The class can be used without a message.", new_behaviour="Creating the class raises a FutureWarning.",
        action=f"Move to {loss} with penalty=None, learning_rate pa1 or pa2, and eta0 for the old C, once only 1.8.0 has "
               "to be supported.", replacement=f"sklearn.linear_model.{loss}")
add("name_deprecated", "metrics.cluster.entropy", None, status="warns",
    reason="The deprecation text in the 1.8.0 source says that the function is removed in 1.10. It names no replacement.",
    evidence=[cite(NEW, "signature", "Deprecation", "The function carries the deprecation wrapper of the library.")],
    old_behaviour="The function can be called without a message.", new_behaviour="Calling it raises a FutureWarning.",
    action="Compute the entropy of the label counts in the project or with scipy.")
add("name_deprecated", "utils.extmath.stable_cumsum", None, status="warns",
    reason="The function still works. Calling it raises a FutureWarning.",
    evidence=[cite(NEW, "docstring", "Summary", "Deprecated since 1.8, removed in 1.10. A numpy function is suggested."),
              cite(NEW, "signature", "Deprecation", "The function carries the deprecation wrapper of the library.")],
    old_behaviour="The function can be called without a message.", new_behaviour="Calling it raises a FutureWarning.",
    action="Use a cumulative sum of numpy with the wanted data type.")
add("alias_added", "utils.extmath.safe_sqr", None, status="adds",
    reason="The same function is also available as sklearn.utils.safe_sqr, which exists in both versions.",
    evidence=[cite(NEW, "docstring", "Summary", "Squares arrays and sparse matrices element by element.")])

ADDED_NAMES = {
    "base.is_clusterer": "Tells if an estimator is a clusterer. Added in 1.6.",
    "datasets.fetch_file": "Downloads a file unless it is already present. Added in 1.6.",
    "discriminant_analysis.DiscriminantAnalysisPredictionMixin":
        "Shared prediction methods of two classifiers.",
    "exceptions.EstimatorCheckFailedWarning": "Warning for a failed estimator check.",
    "frozen.FrozenEstimator": "Wraps a fitted estimator so that fit does not change it.",
    "manifold.ClassicalMDS": "Classical multidimensional scaling by eigendecomposition.",
    "metrics.RocCurveDisplay.from_cv_results": "Draws ROC curves from cross-validation results. Added in 1.7.",
    "metrics.confusion_matrix_at_thresholds": "Counts the confusion matrix for each threshold. Added in 1.8.",
    "metrics.d2_brier_score": "Share of the Brier score that is explained.",
    "metrics.d2_log_loss_score": "Share of the log loss that is explained.",
    "metrics.root_mean_squared_error": "Root of the mean squared error. Added in 1.4.",
    "metrics.root_mean_squared_log_error": "Root of the mean squared logarithmic error. Added in 1.4.",
    "model_selection.FixedThresholdClassifier": "Sets the decision threshold of a binary classifier by hand.",
    "model_selection.TunedThresholdClassifierCV": "Tunes the decision threshold with cross-validation.",
    "utils.ClassifierTags": "Tags for a classifier.", "utils.InputTags": "Tags for the input data.",
    "utils.RegressorTags": "Tags for a regressor.", "utils.Tags": "Tags for an estimator.",
    "utils.TargetTags": "Tags for the target data.", "utils.TransformerTags": "Tags for a transformer.",
    "utils.get_tags": "Returns the tags of an estimator. Added in 1.6.",
    "utils.sparsefuncs.sparse_matmul_to_dense": "Multiplies sparse matrices into a dense array.",
    "utils.sparsefuncs_fast.csr_matmul_csr_to_dense": "Multiplies two CSR matrices into a dense array.",
    "utils.validation.validate_data": "Validates input and records feature names and counts. Added in 1.6.",
    "utils.estimator_checks.check_classifier_not_supporting_multiclass":
        "Checks that a binary classifier refuses more classes.",
    "utils.estimator_checks.check_do_not_raise_errors_in_init_or_set_params":
        "Checks that creating or configuring raises no error.",
    "utils.estimator_checks.check_estimator_cloneable": "Checks that the estimator can be cloned.",
    "utils.estimator_checks.check_estimator_repr": "Checks that the estimator has a working text form.",
    "utils.estimator_checks.check_estimator_sparse_tag": "Checks the tag for sparse input.",
    "utils.estimator_checks.check_inplace_ensure_writeable": "Checks work in place on read-only input.",
    "utils.estimator_checks.check_mixin_order": "Checks the order of the inherited mixins.",
    "utils.estimator_checks.check_positive_only_tag_during_fit": "Checks the tag for positive input.",
    "utils.estimator_checks.check_readonly_memmap_input": "Checks read-only memory-mapped input.",
    "utils.estimator_checks.check_valid_tag_types": "Checks the types of the tags.",
    "utils.estimator_checks.estimator_checks_generator": "Yields all checks for an estimator.",
}
for name, summary in ADDED_NAMES.items():
    add("name_added", name, None, status="adds", reason="The name exists only in 1.8.0, so no 1.3.2 call can use it.",
        evidence=[cite(NEW, "docstring", "Summary", summary)])
# These helpers have no docstring. The purpose was read in the 1.8.0 source.
UNDOCUMENTED_NAMES = {
    "utils.estimator_checks.check_array_api_input_and_values": "It runs check_array_api_input with check_values=True.",
    "utils.estimator_checks.check_estimator_sparse_array": "It checks support for sparse arrays.",
    "utils.estimator_checks.check_estimator_sparse_matrix": "It checks support for sparse matrices.",
    "utils.estimator_checks.check_estimator_tags_renamed": "It refuses estimators that only define the old tag methods.",
    "utils.estimator_checks.check_f_contiguous_array_estimator": "It fits column-ordered input.",
    "utils.estimator_checks.check_global_set_output_transform_polars": "It checks polars output set for the whole process.",
    "utils.estimator_checks.check_set_output_transform_polars": "It checks polars output set on the transformer.",
    "utils.estimator_checks.check_sample_weight_equivalence_on_dense_data":
        "It compares weights with repeated samples on dense data.",
    "utils.estimator_checks.check_sample_weight_equivalence_on_sparse_data":
        "It compares weights with repeated samples on sparse data.",
    "utils.fixes.pd_fillna": "It fills missing values in the same way for several pandas versions.",
    "utils.fixes.tarfile_extractall": "It unpacks an archive with the safer filter where Python has it.",
}
for name, purpose in UNDOCUMENTED_NAMES.items():
    add("name_added", name, None, status="adds",
        reason=f"The name exists only in 1.8.0, so no 1.3.2 call can use it. It has no docstring. {purpose}",
        evidence=[signature(NEW, "The function is public in 1.8.0.")])
