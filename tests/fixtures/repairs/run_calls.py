"""Run prewritten scikit-learn calls in one environment and print their results as JSON.

The input is a list of [function, settings, data] with names and plain values only. Nothing from it is evaluated as
code. A function or data name that is not in the tables below is refused.
"""

import json
import sys
import warnings

import numpy as np
from sklearn import cluster, covariance, datasets, ensemble, linear_model, manifold, metrics, preprocessing, svm

BUNDLED = {"iris": datasets.load_iris, "wine": datasets.load_wine, "digits": datasets.load_digits}


def later_table(name):
    """Data that was added after the rules were finished: real tables, copied rows, outliers and more columns than rows."""
    generator = np.random.RandomState({"iris": 11, "wine": 12, "digits": 13, "copies": 14, "outliers": 15, "wide": 16,
                                       "repeats": 17, "few": 18}[name])
    if name in BUNDLED:
        rows, groups = BUNDLED[name](return_X_y=True)
        chosen = generator.permutation(len(rows))[:150]
        rows, groups = rows[chosen].astype(float), groups[chosen]
        if name == "wine":
            rows = (rows - rows.mean(axis=0)) / rows.std(axis=0)
    elif name == "copies":
        rows = generator.randint(3, size=(6, 4)).astype(float)[generator.randint(6, size=90)]
        groups = generator.randint(3, size=90)
    elif name == "repeats":  # every row occurs several times, but there are more different rows than groups
        rows, groups = generator.normal(size=(30, 4)).repeat(4, axis=0), generator.randint(3, size=120)
    elif name == "few":
        rows, groups = generator.normal(size=(9, 3))[generator.randint(9, size=100)], generator.randint(3, size=100)
    elif name == "outliers":
        rows, groups = generator.standard_t(1.5, size=(140, 4)), generator.randint(3, size=140)
    else:
        rows, groups = generator.normal(size=(40, 70)), generator.randint(3, size=40)
    slopes = np.linspace(-1.0, 1.0, rows.shape[1])
    return rows, groups, rows @ slopes + 0.3 * generator.normal(size=len(rows))


def table(name):
    if name not in ("near", "far", "flat", "counts"):
        return later_table(name)
    generator = np.random.RandomState({"near": 1, "far": 2, "counts": 3, "flat": 4}[name])
    centres = generator.normal(scale=4.0 if name == "far" else 1.0, size=(4, 5))
    groups = generator.randint(4, size=160)
    rows = centres[groups] + generator.normal(size=(160, 5))
    if name == "flat":
        rows = generator.uniform(size=(160, 5)) * np.array([1.0, 10.0, 0.1, 1.0, 5.0])
    if name == "counts":
        rows = np.round(np.abs(rows) * 3)
    return rows, groups, rows @ np.array([1.0, -2.0, 0.5, 0.0, 1.5]) + generator.normal(size=160)


def other_rows(rows):
    """Rows between two rows of the table, in another order."""
    return (0.7 * rows + 0.3 * np.roll(rows, 1, axis=0))[::-1]


def fitted(model, rows, wanted=None):
    model.fit(rows) if wanted is None else model.fit(rows, wanted)
    return model


def estimate(module, name, target):
    def run(settings, data):
        rows, groups, signal = table(data)
        wanted = {"none": None, "class": groups, "two": groups % 2, "number": signal}[target]
        model = fitted(getattr(module, name)(**settings), rows, wanted)
        found = {}
        for part in ("cluster_centers_", "labels_", "children_", "inertia_", "coef_", "intercept_", "offset_",
                     "estimator_errors_", "estimator_weights_", "distances_", "n_iter_", "embedding_", "stress_",
                     "covariance_", "location_", "support_"):
            if hasattr(model, part):
                found[part] = np.asarray(getattr(model, part))
        for method in ("predict", "predict_proba", "decision_function", "transform"):
            if hasattr(model, method):
                found[method] = np.asarray(getattr(model, method)(rows))
        if hasattr(model, "cluster_centers_"):
            # Rows that the fit did not have, and the value that a search over settings would use.
            others = other_rows(rows)
            found |= {"predict_others": model.predict(others), "transform_others": model.transform(others),
                      "score": model.score(rows), "score_others": model.score(others)}
        return found
    return run


def groups_of(settings, data):
    settings = dict(settings)
    centres, labels, inertia, rounds = cluster.k_means(
        table(data)[0], settings.pop("n_clusters"), return_n_iter=True, **settings)
    return {"centres": centres, "labels": labels, "inertia": inertia, "rounds": rounds}


def encode(settings, data):
    later = data not in ("near", "far", "flat", "counts")
    rows = np.round(np.abs(table(data)[0]))[:, -3:] if later else table("counts")[0][:, :3]
    made = preprocessing.OneHotEncoder(**settings).fit(rows[:len(rows) * 3 // 4])
    try:
        found = made.transform(rows)
    except ValueError:
        return {"refused": 1}
    return {"sparse": not isinstance(found, np.ndarray), "values": found if isinstance(found, np.ndarray)
            else found.toarray(), "names": len(made.get_feature_names_out())}


def error(name):
    def run(settings, data):
        rows = np.abs(table(data)[0])
        wanted, found = (rows[:, :2], rows[:, 2:4]) if data in ("near", "counts", "iris", "outliers") else (rows[:, 0], rows[:, 1])
        return {"error": getattr(metrics, name)(wanted, found, **settings)}
    return run


CALLS = {
    **{f"sklearn.cluster.{name}": estimate(cluster, name, "none")
       for name in ("KMeans", "MiniBatchKMeans", "AgglomerativeClustering", "FeatureAgglomeration")},
    "sklearn.cluster.k_means": groups_of,
    "sklearn.ensemble.AdaBoostClassifier": estimate(ensemble, "AdaBoostClassifier", "class"),
    "sklearn.linear_model.SGDClassifier": estimate(linear_model, "SGDClassifier", "class"),
    "sklearn.linear_model.SGDRegressor": estimate(linear_model, "SGDRegressor", "number"),
    "sklearn.linear_model.SGDOneClassSVM": estimate(linear_model, "SGDOneClassSVM", "none"),
    "sklearn.svm.LinearSVC": estimate(svm, "LinearSVC", "two"),
    "sklearn.svm.LinearSVR": estimate(svm, "LinearSVR", "number"),
    "sklearn.preprocessing.OneHotEncoder": encode,
    "sklearn.manifold.MDS": estimate(manifold, "MDS", "none"),
    "sklearn.covariance.MinCovDet": estimate(covariance, "MinCovDet", "none"),
    "sklearn.covariance.EllipticEnvelope": estimate(covariance, "EllipticEnvelope", "none"),
    **{f"sklearn.metrics.{name}": error(name)
       for name in ("mean_squared_error", "root_mean_squared_error", "mean_squared_log_error",
                    "root_mean_squared_log_error") if hasattr(metrics, name)},
}


def plain(value):
    return np.asarray(value, dtype=float).ravel().tolist()


def main():
    answers = []
    for name, settings, data in json.load(sys.stdin):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            try:
                answer = {part: plain(value) for part, value in CALLS[name](settings, data).items()}
            except (TypeError, ValueError, AttributeError) as problem:
                answer = {"failed " + type(problem).__name__: [1.0]}
        answers.append(answer | {"warned " + item.category.__name__: [1.0] for item in seen})
    # Progress messages of verbose calls come first on the same stream.
    sys.stdout.write("\nRESULT" + json.dumps(answers) + "\n")


if __name__ == "__main__":
    main()
