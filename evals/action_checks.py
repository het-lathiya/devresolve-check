"""Apply only supported typed actions to prewritten development fixtures."""

import json
import math

import numpy as np
import sklearn
from scipy.sparse import issparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import mean_squared_error, root_mean_squared_error
from sklearn.preprocessing import OneHotEncoder

from devresolve_server.investigation import InvestigationService
from devresolve_server.investigation_schemas import Explain, InvestigationInput, RenameArg, ReplaceFunction


def preserve_rmse(action) -> bool:
    truth, predicted = [0, 0], [0, 4]
    if isinstance(action, ReplaceFunction) and action.drop == ["squared"]:
        value = root_mean_squared_error(truth, predicted)
    elif isinstance(action, Explain) and action.symbol == "mean_squared_error":
        value = mean_squared_error(truth, predicted)
    else:
        return False
    return math.isclose(value, math.sqrt(8))


def dense_categories(action) -> bool:
    if not isinstance(action, RenameArg) or action.symbol != "OneHotEncoder":
        return False
    result = OneHotEncoder(sparse_output=action.value).fit_transform([["red"], ["blue"], ["red"]])
    return not issparse(result) and isinstance(result, np.ndarray) and np.array_equal(result, [[0, 1], [1, 0], [0, 1]])


def cluster_membership(action) -> bool:
    if not isinstance(action, RenameArg) or action.symbol != "AgglomerativeClustering":
        return False
    model = AgglomerativeClustering(n_clusters=2, metric=action.value, linkage=action.linkage)
    labels = model.fit_predict([[0, 0], [1, 0], [0.6, 0.6]])
    expected = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)
    return model.linkage == "average" and model.metric == "manhattan" and np.array_equal(labels[:, None] == labels[None, :], expected)


CHECKS = {
    "preserve_rmse": preserve_rmse,
    "dense_categories": dense_categories,
    "cluster_membership": cluster_membership,
}


def check_action(check_id: str, response) -> bool:
    return (response.status == "answer" and response.target == "1.8.0" and
            bool(CHECKS[check_id](response.action)))


def run_checks() -> dict:
    if sklearn.__version__ != "1.8.0":
        raise RuntimeError("Use scikit-learn 1.8.0 for the executable action fixtures.")
    service = InvestigationService()
    reports = {
        "preserve_rmse": "mean_squared_error(squared=False) after upgrade",
        "dense_categories": "OneHotEncoder(sparse=False) requires dense output",
        "cluster_membership": "AgglomerativeClustering(affinity='manhattan', linkage='average')",
    }
    negative = {
        "preserve_rmse": Explain(symbol="mean_squared_error", drop=["squared"]),
        "dense_categories": RenameArg(symbol="OneHotEncoder", old="sparse", new="sparse_output", value=True),
        "cluster_membership": RenameArg(symbol="AgglomerativeClustering", old="affinity", new="metric",
                                       value="euclidean", linkage="average"),
    }
    return {
        "scikit_learn": sklearn.__version__,
        "application_actions": {name: check_action(name, service.investigate(InvestigationInput(report=report, target="1.8.0")))
                                for name, report in reports.items()},
        "negative_controls_rejected": {name: not CHECKS[name](action) for name, action in negative.items()},
    }


if __name__ == "__main__":
    results = run_checks()
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if all(results["application_actions"].values()) and all(results["negative_controls_rejected"].values()) else 1)
