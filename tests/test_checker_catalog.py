"""The checker with the product catalog.

Entries are named by their conditions. Ids and counts can change while the catalog grows.
"""

import json
from pathlib import Path
import unittest

from devresolve.catalog.build import merge
from devresolve.catalog.loader import load_catalog
from tests.test_scanner_catalog import CatalogScanCase

CANDIDATES = Path(__file__).resolve().parents[1] / "data" / "catalog" / "candidates.json"


def example(entry, path: str) -> str:
    """A call through one public path that meets every condition of an entry."""
    owner, name = path.rsplit(".", 1)
    method = ""
    if owner.rsplit(".", 1)[1][:1].isupper():
        (owner, name), method = owner.rsplit(".", 1), f".{name}"
    arguments = []
    for item in entry.conditions:
        if item.state == "positional":
            arguments = ["x"] * (entry.position + 1) + arguments
        elif item.state != "absent":
            arguments.append(f"{item.parameter}={item.value!r}" if item.state == "equals" else f"{item.parameter}=x")
    return f"from {owner} import {name}\n{name}{method}({', '.join(arguments)})\n"


class ProductCatalogTests(CatalogScanCase):
    @classmethod
    def setUpClass(cls):
        cls.verified = load_catalog()
        cls.full = merge(list(cls.verified.entries), json.loads(CANDIDATES.read_text(encoding="utf-8"))["candidates"])

    def outcome(self, code: str, catalog=None):
        """Conditions of the findings, and of the undecided items by reason."""
        catalog = catalog or self.verified
        conditions = {entry.id: " and ".join(item.text for item in entry.conditions) or "any call"
                      for entry in catalog.entries}
        result = self.result(code, catalog)
        return ([item.condition for item in result.findings],
                [(item.reason, tuple(conditions[name] for name in item.entry_ids)) for item in result.not_analysed])

    def result(self, code: str, catalog=None):
        self.write(code + "\n")
        result = self.check(catalog or self.verified)
        places = [(item.path, item.line, item.column, item.entry_id) for item in result.findings]
        self.assertEqual(len(set(places)), len(places))
        return result

    def test_no_entry_names_a_collecting_parameter(self):
        """Nobody writes f(kwargs=x) for a function that collects its keywords in **kwargs."""
        listed = json.loads(CANDIDATES.read_text(encoding="utf-8"))["candidates"]
        collecting = {(item["symbol"], item["parameter"]) for item in listed
                      if (item["prior"] or {}).get("kind") in ("var_keyword", "var_positional")}
        self.assertTrue(collecting)
        used = {(entry.symbol, item.parameter) for entry in self.full.entries for item in entry.conditions}
        used |= {(entry.symbol, entry.parameter) for entry in self.full.entries}
        self.assertEqual(used & collecting, set())

    def test_every_entry_is_reachable_through_every_path(self):
        for catalog in (self.verified, self.full):
            for entry in catalog.entries:
                for path in (entry.symbol, *entry.aliases):
                    with self.subTest(entry=entry.id, path=path):
                        result = self.result(example(entry, path), catalog)
                        self.assertEqual(entry.id in {item.entry_id for item in result.findings},
                                         entry.disposition == "finding")
                        self.assertEqual(any(entry.id in item.entry_ids for item in result.not_analysed),
                                         entry.disposition == "review")

    def test_kmeans(self):
        prefix = "from sklearn.cluster import KMeans\n"
        for call in ("KMeans()", "KMeans(3)", "KMeans(3, random_state=0)"):
            with self.subTest(call=call):
                self.assertEqual(self.outcome(prefix + call), (["n_init is not set and init is not set"], []))
        self.assertEqual(self.outcome(prefix + "KMeans(n_clusters=3, init='k-means++')"),
                         (["n_init is not set and init is 'k-means++'"], []))
        for call in ("KMeans(init='random')", "KMeans(n_init=10)", "KMeans(n_init='auto', init=value)", "KMeans(3, n_init=x)"):
            with self.subTest(call=call):
                self.assertEqual(self.outcome(prefix + call), ([], []))
        self.assertEqual(self.outcome(prefix + "KMeans(init=value)"),
                         ([], [("dynamic_value", ("n_init is not set and init is 'k-means++'",))]))

    def test_removed_parameters(self):
        prefix = ("from sklearn.metrics import mean_squared_error, mean_squared_log_error\n"
                  "from sklearn.cluster import AgglomerativeClustering\nfrom sklearn.preprocessing import OneHotEncoder\n")
        for call, expected in (
                ("AgglomerativeClustering(affinity='manhattan', linkage='average')", "affinity is set"),
                ("AgglomerativeClustering(affinity=x, linkage=y)", "affinity is set"),
                ("OneHotEncoder(sparse=False)", "sparse is set"), ("OneHotEncoder(sparse=x)", "sparse is set"),
                *((f"mean_squared{log}_error(a, b, squared={value})", "squared is set")
                  for log in ("", "_log") for value in ("True", "False", "0", "flag"))):
            with self.subTest(call=call):
                self.assertEqual(self.outcome(prefix + call), ([expected], []))
        for call in ("OneHotEncoder(sparse_output=False)", "mean_squared_error(a, b)", "mean_squared_log_error(a, b)",
                     "AgglomerativeClustering(metric='manhattan', linkage='average')"):
            with self.subTest(call=call):
                self.assertEqual(self.outcome(prefix + call), ([], []))

    def test_adaboost(self):
        prefix = "from sklearn.ensemble import AdaBoostClassifier\n"
        self.assertEqual(self.outcome(prefix + "AdaBoostClassifier(algorithm='SAMME')"), (["algorithm is set"], []))
        self.assertEqual(self.outcome(prefix + "AdaBoostClassifier(n_estimators=5)"),
                         (["algorithm is not set"], []))

    def test_entries_that_match_every_call(self):
        prefix = "from sklearn.covariance import EllipticEnvelope, MinCovDet\n"
        self.assertEqual(self.outcome(prefix), ([], []))
        self.assertEqual(self.outcome(prefix + "EllipticEnvelope(**options)\nMinCovDet(*options)\nMinCovDet()"),
                         (["any call"] * 3, []))

    def test_several_entries_for_one_call(self):
        result = self.result("from sklearn.manifold import MDS\nMDS(metric=False, dissimilarity='precomputed')")
        # Leaving out n_init and init gives a new warning each.
        self.assertEqual({item.parameter for item in result.findings},
                         {"metric", "dissimilarity", "normalized_stress", "n_init", "init"})
        self.assertEqual(result.not_analysed, ())

    def test_position_of_a_second_parameter(self):
        prefix = "from sklearn.svm import LinearSVC\n"
        self.assertEqual(self.outcome(prefix + "LinearSVC('l2')"), (["dual is not set and loss is not set"], []))
        self.assertEqual(self.outcome(prefix + "LinearSVC('l2', 'hinge')"), ([], []))
        self.assertEqual(self.outcome(prefix + "LinearSVC('l2', 'squared_hinge')"),
                         (["dual is not set and loss is 'squared_hinge'"], []))

    def test_integer_and_float_zero(self):
        prefix = "from sklearn.linear_model import SGDClassifier\n"
        for value in ("0", "0.0"):
            with self.subTest(value=value):
                result = self.result(prefix + f"SGDClassifier(eta0={value})")
                # Other entries may report the same call for another reason.
                self.assertEqual([item.parameter for item in result.findings if item.parameter == "eta0"], ["eta0"])
                self.assertEqual(result.not_analysed, ())

    def test_every_number_of_the_stopping_rule_is_visible(self):
        """The runs saw a change at some numbers. Nothing says where it begins, so no other number looks clean."""
        for name in ("SGDClassifier", "SGDOneClassSVM", "SGDRegressor"):
            prefix = f"from sklearn.linear_model import {name}\n{name}"
            rate = "learning_rate='constant', eta0=0.1, "
            for given in ("tol=1e-5", "tol=0.0001", "tol=0.01, random_state=3", "tol=1", "tol=0", "tol=0.0",
                          rate + "tol=0.2", rate + "tol=0.0001", "tol=limit"):
                with self.subTest(name=name, given=given):
                    result = self.result(prefix + f"({given})\n")
                    self.assertTrue(result.findings or result.not_analysed)
                    self.assertNotEqual(result.exit_code, 0)
                    self.assertEqual(result.coverage.calls_without_known_change, 0)
            for given in ("tol=None", "tol=None, max_iter=20", rate + "tol=None, average=True"):
                with self.subTest(name=name, given=given):
                    self.assertEqual((self.outcome(prefix + f"({given})\n"), self.result(prefix + f"({given})\n").exit_code),
                                     (([], []), 0))
        self.assertNotEqual(self.result("from sklearn.linear_model import SGDOneClassSVM\n"
                                        "SGDOneClassSVM(0.5, True, 1000, 0.05)\n").exit_code, 0)

    def test_a_listed_number_is_reported_once(self):
        """The entry for 0.001 is met. The entries for other numbers of the same setting add nothing."""
        prefix = "from sklearn.linear_model import SGDClassifier\n"
        for given in ("tol=0.001", "tol=0.0001"):
            with self.subTest(given=given):
                self.assertEqual(self.outcome(prefix + f"SGDClassifier({given})"), ([f"tol is {given[4:]}"], []))

    def test_the_first_step_size_that_was_left_out(self):
        """1.3.2 refused these calls when they were fitted, and 1.8.0 trains."""
        for name in ("SGDClassifier", "SGDOneClassSVM"):
            for rate in ("constant", "invscaling", "adaptive"):
                call = f"{name}(learning_rate='{rate}', tol=None"
                prefix = f"from sklearn.linear_model import {name}\n"
                with self.subTest(call=call):
                    self.assertEqual(self.outcome(prefix + call + ")"),
                                     ([f"eta0 is not set and learning_rate is '{rate}'"], []))
                    self.assertEqual(self.outcome(prefix + call + ", eta0=0.1)"), ([], []))
        prefix = "from sklearn.linear_model import SGDRegressor\n"
        self.assertEqual(self.outcome(prefix + "SGDRegressor(learning_rate='adaptive', tol=None)"), ([], []))


if __name__ == "__main__":
    unittest.main()
