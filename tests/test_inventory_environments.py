"""The real inventories are repeatable and match the tracked candidates. Needs both environments."""

import contextlib
import io
import json
import unittest

from devresolve.inventory.__main__ import main
from devresolve.inventory.compare import build, render
from devresolve.inventory.decisions import DECISIONS
from devresolve.inventory.environment import ENVIRONMENTS, PRIOR, TARGET, InventoryError, collect, interpreter
from devresolve.inventory.triage import Triage, is_found

MISSING = [version for version, path in ENVIRONMENTS.items() if interpreter(path) is None]


@unittest.skipIf(MISSING, f"no comparison environment for scikit-learn {' and '.join(MISSING)}")
class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inventories = {version: collect(path, version) for version, path in ENVIRONMENTS.items()}

    def test_second_run_is_identical(self):
        for version, path in ENVIRONMENTS.items():
            with self.subTest(version=version):
                self.assertEqual(json.dumps(collect(path, version)), json.dumps(self.inventories[version]))

    def test_version_compared_with_itself(self):
        for version, inventory in self.inventories.items():
            with self.subTest(version=version):
                self.assertEqual(build(inventory, inventory, versions=(version, version))["candidates"], [])

    def test_output_is_identical_and_holds_no_address(self):
        sides = (self.inventories[PRIOR], self.inventories[TARGET])
        content = render(build(*sides, DECISIONS))
        self.assertEqual(content, render(build(*sides, DECISIONS)))
        self.assertNotIn(b" at 0x", content)
        self.assertNotIn(b"site-packages", content)

    def test_tracked_file_matches(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            self.assertEqual(main(["check"]), 0, output.getvalue())

    def test_every_cited_place_exists_in_the_installed_source(self):
        cited = 0
        for item in build(self.inventories[PRIOR], self.inventories[TARGET], DECISIONS)["candidates"]:
            for evidence in Triage.model_validate_json(json.dumps(item["triage"])).evidence:
                with self.subTest(candidate=item["id"], section=evidence.section):
                    self.assertTrue(is_found(evidence, self.inventories[evidence.version]))
                cited += 1
        self.assertGreater(cited, len(DECISIONS))

    def test_swapped_environment_is_refused(self):
        with self.assertRaisesRegex(InventoryError, "does not hold scikit-learn 1.3.2"):
            collect(ENVIRONMENTS[TARGET], PRIOR)

    def test_public_names_and_positions(self):
        names = self.inventories[PRIOR]["names"]
        for hidden in ("sklearn.utils.tests", "sklearn.externals", "sklearn.conftest"):
            self.assertFalse(any(name.startswith(hidden) for name in names))
        self.assertFalse(any(part.startswith("_") for name in names for part in name.split(".")))
        # Names behind an experimental switch are part of the inventory.
        self.assertIn("sklearn.impute.IterativeImputer", names)
        self.assertIn("sklearn.metrics.pairwise.pairwise_distances", names["sklearn.metrics.pairwise_distances"]["aliases"])
        encoder = {item["name"]: item for item in names["sklearn.preprocessing.OneHotEncoder"]["parameters"]}
        self.assertEqual((encoder["sparse"]["kind"], encoder["sparse"]["position"]), ("keyword_only", None))
        self.assertEqual(encoder["sparse"]["default"], {"type": "str", "value": "deprecated"})
        error = {item["name"]: item for item in names["sklearn.metrics.mean_squared_error"]["parameters"]}
        self.assertEqual([error[name]["position"] for name in ("y_true", "y_pred", "squared")], [0, 1, None])


if __name__ == "__main__":
    unittest.main()
