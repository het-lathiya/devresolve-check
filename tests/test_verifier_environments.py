"""Self-tests that start the two real environments.

They need .local/envs and take several minutes, so they run only on request: set
DEVRESOLVE_VERIFIER_TESTS=1.
"""

import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest import mock

from devresolve.catalog.schema import PRIOR, TARGET
from devresolve.verifier import runner
from devresolve.verifier.comparisons import COMPARISONS, Comparison

MISSING = runner.missing_environments()
FILES = " and ".join(f"src/devresolve/verifier/requirements-{runner.ENVIRONMENTS[version]}.txt" for version in MISSING)
REASON = (f"Missing environment, install it from {FILES}" if MISSING
          else "Both environments exist; set DEVRESOLVE_VERIFIER_TESTS=1 to run these tests, which take minutes")
SEEDS = tuple(range(60))


def planted(fixture, prior, target, seeds=()):
    return Comparison("self-test", f"selftest-{fixture}", prior, target, seeds)


@unittest.skipIf(MISSING or os.environ.get("DEVRESOLVE_VERIFIER_TESTS") != "1", REASON)
class EnvironmentTests(unittest.TestCase):
    def verdict(self, comparison, versions=(PRIOR, TARGET), **settings):
        return runner.verify(comparison, versions, **settings).verdict

    def test_old_against_old_shows_no_difference(self):
        for name in ("mse-one-output-squared-false-unedited", "one-hot-sparse-false-unedited",
                     "agglomerative-affinity-manhattan-average-unedited", "kmeans-crowded-default"):
            with self.subTest(name=name):
                self.assertEqual(self.verdict(COMPARISONS[name], (PRIOR, PRIOR)), "same_on_tested_inputs")

    def test_planted_changes_are_found(self):
        for fixture, target, seeds in (("values", {"shift": 1e-6}, ()), ("values", {"container": "sparse"}, ()),
                                       ("labels", {"move_one": True}, ()), ("signs", {"flip_one_side": True}, ()),
                                       ("seeds", {"shift": 1e-3}, SEEDS)):
            with self.subTest(fixture=fixture, target=target):
                self.assertEqual(self.verdict(planted(fixture, {}, target, seeds)), "behaviour_change")

    def test_equal_results_and_free_choices_are_not_changes(self):
        for fixture, target, verdict in (("values", {}, "same_on_tested_inputs"),
                                         ("labels", {"swap": True}, "same_after_alignment"),
                                         ("signs", {"flip": True}, "same_after_alignment")):
            with self.subTest(fixture=fixture):
                self.assertEqual(self.verdict(planted(fixture, {}, target)), verdict)

    def test_outcomes(self):
        for before, after, verdict in (("value", "type_error", "breaks"), ("value", "future_warning", "warns"),
                                       ("type_error", "value_error", "behaviour_change")):
            with self.subTest(before=before, after=after):
                self.assertEqual(self.verdict(planted("outcomes", {"outcome": before}, {"outcome": after})), verdict)

    def test_removed_keyword_breaks_and_correct_repair_is_not_flagged(self):
        for name in ("mse-one-output-squared-false", "one-hot-sparse-false", "agglomerative-affinity-manhattan-average"):
            with self.subTest(name=name):
                self.assertEqual(self.verdict(COMPARISONS[f"{name}-unedited"]), "breaks")
                self.assertEqual(self.verdict(COMPARISONS[f"{name}-repaired"]), "same_on_tested_inputs")

    def test_crash_fault_and_oversized_result_are_unresolved(self):
        for failure, outcome in (("exit", "crash"), ("fault", "fault"), ("large", "fault")):
            with self.subTest(failure=failure):
                found = runner.verify(planted("failures", {"failure": failure}, {"failure": failure}))
                self.assertEqual(found.verdict, "unresolved")
                self.assertEqual(found.run.target_result["outcome"], outcome)

    def test_time_out_is_unresolved_and_leaves_no_process(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(tempfile, "tempdir", folder):
            found = runner.run_side(PRIOR, "selftest-failures", {"failure": "sleep"}, (), 15.0)
            self.assertEqual(found.result["outcome"], "timeout")
            # On Windows the working folder of a living process cannot be removed.
            deadline = time.monotonic() + 10
            while (left := list(Path(folder).iterdir())) and time.monotonic() < deadline:
                for path in left:
                    shutil.rmtree(path, ignore_errors=True)
                time.sleep(0.1)
            self.assertEqual(left, [])

    def test_worker_refuses_another_version(self):
        with mock.patch.dict(runner.ENVIRONMENTS, {PRIOR: runner.ENVIRONMENTS[TARGET]}):
            with self.assertRaisesRegex(runner.VerifierError, "requested scikit-learn version"):
                runner.run_side(PRIOR, "selftest-values", {}, ())

    def test_repeated_run_has_the_same_id(self):
        for name in ("one-hot-default", "kmeans-crowded-default"):
            with self.subTest(name=name):
                self.assertEqual(runner.verify(COMPARISONS[name]).run.id, runner.verify(COMPARISONS[name]).run.id)


if __name__ == "__main__":
    unittest.main()
