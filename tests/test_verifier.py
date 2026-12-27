"""Requests are refused before a process starts, and failed processes give clear results.

No fixture runs in this file. The tests that need the two environments are in
test_verifier_environments.py.
"""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from devresolve.catalog.loader import load_run
from devresolve.verifier import __main__ as command
from devresolve.verifier import registry, runner, worker
from devresolve.verifier.comparisons import COMPARISONS, Comparison
from devresolve.verifier.registry import FIXTURES, Refused, check_request, code_hash

VERSIONS = {"python": "3.12.10", "numpy": "1.26.4", "scipy": "1.11.4", "joblib": "1.3.2", "threadpoolctl": "3.2.0",
            "platform": "example"}


def result(number=1.0):
    return {"outcome": "value", "warnings": [], "observations": {
        "value": {"kind": "scalar", "type": "float", "value": number}}}


def side(version, value=None, **change):
    return runner.Side({**VERSIONS, "scikit_learn": version, **change}, value or result())


class RequestTests(unittest.TestCase):
    refused = (
        ("os.system", {}, []), ("", {}, []), (None, {}, []), (["kmeans"], {}, []), ("../kmeans", {}, []),
        ("one-hot-encoder", {"code": "print(1)"}, []), ("one-hot-encoder", {"sparse": 0}, []),
        ("one-hot-encoder", {"sparse": "False"}, []), ("one-hot-encoder", {"sparse": None}, []),
        ("one-hot-encoder", [], []), ("one-hot-encoder", {}, [1]), ("agglomerative", {}, []),
        ("agglomerative", {"estimator": "KMeans"}, []),
        ("agglomerative", {"estimator": "AgglomerativeClustering", "n_clusters": True}, []),
        ("agglomerative", {"estimator": "AgglomerativeClustering", "n_clusters": 11}, []),
        ("selftest-values", {"shift": 0}, []), ("selftest-values", {"shift": float("nan")}, []),
        ("selftest-values", {"shift": float("inf")}, []),
        ("selftest-seeds", {}, []), ("selftest-seeds", {}, [1, 1]), ("selftest-seeds", {}, [-1]),
        ("selftest-seeds", {}, [2**32]), ("selftest-seeds", {}, [1.0]), ("selftest-seeds", {}, [True]),
        ("selftest-seeds", {}, "123"), ("selftest-seeds", {}, list(range(201))),
        ("sgd", {"estimator": "SGDClassifier", "average": 1}, [1]),
    )

    def test_bad_requests(self):
        for fixture, inputs, seeds in self.refused:
            with self.subTest(fixture=fixture, inputs=inputs, seeds=str(seeds)[:40]), self.assertRaises(Refused):
                check_request(fixture, inputs, seeds)

    def test_typed_values_are_kept_apart(self):
        for value in (0, False, True):
            check_request("sgd", {"estimator": "SGDClassifier", "average": value}, [1])

    def test_refusal_does_not_repeat_the_value(self):
        for request in (("secret-name", {}, []), ("one-hot-encoder", {"secret-name": 1}, []),
                        ("one-hot-encoder", {"sparse": "secret-name"}, [])):
            with self.assertRaises(Refused) as caught:
                check_request(*request)
            self.assertNotIn("secret-name", str(caught.exception))

    def test_refused_before_a_process_or_an_environment_is_looked_for(self):
        with mock.patch.object(subprocess, "Popen") as started, mock.patch.object(runner, "require_environments") as looked:
            for fixture, inputs, seeds in self.refused:
                with self.subTest(fixture=fixture), self.assertRaises(ValueError):
                    runner.run_side("1.3.2", fixture, inputs, seeds)
            # A bad target side stops the prior side too.
            with self.assertRaises(Refused):
                runner.verify(Comparison("x", "one-hot-encoder", {"sparse": True}, {"sparse": 1}))
            started.assert_not_called()
            looked.assert_not_called()

    def test_declared_comparisons_are_valid_and_unique_questions(self):
        questions = set()
        for name, item in COMPARISONS.items():
            with self.subTest(name=name):
                self.assertFalse(item.fixture.startswith("selftest-"))
                self.assertRegex(name, r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
                for inputs in (item.prior, item.target):
                    check_request(item.fixture, inputs, item.seeds)
                self.assertTrue(not item.seeds or len(item.seeds) >= item.limits["minimum_seeds"])
                questions.add(json.dumps([item.fixture, item.prior, item.target, item.seeds], sort_keys=True))
        self.assertEqual(len(questions), len(COMPARISONS))


class WorkerRequestTests(unittest.TestCase):
    """The worker repeats every check. Only its request reader runs here."""

    def setUp(self):
        path = mock.patch.object(sys, "path", list(sys.path))
        path.start()
        self.addCleanup(path.stop)

    def read(self, **change):
        request = {"version": "1.3.2", "fixture": "one-hot-encoder", "inputs": {}, "seeds": [], **change}
        return worker.read_request(json.dumps(request).encode("utf-8"))

    def test_accepts_a_known_request(self):
        known, request = self.read(inputs={"sparse": False})
        self.assertIs(known, FIXTURES["one-hot-encoder"])
        self.assertEqual(request["inputs"], {"sparse": False})

    def test_refuses_again(self):
        for change in ({"version": "1.3.1"}, {"version": None}, {"fixture": "os"}, {"inputs": {"code": "x"}},
                       {"inputs": {"sparse": 1}}, {"seeds": [1]}, {"module": "os"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read(**change)
        for raw in (b"", b"[]", b"{", b"\xff", b"x" * (worker.MAX_REQUEST_BYTES + 1)):
            with self.subTest(raw=raw[:5]), self.assertRaises(ValueError):
                worker.read_request(raw)


class CodeHashTests(unittest.TestCase):
    def test_line_endings_do_not_matter_and_content_does(self):
        real = Path.read_bytes
        before = code_hash("kmeans")
        with mock.patch.object(Path, "read_bytes", lambda path: real(path).replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")):
            self.assertEqual(code_hash("kmeans"), before)
        with mock.patch.object(Path, "read_bytes", lambda path: real(path) + b"#"):
            self.assertNotEqual(code_hash("kmeans"), before)
        self.assertNotEqual(code_hash("mds"), before)

    def test_every_fixture_has_a_reviewed_module(self):
        for name, item in FIXTURES.items():
            with self.subTest(name=name):
                source = (registry.HERE / "fixtures" / f"{item.module}.py").read_text(encoding="utf-8")
                self.assertIn(f"\ndef {item.function}(", source)


class ProcessTests(unittest.TestCase):
    """A stand-in for the process object. Nothing is started."""

    def side(self, sent=b"", code=0, late=False):
        class Started:
            pid = 0

            def __init__(self, arguments, *, stdout, env, **settings):
                stdout.write(sent)
                stdout.flush()
                ProcessTests.seen = arguments, env

            def wait(self, timeout=None):
                if late:
                    raise subprocess.TimeoutExpired("worker", timeout)
                return code

        with mock.patch.object(subprocess, "Popen", Started), mock.patch.object(runner, "require_environments"), \
                mock.patch.object(runner, "stop_tree") as stopped:
            found = runner.run_side("1.3.2", "one-hot-encoder", {}, (), 2.0)
        self.assertEqual(stopped.called, late)
        return found

    def lines(self, *items):
        return b"".join(json.dumps(item).encode() + b"\n" for item in items)

    def test_result(self):
        environment = {**VERSIONS, "scikit_learn": "1.3.2"}
        self.assertEqual(self.side(self.lines({"environment": environment}, {"result": result()})),
                         runner.Side(environment, result()))

    def test_time_out_and_crash_keep_the_reported_versions(self):
        environment = {**VERSIONS, "scikit_learn": "1.3.2"}
        first = self.lines({"environment": environment})
        self.assertEqual(self.side(first, late=True), runner.Side(environment, {"outcome": "timeout", "limit_seconds": 2.0}))
        self.assertEqual(self.side(first, code=7), runner.Side(environment, {"outcome": "crash", "exit_code": 7}))
        for sent in (b"", b"not json\n", self.lines([1]), first + b'{"result": {"outcome'):
            with self.subTest(sent=sent[:12]):
                self.assertEqual(self.side(sent).result["outcome"], "crash")

    def test_wrong_version_and_refusal_stop_the_comparison(self):
        with self.assertRaisesRegex(runner.VerifierError, "declared scikit-learn version"):
            self.side(self.lines({"environment": {**VERSIONS, "scikit_learn": "1.8.0"}}, {"result": result()}))
        with self.assertRaisesRegex(runner.VerifierError, "refused"):
            self.side(self.lines({"refused": "Unknown fixture."}), code=3)

    def test_caller_settings_are_not_passed_on(self):
        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "planted", "PYTHONPATH": "planted", "PATH": "planted"}):
            self.side(b"")
        arguments, environment = self.seen
        self.assertNotIn("planted", environment.values())
        self.assertEqual(environment["OMP_NUM_THREADS"], "1")
        self.assertEqual(arguments[1:3], ["-P", "-s"])

    def test_missing_environment_is_named(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(runner, "ROOT", Path(folder)):
            with self.assertRaisesRegex(runner.VerifierError, "requirements-sk132.txt"):
                runner.run_side("1.3.2", "one-hot-encoder", {}, ())


class RunTests(unittest.TestCase):
    comparison = COMPARISONS["one-hot-default"]

    def outcome(self, prior=None, target=None):
        return runner.compare_sides(self.comparison, prior or side("1.3.2"), target or side("1.8.0"))

    def test_saved_run_is_valid_repeatable_and_has_lf_endings(self):
        first, second = self.outcome(), self.outcome()
        self.assertEqual(first.run.id, second.run.id)
        with tempfile.TemporaryDirectory() as folder:
            path = runner.save(first.run, Path(folder))
            self.assertNotIn(b"\r", path.read_bytes())
            self.assertEqual(load_run(Path(folder), first.run.id), first.run)

    def test_time_out_is_saved_as_unresolved(self):
        stopped = side("1.8.0", {"outcome": "timeout", "limit_seconds": 2.0})
        found = self.outcome(target=stopped)
        self.assertEqual((found.verdict, found.run.verdict), ("unresolved", "unresolved"))
        self.assertIsNone(self.outcome(target=runner.Side(None, stopped.result)).run)

    def test_environments_may_differ_only_in_scikit_learn(self):
        with self.assertRaisesRegex(runner.VerifierError, "more than scikit-learn"):
            self.outcome(target=side("1.8.0", numpy="2.0.0"))

    def test_review(self):
        run = self.outcome().run
        self.assertEqual(runner.review(run), [])
        # model_copy skips validation, like an edit that also recomputed the id.
        self.assertIn("now give the verdict", runner.review(run.model_copy(update={"target_result": result(2.0)}))[0])
        self.assertIn("code has changed", runner.review(run.model_copy(update={"code_hash": "0" * 64}))[0])
        self.assertIn("declared comparison", runner.review(run.model_copy(update={
            "tolerance": {"absolute": 1.0, "relative": 1.0}}))[0])
        self.assertIn("Unknown fixture", runner.review(run.model_copy(update={"fixture": "other"}))[0])

    def repeated(self, run, prior, target):
        fresh = self.outcome(side("1.3.2", prior), side("1.8.0", target))
        with mock.patch.object(runner, "verify", return_value=fresh):
            return runner.repeat(run)

    def test_a_repeat_keeps_verdict_and_numbers_apart(self):
        run = self.outcome().run
        for number, state in ((1.0, "identical"), (1.0 + 1e-12, "within_tolerance"), (1.1, "other")):
            with self.subTest(number=number):
                found = self.repeated(run, result(number), result(number))
                self.assertEqual((found.same_verdict, found.numbers), (True, (state, state)))
        # One side can round differently and the other not.
        found = self.repeated(run, result(1.0), result(1.0 + 1e-12))
        self.assertEqual((found.same_verdict, found.numbers), (True, ("identical", "within_tolerance")))

    def test_a_repeat_with_another_verdict_is_never_the_same(self):
        run = self.outcome().run
        found = self.repeated(run, result(1.0), result(1.1))
        self.assertEqual((found.same_verdict, found.verdict), (False, "behaviour_change"))

    def test_the_tolerance_of_a_repeat_is_the_one_of_the_run(self):
        """2e-9 is outside the declared tolerance, so these are other numbers even when the verdict holds."""
        run = self.outcome().run
        self.assertEqual(dict(run.tolerance), {"absolute": 1e-12, "relative": 1e-9})
        self.assertEqual(self.repeated(run, result(1.0 + 2e-9), result(1.0 + 2e-9)).numbers, ("other", "other"))

    def test_other_input_data_is_reported_apart_from_the_numbers(self):
        first, second = ({**result(1.0), "data": letter * 64} for letter in "ab")
        run = self.outcome(side("1.3.2", first), side("1.8.0", first)).run
        for given, state in ((first, "same"), (second, "other"), (result(1.0), "other")):
            with self.subTest(state=state):
                found = self.repeated(run, given, given)
                self.assertEqual((found.same_verdict, found.numbers, found.data),
                                 (True, ("identical", "identical"), (state, state)))
        self.assertEqual(self.repeated(self.outcome().run, result(1.0), result(1.0)).data, ("not_recorded",) * 2)

    def test_a_repeat_that_ends_early_has_no_verdict(self):
        """An unresolved run must not be confirmed by a worker that could not even report its versions."""
        run = self.outcome(target=side("1.8.0", {"outcome": "timeout", "limit_seconds": 2.0})).run
        self.assertEqual(run.verdict, "unresolved")
        fresh = self.outcome(target=runner.Side(None, {"outcome": "crash", "exit_code": 1}))
        with mock.patch.object(runner, "verify", return_value=fresh):
            found = runner.repeat(run)
        self.assertEqual((found.same_verdict, found.numbers), (False, ("missing", "missing")))


class CommandTests(unittest.TestCase):
    def call(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = command.main(list(arguments))
        return code, output.getvalue(), errors.getvalue()

    def test_list_and_unknown_name(self):
        code, output, _ = self.call("list")
        self.assertEqual((code, len(output.splitlines())), (0, len(COMPARISONS)))
        code, _, errors = self.call("run", "no-such-comparison")
        self.assertEqual(code, 2)
        self.assertNotIn("no-such-comparison", errors)

    def test_run_then_check(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(command, "require_environments"), \
                mock.patch.object(command, "verify", lambda item: runner.compare_sides(item, side("1.3.2"), side("1.8.0"))):
            self.assertEqual(self.call("run", "one-hot-default", "--directory", folder)[0], 0)
            self.assertEqual(self.call("check", "--directory", folder)[0], 0)
            path = next(Path(folder).glob("*.json"))
            path.write_text(path.read_text(encoding="utf-8").replace('"1.26.4"', '"1.26.5"'), encoding="utf-8")
            self.assertEqual(self.call("check", "--directory", folder)[0], 2)

    def test_a_rerun_passes_with_other_numbers_and_fails_with_another_verdict(self):
        cases = {
            "the same": (1.0, 1.0, 0, "same verdict, identical numbers", "Raw results: 2 of 2 identical"),
            "other digits": (1.1, 1.1, 0, "same verdict, other numbers", "2 of 2 with other numbers"),
            "another verdict": (1.0, 1.1, 1, "ANOTHER VERDICT", "Verdicts: 0 of 1 the same"),
        }
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(command, "require_environments"):
            with mock.patch.object(command, "verify", lambda item: runner.compare_sides(
                    item, side("1.3.2"), side("1.8.0"))):
                self.call("run", "one-hot-default", "--directory", folder)
            for name, (prior, target, expected, line, total) in cases.items():
                fresh = runner.compare_sides(COMPARISONS["one-hot-default"], side("1.3.2", result(prior)),
                                             side("1.8.0", result(target)))
                with self.subTest(case=name), mock.patch.object(runner, "verify", return_value=fresh):
                    code, output, _ = self.call("check", "--rerun", "--directory", folder)
                    self.assertEqual(code, expected)
                    self.assertIn(line, output)
                    self.assertIn(total, output)

    def test_nothing_to_check(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.call("check", "--directory", folder)[0], 2)


if __name__ == "__main__":
    unittest.main()
