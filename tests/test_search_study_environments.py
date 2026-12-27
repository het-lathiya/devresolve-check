"""The search workers in both real environments. Skipped where these do not exist."""

import json
import subprocess
import unittest

from devresolve.catalog.schema import PRIOR
from devresolve.search.pairs import PAIRS
from devresolve.search.schema import assemble, pick
from devresolve.search.verifier import WORKER, PairVerifier
from devresolve.verifier.registry import Refused
from devresolve.verifier.runner import VerifierError, interpreter, missing_environments
from evals.search_study.freeze import load_labels
from evals.search_study.machinery import MIXED, POSITIVE


def middle(name):
    return assemble({key: pick(domain, 0.5) for key, domain in PAIRS[name].space.fields().items()})


@unittest.skipIf(missing_environments(), "The two scikit-learn environments are not installed.")
class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.verifier = PairVerifier(input_limit=5.0)
        cls.addClassCleanup(cls.verifier.stop)

    def test_every_witness_shows_its_difference(self):
        for label in load_labels():
            if label.witness:
                with self.subTest(pair=label.pair):
                    self.assertEqual(self.verifier.check(label.pair, label.witness).state, "different")

    def test_one_input_does_not_influence_the_next(self):
        names = [name for name, pair in PAIRS.items() if not pair.toy]
        first = {name: self.verifier.results(name, middle(name)) for name in names}
        again = {name: self.verifier.results(name, middle(name)) for name in reversed(names)}
        with PairVerifier() as fresh:
            alone = {name: fresh.results(name, middle(name)) for name in names[-1:]}
        self.assertEqual(first, again)
        self.assertEqual(alone[names[-1]], first[names[-1]])

    def test_a_crash_or_a_time_out_is_undecided_and_the_next_input_works(self):
        given = middle("toy-failing")
        for failure, reason in (("exit", "without a result"), ("fault", "outside the tested call"),
                                ("sleep", "time limit")):
            with self.subTest(failure=failure):
                found = self.verifier.check("toy-failing", {**given, "parameters": {"failure": failure}})
                self.assertEqual(found.state, "undecided")
                self.assertIn(reason, found.reasons[0])
                self.assertEqual(self.verifier.check("toy-sum-of-sizes", MIXED).state, "different")
                self.assertEqual(self.verifier.check("toy-sum-of-sizes", POSITIVE).state, "equal")

    def test_the_parent_refuses_before_a_worker_sees_the_request(self):
        for pair, given in (("not-declared", MIXED), ("toy-same-sum", {**MIXED, "code": "1"})):
            with self.assertRaises(Refused):
                self.verifier.check(pair, given)

    def test_the_worker_checks_again(self):
        start = {"version": PRIOR, "side": 0}
        for lines in ([{**start, "side": 2}], [{**start, "version": "1.8.0"}],
                      [start, {"pair": "os.system", "input": MIXED}],
                      [start, {"pair": "toy-same-sum", "input": {**MIXED, "rows": 10**9}}],
                      [start, {"pair": "toy-same-sum", "input": MIXED, "path": "x"}]):
            sent = "\n".join(map(json.dumps, lines)) + "\n"
            done = subprocess.run([str(interpreter(PRIOR)), "-P", "-s", str(WORKER)], input=sent.encode(), timeout=60,
                                  capture_output=True)
            self.assertEqual(done.returncode, 3)
            self.assertIn("refused", json.loads(done.stdout.splitlines()[-1]))

    def test_a_refusal_by_the_worker_stops_the_search(self):
        with PairVerifier() as other:
            other.check("toy-same-sum", MIXED)
            other.sides[0].send({"pair": "toy-same-sum"})
            with self.assertRaises(VerifierError):
                other.sides[0].answer(10.0)


if __name__ == "__main__":
    unittest.main()
