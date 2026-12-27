"""The study of the local model as a search method: counts, budgets and page. No model is needed."""

import json
import unittest
from unittest import mock

from devresolve.local_model.writer import Reply
from devresolve.search.verifier import Checked
from evals.search_study import local_model as study
from evals.search_study import results
from evals.search_study.freeze import load_labels


class FakeWriter:
    def __init__(self, *answers):
        self.answers = list(answers)

    def write(self, shared, turn, most, seconds):
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return Reply(json.dumps(answer), "object", 10, 5, 0.5)


def equal(pair, given):
    return Checked("same_on_tested_inputs", ())


def tries(*inputs):
    return {"tool": "run_verifier", "inputs": list(inputs)}


class SearchTests(unittest.TestCase):
    def search(self, *answers, system="search-local-model", check=equal, runs=5):
        return study.search_once(system, "kmeans-n-init-omitted", runs, FakeWriter(*answers), check)

    def test_the_budget_holds_and_repeated_tries_are_counted(self):
        row = self.search(tries({}, {}))
        self.assertEqual((row["state"], row["tries"], row["repeated_tries"], row["failures"]),
                         ("over_budget", 4, 3, ["over_budget"] * 2))

    def test_only_the_verifier_finds_a_difference(self):
        self.assertEqual(self.search({"tool": "stop", "reason": "They differ."})["state"], "undecided")
        row = self.search(tries({"init": "k-means++"}), check=lambda pair, given: Checked("behaviour_change", ()))
        self.assertEqual((row["state"], row["tries"], row["verdict"]), ("found", 1, "behaviour_change"))

    def test_one_answer_is_one_call(self):
        row = self.search(tries({}, {"init": "k-means++"}), system="search-local-model-one-answer")
        self.assertEqual((row["state"], row["tries"], len(row["calls"]), row["look_ups"]), ("none_found", 2, 1, 1))

    def test_every_kind_of_fault_has_its_own_count(self):
        rows = [self.search(tries({"tol": 1})), self.search({"tool": "shell"}), self.search(["x"]),
                self.search(tries(*[{}] * 6))]
        found = study.counted(rows)
        self.assertEqual([found[name] for name in study.FAULTS], [2, 0, 0, 2, 2, 2, 0])
        self.assertEqual((found["failed_searches"], found["calls"]), (4, 8))

    def test_the_loop_asks_twice_but_one_answer_is_one_fault(self):
        for answer, kind in ((tries({"tol": 1}), "unsupported_field"), (["x"], "invalid_output"),
                             (tries(*[{}] * 6), "over_budget")):
            found = study.counted([self.search(answer, system="search-local-model-one-answer")])
            self.assertEqual({name: found[name] for name in study.FAULTS if found[name]}, {kind: 1})

    def test_a_time_out_of_the_one_answer_stays_a_time_out(self):
        writer = FakeWriter({})
        writer.write = lambda *_: Reply("{", "time", 10, 5, 0.5)
        row = study.search_once("search-local-model-one-answer", "kmeans-n-init-omitted", 5, writer, equal)
        self.assertEqual((row["state"], len(row["calls"]), study.counted([row])["timeout"]), ("timeout", 1, 1))

    def test_a_failed_search_counts_as_not_found(self):
        rows = {(system, runs, pair): {**self.search({"tool": "shell"}), "system": system, "budget": runs, "pair": pair}
                for system, runs, pair in study.plan()}
        cases = study.cases(rows, "search-local-model", 5)
        shares = {(item.name, item.slice): (item.numerator, item.denominator) for item in study.shares(cases)}
        self.assertEqual(shares["found", "all"], (0, 13))
        self.assertTrue(all(case.correct is None and case.outcome == "unknown-tool" for case in cases))


class FrozenTests(unittest.TestCase):
    @unittest.skipUnless(study.FREEZE.is_file(), "The study of the local model is not frozen.")
    def test_the_study_matches_its_freeze(self):
        study.frozen()
        with mock.patch.object(study, "BUDGETS", (5, 20)), self.assertRaisesRegex(study.StudyError, "budgets"):
            study.frozen()

    @unittest.skipUnless(study.RESULTS.is_file(), "The local model was not scored.")
    def test_the_page_shows_every_row_of_the_model(self):
        result, page = json.loads(study.RESULTS.read_text(encoding="utf-8")), results.PAGE.read_text(encoding="utf-8")
        for row in result["rows"]:
            self.assertIn(row["run_id"], page)
            self.assertEqual(set(row["pairs"]), {label.pair for label in load_labels()})
        self.assertIn("| any hosted model | not measured | not measured | not measured |", page)


if __name__ == "__main__":
    unittest.main()
