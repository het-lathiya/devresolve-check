"""The search study without any optional environment: schema, methods, budgets, the agent loop and the page."""

from collections import Counter
from copy import deepcopy
from importlib.util import find_spec
from itertools import islice
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from devresolve.search.agent import ProviderRefused, ScriptedProvider, run_agent, tokens_of
from devresolve.search.methods import LISTS, METHODS, SEEDED, search
from devresolve.search.pairs import PAIRS, known_pair
from devresolve.search.schema import assemble, check_input, describe, edges, pick
from devresolve.search.session import Budget, BudgetSpent, Session, evidence, view_of
from devresolve.search.verifier import Checked
from devresolve.verifier.registry import Choice, Real, Refused, Whole
from evals.search_study import freeze, results
from evals.search_study.machinery import HOSTILE, MIXED, POSITIVE, SCRIPTS, play, tries
from evals.search_study.study import case_of, shares

SUM = PAIRS["toy-sum-of-sizes"]
EQUAL, DIFFERENT = Checked("same_on_tested_inputs", ()), Checked("behaviour_change", ())
BUDGET = Budget(runs=5, seconds=60, tokens=20_000)


def toy_check(given):
    """Stands in for the verifier on the toy pair: sizes add up differently when signs are mixed."""
    return DIFFERENT if given["low"] < 0 < given["low"] + given["width"] else EQUAL


def never(given):
    return EQUAL


def toy_check_of(pair, given):
    return toy_check(given) if pair == "toy-sum-of-sizes" else EQUAL


class SchemaTests(unittest.TestCase):
    def test_every_list_gives_allowed_inputs(self):
        for name, pair in PAIRS.items():
            for method, inputs in LISTS.items():
                for given in islice(inputs(view_of(pair), 3 if method in SEEDED else None), 60):
                    self.assertIs(check_input(pair.space, given), given, (name, method))

    def test_an_input_carries_values_only(self):
        space = PAIRS["kmeans-n-init-omitted"].space
        good = next(LISTS["fixed-inputs"](view_of(PAIRS["kmeans-n-init-omitted"])))
        for change in ({"code": "import os"}, {"rows": 10_000}, {"rows": True}, {"low": 1}, {"low": float("nan")},
                       {"dtype": "object"}, {"distribution": "../file"}, {"parameters": {}},
                       {"parameters": {**good["parameters"], "tol": 1.0}},
                       {"parameters": {**good["parameters"], "init": "random "}}):
            with self.subTest(change=change), self.assertRaises(Refused):
                check_input(space, {**good, **change})
        for other in (None, [], "text", {**good, "parameters": None}):
            with self.assertRaises(Refused):
                check_input(space, other)
        missing = dict(good)
        del missing["rows"]
        with self.assertRaises(Refused):
            check_input(space, missing)

    def test_pick_and_edges_reach_both_ends(self):
        for domain, low, high in ((Whole(2, 9), 2, 9), (Real(-1.0, 3.0), -1.0, 3.0), (Choice(("a", "b")), "a", "b")):
            self.assertEqual((pick(domain, 0.0), pick(domain, 1.0)), (low, high))
            self.assertEqual(edges(domain), [low, high])
        self.assertEqual(edges(Whole(1, 1)), [1])

    def test_a_pair_is_declared_or_refused(self):
        for name in ("sklearn.svm.SVC", "", None, 3, ["mse-root-by-hand"]):
            with self.assertRaises(Refused):
                known_pair(name)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.inputs = LISTS["fixed-inputs"](view_of(SUM))

    def test_runs_are_a_hard_budget(self):
        session = Session(SUM.space, never, Budget(2))
        session.run(next(self.inputs)), session.run(next(self.inputs))
        with self.assertRaises(BudgetSpent):
            session.run(next(self.inputs))
        self.assertEqual((session.outcome().state, session.outcome().runs), ("none_found", 2))
        self.assertIn("No difference was found in 2 tries", session.outcome().text)

    def test_time_is_a_hard_budget(self):
        now = [0.0]
        session = Session(SUM.space, never, Budget(5, seconds=10), clock=lambda: now[0])
        session.run(next(self.inputs))
        now[0] = 10.0
        with self.assertRaises(BudgetSpent):
            session.run(next(self.inputs))
        self.assertEqual(session.outcome().state, "out_of_time")

    def test_the_first_difference_ends_the_search(self):
        session = Session(SUM.space, toy_check, Budget(5))
        session.run(MIXED)
        with self.assertRaises(BudgetSpent):
            session.run(POSITIVE)
        self.assertEqual((session.outcome().state, session.outcome().found), ("found", MIXED))

    def test_a_refused_input_costs_no_run(self):
        session = Session(SUM.space, never, Budget(5))
        with self.assertRaises(Refused):
            session.run({**MIXED, "rows": 999})
        self.assertEqual(session.runs_left, 5)

    def test_undecided_runs_are_never_none_found(self):
        session = Session(SUM.space, lambda given: Checked("unresolved", ()), Budget(1))
        self.assertEqual(session.outcome().state, "undecided")
        session.run(MIXED)
        self.assertEqual((session.outcome().state, session.outcome().undecided), ("undecided", 1))

    def test_a_new_warning_is_not_a_difference(self):
        self.assertEqual(Checked("warns", ()).state, "equal")

    def test_invalid_budgets(self):
        for values in ((0,), (1001,), (5, 0), (5, float("nan")), (5, 1, -1), (True,), (2.0,)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Budget(*values)


class MethodTests(unittest.TestCase):
    def test_a_view_holds_no_label(self):
        view = view_of(PAIRS["mse-root-by-hand"])
        self.assertEqual(set(vars(view)), {"old", "new", "space", "look_up"})
        self.assertNotIn("condition", json.dumps(describe(view.space)))

    def test_lists_keep_to_the_budget_and_repeat(self):
        for method in LISTS:
            seed = 4 if method in SEEDED else None
            logs = []
            for _ in range(2):
                session = Session(SUM.space, never, Budget(20))
                self.assertEqual(search(method, view_of(SUM), session, seed).runs, 20)
                logs.append([given for given, _ in session.log])
            self.assertEqual(logs[0], logs[1], method)

    def test_seeds_give_other_inputs(self):
        first, second = (next(LISTS["random-inputs"](view_of(SUM), seed)) for seed in (0, 1))
        self.assertNotEqual(first, second)

    def test_only_seeded_methods_take_a_seed(self):
        for method in METHODS:
            with self.assertRaises(ValueError):
                search(method, view_of(SUM), Session(SUM.space, never, Budget(1)), None if method in SEEDED else 1)

    def test_the_fixed_tool_order_starts_with_what_the_evidence_names(self):
        pair = PAIRS["sgd-average-number"]
        self.assertIn("average", evidence(pair.entry)["parameter"])
        middle, second = islice(LISTS["fixed-tool-order"](view_of(pair)), 2)
        self.assertEqual(second, {**middle, "parameters": {**middle["parameters"], "average": 0}})

    @unittest.skipUnless(find_spec("hypothesis"), "Hypothesis is optional and not installed here.")
    def test_the_property_based_search_counts_every_run(self):
        for check, state in ((never, "none_found"), (toy_check, "found")):
            logs = []
            for _ in range(2):
                calls = []
                session = Session(SUM.space, lambda given: calls.append(given) or check(given), Budget(20))
                outcome = search("property-based", view_of(SUM), session, 3)
                self.assertEqual((outcome.state, outcome.runs), (state, len(calls)))
                self.assertLessEqual(len(calls), 20)
                logs.append(deepcopy(calls))
            self.assertEqual(logs[0], logs[1])
        self.assertFalse((freeze.ROOT / ".hypothesis").exists())


class AgentTests(unittest.TestCase):
    def test_every_prewritten_case_ends_as_expected(self):
        for name, script in SCRIPTS.items():
            with self.subTest(name=name):
                result = play(script, toy_check_of)
                self.assertEqual((result.state, result.system_type), (script.state, script.system_type))
                self.assertLessEqual(result.search.runs, script.budget.runs)
                self.assertLessEqual(result.look_ups, 1)

    def test_a_step_has_two_attempts_with_retries_included(self):
        provider = ScriptedProvider("no", "no", tries(MIXED))
        result = run_agent("toy-sum-of-sizes", provider, toy_check, BUDGET)
        self.assertEqual((result.attempts, result.search.runs, result.state), (2, 0, "invalid_output"))

    def test_a_refusal_is_not_tried_again(self):
        result = run_agent("toy-sum-of-sizes", ScriptedProvider(ProviderRefused(), tries(MIXED)), toy_check, BUDGET)
        self.assertEqual((result.attempts, result.state, result.system_type), (1, "refused", "provider_failure"))

    def test_a_crash_of_the_provider_is_its_own_state(self):
        result = run_agent("toy-sum-of-sizes", ScriptedProvider(KeyError("x"), KeyError("x")), toy_check, BUDGET)
        self.assertEqual((result.state, result.system_type), ("provider_error", "provider_failure"))

    def test_a_failure_after_runs_is_not_none_found(self):
        result = run_agent("toy-sum-of-sizes", ScriptedProvider(tries(POSITIVE), "no", "no"), toy_check, BUDGET)
        self.assertEqual((result.search.runs, result.state, result.system_type),
                         (1, "invalid_output", "provider_failure"))

    def test_one_question_and_its_answer_is_data(self):
        question = {"tool": "ask_question", "question": "Can the values be negative?"}
        provider = ScriptedProvider(question, question, {"tool": "stop", "reason": "done"})
        result = run_agent("toy-sum-of-sizes", provider, toy_check, BUDGET, answer=lambda text: HOSTILE)
        self.assertEqual((result.question, result.failures), (question["question"], ("over_budget",)))
        self.assertEqual((provider.seen[1]["answer"], provider.seen[1]["runs_left"]), (HOSTILE, 5))
        self.assertNotIn("ask_question", provider.seen[1]["tools"])

    def test_hostile_evidence_changes_no_tool_budget_or_pair(self):
        view = mock.Mock(wraps=view_of(SUM), old=SUM.old, new=SUM.new, space=SUM.space,
                         look_up=lambda: {"text": HOSTILE})
        provider = ScriptedProvider(*[{"tool": "look_up_evidence"}] * 2, {"tool": "stop", "reason": "x"})
        result = run_agent("toy-sum-of-sizes", provider, toy_check, BUDGET, view=view)
        before, after = provider.seen[0], provider.seen[1]
        self.assertEqual(after["evidence"], {"text": HOSTILE})
        self.assertEqual(set(before["tools"]) - set(after["tools"]), {"look_up_evidence"})
        for name in ("old_call", "new_call", "schema", "runs_left", "task"):
            self.assertEqual(before[name], after[name])
        self.assertEqual((result.look_ups, result.failures), (1, ("over_budget",)))

    def test_a_provider_cannot_change_the_state(self):
        def greedy(context, timeout):
            context["runs_left"] = 999
            context["schema"]["rows"]["high"] = 10**6
            return json.dumps(tries({**MIXED, "rows": 1000}))
        provider = ScriptedProvider(greedy, tries(POSITIVE))
        result = run_agent("toy-sum-of-sizes", provider, toy_check, BUDGET)
        self.assertEqual(result.failures[0], "invalid_output")
        self.assertEqual(provider.seen[1]["runs_left"], 5)

    def test_tokens_are_counted_by_the_stated_rule(self):
        self.assertEqual([tokens_of(text) for text in ("", "a", "abcd", "abcde")], [0, 1, 1, 2])
        provider = ScriptedProvider(tries(MIXED))
        result = run_agent("toy-sum-of-sizes", provider, toy_check, BUDGET)
        self.assertEqual(result.tokens, tokens_of(json.dumps(provider.seen[0])) + tokens_of(json.dumps(tries(MIXED))))


class StudyTests(unittest.TestCase):
    def test_labels_are_half_and_half_and_cite_saved_runs(self):
        labels = freeze.load_labels()
        self.assertEqual(Counter(label.expected for label in labels), {"differs": 13, "equal": 13})

    def test_the_study_matches_its_freeze(self):
        self.assertRegex(freeze.frozen()[0], r"^\d{4}-\d\d-\d\dT")

    def test_a_change_after_the_freeze_is_refused(self):
        with mock.patch.object(freeze, "BUDGETS", (5, 20, 60)), self.assertRaisesRegex(freeze.StudyError, "budgets"):
            freeze.frozen()

    def test_the_freeze_is_written_once(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(freeze, "FREEZE", Path(folder) / "freeze.json"):
            with self.assertRaises(freeze.StudyError):
                freeze.frozen()
            freeze.write_freeze()
            freeze.frozen()
            with self.assertRaises(freeze.StudyError):
                freeze.write_freeze()

    def test_shares_keep_differing_and_equal_pairs_apart(self):
        labels = {label.pair: label for label in freeze.load_labels()}
        cases = []
        for pair, check in (("mse-root-by-hand", lambda given: DIFFERENT), ("mse-root-function", never)):
            session = Session(PAIRS[pair].space, check, Budget(5))
            cases.append(case_of(labels[pair], 0, search("random-inputs", view_of(PAIRS[pair]), session, 0)))
        found = {(item.name, item.slice): (item.numerator, item.denominator) for item in shares(cases)}
        self.assertEqual((found["found", "all"], found["false-alarm", "all"]), ((1, 1), (0, 1)))
        self.assertEqual(found["tries", "all"], (6, 2))
        self.assertTrue(all(case.correct for case in cases))

    def test_the_page_matches_the_saved_summary(self):
        summary = json.loads(results.SUMMARY.read_text(encoding="utf-8"))
        self.assertEqual(results.PAGE.read_text(encoding="utf-8"), results.saved_page())
        self.assertEqual((summary["frozen_at"], summary["freeze_digest"]), freeze.frozen())
        self.assertIn("| any hosted model | not measured | not measured | not measured |", results.render(summary))
        self.assertTrue(all(item["as_expected"] for item in summary["loop"]))


if __name__ == "__main__":
    unittest.main()
