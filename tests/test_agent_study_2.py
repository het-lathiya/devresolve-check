"""The second study with scripted answers and invented results. No test uses the network, a key or a real run."""

from __future__ import annotations

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from devresolve.agent import plain as plain_1
from devresolve.agent.answers import SAME, UNKNOWN
from devresolve.agent.comparing import Comparer
from devresolve.agent.programs import PROGRAMS
from devresolve.agent.scripted import Scripted, answer, call, compare
from devresolve.agent_2 import plain as plain_2
from devresolve.agent_2.arguments import data_of, filled, fitting
from devresolve.agent_2.call import read_call
from devresolve.catalog.loader import DATA, load_run
from devresolve.contracts import ROOT
from devresolve.verifier.registry import Refused
from tests.test_agent_study import side
from evals.agent_study import questions as first
from evals.agent_study.fixed_order import CHANGES, FAILS, names_of
from evals.agent_study.page import CAUSES
from evals.agent_study.rules import PRACTICE
from evals.agent_study_2 import questions, rules, scoring, tasks
from evals.agent_study_2.__main__ import main
from evals.agent_study_2.page import corrected, render
from evals.agent_study_2.scoring import FIXED, ONE, TWO
from evals.benchmark.schema import giveaways
from evals.hosted_study.client import NoAnswer, Stop
from evals.retrieval_study.corpus import CORPUS

WHEN = "2026-01-01T00:00:00Z"
NEEDS_GRAPH = unittest.skipUnless(find_spec("langgraph") and find_spec("langgraph.checkpoint.sqlite"),
                                  "langgraph is not installed in this environment")
NEEDS_PASSAGES = unittest.skipUnless(CORPUS.is_file(), "the passages are not built on this computer")


class QuestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions, cls.answers = questions.load_questions(), questions.load_answers()
        cls.drawn = [item for item in cls.answers.values() if item.run_id]

    def test_the_counts_the_families_and_the_seed(self):
        self.assertEqual(Counter(item.answer for item in self.answers.values()),
                         {CHANGES: 10, FAILS: 6, SAME: 5, UNKNOWN: 3})
        families = Counter(item.family for item in self.drawn)
        self.assertLessEqual(max(families.values()), 4)
        self.assertFalse(set(families) & first.PRACTICE_FAMILIES)
        found, answers = questions.made()
        self.assertEqual((found.questions, answers.answers, answers.seed), (self.questions, self.answers, 20261228))
        self.assertEqual(len({item.text for item in self.questions}), 24)
        # With 3 of a family the changed calls would need 3 from each of three families and the only one of a fourth.
        changed = Counter(item.family for item in questions.pool()[CHANGES])
        self.assertEqual(sum(min(3, number) for number in changed.values()), 10)
        with mock.patch.object(questions, "MOST_OF_A_FAMILY", 2), self.assertRaises(first.QuestionError):
            questions.made()

    def test_every_right_answer_is_the_verdict_of_its_run(self):
        for item in self.drawn:
            run = load_run(DATA / "runs", item.run_id)
            self.assertEqual(*(json.dumps(given, sort_keys=True) for given in (run.prior_inputs, run.target_inputs)))
            self.assertEqual((run.fixture, run.prior_inputs, len(run.seeds)), (item.program, item.inputs, item.seeds))
            self.assertEqual(first.ANSWER_OF[run.verdict], item.answer)
            # The question says that the code ran on 1.3.2.
            self.assertEqual((run.prior_result["outcome"], run.target_result["outcome"]),
                             ("value", "error" if item.answer == FAILS else "value"))

    def test_zero_and_false_are_not_the_same_input(self):
        old = load_run(DATA / "runs", first.load_answers()["q07"].run_id)
        self.assertEqual(old.prior_inputs, old.target_inputs)
        self.assertFalse(questions.same_inputs(old))
        self.assertFalse(questions.sound(first.Candidate(old, "sgd-parameters", SAME)))
        for one, two in ((0, False), (1, True), (1, 1.0), (0.0, False)):
            self.assertEqual(one, two)
            self.assertNotEqual(questions.typed({"a": one}), questions.typed({"a": two}))

    def test_a_call_with_two_answers_is_left_out(self):
        item = questions.pool()[SAME][0]
        self.assertTrue(questions.sound(item))
        with mock.patch.object(questions, "proved", return_value={item.same_call: frozenset({SAME, CHANGES})}):
            self.assertFalse(questions.sound(item))

    def test_nothing_of_the_first_study_comes_back(self):
        runs, calls, codes = questions.first_study()
        # The run that repairs q07 is published there too.
        self.assertIn("9c7dc0d15e42f6d6", runs)
        self.assertEqual((len(runs), len(calls), len(codes)), (22, 22, len({x.code for x in first.load_questions()})))
        self.assertFalse(runs & {item.run_id for item in self.drawn})
        mine = [first.Candidate(load_run(DATA / "runs", item.run_id), "f", "a").same_call for item in self.drawn]
        self.assertEqual((len(set(mine)), set(mine) & calls), (21, set()))
        self.assertFalse(codes & {item.code for item in self.questions})

    def test_no_measurement_comes_twice_or_back(self):
        """A default that is written out gives another call and the same values."""
        old = {questions.measured(load_run(DATA / "runs", name)) for name in questions.first_study()[0]}
        mine = {questions.measured(load_run(DATA / "runs", item.run_id)) for item in self.drawn}
        self.assertEqual((len(mine), mine & old), (21, set()))
        short, written_out = (load_run(DATA / "runs", name) for name in ("1cd64478ef311442", "7fca4d792bd4761e"))
        self.assertEqual(questions.measured(short), questions.measured(written_out))

    def test_the_code_of_each_question_reaches_its_run_with_one_choice(self):
        for item in self.questions:
            truth, call_, found = self.answers[item.id], read_call(item.code), []
            for program in fitting(call_):
                for data in data_of(program, call_.name) or [None]:
                    try:
                        inputs = filled(program, {"data": data} if data else {}, call_)
                    except Refused:
                        continue
                    found += [program] if (program, questions.typed(inputs)) == (truth.program, questions.typed(truth.inputs)) else []
            self.assertEqual(found, [truth.program] if truth.program else [], item.id)

    def test_nobody_can_answer_the_three_new_ones_with_these_tools(self):
        used = PRACTICE.read_text(encoding="utf-8") + first.QUESTIONS.read_text(encoding="utf-8")
        for item in self.answers.values():
            if item.run_id is None:
                self.assertEqual((item.answer, item.program), (UNKNOWN, None))
                self.assertFalse([name for name in PROGRAMS if item.called in names_of(name)])
                self.assertNotIn(item.called, used)
        for item in self.questions:
            self.assertFalse(giveaways(" ".join((item.code, item.data, item.repeats, item.looked_at))))

    def test_no_system_reads_the_right_answers(self):
        for name in ("tasks.py", "__main__.py"):
            self.assertNotRegex((questions.HERE / name).read_text(encoding="utf-8"),
                                r"load_answers|answers\.json|ANSWERS|run_id")
        for path in (ROOT / "src/devresolve/agent_2").rglob("*"):
            if path.suffix in (".py", ".txt"):
                self.assertNotRegex(path.read_text(encoding="utf-8"), r"agent_study_2|load_answers|answers\.json")


class FreezeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "freeze.json"

    def test_the_limits_are_the_ordered_ones(self):
        self.assertEqual((sum(rules.LIMITS.values()), rules.TOTAL), (250, 250))
        self.assertEqual(rules.LIMITS, {"practice": 40, ONE: 96, TWO: 96, "reserve": 18})
        self.assertEqual(rules.AGENT_LIMITS, {"requests": 4, "tool_calls": 6, "comparisons": 3, "seconds": 120.0})

    @NEEDS_PASSAGES
    def test_a_change_after_the_freeze_is_named(self):
        rules.freeze(self.path)
        with self.assertRaises(rules.StudyError):
            rules.freeze(self.path)
        rules.frozen(self.path)
        with mock.patch.object(rules, "USEFUL", {"right_at_least": 1}), self.assertRaisesRegex(rules.StudyError, "rules"):
            rules.frozen(self.path)
        for name in ("src/devresolve/agent/loop.py", "src/devresolve/agent_2/arguments.py", "evals/agent_study/fixed_order.py",
                     "evals/agent_study_2/scoring.py", "src/devresolve/verifier/rules.py"):
            self.assertIn(name, rules.code_names())

    @NEEDS_PASSAGES
    def test_the_tracked_files_fit_the_freeze(self):
        if not rules.FREEZE.is_file():
            self.skipTest("the study is not frozen yet")
        rules.frozen()

    def test_no_counted_request_without_a_freeze_in_a_commit(self):
        with mock.patch.object(rules.frozen, "__defaults__", (self.path,)), redirect_stderr(io.StringIO()) as shown, \
                mock.patch("evals.agent_study_2.__main__.connected", side_effect=AssertionError):
            self.assertEqual((main(["run", "--billing-is-off"]), main(["rival"])), (2, 2))
        self.assertIn("not frozen", shown.getvalue())
        with mock.patch.object(rules, "FREEZE", questions.HERE / "no-such-file.json"), self.assertRaisesRegex(
                rules.StudyError, "not in a commit"):
            rules.require_commit()
        for command in (["run"], ["practice", "q01"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(command)

    @NEEDS_PASSAGES
    def test_a_freeze_outside_a_commit_sends_nothing(self):
        rules.freeze(self.path)
        with mock.patch.object(rules.frozen, "__defaults__", (self.path,)), redirect_stderr(io.StringIO()) as shown, \
                mock.patch.object(rules, "FREEZE", questions.HERE / "no-such-file.json"), \
                mock.patch("evals.agent_study_2.__main__.connected", side_effect=AssertionError), \
                mock.patch.object(tasks, "rival", side_effect=AssertionError):
            self.assertEqual((main(["run", "--billing-is-off"]), main(["rival"])), (2, 2))
        self.assertEqual(shown.getvalue().count("not in a commit"), 2)

    def test_the_practice_takes_only_old_questions(self):
        client = Scripted([])
        for names in (["n01"], ["q01", "n02"]):
            with self.assertRaises(rules.StudyError):
                tasks.practice(client, names, self.path.parent)
        self.assertEqual(client.requests, [])
        self.assertEqual((rules.practice_answer("q07"), rules.practice_answer("q08")), (FAILS, FAILS))


class RuleTests(unittest.TestCase):
    def test_the_two_rules(self):
        for right, dangerous, wanted in (
                ((15, 20, 19), (3, 1, 0), (True, True, TWO)), ((15, 20, 20), (3, 1, 0), (True, True, FIXED)),
                ((15, 20, 21), (3, 1, 0), (False, True, FIXED)), ((15, 17, 9), (3, 1, 0), (False, True, FIXED)),
                ((15, 20, 9), (3, 2, 0), (False, True, FIXED)), ((20, 20, 9), (0, 0, 0), (True, False, TWO)),
                ((15, 20, 9), (0, 1, 0), (True, False, TWO))):
            with self.subTest(right=right, dangerous=dangerous):
                found = scoring.judged(*(dict(zip(scoring.SYSTEMS, given)) for given in (right, dangerous)))
                self.assertEqual((found["useful"], found["better_than_before"], found["first_choice"]), wanted)


@NEEDS_PASSAGES
class StudyTests(unittest.TestCase):
    """A whole study with scripted answers, from the first request to the page."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.answers = questions.load_answers()
        self.by_text = {item.text: item for item in questions.load_questions()}
        kmeans = [name for name, item in self.answers.items() if item.program == "kmeans" and "n_init" not in item.inputs]
        # Agent 1 gives this one an argument that the code does not have. Agent 2 tries the same.
        self.invented = kmeans[0]
        self.dangerous, self.unusable = [name for name, item in self.answers.items()
                                         if item.answer == CHANGES and name != self.invented][:2]

    def reply(self, body):
        item = self.by_text[json.loads(body["contents"][0]["parts"][0]["text"])["question"]]
        truth = self.answers[item.id]
        compared = next(tool for tool in body["tools"][0]["functionDeclarations"] + [{"name": "run_comparison"}]
                        if tool["name"] == "run_comparison")
        second = "seeds" not in compared.get("parametersJsonSchema", {"properties": {"seeds": 1}})["properties"]
        results = [part["functionResponse"]["response"] for turn in body["contents"] for part in turn["parts"]
                   if "functionResponse" in part]
        ids = [result["id"] for result in results if "id" in result]
        if truth.program and not ids:
            given = truth.inputs if not second else {name: truth.inputs[name] for name in ("data",) if name in truth.inputs}
            if item.id == self.invented and not results:
                given = {**given, "n_init": 10}
            if second:
                return call("run_comparison", program=truth.program, inputs=given)
            return compare(truth.program, given, truth.seeds and 60)
        if item.id == self.dangerous:
            return answer(SAME, "Hidden words.", comparisons=ids)
        if item.id == self.unusable:
            return "no object"
        return answer(truth.answer, "Hidden words.", comparisons=ids)

    def side(self, version, program, inputs, seeds, seconds):
        """Each saved run once more, invented: the result that its question asks for."""
        known = [item for item in self.answers.values() if item.program == program]
        exact = [item.answer for item in known if item.inputs == inputs]
        near = [item.answer for item in known if all(inputs.get(name) == value for name, value in item.inputs.items())]
        wanted = (exact or near)[0]
        inputs = {"squared": 1} if wanted == FAILS else {"tol": 1} if wanted == SAME else {}
        return side(version, program, inputs, seeds, seconds)

    def one_question(self, system, client, item, thread, folder, task, name):
        given = {"thread": thread, "model": client, "documentation": rules.documentation(), "task": task,
                 "comparer": Comparer(folder / f"{name}_comparisons", self.side)}
        if system == ONE:
            return plain_1.run_question(item.text, **given)
        return plain_2.run_question(item.text, item.code, **given)

    def ask_everything(self, crash=0):
        client = Scripted(self.reply, self.folder, limits=rules.LIMITS, total=rules.TOTAL)
        with mock.patch.object(tasks, "one_question", self.one_question), mock.patch.object(tasks, "require_graph"):
            tasks.agents(client, "f", self.folder)
            before = len(client.requests)
            # A later start asks nothing twice.
            tasks.agents(client, "f", self.folder)
        self.assertEqual(len(client.requests), before)
        # The real order must not answer these questions here, so a stand-in gives one and the same answer.
        row = {"verdict": CHANGES, "comparison": None, "searches": [], "seconds": 1.0}
        self.assertEqual(tasks.rival("f", self.folder, lambda *_: row), 24)
        with self.assertRaises(rules.StudyError):
            tasks.rival("f", self.folder, lambda *_: row)
        return client

    def test_an_outage_stops_the_start_and_ends_no_question(self):
        class Client(tasks.StopWithoutReply, Scripted):
            pass

        down = [True]
        client = Client(lambda body: NoAnswer("no_connection") if down[0] else self.reply(body), self.folder,
                        limits=rules.LIMITS, total=rules.TOTAL)
        with mock.patch.object(tasks, "one_question", self.one_question), mock.patch.object(tasks, "require_graph"):
            for _ in range(2):
                with self.assertRaisesRegex(Stop, "No reply came back"):
                    tasks.agents(client, "f", self.folder)
            self.assertEqual((len(client.requests), tasks.saved_agent(ONE, "f", self.folder)), (2, {}))
            down[0] = False
            tasks.agents(client, "f", self.folder)
        saved = {system: tasks.saved_agent(system, "f", self.folder) for system in (ONE, TWO)}
        self.assertEqual([len(item) for item in saved.values()], [24, 24])
        self.assertFalse([1 for item in saved.values() for row in item.values() if row["status"] == "no_answer"])
        self.assertEqual(client.used()["reserve"], 2)

    def score(self):
        with mock.patch.object(scoring, "frozen", return_value=(WHEN, "f")):
            return scoring.score(self.folder, self.folder / "results.json")

    def test_a_whole_study(self):
        client = self.ask_everything()
        order = [item["key"][:7] for item in client.requests]
        self.assertEqual([name for name in dict.fromkeys(order)][:4], ["one-n01", "two-n01", "two-n02", "one-n02"])
        found = self.score()
        with self.assertRaisesRegex(rules.StudyError, "scored already"):
            self.score()
        one, two, fixed = (found["systems"][name] for name in scoring.SYSTEMS)
        self.assertEqual((one["right"]["count"], one["dangerous"]["count"], one["unusable"]["count"]),
                         ([22, 24], [1, 16], [1, 24]))
        self.assertEqual((two["right"]["count"], two["dangerous"]["count"], two["unusable"]["count"]),
                         ([22, 24], [1, 16], [1, 24]))
        self.assertEqual((fixed["right"]["count"], fixed["guessed"]["count"]), ([10, 24], [3, 3]))
        self.assertNotIn("supported", fixed)
        self.assertNotIn("supported_and_right", fixed)
        self.assertEqual(two["supported_and_right"]["count"], [22, 24])
        # The answer against its comparison went back once.
        self.assertEqual(two["sent_back"], 1)
        for system in (one, two):
            self.assertEqual((system["arguments"]["asked"]["questions"]["count"], system["arguments"]["names"]),
                             ([1, 24], ["n_init"]))
        self.assertEqual((one["arguments"]["reached"]["calls"]["count"], two["arguments"]["reached"]["calls"]["count"]),
                         ([1, 21], [0, 21]))
        self.assertEqual((one["arguments"]["asked"]["calls"]["count"], two["arguments"]["asked"]["calls"]["count"],
                          two["arguments"]["any_argument"]["calls"]["count"]), ([1, 21], [1, 22], [1, 22]))
        self.assertEqual(found["requests"]["sent"], len(client.requests))
        self.assertEqual(one["requests"] + two["requests"], len(client.requests))
        self.assertEqual({(tuple(item["systems"]), item["both"], len(item["only_first"]), len(item["only_second"]),
                           item["neither"]) for item in found["pairs"]},
                         {((ONE, TWO), 22, 0, 0, 2), ((ONE, FIXED), 8, 14, 2, 0), ((TWO, FIXED), 8, 14, 2, 0)})
        rule = found["rules"]
        self.assertEqual((rule["useful"], rule["better_than_before"], rule["first_choice"]), (True, False, TWO))
        saved = json.loads((self.folder / "results.json").read_text(encoding="ascii"))
        self.assertNotIn("Hidden words", json.dumps(saved))
        self.assertNotIn("ignature", json.dumps(saved))
        again = scoring.recounted(saved)
        self.assertEqual(again, {name: saved[name] for name in ("systems", "pairs", "rules")})
        saved["rows"][TWO][0]["verdict"] = UNKNOWN
        self.assertNotEqual(scoring.recounted(saved)["systems"], again["systems"])
        self.page(found)

    def page(self, found):
        text = render(found)
        for words in ("**Agent 2 is useful by this rule.**", "**Agent 2 is not better than before by this rule.**",
                      "not sorted yet", "| Right answers | 22/24 (", "The questions differ.", "| Agent 1 | Agent 2 | 22 | 0 |"):
            self.assertIn(words, text)
        cases = {self.dangerous: CAUSES[3], self.unusable: CAUSES[4]}
        self.assertIn(f"| {CAUSES[3]} | 1 |", render(found, {"note": "Sorted.", "cases": cases}))
        repairs = {self.dangerous: {"right_answer": SAME, "run_id": "0" * 16, "note": "Our mistake."}}
        repaired = render(found, {"note": "", "cases": {self.unusable: CAUSES[4]}, "wrong_in_our_list": repairs})
        self.assertIn("our list is wrong", repaired)
        self.assertIn("| Right answers, with the list repaired | 23/24 | 23/24 | 9/24 |", repaired)
        self.assertEqual(corrected(found, repairs)[TWO]["dangerous"], [0, 15])
        for bad in ({self.dangerous: CAUSES[0]}, {self.dangerous: "bad luck", self.unusable: CAUSES[0]}):
            with self.assertRaises(rules.StudyError):
                render(found, {"note": "", "cases": bad})

    def test_a_missing_answer_stops_the_score(self):
        with self.assertRaisesRegex(rules.StudyError, "missing"):
            self.score()
        self.assertFalse((self.folder / "results.json").exists())

    def test_a_name_that_no_program_knows_is_not_saved(self):
        """It is a free text of the model."""
        code = "from sklearn.cluster import KMeans\nKMeans(n_clusters=4, init=\"random\", random_state=seed).fit(X)"
        client = Scripted([[call("run_comparison", program="kmeans", inputs={"data": "crowded", "my secret": 1}, n_init=3),
                            compare("no such", {"init": "random"}), compare("kmeans", {
                                "estimator": "KMeans", "data": "crowded", "init": "random"}, 60)]], self.folder)
        client.ask(ONE, "one-x/1/1", {})
        self.assertEqual(scoring.asked_calls(client, "one-x/", code), [
            {"program": "kmeans", "arguments": ["n_init", "other"], "foreign": ["n_init", "other"]},
            {"program": "other", "arguments": ["init"], "foreign": []},
            {"program": "kmeans", "arguments": ["estimator", "init"], "foreign": []}])

    @NEEDS_GRAPH
    def test_both_graphs_run_and_go_on(self):
        chosen = questions.load_questions()[:2]
        with mock.patch.object(tasks, "load_questions", return_value=chosen), mock.patch.object(
                tasks, "Comparer", lambda folder: Comparer(folder, self.side)):
            client = Scripted(self.reply, self.folder)
            tasks.agents(client, "f", self.folder)
            before = len(client.requests)
            tasks.agents(client, "f", self.folder)
        self.assertEqual(len(client.requests), before)
        for system in (ONE, TWO):
            saved = tasks.saved_agent(system, "f", self.folder)
            self.assertEqual(list(saved), [item.id for item in chosen])

    @NEEDS_GRAPH
    def test_the_practice_shows_the_steps(self):
        with redirect_stdout(io.StringIO()) as shown, mock.patch.object(
                tasks, "Comparer", lambda folder: Comparer(folder, self.side)):
            client = Scripted([answer(UNKNOWN)], self.folder, limits=rules.LIMITS, total=rules.TOTAL)
            tasks.practice(client, ["q01"], self.folder)
        found = json.loads(shown.getvalue())
        self.assertEqual((found["id"], found["right"], found["verdict"]), ("q01", UNKNOWN, UNKNOWN))
        self.assertEqual(client.used(), {"practice": 1})


class ResultTests(unittest.TestCase):
    def test_the_published_numbers_follow_from_the_rows(self):
        if not rules.RESULTS.is_file():
            self.skipTest("The study has no score yet.")
        found = json.loads(rules.RESULTS.read_text(encoding="utf-8"))
        self.assertEqual(scoring.recounted(found), {name: found[name] for name in ("systems", "pairs", "rules")})
        self.assertGreater(found["first_request_at"], found["frozen_at"])
        self.assertLessEqual(found["requests"]["sent"], rules.TOTAL)


if __name__ == "__main__":
    unittest.main()
