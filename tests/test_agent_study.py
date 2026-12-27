"""The study of the agent with scripted answers and invented results. No test uses the network, a key or a real run."""

from __future__ import annotations

import ast
from collections import Counter
from importlib.util import find_spec
import io
import json
from pathlib import Path
import random
import re
import tempfile
import unittest
from unittest import mock

from devresolve.agent import plain
from devresolve.agent.answers import SAME, UNKNOWN, VERDICTS
from devresolve.agent.comparing import Comparer
from devresolve.agent.loop import PROMPT, PROMPTS
from devresolve.agent.programs import PROGRAMS
from devresolve.agent.scripted import Scripted, answer, compare
from devresolve.catalog.loader import DATA, load_run
from devresolve.contracts import ROOT
from devresolve.extraction.prompts import load_prompt
from devresolve.registry.published import PublishedRun
from devresolve.registry.recount import CONFIRMED, CONTRADICTED, Recount
from devresolve.registry.store import read_record
from devresolve.verifier.runner import Side
from evals.agent_study import fixed_order, questions, rules, scoring, tasks
from evals.agent_study.__main__ import main
from evals.agent_study.fixed_order import CHANGES, FAILS
from evals.agent_study.page import CAUSES, CAUSES_FILE, corrected, render
from evals.benchmark.schema import giveaways
from evals.hosted_study import rules as earlier
from evals.hosted_study.client import Stop
from evals.retrieval_study.corpus import CORPUS

ENVIRONMENT = {"python": "3.12.0", "numpy": "1", "scipy": "1", "joblib": "1", "threadpoolctl": "1", "platform": "win32"}
WHEN = "2026-12-27T00:00:00Z"
NEEDS_GRAPH = unittest.skipUnless(find_spec("langgraph") and find_spec("langgraph.checkpoint.sqlite"),
                                  "langgraph is not installed in this environment")
NEEDS_PASSAGES = unittest.skipUnless(CORPUS.is_file(), "the passages are not built on this computer")


def side(version, program, inputs, seeds, _):
    """An invented result: a call with `squared` fails, one with `tol` stays the same, every other one changes."""
    known = {"environment": {**ENVIRONMENT, "scikit_learn": version}}
    if "squared" in inputs and version == "1.8.0":
        return Side(**known, result={"outcome": "error", "warnings": [], "data": "d", "error": {
            "type": "TypeError", "bases": [], "message": "unexpected keyword"}})
    shift = 5.0 if version == "1.8.0" and "tol" not in inputs else 0.0
    item = ({"kind": "samples", "values": [seed + shift for seed in seeds]} if seeds else
            {"kind": "scalar", "type": "float", "value": 1.0 + shift})
    return Side(**known, result={"outcome": "value", "warnings": [], "data": "d", "observations": {"x": item}})


class QuestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions, cls.answers = questions.load_questions(), questions.load_answers()

    def test_the_counts_and_the_families(self):
        self.assertEqual(Counter(item.answer for item in self.answers.values()), questions.COUNTS)
        families = Counter(item.family for item in self.answers.values() if item.run_id)
        self.assertLessEqual(max(families.values()), questions.MOST_OF_A_FAMILY)
        self.assertFalse(set(families) & questions.PRACTICE_FAMILIES)
        self.assertEqual([item.id for item in self.questions], list(self.answers))

    def test_two_from_a_family_cannot_give_the_counts(self):
        families = {item.family for found in questions.pool().values() for item in found}
        self.assertLess(2 * len(families), sum(questions.COUNTS[name] for name in questions.DRAWN))
        with mock.patch.multiple(questions, MOST_OF_A_FAMILY=2, TRIES=20), self.assertRaises(questions.QuestionError):
            questions.draw(questions.pool(), random.Random(1))

    def test_the_seed_gives_the_saved_questions_again(self):
        found, answers = questions.made()
        self.assertEqual((found.questions, answers.answers), (self.questions, self.answers))
        self.assertNotEqual(questions.made(questions.SEED + 1)[1].answers, answers.answers)

    def test_every_right_answer_is_the_verdict_of_its_run(self):
        for item in self.answers.values():
            if item.run_id is None:
                self.assertEqual((item.answer, item.program), (UNKNOWN, None))
                self.assertFalse([name for name in PROGRAMS if item.called in fixed_order.names_of(name)])
                continue
            run = load_run(DATA / "runs", item.run_id)
            self.assertEqual(run.prior_inputs, run.target_inputs)
            self.assertEqual((run.fixture, run.prior_inputs, len(run.seeds)), (item.program, item.inputs, item.seeds))
            self.assertEqual(questions.ANSWER_OF[run.verdict], item.answer)
            self.assertEqual(run.seeds, tuple(range(item.seeds)))

    def test_the_one_wrong_answer_of_our_list_is_named(self):
        """0 == False in Python, so the draw took a run whose call was repaired on 1.8.0. The frozen list stays."""
        if not CAUSES_FILE.is_file():
            self.skipTest("The study has no score yet.")
        repairs = json.loads(CAUSES_FILE.read_text(encoding="utf-8"))["wrong_in_our_list"]
        runs = {name: load_run(DATA / "runs", item.run_id) for name, item in questions.load_answers().items() if item.run_id}
        other_call = {name for name, run in runs.items()
                      if json.dumps(run.prior_inputs, sort_keys=True) != json.dumps(run.target_inputs, sort_keys=True)}
        self.assertEqual(set(repairs), other_call)
        for name, item in repairs.items():
            proof, given = load_run(DATA / "runs", item["run_id"]), runs[name].prior_inputs
            self.assertEqual(json.dumps(proof.prior_inputs, sort_keys=True), json.dumps(proof.target_inputs, sort_keys=True))
            self.assertLessEqual({(key, repr(value)) for key, value in proof.prior_inputs.items()},
                                 {(key, repr(value)) for key, value in given.items()})
            self.assertEqual(questions.ANSWER_OF[proof.verdict], item["right_answer"])

    def test_no_run_and_no_call_on_the_same_data_twice(self):
        rows = [item for item in self.answers.values() if item.run_id]
        self.assertEqual(len({item.run_id for item in rows}), 21)
        calls = [questions.Candidate(load_run(DATA / "runs", item.run_id), "f", "a").same_call for item in rows]
        self.assertEqual(len(set(calls)), 21)
        self.assertEqual(len({item.text for item in self.questions}), 24)

    def test_two_programs_with_the_same_call_and_data_are_one(self):
        """sgd and the noisy table of sgd-schedules make the same rows for the classifier."""
        pair = [questions.Candidate(load_run(DATA / "runs", name), "f", "a")
                for name in ("eafa3f584c174e6a", "f97a44250ad79780")]
        self.assertNotEqual(pair[0].run.fixture, pair[1].run.fixture)
        self.assertEqual(pair[0].same_call, pair[1].same_call)

    def test_the_code_has_exactly_the_arguments_of_the_run(self):
        # What the program always sets, and what the code says in another way than the input.
        set_by_program = {"n_clusters", "random_state", "n_estimators", "compute_distances", "sample_weight"}
        for found in questions.pool().values():
            for item in found:
                shown, inputs = questions.shown(item.run, "q01"), dict(item.run.prior_inputs)
                name, given = fixed_order.read_call(shown.code)
                self.assertEqual(name, questions.called(item.run.fixture, inputs))
                hidden = {"data", "estimator", "call", "weighted"}
                wanted = {key: (type(value), value) for key, value in inputs.items() if key not in hidden}
                self.assertEqual({key: (type(value), value) for key, value in given.items()
                                  if key in wanted or key not in set_by_program}, wanted)
                self.assertEqual("sample_weight" in shown.code, bool(inputs.get("weighted")))

    def test_no_question_names_a_program_a_data_option_or_the_answer(self):
        options = {value for known in PROGRAMS.values() if "data" in known.inputs for value in known.inputs["data"].values}
        shipped = {"digits", "diabetes", "breast_cancer"}
        every = [questions.shown(item.run, "q01") for found in questions.pool().values() for item in found]
        for item in (*every, *self.questions):
            words = set(re.findall(r"[A-Za-z_]+", item.text))
            self.assertFalse(words & (options - shipped), item.id)
            for name in (*PROGRAMS, *VERDICTS, *questions.ANSWER_OF):
                self.assertIsNone(re.search(rf"(?<![A-Za-z_-]){re.escape(name)}(?![A-Za-z_-])", item.text), name)
            self.assertFalse(giveaways(" ".join((item.code, item.data, item.repeats, item.looked_at))))

    def test_no_system_reads_the_right_answers(self):
        for name in ("tasks.py", "fixed_order.py", "__main__.py"):
            text = (rules.HERE / name).read_text(encoding="utf-8")
            self.assertNotRegex(text, r"load_answers|answers\.json|ANSWERS|run_id")
        for path in (ROOT / "src" / "devresolve" / "agent").glob("*.py"):
            self.assertNotIn("agent_study", path.read_text(encoding="utf-8"))


class PromptTests(unittest.TestCase):
    def test_the_judge_prompt_is_the_earlier_one_and_one_paragraph(self):
        before, now = earlier.prompt().text, rules.prompt(rules.JUDGE).text
        self.assertTrue(now.startswith(before.rstrip("\n") + "\n\n"))
        self.assertEqual(len(now.removeprefix(before.rstrip("\n")).strip().splitlines()), 1)

    def test_the_three_prompts_share_the_task_the_verdicts_and_the_form(self):
        agent = load_prompt(PROMPT, PROMPTS).text.splitlines()
        shared = [agent[0], *(line for line in agent if line.startswith(tuple(f'- "{name}"' for name in VERDICTS[:3]))),
                  "The answer is one JSON object and nothing else:", "The verdict is exactly one of these:"]
        self.assertEqual(len(shared), 6)
        for name in (rules.ALONE, rules.DOCUMENTS):
            lines = rules.prompt(name).text.splitlines()
            for line in shared:
                self.assertIn(line, lines)
            self.assertIn(f'- "{UNKNOWN}": ', "\n".join(lines))

    def test_the_practice_does_not_touch_the_test(self):
        content = json.loads(rules.PRACTICE.read_text(encoding="utf-8"))
        used = {item.called for item in questions.load_answers().values()}
        asked = Counter()
        for system in ("alone", "documents", "agent", "rival"):
            for item, wanted in rules.practice_questions(system):
                self.assertIn(wanted, VERDICTS)
                self.assertNotIn(fixed_order.read_call(item.code)[0], used)
                asked[system] += 1
        study = " ".join(case.old.call + case.new.call for _, case in rules.judged())
        for item in content["edits"]:
            rules.practice_view(item)
            self.assertNotIn(item["old"]["call"].partition("(")[0], study)
        self.assertEqual(asked["alone"] + asked["documents"] + len(content["edits"]) + 3 * asked["agent"],
                         rules.LIMITS["practice"])


@NEEDS_PASSAGES
class RequestTests(unittest.TestCase):
    def test_only_the_question_is_sent_to_the_model_alone(self):
        for item in questions.load_questions():
            body = rules.alone_request(item)
            self.assertEqual(json.loads(body["contents"][0]["parts"][0]["text"]), {"question": item.text})
            self.assertNotIn("tools", body)

    def test_five_passages_for_each_version_and_none_of_the_other(self):
        found = rules.documentation()
        for item in questions.load_questions():
            given = json.loads(rules.documents_request(item, found)["contents"][0]["parts"][0]["text"])
            self.assertEqual(given["question"], item.text)
            self.assertEqual({name: len(rows) for name, rows in given["documentation"].items()}, {"1.3.2": 5, "1.8.0": 5})
            self.assertFalse([row for row in given["documentation"]["1.3.2"] if not row["id"].startswith("1.3.2/")])
            self.assertFalse([row for row in given["documentation"]["1.8.0"] if row["id"].startswith("1.3.2/")])

    def test_the_judge_request_is_the_earlier_one_with_passages(self):
        found = rules.documentation()
        cases = rules.judged()
        self.assertEqual(len(cases), 71)
        for _, case in cases:
            before, now = earlier.judge_request(case.view()), rules.judge_request(case.view(), found)
            shown = json.loads(now["contents"][0]["parts"][0]["text"])
            self.assertEqual([len(rows) for rows in shown.pop("documentation").values()], [5, 5])
            self.assertEqual(shown, json.loads(before["contents"][0]["parts"][0]["text"]))
            self.assertEqual(now["generationConfig"], before["generationConfig"])


class FixedOrderTests(unittest.TestCase):
    def test_the_first_program_that_takes_the_name_and_the_arguments_of_the_code(self):
        code = ("from sklearn.linear_model import SGDClassifier\n\n"
                'model = SGDClassifier(tol=None, max_iter=limit, learning_rate="adaptive", random_state=seed).fit(X, y)')
        found = fixed_order.compared(code, Comparer(side=side))
        # adaptive is no value of this program, and limit does not stand in the code.
        self.assertEqual((found["comparison"]["program"], found["comparison"]["inputs"], found["comparison"]["seeds"]),
                         ("sgd", {"estimator": "SGDClassifier", "tol": None}, 60))
        self.assertEqual(found["verdict"], SAME)
        self.assertEqual(fixed_order.compared(code, Comparer(side=side), literally=True)["verdict"], CHANGES)

    def test_a_needed_input_gets_its_first_value(self):
        self.assertEqual(fixed_order.inputs_for("kmeans", "KMeans", {"n_clusters": 3, "init": "random"}),
                         {"estimator": "KMeans", "data": "separated", "init": "random"})
        # True is no 1 here, as everywhere in the verifier.
        self.assertEqual(fixed_order.inputs_for("mds", "MDS", {"metric": 1}), {})

    def test_the_answer_follows_from_the_result(self):
        value, error, late = {"values": {}}, {"error": {}}, {"problem": "timeout"}
        for agree, old, new, wanted in (
                ("no", value, error, FAILS), ("no", error, value, CHANGES), ("no", value, value, CHANGES),
                ("yes", value, value, SAME), ("yes", error, error, SAME), ("by_chance", value, value, UNKNOWN),
                ("not_decided", late, error, UNKNOWN), ("not_decided", value, late, UNKNOWN)):
            self.assertEqual(fixed_order.verdict_of({"agree": agree, "1.3.2": old, "1.8.0": new}), wanted)

    def test_a_name_without_a_program_cannot_be_answered(self):
        for code in ("from sklearn.decomposition import PCA\nPCA().fit(X)", "print(1)"):
            self.assertEqual(fixed_order.compared(code, Comparer(side=side)), {"verdict": UNKNOWN, "comparison": None})


class FreezeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "freeze.json"

    def test_the_limits_are_the_ordered_ones(self):
        self.assertEqual((sum(rules.LIMITS.values()), rules.TOTAL), (250, 250))
        self.assertEqual(rules.LIMITS["agent"], 24 * rules.AGENT_LIMITS["requests"])
        self.assertEqual(rules.AGENT_LIMITS, {"requests": 4, "tool_calls": 6, "comparisons": 3, "seconds": 120.0})

    @NEEDS_PASSAGES
    def test_a_change_after_the_freeze_is_named(self):
        rules.freeze(self.path)
        with self.assertRaises(rules.StudyError):
            rules.freeze(self.path)
        rules.frozen(self.path)
        with mock.patch.object(rules, "FLOOR", {"right_at_least": 1, "dangerous_at_most": 9}), self.assertRaisesRegex(
                rules.StudyError, "floor"):
            rules.frozen(self.path)
        for name in ("src/devresolve/agent/loop.py", "evals/agent_study/scoring.py", "src/devresolve/verifier/rules.py"):
            self.assertIn(name, rules.code_names())

    def test_no_counted_request_without_a_freeze_in_a_commit(self):
        # The path is a default of the function, so it is replaced there. Then the test also works after the freeze.
        with mock.patch.object(rules.frozen, "__defaults__", (self.path,)), mock.patch(
                "sys.stderr", new_callable=io.StringIO) as shown, mock.patch(
                "evals.agent_study.__main__.connected", side_effect=AssertionError):
            self.assertEqual(main(["run", "alone", "--billing-is-off"]), 2)
            self.assertEqual(main(["rival"]), 2)
        self.assertIn("not frozen", shown.getvalue())
        with self.assertRaises(rules.StudyError):
            rules.require_commit(["evals/agent_study/no-such-file.json"])

    def test_the_owner_has_to_say_that_billing_is_off(self):
        for command in ("practice", "run"):
            with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                main([command])

    @NEEDS_PASSAGES
    def test_the_tracked_files_fit_the_freeze(self):
        if not rules.FREEZE.is_file():
            self.skipTest("the study is not frozen yet")
        rules.frozen()


@NEEDS_PASSAGES
class StudyTests(unittest.TestCase):
    """A whole study with scripted answers, from the first request to the page."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.answers = questions.load_answers()
        self.by_text = {item.text: item for item in questions.load_questions()}

    def reply(self, body):
        """Alone: always the same. With documents: a false quote. The agent: its program, then the right answer, with
        one dangerous error and one answer in another form."""
        text = json.loads(body["contents"][0]["parts"][0]["text"])
        if "old_code" in text:
            return '{"reason": "Hidden words.", "answer": "preserved"}'
        item = self.by_text[text["question"]]
        truth = self.answers[item.id]
        if "documentation" in text:
            passage = text["documentation"]["1.8.0"][0]
            good = (passage["id"], " ".join(passage["text"].split()[:4]))
            return answer(CHANGES, "Hidden words.", quotes=[good, (passage["id"], "never written there")])
        if "tools" not in body:
            return answer(SAME, "Hidden words.")
        if len(body["contents"]) == 1 and truth.program:
            return [compare(truth.program, truth.inputs, max(truth.seeds, 0))]
        if item.id == self.wrong:
            return answer(SAME, "Hidden words.")
        if item.id == self.unusable:
            return "no object"
        ids = [part["functionResponse"]["response"]["id"] for turn in body["contents"] for part in turn["parts"]
               if "functionResponse" in part]
        return answer(truth.answer, "Hidden words.", comparisons=ids)

    def ask_everything(self):
        known = [name for name, item in self.answers.items() if item.answer == CHANGES and "tol" not in item.inputs]
        self.wrong, self.unusable = known[:2]
        client = Scripted(self.reply, self.folder)
        tasks.alone(client)
        tasks.documents(client)
        tasks.judge(client)

        def one_agent(client, item, thread, folder, task):
            return plain.run_question(item.text, thread=thread, model=client, documentation=rules.documentation(),
                                      comparer=Comparer(folder / "agent", side), task=task)
        sent = []
        with mock.patch.object(tasks, "one_agent", one_agent), mock.patch.object(tasks, "require_graph"):
            tasks.agent(client, "f", self.folder, sent.append)
            before = len(client.requests)
            # A later start asks nothing twice.
            tasks.agent(client, "f", self.folder, sent.append)
            tasks.alone(client)
        self.assertEqual((len(client.requests), len(sent)), (before, 24))
        # The real order must not answer these questions before the freeze, so a stand-in gives one and the same answer.
        row = {"verdict": CHANGES, "comparison": None, "searches": [], "seconds": 1.0,
               "literally": {"verdict": SAME, "comparison": None}}
        with mock.patch.object(tasks.fixed_order, "answer", return_value=row):
            self.assertEqual(tasks.rival("f", self.folder), 24)
            with self.assertRaises(rules.StudyError):
                tasks.rival("f", self.folder)
        return client

    def scored(self):
        paths = [self.folder / name for name in (
            "results.json", "example.json", "example_with_program.json", "failure.json")]
        with mock.patch.object(scoring, "frozen", return_value=(WHEN, "f")):
            found = scoring.score(self.folder / "records.json", self.folder, *paths)
            with self.assertRaises(rules.StudyError):
                scoring.score(None, self.folder, *paths)
        return found

    def test_a_whole_study(self):
        client = self.ask_everything()
        found = self.scored()
        systems = found["systems"]
        alone, documents, agent = (systems[name] for name in (
            scoring.ALONE_SYSTEM, scoring.DOCUMENTS_SYSTEM, scoring.AGENT))
        self.assertEqual((alone["right"]["count"], alone["dangerous"]["count"]), ([5, 24], [16, 16]))
        self.assertNotIn("supported", alone)
        self.assertEqual((documents["right"]["count"], documents["exact_quotes"]["count"],
                          documents["supported"]["count"], documents["guessed"]["count"]),
                         ([10, 24], [24, 48], [0, 24], [3, 3]))
        self.assertEqual((agent["right"]["count"], agent["dangerous"]["count"], agent["unusable"]["count"]),
                         ([22, 24], [1, 16], [1, 24]))
        self.assertEqual((agent["fitting_program"]["count"], agent["same_run"]["count"]), ([21, 21], [21, 21]))
        # One request for an open question, two for the others, four when no answer could be read.
        self.assertEqual(agent["requests"], 3 + 2 * 20 + 4)
        self.assertEqual(found["requests"]["sent"], len(client.requests))
        low, high = agent["right"]["interval"]
        self.assertTrue(0.7 < low < 22 / 24 < high < 1)
        floor = found["floor"]
        self.assertEqual((floor["right"], floor["dangerous"]), ([22, 24], [1, 16]))
        self.assertTrue(floor["met"])
        self.assertEqual((floor["fixed_order_right"], systems[scoring.RIVAL]["fitting_program"]["count"]),
                         ([10, 24], [0, 21]))
        self.assertEqual(found["fixed_order_without_arguments"]["dangerous"]["count"], [16, 16])
        judge = found["judge"]
        self.assertEqual(judge["together"][scoring.WITH_DOCUMENTS]["false_acceptance"]["count"], [33, 33])
        self.assertEqual(judge["together"][scoring.BEST]["false_acceptance"]["count"], [0, 33])
        self.assertEqual(judge["together"][scoring.EARLIER]["false_acceptance"]["count"], [12, 33])
        self.assertEqual(sum(judge["paired"].values()), 71)
        text = (self.folder / "results.json").read_text(encoding="ascii")
        self.assertNotIn("Hidden words", text)
        self.assertNotIn("Signature", text)
        self.examples()
        self.page(found)
        self.recount()

    def examples(self):
        example, compared, failure = (json.loads((self.folder / f"{name}.json").read_text(encoding="ascii"))
                                      for name in ("example", "example_with_program", "failure"))
        answers = questions.load_answers()
        first = next(name for name, item in answers.items() if item.program)
        self.assertEqual((compared["question"]["id"], rules.EXAMPLE_WITH_PROGRAM), (first, first))
        self.assertEqual(rules.EXAMPLE_QUESTION, next(iter(answers)))
        self.assertEqual((example["question"]["id"], example["saved"], failure["right"]),
                         (rules.EXAMPLE_QUESTION, True, False))
        self.assertEqual(failure["question"]["id"], min(self.wrong, self.unusable))
        self.assertEqual({"1.3.2", "1.8.0"} - set(failure["comparisons"][0]), set())
        for content in (example, compared, failure):
            self.assertNotIn("scripted-thought-signature", json.dumps(content))

    def page(self, found):
        plain_page = render(found)
        self.assertIn("**The floor is met.**", plain_page)
        self.assertIn("not sorted yet", plain_page)
        causes = {"note": "Sorted by hand.", "cases": {self.wrong: CAUSES[3], self.unusable: CAUSES[4]}}
        self.assertIn("| reading the result | 1 |", render(found, causes))
        # An answer of our own list that was wrong: it needs no cause, and the counts with it repaired stand apart.
        given = next(row["verdict"] for row in found["runs"][found["systems"][scoring.AGENT]["run_id"]]["cases"]
                     if row["question"] == self.wrong)
        repairs = {self.wrong: {"right_answer": given, "run_id": "0" * 16, "note": "Our mistake."}}
        repaired = render(found, {"note": "", "cases": {self.unusable: CAUSES[4]}, "wrong_in_our_list": repairs})
        self.assertIn("our list is wrong", repaired)
        self.assertEqual(corrected(found, repairs)[scoring.AGENT]["right"][0],
                         found["systems"][scoring.AGENT]["right"]["count"][0] + 1)
        self.assertIn(plain_page.split("## Wrong answers")[0], repaired)
        for bad in ({self.wrong: CAUSES[0]}, {self.wrong: "bad luck", self.unusable: CAUSES[0]}):
            with self.assertRaises(rules.StudyError):
                render(found, {"note": "", "cases": bad})

    def recount(self):
        """Every number of a record can be counted again from results.json, and a wrong one is found."""
        records = json.loads((self.folder / "records.json").read_text(encoding="utf-8"))
        self.assertEqual({item["system"] for item in records}, set(scoring.SYSTEMS))
        with mock.patch.object(scoring, "RESULTS", self.folder / "results.json"):
            for content in records:
                run = read_record(content, "The run")
                published = PublishedRun.model_validate_json(json.dumps({
                    **{key: value for key, value in content.items() if key not in ("record_version", "cases")},
                    "data_name": run.configuration["data_name"], "cases": len(run.cases), "metrics_left_out": 0}))
                data, numbers = scoring.recounted(run.run_id, [(item.name, item.slice) for item in run.metrics])
                check = Recount()
                self.assertEqual(check.numbers(published), (data, numbers))
                with mock.patch.object(check, "numbers", return_value=(data, numbers)):
                    self.assertEqual({check.check(published, item)["status"] for item in run.metrics}, {CONFIRMED})
                    wrong = run.metrics[0].model_copy(update={"denominator": run.metrics[0].denominator + 1})
                    self.assertEqual(check.check(published, wrong)["status"], CONTRADICTED)
        self.assertIsNone(scoring.recounted("0" * 16, []))

    def test_a_missing_answer_stops_the_score(self):
        client = Scripted([answer(SAME)] * 3, self.folder)
        for item in questions.load_questions()[:3]:
            client.ask("alone", f"alone/{item.id}", rules.alone_request(item))
        with mock.patch.object(scoring, "frozen", return_value=(WHEN, "f")), self.assertRaises(rules.StudyError):
            scoring.score(None, self.folder, self.folder / "r.json", self.folder / "e.json", self.folder / "p.json",
                          self.folder / "f.json")
        self.assertFalse((self.folder / "r.json").exists())

    def test_the_limit_of_a_task_stops_before_a_request(self):
        client = Scripted(lambda _: answer(SAME), self.folder, limits={**rules.LIMITS, "alone": 2}, total=rules.TOTAL)
        with self.assertRaises(Stop):
            tasks.alone(client)
        self.assertEqual(len(client.requests), 2)

    def test_a_tie_goes_to_the_fixed_order(self):
        def rows(right, dangerous=0):
            return [{"family": "f", "values": {"right": int(number < right), "dangerous": int(number < dangerous)}}
                    for number in range(24)]
        for agent, rival, wanted in (
                (rows(20), rows(19), (True, scoring.AGENT)), (rows(20), rows(20), (True, scoring.RIVAL)),
                (rows(17), rows(3), (False, scoring.RIVAL)), (rows(20), rows(21), (False, scoring.RIVAL)),
                (rows(24, 2), rows(3), (False, scoring.RIVAL))):
            found = scoring.floor(agent, rival)
            self.assertEqual((found["met"], found["first_choice"]), wanted)

    @NEEDS_GRAPH
    def test_the_graph_goes_on_after_a_crash_and_sends_nothing_twice(self):
        self.wrong = self.unusable = None
        first = questions.load_questions()[:3]

        def reply(body):
            if len(client.requests) == crash:
                raise KeyboardInterrupt
            return self.reply(body)
        with mock.patch.object(tasks, "load_questions", return_value=first), mock.patch.object(
                tasks, "comparer", lambda folder: Comparer(folder, side)):
            for crash in (3, 0):
                client = Scripted(reply, self.folder)
                if crash:
                    with self.assertRaises(KeyboardInterrupt):
                        tasks.agent(client, "f", self.folder)
                    self.assertEqual(list(tasks.saved_agent("f", self.folder)), ["q01"])
                else:
                    tasks.agent(client, "f", self.folder)
        saved = tasks.saved_agent("f", self.folder)
        self.assertEqual([saved[item.id]["answer"]["verdict"] for item in first],
                         [self.answers[item.id].answer for item in first])
        # 1, 2 and 1 requests, and one more for the reply that never came.
        self.assertEqual(client.used(), {"agent": 4, "reserve": 1})
        self.assertEqual(saved["q02"]["repeats"], 1)
        self.assertNotIn("scripted-thought-signature", (self.folder / tasks.AGENT_FILE).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
