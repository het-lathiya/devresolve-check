"""The study of a hosted model with a stand-in for the service. No test uses the network or a key."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from urllib.error import HTTPError, URLError

from devresolve.changelog.dataset import load_entries
from devresolve.contracts import ROOT
from devresolve.local_model import prompts
from devresolve.registry.published import PublishedRun
from devresolve.registry.recount import CONFIRMED, CONTRADICTED, Recount
from devresolve.search.verifier import Checked
from evals.hosted_study import client as sending, rules, scoring, tasks
from evals.hosted_study.__main__ import main
from evals.hosted_study.client import LIMITS, MODEL, TOTAL, URL, Client, NoAnswer, Stop, alone, service
from evals.hosted_study.page import render

CANARY = "canary-key-that-must-stay-in-one-header"
BODY = {"contents": []}


def reply(text: str = '{"reason": "Same.", "answer": "preserved"}', **changes) -> tuple[int, bytes]:
    return 200, json.dumps({
        "modelVersion": MODEL, "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 3},
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}], **changes}).encode()


def limit(name: str) -> tuple[int, bytes]:
    return 429, json.dumps({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [
        {"violations": [{"quotaId": name}]}, {"retryDelay": "7s"}]}}).encode()


class Service:
    """Prewritten replies. The last one is given again and again."""

    def __init__(self, *replies):
        self.replies, self.bodies = list(replies), []

    def __call__(self, body: bytes) -> tuple[int, bytes]:
        self.bodies.append(json.loads(body))
        found = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(found):
            found = found(self.bodies[-1])
        if isinstance(found, BaseException):
            raise found
        return found


class StudyCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.now, self.slept = Path(folder.name), 1_798_300_000.0, []

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def client(self, *replies):
        self.service = Service(*(replies or (reply(),)))
        return Client(self.service, self.folder, clock=lambda: self.now, sleep=self.sleep)


class CounterTests(StudyCase):
    def test_a_request_is_in_the_file_before_it_is_sent(self):
        seen = []

        def look(_):
            seen.append(len(json.loads((self.folder / "requests.json").read_text())))
            return reply()
        client = self.client(look)
        client.ask("judge", "a", BODY)
        client.ask("judge", "b", BODY)
        self.assertEqual(seen, [1, 2])

    def test_the_limits_stop_before_a_request(self):
        self.assertEqual((sum(LIMITS.values()), TOTAL), (270, 270))
        client = self.client()
        with mock.patch.dict(sending.LIMITS, {"judge": 2}):
            for name in "ab":
                client.ask("judge", name, BODY)
            with self.assertRaises(Stop):
                client.ask("judge", "c", BODY)
        with mock.patch.object(sending, "TOTAL", 2), self.assertRaises(Stop):
            self.client().ask("notes", "d", BODY)
        self.assertEqual(len(json.loads((self.folder / "requests.json").read_text())), 2)

    def test_at_most_ten_requests_a_minute_also_after_a_new_start(self):
        for start in range(3):
            client = self.client()
            for name in range(7):
                client.ask("judge", f"{start}-{name}", BODY)
        times = [item["time"] for item in client.requests]
        self.assertTrue(all(late - early > 60 for early, late in zip(times, times[10:])))

    def test_a_later_start_asks_nothing_twice(self):
        self.client().ask("judge", "a", BODY)
        client = self.client()
        self.assertEqual(client.ask("judge", "a", BODY)["text"], json.loads(reply()[1])["candidates"][0]["content"][
            "parts"][0]["text"])
        self.assertEqual(self.service.bodies, [])
        with self.assertRaises(Stop):
            client.ask("judge", "a", {"contents": ["another question"]})

    def test_a_failure_is_asked_again_from_the_reserve(self):
        client = self.client(NoAnswer("timeout"), limit("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"), reply())
        self.assertEqual(client.ask("judge", "a", BODY)["status"], "answered")
        self.assertEqual(client.used(), {"judge": 1, "reserve": 2})
        self.assertIn(8.0, self.slept)
        self.client(NoAnswer("no_connection")).ask("judge", "b", BODY)
        self.assertEqual(len(self.service.bodies), sending.TRIES)

    def test_a_request_that_a_crash_cut_off_stays_counted(self):
        with self.assertRaises(KeyboardInterrupt):
            self.client(KeyboardInterrupt()).ask("judge", "a", BODY)
        client = self.client()
        client.ask("judge", "a", BODY)
        self.assertEqual(client.used(), {"judge": 1, "reserve": 1})

    def test_the_daily_limit_stops_and_says_when_to_go_on(self):
        with self.assertRaisesRegex(Stop, r"Go on after \d{4}-\d\d-\d\d 08:00 UTC"):
            self.client(limit("GenerateRequestsPerDayPerProjectPerModel-FreeTier")).ask("judge", "a", BODY)
        with self.assertRaises(Stop):
            self.client().ask("judge", "a", BODY)
        self.assertEqual(self.service.bodies, [])
        self.now += 86_400
        self.assertEqual(self.client().ask("judge", "a", BODY)["status"], "answered")

    def test_another_model_stops_this_start_and_every_later_one(self):
        for name in ("gemini-3.5-flash", f"{MODEL}-preview-09-2026", None):
            self.assertEqual(sending.read_answer(reply(modelVersion=name)[1])["status"], "wrong_model")
        self.assertEqual(sending.read_answer(reply(modelVersion=f"{MODEL}-001")[1])["status"], "answered")
        with self.assertRaises(Stop):
            self.client(reply(modelVersion="gemini-3.5-flash")).ask("judge", "a", BODY)
        with self.assertRaises(Stop):
            self.client().ask("judge", "b", BODY)
        self.assertEqual(self.service.bodies, [])

    def test_one_process_at_a_time_and_no_answers_without_their_counter(self):
        with alone(self.folder), self.assertRaises(Stop), alone(self.folder):
            pass
        self.client().ask("judge", "a", BODY)
        (self.folder / "requests.json").unlink()
        with self.assertRaises(Stop):
            self.client()


class KeyTests(StudyCase):
    class Opener:
        def __init__(self, result):
            self.result, self.requests = result, []

        def open(self, request, timeout):
            self.requests.append((request, timeout))
            result = self.result()
            if isinstance(result, Exception):
                raise result
            answer = io.BytesIO(result[1])
            answer.status = result[0]
            return answer

    def test_the_key_is_in_one_header_and_in_nothing_that_is_written(self):
        def refused(status):
            return HTTPError(URL, status, CANARY, {}, io.BytesIO(CANARY.encode()))
        results = (reply, lambda: refused(500), lambda: URLError(CANARY), lambda: OSError(CANARY),
                   lambda: refused(403))
        for number, result in enumerate(results):
            opener = self.Opener(result)
            client = Client(service(CANARY, opener), self.folder, clock=lambda: self.now, sleep=self.sleep)
            try:
                client.ask("judge", str(number), BODY)
            except Stop as error:
                self.assertNotIn(CANARY, str(error))
            for request, timeout in opener.requests:
                self.assertEqual((request.full_url, timeout), (URL, sending.SECONDS))
                self.assertNotIn(CANARY.encode(), request.data)
                self.assertEqual([name for name, value in request.header_items() if CANARY in value],
                                 ["X-goog-api-key"])
        for path in self.folder.iterdir():
            self.assertNotIn(CANARY, path.read_text(encoding="utf-8"))

    def test_ready_says_only_yes_or_no(self):
        for key, expected in ((CANARY, "yes\n"), ("", "no\n")):
            with mock.patch.dict("os.environ", {}), mock.patch.object(
                    sending, "root_environment", return_value={"GEMINI_API_KEY": key}), mock.patch(
                    "sys.stdout", new_callable=io.StringIO) as shown:
                self.assertEqual(main(["ready"]), 0)
            self.assertEqual(shown.getvalue(), expected)

    def test_the_owner_has_to_say_that_billing_is_off(self):
        for command in ("practice", "run"):
            with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                main([command])


class QuestionTests(StudyCase):
    def test_only_both_codes_and_both_versions_are_sent(self):
        client = self.client()
        tasks.judge(client)
        cases = rules.judged()
        self.assertEqual((len(cases), len(self.service.bodies)), (71, 71))
        for (_, case), body in zip(cases, self.service.bodies):
            (turn,), = [item["parts"] for item in body["contents"]]
            self.assertEqual(json.loads(turn["text"]), {
                "old_version": "1.3.2", "old_code": case.old.source, "new_version": "1.8.0",
                "new_code": case.new.source})
            text = json.dumps(body)
            for hidden in (case.id, case.intent, case.label if "_" in case.label else case.kind, *case.evidence,
                           *filter(None, [case.needs_run])):
                self.assertNotIn(json.dumps(hidden)[1:-1], text)
            self.assertEqual({key: value for key, value in body.items() if key != "contents"},
                             {key: value for key, value in self.service.bodies[0].items() if key != "contents"})

    def test_an_unusable_answer_is_not_decided_and_stays_in_the_row(self):
        bad = {"cut off": reply(candidates=[{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "{"}]}}]),
               "blocked": reply(candidates=[], promptFeedback={"blockReason": "OTHER"}),
               "no whole object": reply("I cannot say."), "another form": reply('{"answer": "maybe", "reason": "x"}'),
               "no answer: unreadable": (200, b"<html>")}
        for number, (reason, given) in enumerate(bad.items()):
            row = self.client(given).ask("judge", str(number), BODY)
            self.assertEqual(tasks.verdict(row), (None, reason))
        name = rules.OPEN
        answers = {case.id: None for case in rules.case_files()[name].cases}
        found = {(item["name"], item["slice"]): (item["numerator"], item["denominator"])
                 for item in scoring.benchmark_metrics(scoring.scored(name, answers))}
        self.assertEqual([found[key, "all"] for key in ("coverage", "correct-abstention", "error")],
                         [(0, 47), (0, 4), (51, 51)])

    def test_a_search_never_needs_more_than_seven_requests(self):
        pair = "toy-sum-of-sizes"
        look = reply('{"tool": "look_up_evidence"}')
        tries = [reply(json.dumps({"tool": "run_verifier", "rows": rows})) for rows in (2, 3, 4, 5, 6)]
        equal = lambda name, given: Checked("same_on_tested_inputs", ())
        found = tasks.search_pair(self.client(look, *tries), "search", pair, equal)
        self.assertEqual((found["state"], found["tries"], found["requests"]), ("none_found", 5, 6))
        again = tasks.search_pair(self.client(), "search", pair, equal)
        self.assertEqual((again["tries"], self.service.bodies), (5, []))
        with mock.patch.object(sending, "PAIR_LIMIT", 3):
            other = tasks.search_pair(self.client(look, *tries), "practice", pair, equal)
        self.assertEqual((other["state"], other["requests"]), ("too_many_requests", 3))

    def test_a_note_is_read_with_the_checks_of_the_local_model(self):
        note = rules.notes()[0]
        quote = note.text_without_tag.split(".")[0]
        body = json.dumps({"quote": quote, "symbols": ["cluster.Invented"], "parameters": [], "kind": None})
        found = tasks.read_note(self.client(reply(f"```json\n{body}\n```")), "notes", note)
        self.assertEqual((found["status"], found["records"]), ("valid", []))
        self.assertIn(note.text_without_tag, json.loads(self.service.bodies[0]["contents"][-1]["parts"][0]["text"])[
            "text"])

    def test_practice_uses_no_case_of_the_study(self):
        content = json.loads(rules.PRACTICE.read_text(encoding="utf-8"))
        study = [case.old.call + case.new.call for _, case in rules.judged()]
        for item in content["judge"]:
            tasks.practice_view(item)
            name = item["old"]["call"].partition("(")[0]
            self.assertFalse([text for text in study if name in text])
        self.assertLessEqual(set(content["notes"]), {entry.id for entry in load_entries(("train",))})
        self.assertFalse(set(content["notes"]) & {entry.id for entry in rules.notes()})
        self.assertNotIn(content["search"], rules.pairs())

    def test_the_search_prompt_is_the_one_of_the_local_model_and_one_sentence(self):
        own, local = tasks.search_turns(), prompts.search_turns(prompts.SEARCH)
        self.assertEqual(own[1:], local[1:])
        self.assertEqual(own[0][1].removeprefix(local[0][1].rstrip("\n")).strip(),
                         "As long as inputs are left, never stop. Try another one.")


class ScoreTests(StudyCase):
    @unittest.skipUnless((Path(__file__).resolve().parents[1] / ".git").exists(), "A record names the commit, so this needs a Git checkout.")
    def test_a_whole_study_is_counted_and_counted_again(self):
        """The stand-in calls everything preserved, so the counts are known in advance."""
        def answer(body):
            return reply('{"quote": null}') if "one release note" in json.dumps(body) else reply()
        client = self.client(answer)
        tasks.judge(client)
        tasks.repeat(client)
        tasks.read_notes(client)
        row = {"freeze": "f", "state": "none_found", "tries": 5, "undecided": 0, "verdict": None, "found": None,
               "repeated_tries": 0, "requests": 6}
        (self.folder / "search.jsonl").write_text("".join(
            json.dumps({**row, "pair": pair}) + "\n" for pair in rules.pairs()), encoding="utf-8")
        client.ask("search", "search/x/1", BODY, group="search/x")
        results = self.folder / "results.json"
        with mock.patch.object(scoring, "frozen", return_value=("2026-12-26T00:00:00Z", "f")):
            found = scoring.score(self.folder / "records.json", self.folder, results)
            with self.assertRaises(rules.StudyError):
                scoring.score(None, self.folder, results)
        together = found["judge"]["together"]["hosted-model"]
        self.assertEqual((together["false_acceptance"], together["coverage"]), ([33, 33], [64, 64]))
        self.assertFalse(found["judge"]["rule"]["candidate"])
        self.assertEqual((found["repeat"]["other_answer"], found["notes"]["rows"][-1]["rebuilt"]), (0, [0, 74]))
        self.assertEqual((found["search"]["rows"][-1]["found"], found["requests"]["sent"]), ([0, 13], 146))
        self.assertNotIn("Same.", results.read_text())
        self.assertIn("33/33", render(found, None))
        self.recount(json.loads((self.folder / "records.json").read_text()), results)

    def recount(self, records, results):
        with mock.patch.object(scoring, "RESULTS", results):
            for record in records:
                content = {key: value for key, value in record.items() if key not in ("record_version", "cases")}
                run = PublishedRun.model_validate_json(json.dumps({
                    **content, "data_name": record["configuration"]["data_name"], "cases": len(record["cases"]),
                    "metrics_left_out": 0}))
                recount = Recount()
                self.assertEqual({recount.check(run, item)["status"] for item in run.metrics}, {CONFIRMED}, run.system)
                wrong = run.metrics[0].model_copy(update={"denominator": run.metrics[0].denominator + 1})
                self.assertEqual(recount.check(run, wrong)["status"], CONTRADICTED)

    def test_the_tracked_files_fit_the_freeze(self):
        rules.frozen()


if __name__ == "__main__":
    unittest.main()
