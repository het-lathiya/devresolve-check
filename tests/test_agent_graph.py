"""The saved state, the pause and LangSmith. Needs src/devresolve/requirements-graph.txt. No key and no network."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from devresolve.agent import plain, scripted
from devresolve.agent.__main__ import main
from devresolve.agent.comparing import Comparer
from devresolve.agent.documents import Documentation
from devresolve.agent.scripted import SIGNATURE, Scripted, answer, compare, search
from devresolve.contracts import ROOT
from devresolve.registry.traces import read_traces
from devresolve.verifier.runner import stop_tree
from evals.hosted_study.client import NoAnswer, Stop

READY = all(find_spec(name) for name in ("langgraph", "langgraph.checkpoint.sqlite", "langsmith")) if find_spec(
    "langgraph") else False
if READY:
    from devresolve.agent import graph, loop, outside_trace, store

QUESTION = list(scripted.EXAMPLES)[1]
KEY = "lsv2_pt_" + "0123456789abcdef" * 2 + "_0123456789"

# A second process with the same script. It says where it is and then waits to be killed, or it goes on to the end.
CHILD = """
import json, sys, time
from pathlib import Path
from devresolve.agent import graph, loop, scripted
from devresolve.agent.comparing import Comparer
from devresolve.agent.documents import Documentation
folder, stop, question = Path(sys.argv[1]), sys.argv[2], sys.argv[3]

def wait():
    print("here", flush=True)
    time.sleep(600)

class Model(scripted.Scripted):
    def ask(self, task, key, body):
        if stop == "between steps" and key.endswith("/3"):
            wait()
        row = super().ask(task, key, body)
        if stop == "after a request" and key.endswith("/3"):
            wait()
        return row

def reply(body):
    if stop == "open request" and sum(content["role"] == "model" for content in body["contents"]) == 2:
        wait()
    return scripted.example_reply(body)

def side(version, *given):
    with (folder / "sides.txt").open("a") as stream:
        stream.write(version + chr(10))
    return scripted.prewritten_side(version, *given)

act = loop.act
def slow_act(state, **given):
    changes = act(state, **given)
    if stop == "after a comparison" and changes["comparisons"]:
        wait()
    return changes
loop.act = slow_act
result = graph.run_question(question, thread="t", model=Model(reply, folder), folder=folder,
                            documentation=Documentation(scripted.PASSAGES), comparer=Comparer(folder / "c", side))
print(json.dumps(result))
"""


def without_times(result: dict) -> dict:
    steps = [{name: value for name, value in step.items() if name not in ("seconds", "tries")} for step in result["steps"]]
    return {**{name: value for name, value in result.items() if name not in ("time", "seconds", "repeats")}, "steps": steps}


@unittest.skipUnless(READY, "Optional graph environment not installed")
class GraphCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name in ("create_connection", "getaddrinfo"):
            blocked = mock.patch.object(socket, name, side_effect=AssertionError("A test used the network."))
            blocked.start()
            self.addCleanup(blocked.stop)

    def given(self, replies=scripted.example_reply):
        self.model = Scripted(replies, self.folder)
        return {"model": self.model, "documentation": Documentation(scripted.PASSAGES), "folder": self.folder,
                "comparer": Comparer(self.folder / "c", scripted.prewritten_side)}

    def ask(self, replies=scripted.example_reply, question=QUESTION, thread="t", **options):
        return graph.run_question(question, thread=thread, **self.given(replies), **options)


class StateTests(GraphCase):
    def test_the_graph_and_the_loop_give_the_same(self):
        for number, question in enumerate(scripted.EXAMPLES):
            with self.subTest(question=question):
                found = self.ask(question=question, thread=f"t{number}")
                other = plain.run_question(question, thread=f"t{number}", model=Scripted(scripted.example_reply),
                                           documentation=Documentation(scripted.PASSAGES),
                                           comparer=Comparer(None, scripted.prewritten_side))
                self.assertEqual(without_times(found), without_times(other))

    def test_a_finished_thread_asks_nothing_again(self):
        first = self.ask()
        self.assertEqual(self.ask(), first)
        self.assertEqual(self.model.bodies, [])
        with self.assertRaises(ValueError):
            self.ask(question="Another question?")

    def test_a_stop_of_the_counter_can_go_on_later(self):
        with self.assertRaises(Stop):
            graph.run_question(QUESTION, thread="t", **{**self.given(), "model": Scripted(
                scripted.example_reply, self.folder, limits={"agent": 2}, total=9)})
        self.assertEqual(graph.listed(self.folder)[0]["status"], "unfinished")
        result = self.ask()
        self.assertEqual((result["status"], result["requests"], len(self.model.bodies)), ("answered", 4, 2))

    def test_the_state_is_plain_data(self):
        for value in ({"a": {1, 2}}, {"a": (1,)}, {1: "a"}, [Path("a")]):
            with self.assertRaises(store.NotPlain):
                store.require_plain(value)
        with mock.patch.object(loop, "review", return_value={"problems": Path("x")}), self.assertRaises(store.NotPlain):
            self.ask()

    def test_no_pickle_and_no_foreign_class(self):
        class Own:
            pass
        serializer = store.serializer()
        with self.assertRaises(Exception):
            serializer.dumps_typed({"a": Own()})
        # A class that a changed file names is not imported. It comes back as data.
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
        from devresolve.search.session import Budget
        saved = JsonPlusSerializer(allowed_msgpack_modules=True).dumps_typed(Budget(runs=3))
        self.assertNotIsInstance(serializer.loads_typed(saved), Budget)
        self.assertIsInstance(JsonPlusSerializer(allowed_msgpack_modules=True).loads_typed(saved), Budget)

    def test_every_step_is_saved_before_the_next_one(self):
        rows = []

        def look(body):
            with store.opened(self.folder) as saver:
                rows.append(len([None for _ in saver.list(graph.settings("t"))]))
            return scripted.example_reply(body)
        self.ask(look)
        # The start, then each time one step of the model and one of the tools more.
        self.assertEqual(rows, [2, 4, 6, 8])

    def test_a_folder_that_git_would_see_is_refused(self):
        with self.assertRaises(ValueError), store.opened(ROOT / "docs" / "agent"):
            pass
        self.assertFalse((ROOT / "docs" / "agent").exists())

    def test_a_thread_name_cannot_leave_the_folder(self):
        for name in ("../t", "a/b", "", "a" * 121, ".hidden", None):
            with self.assertRaises(ValueError):
                self.ask(thread=name)

    def test_the_signature_stays_in_the_state(self):
        result = self.ask()
        with store.opened(self.folder) as saver:
            state = graph.build(saver, None, None, None, self.folder).get_state(graph.settings("t")).values
        self.assertIn(SIGNATURE, json.dumps(state["contents"]))
        self.assertNotIn(SIGNATURE, json.dumps(result))
        trace = self.folder / "traces" / "t.json"
        self.assertNotIn(SIGNATURE, trace.read_text())
        self.assertEqual(read_traces(trace), [loop.trace_of(result)])


class RestartTests(GraphCase):
    """The first process is killed for real. A second one goes on in the same folder."""

    def child(self, folder: Path, stop: str) -> subprocess.Popen:
        folder.mkdir(exist_ok=True)
        variables = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1", "DEVRESOLVE_LOAD_ENV": "false"}
        return subprocess.Popen([sys.executable, "-c", CHILD, str(folder), stop, QUESTION], stdout=subprocess.PIPE,
                                text=True, cwd=ROOT, env=variables, start_new_session=os.name != "nt")

    def finish(self, folder: Path) -> dict:
        process = self.child(folder, "never")
        output, _ = process.communicate(timeout=120)
        self.assertEqual(process.returncode, 0)
        return json.loads(output)

    def killed(self, folder: Path, stop: str) -> int:
        process = self.child(folder, stop)
        try:
            self.assertEqual(process.stdout.readline().strip(), "here")
        finally:
            stop_tree(process)
            process.stdout.close()
        return self.sent(folder)

    def sent(self, folder: Path) -> int:
        return len(json.loads((folder / "requests.json").read_text()))

    def test_a_kill_loses_nothing_and_sends_nothing_twice(self):
        whole = self.finish(self.folder / "whole")
        self.assertEqual((self.sent(self.folder / "whole"), whole["requests"]), (4, 4))
        for stop, before, after in (("between steps", 2, 4), ("after a request", 3, 4), ("after a comparison", 3, 4),
                                    # Nobody knows whether the open request arrived, so a new one is counted.
                                    ("open request", 3, 5)):
            folder = self.folder / stop.replace(" ", "-")
            with self.subTest(stop=stop):
                self.assertEqual(self.killed(folder, stop), before)
                result = self.finish(folder)
                self.assertEqual(without_times(result), without_times(whole))
                self.assertEqual((self.sent(folder), result["repeats"]), (after, after - 4))
                rows = [json.loads(line) for line in (folder / "answers.jsonl").read_text().splitlines()]
                self.assertEqual(len({row["key"] for row in rows}), len(rows))
                # Two threads write this file, so only the order of the two versions is free.
                self.assertEqual(sorted((folder / "sides.txt").read_text().split()), ["1.3.2", "1.8.0"])

    def test_without_the_saved_reply_the_request_would_go_out_again(self):
        self.killed(self.folder, "after a request")
        (self.folder / "answers.jsonl").write_text("")
        self.finish(self.folder)
        # The third request again, and then the fourth.
        self.assertEqual(self.sent(self.folder), 5)

    def test_an_open_request_without_a_reserve_ends_without_an_answer(self):
        self.killed(self.folder, "open request")
        model = Scripted(scripted.example_reply, self.folder, limits={"agent": 9, "reserve": 0}, total=9)
        result = graph.run_question(QUESTION, thread="t", **{**self.given(), "model": model})
        self.assertEqual((result["status"], result["supported"], self.sent(self.folder)), ("no_answer", False, 3))


class PauseTests(GraphCase):
    def decide(self, decision, replies=scripted.example_reply):
        return graph.decide("t", decision, **self.given(replies))

    def kept(self):
        return sorted(path.name for path in (self.folder / "kept").glob("*"))

    def test_only_an_approved_answer_is_kept(self):
        waiting = self.ask(person=True)
        self.assertEqual((waiting["status"], self.kept(), waiting["decision"]), ("waiting", [], None))
        # A waiting thread is only shown again.
        self.assertEqual(self.ask(person=True), waiting)
        self.assertEqual(self.model.bodies, [])
        done = self.decide("approve")
        self.assertEqual((done["status"], done["decision"], self.kept()), ("answered", "approve", ["t.json"]))
        kept = json.loads((self.folder / "kept" / "t.json").read_text())
        self.assertEqual((kept["answer"], kept["supported"]), (waiting["answer"], True))
        with self.assertRaises(ValueError):
            self.decide("reject")

    def test_a_rejected_answer_is_not_kept(self):
        self.ask(person=True)
        self.assertEqual((self.decide("reject")["decision"], self.kept()), ("reject", []))

    def test_without_a_person_nothing_is_kept(self):
        self.assertEqual((self.ask()["status"], self.kept()), ("answered", []))

    def test_once_more_and_only_once(self):
        self.ask(person=True)
        again = self.decide("again")
        self.assertEqual((again["status"], again["round"], again["requests"], len(self.model.bodies)),
                         ("waiting", 2, 8, 4))
        for decision in ("again", "yes", None):
            with self.assertRaises(ValueError):
                self.decide(decision)
        self.decide("approve")
        self.assertEqual(self.kept(), ["t.json"])

    def test_there_is_nothing_to_approve_without_an_answer(self):
        self.ask([NoAnswer("timeout")] * 3, person=True)
        with self.assertRaises(ValueError):
            self.decide("approve")
        self.decide("reject")
        self.assertEqual(self.kept(), [])

    def test_a_kept_answer_with_a_problem_says_so(self):
        self.ask([answer("call fails")], person=True)
        self.decide("approve")
        kept = json.loads((self.folder / "kept" / "t.json").read_text())
        self.assertEqual((kept["supported"], len(kept["problems"])), (False, 1))


class LangSmithTests(GraphCase):
    ASKED = {"LANGSMITH_TRACING": "true", "LANGSMITH_TRACING_V2": "true", "LANGCHAIN_TRACING_V2": "true",
             "LANGSMITH_API_KEY": KEY}

    def variables(self, **more):
        from langsmith.utils import get_env_var
        changed = mock.patch.dict(os.environ, more)
        changed.start()
        get_env_var.cache_clear()
        self.addCleanup(get_env_var.cache_clear)
        self.addCleanup(changed.stop)

    def session(self, status=202):
        import requests

        class Fake(requests.Session):
            def __init__(self):
                super().__init__()
                self.seen = []

            def send(self, request, **options):
                self.seen.append((request, options))
                response = requests.Response()
                response.status_code, response._content, response.url, response.request = status, b"{}", request.url, request
                return response
        return Fake()

    def test_a_variable_cannot_switch_it_on(self):
        from langsmith.utils import tracing_is_enabled
        self.variables(**self.ASKED)
        inside = []

        def look(body):
            inside.append(tracing_is_enabled())
            return scripted.example_reply(body)
        with mock.patch("langsmith.Client.create_run") as created, mock.patch("langsmith.Client.update_run") as updated:
            self.ask(look)
        self.assertEqual((inside, created.call_count, updated.call_count), ([False] * 4, 0, 0))
        # Outside the switch in graph.py the variables count, and LangGraph would send its whole state.
        self.assertTrue(tracing_is_enabled())

    def test_what_is_sent(self):
        canary = "canary-value-of-a-setting"
        self.variables(LANGSMITH_CANARY=canary, LANGCHAIN_REVISION_ID=canary, LANGSMITH_WORKSPACE_ID=canary,
                       LANGSMITH_ENDPOINT="https://elsewhere.invalid", LANGSMITH_TRACING_SAMPLING_RATE="0",
                       LANGSMITH_PROJECT=canary, OTHER_TOKEN="planted-token-value", GIT_COMMIT_SHA=canary)
        planted = ["AIza" + "a1B2c3D" * 5, "Bearer abcdefghijklmnop", "planted-token-value", KEY,
                   "C:\\Users\\someone\\project", "/home/someone/project"]
        start = self.folder
        for place, secret in enumerate(planted):
            self.folder = start / str(place)
            with self.subTest(secret=secret):
                explained = answer("cannot tell", f"It says {secret} here.")
                result = self.ask([search(f"KMeans {secret}", "1.8.0"), explained], f"Is {secret} safe?", f"t{place}")
                session, before = self.session(), json.dumps(result)
                self.assertTrue(outside_trace.send(result, KEY, session))
                self.assertEqual(json.dumps(result), before)
                (request, options), = session.seen
                self.assertEqual((request.url, options["allow_redirects"]), (f"{outside_trace.ADDRESS}/runs/batch", False))
                body = request.body.decode()
                self.assertEqual(set(request.headers), {"User-Agent", "Accept", "Accept-Encoding", "Connection",
                                                        "Content-Type", "Content-Length", "x-api-key"})
                for private in (secret, "someone", SIGNATURE, "thoughtSignature", canary, KEY, str(ROOT), str(self.folder)):
                    self.assertNotIn(json.dumps(private)[1:-1], body)
                    self.assertNotIn(private, request.headers["User-Agent"])

    def test_the_tree_of_one_question(self):
        result = self.ask()
        session = self.session()
        self.assertTrue(outside_trace.send(result, KEY, session))
        runs = json.loads(session.seen[0][0].body)["post"]
        self.assertEqual([run["name"] for run in runs], ["question", *(step["step"] for step in result["steps"])])
        self.assertEqual({run["session_name"] for run in runs}, {"devresolve-agent"})
        self.assertTrue(all(run["parent_run_id"] == runs[0]["id"] for run in runs[1:]))
        self.assertTrue(all("extra" not in run or not run["extra"] for run in runs))
        self.assertEqual(runs[0]["outputs"]["answer"], result["answer"])
        # The same result has the same ids, so a second try cannot make a second trace.
        again = self.session(409)
        self.assertTrue(outside_trace.send(result, KEY, again))
        self.assertEqual(json.loads(again.seen[0][0].body)["post"][0]["id"], runs[0]["id"])

    def test_a_missing_key_or_a_failure_changes_nothing(self):
        result = self.ask()
        before = json.dumps(result)
        self.assertFalse(outside_trace.send(result, None))
        self.assertFalse(outside_trace.send(result, ""))
        for status in (401, 403, 302):
            self.assertFalse(outside_trace.send(result, KEY, self.session(status)))
        with mock.patch("langsmith.Client.batch_ingest_runs", side_effect=RuntimeError):
            self.assertFalse(outside_trace.send(result, KEY, self.session()))
        with mock.patch.dict(sys.modules, {"langsmith": None}):
            self.assertFalse(outside_trace.send(result, KEY, self.session()))
        self.assertEqual(json.dumps(result), before)

    def test_the_variables_are_there_again_afterwards(self):
        self.variables(**self.ASKED)
        outside_trace.send(self.ask(), KEY, self.session())
        self.assertEqual({name: os.environ.get(name) for name in self.ASKED}, self.ASKED)


class CommandTests(GraphCase):
    def run_command(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with mock.patch.object(store, "FOLDER", self.folder), redirect_stdout(output), redirect_stderr(errors):
            try:
                code = main(list(arguments))
            except SystemExit as end:
                code = end.code
        return code, output.getvalue(), errors.getvalue()

    def test_the_whole_way_without_a_key(self):
        code, output, errors = self.run_command("ask", "--scripted", "--thread", "one")
        self.assertEqual((code, json.loads(output)["status"]), (0, "waiting"))
        self.assertIn("decide one approve", errors)
        self.assertEqual(json.loads(self.run_command("continue", "one", "--scripted")[1])["status"], "waiting")
        self.assertEqual(json.loads(self.run_command("decide", "one", "approve", "--scripted")[1])["decision"], "approve")
        self.assertTrue((self.folder / "scripted" / "kept" / "one.json").is_file())
        listed = json.loads(self.run_command("threads", "--scripted")[1])
        self.assertEqual([(item["thread"], item["status"]) for item in listed], [("one", "answered")])

    def test_an_answer_that_failed_the_check_is_not_shown_as_proven(self):
        output = json.loads(self.run_command("ask", list(scripted.EXAMPLES)[2], "--scripted", "--no-pause")[1])
        self.assertNotIn("answer", output)
        self.assertEqual((output["answer_not_supported"]["verdict"], len(output["problems"])), ("same on the tested input", 1))

    def test_what_the_commands_refuse(self):
        for arguments in (("ask", "x"), ("ask", "x", "--scripted", "--billing-is-off"), ("ask", "--billing-is-off"),
                          ("ask", "--scripted", "--langsmith"), ("decide", "one", "again"), ("decide", "one", "maybe"),
                          ("continue", "one"), ("continue", "nothing", "--scripted"),
                          ("ask", "--scripted", "--thread", "../x")):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.run_command(*arguments)[0], 2)

    def test_a_missing_key_sends_nothing(self):
        with mock.patch("devresolve.agent.__main__.key_from_settings", return_value=None), mock.patch(
                "devresolve.agent.__main__.require_environments"), mock.patch.object(
                Documentation, "load", return_value=Documentation(scripted.PASSAGES)):
            code, _, errors = self.run_command("ask", "x", "--billing-is-off")
        self.assertEqual((code, errors.strip()), (2, "stopped: There is no key in the local settings."))

    def test_the_comparison_with_the_plain_loop(self):
        with mock.patch("devresolve.agent.__main__.compare_loop.__defaults__", (1,)):
            code, output, _ = self.run_command("compare-loop")
        rows = json.loads(output)["questions"]
        self.assertEqual((code, len(rows)), (0, 5))
        self.assertTrue(all(row["same_answer"] and row["same_calls"] for row in rows))


if __name__ == "__main__":
    unittest.main()
