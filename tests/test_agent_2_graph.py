"""The saved state and the pause of version 2. Needs src/devresolve/requirements-graph.txt. No key and no network."""

from __future__ import annotations

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from devresolve.agent import scripted
from devresolve.agent.comparing import Comparer
from devresolve.agent.documents import Documentation
from devresolve.agent.scripted import Scripted
from devresolve.agent_2 import plain
from devresolve.contracts import ROOT
from devresolve.verifier.runner import stop_tree

READY = bool(find_spec("langgraph") and find_spec("langgraph.checkpoint.sqlite"))
if READY:
    from devresolve.agent_2 import graph

CODE = "from sklearn.cluster import KMeans\n\nmodel = KMeans(n_clusters=15, random_state=seed).fit(X)"
QUESTION = f"What happens to this call?\n\n{CODE}"
# An answer without a comparison, a refused comparison, a real one, and then the answer. Each is a step of its own.
CHILD = """
import json, sys, time
from pathlib import Path
from devresolve.agent import scripted
from devresolve.agent.comparing import Comparer
from devresolve.agent.documents import Documentation
from devresolve.agent_2 import graph
folder, stop, question, code = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]

def wait():
    print("here", flush=True)
    time.sleep(600)

class Model(scripted.Scripted):
    def ask(self, task, key, body):
        if stop == "after the answer went back" and key.endswith("/2"):
            wait()
        row = super().ask(task, key, body)
        if stop == "after a request" and key.endswith("/3"):
            wait()
        return row

def reply(body):
    turn = sum(content["role"] == "model" for content in body["contents"])
    if turn < 3:
        return (scripted.answer("result changes"), scripted.call("run_comparison", program="kmeans-blobs", inputs={"n_init": 1}),
                scripted.call("run_comparison", program="kmeans-blobs", inputs={}))[turn]
    return scripted.answer("result changes", "Why.", [], [scripted.last_comparison(body)])

def side(version, program, inputs, *given):
    with (folder / "sides.txt").open("a") as stream:
        stream.write(json.dumps([version, inputs]) + chr(10))
    return scripted.prewritten_side(version, program, inputs, *given)

print(json.dumps(graph.run_question(question, code, thread="t", model=Model(reply, folder), folder=folder,
      documentation=Documentation(scripted.PASSAGES), comparer=Comparer(folder / "c", side))))
"""


def without_times(result: dict) -> dict:
    steps = [{name: value for name, value in step.items() if name != "seconds"} for step in result["steps"]]
    return {**{name: value for name, value in result.items() if name not in ("time", "seconds")}, "steps": steps}


@unittest.skipUnless(READY, "Optional graph environment not installed")
class GraphTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def child(self, folder: Path, stop: str) -> subprocess.Popen:
        folder.mkdir(exist_ok=True)
        variables = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1", "DEVRESOLVE_LOAD_ENV": "false"}
        return subprocess.Popen([sys.executable, "-c", CHILD, str(folder), stop, QUESTION, CODE], stdout=subprocess.PIPE,
                                text=True, cwd=ROOT, env=variables, start_new_session=os.name != "nt")

    def finish(self, folder: Path) -> dict:
        process = self.child(folder, "never")
        output, _ = process.communicate(timeout=120)
        self.assertEqual(process.returncode, 0)
        return json.loads(output)

    def test_a_killed_process_goes_on_and_sends_nothing_twice(self):
        whole = self.finish(self.folder / "whole")
        self.assertEqual((whole["requests"], whole["refused"], whole["supported"]), (4, 1, True))
        self.assertEqual([step["sent_back"] for step in whole["steps"] if "sent_back" in step], ["no_comparison"])
        for stop in ("after the answer went back", "after a request"):
            folder = self.folder / stop.replace(" ", "-")
            with self.subTest(stop=stop):
                process = self.child(folder, stop)
                try:
                    self.assertEqual(process.stdout.readline().strip(), "here")
                finally:
                    stop_tree(process)
                    process.stdout.close()
                self.assertEqual(without_times(self.finish(folder)), without_times(whole))
                self.assertEqual(len(json.loads((folder / "requests.json").read_text())), 4)
                sides = [json.loads(line) for line in (folder / "sides.txt").read_text().splitlines()]
                self.assertEqual(sorted(sides), [["1.3.2", {"call": "KMeans"}], ["1.8.0", {"call": "KMeans"}]])

    def given(self, *replies):
        self.model = Scripted(replies, self.folder)
        return {"model": self.model, "documentation": Documentation(scripted.PASSAGES), "folder": self.folder,
                "comparer": Comparer(self.folder / "c", scripted.prewritten_side)}

    def test_the_pause_and_another_question_for_the_thread(self):
        replies = [scripted.call("run_comparison", program="kmeans-blobs", inputs={}),
                   lambda body: scripted.answer("result changes", "Why.", [], [scripted.last_comparison(body)])]
        waiting = graph.run_question(QUESTION, CODE, thread="t", person=True, **self.given(*replies))
        self.assertEqual(waiting["status"], "waiting")
        other = plain.run_question(QUESTION, CODE, thread="t", model=Scripted(replies),
                                   documentation=Documentation(scripted.PASSAGES), comparer=Comparer(None, scripted.prewritten_side))
        self.assertEqual({**without_times(waiting), "status": "answered"}, without_times(other))
        with self.assertRaises(ValueError):
            graph.run_question(QUESTION + "\n", CODE, thread="t", **self.given())
        with self.assertRaises(ValueError):
            graph.decide("t", "yes", **self.given())
        again = graph.decide("t", "again", **self.given(None, None, *replies))
        self.assertEqual((again["status"], again["round"], again["supported"]), ("waiting", 2, True))
        self.assertEqual(graph.decide("t", "approve", **self.given())["decision"], "approve")
        self.assertTrue((self.folder / "kept" / "t.json").is_file())


if __name__ == "__main__":
    unittest.main()
