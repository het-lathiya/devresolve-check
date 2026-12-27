"""The command, the Action script and the MCP server give the same answer for the same pair.

The three are compared with each other and never with an expected answer, so this test also holds after the
checker or its catalog has changed.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from tests.test_integration_action import ACTION, ActionCase
from tests.test_integration_mcp import Client

ROOT = Path(__file__).resolve().parents[1]
REPAIRS = ("feature-groups-01", "feature-groups-02", "sgd-rate-02", "novelty-stopping-01", "svr-solver-02",
           "log-units-01", "hinge-margin-01")


def pairs() -> dict[str, tuple[str, str]]:
    samples = json.loads((ROOT / "evals" / "site_examples.json").read_text(encoding="utf-8"))["examples"]
    path = ROOT / "tests" / "fixtures" / "repairs" / "pairs.json"
    repairs = {case["id"]: case for case in json.loads(path.read_text(encoding="utf-8"))["cases"]}
    return {item["id"]: (item["before"], item["after"]) for item in samples} | {
        name: tuple(f"{repairs[name][side]['setup']}\n{repairs[name][side]['call']}\n" for side in ("old", "new"))
        for name in REPAIRS}


def facts(pair: dict, line: int) -> str:
    """One pair as text, without the file name and the identifier made from it. SARIF shows only one place."""
    before = pair["before"] and (pair["before"]["line"], pair["before"]["column"])
    names = {"settings_before": "settingsBefore", "settings_after": "settingsAfter", "entry_ids": "entryIds",
             "run_ids": "runIds"}
    return json.dumps([line, before, pair["status"], pair["basis"], pair["edited"],
                       *(pair[name] if name in pair else pair[other] for name, other in names.items())])


def from_json(report: dict) -> dict:
    result = report["result"]
    counts = {}
    for pair in result["pairs"]:
        counts[pair["status"]] = counts.get(pair["status"], 0) + 1
    return {"exit_code": report["exit_code"], "status": result["status"], "catalog": result["catalog_digest"],
            "coverage": result["coverage"], "counts": counts,
            "open": sorted(facts(pair, (pair["after"] or pair["before"])["line"]) for pair in result["pairs"]
                           if pair["status"] != "preserved")}


def from_sarif(log: dict) -> dict:
    """SARIF lists every pair except the preserved ones, which it counts."""
    run, = log["runs"]
    properties, invocation = run["properties"], run["invocations"][0]
    items = [*run["results"], *(item for item in invocation["toolExecutionNotifications"]
                                if "pairId" in item.get("properties", {}))]
    return {"exit_code": invocation["exitCode"], "status": properties["status"], "catalog": properties["catalogDigest"],
            "coverage": properties["coverage"], "counts": properties["pairs"],
            "open": sorted(facts(item["properties"], item["locations"][0]["physicalLocation"]["region"]["startLine"])
                           for item in items)}


class AgreementTests(ActionCase):
    def run_process(self, arguments: list, expected: set[int], environment: dict | None = None) -> bytes:
        done = subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, env=os.environ | (environment or {}),
                              capture_output=True, timeout=120)
        self.assertIn(done.returncode, expected, done.stderr)
        return done.stdout

    def command(self, name: str) -> dict:
        folder = self.folder / name
        return json.loads(self.run_process(
            ["-m", "devresolve.cli", "check", "--before", folder / "before.py", "--after", folder / "after.py",
             "--prior", "1.3.2", "--target", "1.8.0", "--format", "json"], {0, 1, 3}))

    def action(self, name: str, base: str, head: str) -> dict:
        output = self.folder / f"{name}-report"
        self.run_process(["-I", ACTION / "run.py"], {0}, {
            "DEVRESOLVE_REPOSITORY": str(self.repository), "DEVRESOLVE_BASE": base, "DEVRESOLVE_HEAD": head,
            "DEVRESOLVE_PRIOR": "1.3.2", "DEVRESOLVE_TARGET": "1.8.0", "DEVRESOLVE_FAIL_ON": "never",
            "DEVRESOLVE_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": "", "GITHUB_OUTPUT": ""})
        return json.loads((output / "devresolve.sarif").read_text(encoding="utf-8"))

    def test_the_three_agree(self):
        cases = pairs()
        self.assertGreaterEqual(len(cases), len(REPAIRS) + 6)
        commits = {}
        for name, (before, after) in cases.items():
            folder = self.folder / name
            folder.mkdir()
            for side, text in (("before", before), ("after", after)):
                (folder / f"{side}.py").write_text(text, encoding="utf-8", newline="\n")
            commits[name] = self.change({"model.py": before}, {"model.py": after})
        client = Client(self.folder)
        client.initialize()
        served = {name: client.check(*pair)["result"]["structuredContent"] for name, pair in cases.items()}
        self.assertEqual(client.close(), (0, b"", b""))
        with ThreadPoolExecutor(3) as pool:
            commands = {name: pool.submit(self.command, name) for name in cases}
            actions = {name: pool.submit(self.action, name, *commits[name]) for name in cases}
        for name in cases:
            with self.subTest(pair=name):
                command = commands[name].result()
                # The files have the same names here, so the two reports are equal to the last character.
                self.assertEqual(served[name], command)
                self.assertEqual(from_sarif(actions[name].result()), from_json(command))
        # Pairs that all gave one answer would prove little.
        self.assertGreater(len({report["exit_code"] for report in served.values()}), 1)
