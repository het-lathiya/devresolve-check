"""SARIF output keeps the required 2.1.0 structure and carries no local detail."""

import json
from pathlib import Path
import unittest

from devresolve.catalog.result import CheckResult
from devresolve.sarif import NOTES, REASONS, clean, render_sarif

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cli"
LEVELS = {"none", "note", "warning", "error"}


def sample(**change) -> CheckResult:
    data = json.loads((FIXTURES / "result.json").read_text(encoding="utf-8"))
    return CheckResult.model_validate_json(json.dumps({**data, **change}))


class SarifTests(unittest.TestCase):
    def setUp(self):
        self.result = sample()
        self.run = self.parse(self.result)

    def parse(self, result: CheckResult) -> dict:
        log = json.loads(render_sarif(result))
        self.assertEqual(log["version"], "2.1.0")
        self.assertIn("sarif-2.1.0", log["$schema"])
        self.assertEqual(len(log["runs"]), 1)
        return log["runs"][0]

    def check_message(self, message: dict):
        self.assertTrue(message["text"].strip())
        self.assertTrue(message["text"].isprintable())

    def check_location(self, location: dict):
        artifact = location["physicalLocation"]["artifactLocation"]
        self.assertNotRegex(artifact["uri"], r"^/|^[A-Za-z]+:|\\|\s|\.\.")
        self.assertTrue(artifact["uri"].isascii())
        self.assertIn(artifact["uriBaseId"], self.run["originalUriBaseIds"])
        region = location["physicalLocation"].get("region")
        if region is not None:
            self.assertGreaterEqual(region["startLine"], 1)
            self.assertGreaterEqual(region.get("startColumn", 1), 1)

    def test_required_properties(self):
        driver = self.run["tool"]["driver"]
        self.assertEqual(driver["name"], "DevResolve")
        self.assertEqual(self.run["columnKind"], "unicodeCodePoints")
        self.assertRegex(driver["semanticVersion"], r"^\d+\.\d+\.\d+$")
        rules = [rule["id"] for rule in driver["rules"]]
        self.assertEqual(len(rules), len(set(rules)))
        for rule in driver["rules"]:
            self.check_message(rule["shortDescription"])
            self.check_message(rule["fullDescription"])
            self.check_message(rule["help"])
            self.assertIn(rule["defaultConfiguration"]["level"], LEVELS)
        self.assertEqual(len(self.run["results"]), len(self.result.findings))
        for item, finding in zip(self.run["results"], self.result.findings, strict=True):
            self.assertEqual(rules[item["ruleIndex"]], item["ruleId"])
            self.assertEqual(item["ruleId"], finding.entry_id)
            self.assertEqual(item["kind"], "fail")
            self.assertIn(item["level"], LEVELS - {"none"})
            self.check_message(item["message"])
            self.assertIn(finding.condition, item["message"]["text"])
            self.assertIn(finding.old_behaviour, item["message"]["text"])
            self.assertIn(finding.new_behaviour, item["message"]["text"])
            self.assertTrue(item["partialFingerprints"])
            for location in item["locations"]:
                self.check_location(location)

    def test_invocation_and_notifications(self):
        invocation, = self.run["invocations"]
        self.assertEqual(set(invocation), {"executionSuccessful", "exitCode", "toolExecutionNotifications"})
        self.assertIs(invocation["executionSuccessful"], True)
        self.assertEqual(invocation["exitCode"], 1)
        described = self.run["tool"]["driver"]["notifications"]
        items = invocation["toolExecutionNotifications"]
        self.assertEqual(len(items), len(self.result.not_analysed))
        for item, source in zip(items, self.result.not_analysed, strict=True):
            self.assertEqual(described[item["descriptor"]["index"]]["id"], source.reason)
            self.assertEqual(item["descriptor"]["id"], source.reason)
            self.assertIn(item["level"], LEVELS)
            self.check_message(item["message"])
            self.assertIn(REASONS[source.reason], item["message"]["text"])
            for location in item["locations"]:
                self.check_location(location)

    def test_failed_check(self):
        run = self.parse(sample(status="failed", findings=[]))
        self.assertIs(run["invocations"][0]["executionSuccessful"], False)
        self.assertEqual(run["invocations"][0]["exitCode"], 2)
        self.assertEqual({item["level"] for item in run["invocations"][0]["toolExecutionNotifications"]}, {"error"})

    def test_empty_result_still_says_what_it_does_not_mean(self):
        run = self.parse(sample(status="complete", findings=[], not_analysed=[]))
        self.assertEqual(run["results"], [])
        self.assertEqual(run["properties"]["notes"], list(NOTES))
        self.assertIn("does not mean that a project is safe", run["tool"]["driver"]["fullDescription"]["text"])

    def test_relative_base_without_a_local_place(self):
        self.assertEqual(set(self.run["originalUriBaseIds"]["SRCROOT"]), {"description"})

    def test_notebook_position_is_logical(self):
        location, = self.run["results"][1]["locations"]
        self.assertNotIn("region", location["physicalLocation"])
        self.assertEqual(location["logicalLocations"][0]["fullyQualifiedName"], "cell 3, line 2, column 9")
        self.assertIn("cell 3, line 2", self.run["results"][1]["message"]["text"])

    def fingerprints(self, findings: list[dict]) -> list[str]:
        run = self.parse(sample(findings=findings))
        return [item["partialFingerprints"]["devresolveFinding/v1"] for item in run["results"]]

    def test_fingerprints(self):
        first = self.result.findings[0].model_dump(mode="json")
        again = {**first, "id": "f" * 24, "line": 8}
        moved = {**first, "id": "e" * 24, "line": 40, "column": 1}
        self.assertEqual(self.fingerprints([first]), self.fingerprints([moved]), "A moved line keeps its identity.")
        self.assertEqual(len(set(self.fingerprints([first, again]))), 2, "Equal calls stay apart.")
        self.assertNotEqual(self.fingerprints([first]), self.fingerprints([{**first, "path": "other.py"}]))

    def test_clean_removes_hidden_characters(self):
        self.assertEqual(clean("a\x1b[31m\nb\u202ec\x00é"), "a [31m b c é")


if __name__ == "__main__":
    unittest.main()
