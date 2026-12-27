"""The two shared records refuse what would make a number or a label misleading."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from devresolve.contracts import Metric, ReleaseEntry, RunRecord, code_state, new_record

NOTE = {"entry_version": 1, "id": "v1-4-cluster-001", "release": "1.4", "module": "sklearn.cluster", "tag": "fix",
        "text": "|Fix| Labels are now sorted.", "text_without_tag": "Labels are now sorted.",
        "source_file": "doc/whats_new/v1.4.rst", "source_hash": "a" * 64, "duplicate_group": "v1-4-cluster-001"}
RUN = {"code": ("b" * 40, "clean"), "time": "2026-01-02T03:04:05Z", "command": ["python", "-m", "evals.example"],
       "data_hash": "c" * 64, "configuration": {"top": 5}, "seed": 1, "system": "example", "system_type": "deterministic",
       "metrics": [{"name": "found", "kind": "share", "numerator": 1, "denominator": 2}],
       "cases": [{"case": "one", "family": "a", "outcome": "found", "correct": True},
                 {"case": "two", "family": "b", "outcome": "missed", "correct": False, "values": {"rank": None}}]}


class ReleaseEntryTests(unittest.TestCase):
    def entry(self, **changes):
        return ReleaseEntry.model_validate_json(json.dumps({**NOTE, **changes}))

    def test_complete_entry(self):
        self.assertEqual(self.entry().release, "1.4")
        self.assertIsNone(self.entry(tag=None, text="Labels are now sorted.").tag)

    def test_tag_left_in_the_second_text_is_refused(self):
        for text in ("|Fix| Labels", "Labels |API Change| moved", "|MajorFeature| New", "|efficiency| Faster"):
            with self.subTest(text=text), self.assertRaises(ValidationError):
                self.entry(text_without_tag=text)

    def test_contradictions_are_refused(self):
        for change in ({"tag": None}, {"text": NOTE["text_without_tag"]}, {"release": "1.x"}, {"source_hash": "a"},
                       {"source_file": "C:/work/v1.4.rst"}, {"text": ""}, {"effect": "breaks"}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                self.entry(**change)


class RunRecordTests(unittest.TestCase):
    def test_same_content_has_the_same_id_and_survives_a_file(self):
        record = new_record(**RUN)
        self.assertEqual(record, new_record(**RUN))
        self.assertEqual(record, RunRecord.model_validate_json(record.model_dump_json()))
        self.assertEqual((record.metrics[0].slice, record.metrics[0].result), ("all", 0.5))

    def test_edited_record_is_detected(self):
        content = new_record(**RUN).model_dump(mode="json")
        content["metrics"][0]["numerator"] = 2
        with self.assertRaises(ValidationError):
            RunRecord.model_validate_json(json.dumps(content))

    def test_one_run_has_one_known_system_type(self):
        for value in ("mixed", "", None, ["scripted", "fallback"]):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                new_record(**{**RUN, "system_type": value})

    def test_repeated_names_local_paths_and_unknown_fields_are_refused(self):
        for change in ({"metrics": RUN["metrics"] * 2}, {"cases": RUN["cases"][:1] * 2}, {"command": []},
                       {"command": ["python", "C:\\work\\run.py"]}, {"configuration": {"place": "/home/me/x"}},
                       {"data_hash": "none"}, {"note": "x"}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                new_record(**{**RUN, **change})

    def test_impossible_metrics_are_refused(self):
        def metric(**changes):
            return Metric.model_validate_json(json.dumps({"name": "x", "kind": "share", "numerator": 1, "denominator": 2, **changes}))
        self.assertIsNone(metric(numerator=0, denominator=0).result)
        self.assertEqual(metric(kind="mean", numerator=2.5).result, 1.25)
        for change in ({"numerator": 3}, {"numerator": -1}, {"numerator": 0.5}, {"denominator": 0},
                       {"kind": "value"}, {"denominator": -1}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                metric(**change)

    def test_code_state_sees_a_new_file(self):
        with TemporaryDirectory() as folder:
            def git(*arguments):
                subprocess.run(["git", "-C", folder, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                                "-c", "core.hooksPath=", *arguments], check=True, capture_output=True)
            git("init", "-q")
            (Path(folder) / "a.txt").write_text("a", encoding="utf-8")
            git("add", "a.txt")
            git("commit", "-q", "-m", "first")
            sha, tree = code_state(Path(folder))
            self.assertRegex(sha, r"^[0-9a-f]{40}$")
            self.assertEqual(tree, "clean")
            (Path(folder) / "b.txt").write_text("b", encoding="utf-8")
            self.assertEqual(code_state(Path(folder)), (sha, "changed"))
            # A personal Git setting must not hide the new file.
            git("config", "status.showUntrackedFiles", "no")
            self.assertEqual(code_state(Path(folder)), (sha, "changed"))


if __name__ == "__main__":
    unittest.main()
