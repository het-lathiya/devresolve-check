"""The study of the local model on release notes: sample, rule, counts and page. No model is needed."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from devresolve.changelog.dataset import load_entries
from devresolve.extraction.rules import extract
from devresolve.local_model import prompts
from evals.extraction import __main__ as command
from evals.extraction import local_model as study
from evals.extraction.local_page import local_section

CHOSEN = study.sample(load_entries(("validation",)))


def row(note, prompt, repeat, records=(), **changes):
    return {"note": note, "prompt": prompt, "repeat": repeat, "status": "valid", "problem": None, "unusable": 0,
            "rejected": {}, "records": list(records), "text": "{}", "ended": "object", "tokens_in": 5, "tokens_out": 5,
            "seconds": 1.0, "peak_mib": 100, **changes}


def answers(with_examples=lambda entry: ()):
    """One saved answer for each step of the plan."""
    known = {entry.id: entry for entry in CHOSEN}
    return {(note.id, name, repeat): row(note.id, name, repeat, with_examples(note) if (
        name == prompts.WITH_EXAMPLES and note.id in known) else ()) for note, name, repeat in study.plan(CHOSEN)}


def by_rules(entry):
    return extract(entry).model_dump(mode="json")["records"]


class SampleTests(unittest.TestCase):
    def test_whole_families_are_taken_and_the_draw_repeats(self):
        entries = load_entries(("validation",))
        chosen = {entry.duplicate_group for entry in CHOSEN}
        self.assertEqual([entry.id for entry in entries if entry.duplicate_group in chosen], [item.id for item in CHOSEN])
        self.assertEqual(study.sample(entries), CHOSEN)

    def test_no_example_of_the_prompt_is_in_the_sample(self):
        self.assertFalse(set(prompts.example_ids()) & {entry.id for entry in CHOSEN})


class ScoreTests(unittest.TestCase):
    def published(self, rows):
        return study.evaluate(CHOSEN, rows, study.candidates())[0]

    def test_a_model_without_answers_never_replaces_the_rules(self):
        found = study.decide(self.published(answers()))
        self.assertEqual((found["default"], found["winners"]), ("release-note-rules", []))

    def test_the_same_answers_as_the_rules_are_no_gain(self):
        published = self.published(answers(by_rules))
        self.assertEqual(published["local-model-examples"]["coverage"], published["release-note-rules"]["coverage"])
        self.assertFalse(study.decide(published)["systems"]["local-model-examples"]["gain"])

    def test_every_part_of_the_rule_can_fail_alone(self):
        rules = {"precision": (9, 10), "model": None, "gain": None}
        model = {"answers": 40, "valid": 40, "inputs_repeated": 40, "other_records": 0}
        good = {"precision": (18, 20), "gain": {"value": 0.2, "low": 0.05, "high": 0.4}, "model": model}
        def verdict(**changes):
            systems = {"release-note-rules": rules, "local-model-examples": {**good, **changes}}
            return study.decide(systems)
        self.assertEqual(verdict()["default"], "local-model-examples")
        for part, changes in {"gain": {"gain": {"value": 0.2, "low": 0.0, "high": 0.4}},
                              "precision": {"precision": (17, 20)}, "failed": {"model": {**model, "valid": 37}},
                              "stable": {"model": {**model, "other_records": 3}}}.items():
            found = verdict(**changes)
            self.assertEqual([name for name, holds in found["systems"]["local-model-examples"].items() if not holds],
                             [part, "replaces"])
            self.assertEqual(found["default"], "release-note-rules")

    def test_failures_are_counted_apart(self):
        rows = [row("a", "p", 1, status="invalid_json", problem="invalid_output"),
                row("b", "p", 1, status="invalid_schema", problem="unsupported_field"),
                row("c", "p", 1, status="invalid_schema"), row("d", "p", 1, status="timed_out", ended="time"),
                row("e", "p", 1, rejected={"quote_not_in_text": 3}, unusable=2),
                # Whole JSON of the wrong shape: the reader and the shared check both name it. It is one failure.
                row("f", "p", 1, status="invalid_schema", problem="invalid_output")]
        found = study.counted(rows, {"e": [rows[4], rows[4], {**rows[4], "text": "other"}]})
        self.assertEqual([found[name] for name in ("invalid_output", "unsupported_field", "timed_out", "refused",
                                                   "invented_quotes", "unusable_values", "other_text", "other_records")],
                         [3, 1, 1, 0, 3, 2, 1, 0])
        self.assertEqual(found["answers"] - found["valid"], sum(found[name] for name in (
            "invalid_output", "unsupported_field", "timed_out", "refused", "provider_failed")))


@unittest.skipUnless(study.FREEZE.is_file(), "The study of the local model is not frozen.")
class FrozenTests(unittest.TestCase):
    def test_the_study_matches_its_freeze(self):
        self.assertRegex(study.frozen()[0], r"^\d{4}-\d\d-\d\dT")

    def test_a_change_after_the_freeze_is_refused(self):
        with mock.patch.dict(study.RULE, gain=0.0), self.assertRaisesRegex(study.StudyError, "rule"):
            study.frozen()

    def test_it_is_frozen_and_scored_only_once(self):
        with self.assertRaisesRegex(study.StudyError, "already"):
            study.freeze()
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "results.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(study, "RESULTS", Path(folder) / "results.json"), self.assertRaisesRegex(
                    study.StudyError, "already"):
                study.score(None)

    @unittest.skipUnless(study.RESULTS.is_file(), "The local model was not scored.")
    def test_the_saved_decision_follows_from_the_saved_numbers(self):
        result = json.loads(study.RESULTS.read_text(encoding="utf-8"))
        self.assertEqual(study.decide(result["systems"]), result["decision"])
        self.assertEqual((result["frozen_at"], result["freeze"]), study.frozen())
        self.assertIn("\n".join(local_section(result)).strip(), command.RESULTS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
