"""Scores, rules and counts, checked by hand. Nothing here needs a label of a person or an extra library."""

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from devresolve.changelog.dataset import load_entries
from evals.change_classifier.models import EFFECT_RULES, TAG_RULES, Training, majority, rules, systems
from evals.change_classifier.runs import measure, records, with_tags
from evals.change_classifier.scoring import Prediction, calibration_error, macro_f1, score
from evals.change_classifier.silent import OTHER, RULES, SILENT, TOTALS, among_first, decide, floor, one_answer, wilson
from evals.change_classifier.silent_page import PAGE, render
from evals.change_classifier.training import SIMPLE, TRANSFORMER


class ScoringTests(unittest.TestCase):
    def test_macro_f1_by_hand(self):
        # a: 2*1/(2+1), b: 2*1/(1+2). Class c is predicted but never true, so it is no class of the mean.
        self.assertAlmostEqual(macro_f1(["a", "a", "b"], ["a", "b", "b"]), 2 / 3)
        self.assertAlmostEqual(macro_f1(["a", "b"], ["c", "b"]), 0.5)

    def test_calibration_by_hand(self):
        found = [Prediction("a", {"a": 0.95, "b": 0.05}), Prediction("a", {"a": 0.95, "b": 0.05}),
                 Prediction("b", {"a": 0.45, "b": 0.55})]
        # Bin 9 says 0.95 and is right once in two, bin 5 says 0.55 and is right: (2*0.45 + 0.45) / 3.
        self.assertAlmostEqual(calibration_error(["a", "b", "b"], found), 0.45)
        self.assertEqual(calibration_error(["a"], [Prediction("a", {"a": 1.0})]), 0)
        self.assertAlmostEqual(score(["a", "b", "b"], found)["brier"], (0.005 + 1.805 + 0.405) / 3)

    def test_unknown_class_costs_the_full_distance(self):
        self.assertAlmostEqual(score(["c"], [Prediction("a", {"a": 1.0})])["brier"], 2)

    def test_impossible_input_is_refused(self):
        for truth, found in (([], []), (["a"], []), (["a"], [Prediction("a", {"a": 0.5, "b": 0.4})])):
            with self.subTest(truth=truth), self.assertRaises(ValueError):
                score(truth, found)

    def test_recall_keeps_its_counts(self):
        found = score(["silent", "silent", "none"], [Prediction("silent"), Prediction("none"), Prediction("none")])
        self.assertEqual((found["recall"]["silent"], found["brier"], found["calibration_error"]),
                         ({"found": 1, "of": 2}, None, None))


class RuleTests(unittest.TestCase):
    def test_effect_rules_follow_the_guide(self):
        cases = {"The default of `x` is now changed to 5.": "silent", "`KMeans` may give different results.": "silent",
                 "The parameter `y` was removed.": "breaks", "`fit` now raises an error for text.": "breaks",
                 "`z` is deprecated and will be removed in 1.9.": "warns", "Added a parameter `w`.": "adds",
                 "Faster `fit`.": "none"}
        found = rules(EFFECT_RULES)(None, list(cases), 0)
        self.assertEqual([item.label for item in found], list(cases.values()))

    def test_every_text_gets_a_label(self):
        for chosen in (EFFECT_RULES, TAG_RULES):
            self.assertEqual(rules(chosen)(None, ["zzz"], 0)[0].label, chosen[-1][0])

    def test_majority_states_the_shares(self):
        found = majority(Training(["x"] * 4, ["b", "a", "b", "b"], ["1", "2", "3", "4"]), ["y"], 0)
        self.assertEqual((found[0].label, found[0].chances), ("b", {"a": 0.25, "b": 0.75}))


class TagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labelled = with_tags(load_entries())

    def test_only_notes_with_one_tag_of_the_open_releases_take_part(self):
        self.assertEqual({label for _, label in self.labelled},
                         {"api", "efficiency", "enhancement", "feature", "fix", "major-feature"})
        self.assertFalse(any(entry.release.startswith(("1.6", "1.7", "1.8")) for entry, _ in self.labelled))

    def test_model_never_receives_a_tag(self):
        seen = []

        def spy(training, texts, seed):
            seen.extend([*training.texts, *texts])
            return [Prediction("fix") for _ in texts]
        measure(replace(systems("tags")["majority"], predict=spy), self.labelled)
        self.assertFalse(any(mark in text for text in seen
                             for mark in ("|Fix|", "|FIX|", "|API|", "|Feature|", "|Enhancement|", "|Efficiency|")))

    def test_records_can_be_counted_again(self):
        # A download without Git has no commit to name.
        with patch("devresolve.contracts.code_state", return_value=("0" * 40, "clean")):
            found, = records([measure(systems("tags")["majority"], self.labelled)], self.labelled, "tags")
        for metric in found.metrics:
            if metric.kind == "value":
                continue
            wanted = None if metric.slice == "all" else metric.slice.split(":", 1)[1]
            values = [item.values[metric.name] for item in found.cases if wanted in (None, item.values["label"])]
            self.assertEqual(len(values), metric.denominator)
            self.assertAlmostEqual(sum(values), metric.numerator)


def scores(**values):
    return [{"system": name.replace("_", "-"), "macro_f1": {"each_seed": seeds}} for name, seeds in values.items()]


class SilentRuleTests(unittest.TestCase):
    def chosen(self, rules, words, encoder):
        return decide(scores(keyword_rules=[rules] * 5, tuned_tfidf=words, fine_tuned_encoder=encoder))["system"]

    def test_a_larger_system_needs_the_margin_and_four_seeds(self):
        for words, wanted in (([0.53] * 5, SIMPLE), ([0.529] * 5, RULES), ([0.5, 0.6, 0.6, 0.6, 0.6], SIMPLE),
                              ([0.5, 0.5, 0.8, 0.8, 0.8], RULES), ([0.4] * 5, RULES)):
            with self.subTest(words=words):
                self.assertEqual(self.chosen(0.5, words, [0.1] * 5), wanted)

    def test_the_encoder_is_compared_with_the_present_choice(self):
        self.assertEqual(self.chosen(0.5, [0.6] * 5, [0.62] * 5), SIMPLE)
        self.assertEqual(self.chosen(0.5, [0.6] * 5, [0.63] * 5), TRANSFORMER)
        # The word counts lost, so the rules are what the encoder has to beat.
        self.assertEqual(self.chosen(0.5, [0.52] * 5, [0.54] * 5), TRANSFORMER)
        # Seeds are compared in pairs: a better mean with three better seeds is not enough.
        self.assertEqual(self.chosen(0.5, [0.6] * 5, [0.6, 0.6, 0.9, 0.9, 0.9]), SIMPLE)

    def test_the_floor_needs_silent_notes_and_a_score_above_the_majority(self):
        def met(hits, score):
            return floor([{"system": RULES, "silent_found": [hits, 10], "macro_f1": {"mean": score}},
                          {"system": "majority", "silent_found": [0, 10], "macro_f1": {"mean": 0.4}}], RULES)["met"]
        self.assertEqual([met(6, 0.5), met(5, 0.5), met(10, 0.4)], [True, False, False])


class SilentCountTests(unittest.TestCase):
    def test_the_first_notes_by_hand(self):
        truth = [SILENT, OTHER, SILENT, OTHER]
        self.assertEqual(among_first(truth, [0.9, 0.8, 0.7, 0.1], 2), 1)
        self.assertEqual(among_first(truth, [0.9, 0.1, 0.8, 0.2], 2), 2)
        # One clear note, and one place for three equal ones of which one is silent.
        self.assertAlmostEqual(among_first(truth, [1.0, 0.0, 0.0, 0.0], 2), 1 + 1 / 3)
        self.assertEqual(among_first(truth, [0.0] * 4, 2), 1)

    def test_the_interval_solves_its_equation(self):
        for count, total in ((0, 7), (3, 9), (9, 9)):
            for end in wilson(count, total):
                self.assertAlmostEqual((count / total - end) ** 2, 1.959964 ** 2 * end * (1 - end) / total, places=5)

    def test_one_answer_is_the_mean_of_the_seeds_and_not_their_vote(self):
        rows = [[Prediction(SILENT, {OTHER: 0.4, SILENT: 0.6})], [Prediction(SILENT, {OTHER: 0.4, SILENT: 0.6})],
                [Prediction(OTHER, {OTHER: 0.9, SILENT: 0.1})]]
        found, = one_answer({"runs": [(seed, row, None) for seed, row in enumerate(rows)]})
        self.assertEqual((found.label, round(found.chances[SILENT], 3)), (OTHER, 0.433))


class SilentPageTests(unittest.TestCase):
    """The published totals. They hold no note and no single answer."""

    @classmethod
    def setUpClass(cls):
        cls.totals = json.loads(TOTALS.read_text(encoding="utf-8"))

    def test_the_page_is_written_from_the_totals(self):
        self.assertEqual(render(self.totals), PAGE.read_text(encoding="utf-8"))

    def test_the_rule_and_the_floor_give_the_published_answers(self):
        chosen = decide(self.totals["validation"]["systems"])
        self.assertEqual((chosen["system"], chosen["steps"]),
                         (self.totals["choice"]["system"], self.totals["validation"]["steps"]))
        self.assertEqual(floor(self.totals["test"]["systems"], chosen["system"]), self.totals["test"]["floor"])
        for item in self.totals["test"]["systems"]:
            with self.subTest(system=item["system"]):
                self.assertEqual(item["silent_found_interval"], wilson(*item["silent_found"]))
                self.assertEqual(item["right_interval"], wilson(*item["right"]))


if __name__ == "__main__":
    unittest.main()
