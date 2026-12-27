"""The comparison around the encoder: no leak, no test part, clear refusals. It needs no label of a person."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import PackageNotFoundError, version
from io import StringIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from devresolve.changelog.dataset import ChangelogError, TestPartClosed, load_entries, part_of
from devresolve.changelog.duplicates import near_pairs
from tests.test_changelog import entry
from evals.change_classifier import training
from evals.change_classifier.effects import EFFECTS, LabelError
from evals.change_classifier.models import Training
from evals.change_classifier.runs import with_tags
from evals.change_classifier.training import (SIMPLE, SYSTEMS, TRANSFORMER, decide, hold_out, main, one_seed,
                                              require_apart, run_encoder, schedule, study, study_page, study_records,
                                              totals, tuned_tfidf)

try:
    LIBRARIES = version("scikit-learn"), version("numpy")
except PackageNotFoundError:
    LIBRARIES = None
TRAINED = LIBRARIES is not None
WORDS = "amber birch cedar delta ember fjord glade heron inlet juniper kelp larch maple nectar oak pine quartz".split()


def invented(part, release, sizes):
    """Notes of random words with one telling word for each class, so that no two of them are near copies."""
    draw = random.Random(part)
    return [(entry(f"v{release.replace('.', '-')}-{label}-{place:03d}", release,
                   " ".join([f"mark{label}", *draw.choices(WORDS, k=9), f"n{place}{label}{part}"])), label)
            for label, size in sizes.items() for place in range(size)]


def full(size):
    return dict.fromkeys(EFFECTS, size)


def scripted(wins):
    """Stands for the training. It is right for the first notes of every class, as often as the test says."""
    def run(name, training_part, texts, seed, folder, python):
        share = wins[name]
        classes = sorted(set(training_part.labels))
        rows = []
        for place, text in enumerate(texts):
            truth = classes.index(text.split()[0].removeprefix("mark"))
            chosen = truth if place % 10 < share * 10 else (truth + 1) % len(classes)
            rows.append([float(number == chosen) for number in range(len(classes))])
        return {"classes": classes, "chances": rows, "features": "words", "strength": 1.0, "history": [{}, {}],
                "best_epoch": 1, "training_seconds": 2.0, "torch": "2", "transformers": "5"}
    return run


class SplitTests(unittest.TestCase):
    """The notes that the models really get. Texts are compared and never printed."""

    @classmethod
    def setUpClass(cls):
        cls.labelled = with_tags(load_entries())
        cls.known = [item for item, _ in cls.labelled if part_of(item.release) == "train"]
        cls.labels = [label for item, label in cls.labelled if part_of(item.release) == "train"]
        cls.groups = [item.duplicate_group for item in cls.known]

    def test_no_copy_crosses_from_training_to_validation(self):
        parts = [part_of(item.release) for item, _ in self.labelled]
        self.assertEqual(set(parts), {"train", "validation"})
        homes = {}
        for (item, _), part in zip(self.labelled, parts):
            self.assertEqual(homes.setdefault(item.duplicate_group, part), part, item.id)
        texts = [item.text_without_tag for item, _ in self.labelled]
        crossing = [pair for pair in near_pairs(texts) if parts[pair[0]] != parts[pair[1]]]
        self.assertEqual(len(crossing), 0)
        plain = {part: {" ".join(text.lower().split()) for text, home in zip(texts, parts) if home == part}
                 for part in set(parts)}
        self.assertFalse(plain["train"] & plain["validation"])
        require_apart(self.labelled)

    def test_no_copy_crosses_inside_the_training_part(self):
        texts = [item.text_without_tag for item in self.known]
        pairs = near_pairs(texts)
        self.assertGreater(len(pairs), 0)
        for seed in range(5):
            held = set(hold_out(self.labels, self.groups, 0.15, seed))
            with self.subTest(seed=seed):
                self.assertFalse([pair for pair in pairs if (pair[0] in held) != (pair[1] in held)])
                self.assertAlmostEqual(len(held) / len(texts), 0.15, delta=0.03)
                self.assertEqual({self.labels[place] for place in held}, set(self.labels))
        self.assertNotEqual(hold_out(self.labels, self.groups, 0.15, 0), hold_out(self.labels, self.groups, 0.15, 1))

    def test_planted_copies_are_refused(self):
        text = "The parameter alpha of the invented model now accepts a list of numbers and keeps its order."
        first = (entry("v1-3-0-tree-001", "1.3.0", text), "adds")
        for name, second in (("group", entry("v1-4-0-tree-001", "1.4.0", "Quite other words are here.",
                                             group="v1-3-0-tree-001")),
                             ("near-equal text", entry("v1-4-0-tree-001", "1.4.0", text.replace("list", "tuple")))):
            with self.subTest(name=name), self.assertRaisesRegex(ChangelogError, "leaks"):
                require_apart([first, (second, "adds")])

    def test_every_class_keeps_a_note_for_the_training(self):
        self.assertEqual(hold_out(["a", "b", "b"], ["1", "2", "2"], 0.5, 0), [])
        held = hold_out(["a"] * 2 + ["b"] * 4, list("123456"), 0.9, 0)
        self.assertEqual(Counter("aabbbb"[place] for place in held), {"a": 1, "b": 3})


class ScheduleTests(unittest.TestCase):
    def test_few_notes_get_more_epochs(self):
        fine = training.ENCODERS[TRANSFORMER]
        plans = [schedule(fine, notes) for notes in (1280, 5000, 256, 80)]
        found = [(plan["epochs"], plan["patience"]) for plan in plans]
        self.assertEqual(found, [(4, 2), (4, 2), (20, 5), (64, 16)])
        self.assertEqual(schedule(training.ENCODERS["frozen-encoder"], 1280)["epochs"], 60)


class ComparisonTests(unittest.TestCase):
    """The comparison on invented notes, without a label file."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name)

    def test_simple_model_wins_without_a_clear_gain(self):
        def found(simple, encoder):
            return decide([{"system": SIMPLE, "macro_f1": {"mean": simple}},
                           {"system": "frozen-encoder", "macro_f1": {"mean": 0.99}},
                           {"system": TRANSFORMER, "macro_f1": {"mean": encoder}}])["system"]
        self.assertEqual([found(0.5, 0.5299), found(0.5, 0.53), found(0.6, 0.63), found(0.5, 0.4)],
                         [SIMPLE, TRANSFORMER, TRANSFORMER, SIMPLE])

    def test_no_note_of_the_test_releases_is_used(self):
        run = scripted(dict.fromkeys(SYSTEMS, 1))
        labelled = [*invented("train", "1.3.0", full(10)), *invented("validation", "1.4.0", full(5))]
        self.assertEqual(len(study(labelled, self.data, run=run)), len(SYSTEMS))
        for part, notes in (("test", labelled), ("train", labelled),
                            ("validation", [*labelled, *invented("test", "1.6.0", full(1))])):
            with self.subTest(part=part), self.assertRaisesRegex(TestPartClosed, "stays closed"):
                study(notes, self.data, part=part, run=run)

    def test_missing_environment_is_named(self):
        with self.assertRaisesRegex(LabelError, "optional environment"):
            run_encoder({}, self.data / "x.json", self.data / "python.exe")
        self.assertEqual(list(self.data.glob("x.*")), [])

    @unittest.skipUnless(TRAINED, "scikit-learn is not installed")
    def test_tuned_baseline_learns_repeats_and_is_kept(self):
        labelled = [*invented("train", "1.3.0", full(10)), *invented("validation", "1.4.0", full(10))]
        known = [(item, label) for item, label in labelled if part_of(item.release) == "train"]
        part = Training([item.text_without_tag for item, _ in known], [label for _, label in known],
                        [item.duplicate_group for item, _ in known])
        asked = [item.text_without_tag for item, _ in labelled if part_of(item.release) == "validation"]
        found = tuned_tfidf(part, asked, 0)
        self.assertEqual(found, tuned_tfidf(part, asked, 0))
        self.assertIn(found["features"], training.FEATURES)
        folder = self.data / "runs"
        first = one_seed(SIMPLE, part, asked, 0, folder)
        with patch("evals.change_classifier.training.tuned_tfidf", side_effect=AssertionError("computed twice")):
            self.assertEqual(one_seed(SIMPLE, part, asked, 0, folder), first)
            with self.assertRaisesRegex(AssertionError, "computed twice"):
                one_seed(SIMPLE, part, [*asked, "one more"], 0, folder)
        result, = study(labelled, folder, names=[SIMPLE], seeds=[0])
        self.assertGreater(totals(result)["macro_f1"]["mean"], 0.9)


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labelled = with_tags(load_entries())

        def run(name, training_part, texts, seed, folder, python):
            classes = sorted(set(training_part.labels))
            return {"classes": classes, "chances": [[1.0, *[0.0] * (len(classes) - 1)]] * len(texts),
                    "features": "words", "strength": 1.0, "history": [{}], "best_epoch": 1, "training_seconds": 1.5,
                    "torch": "2", "transformers": "5"}
        cls.results = study(cls.labelled, Path("unused"), run=run)

    def test_records_name_the_model_the_seed_and_the_code(self):
        # A download without Git has no commit to name.
        with patch("devresolve.contracts.code_state", return_value=("0" * 40, "clean")):
            found = study_records(self.results, self.labelled)
        self.assertEqual(Counter(item.system for item in found),
                         {"majority": 1, SIMPLE: 5, "frozen-encoder": 5, TRANSFORMER: 5})
        encoder = [item for item in found if item.system == TRANSFORMER]
        self.assertEqual([item.seed for item in encoder], [0, 1, 2, 3, 4])
        self.assertEqual(encoder[0].configuration["model_licence"], "Apache-2.0")
        self.assertEqual(encoder[0].command[-1], "check-training")
        self.assertIn("evals/retrieval_study/models.py", encoder[0].configuration["source_scope"])
        self.assertEqual(sum(case.values["accuracy"] for case in encoder[0].cases), encoder[0].metrics[0].numerator)

    def test_page_says_that_tags_are_not_effects(self):
        page = study_page(self.results, self.labelled)
        self.assertIn("not results about breaking or silent changes", page)
        self.assertIn("No choice was\nsaved", page)
        self.assertLessEqual(max(len(line) for line in page.splitlines() if not line.startswith("|")), 120)

    def test_page_needs_the_full_comparison(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main(["--write-results", "--seed", "1"])


class CommandTests(unittest.TestCase):
    """The command that works without any private label."""

    def call(self, *arguments):
        shown = StringIO()
        with TemporaryDirectory() as folder, patch.dict(training.RUNS, {"tags": Path(folder)}), redirect_stdout(shown):
            self.assertEqual(main(list(arguments)), 0)
        return json.loads(shown.getvalue())["systems"]

    def published(self, system, seed):
        line = next(line for line in training.PAGE.read_text(encoding="utf-8").splitlines()
                    if line.startswith(f"| {system} | macro-F1 |"))
        return line.split(" | ")[2 + seed]

    def test_the_largest_class_gives_the_published_score(self):
        found, = self.call("--system", "majority")
        self.assertEqual(f"{found['macro_f1']['mean']:.3f}", self.published("majority", 0))

    @unittest.skipUnless(LIBRARIES == ("1.8.0", "2.3.5"), "the libraries of the published run are not installed")
    def test_one_seed_of_the_word_counts_gives_the_published_score(self):
        found, = self.call("--system", SIMPLE, "--seed", "0")
        self.assertEqual((found["seeds"], found["cases"]), ([0], 214))
        self.assertEqual(f"{found['macro_f1']['mean']:.3f}", self.published(SIMPLE, 0))

    def test_a_missing_environment_is_one_line_and_no_path(self):
        error = StringIO()
        with TemporaryDirectory() as folder, patch.dict(training.RUNS, {"tags": Path(folder)}), redirect_stderr(error):
            code = main(["--system", TRANSFORMER, "--seed", "0", "--torch-python", str(Path(folder) / "python.exe")])
        self.assertEqual(code, 1)
        self.assertRegex(error.getvalue(), r"^Error: The encoder needs the optional environment[^\n]*\n$")


if __name__ == "__main__":
    unittest.main()
