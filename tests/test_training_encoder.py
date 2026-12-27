"""The training loop, with a small random network and with the pinned encoder. Every text and label is invented.

The normal environment has no torch, so these tests are skipped there. The README of the classifier gives the command
for the optional environment.
"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

READY = all(find_spec(name) for name in ("torch", "transformers", "safetensors"))
if READY:
    import torch

    from evals.change_classifier import encoder as loop
    from evals.change_classifier.training import ENCODERS, FROZEN, TRANSFORMER
    from evals.retrieval_study.models import ModelError, verified

    try:
        MODEL = bool(verified("embedder"))
    except ModelError:
        MODEL = False
else:
    MODEL = False

SETTINGS = {"batch": 5, "length": 32, "weight_decay": 0.01, "warm_up": 0.1, "dropout": 0.1, "clip": 1.0, "threads": 2,
            "epochs": 6, "patience": 6, "encoder_rate": 3e-3, "head_rate": 1e-2}
SUBJECTS = ("trees", "clusters", "scores", "kernels", "folds")


def small(seed=0, dropout=0.1, classes=3):
    """A random network of two small layers. Its quality does not matter, only its arithmetic."""
    from transformers import BertConfig, BertModel
    torch.manual_seed(seed)
    config = BertConfig(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=16, hidden_dropout_prob=dropout,
                        attention_probs_dropout_prob=dropout)
    return loop.Classifier(BertModel(config, add_pooling_layer=False), 16, classes, dropout)


def notes(size=20, classes=3):
    draw = torch.Generator().manual_seed(7)
    pieces = [torch.randint(1, 40, (int(torch.randint(3, 12, (1,), generator=draw)),), generator=draw).tolist()
              for _ in range(size)]
    return loop.Texts(pieces), [place % classes for place in range(size)]


@unittest.skipUnless(READY, "torch and transformers are not installed in this environment")
class LoopTests(unittest.TestCase):
    def fit(self, seed=0, **options):
        inputs, truth = notes()
        model = small(seed)
        facts = loop.train(model, inputs, truth, inputs, truth, SETTINGS, seed, **options)
        return model, facts

    def same(self, one, two):
        left, right = one.state_dict(), two.state_dict()
        return left.keys() == right.keys() and all(torch.equal(left[name], right[name]) for name in left)

    def test_overfits_twenty_examples(self):
        inputs, truth = notes()
        model = small(dropout=0.0)
        settings = {**SETTINGS, "epochs": 60, "patience": 60, "dropout": 0.0}
        facts = loop.train(model, inputs, truth, inputs, truth, settings, 0)
        self.assertEqual(loop.chances(model, inputs).argmax(1).tolist(), truth)
        self.assertLess(facts["history"][-1]["loss"], facts["history"][0]["loss"] / 5)

    def test_gradient_matches_a_numerical_check(self):
        inputs, truth = notes(6)
        model = small(dropout=0.0).double()
        weights, answers = loop.class_weights([0, 0, 0, 1, 1, 2], 3), torch.tensor(truth)

        def loss():
            return loop.weighted_loss(model(**inputs.take(range(6))), answers, weights)
        loss().backward()
        step, checked = 1e-5, 0
        for name, values in model.named_parameters():
            place = int(values.grad.abs().argmax())
            exact, flat = values.grad.flatten()[place].item(), values.detach().view(-1)
            before = flat[place].item()
            found = []
            for change in (step, -step):
                flat[place] = before + change
                with torch.no_grad():
                    found.append(loss().item())
            flat[place] = before
            self.assertAlmostEqual((found[0] - found[1]) / (2 * step), exact, delta=1e-7 + 1e-5 * abs(exact), msg=name)
            checked += 1
        self.assertGreater(checked, 20)

    def test_loss_is_the_weighted_cross_entropy(self):
        scores, truth = torch.randn(8, 3, dtype=torch.double), torch.tensor([0, 1, 2, 0, 0, 1, 0, 0])
        weights = loop.class_weights(truth.tolist(), 3)
        self.assertEqual([round(value, 4) for value in weights.tolist()], [0.5333, 1.3333, 2.6667])
        self.assertAlmostEqual(loop.weighted_loss(scores, truth, weights).item(), torch.nn.functional.cross_entropy(
            scores, truth, weight=weights.double()).item())

    def test_padding_changes_no_answer(self):
        model = small().eval()
        short, long = [5, 6, 7], [3, 4, 5, 6, 7, 8, 9, 10]
        with torch.no_grad():
            alone = model(**loop.Texts([short]).take([0]))
            beside = model(**loop.Texts([short, long]).take([0, 1]))[:1]
        self.assertTrue(torch.allclose(alone, beside, atol=1e-6))

    def test_batches_hold_every_note_once_with_little_padding(self):
        inputs = loop.Texts([[1] * (1 + place % 40) for place in range(203)])
        found = loop.batches(inputs, 8, 3, 1)
        self.assertEqual(sorted(place for batch in found for place in batch), list(range(203)))
        self.assertEqual((len(found), max(map(len, found))), (26, 8))
        self.assertEqual(found, loop.batches(inputs, 8, 3, 1))
        self.assertNotEqual(found, loop.batches(inputs, 8, 3, 2))
        padded = sum(len(batch) * max(map(inputs.length, batch)) for batch in found)
        self.assertLess(padded, 1.3 * sum(map(inputs.length, range(203))))

    def test_learning_rate_warms_up_and_falls(self):
        shares = [loop.learning_rate(step, 10, 2) for step in range(10)]
        self.assertEqual(shares[:3], [0.5, 1.0, 1.0])
        self.assertEqual(shares[2:], sorted(shares[2:], reverse=True))
        self.assertGreater(shares[-1], 0)

    def test_same_seed_gives_the_same_weights(self):
        (one, first), (two, second), (other, _) = self.fit(), self.fit(), self.fit(1)
        self.assertTrue(self.same(one, two))
        self.assertEqual(first["history"], second["history"])
        self.assertFalse(self.same(one, other))

    def test_continued_run_equals_an_uninterrupted_one(self):
        whole, facts = self.fit()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "runs" / "one.safetensors"
            for epoch in (1, 3):
                self.fit(checkpoint=path, key="k", stop_after=epoch)
            # A new process has other random numbers at this point.
            torch.manual_seed(99)
            continued, later = self.fit(checkpoint=path, key="k")
            self.assertEqual(sorted(item.name for item in path.parent.iterdir()), ["one.safetensors"])
            with self.assertRaisesRegex(loop.CheckpointError, "another run"):
                self.fit(checkpoint=path, key="other")
        self.assertTrue(self.same(whole, continued))
        self.assertEqual((facts["history"], facts["best_epoch"]), (later["history"], later["best_epoch"]))

    def test_stops_early_and_keeps_the_best_weights(self):
        inputs, truth = notes()
        model = small()
        settings = {**SETTINGS, "encoder_rate": 0.0, "head_rate": 0.0, "patience": 2}
        facts = loop.train(model, inputs, truth, inputs, truth, settings, 0)
        # Nothing is learned with a rate of 0, so the first epoch stays the best one.
        self.assertEqual((facts["epoch"], facts["best_epoch"]), (3, 1))


@unittest.skipUnless(MODEL, "the optional environment or the pinned encoder is absent")
class PinnedEncoderTests(unittest.TestCase):
    def job(self, system, **changes):
        texts = [f"Added a new option for {name} number {place}." for place, name in enumerate(SUBJECTS)] + \
                [f"The function for {name} was removed in step {place}." for place, name in enumerate(SUBJECTS)] + \
                [f"Fixed a wrong result of {name} in case {place}." for place, name in enumerate(SUBJECTS)] + \
                [f"Reading {name} is faster and needs less space, part {place}." for place, name in enumerate(SUBJECTS)]
        labels = [name for name in ("adds", "breaks", "silent", "none") for _ in SUBJECTS]
        return {"system": system, "seed": 0, "key": "k", "texts": texts, "labels": labels, "held_out": [0, 5, 10, 15],
                "asked": texts, "settings": {**ENCODERS[system], "threads": 2, "batch": 4, **changes}}

    def right(self, result, labels):
        return sum(result["classes"][row.index(max(row))] == label for row, label in zip(result["chances"], labels))

    def test_frozen_encoder_with_a_new_layer_works(self):
        job = self.job(FROZEN)
        result = loop.run(job, report=lambda line: None)
        self.assertGreaterEqual(self.right(result, job["labels"]), 18)
        self.assertTrue(all(abs(sum(row) - 1) < 1e-9 for row in result["chances"]))

    def test_fine_tuned_encoder_overfits_and_its_file_is_complete(self):
        job = self.job(TRANSFORMER, epochs=8, patience=8)
        with TemporaryDirectory() as folder:
            source, target = Path(folder) / "one.job", Path(folder) / "one.json"
            source.write_text(json.dumps(job), encoding="utf-8")
            self.assertEqual(loop.main([str(source), str(target)]), 0)
            result = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(sorted(item.name for item in Path(folder).iterdir()), ["one.job", "one.json"])
        self.assertEqual(self.right(result, job["labels"]), 20)
        self.assertNotIn("asked_labels", job)


if __name__ == "__main__":
    unittest.main()
