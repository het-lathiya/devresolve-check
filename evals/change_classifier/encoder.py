"""Fine-tune one small encoder on the processor, with a plain loop. Every step is written out here.

    python -m evals.change_classifier.encoder JOB OUTPUT

This is the only file of the folder that needs torch, so it runs in the optional environment. It gets texts and
training labels. The labels of the scored notes are never handed to it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

from safetensors import safe_open
from safetensors.torch import save
import torch
from torch import nn

from devresolve.catalog.files import replace_file
from evals.retrieval_study.models import load

from .scoring import macro_f1

FROZEN = "frozen-encoder"


class CheckpointError(ValueError):
    """The checkpoint belongs to other data, settings or code."""


class Texts:
    """Word pieces of every text. A batch is padded to its longest text, and the mask marks the real pieces."""

    def __init__(self, pieces: Sequence[Sequence[int]], padding: int = 0):
        self.pieces, self.padding = pieces, padding

    def __len__(self) -> int:
        return len(self.pieces)

    def length(self, place: int) -> int:
        return len(self.pieces[place])

    def take(self, places: Sequence[int]) -> dict[str, torch.Tensor]:
        chosen = [self.pieces[place] for place in places]
        longest = max(map(len, chosen))
        return {"ids": torch.tensor([[*row, *[self.padding] * (longest - len(row))] for row in chosen]),
                "mask": torch.tensor([[1] * len(row) + [0] * (longest - len(row)) for row in chosen])}


class Vectors:
    """One finished vector for every text. A frozen encoder gives the same ones in every epoch."""

    def __init__(self, rows: torch.Tensor):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def length(self, place: int) -> int:
        return 1

    def take(self, places: Sequence[int]) -> dict[str, torch.Tensor]:
        return {"vectors": self.rows[list(places)]}


def batches(inputs: Texts | Vectors, size: int, seed: int, epoch: int) -> list[list[int]]:
    """Every note once, in random batches. Among 8 random batches, notes of similar length go together.

    That saves about half of the padding. The order depends on the seed and the epoch alone, so a continued run sees
    the same one.
    """
    draw = torch.Generator().manual_seed(seed * 1000 + epoch)
    order = torch.randperm(len(inputs), generator=draw).tolist()
    found = []
    for start in range(0, len(order), 8 * size):
        pool = sorted(order[start:start + 8 * size], key=inputs.length)
        found += [pool[place:place + size] for place in range(0, len(pool), size)]
    return [found[place] for place in torch.randperm(len(found), generator=draw).tolist()]


def pooled(encoder: nn.Module, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The mean over the real word pieces of a text, as the encoder was trained."""
    states = encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    real = mask.unsqueeze(-1).to(states.dtype)
    return (states * real).sum(1) / real.sum(1).clamp(min=1)


class Classifier(nn.Module):
    """The encoder, dropout, and one linear layer for the classes. Without an encoder it takes finished vectors."""

    def __init__(self, encoder: nn.Module | None, width: int, classes: int, dropout: float):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(width, classes)

    def forward(self, ids=None, mask=None, vectors=None) -> torch.Tensor:
        if vectors is None:
            vectors = pooled(self.encoder, ids, mask)
        return self.head(self.dropout(vectors))


def class_weights(truth: Sequence[int], classes: int) -> torch.Tensor:
    """A rare class counts as much as a frequent one: notes / (classes * notes of the class)."""
    counts = Counter(truth)
    return torch.tensor([len(truth) / (classes * counts[name]) if counts[name] else 0.0 for name in range(classes)])


def weighted_loss(scores: torch.Tensor, truth: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Cross-entropy: the negative log probability of the right class, as a mean weighted by class."""
    chosen = torch.log_softmax(scores, dim=1)[torch.arange(len(truth)), truth]
    weight = weights.to(scores.dtype)[truth]
    return -(weight * chosen).sum() / weight.sum()


def learning_rate(step: int, steps: int, warm_up: int) -> float:
    """The share of the full rate: a straight way up during the warm-up, then a straight way down to 0."""
    return (step + 1) / warm_up if step < warm_up else (steps - step) / max(1, steps - warm_up)


def optimizer_for(model: Classifier, settings: dict[str, Any]) -> torch.optim.AdamW:
    """The new layer learns faster than the encoder. Biases and norms are not pulled towards 0."""
    groups = []
    for part, rate in ((model.encoder, settings["encoder_rate"]), (model.head, settings["head_rate"])):
        parameters = [value for value in part.parameters() if value.requires_grad] if part is not None else []
        for decay, chosen in ((settings["weight_decay"], [value for value in parameters if value.ndim > 1]),
                              (0.0, [value for value in parameters if value.ndim < 2])):
            if chosen:
                groups.append({"params": chosen, "lr": rate, "full_rate": rate, "weight_decay": decay})
    return torch.optim.AdamW(groups)


def chances(model: Classifier, inputs: Texts | Vectors, batch: int = 64) -> torch.Tensor:
    """The probability of every class, without dropout."""
    model.eval()
    with torch.inference_mode():
        return torch.cat([torch.softmax(model(**inputs.take(range(start, min(start + batch, len(inputs))))), dim=1)
                          for start in range(0, len(inputs), batch)])


def save_checkpoint(path: Path, model: Classifier, best: dict[str, torch.Tensor], optimizer: torch.optim.AdamW,
                    facts: dict[str, Any]) -> None:
    """Everything that the next epoch depends on, in one file and in one step. A stop leaves the old file or the new."""
    tensors = {f"model.{name}": value for name, value in model.state_dict().items()}
    tensors |= {f"best.{name}": value for name, value in best.items()}
    tensors |= {f"optimizer.{place}.{name}": value for place, values in optimizer.state_dict()["state"].items()
                for name, value in values.items()}
    tensors["random"] = torch.get_rng_state()
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_file(path, save({name: value.detach().clone().contiguous() for name, value in tensors.items()},
                            metadata={"facts": json.dumps(facts)}))


def load_checkpoint(path: Path, model: Classifier, optimizer: torch.optim.AdamW,
                    key: str) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    with safe_open(str(path), framework="pt") as saved:
        facts = json.loads(saved.metadata()["facts"])
        if facts["key"] != key:
            raise CheckpointError("The checkpoint belongs to another run. Remove it to start again.")
        tensors = {name: saved.get_tensor(name).clone() for name in saved.keys()}
    model.load_state_dict({name.removeprefix("model."): value for name, value in tensors.items()
                           if name.startswith("model.")})
    state: dict[int, dict[str, torch.Tensor]] = {}
    for name, value in tensors.items():
        if name.startswith("optimizer."):
            _, place, field = name.split(".")
            state.setdefault(int(place), {})[field] = value
    optimizer.load_state_dict({"state": state, "param_groups": optimizer.state_dict()["param_groups"]})
    torch.set_rng_state(tensors["random"])
    return {name.removeprefix("best."): value for name, value in tensors.items() if name.startswith("best.")}, facts


def train(model: Classifier, inputs: Texts | Vectors, truth: Sequence[int], held: Texts | Vectors,
          held_truth: Sequence[int], settings: dict[str, Any], seed: int, *, checkpoint: Path | None = None,
          key: str = "", stop_after: int | None = None, report=lambda line: None) -> dict[str, Any]:
    """Train until the held-out notes stop improving, and leave the best weights in the model.

    `stop_after` ends after that epoch as an interruption would. The next call continues from the checkpoint.
    """
    weights = class_weights(truth, model.head.out_features)
    answers = torch.tensor(truth)
    optimizer = optimizer_for(model, settings)
    size = settings["batch"]
    in_epoch = -(-len(inputs) // size)
    steps = in_epoch * settings["epochs"]
    warm_up = max(1, round(settings["warm_up"] * steps))
    best: dict[str, torch.Tensor] = {}
    facts: dict[str, Any] = {"key": key, "epoch": 0, "best_epoch": 0, "best_score": -1.0, "seconds": 0.0,
                             "history": []}
    if checkpoint is not None and checkpoint.is_file():
        best, facts = load_checkpoint(checkpoint, model, optimizer, key)
    while facts["epoch"] < settings["epochs"] and facts["epoch"] - facts["best_epoch"] < settings["patience"]:
        epoch, started, losses = facts["epoch"], perf_counter(), []
        model.train()
        for number, places in enumerate(batches(inputs, size, seed, epoch)):
            share = learning_rate(epoch * in_epoch + number, steps, warm_up)
            for group in optimizer.param_groups:
                group["lr"] = group["full_rate"] * share
            loss = weighted_loss(model(**inputs.take(places)), answers[places], weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["clip"])
            optimizer.step()
            losses.append(loss.item())
        found = chances(model, held).argmax(1).tolist()
        score = macro_f1([str(name) for name in held_truth], [str(name) for name in found])
        facts["epoch"] = epoch + 1
        facts["seconds"] += perf_counter() - started
        facts["history"].append({"loss": sum(losses) / len(losses), "held_out_macro_f1": score})
        if score > facts["best_score"]:
            facts |= {"best_score": score, "best_epoch": epoch + 1}
            best = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if checkpoint is not None:
            save_checkpoint(checkpoint, model, best, optimizer, facts)
        report(f"epoch {epoch + 1}: loss {facts['history'][-1]['loss']:.3f}, held-out macro-F1 {score:.3f}, "
               f"{perf_counter() - started:.1f} s")
        if stop_after is not None and epoch + 1 >= stop_after:
            break
    model.load_state_dict(best)
    return facts


def run(job: dict[str, Any], checkpoint: Path | None = None, report=print) -> dict[str, Any]:
    """One seed of one system: from texts to a probability of every class for every asked text."""
    settings, seed = job["settings"], job["seed"]
    tokenizer, encoder = load("embedder")
    torch.set_num_threads(settings["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    encoder.pooler = None
    classes = sorted(set(job["labels"]))
    truth = [classes.index(label) for label in job["labels"]]

    def pieces(texts: Sequence[str]) -> Texts:
        found = tokenizer(list(texts), truncation=True, max_length=settings["length"])["input_ids"]
        return Texts(found, tokenizer.pad_token_id)

    def prepared(texts: Sequence[str]) -> Texts | Vectors:
        rows = pieces(texts)
        if job["system"] != FROZEN:
            return rows
        with torch.inference_mode():
            return Vectors(torch.cat([pooled(encoder, **rows.take(range(start, min(start + 64, len(rows)))))
                                      for start in range(0, len(rows), 64)]).clone())

    held = set(job["held_out"])
    inside = [place for place in range(len(truth)) if place not in held]
    outside = sorted(held)
    model = Classifier(None if job["system"] == FROZEN else encoder, encoder.config.hidden_size, len(classes),
                       settings["dropout"])
    facts = train(model, prepared([job["texts"][place] for place in inside]), [truth[place] for place in inside],
                  prepared([job["texts"][place] for place in outside]), [truth[place] for place in outside], settings,
                  seed, checkpoint=checkpoint, key=job["key"], report=report)
    rows = chances(model, prepared(job["asked"])).double()
    import transformers
    return {"classes": classes, "chances": (rows / rows.sum(1, keepdim=True)).tolist(), "history": facts["history"],
            "best_epoch": facts["best_epoch"], "training_seconds": round(facts["seconds"], 1),
            "torch": torch.__version__, "transformers": transformers.__version__}


def main(arguments: Sequence[str]) -> int:
    source, target = map(Path, arguments)
    job = json.loads(source.read_text(encoding="utf-8"))
    result = run(job, target.with_suffix(".safetensors"), lambda line: print(line, flush=True))
    replace_file(target, json.dumps(result).encode("utf-8"))
    # The result is saved, so the large checkpoint has done its work. The same seed gives the same weights again.
    target.with_suffix(".safetensors").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
