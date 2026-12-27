"""The two public models. They run on the processor, from pinned local files, without any network access.

This is the only file that needs torch and transformers. Both are imported inside the functions, so that
everything else works without them. The passages of the study are imported in the same way, because another study
loads only the encoder.
"""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Sequence
from urllib.request import urlopen

from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import digest
from devresolve.contracts import ROOT

if TYPE_CHECKING:
    from .corpus import Passage
    from .rank import Ranking, Search

PINNED = Path(__file__).resolve().parent / "models.json"
FOLDER = ROOT / ".local" / "models"
GENERATED = ROOT / "data" / "generated" / "retrieval_study"
THREADS = 2
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "TOKENIZERS_PARALLELISM": "false"}


class ModelError(ValueError):
    """A model is missing or is not the pinned one. The message holds no local path."""


def pinned(role: str) -> dict[str, Any]:
    return json.loads(PINNED.read_text(encoding="utf-8"))[role]


def verified(role: str, folder: Path = FOLDER) -> Path:
    """The folder of a model, after the hash of every file was compared. Nothing is loaded before that."""
    for name, expected in pinned(role)["files"].items():
        try:
            found = sha256((folder / role / name).read_bytes()).hexdigest()
        except OSError:
            raise ModelError(f"The {role} is not downloaded. See the README.") from None
        if found != expected:
            raise ModelError(f"The file {name} of the {role} is not the pinned one.")
    return folder / role


def fetch(folder: Path = FOLDER, roles: Sequence[str] = ("embedder", "reranker")) -> None:
    """Download only the pinned files at the pinned revision. No account and no token is used."""
    for role in roles:
        model = pinned(role)
        (folder / role).mkdir(parents=True, exist_ok=True)
        for name, expected in model["files"].items():
            address = f"https://huggingface.co/{model['id']}/resolve/{model['revision']}/{name}"
            with urlopen(address, timeout=300) as answer:
                content = answer.read()
            if sha256(content).hexdigest() != expected:
                raise ModelError(f"The download of {name} is not the pinned file.")
            replace_file(folder / role / name, content)


def load(role: str, folder: Path = FOLDER):
    """The tokenizer and the network. Only safetensors files are read and no code of the model is run."""
    place = verified(role, folder)
    os.environ.update(OFFLINE)
    import torch
    import transformers

    torch.set_num_threads(THREADS)
    transformers.logging.set_verbosity_error()
    kind = transformers.AutoModel if role == "embedder" else transformers.AutoModelForSequenceClassification
    settings = {"local_files_only": True, "trust_remote_code": False}
    network = kind.from_pretrained(str(place), use_safetensors=True, dtype=torch.float32, **settings)
    return transformers.AutoTokenizer.from_pretrained(str(place), **settings), network.eval()


class Embedder:
    """One vector of length 1 for a text: the mean over its word pieces, as the model card describes it."""

    def __init__(self, folder: Path = FOLDER):
        self.tokenizer, self.network = load("embedder", folder)
        self.length = pinned("embedder")["max_length"]

    def vectors(self, texts: Sequence[str]):
        import torch

        batch = self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.length, return_tensors="pt")
        with torch.inference_mode():
            states = self.network(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(states.dtype)
            means = (states * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            return torch.nn.functional.normalize(means, dim=1)


class Reranker:
    """One number for a question and a passage read together. Higher is better."""

    def __init__(self, folder: Path = FOLDER):
        self.tokenizer, self.network = load("reranker", folder)
        self.length = pinned("reranker")["max_length"]

    def score(self, text: str, passages: list[str], batch: int = 6) -> list[float]:
        """Passages of similar length go together, because a short one is padded to the longest of its batch."""
        import torch

        order, scores = sorted(range(len(passages)), key=lambda index: len(passages[index])), [0.0] * len(passages)
        for start in range(0, len(order), batch):
            chosen = order[start:start + batch]
            pieces = self.tokenizer([text] * len(chosen), [passages[index] for index in chosen], padding=True,
                                    truncation=True, max_length=self.length, return_tensors="pt")
            with torch.inference_mode():
                for index, score in zip(chosen, self.network(**pieces).logits[:, 0].tolist()):
                    scores[index] = score
        return scores


def store(passages: Sequence[Passage], folder: Path = GENERATED) -> Path:
    """Where the vectors of exactly these passages and this model are kept."""
    from .corpus import corpus_digest

    key = digest([corpus_digest(passages), pinned("embedder")["files"], pinned("embedder")["max_length"]])
    return folder / f"vectors-{key[:16]}.safetensors"


def embed(passages: Sequence[Passage], folder: Path = GENERATED, batch: int = 64) -> dict[str, Any]:
    """Compute every vector once. Passages of similar length go together, which saves padding."""
    from safetensors.torch import save_file
    import torch

    model = Embedder()
    order = sorted(range(len(passages)), key=lambda index: len(passages[index].content))
    started, rows, cut = perf_counter(), [None] * len(passages), 0
    for start in range(0, len(order), batch):
        chosen = order[start:start + batch]
        texts = [passages[index].content for index in chosen]
        cut += sum(len(item) > model.length for item in model.tokenizer(texts)["input_ids"])
        for index, vector in zip(chosen, model.vectors(texts)):
            rows[index] = vector.clone()
    facts = {"passages": len(passages), "cut": cut, "seconds": round(perf_counter() - started, 1), "threads": THREADS}
    folder.mkdir(parents=True, exist_ok=True)
    save_file({"vectors": torch.stack(rows)}, str(store(passages, folder)),
              metadata={"ids": digest([item.id for item in passages]), "facts": json.dumps(facts)})
    return facts


def dense_search(passages: Sequence[Passage], embedder: Embedder, filtered: bool = True,
                 folder: Path = GENERATED) -> Search:
    """The passages nearest to the question by cosine. Vectors of the other version are taken out before that."""
    from safetensors import safe_open

    from .rank import ordered, scopes

    path = store(passages, folder)
    if not path.is_file():
        raise ModelError("The passages have no vectors yet. Run the embed command first.")
    with safe_open(str(path), framework="pt") as saved:
        if saved.metadata()["ids"] != digest([item.id for item in passages]):
            raise ModelError("The saved vectors belong to other passages.")
        matrix = saved.get_tensor("vectors")
    place = {item.id: index for index, item in enumerate(passages)}
    parts = {}
    for version, items in scopes(passages, filtered).items():
        ids = [item.id for item in items]
        parts[version] = ids, matrix[[place[item] for item in ids]]

    def search(text: str, version: str) -> Ranking:
        ids, vectors = parts[version]
        return ordered(zip(ids, (vectors @ embedder.vectors([text])[0]).tolist()))
    return search
