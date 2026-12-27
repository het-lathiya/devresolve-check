"""Ask the local model for one text. It gets messages and returns text, and it can do nothing else.

This is the only file that needs torch and transformers. Both are imported inside the functions, so that everything
else works without them.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

from devresolve.catalog.loader import refuse_constant, unique_keys

from .weights import FOLDER, stay_offline, verified

THREADS = 4
NUMBERS = "float32"
# Role and words. The words of a user turn can come from a note, so no control mark in them is ever obeyed.
Turn = tuple[str, str]


@dataclass(frozen=True)
class Reply:
    text: str
    # object: a whole JSON object was written. end: the model stopped by itself. length and time: it was stopped.
    ended: str
    tokens_in: int
    tokens_out: int
    seconds: float


def first_object(text: str) -> str | None:
    """The first complete JSON object in a reply. Words around it, such as a code fence, are not used."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        _, end = json.JSONDecoder().raw_decode(text, start)
    except (ValueError, RecursionError):
        return None
    return text[start:end]


def parsed(text: str | None, numbers_as_words: bool = False) -> Any:
    """Read the object. With numbers as words `1e-3` stays `1e-3`, because a value has to stand in its quote."""
    if text is None:
        raise ValueError("There is no whole object.")
    words = {"parse_float": str, "parse_int": str} if numbers_as_words else {}
    return json.loads(text, object_pairs_hook=unique_keys, parse_constant=refuse_constant, **words)


class Writer:
    """The network in memory. The start that several requests share is read once and then copied."""

    def __init__(self, folder: Path = FOLDER):
        place = verified(folder)
        stay_offline()
        import torch
        import transformers

        torch.set_num_threads(THREADS)
        torch.manual_seed(0)
        transformers.logging.set_verbosity_error()
        transformers.utils.logging.disable_progress_bar()
        given = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(str(place), **given)
        self.network = transformers.AutoModelForCausalLM.from_pretrained(
            str(place), use_safetensors=True, dtype=torch.float32, **given).eval()
        ends = self.network.generation_config.eos_token_id
        self.ends = ends if isinstance(ends, list) else [ends]
        self.start: tuple[tuple[int, ...], Any] | None = None
        # A caller that stopped waiting must not have two answers written at the same time.
        self.one_at_a_time = Lock()

    def pieces(self, turns: Sequence[Turn], open_answer: bool = False) -> list[int]:
        """The chat form of this model. Only the marks written here are control marks."""
        ids: list[int] = []
        for role, words in turns:
            ids += self.tokenizer(f"<|im_start|>{role}\n", add_special_tokens=False)["input_ids"]
            ids += self.tokenizer(words, add_special_tokens=False, split_special_tokens=True)["input_ids"]
            ids += self.tokenizer("<|im_end|>\n", add_special_tokens=False)["input_ids"]
        if open_answer:
            ids += self.tokenizer("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        return ids

    def write(self, shared: Sequence[Turn], turn: str, most: int, seconds: float) -> Reply:
        """Always the likeliest next word, so nothing is drawn by chance. It ends at the first whole JSON object."""
        with self.one_at_a_time:
            return self.written(shared, turn, most, seconds)

    def written(self, shared: Sequence[Turn], turn: str, most: int, seconds: float) -> Reply:
        import torch
        import transformers

        started, network, tokenizer = perf_counter(), self.network, self.tokenizer
        head = tuple(self.pieces(shared))
        if self.start is None or self.start[0] != head:
            with torch.inference_mode():
                read = network(torch.tensor([head]), use_cache=True, logits_to_keep=1)
            self.start = head, read.cache
        ids = torch.tensor([[*head, *self.pieces([("user", turn)], open_answer=True)]])
        first, ended = ids.shape[1], ["end"]

        class Finished(transformers.StoppingCriteria):
            def __call__(self, found: Any, scores: Any, **_: Any) -> Any:
                if perf_counter() - started > seconds:
                    ended[0] = "time"
                elif "}" in tokenizer.decode(found[0, -1:]) and first_object(tokenizer.decode(found[0, first:])):
                    ended[0] = "object"
                return torch.tensor([ended[0] != "end"])

        plan = transformers.GenerationConfig(
            do_sample=False, max_new_tokens=most, eos_token_id=self.ends, pad_token_id=self.ends[-1])
        with torch.inference_mode():
            made = network.generate(ids, attention_mask=torch.ones_like(ids), cache=deepcopy(self.start[1]),
                                    generation_config=plan, stopping_criteria=[Finished()])
        new = made[0, first:].tolist()
        if ended[0] == "end" and len(new) >= most and new[-1] not in self.ends:
            ended[0] = "length"
        return Reply(tokenizer.decode(new, skip_special_tokens=True), ended[0], first, len(new),
                     perf_counter() - started)
