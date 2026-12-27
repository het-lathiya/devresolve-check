"""The prompts of the local model. They were written on training notes only, and a manifest holds their hashes."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import json

from devresolve.changelog.dataset import load_entries
from devresolve.contracts import ReleaseEntry
from devresolve.extraction.prompts import Prompt, load_prompt, note_message

from .writer import Turn

FOLDER = Path(__file__).resolve().parent / "prompts"
SHORT, WITH_EXAMPLES, SEARCH, SEARCH_ONCE = "extract-short-v1", "extract-examples-v1", "search-v1", "search-once-v1"


def prompt(name: str) -> Prompt:
    return load_prompt(name, FOLDER)


def search_turns(name: str) -> tuple[Turn, ...]:
    """The rules and a short example about an invented engine. Its settings exist in no pair, so copying finds nothing."""
    example = json.loads(prompt(f"{name}-example").text)
    return ("system", prompt(name).text), *((role, words) for role, words in example)


def prepared() -> dict[str, dict]:
    """The wanted answer for each example note, by the id of the note."""
    return json.loads(prompt(f"{WITH_EXAMPLES}-answers").text)


def example_ids() -> tuple[str, ...]:
    return tuple(prepared())


def examples(entries: Iterable[ReleaseEntry] | None = None) -> tuple[Turn, ...]:
    """Notes of the training part with their wanted answers, as earlier turns of the conversation."""
    notes = {entry.id: entry for entry in (load_entries(("train",)) if entries is None else entries)}
    return tuple(turn for name, answer in prepared().items() for turn in (
        ("user", note_message(notes[name])), ("assistant", json.dumps(answer))))
