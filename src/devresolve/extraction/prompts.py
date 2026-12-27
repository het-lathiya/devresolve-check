"""Prompt files with a version and a hash. A prompt that changed without its manifest is refused."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import NamedTuple

from devresolve.catalog.loader import read_json
from devresolve.contracts import ReleaseEntry

FOLDER = Path(__file__).resolve().parent / "prompts"
MANIFEST = "manifest.json"
CURRENT = "extract-v1"


class PromptError(ValueError):
    """A prompt file is missing, unknown or differs from its manifest."""


class Prompt(NamedTuple):
    name: str
    text: str
    hash: str


def text_hash(content: bytes) -> str:
    """The same on every system, also when a checkout changed the line endings."""
    return sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def load_prompt(name: str = CURRENT, folder: Path = FOLDER) -> Prompt:
    known = read_json(folder / MANIFEST)
    if name not in known:
        raise PromptError(f"There is no prompt {name}.")
    try:
        content = (folder / f"{name}.txt").read_bytes()
    except OSError:
        raise PromptError(f"The file of prompt {name} is missing.") from None
    if text_hash(content) != known[name]:
        raise PromptError(f"Prompt {name} differs from its manifest. A changed prompt needs a new version.")
    return Prompt(name, content.replace(b"\r\n", b"\n").decode("utf-8"), known[name])


def note_message(entry: ReleaseEntry) -> str:
    """The note as JSON, without the tag, because the tag hints at the effect."""
    return json.dumps({"release": entry.release, "module": entry.module, "text": entry.text_without_tag})
