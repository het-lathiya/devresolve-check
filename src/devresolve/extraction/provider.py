"""Ask a model for records and accept only what the note proves. No provider that uses a network exists here."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from typing import Any, Literal, Protocol

from pydantic import Field, ValidationError

from devresolve_server.generation_provider import ProviderError
from devresolve.catalog.loader import CatalogError, refuse_constant, unique_keys
from devresolve.catalog.schema import Strict
from devresolve.contracts import ReleaseEntry

from .prompts import Prompt, note_message
from .schema import EXTRACTION_VERSION, Checked, Extraction, Record, check

MAX_ANSWER = 65_536
Status = Literal["valid", "invalid_json", "invalid_schema", "refused", "timed_out", "provider_failed"]


class ExtractionProvider(Protocol):
    # What a later run record must say about this provider.
    system_type: Literal["scripted", "local_model", "hosted_model"]

    def extract(self, prompt: str, note: str, timeout: float) -> str: ...


@dataclass(frozen=True)
class ScriptedProvider:
    """Gives prepared answers. It tests the path around a model and says nothing about a model."""

    respond: Callable[[str, str, float], str]
    system_type: Literal["scripted"] = "scripted"

    def extract(self, prompt: str, note: str, timeout: float) -> str:
        return self.respond(prompt, note, timeout)


class Answer(Strict):
    records: tuple[Record, ...] = Field(max_length=60)


class Outcome(Strict):
    status: Status
    # Present only for a valid answer. A failed answer is never replaced by the rules.
    checked: Checked | None


def parsed(raw: Any) -> Any:
    if not isinstance(raw, str) or len(raw) > MAX_ANSWER:
        raise ValueError("Not a text of the allowed size.")
    return json.loads(raw, object_pairs_hook=unique_keys, parse_constant=refuse_constant)


def ask(entry: ReleaseEntry, prompt: Prompt, provider: ExtractionProvider, timeout: float = 30.0) -> Outcome:
    """One attempt without a retry. The caller counts every status, so that a failure cannot disappear."""
    try:
        raw = provider.extract(prompt.text, note_message(entry), timeout)
    except TimeoutError:
        return Outcome(status="timed_out", checked=None)
    except ProviderError as error:
        refused = error.category == "provider_safety_blocked"
        return Outcome(status="refused" if refused else "provider_failed", checked=None)
    except Exception:
        return Outcome(status="provider_failed", checked=None)
    try:
        content = parsed(raw)
    except (ValueError, RecursionError, CatalogError):
        return Outcome(status="invalid_json", checked=None)
    try:
        answer = Answer.model_validate_json(json.dumps(content))
        extraction = Extraction(extraction_version=EXTRACTION_VERSION, entry_id=entry.id, records=answer.records)
    except ValidationError:
        return Outcome(status="invalid_schema", checked=None)
    return Outcome(status="valid", checked=check(extraction, entry))
