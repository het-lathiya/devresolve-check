"""The public catalog: the shape of the file that the API and the website read.

The file is written by a command of the private project from the full catalog. It holds only what is safe
to show: no local path, no source text and no open question. The server needs nothing else from the checker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

ROOT = Path(__file__).resolve().parents[2]
PUBLIC_CATALOG = ROOT / "data" / "catalog" / "public.json"
MAX_BYTES = 4 * 1024 * 1024

PublicStatus = Literal["verified", "documented only"]
PublicVerdict = Literal["same_on_tested_inputs", "same_after_alignment", "within_random_variation", "changed_default",
                        "behaviour_change", "breaks", "warns", "unresolved", "not_tested"]
Slug = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$", max_length=120)]
Symbol = Annotated[str, Field(pattern=r"^sklearn(?:\.[A-Za-z][A-Za-z0-9_]*)+$", max_length=160)]
Text = Annotated[str, Field(min_length=1, max_length=600)]
RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")]
Link = Annotated[str, Field(pattern=r"^https://scikit-learn\.org/1\.(?:3|8)/modules/generated/[A-Za-z0-9_.]+\.html$")]


class Public(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class PublicEvidence(Public):
    """A short own summary of a documented fact. Without a documentation page there is no link."""

    version: Literal["1.3.2", "1.8.0"]
    source: Literal["docstring", "changelog", "signature"]
    object: Symbol
    section: Annotated[str, Field(min_length=1, max_length=120)]
    summary: Text
    url: Link | None


class PublicEntry(Public):
    id: Slug
    family: Slug
    symbol: Symbol
    aliases: tuple[Symbol, ...]
    parameter: Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$", max_length=80)] | None
    kind: Literal["removed", "renamed", "default_changed", "added", "deprecated", "behaviour"]
    status: PublicStatus
    verdict: PublicVerdict
    # Which calls are meant, in words. None means every call.
    condition: Text | None
    old_behaviour: Text
    new_behaviour: Text
    action: Text | None
    evidence: tuple[PublicEvidence, ...]
    run_ids: tuple[RunId, ...]

    @model_validator(mode="after")
    def honest(self):
        if (self.status == "verified") != bool(self.run_ids) or (self.status == "verified") == (
                self.verdict == "not_tested"):
            raise ValueError("Exactly a verified entry has runs and a tested verdict.")
        return self


class PublicRun(Public):
    """What a saved comparison run asked and what it found."""

    question: Slug
    verdict: PublicVerdict
    # 0 means one fixed input without a random choice.
    seeds: Annotated[StrictInt, Field(ge=0)]


class PublicCounts(Public):
    entries: StrictInt
    verified: StrictInt
    documented_only: StrictInt
    runs: StrictInt


class PublicCatalog(Public):
    public_version: Literal[1]
    prior: Literal["1.3.2"]
    target: Literal["1.8.0"]
    # The digest of the full catalog that this file was made from.
    catalog_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    counts: PublicCounts
    entries: tuple[PublicEntry, ...]
    runs: dict[RunId, PublicRun]

    @model_validator(mode="after")
    def complete(self):
        ids = [entry.id for entry in self.entries]
        if ids != sorted(set(ids)):
            raise ValueError("Entries are sorted by a unique id.")
        cited = {run for entry in self.entries for run in entry.run_ids}
        if cited != set(self.runs):
            raise ValueError("The file holds exactly the runs that its entries cite.")
        verified = sum(entry.status == "verified" for entry in self.entries)
        if self.counts != PublicCounts(entries=len(ids), verified=verified, documented_only=len(ids) - verified,
                                       runs=len(cited)):
            raise ValueError("The counts do not match the entries.")
        return self


def read_public_catalog(path: Path = PUBLIC_CATALOG) -> PublicCatalog:
    """Raise OSError or ValueError when the file is missing, too large or not exactly this shape."""
    with path.open("rb") as stream:
        content = stream.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise ValueError("The public catalog is too large.")
    # Loaded first, because strict mode takes a JSON array for a tuple only from JSON text.
    return PublicCatalog.model_validate_json(json.dumps(json.loads(content)))
