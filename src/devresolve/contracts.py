"""Two shared records: one note of a release, and one measured run.

A run has exactly one system type. When some requests of a run end in another way, for example with a
provider failure or a fallback, those requests become a separate record. Totals of different types are
therefore never added together by accident.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Annotated, Any, Literal

from pydantic import Field, StrictFloat, StrictInt, StrictStr, model_validator

from devresolve.catalog.schema import Digest, Literals, RunId, Slug, Strict, digest, refuse_local_paths

ROOT = Path(__file__).resolve().parents[2]
ENTRY_VERSION = 1
RECORD_VERSION = 1

Release = Annotated[str, Field(pattern=r"^\d+\.\d+(?:\.\d+)?$")]
Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:/+=@-]*$", max_length=160)]
Number = StrictInt | StrictFloat
# How scikit-learn marks a note in its own text, for example |Fix|.
TAG_MARK = re.compile(r"\|(?:Major ?Feature|Feature|Efficiency|Enhancement|Fix|API(?: Change)?)\|", re.I)
SystemType = Literal["deterministic", "scripted", "local_model", "hosted_model", "provider_failure", "fallback",
                     "unsupported", "correct_refusal"]


class ReleaseEntry(Strict):
    """One note of the official release notes. The tag is kept apart, because it hints at the effect."""

    entry_version: Literal[1]
    id: Slug
    release: Release
    module: Name
    tag: Slug | None
    text: Annotated[str, Field(min_length=1, max_length=20_000)]
    text_without_tag: Annotated[str, Field(min_length=1, max_length=20_000)]
    # The path inside the official repository, never a path on this computer.
    source_file: Name
    source_hash: Digest
    # Entries with the same group are near copies. An entry without a copy has a group of its own.
    duplicate_group: Slug

    @model_validator(mode="after")
    def tag_is_apart(self):
        refuse_local_paths(self.source_file)
        if TAG_MARK.search(self.text_without_tag):
            raise ValueError("The text without the tag still holds a tag.")
        if self.tag is None and self.text != self.text_without_tag:
            raise ValueError("Without a tag both texts are the same.")
        if self.tag is not None and self.text == self.text_without_tag:
            raise ValueError("A tag must be removed from the second text.")
        return self


class Metric(Strict):
    """A share counts cases, a mean is a sum over cases, and a value is one measurement such as a memory peak."""

    name: Slug
    # The part of the cases that it covers, for example all, family:kmeans or half:check.
    slice: Name = "all"
    kind: Literal["share", "mean", "value"]
    numerator: Number
    denominator: Annotated[StrictInt, Field(ge=0)]

    @model_validator(mode="after")
    def possible(self):
        if not math.isfinite(self.numerator):
            raise ValueError("A metric must be finite.")
        if self.kind == "share" and not (type(self.numerator) is int and 0 <= self.numerator <= self.denominator):
            raise ValueError("A share needs whole counts, with the numerator inside the denominator.")
        if self.kind == "value" and self.denominator != 1:
            raise ValueError("A single measurement has the denominator 1.")
        if self.denominator == 0 and self.numerator != 0:
            raise ValueError("Nothing was counted, so the numerator is 0.")
        return self

    @property
    def result(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None


class CaseResult(Strict):
    case: Name
    family: Name | None
    outcome: Slug
    # None when the case was not decided or has no right answer.
    correct: bool | None
    values: dict[Slug, Number | StrictStr | None] = Field(default_factory=dict, max_length=40)


class RunRecord(Strict):
    """One measured run. Its id is a digest of its content, so an edit is detected."""

    record_version: Literal[1]
    run_id: RunId
    time: Annotated[str, Field(pattern=r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")]
    code_sha: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    tree: Literal["clean", "changed"]
    command: tuple[Annotated[str, Field(min_length=1, max_length=300)], ...] = Field(min_length=1, max_length=40)
    data_hash: Digest
    configuration: dict[Name, Literals] = Field(max_length=60)
    seed: StrictInt | None
    system: Slug
    system_type: SystemType
    metrics: tuple[Metric, ...] = Field(max_length=2000)
    cases: tuple[CaseResult, ...] = Field(max_length=20_000)

    @model_validator(mode="after")
    def intact(self):
        content = self.model_dump(mode="json")
        refuse_local_paths(content)
        for label, keys in (("metric", [(item.name, item.slice) for item in self.metrics]),
                            ("case", [item.case for item in self.cases])):
            if len(set(keys)) != len(keys):
                raise ValueError(f"A run names every {label} once.")
        if self.run_id != record_id(content):
            raise ValueError("The record does not match its id.")
        return self


def record_id(content: dict[str, Any]) -> str:
    return digest({key: value for key, value in content.items() if key != "run_id"})[:16]


def code_state(root: Path = ROOT) -> tuple[str, Literal["clean", "changed"]]:
    """The commit and whether anything tracked or new differs from it. Ignored files do not count."""
    def git(*arguments: str) -> str:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(root), *arguments], check=True, text=True,
                              encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30).stdout
    changes = git("status", "--porcelain", "--untracked-files=normal").strip()
    return git("rev-parse", "HEAD").strip(), "changed" if changes else "clean"


def new_record(*, code: tuple[str, str] | None = None, time: str | None = None, **fields: Any) -> RunRecord:
    """Complete and check a record. The caller states the command as short words without a local path."""
    sha, tree = code or code_state()
    content = {"record_version": RECORD_VERSION, "code_sha": sha, "tree": tree,
               "time": time or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **fields}
    values = json.loads(json.dumps(content, default=plain, allow_nan=False))
    # Both lists are completed first, so that the id also covers a default such as the slice.
    for name, model in (("metrics", Metric), ("cases", CaseResult)):
        values[name] = [model.model_validate_json(json.dumps(item)).model_dump(mode="json") for item in values[name]]
    values["run_id"] = record_id(values)
    return RunRecord.model_validate_json(json.dumps(values, allow_nan=False))


def plain(value: Any) -> Any:
    if isinstance(value, Strict):
        return value.model_dump(mode="json")
    raise TypeError(f"{type(value).__name__} cannot be saved.")
