"""Shared contract for catalog entries and saved comparison runs."""

from __future__ import annotations

from hashlib import sha256
import json
import math
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, field_validator, model_validator

PRIOR = "1.3.2"
TARGET = "1.8.0"
CATALOG_VERSION = 1
RUN_VERSION = 1

Kind = Literal["removed", "renamed", "default_changed", "added", "deprecated", "behaviour"]
Status = Literal["verified", "documented_only", "untriaged"]
Verdict = Literal["same_on_tested_inputs", "same_after_alignment", "within_random_variation", "changed_default",
                  "behaviour_change", "breaks", "warns", "unresolved", "not_tested"]
FLAGGED = frozenset({"changed_default", "behaviour_change", "breaks", "warns"})
UNCHANGED = frozenset({"same_on_tested_inputs", "same_after_alignment", "within_random_variation"})

Slug = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$", max_length=120)]
Symbol = Annotated[str, Field(pattern=r"^sklearn(?:\.[A-Za-z][A-Za-z0-9_]*)+$", max_length=160)]
Parameter = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$", max_length=80)]
Text = Annotated[str, Field(min_length=1, max_length=600)]
RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Literals = StrictBool | StrictInt | StrictFloat | StrictStr | None
# Saved files are public, so they must not carry paths from the machine that wrote them.
LOCAL_PATH = re.compile(r"(?i)(?:\b[a-z]:[\\/]|\\\\[^\\]|/(?:users|home|root|tmp|var|private|mnt)/|site-packages)")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return sha256(canonical(value).encode("ascii")).hexdigest()


def strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


def refuse_local_paths(value: Any):
    if any(LOCAL_PATH.search(item) for item in strings(value)):
        raise ValueError("Saved data must not contain a local path.")


class Condition(Strict):
    """One typed fact about a call. An entry applies when all its conditions are met."""

    parameter: Parameter
    # Positional means given without its name, for a parameter that moved or became keyword only.
    state: Literal["absent", "present", "equals", "positional"]
    value: Literals = None
    # Where the prior version accepts it without its name. None means keyword only. The place of
    # the entry's own parameter is stated once, on the entry.
    position: Annotated[int, Field(ge=0, le=60)] | None = None

    @model_validator(mode="after")
    def typed_value(self):
        given = "value" in self.model_fields_set
        if given != (self.state == "equals"):
            raise ValueError("Only an equals condition carries a value.")
        if type(self.value) is float and not math.isfinite(self.value):
            raise ValueError("A condition value must be finite.")
        return self

    def met_by(self, value: Any) -> bool:
        """Compare with a known literal. True is never equal to 1, nor 1 to 1.0."""
        return self.state == "equals" and type(value) is type(self.value) and value == self.value

    @property
    def text(self) -> str:
        if self.state == "equals":
            return f"{self.parameter} is {self.value!r}"
        return f"{self.parameter} is " + {"absent": "not set", "present": "set", "positional": "passed by position"}[self.state]


class Evidence(Strict):
    """A short own summary of a documented fact, located by version, object and section."""

    version: Literal["1.3.2", "1.8.0"]
    source: Literal["docstring", "changelog", "signature"]
    object: Symbol
    section: Annotated[str, Field(min_length=1, max_length=120)]
    summary: Text


class Entry(Strict):
    id: Slug
    family: Slug
    symbol: Symbol
    # Other public paths of the same object.
    aliases: tuple[Symbol, ...] = Field(default=(), max_length=20)
    parameter: Parameter | None
    # Where the prior version accepts the parameter without its name. None means keyword only, or
    # that only the keyword is affected because a new name took over the same place.
    position: Annotated[int, Field(ge=0, le=60)] | None = None
    kind: Kind
    prior: Literal["1.3.2"]
    target: Literal["1.8.0"]
    conditions: tuple[Condition, ...] = Field(max_length=6)
    old_behaviour: Text
    new_behaviour: Text
    action: Text | None
    verdict: Verdict
    evidence: tuple[Evidence, ...] = Field(max_length=8)
    run_ids: tuple[RunId, ...] = Field(max_length=40)
    status: Status
    reason: Text | None = None

    @model_validator(mode="after")
    def consistent(self):
        refuse_local_paths(self.model_dump(mode="json"))
        names = [item.parameter for item in self.conditions]
        if len(set(names)) != len(names):
            raise ValueError("Conditions must name different parameters.")
        if self.position is not None and self.parameter is None:
            raise ValueError("A position needs a parameter.")
        if any(item.state == "positional" and (item.parameter != self.parameter or self.position is None)
               for item in self.conditions):
            raise ValueError("A positional condition needs the position of its parameter.")
        if any(item.position is not None and item.parameter == self.parameter for item in self.conditions):
            raise ValueError("The entry states the position of its own parameter.")
        if self.symbol in self.aliases or len(set(self.aliases)) != len(self.aliases):
            raise ValueError("Aliases must be other unique paths.")
        if len(set(self.run_ids)) != len(self.run_ids):
            raise ValueError("Run ids must be unique.")
        if self.status == "verified":
            if not self.run_ids:
                raise ValueError("A verified entry needs a saved run.")
            if self.verdict == "not_tested":
                raise ValueError("A verified entry cannot be untested.")
        else:
            if self.run_ids or self.verdict != "not_tested":
                raise ValueError("Only a verified entry carries runs or a tested verdict.")
            if self.status == "documented_only" and not self.evidence:
                raise ValueError("A documented entry needs documentation evidence.")
            if self.status == "untriaged" and not self.reason:
                raise ValueError("An untriaged entry needs a reason.")
        return self

    @property
    def disposition(self) -> Literal["finding", "review", "none"]:
        """What a checker reports when a call meets every condition of this entry."""
        if self.status == "untriaged" or self.verdict == "unresolved":
            return "review"
        if self.verdict in FLAGGED:
            return "finding"
        if self.verdict in UNCHANGED or self.kind == "added":
            return "none"
        return "finding"


class Catalog(Strict):
    catalog_version: Literal[1]
    prior: Literal["1.3.2"]
    target: Literal["1.8.0"]
    entries: tuple[Entry, ...] = Field(max_length=2000)

    @model_validator(mode="after")
    def unique(self):
        ids = [entry.id for entry in self.entries]
        if len(set(ids)) != len(ids):
            raise ValueError("Entry ids must be unique.")
        return self

    @property
    def digest(self) -> str:
        return digest(self.model_dump(mode="json"))

    def for_symbol(self, symbol: str) -> tuple[Entry, ...]:
        return tuple(entry for entry in self.entries if symbol == entry.symbol or symbol in entry.aliases)


class Environment(Strict):
    """Package versions reported by the process that produced one side of a run."""

    python: Annotated[str, Field(pattern=r"^3\.\d+\.\d+$")]
    scikit_learn: Literal["1.3.2", "1.8.0"]
    numpy: str
    scipy: str
    joblib: str
    threadpoolctl: str
    platform: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")]


class Run(Strict):
    """One finite comparison. Its id is a digest of its content, so an edit is detected."""

    run_version: Literal[1]
    id: RunId
    fixture: Slug
    prior_environment: Environment
    target_environment: Environment
    prior_inputs: dict[str, Any]
    target_inputs: dict[str, Any]
    seeds: tuple[int, ...] = Field(max_length=500)
    rule: Slug
    tolerance: dict[str, StrictInt | StrictFloat]
    prior_result: Any
    target_result: Any
    comparison: dict[str, Any]
    verdict: Verdict
    code_hash: Digest

    @field_validator("verdict")
    @classmethod
    def tested(cls, value):
        if value == "not_tested":
            raise ValueError("A saved run has been tested.")
        return value

    @model_validator(mode="after")
    def intact(self):
        content = self.model_dump(mode="json")
        refuse_local_paths(content)
        if self.id != run_id(content):
            raise ValueError("The run does not match its id.")
        return self


def run_id(content: dict[str, Any]) -> str:
    return digest({key: value for key, value in content.items() if key != "id"})[:16]
