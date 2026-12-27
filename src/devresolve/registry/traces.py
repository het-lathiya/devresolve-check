"""A redacted trace: which steps a run took, how each one ended, how long it took and a few counts.

Nothing is cleaned here. Every word of a trace comes from a fixed list, so a report, a path, an address or a key
has no place to go. A value that is not on a list is refused, and the refusal does not repeat it.

    with Trace("scripted") as trace:
        with trace.step("provider_attempt") as step:
            ask_the_provider()
            step.count("attempts")
    registry.save_trace(trace.record)
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from time import perf_counter
from typing import Annotated, Literal, get_args

from pydantic import Field, StrictFloat, StrictInt, ValidationError, model_validator

from devresolve.catalog.schema import Digest, RunId, Strict, digest
from devresolve.contracts import SystemType

TRACE_VERSION = 1
MAX_BYTES = 64 * 1024 * 1024
StepName = Literal["read_input", "retrieve", "rank", "propose", "provider_attempt", "validate", "lookup", "check",
                   "compare", "verify", "extract", "score", "decide", "answer"]
Outcome = Literal["ok", "nothing_found", "undecided", "refused", "invalid", "budget_exhausted", "timed_out",
                  "provider_failure", "interrupted", "error"]
CountName = Literal["attempts", "retries", "tool_calls", "candidates", "proposals", "accepted", "rejected",
                    "duplicates", "passages", "findings", "cases", "tests", "input_tokens", "output_tokens"]
Amount = Annotated[StrictInt, Field(ge=0, le=10**12)]


class TraceError(ValueError):
    """The trace holds something that is not on the fixed lists. The message never repeats it."""


class Step(Strict):
    step: StepName
    outcome: Outcome
    milliseconds: Annotated[StrictFloat, Field(ge=0, le=1e10)]
    counts: dict[CountName, Amount] = Field(default_factory=dict)


class TraceRecord(Strict):
    """One trace. Its id is a digest of its content, so an edit is detected."""

    trace_version: Literal[1]
    trace_id: Digest
    time: Annotated[str, Field(pattern=r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")]
    system_type: SystemType
    # The measured run that this trace belongs to, when there is one.
    run_id: RunId | None
    outcome: Literal["finished", "interrupted", "error"]
    steps: tuple[Step, ...] = Field(max_length=10_000)

    @model_validator(mode="after")
    def intact(self):
        if self.trace_id != trace_id(self.model_dump(mode="json")):
            raise ValueError("The trace does not match its id.")
        return self

    @property
    def provider_failures(self) -> int:
        return sum(item.outcome == "provider_failure" for item in self.steps)


def trace_id(content: dict) -> str:
    return digest({key: value for key, value in content.items() if key != "trace_id"})


def read_trace(content: object) -> TraceRecord:
    try:
        return TraceRecord.model_validate_json(json.dumps(content, allow_nan=False))
    except (ValidationError, TypeError, ValueError, RecursionError):
        # The usual message names the field, and an unknown field name can itself be private text.
        raise TraceError("The trace has an unknown field, a word that is not on the lists, or was changed.") from None


def read_traces(path: Path) -> list[TraceRecord]:
    try:
        if path.stat().st_size > MAX_BYTES:
            raise TraceError("The trace file is too large.")
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
        raise TraceError("The trace file could not be read.") from None
    if type(content) is not list:
        raise TraceError("A trace file is a JSON array.")
    return [read_trace(item) for item in content]


def listed(value: object, allowed: object, label: str) -> str:
    if type(value) is not str or value not in get_args(allowed):
        raise TraceError(f"This {label} is not on the fixed list.")
    return value


class OpenStep:
    """One running step. Leaving it with an exception records how it ended, never the message."""

    def __init__(self, trace: Trace, name: str):
        self._trace, self._name = trace, listed(name, StepName, "step name")
        self._counts: dict[str, int] = {}
        self._outcome = "ok"
        self._started = 0.0

    def outcome(self, value: str) -> None:
        self._outcome = listed(value, Outcome, "outcome")

    def count(self, name: str, amount: int = 1) -> None:
        listed(name, CountName, "count name")
        total = self._counts.get(name, 0) + amount if type(amount) is int and amount >= 0 else -1
        if not 0 <= total <= 10**12:
            raise TraceError("A count is a whole number from 0.")
        self._counts[name] = total

    def __enter__(self) -> OpenStep:
        self._started = perf_counter()
        return self

    def __exit__(self, kind, error, _) -> None:
        if kind is not None and not issubclass(kind, Exception):
            self._outcome = "interrupted"
        elif kind is not None and self._name == "provider_attempt":
            # Whatever went wrong inside the attempt, the provider gave no usable answer.
            self._outcome = "provider_failure"
        elif kind is not None:
            self._outcome = "timed_out" if issubclass(kind, TimeoutError) else "error"
        self._trace._steps.append({"step": self._name, "outcome": self._outcome, "counts": self._counts,
                                   "milliseconds": round((perf_counter() - self._started) * 1000, 3)})


class Trace:
    """Collects steps. The record is complete when the block ends, also after an exception."""

    def __init__(self, system_type: str, run_id: str | None = None):
        self._system_type, self._run_id = listed(system_type, SystemType, "system type"), run_id
        if run_id is not None and not (type(run_id) is str and re.fullmatch(r"[0-9a-f]{16}", run_id)):
            raise TraceError("A trace names a run by its id.")
        self._time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._steps: list[dict] = []
        self._record: TraceRecord | None = None

    def step(self, name: str) -> OpenStep:
        return OpenStep(self, name)

    @property
    def record(self) -> TraceRecord:
        if self._record is None:
            raise TraceError("The trace is still open.")
        return self._record

    def __enter__(self) -> Trace:
        return self

    def __exit__(self, kind, error, _) -> None:
        outcome = "finished" if kind is None else "error" if issubclass(kind, Exception) else "interrupted"
        content = {"trace_version": TRACE_VERSION, "time": self._time, "system_type": self._system_type,
                   "run_id": self._run_id, "outcome": outcome, "steps": self._steps}
        self._record = read_trace({**content, "trace_id": trace_id(content)})


def summary(record: TraceRecord) -> dict:
    return {**record.model_dump(mode="json"), "provider_failures": record.provider_failures,
            "milliseconds": round(math.fsum(item.milliseconds for item in record.steps), 3)}
