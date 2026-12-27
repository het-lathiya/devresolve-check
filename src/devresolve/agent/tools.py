"""The two tools: what the service is told about them, and how one call of a model is checked and run.

Every call gets a response, also a refused one, because the service wants one for each call. A refused call counts as a
tool call. Its reason is short and never repeats what was sent.
"""

from __future__ import annotations

import json
from time import perf_counter
from typing import Annotated, Any, Literal

from pydantic import Field, StrictInt, ValidationError

from devresolve.catalog.schema import PRIOR, TARGET, Strict
from devresolve.verifier.registry import Choice, Refused

from .comparing import Comparer
from .documents import Documentation
from .programs import PROGRAMS, SEEDS

SEARCH, COMPARE = "search_documentation", "run_comparison"
MAX_CALLS, MAX_COMPARISONS = 6, 3
WORK_SECONDS = 120.0
# Kept for the answer, so a comparison never takes all of the time.
ANSWER_SECONDS = 25.0
SHORTEST_RUN = 5.0
TYPES = {bool: "boolean", int: "integer", float: "number", str: "string", type(None): "null"}


class SearchCall(Strict):
    query: Annotated[str, Field(min_length=1, max_length=300, pattern=r"\S")]
    version: Literal["1.3.2", "1.8.0"]


class CompareCall(Strict):
    program: Annotated[str, Field(min_length=1, max_length=100)]
    inputs: dict[str, Any]
    seeds: StrictInt = 0


def input_types() -> dict[str, Any]:
    """Every input name with the types that some program takes. The exact values stand in the list of programs."""
    found: dict[str, set[str]] = {}
    for known in PROGRAMS.values():
        for name, kind in known.inputs.items():
            values = kind.values if isinstance(kind, Choice) else (kind.low,)
            found.setdefault(name, set()).update(TYPES[type(value)] for value in values)
    return {name: {"type": next(iter(kinds))} if len(kinds) == 1 else {
                "anyOf": [{"type": one} for one in sorted(kinds)]}
            for name, kinds in sorted(found.items())}


DECLARATIONS: list[dict[str, Any]] = [
    {"name": SEARCH,
     "description": "Search the documentation of one exact scikit-learn version. Returns at most five passages, each "
                    "with its id and its text.",
     "parametersJsonSchema": {
         "type": "object", "required": ["query", "version"], "additionalProperties": False,
         "properties": {"query": {"type": "string", "description": "A few words, such as a class and a parameter."},
                        "version": {"type": "string", "enum": [PRIOR, TARGET]}}}},
    {"name": COMPARE,
     "description": "Run one reviewed program with the same inputs on scikit-learn 1.3.2 and 1.8.0. Returns the values "
                    "or the error of each version, and whether they agree: yes, no, by_chance or not_decided.",
     "parametersJsonSchema": {
         "type": "object", "required": ["program", "inputs", "seeds"], "additionalProperties": False,
         "properties": {"program": {"type": "string", "enum": list(PROGRAMS)},
                        "inputs": {"type": "object", "properties": input_types(),
                                   "description": "One single value for each input, never a list. Leave out what the "
                                                  "named program does not take."},
                        "seeds": {"type": "integer",
                                  "description": f"How many seeds, {SEEDS[0]} to {SEEDS[1]}. 0 for a program without "
                                                 "seeds."}}}}]


class Used:
    """What a round has used so far. It is counted from the saved steps, so a restart cannot forget anything."""

    def __init__(self, steps: list[dict[str, Any]]):
        tools = [step for step in steps if step["step"] in (SEARCH, COMPARE, "unknown_tool")]
        self.requests = sum(step["step"] == "model" for step in steps)
        # A call beyond the limit was answered and did nothing. It is not one of the six.
        self.calls = sum(not step.get("over_limit") for step in tools)
        self.comparisons = sum(step["step"] == COMPARE and step["outcome"] != "refused" for step in tools)
        self.seconds = sum(step["seconds"] for step in steps)

    @property
    def seconds_left(self) -> float:
        return WORK_SECONDS - self.seconds

    @property
    def only_answer(self) -> bool:
        return self.calls >= MAX_CALLS or self.seconds_left <= ANSWER_SECONDS


def search(arguments: Any, documentation: Documentation) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        given = SearchCall.model_validate(arguments)
    except ValidationError:
        raise Refused(f"{SEARCH} takes query, a text of 1 to 300 characters, and version, which is {PRIOR} or "
                      f"{TARGET}.") from None
    found = documentation.search(given.query, given.version)
    return {"passages": found}, {"outcome": "ok" if found else "nothing_found", "query": given.query,
                                 "version": given.version, "passages": [item["id"] for item in found]}


def compare(arguments: Any, comparer: Comparer, used: Used) -> tuple[dict[str, Any], dict[str, Any], float]:
    try:
        given = CompareCall.model_validate(arguments)
    except ValidationError:
        raise Refused(f"{COMPARE} takes program, a name, inputs, an object, and seeds, a whole number.") from None
    if used.comparisons >= MAX_COMPARISONS:
        raise Refused(f"The limit of {MAX_COMPARISONS} comparisons is reached.")
    seconds = used.seconds_left - ANSWER_SECONDS
    if seconds < SHORTEST_RUN:
        raise Refused("There is no time left for a comparison.")
    result, taken = comparer.timed(given.program, given.inputs, given.seeds, seconds)
    problems = {result[version].get("problem") for version in (PRIOR, TARGET)}
    outcome = "timed_out" if "timeout" in problems else "undecided" if result["agree"] == "not_decided" else "ok"
    return result, {"outcome": outcome, "program": given.program, "comparison": result["id"],
                    "agree": result["agree"]}, taken


def use(call: dict[str, Any], used: Used, documentation: Documentation,
        comparer: Comparer) -> tuple[dict[str, Any], dict[str, Any]]:
    """The response for the model and the row of the trace."""
    name = call.get("name")
    known = name if name in (SEARCH, COMPARE) else "unknown_tool"
    started, taken, more = perf_counter(), None, {}
    try:
        if used.calls >= MAX_CALLS:
            more = {"over_limit": True}
            raise Refused(f"The limit of {MAX_CALLS} tool calls is reached.")
        if known == "unknown_tool":
            raise Refused(f"There is no tool with this name. The tools are {SEARCH} and {COMPARE}.")
        # A call without arguments can come without the field.
        arguments = call.get("args", {})
        if known == SEARCH:
            response, row = search(arguments, documentation)
        else:
            response, row, taken = compare(arguments, comparer, used)
    except Refused as refusal:
        response, row = {"error": str(refusal)}, {"outcome": "refused", "reason": str(refusal), **more}
    return response, {"step": known, **row, "seconds": round(perf_counter() - started, 3) if taken is None else taken}


def response_part(call: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """The part that answers this call. An id of the service is sent back, because it joins the two."""
    given = {"id": call["id"]} if "id" in call else {}
    return {"functionResponse": {**given, "name": str(call.get("name")), "response": json.loads(json.dumps(response))}}
