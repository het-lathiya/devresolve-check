"""Let the local model choose input values for the search loop.

The model sees the two calls, the allowed values, the evidence once it asked for it, and the verdicts of earlier
tries. It names only the settings that it changes, and code fills the others with the start value. The loop in
`src/devresolve/search/agent.py` checks the whole input again, owns the tools and the budget, and the verifier decides.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from typing import Any, Literal

from devresolve.catalog.loader import CatalogError
from devresolve.search.agent import TOOLS
from devresolve.search.schema import PREFIX, assemble

from .writer import Reply, Turn, first_object, parsed

MOST_TOKENS = 200
SEEN = {"same_on_tested_inputs": "equal", "warns": "equal", "unresolved": "no decision"}
Problem = Literal["invalid_output", "unsupported_field", "unknown_tool"]


def flat(given: dict[str, Any]) -> dict[str, Any]:
    return {**{name: value for name, value in given.items() if name != "parameters"},
            **{PREFIX + name: value for name, value in given["parameters"].items()}}


def short(name: str) -> str:
    return name.removeprefix(PREFIX)


def choices(schema: dict[str, Any]) -> dict[str, Any]:
    """Only the settings that can be changed. One allowed value is no choice."""
    return {name: domain for name, domain in schema.items()
            if (len(domain) > 1 if isinstance(domain, list) else domain["low"] != domain["high"])}


def described(schema: dict[str, Any], start: dict[str, Any]) -> str:
    lines = []
    for name, domain in choices(schema).items():
        allowed = (f"one of {json.dumps(domain)}" if isinstance(domain, list) else
                   f"{'whole' if domain['type'] == 'whole' else 'real'} number from {domain['low']} to {domain['high']}")
        lines.append(f"- {short(name)}: {allowed}, start value {json.dumps(start[name])}")
    return "\n".join(lines)


def evidence_lines(evidence: Any) -> list[str]:
    """One line for each fact. The words stay as they are, and a line break in them cannot start a new part."""
    if not evidence:
        return []
    facts = {name.replace("_", " "): "; ".join(map(str, value)) if isinstance(value, list) else str(value)
             for name, value in evidence.items() if value}
    return ["Evidence:", *(f"- {name}: {' '.join(words.split())}" for name, words in facts.items())]


def message(context: dict[str, Any]) -> str:
    """The pair and the state of the search. All of it is data."""
    start = flat(context["example_input"])
    pair = (f"Old call: {context['old_call']}\nNew call: {context['new_call']}\n"
            f"Settings:\n{described(context['schema'], start)}")
    tried = []
    for item in context["tried"]:
        given = flat(item["input"])
        changed = {short(name): value for name, value in given.items() if value != start[name]}
        tried.append(f"{json.dumps(changed)} -> {SEEN.get(item['verdict'], 'different')}")
    lines = [pair, *evidence_lines(context["evidence"]),
             "Tried inputs:\n" + "\n".join(tried) if tried else "Tried inputs: none",
             f"Offered tools: {', '.join(tool for tool in context['tools'] if tool != 'ask_question')}",
             f"Inputs left: {context['runs_left']}",
             f"Your last answer was refused: {context['problem']}" if context["problem"] else None, "Your next step:"]
    return "\n".join(line for line in lines if line)


def meant(value: Any, domain: Any) -> Any:
    """The same value in the form that the schema asks for. Whether it is allowed is decided later."""
    if isinstance(value, str) and domain is not None and not (isinstance(domain, list) and value in domain):
        # A number or true in quotation marks.
        try:
            value = parsed(value)
        except (ValueError, RecursionError):
            return value
    real = isinstance(domain, dict) and domain["type"] == "real"
    # A number too large for any setting stays as it is and is refused later.
    return float(value) if real and type(value) is int and abs(value) < 10**9 else value


def step_of(content: Any) -> Any:
    """The short forms as a step of the loop: settings beside the tool are one input, and a bare list is a run."""
    if isinstance(content, dict) and set(content) == {"inputs"}:
        return {"tool": "run_verifier", **content}
    if isinstance(content, dict) and content.get("tool") == "run_verifier" and "inputs" not in content:
        return {"tool": "run_verifier", "inputs": [{name: value for name, value in content.items() if name != "tool"}]}
    return content


def complete(content: Any, context: dict[str, Any]) -> Any:
    """Fill every named input up with the start values. An unknown name stays in, so that the loop refuses it."""
    if not isinstance(content, dict) or content.get("tool") != "run_verifier" or not isinstance(
            content.get("inputs"), list) or not all(isinstance(item, dict) for item in content["inputs"]):
        return content
    start, schema = flat(context["example_input"]), context["schema"]
    known = {short(name): name for name in schema}
    inputs = []
    for item in content["inputs"]:
        named = {known.get(name, name): value for name, value in item.items()}
        named = {name: meant(value, schema.get(name)) for name, value in named.items()}
        inputs.append(assemble({**start, **named}))
    return {**content, "inputs": inputs}


def problem_of(content: Any, context: dict[str, Any]) -> Problem | None:
    """Name the fault for the count. The loop itself decides what is accepted."""
    if not isinstance(content, dict) or not isinstance(content.get("tool"), str):
        return "invalid_output"
    if content["tool"] not in TOOLS:
        return "unknown_tool"
    if content["tool"] == "run_verifier" and isinstance(content.get("inputs"), list):
        known = {short(name) for name in context["schema"]}
        if any(isinstance(item, dict) and set(item) - known for item in content["inputs"]):
            return "unsupported_field"
    return None


@dataclass(frozen=True)
class Call:
    reply: Reply
    problem: Problem | None


class LocalProposer:
    """A provider for `run_agent`. It keeps every call, so that a study can count time and faults."""

    system_type: Literal["local_model"] = "local_model"

    def __init__(self, writer: Any, turns: Sequence[Turn]):
        self.writer, self.turns = writer, turns
        self.calls: list[Call] = []

    def propose(self, context: dict[str, Any], timeout: float) -> str:
        # The generation ends by itself a little earlier than the loop stops waiting.
        reply = self.writer.write(self.turns, message(context), MOST_TOKENS, max(1.0, timeout - 2))
        if reply.ended == "time":
            self.calls.append(Call(reply, None))
            raise TimeoutError
        try:
            content = step_of(parsed(first_object(reply.text)))
        except (ValueError, RecursionError, CatalogError):
            self.calls.append(Call(reply, "invalid_output"))
            return reply.text
        self.calls.append(Call(reply, problem_of(content, context)))
        return json.dumps(complete(content, context))


class OneAnswer:
    """The rival without feedback: the evidence is given, the model answers once, and nothing is asked again."""

    system_type: Literal["local_model"] = "local_model"

    def __init__(self, inner: LocalProposer):
        self.inner = inner
        self.answer: str | TimeoutError | None = None

    def propose(self, context: dict[str, Any], timeout: float) -> str:
        if "look_up_evidence" in context["tools"]:
            return json.dumps({"tool": "look_up_evidence"})
        if context["tried"]:
            return json.dumps({"tool": "stop", "reason": "There is only one answer."})
        if self.answer is None:
            # A time-out leaves this behind, so the second attempt of the loop fails alike without a new call.
            self.answer = TimeoutError()
            self.answer = self.inner.propose({**context, "tools": ["run_verifier"]}, timeout)
        if isinstance(self.answer, TimeoutError):
            raise self.answer
        return self.answer
