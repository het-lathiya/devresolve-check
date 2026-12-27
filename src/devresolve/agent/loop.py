"""The steps of one question: ask the model, use the tools, check the answer.

A step gets the state and returns what changes in it. The state is plain JSON data, and the graph and the ordinary loop
use the same steps. The state holds the untouched parts of the model with their thought signatures. The result and the
trace do not.
"""

from __future__ import annotations

from datetime import datetime, timezone
from functools import cache
import json
from pathlib import Path
from typing import Any

from devresolve.extraction.prompts import load_prompt
from devresolve.registry.traces import TRACE_VERSION, TraceRecord, read_trace, trace_id

from . import answers, tools
from .comparing import Comparer
from .documents import Documentation
from .programs import describe
from .requests import FINAL, Requests, request

PROMPTS = Path(__file__).resolve().parent / "prompts"
PROMPT = "agent-v1"
MAX_REQUESTS = 4
MAX_QUESTION = 6000
ANSWER_NOW = "Answer now. No more tool calls. Write the JSON object of the answer and nothing else."
State = dict[str, Any]


@cache
def system_prompt(name: str = PROMPT) -> str:
    return load_prompt(name, PROMPTS).text.rstrip("\n") + "\n" + json.dumps(describe())


def round_start(question: str) -> State:
    """The part that a new round begins again. A question is data, so it goes in as a JSON value."""
    return {"contents": [{"role": "user", "parts": [{"text": json.dumps({"question": question})}]}],
            "must_answer": False, "searches": [], "comparisons": {}, "passages": {}, "answer": None, "problems": [],
            "status": "open", "decision": None, "next": "model"}


def start(question: str, thread: str, task: str, system_type: str) -> State:
    if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION:
        raise ValueError(f"A question is a text of 1 to {MAX_QUESTION} characters.")
    return {"question": question, "thread": thread, "task": task, "system_type": system_type, "round": 1, "steps": [],
            "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **round_start(question)}


def used_in(state: State) -> tools.Used:
    return tools.Used([step for step in state["steps"] if step["round"] == state["round"]])


def think(state: State, model: Requests) -> State:
    """One request. The last one, and every one after a limit is reached, may only answer."""
    used = used_in(state)
    number = used.requests + 1
    last = state["must_answer"] or number >= MAX_REQUESTS or used.only_answer
    contents = state["contents"] + ([{"role": "user", "parts": [{"text": ANSWER_NOW}]}] if last else [])
    body = request(system_prompt(), contents, tools=tools.DECLARATIONS, schema=answers.ANSWER_SCHEMA if last else None)
    # The key is fixed by the place in the run, so a restarted step finds the reply of its first try.
    row = model.ask(state["task"], f"{state['thread']}/{state['round']}/{number}", body)
    parts = row["parts"]
    calls = [part["functionCall"] for part in parts if isinstance(part.get("functionCall"), dict)]
    if parts:
        contents = [*contents, {"role": "model", "parts": parts}]
    changes: State = {"contents": contents}
    outcome, reason, asked = "ok", None, []
    if row["status"] not in FINAL:
        changes |= {"status": "no_answer", "next": "check"}
        outcome, reason = "provider_failure", row["status"]
    elif calls and not last:
        changes["next"] = "tools"
        asked = [str(call.get("name"))[:40] if call.get("name") in (tools.SEARCH, tools.COMPARE) else "unknown_tool"
                 for call in calls]
    else:
        # A call in an answer-only turn has no response, and a later request must not hold it.
        if calls:
            changes["contents"] = contents[:-1]
        found, reason = answers.read_answer(row)
        if found:
            changes |= {"answer": found.model_dump(mode="json"), "status": "answered", "next": "check"}
        elif number < MAX_REQUESTS:
            outcome, changes["must_answer"], changes["next"] = "invalid", True, "model"
        else:
            outcome = "invalid"
            changes |= {"status": "unreadable", "next": "check"}
    step = {"step": "model", "round": state["round"], "number": number, "only_answer": last, "outcome": outcome,
            "reason": reason, "calls": asked, "tries": row["tries"], "seconds": row["all_seconds"],
            "tokens_in": row.get("tokens_in", 0), "tokens_out": row.get("tokens_out", 0),
            "tokens_thought": row.get("tokens_thought", 0)}
    return {**changes, "steps": [*state["steps"], step]}


def act(state: State, documentation: Documentation, comparer: Comparer) -> State:
    """Run the calls of the last turn in their order, and answer all of them in one content."""
    calls = [part["functionCall"] for part in state["contents"][-1]["parts"]
             if isinstance(part.get("functionCall"), dict)]
    steps, parts = list(state["steps"]), []
    searches, comparisons, passages = list(state["searches"]), dict(state["comparisons"]), dict(state["passages"])
    for call in calls:
        response, row = tools.use(call, used_in({**state, "steps": steps}), documentation, comparer)
        steps.append({**row, "round": state["round"]})
        parts.append(tools.response_part(call, response))
        if "passages" in row:
            passages |= {item["id"]: item["text"] for item in response["passages"]}
            searches.append({name: row[name] for name in ("query", "version", "passages")})
        if "comparison" in row:
            comparisons[row["comparison"]] = response
    return {"steps": steps, "contents": [*state["contents"], {"role": "user", "parts": parts}], "searches": searches,
            "comparisons": comparisons, "passages": passages, "next": "model"}


def review(state: State) -> State:
    """The check without a model. An answer with a problem stays visible and is marked as not supported."""
    found = state["answer"] and answers.Answer.model_validate_json(json.dumps(state["answer"]))
    problems = answers.check(found, state["passages"], state["comparisons"]) if found else []
    step = {"step": "check", "round": state["round"], "outcome": "ok" if found and not problems else "invalid",
            "problems": len(problems), "seconds": 0.0}
    return {"problems": problems, "steps": [*state["steps"], step]}


def result_of(state: State, status: str | None = None) -> dict[str, Any]:
    """Everything that a report may use. No content of a request and no thought signature is in it.

    `requests` counts the turns of the model, at most four in a round. `repeats` counts the extra requests that were
    needed because no reply came back.
    """
    turns = [step for step in state["steps"] if step["step"] == "model"]
    calls = [step for step in state["steps"] if step["step"] in (tools.SEARCH, tools.COMPARE, "unknown_tool")]
    return {
        **{name: state[name] for name in ("question", "thread", "task", "time", "system_type", "round", "answer",
                                          "problems", "searches", "comparisons", "passages", "steps", "decision")},
        "status": status or state["status"], "supported": state["answer"] is not None and not state["problems"],
        "requests": len(turns), "repeats": sum(step["tries"] - 1 for step in turns),
        "tool_calls": sum(not step.get("over_limit") for step in calls),
        "refused": sum(step["outcome"] == "refused" for step in calls),
        "tokens_in": sum(step["tokens_in"] for step in turns), "tokens_out": sum(step["tokens_out"] for step in turns),
        "tokens_thought": sum(step["tokens_thought"] for step in turns),
        "seconds": round(sum(step["seconds"] for step in state["steps"]), 3)}


def trace_step(step: dict[str, Any]) -> dict[str, Any]:
    name = {"model": "provider_attempt", tools.SEARCH: "retrieve", tools.COMPARE: "compare", "unknown_tool": "decide",
            "check": "validate"}[step["step"]]
    counts = {"tool_calls": 1}
    if step["step"] == "model":
        counts = {"attempts": step["tries"], "retries": step["tries"] - 1, "input_tokens": step["tokens_in"],
                  "output_tokens": step["tokens_out"]}
    elif step["step"] == "check":
        counts = {"rejected": step["problems"]}
    elif step["step"] == tools.SEARCH:
        counts["passages"] = len(step.get("passages", ()))
    return {"step": name, "outcome": step["outcome"], "milliseconds": round(step["seconds"] * 1000, 3),
            "counts": counts}


def trace_of(result: dict[str, Any]) -> TraceRecord:
    """The run in the form of the other traces of the registry: fixed words, times and counts, and no free text."""
    answer = result["answer"]
    end = "invalid" if not result["supported"] else "undecided" if answer["verdict"] == answers.UNKNOWN else "ok"
    steps = [*map(trace_step, result["steps"]), {"step": "answer", "outcome": end, "milliseconds": 0.0, "counts": {}}]
    content = {"trace_version": TRACE_VERSION, "time": result["time"], "system_type": result["system_type"],
               "run_id": None, "outcome": "finished", "steps": steps}
    return read_trace({**content, "trace_id": trace_id(content)})
