"""The agent as a graph with a saved state: model, tools, check, a pause for a person, save.

    start -> model <-> tools
             model -> check -> pause -> save -> end
                               pause -> model, once more
                      check -> save, when no person is asked

The state is saved before the next step starts. A step can run again after a crash, so each step finds what its first
try left behind: a request under its fixed key, a comparison under the hash of its inputs, a file under its name.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import json
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import tracing_context

from devresolve.catalog.files import replace_file

from . import loop, store
from .comparing import Comparer
from .documents import Documentation
from .loop import PROMPT  # noqa: F401  The study names the prompt by it.
from .requests import Requests

DECISIONS = ("approve", "reject", "again")
# The first round, and one more when the person asks for it.
ROUNDS = 2
STEPS = 60


class Saved(TypedDict, total=False):
    """One entry for each part of the state in loop.py. All of it is plain JSON data."""

    question: str
    thread: str
    task: str
    system_type: str
    time: str
    round: int
    person: bool
    contents: list
    must_answer: bool
    steps: list
    searches: list
    comparisons: dict
    passages: dict
    answer: dict | None
    problems: list
    status: str
    decision: str | None
    next: str


def choices(state: loop.State) -> list[str]:
    return [name for name in DECISIONS if (name != "approve" or state["answer"]) and (
        name != "again" or state["round"] < ROUNDS)]


def pause(state: loop.State) -> loop.State:
    """Stop here until a person has decided. The code above `interrupt` runs again then, so it changes nothing."""
    decision = interrupt({"answer": state["answer"], "problems": state["problems"], "choices": choices(state)})
    if decision not in choices(state):
        raise ValueError("This decision is not possible here.")
    if decision == "again":
        return {**loop.round_start(state["question"]), "round": state["round"] + 1}
    return {"decision": decision, "next": "save"}


def save(state: loop.State, folder: Path) -> loop.State:
    """Write the trace, and the answer when a person approved it. The same names again after a restart."""
    result = loop.result_of(state)
    trace = json.dumps([loop.trace_of(result).model_dump(mode="json")], indent=1)
    kept = {name: result[name] for name in ("question", "thread", "time", "system_type", "answer", "supported",
                                            "problems", "passages", "comparisons")}
    files = {"traces": trace, **({"kept": json.dumps(kept, indent=1)} if state["decision"] == "approve" else {})}
    for name, text in files.items():
        (folder / name).mkdir(parents=True, exist_ok=True)
        replace_file(folder / name / f"{state['thread']}.json", (text + "\n").encode("ascii"))
    return {"next": "end"}


def plain_only(step: Callable[[loop.State], loop.State]) -> Callable[[loop.State], loop.State]:
    def checked(state: loop.State) -> loop.State:
        changes = step(state)
        store.require_plain(changes)
        return changes
    return checked


def build(saver: Any, model: Requests, documentation: Documentation, comparer: Comparer, folder: Path) -> Any:
    builder = StateGraph(Saved)
    builder.add_node("model", plain_only(partial(loop.think, model=model)))
    builder.add_node("tools", plain_only(partial(loop.act, documentation=documentation, comparer=comparer)))
    builder.add_node("check", plain_only(lambda state: {
        **loop.review(state), "next": "pause" if state["person"] else "save"}))
    builder.add_node("pause", plain_only(pause))
    builder.add_node("save", plain_only(partial(save, folder=folder)))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", lambda state: state["next"], ["model", "tools", "check"])
    builder.add_edge("tools", "model")
    builder.add_conditional_edges("check", lambda state: state["next"], ["pause", "save"])
    builder.add_conditional_edges("pause", lambda state: state["next"], ["model", "save"])
    builder.add_edge("save", END)
    return builder.compile(checkpointer=saver)


def settings(thread: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}, "recursion_limit": STEPS}


def shown(snapshot: Any) -> dict[str, Any]:
    """The result so far. It waits for a person, or was cut off, or is finished."""
    state = dict(snapshot.values)
    status = "waiting" if snapshot.interrupts else "unfinished" if snapshot.next else None
    return loop.result_of(state, status)


def advance(graph: Any, value: Any, thread: str) -> dict[str, Any]:
    # LangGraph would send its whole state to LangSmith when a variable asks for it. This switch is stronger.
    with tracing_context(enabled=False):
        graph.invoke(value, settings(thread), durability="sync")
        return shown(graph.get_state(settings(thread)))


def run_question(question: str, *, thread: str, model: Requests, documentation: Documentation, comparer: Comparer,
                 folder: Path, person: bool = False, task: str = "agent") -> dict[str, Any]:
    """Start a thread, or go on with it. A finished or a waiting thread is returned as it is, without a request."""
    store.require_name(thread)
    with store.opened(folder) as saver:
        graph = build(saver, model, documentation, comparer, folder)
        snapshot = graph.get_state(settings(thread))
        if not snapshot.values and not snapshot.next:
            return advance(graph, {**loop.start(question, thread, task, model.system_type), "person": person}, thread)
        if snapshot.values.get("question", question) != question:
            raise ValueError("This thread belongs to another question.")
        if snapshot.interrupts or not snapshot.next:
            return shown(snapshot)
        return advance(graph, None, thread)


def decide(thread: str, decision: str, *, model: Requests, documentation: Documentation, comparer: Comparer,
           folder: Path) -> dict[str, Any]:
    """Give the decision of the person to a waiting thread, and go on."""
    with store.opened(folder) as saver:
        graph = build(saver, model, documentation, comparer, folder)
        snapshot = graph.get_state(settings(store.require_name(thread)))
        if not snapshot.interrupts:
            raise ValueError("This thread does not wait for a decision.")
        allowed = snapshot.interrupts[0].value["choices"]
        if decision not in allowed:
            raise ValueError(f"Possible here: {', '.join(allowed)}.")
        return advance(graph, Command(resume=decision), thread)


def listed(folder: Path) -> list[dict[str, Any]]:
    """Every thread of the folder with its state. Nothing runs here."""
    with store.opened(folder) as saver:
        graph = build(saver, None, None, None, folder)
        return [shown(snapshot) for name in store.names(saver)
                if (snapshot := graph.get_state(settings(name))).values.get("thread")]
