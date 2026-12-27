"""Version 2 as a graph with the saved state, the pause and the files of version 1.

    start -> model <-> tools
             model -> check -> model, when the answer goes back
                      check -> pause -> save -> end
                               pause -> model, once more
                      check -> save, when no person is asked
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from devresolve.agent import graph as first, store
from devresolve.agent.comparing import Comparer
from devresolve.agent.documents import Documentation
from devresolve.agent.requests import Requests

from . import loop


class Saved(first.Saved, total=False):
    """The state of version 1 and the code, which every step reads again."""

    code: str


def check(state: loop.State) -> loop.State:
    changes = loop.review(state)
    return changes if changes["next"] == "model" else {**changes, "next": "pause" if state["person"] else "save"}


def build(saver: Any, model: Requests, documentation: Documentation, comparer: Comparer, folder: Path) -> Any:
    builder = StateGraph(Saved)
    for name, step in (("model", partial(loop.think, model=model)),
                       ("tools", partial(loop.act, documentation=documentation, comparer=comparer)), ("check", check),
                       ("pause", first.pause), ("save", partial(first.save, folder=folder))):
        builder.add_node(name, first.plain_only(step))
    builder.add_edge(START, "model")
    for name, ways in (("model", ["model", "tools", "check"]), ("check", ["model", "pause", "save"]),
                       ("pause", ["model", "save"])):
        builder.add_conditional_edges(name, lambda state: state["next"], ways)
    builder.add_edge("tools", "model")
    builder.add_edge("save", END)
    return builder.compile(checkpointer=saver)


def run_question(question: str, code: str, *, thread: str, model: Requests, documentation: Documentation,
                 comparer: Comparer, folder: Path, person: bool = False, task: str = "agent-2") -> dict[str, Any]:
    """Start a thread, or go on with it. A finished or a waiting thread is returned as it is, without a request."""
    store.require_name(thread)
    with store.opened(folder) as saver:
        graph = build(saver, model, documentation, comparer, folder)
        snapshot = graph.get_state(first.settings(thread))
        if not snapshot.values and not snapshot.next:
            return first.advance(graph, {**loop.start(question, code, thread, task, model.system_type), "person": person},
                                 thread)
        if (snapshot.values.get("question", question), snapshot.values.get("code", code)) != (question, code):
            raise ValueError("This thread belongs to another question.")
        if snapshot.interrupts or not snapshot.next:
            return first.shown(snapshot)
        return first.advance(graph, None, thread)


def decide(thread: str, decision: str, *, model: Requests, documentation: Documentation, comparer: Comparer,
           folder: Path) -> dict[str, Any]:
    """Give the decision of a person to a waiting thread, and go on."""
    with store.opened(folder) as saver:
        graph = build(saver, model, documentation, comparer, folder)
        snapshot = graph.get_state(first.settings(store.require_name(thread)))
        if not snapshot.interrupts or decision not in snapshot.interrupts[0].value["choices"]:
            raise ValueError("This thread does not wait for this decision.")
        return first.advance(graph, Command(resume=decision), thread)
