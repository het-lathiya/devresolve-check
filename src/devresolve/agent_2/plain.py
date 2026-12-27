"""Version 2 as an ordinary loop. It saves no state and has no pause."""

from __future__ import annotations

from typing import Any

from devresolve.agent.comparing import Comparer
from devresolve.agent.documents import Documentation
from devresolve.agent.loop import result_of
from devresolve.agent.requests import Requests

from . import loop


def run_question(question: str, code: str, *, thread: str, model: Requests, documentation: Documentation,
                 comparer: Comparer, task: str = "agent-2") -> dict[str, Any]:
    state = loop.start(question, code, thread, task, model.system_type)
    while state["next"] != "end":
        state |= (loop.think(state, model) if state["next"] == "model" else
                  loop.act(state, documentation, comparer) if state["next"] == "tools" else loop.review(state))
    return result_of(state)
