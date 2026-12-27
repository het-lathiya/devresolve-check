"""The same agent as an ordinary loop. It saves no state and has no pause, and shows what the graph adds."""

from __future__ import annotations

from typing import Any

from . import loop
from .comparing import Comparer
from .documents import Documentation
from .requests import Requests


def run_question(question: str, *, thread: str, model: Requests, documentation: Documentation, comparer: Comparer,
                 task: str = "agent") -> dict[str, Any]:
    state = loop.start(question, thread, task, model.system_type)
    while state["next"] != "check":
        state |= loop.think(state, model) if state["next"] == "model" else loop.act(state, documentation, comparer)
    return loop.result_of(state | loop.review(state))
