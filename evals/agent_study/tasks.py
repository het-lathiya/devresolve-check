"""Ask the questions of the study. Every request and every finished question is saved at once, so a start can go on."""

from __future__ import annotations

from collections.abc import Callable
from importlib.util import find_spec
import json
from pathlib import Path
from typing import Any

from devresolve.agent.comparing import Comparer
from devresolve.agent.requests import Requests
from devresolve.catalog.files import replace_file
from evals.hosted_study.rules import case_key

from . import fixed_order
from .questions import Question
from .rules import StudyError, alone_request, documentation, documents_request, judge_request, judged, load_questions

Send = Callable[[dict[str, Any]], object]
AGENT_FILE, RIVAL_FILE = "agent.jsonl", "rival.json"


def comparer(folder: Path) -> Comparer:
    """One folder of finished comparisons for the agent and one for the rival, so neither gains time from the other."""
    return Comparer(folder)


def alone(client: Requests) -> None:
    for item in load_questions():
        client.ask("alone", f"alone/{item.id}", alone_request(item))


def documents(client: Requests) -> None:
    for item in load_questions():
        client.ask("documents", f"documents/{item.id}", documents_request(item, documentation()))


def judge(client: Requests) -> None:
    for name, case in judged():
        client.ask("judge", f"judge/{case_key(name, case)}", judge_request(case.view(), documentation()))


def require_graph() -> None:
    if find_spec("langgraph") is None:
        raise StudyError("The agent needs the environment of src/devresolve/requirements-graph.txt. The other tasks run "
                         "in the usual one. Name them after run.")


def saved_agent(freeze_digest: str, folder: Path) -> dict[str, dict[str, Any]]:
    """The finished questions of the agent by id."""
    path = folder / AGENT_FILE
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
    return {row["question"]: row["result"] for row in rows if row["freeze"] == freeze_digest}


def one_agent(client: Requests, item: Question, thread: str, folder: Path, task: str) -> dict[str, Any]:
    from devresolve.agent.graph import run_question
    return run_question(item.text, thread=thread, model=client, documentation=documentation(),
                        comparer=comparer(folder / "agent_comparisons"), folder=folder / "agent_threads", person=False,
                        task=task)


def agent(client: Requests, freeze_digest: str, folder: Path, send: Send | None = None) -> None:
    """One question after the other. The saved state of a thread continues a question that a crash cut off."""
    require_graph()
    done = saved_agent(freeze_digest, folder)
    for item in load_questions():
        if item.id in done:
            continue
        result = one_agent(client, item, f"study-{item.id}", folder, "agent")
        with (folder / AGENT_FILE).open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps({"freeze": freeze_digest, "question": item.id, "result": result}) + "\n")
        if send:
            send(result)


def saved_rival(freeze_digest: str, folder: Path) -> dict[str, dict[str, Any]] | None:
    path = folder / RIVAL_FILE
    found = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return found.get("answers") if found.get("freeze") == freeze_digest else None


def rival(freeze_digest: str, folder: Path) -> int:
    """The answers of the fixed order, computed once and only after the freeze. No request is sent."""
    if saved_rival(freeze_digest, folder) is not None:
        raise StudyError("The fixed order has answered already.")
    compare = comparer(folder / "rival_comparisons")
    answers = {item.id: fixed_order.answer(item.code, documentation(), compare) for item in load_questions()}
    folder.mkdir(parents=True, exist_ok=True)
    replace_file(folder / RIVAL_FILE, (json.dumps({"freeze": freeze_digest, "answers": answers}) + "\n").encode("ascii"))
    return len(answers)
