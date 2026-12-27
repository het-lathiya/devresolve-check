"""Ask the questions. Every request and every finished question is saved at once, so a start can go on."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from devresolve.agent.comparing import Comparer
from devresolve.agent.requests import Requests
from devresolve.agent_2.loop import PROMPTS
from devresolve.catalog.files import replace_file
from evals.agent_study import fixed_order
from evals.agent_study.questions import load_questions as old_questions
from evals.agent_study.tasks import require_graph
from evals.hosted_study.client import FAILURES, Stop

from .questions import Question, load_questions
from .rules import StudyError, documentation, practice_answer

ONE, TWO = "agent-1", "agent-2"
# The start of every thread and so of every saved request.
THREADS = {ONE: "one", TWO: "two"}
RIVAL_FILE = "rival.json"


class StopWithoutReply(Requests):
    """A lost request stops the whole start before its question ends, so an outage cannot fill the study with wrong
    answers. The next start asks it again from the reserve, at most twice. Only then does the question end without one."""

    def send(self, task: str, key: str, question: str, body: dict[str, Any]) -> dict[str, Any]:
        row = super().send(task, key, question, body)
        if row["status"] in FAILURES:
            raise Stop(f"No reply came back ({row['status']}). Start again later.")
        return row


def file_of(system: str) -> str:
    return f"{system}.jsonl"


def one_question(system: str, client: Requests, item: Question, thread: str, folder: Path, task: str,
                 name: str) -> dict[str, Any]:
    """`name` gives each system its own comparisons and threads, so none of them gains time from another."""
    given = {"thread": thread, "model": client, "documentation": documentation(), "task": task, "person": False,
             "comparer": Comparer(folder / f"{name}_comparisons"), "folder": folder / f"{name}_threads"}
    if system == ONE:
        from devresolve.agent.graph import run_question as version_1
        return version_1(item.text, **given)
    from devresolve.agent_2.graph import run_question as version_2
    return version_2(item.text, item.code, **given)


def version_mark() -> str:
    """The start of a hash over agent 2. A changed prompt or code gives a practice question a new thread."""
    found = sha256()
    for path in sorted(item for item in PROMPTS.parent.rglob("*") if item.suffix in (".py", ".txt", ".json")):
        found.update(path.name.encode("utf-8") + path.read_bytes().replace(b"\r\n", b"\n"))
    return found.hexdigest()[:8]


def practice(client: Requests, names: Sequence[str], folder: Path) -> None:
    """Agent 2 on questions of the first study. No new question can be asked here."""
    known = {item.id: item for item in old_questions()}
    if missing := sorted(set(names) - set(known)):
        raise StudyError(f"The practice takes only questions of the first study, not {', '.join(missing)}.")
    mark = version_mark()
    for name in names:
        result = one_question(TWO, client, known[name], f"old-{name}-{mark}", folder, "practice", "practice")
        answer = result["answer"] or {}
        print(json.dumps({
            "id": name, "right": practice_answer(name), "verdict": answer.get("verdict"), "status": result["status"],
            "supported": result["supported"], "problems": result["problems"], "requests": result["requests"],
            "repeats": result["repeats"], "steps": [
                {key: step[key] for key in ("step", "outcome", "reason", "calls", "query", "version", "program", "agree",
                                            "sent_back") if step.get(key)} for step in result["steps"]],
            "comparisons": [{key: item[key] for key in ("program", "inputs", "agree")}
                            for item in result["comparisons"].values()],
            "explanation": answer.get("explanation")}), flush=True)


def saved_agent(system: str, freeze_digest: str, folder: Path) -> dict[str, dict[str, Any]]:
    """The finished questions of one agent by id."""
    path = folder / file_of(system)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
    return {row["question"]: row["result"] for row in rows if row["freeze"] == freeze_digest}


def agents(client: Requests, freeze_digest: str, folder: Path) -> None:
    """Both agents on one question, then the next question. They take turns in going first."""
    require_graph()
    done = {system: saved_agent(system, freeze_digest, folder) for system in THREADS}
    for place, item in enumerate(load_questions()):
        for system in ((ONE, TWO), (TWO, ONE))[place % 2]:
            if item.id in done[system]:
                continue
            result = one_question(system, client, item, f"{THREADS[system]}-{item.id}", folder, system, THREADS[system])
            with (folder / file_of(system)).open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps({"freeze": freeze_digest, "question": item.id, "result": result}) + "\n")


def saved_rival(freeze_digest: str, folder: Path) -> dict[str, dict[str, Any]] | None:
    path = folder / RIVAL_FILE
    found = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return found.get("answers") if found.get("freeze") == freeze_digest else None


def rival(freeze_digest: str, folder: Path,
          answer: Callable[..., dict[str, Any]] = fixed_order.answer) -> int:
    """The fixed order of the first study, unchanged. It answers once, only after the freeze, and sends no request."""
    if saved_rival(freeze_digest, folder) is not None:
        raise StudyError("The fixed order has answered already.")
    compare = Comparer(folder / "rival_comparisons")
    answers = {item.id: answer(item.code, documentation(), compare) for item in load_questions()}
    folder.mkdir(parents=True, exist_ok=True)
    replace_file(folder / RIVAL_FILE, (json.dumps({"freeze": freeze_digest, "answers": answers}) + "\n").encode("ascii"))
    return len(answers)
