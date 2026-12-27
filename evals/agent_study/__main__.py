"""Measure the agent beside three other systems on 24 questions, and documents for judging an edit.

    python -m evals.agent_study ready                                 is a key in the local settings? yes or no
    python -m evals.agent_study questions                             draw the questions once
    python -m evals.agent_study practice --billing-is-off [--part P]  invented questions, before the freeze
    python -m evals.agent_study freeze                                write the rules once, then commit them
    python -m evals.agent_study run [TASK ...] --billing-is-off       alone, documents, judge, agent; go on after a stop
    python -m evals.agent_study rival                                 the fixed order without a model, no request
    python -m evals.agent_study status                                the counter
    python -m evals.agent_study score --records FILE                  count the saved answers once, without a network
    python -m evals.agent_study page                                  write results.md

The task agent needs the environment of src/devresolve/requirements-graph.txt. All others run in the usual one.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import sys
from typing import Any

from devresolve.agent import outside_trace
from devresolve.agent.answers import read_answer
from devresolve.agent.loop import PROMPT
from devresolve.agent.requests import Requests
from devresolve.catalog.loader import read_json
from devresolve.catalog.schema import digest
from devresolve.registry.store import require_ignored
from devresolve.verifier.runner import VerifierError
from evals.hosted_study.client import NoAnswer, Stop, alone, key_from_settings, service
from evals.hosted_study.rules import StudyError as EarlierError
from evals.hosted_study.scoring import no_network
from evals.hosted_study.tasks import verdict

from . import fixed_order, questions, rules, tasks
from .page import write_page
from .questions import QuestionError
from .rules import FOLDER, LIMITS, TOTAL, StudyError, documentation
from .scoring import score

TASKS = ("alone", "documents", "judge", "agent")
PARTS = ("rival", "alone", "documents", "judge", "agent")


def told(name: str, wanted: str, found: Any, row: dict[str, Any]) -> None:
    print(json.dumps({"id": name, "wanted": wanted, "read": found, "row": {key: row.get(key) for key in (
        "status", "model", "ended", "tokens_in", "tokens_out", "tokens_thought", "seconds", "text")}}))


def practice_rival(folder: Path) -> None:
    """The fixed order on the invented questions. It needs no key and sends nothing."""
    compare = tasks.comparer(folder / "practice_comparisons")
    for item, wanted in rules.practice_questions("rival"):
        print(json.dumps({"id": item.id, "wanted": wanted, "fixed_order": fixed_order.answer(
            item.code, documentation(), compare)}))


def practice(client: Requests, parts: list[str], folder: Path, send: Callable[[dict[str, Any]], object] | None) -> None:
    """Shows every answer, because the prompts are written with it. The questions are in practice.json."""
    for system, body_of in (("alone", rules.alone_request),
                            ("documents", lambda item: rules.documents_request(item, documentation()))):
        for item, wanted in rules.practice_questions(system) if system in parts else ():
            body = body_of(item)
            # A changed prompt makes another question, so its hash is a part of the name.
            row = client.ask("practice", f"practice/{system}/{item.id}/{digest(body)[:8]}", body)
            answer, reason = read_answer(row)
            told(item.id, wanted, answer.model_dump(mode="json") if answer else reason, row)
    for item in read_json(rules.PRACTICE)["edits"] if "judge" in parts else ():
        body = rules.judge_request(rules.practice_view(item), documentation())
        row = client.ask("practice", f"practice/judge/{item['id']}/{digest(body)[:8]}", body)
        told(item["id"], item["wanted"], verdict(row), row)
    if "agent" in parts:
        mark = rules.load_prompt(PROMPT, rules.AGENT_PROMPTS).hash[:8]
        for item, wanted in rules.practice_questions("agent"):
            result = tasks.one_agent(client, item, f"{item.id}-{mark}", folder, "practice")
            print(json.dumps({"id": item.id, "wanted": wanted, **{name: result[name] for name in (
                "status", "answer", "problems", "supported", "requests", "repeats", "steps", "seconds")}}))
            if send:
                send(result)


def connected() -> Requests:
    require_ignored(FOLDER / "requests.json")
    key = key_from_settings()
    if key is None:
        raise Stop("There is no key in the local settings.")
    return Requests(service(key), FOLDER, limits=LIMITS, total=TOTAL)


def sender() -> Callable[[dict[str, Any]], object]:
    """Send finished questions of the agent to LangSmith. Without a key or after a failure the study goes on."""
    key = outside_trace.key_from_settings()

    def send(result: dict[str, Any]) -> None:
        print(json.dumps({"thread": result["thread"], "sent_to_langsmith": outside_trace.send(result, key)}))
    return send


def show(client: Requests) -> None:
    used = client.used()
    print(json.dumps({"sent": len(client.requests), "limit": TOTAL,
                      "tasks": {name: f"{used[name]} of {limit}" for name, limit in LIMITS.items()},
                      "without_an_answer": sum(row["status"] != "answered" for row in client.rows)}))


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.agent_study", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("ready", "questions", "freeze", "rival", "status", "page"):
        commands.add_parser(name)
    trial, run = commands.add_parser("practice"), commands.add_parser("run")
    trial.add_argument("--part", action="append", choices=PARTS)
    run.add_argument("tasks", nargs="*", metavar="TASK")
    for command in (trial, run):
        command.add_argument("--billing-is-off", action="store_true", required=True,
                             help="the owner of the key has said so")
        command.add_argument("--langsmith", action="store_true", help="also send the questions of the agent to LangSmith")
    commands.add_parser("score").add_argument("--records", type=Path)
    options = parser.parse_args(arguments)
    if unknown := set(getattr(options, "tasks", ())) - set(TASKS):
        parser.error(f"no task has this name: {', '.join(sorted(unknown))}")
    try:
        if options.command == "ready":
            print("yes" if key_from_settings() else "no")
        elif options.command == "questions":
            questions.write()
        elif options.command == "freeze":
            print(f"Frozen with digest {rules.freeze()}.")
        elif options.command == "page":
            write_page()
        elif options.command == "score":
            print(json.dumps(score(options.records)["floor"], indent=1))
        elif options.command == "status":
            show(Requests(no_network, FOLDER, limits=LIMITS, total=TOTAL))
        else:
            if options.command != "practice":
                _, freeze_digest = rules.frozen()
                rules.require_commit()
            if options.command == "rival":
                require_ignored(FOLDER / tasks.RIVAL_FILE)
                print(f"The fixed order answered {tasks.rival(freeze_digest, FOLDER)} questions.")
                return 0
            chosen = (options.part or PARTS) if options.command == "practice" else (options.tasks or TASKS)
            if options.command == "practice" and "rival" in chosen:
                require_ignored(FOLDER / tasks.RIVAL_FILE)
                practice_rival(FOLDER)
                if set(chosen) == {"rival"}:
                    return 0
            if "agent" in chosen:
                tasks.require_graph()
            send = sender() if options.langsmith else None
            with alone(FOLDER):
                client = connected()
                try:
                    if options.command == "practice":
                        practice(client, chosen, FOLDER, send)
                    for task in chosen if options.command == "run" else ():
                        if task == "agent":
                            tasks.agent(client, freeze_digest, FOLDER, send)
                        else:
                            getattr(tasks, task)(client)
                finally:
                    show(client)
    except (Stop, NoAnswer, StudyError, EarlierError, QuestionError, VerifierError) as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
