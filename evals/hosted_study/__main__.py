"""Measure one hosted model on the cases of the other studies.

    python -m evals.hosted_study ready                                 is a key in the local settings? yes or no
    python -m evals.hosted_study practice --billing-is-off [--part P]  invented examples, before the freeze
    python -m evals.hosted_study freeze                                write the rules once, then commit them
    python -m evals.hosted_study run [TASK ...] --billing-is-off       judge, repeat, notes, search; go on after a stop
    python -m evals.hosted_study status                                the counter
    python -m evals.hosted_study score --records FILE                  count the saved answers once, without a network
    python -m evals.hosted_study page                                  write results.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from devresolve.catalog.loader import read_json
from devresolve.catalog.schema import digest
from devresolve.changelog.dataset import load_entries
from devresolve.registry.store import require_ignored
from devresolve.verifier.runner import VerifierError

from . import tasks
from .client import FOLDER, LIMITS, TOTAL, Client, NoAnswer, Stop, alone, key_from_settings, service
from .page import write_page
from .rules import PRACTICE, SEARCH, StudyError, freeze, frozen, judge_request, prompt, require_commit
from .scoring import no_network, score

TASKS = ("judge", "repeat", "notes", "search")


def practice(client: Client, parts: list[str]) -> None:
    """Shows every answer, because the prompts are written with it. The questions are in practice.json."""
    from devresolve.search.verifier import PairVerifier
    content = read_json(PRACTICE)
    if "judge" in parts:
        for item in content["judge"]:
            body = judge_request(tasks.practice_view(item))
            # A changed prompt is another question, so its hash is a part of the name.
            row = client.ask("practice", f"practice/{item['id']}/{digest(body)[:8]}", body)
            print(json.dumps({"id": item["id"], "wanted": item["wanted"], "read": tasks.verdict(row),
                              "row": {name: row.get(name) for name in (
                                  "status", "model", "ended", "tokens_in", "tokens_out", "tokens_thought", "seconds",
                                  "text")}}))
    if "notes" in parts:
        entries = {entry.id: entry for entry in load_entries(("train",))}
        for name in content["notes"]:
            print(json.dumps(tasks.read_note(client, "practice", entries[name])))
    if "search" in parts:
        with PairVerifier() as verifier:
            print(json.dumps(tasks.search_pair(client, "practice", content["search"], verifier.check, runs=2,
                                               start=f"practice-{prompt(SEARCH).hash[:8]}")))


def connected() -> Client:
    require_ignored(FOLDER / "requests.json")
    key = key_from_settings()
    if key is None:
        raise Stop("There is no key in the local settings.")
    return Client(service(key))


def show(client: Client) -> None:
    used = client.used()
    print(json.dumps({"sent": len(client.requests), "limit": TOTAL,
                      "tasks": {name: f"{used[name]} of {limit}" for name, limit in LIMITS.items()},
                      "without_an_answer": sum(row["status"] != "answered" for row in client.rows)}))


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.hosted_study", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("ready", "freeze", "status", "page"):
        commands.add_parser(name)
    trial, run = commands.add_parser("practice"), commands.add_parser("run")
    trial.add_argument("--part", action="append", choices=("judge", "notes", "search"))
    run.add_argument("tasks", nargs="*", metavar="TASK")
    for command in (trial, run):
        command.add_argument("--billing-is-off", action="store_true", required=True,
                             help="the owner of the key has said so")
    commands.add_parser("score").add_argument("--records", type=Path)
    options = parser.parse_args(arguments)
    if unknown := set(getattr(options, "tasks", ())) - set(TASKS):
        parser.error(f"no task has this name: {', '.join(sorted(unknown))}")
    try:
        if options.command == "ready":
            print("yes" if key_from_settings() else "no")
        elif options.command == "freeze":
            print(f"Frozen with digest {freeze()}.")
        elif options.command == "page":
            write_page()
        elif options.command == "score":
            print(json.dumps(score(options.records)["judge"]["rule"], indent=1))
        elif options.command == "status":
            show(Client(no_network))
        else:
            if options.command == "run":
                _, freeze_digest = frozen()
                require_commit()
            with alone(FOLDER):
                client = connected()
                try:
                    if options.command == "practice":
                        practice(client, options.part or ["judge", "notes", "search"])
                    for task in getattr(options, "tasks", None) or (TASKS if options.command == "run" else ()):
                        if task == "search":
                            tasks.search(client, freeze_digest, FOLDER)
                        elif task == "notes":
                            tasks.read_notes(client)
                        else:
                            getattr(tasks, task)(client)
                finally:
                    show(client)
    except (Stop, NoAnswer, StudyError, VerifierError) as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
