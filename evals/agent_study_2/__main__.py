"""Measure version 2 of the agent beside version 1 and the fixed order on 24 new questions.

    python -m evals.agent_study_2 questions                       draw the questions once
    python -m evals.agent_study_2 practice ID ... --billing-is-off   agent 2 on questions of the first study
    python -m evals.agent_study_2 freeze                          write the rules once, then commit them
    python -m evals.agent_study_2 run --billing-is-off            both agents, go on after a stop
    python -m evals.agent_study_2 rival                           the fixed order without a model, no request
    python -m evals.agent_study_2 status                          the counter
    python -m evals.agent_study_2 score                           count the saved answers once, without a network
    python -m evals.agent_study_2 page                            write results.md

practice and run need the environment of src/devresolve/requirements-graph.txt. All others run in the usual one.
"""

from __future__ import annotations

import argparse
import json
import sys

from devresolve.registry.store import RegistryError, require_ignored
from devresolve.verifier.runner import VerifierError
from evals.hosted_study.client import NoAnswer, Stop, alone, key_from_settings, service
from evals.hosted_study.scoring import no_network

from . import questions, rules, tasks
from .page import write_page
from .questions import QuestionError
from .rules import FOLDER, LIMITS, TOTAL, StudyError
from .scoring import score
from .tasks import StopWithoutReply


def connected() -> StopWithoutReply:
    require_ignored(FOLDER / "requests.json")
    key = key_from_settings()
    if key is None:
        raise Stop("There is no key in the local settings.")
    return StopWithoutReply(service(key), FOLDER, limits=LIMITS, total=TOTAL)


def show(client: StopWithoutReply) -> None:
    used = client.used()
    print(json.dumps({"sent": len(client.requests), "limit": TOTAL,
                      "tasks": {name: f"{used[name]} of {limit}" for name, limit in LIMITS.items()},
                      "without_an_answer": sum(row["status"] != "answered" for row in client.rows)}))


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.agent_study_2", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("questions", "freeze", "rival", "status", "score", "page"):
        commands.add_parser(name)
    practice, run = commands.add_parser("practice"), commands.add_parser("run")
    practice.add_argument("ids", nargs="+", metavar="ID")
    for command in (practice, run):
        command.add_argument("--billing-is-off", action="store_true", required=True,
                             help="the owner of the key has said so")
    options = parser.parse_args(arguments)
    try:
        if options.command == "questions":
            questions.write()
        elif options.command == "freeze":
            print(f"Frozen with digest {rules.freeze()}.")
        elif options.command == "status":
            show(StopWithoutReply(no_network, FOLDER, limits=LIMITS, total=TOTAL))
        elif options.command == "score":
            print(json.dumps(score()["rules"], indent=1))
        elif options.command == "page":
            write_page()
        else:
            if options.command != "practice":
                _, freeze_digest = rules.frozen()
                rules.require_commit()
            elif rules.FREEZE.exists():
                raise StudyError("The study is frozen, so the practice is over.")
            if options.command == "rival":
                require_ignored(FOLDER / tasks.RIVAL_FILE)
                print(f"The fixed order answered {tasks.rival(freeze_digest, FOLDER)} questions.")
                return 0
            tasks.require_graph()
            with alone(FOLDER):
                client = connected()
                try:
                    if options.command == "practice":
                        tasks.practice(client, options.ids, FOLDER)
                    else:
                        tasks.agents(client, freeze_digest, FOLDER)
                finally:
                    show(client)
    except (Stop, NoAnswer, StudyError, QuestionError, VerifierError, RegistryError) as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
