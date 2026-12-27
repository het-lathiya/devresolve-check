"""Count the saved answers of the three systems once. Every total can be counted again from the saved rows."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
import json
from pathlib import Path
from typing import Any

from devresolve.agent import answers as check_1
from devresolve.agent.answers import Answer
from devresolve.agent.programs import PROGRAMS
from devresolve.agent.requests import Requests
from devresolve.agent.tools import COMPARE
from devresolve.agent_2 import loop as version_2
from devresolve.agent_2.arguments import DATA, not_in_code
from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import refuse_local_paths
from evals.agent_study import scoring as first
from evals.agent_study.questions import Question, RightAnswer
from evals.agent_study.scoring import counted, moment
from evals.hosted_study.client import MODEL
from evals.hosted_study.scoring import count, no_network, rows_of, usage

from .questions import load_answers, load_questions
from .rules import FOLDER, LIMITS, RESULTS, RULES, TOTAL, USEFUL, StudyError, frozen
from .tasks import ONE, THREADS, TWO, saved_agent, saved_rival

FIXED = "fixed-order"
SYSTEMS = (ONE, TWO, FIXED)
OTHER = "other"
Row = dict[str, Any]


def asked_calls(client: Requests, start: str, code: str) -> list[dict[str, Any]]:
    """Every comparison that the model asked for, also a refused one, with the names of its arguments and no value."""
    found = []
    for row in rows_of(client, start):
        for part in row.get("parts") or ():
            call = part.get("functionCall")
            if not isinstance(call, dict) or call.get("name") != COMPARE:
                continue
            given = call.get("args") if isinstance(call.get("args"), dict) else {}
            program, inputs = given.get("program"), given.get("inputs")
            program = program if isinstance(program, str) and program in PROGRAMS else OTHER
            inputs = dict(inputs) if isinstance(inputs, dict) else {}
            # An argument beside the inputs was given all the same.
            inputs |= {name: value for name, value in given.items() if name not in ("program", "inputs", "seeds")}
            found.append({"program": program, "arguments": names([name for name in inputs if name != DATA], program),
                          "foreign": names(not_in_code(program, inputs, code), program)})
    return found


def names(given: Sequence[str], program: str) -> list[str]:
    """The names that some program knows. Another name is a free text of the model, so it is not saved."""
    known = {name for item in PROGRAMS.values() for name in item.inputs}
    return sorted({name if name in known else OTHER for name in given})


def agent_row(system: str, item: Question, truth: RightAnswer, found: Row, client: Requests) -> Row:
    answer = Answer.model_validate_json(json.dumps(found["answer"])) if found["answer"] else None
    check = version_2.check if system == TWO else check_1.check
    supported = bool(answer) and not check(answer, found["passages"], found["comparisons"])
    if supported != found["supported"]:
        raise StudyError(f"The saved check of {system} for {item.id} does not fit this checkout.")
    comparisons = list(found["comparisons"].values())
    fitting, same_run = first.used(truth, comparisons)
    return {
        "question": item.id, "verdict": answer.verdict if answer else None,
        "unusable": None if answer else found["status"], "supported": supported,
        "quotes": first.quotes_of(answer, found["passages"]), "fitting": fitting, "same_run": same_run,
        "programs": [one["program"] for one in comparisons], "searches": len(found["searches"]),
        "tool_calls": found["tool_calls"], "refused": found["refused"],
        "sent_back": [step["sent_back"] for step in found["steps"] if step.get("sent_back")],
        "asked": asked_calls(client, f"{THREADS[system]}-{item.id}/", item.code),
        "reached": [{"program": one["program"], "foreign": names(not_in_code(one["program"], one["inputs"], item.code),
                                                                 one["program"])} for one in comparisons],
        "requests": found["requests"] + found["repeats"], "tokens_in": found["tokens_in"],
        "tokens_out": found["tokens_out"] + found["tokens_thought"], "seconds": round(found["seconds"], 2)}


def fixed_row(item: Question, truth: RightAnswer, found: Row) -> Row:
    ran = [found["comparison"]] if found["comparison"] else []
    fitting, same_run = first.used(truth, ran)
    return {
        "question": item.id, "verdict": found["verdict"], "unusable": None, "supported": None, "quotes": None,
        "fitting": fitting, "same_run": same_run, "programs": [one["program"] for one in ran],
        "searches": len(found["searches"]), "tool_calls": len(found["searches"]) + len(ran), "refused": 0,
        "requests": 0, "tokens_in": 0, "tokens_out": 0, "seconds": found["seconds"]}


def cases(rows: Sequence[Row], answers: dict[str, RightAnswer]) -> list[dict[str, Any]]:
    """The counting of the first study, and whether an answer is supported and right."""
    found = first.cases(rows, answers)
    for item, row in zip(found, rows):
        if row["supported"] is not None:
            item["values"]["supported-and-right"] = int(row["supported"] and item["values"]["right"])
    return found


def arguments(rows: Sequence[Row]) -> dict[str, Any]:
    """How often an argument was given that does not stand in the code: asked for, and at a program."""
    def share(field: str, name: str) -> dict[str, Any]:
        calls = [call for row in rows for call in row[field]]
        return {"calls": counted([sum(bool(call[name]) for call in calls), len(calls)]),
                "questions": counted([sum(any(call[name] for call in row[field]) for row in rows), len(rows)])}
    return {"asked": share("asked", "foreign"), "reached": share("reached", "foreign"),
            "any_argument": share("asked", "arguments"),
            "names": sorted({name for row in rows for call in row["asked"] for name in call["foreign"]})}


def totals(rows: Sequence[Row], answers: dict[str, RightAnswer]) -> dict[str, Any]:
    found = cases(rows, answers)
    result = first.totals(rows, found)
    if rows[0]["supported"] is None:
        return result
    return {**result, "supported_and_right": counted(count(found, "supported-and-right", "all")),
            "sent_back": sum(len(row["sent_back"]) for row in rows), "arguments": arguments(rows)}


def pairs(rows: dict[str, list[Row]], right: dict[str, str]) -> list[dict[str, Any]]:
    """For each two systems: how many questions both, one or none of them got right."""
    good = {system: [row["question"] for row in found if row["verdict"] == right[row["question"]]]
            for system, found in rows.items()}
    result = []
    for one, two in combinations(rows, 2):
        only_one, only_two = ([name for name in good[a] if name not in good[b]] for a, b in ((one, two), (two, one)))
        both = len(good[one]) - len(only_one)
        result.append({"systems": [one, two], "both": both, "only_first": only_one, "only_second": only_two,
                       "neither": len(right) - both - len(only_one) - len(only_two)})
    return result


def judged(right: dict[str, int], dangerous: dict[str, int]) -> dict[str, Any]:
    """The two frozen rules. A tie can still be useful, but then the simpler system is the first choice."""
    useful = (right[TWO] >= USEFUL["right_at_least"] and dangerous[TWO] <= USEFUL["dangerous_at_most"]
              and right[TWO] >= right[FIXED])
    better = right[TWO] > right[ONE] and dangerous[TWO] <= dangerous[ONE]
    return {"right": right, "dangerous": dangerous, "useful": useful, "better_than_before": better,
            "first_choice": TWO if useful and right[TWO] > right[FIXED] else FIXED}


def counts(rows: dict[str, list[Row]], answers: dict[str, RightAnswer]) -> dict[str, Any]:
    """Everything that follows from the rows of the questions and the right answers."""
    systems = {system: totals(found, answers) for system, found in rows.items()}
    return {"systems": systems, "pairs": pairs(rows, {name: item.answer for name, item in answers.items()}),
            "rules": {"text": RULES, **judged(*({system: item[name]["count"][0] for system, item in systems.items()}
                                                for name in ("right", "dangerous")))}}


def recounted(result: dict[str, Any]) -> dict[str, Any]:
    """Count the published totals again from the published rows and the tracked right answers."""
    return json.loads(json.dumps(counts(result["rows"], load_answers())))


def score(folder: Path = FOLDER, results: Path = RESULTS) -> dict[str, Any]:
    """The one score. A missing answer stops it, and a second score is refused."""
    frozen_at, freeze_digest = frozen()
    if results.exists():
        raise StudyError("The study was scored already. The first score is not replaced.")
    client = Requests(no_network, folder, limits=LIMITS, total=TOTAL)
    questions, answers = load_questions(), load_answers()
    saved = {system: saved_agent(system, freeze_digest, folder) for system in THREADS}
    fixed = saved_rival(freeze_digest, folder)
    if missing := [f"{system} {item.id}" for system in THREADS for item in questions if item.id not in saved[system]]:
        raise StudyError(f"Answers are missing: {', '.join(missing)}. Go on with the requests first.")
    if fixed is None:
        raise StudyError("The answers of the fixed order are missing. Run the command rival first.")
    rows = {**{system: [agent_row(system, item, answers[item.id], saved[system][item.id], client) for item in questions]
               for system in THREADS},
            FIXED: [fixed_row(item, answers[item.id], fixed[item.id]) for item in questions]}
    sent = [row for key in dict.fromkeys(item["key"] for item in client.requests) for row in client.tried(key)]
    first_request = moment(min((row for row in sent if not row["key"].startswith("old-")), key=lambda row: row["number"]))
    if first_request < frozen_at:
        raise StudyError("A counted request is older than the freeze.")
    result = {
        "frozen_at": frozen_at, "freeze": freeze_digest, "first_request_at": first_request,
        "model": {"model_id": MODEL, "names_in_answers": sorted({row["model"] for row in sent if row.get("model")})},
        "requests": {"limit": TOTAL, "sent": len(client.requests), "tasks": {
            task: {"limit": limit, **usage([row for row in sent if row["task"] == task])}
            for task, limit in LIMITS.items()}, "all": usage(sent)},
        "right_answers": {name: item.answer for name, item in answers.items()}, **counts(rows, answers), "rows": rows}
    refuse_local_paths(result)
    replace_file(results, (json.dumps(result, indent=1) + "\n").encode("ascii"))
    return result
