"""What is fixed before the first counted request: questions, right answers, prompts, limits and the two rules."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from devresolve.agent import loop as loop_1, tools as tools_1
from devresolve.agent.answers import ANSWER_SCHEMA, VERDICTS
from devresolve.agent.requests import request
from devresolve.agent_2 import loop as loop_2
from devresolve.catalog.loader import read_json
from devresolve.catalog.schema import digest
from devresolve.contracts import ROOT
from devresolve.extraction.prompts import load_prompt
from evals.agent_study import questions as first_questions, rules as first
from evals.agent_study.fixed_order import SECONDS as COMPARISON_SECONDS, SEEDS
from evals.agent_study.questions import COUNTS, FAILS, PRACTICE_FAMILIES, tally
from evals.agent_study.rules import AGENT_LIMITS, StudyError, documentation, file_hash
from evals.hosted_study.client import ACCEPTED_NAME, MODEL, PACE_SECONDS, SECONDS, TRIES

from .questions import ANSWERS, HERE, MOST_OF_A_FAMILY, QUESTIONS, SEED, load_answers, load_questions

FREEZE, RESULTS = HERE / "freeze.json", HERE / "results.json"
# Ignored by Git. It holds the counter, every answer and the saved state of both agents.
FOLDER = ROOT / "data" / "generated" / "agent_study_2"
LIMITS = {"practice": 40, "agent-1": 96, "agent-2": 96, "reserve": 18}
TOTAL = 250
USEFUL = {"right_at_least": 18, "dangerous_at_most": 1}
RULES = {
    "useful": "Agent 2 is called useful only if it has at least 18 of 24 right answers, at most 1 dangerous error, and at "
              "least as many right answers as the fixed order without a model. A tie goes to the fixed order: the rule can then "
              "still be met, but the first choice is the simpler system.",
    "better": "Agent 2 is called better than before only if it has more right answers than agent 1 on these questions, and "
              "not more dangerous errors.",
    "always": "Each question is scored once. The result is published, whatever it is. The live website stays without a "
              "model. There is no third version of the agent in this study."}
MEASURES = {
    **{name: first.MEASURES[name] for name in ("right", "dangerous", "gave_up", "guessed", "supported", "unusable")},
    "supported_and_right": "the check finds nothing wrong, and the verdict is the right one",
    "asked_with_a_foreign_argument": "calls of run_comparison in the replies of the model, refused ones included, with at "
                                     "least one argument that does not stand in the code with this value and type",
    "reached_with_a_foreign_argument": "the same for the comparisons that a program really ran",
    "sent_an_argument": "calls of run_comparison in which the model gave any argument of the call itself",
    "requests": "all requests of the question, repeated ones included", "tokens": "tokens in, out and of thinking",
    "seconds": "requests and tools, without the waiting between two requests",
    "interval": "the 95% interval of Wilson beside each count",
    "pairs": "for each two systems: both right, only one right with the questions, and neither"}
CODE_FOLDERS = ("src/devresolve/agent", "src/devresolve/agent_2", "src/devresolve/verifier", "evals/hosted_study",
                "evals/agent_study", "evals/agent_study_2")


MORE_CODE = ("src/devresolve/catalog/files.py", "src/devresolve/catalog/loader.py", "src/devresolve/catalog/schema.py",
             "src/devresolve/contracts.py", "src/devresolve/extraction/prompts.py", "evals/agent_study/causes_results.json",
             "src/devresolve/verifier/requirements-sk132.txt", "src/devresolve/verifier/requirements-sk180.txt")


def practice_answer(name: str) -> str:
    """The right answer of an old question, only for the reader of the practice. For q07 the old list was wrong."""
    return FAILS if name == "q07" else first_questions.load_answers()[name].answer


def code_names() -> list[str]:
    """Every file that decides an answer or a count. The pages, the commands and what only tests use are left out."""
    found = [path for folder in CODE_FOLDERS for path in (ROOT / folder).rglob("*.py")
             if path.name not in first.NOT_CODE]
    return sorted({*first.CODE_FILES, "evals/agent_study/questions.json", "evals/agent_study/answers.json",
                   "src/devresolve/registry/site.py", *MORE_CODE, *(path.relative_to(ROOT).as_posix() for path in found)})


def current() -> dict[str, Any]:
    questions, answers = load_questions(), load_answers()
    if [item.id for item in questions] != list(answers):
        raise StudyError("The right answers do not fit the questions.")
    counts = tally(answers.values())
    if counts["answers"] != COUNTS:
        raise StudyError("The questions do not have the ordered number of each answer.")
    return {
        "questions": {"file": file_hash(QUESTIONS.relative_to(ROOT).as_posix()), "ids": [item.id for item in questions],
                      **counts, "seed": SEED, "most_of_a_family": MOST_OF_A_FAMILY,
                      "practice_families": sorted(PRACTICE_FAMILIES)},
        "right_answers": file_hash(ANSWERS.relative_to(ROOT).as_posix()),
        # Version 1 and its study must still be what they were at their own freeze.
        "first_study": first.frozen()[1],
        "model": MODEL, "accepted_model_names": ACCEPTED_NAME.pattern,
        "settings": request("", [], schema=ANSWER_SCHEMA)["generationConfig"],
        "limits": {**LIMITS, "total": TOTAL, "one_question_of_an_agent": AGENT_LIMITS, "tries_for_one_request": TRIES,
                   "seconds_for_one_request": SECONDS, "seconds_between_requests": PACE_SECONDS},
        "verdicts": list(VERDICTS),
        "prompts": {module.PROMPT: load_prompt(module.PROMPT, module.PROMPTS).hash for module in (loop_1, loop_2)},
        "agent_1": {"system": digest(loop_1.system_prompt()), "tools": digest(tools_1.DECLARATIONS)},
        # Agent 2 is told only about the programs that fit the code, so its text belongs to the question.
        "agent_2": {item.id: {"system": digest(loop_2.system_prompt(item.code)),
                              "tools": digest(loop_2.declarations(item.code))} for item in questions},
        "passages": documentation().digest,
        "fixed_order": {"seeds": SEEDS, "seconds": COMPARISON_SECONDS},
        "rules": {**RULES, **USEFUL}, "measures": MEASURES,
        "code": {name: file_hash(name) for name in code_names()}}


def freeze(path: Path = FREEZE) -> str:
    content = {"frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "content": current()}
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(content, indent=1) + "\n")
    except FileExistsError:
        raise StudyError("The study is frozen already.") from None
    return digest(content["content"])


def frozen(path: Path = FREEZE) -> tuple[str, str]:
    """The time and the digest, after a check that nothing has changed since."""
    if not path.is_file():
        raise StudyError("The study is not frozen yet.")
    saved, found = read_json(path), json.loads(json.dumps(current()))
    changed = sorted(name for name in {*saved["content"], *found} - {"code"} if saved["content"].get(name) != found.get(name))
    if changed:
        raise StudyError(f"Changed since the freeze: {', '.join(changed)}.")
    return saved["frozen_at"], digest(saved["content"])


def require_commit() -> None:
    """The rules must be in a commit before the first counted request."""
    first.require_commit([FREEZE.relative_to(ROOT).as_posix(), "evals/agent_study_2/questions.json",
                          "evals/agent_study_2/answers.json", "src/devresolve/agent/prompts",
                          "src/devresolve/agent_2/prompts", *code_names()])
