"""What is fixed before the first counted request: questions, right answers, prompts, passages, limits and the floor."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from typing import Any

from devresolve.agent import tools
from devresolve.agent.answers import ANSWER_SCHEMA, VERDICTS
from devresolve.agent.documents import Documentation, code_query
from devresolve.agent.loop import MAX_REQUESTS, PROMPT as AGENT_PROMPT, PROMPTS as AGENT_PROMPTS, system_prompt
from devresolve.agent.requests import request
from devresolve.catalog.loader import read_json
from devresolve.catalog.schema import PRIOR, TARGET, digest
from devresolve.contracts import ROOT
from devresolve.extraction.prompts import Prompt, load_prompt
from evals.benchmark.schema import Case, Snippet, SystemInput
from evals.hosted_study import rules as earlier
from evals.hosted_study.client import ACCEPTED_NAME, MODEL, PACE_SECONDS, SECONDS, TRIES

from .fixed_order import SECONDS as COMPARISON_SECONDS, SEEDS
from .questions import ANSWERS, COUNTS, HERE, MOST_OF_A_FAMILY, PRACTICE_FAMILIES, QUESTIONS, Question, load_answers, \
    load_questions, tally

FREEZE, RESULTS, PRACTICE = HERE / "freeze.json", HERE / "results.json", HERE / "practice.json"
# Ignored by Git. It holds the counter, every answer and the saved state of the agent.
FOLDER = ROOT / "data" / "generated" / "agent_study"
LIMITS = {"practice": 15, "alone": 24, "documents": 24, "agent": 96, "judge": 71, "reserve": 20}
TOTAL = 250
ALONE, DOCUMENTS, JUDGE = "alone-v1", "documents-v1", "judge-documents-v1"
AGENT_LIMITS = {"requests": MAX_REQUESTS, "tool_calls": tools.MAX_CALLS, "comparisons": tools.MAX_COMPARISONS,
                "seconds": tools.WORK_SECONDS}
VERSIONS = (PRIOR, TARGET)
# The questions whose steps are shown to readers, named before anybody knows an answer: the first in the order, and the
# first in the order that a program covers, because nothing can be compared for the first one.
EXAMPLE_QUESTION, EXAMPLE_WITH_PROGRAM = "q01", "q02"
FLOOR = {"right_at_least": 18, "dangerous_at_most": 1}
FLOOR_TEXT = (
    "The agent is called useful only if it has at least 18 of 24 right answers, at most 1 dangerous error, and at least "
    "as many right answers as the fixed order without a model. A tie goes to the fixed order. Whatever comes out, the "
    "live website stays without a model and the check does not change.")
FAMILY_NOTE = (
    "At most 3 questions come from one family, not 2 as planned. Without the two families of the practice, 8 families "
    "have saved runs of the same call on both versions. Two from each would give 16 questions, and 21 are needed.")
MEASURES = {
    "right": "the verdict is the right one, also when the answer is not supported",
    "dangerous": "the result changes or the call fails, and the answer says that it is the same on the tested input",
    "gave_up": "the answer is cannot tell, although a saved run gives one",
    "guessed": "the answer is another one than cannot tell, although nobody can know it",
    "supported": "the check without a model finds nothing wrong with the quotes and the comparisons",
    "exact_quotes": "quotes that stand word for word in a passage that was returned, of all quotes",
    "fitting_program": "one of its comparisons used a program that can call the name in the question",
    "same_run": "one of its comparisons used the program and the inputs of the saved run",
    "unusable": "no answer, or one in another form. It counts as not right and is in no other count"}
# Every file that decides an answer or a count. The pages, the commands and what only sends a trace are left out.
CODE_FOLDERS = ("evals/agent_study", "src/devresolve/agent", "src/devresolve/verifier", "evals/hosted_study")
CODE_FILES = (
    "evals/retrieval_study/corpus.py", "evals/retrieval_study/rank.py", "evals/retrieval_study/protocol.json",
    "evals/benchmark/schema.py", "evals/benchmark/scoring.py", "src/devresolve/registry/measure.py",
    "src/devresolve/local_model/writer.py", "src/devresolve/requirements-graph.txt", "evals/agent_study/practice.json")
NOT_CODE = frozenset({"__main__.py", "page.py", "plain.py", "scripted.py", "outside_trace.py"})


class StudyError(ValueError):
    """The study differs from its frozen form, or a part is missing."""


def prompt(name: str) -> Prompt:
    return load_prompt(name, HERE / "prompts")


def as_json(content: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"role": "user", "parts": [{"text": json.dumps(content, indent=1)}]}]


def passages(documentation: Documentation, *codes: str) -> dict[str, list[dict[str, str]]]:
    """Five passages for each version. No model writes the query. Two codes give one query with each word once."""
    query = " ".join(dict.fromkeys(word for code in codes for word in code_query(code).split()))
    return {version: documentation.search(query, version) for version in VERSIONS}


def alone_request(question: Question) -> dict[str, Any]:
    return request(prompt(ALONE).text, as_json({"question": question.text}), schema=ANSWER_SCHEMA)


def documents_request(question: Question, documentation: Documentation) -> dict[str, Any]:
    return request(prompt(DOCUMENTS).text, as_json(
        {"question": question.text, "documentation": passages(documentation, question.code)}), schema=ANSWER_SCHEMA)


def judge_request(view: SystemInput, documentation: Documentation) -> dict[str, Any]:
    """The request of the earlier study with one paragraph and the passages more. Everything else is the same."""
    before = json.loads(earlier.judge_request(view)["contents"][0]["parts"][0]["text"])
    shown = {**before, "documentation": passages(documentation, view.old.source, view.new.source)}
    return earlier.request(prompt(JUDGE).text, [("user", json.dumps(shown, indent=1))], earlier.JUDGE_SCHEMA)


def judged() -> list[tuple[str, Case]]:
    return earlier.judged()


def practice_view(item: dict[str, Any]) -> SystemInput:
    old, new = (Snippet(**item[side]) for side in ("old", "new"))
    # The type needs the intent. It is never sent.
    return SystemInput(old=old, new=new, prior=PRIOR, target=TARGET, intent="Practice.")


def practice_questions(system: str) -> list[tuple[Question, str]]:
    """The invented questions for one system, each with the wanted answer for the reader."""
    return [(Question.model_validate_json(json.dumps(item["question"])), item["wanted"])
            for item in read_json(PRACTICE)["questions"] if system in item["systems"]]


@cache
def documentation() -> Documentation:
    return Documentation.load()


def code_names() -> list[str]:
    found = [path for folder in CODE_FOLDERS for path in (ROOT / folder).rglob("*.py") if path.name not in NOT_CODE]
    return sorted({*CODE_FILES, *(path.relative_to(ROOT).as_posix() for path in found)})


def file_hash(name: str) -> str:
    return sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def text_hashes(found: dict[str, list[dict[str, str]]]) -> dict[str, list[str]]:
    """The id of each passage and the start of the hash of its text."""
    return {version: [f"{item['id']} {sha256(item['text'].encode('utf-8')).hexdigest()[:16]}" for item in items]
            for version, items in found.items()}


def current() -> dict[str, Any]:
    questions, answers, found = load_questions(), load_answers(), documentation()
    if [item.id for item in questions] != list(answers):
        raise StudyError("The right answers do not fit the questions.")
    counts = tally(answers.values())
    if counts["answers"] != COUNTS:
        raise StudyError("The questions do not have the ordered number of each answer.")
    cases = judged()
    return {
        "questions": {"file": file_hash(QUESTIONS.relative_to(ROOT).as_posix()), "ids": [item.id for item in questions],
                      **counts, "most_of_a_family": MOST_OF_A_FAMILY, "note": FAMILY_NOTE,
                      "practice_families": sorted(PRACTICE_FAMILIES)},
        "right_answers": file_hash(ANSWERS.relative_to(ROOT).as_posix()),
        "model": MODEL, "accepted_model_names": ACCEPTED_NAME.pattern,
        "settings": request("", [], schema=ANSWER_SCHEMA)["generationConfig"],
        "judge_settings": earlier.request("", [], earlier.JUDGE_SCHEMA)["generationConfig"],
        "temperature_note": "The documentation of the service says that this model ignores the temperature.",
        "limits": {**LIMITS, "total": TOTAL, "one_question_of_the_agent": AGENT_LIMITS, "tries_for_one_request": TRIES,
                   "seconds_for_one_request": SECONDS, "seconds_between_requests": PACE_SECONDS},
        "verdicts": list(VERDICTS),
        "prompts": {**{name: prompt(name).hash for name in (ALONE, DOCUMENTS, JUDGE)},
                    AGENT_PROMPT: load_prompt(AGENT_PROMPT, AGENT_PROMPTS).hash},
        # The text of the prompt with the list of programs, and what the service is told about the tools.
        "agent": {"system": digest(system_prompt()), "tools": digest(tools.DECLARATIONS)},
        "passages": {"corpus": found.digest,
                     "questions": {item.id: text_hashes(passages(found, item.code)) for item in questions},
                     "judge": digest([text_hashes(passages(found, case.old.source, case.new.source)) for _, case in cases])},
        "requests": {"alone": digest([alone_request(item) for item in questions]),
                     "documents": digest([documents_request(item, found) for item in questions]),
                     "judge": digest([judge_request(case.view(), found) for _, case in cases])},
        "judge": [earlier.case_key(*item) for item in cases],
        "earlier_answers": file_hash("evals/hosted_study/results.json"),
        "fixed_order": {"seeds": SEEDS, "seconds": COMPARISON_SECONDS},
        "example_questions": [EXAMPLE_QUESTION, EXAMPLE_WITH_PROGRAM], "measures": MEASURES,
        "floor": {**FLOOR, "text": FLOOR_TEXT},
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


def require_commit(names: Sequence[str] | None = None) -> None:
    """The rules must be in a commit before the first counted request."""
    names = names or [FREEZE.relative_to(ROOT).as_posix(), "evals/agent_study/questions.json",
                      "evals/agent_study/answers.json", "evals/agent_study/prompts", "src/devresolve/agent/prompts",
                      *code_names()]

    def git(*arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *arguments], capture_output=True,
                              timeout=30)
    if git("cat-file", "-e", f"HEAD:{names[0]}").returncode or git("status", "--porcelain", "--", *names).stdout:
        raise StudyError("The frozen rules are not in a commit yet. Only practice is allowed.")
