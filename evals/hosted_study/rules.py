"""What is fixed before the first counted answer: the model, the prompts, the cases, the limits and the rule."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from typing import Any

from devresolve.catalog.loader import read_json
from devresolve.catalog.schema import digest
from devresolve.changelog.dataset import content_digest, load_entries
from devresolve.contracts import ROOT, ReleaseEntry
from devresolve.extraction.prompts import Prompt, load_prompt, note_message
from devresolve.local_model import prompts
from devresolve.registry.measure import HELD_BACK, OPEN, PAIRS
from evals.benchmark.schema import CASES, Case, CaseFile, SystemInput, load_cases, require_no_leak
from evals.search_study.freeze import SECONDS as SEARCH_SECONDS, load_labels

from .client import ACCEPTED_NAME, LIMITS, MODEL, PACE_SECONDS, PAIR_LIMIT, SECONDS, TOTAL, TRIES

HERE = Path(__file__).resolve().parent
FREEZE, RESULTS, PRACTICE = HERE / "freeze.json", HERE / "results.json", HERE / "practice.json"
JUDGE = "judge-v1"
# The prompt of the local model and one more sentence, because the model stopped at once in practice.
SEARCH = "search-hosted-v1"
SETS = {OPEN: CASES, HELD_BACK: PAIRS}
REPEATED, REPEATS, SEED = 20, 2, 20261226
# Thinking stays at the level that the service uses for this model when nothing is said.
TEMPERATURE, THINKING, MOST_TOKENS = 0, "MINIMAL", 1024
SEARCH_RUNS, SEARCH_TOKENS, STEP_SECONDS = 5, 200_000, 60.0
ANSWERS = {"preserved": "accept", "changed": "flag", "cannot tell": "undecided"}
JUDGE_SCHEMA = {
    "type": "object", "required": ["reason", "answer"], "additionalProperties": False,
    "properties": {"reason": {"type": "string"}, "answer": {"type": "string", "enum": list(ANSWERS)}}}
RULE = ("The check stays as it is, whatever comes out. The model is a candidate for a later study only if it accepts no "
        "changed call on the 71 cases and decides more of the decidable cases than catalog-comparison, our best "
        "check. No choice is made from this result.")
CODE = tuple(f"evals/hosted_study/{name}" for name in ("client.py", "rules.py", "tasks.py", "scoring.py",
                                                      "practice.json")) + (
    "src/devresolve/local_model/reading.py", "src/devresolve/local_model/proposing.py",
    "src/devresolve/local_model/prompts.py", "src/devresolve/search/agent.py", "src/devresolve/extraction/provider.py",
    "src/devresolve/extraction/schema.py", "src/devresolve/registry/measure.py", "evals/benchmark/schema.py",
    "evals/benchmark/scoring.py", "evals/extraction/scoring.py", "evals/search_study/study.py")


class StudyError(ValueError):
    """The study differs from its frozen form, or a part is missing."""


def prompt(name: str = JUDGE) -> Prompt:
    return load_prompt(name, HERE / "prompts")


def request(system: str, turns: Sequence[tuple[str, str]], schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """The whole body of a request. Only what stands here leaves the computer."""
    roles = {"user": "user", "assistant": "model"}
    settings: dict[str, Any] = {"temperature": TEMPERATURE, "candidateCount": 1, "maxOutputTokens": MOST_TOKENS,
                                "thinkingConfig": {"thinkingLevel": THINKING}}
    if schema:
        settings |= {"responseMimeType": "application/json", "responseJsonSchema": schema}
    return {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": roles[role], "parts": [{"text": words}]} for role, words in turns],
            "generationConfig": settings}


def judge_request(view: SystemInput) -> dict[str, Any]:
    """Both codes and both versions. No other part of the case, and no documentation."""
    shown = {"old_version": view.prior, "old_code": view.old.source, "new_version": view.target,
             "new_code": view.new.source}
    return request(prompt().text, [("user", json.dumps(shown, indent=1))], JUDGE_SCHEMA)


def note_request(note: str) -> dict[str, Any]:
    return request(prompts.prompt(prompts.WITH_EXAMPLES).text, [*prompts.examples(), ("user", note)])


def case_files() -> dict[str, CaseFile]:
    return {name: load_cases(path) for name, path in SETS.items()}


def judged() -> list[tuple[str, Case]]:
    """The 51 open cases and then the 20 pairs, each in the order of its file."""
    found = [(name, case) for name, content in case_files().items() for case in content.cases]
    for _, case in found:
        require_no_leak(case.view(), case)
    return found


def case_key(data_name: str, case: Case) -> str:
    return f"{data_name}/{case.id}"


def repeated(cases: Sequence[tuple[str, Case]]) -> list[tuple[str, Case]]:
    chosen = set(random.Random(SEED).sample(sorted(case_key(*item) for item in cases), REPEATED))
    return [item for item in cases if case_key(*item) in chosen]


def notes() -> list[ReleaseEntry]:
    """The frozen sample of the local model, read by its ids."""
    frozen = read_json(ROOT / "evals" / "extraction" / "local_model_freeze.json")["content"]
    entries = {entry.id: entry for entry in load_entries(("validation",))}
    found = [entries[name] for name in frozen["sample"]]
    if content_digest(found) != frozen["sample_hash"]:
        raise StudyError("The sample of release notes is not the one of the local model.")
    return found


def pairs() -> list[str]:
    return [label.pair for label in load_labels() if label.expected == "differs"]


def code_hash(name: str) -> str:
    return sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def current() -> dict[str, Any]:
    cases, sample = judged(), notes()
    return {
        "model": MODEL, "accepted_model_names": ACCEPTED_NAME.pattern, "temperature": TEMPERATURE,
        "temperature_note": "The documentation of the service says that this model ignores the temperature.",
        "thinking": THINKING, "most_answer_tokens": MOST_TOKENS, "seconds": SECONDS,
        "limits": {**LIMITS, "total": TOTAL, "one_pair": PAIR_LIMIT, "tries_for_one_question": TRIES,
                   "seconds_between_requests": PACE_SECONDS},
        "prompts": {JUDGE: prompt().hash, SEARCH: prompt(SEARCH).hash, **{name: prompts.prompt(name).hash for name in (
            prompts.WITH_EXAMPLES, f"{prompts.WITH_EXAMPLES}-answers", f"{prompts.SEARCH}-example")}},
        "judge_schema": JUDGE_SCHEMA, "answers": ANSWERS,
        "documentation": "None is given, because the question is what plain asking is worth.",
        "judge": [case_key(*item) for item in cases],
        "case_digests": {name: item.digest for name, item in case_files().items()},
        "judge_requests": digest([judge_request(case.view()) for _, case in cases]),
        "repeat": {"seed": SEED, "times": REPEATS, "cases": [case_key(*item) for item in repeated(cases)]},
        "notes": [entry.id for entry in sample],
        "note_requests": digest([note_request(note_message(entry)) for entry in sample]),
        "search": {"pairs": pairs(), "verifier_runs": SEARCH_RUNS, "seconds": SEARCH_SECONDS,
                   "step_seconds": STEP_SECONDS, "tokens": SEARCH_TOKENS},
        "rule": RULE, "code": {name: code_hash(name) for name in CODE}}


def freeze() -> str:
    content = {"frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "content": current()}
    try:
        with FREEZE.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(content, indent=1) + "\n")
    except FileExistsError:
        raise StudyError("The study is frozen already.") from None
    return digest(content["content"])


def frozen() -> tuple[str, str]:
    """The time and the digest, after a check that nothing has changed since."""
    if not FREEZE.is_file():
        raise StudyError("The study is not frozen yet.")
    saved, found = read_json(FREEZE), current()
    changed = sorted(name for name in {*saved["content"], *found} - {"code"} if saved["content"].get(name) != found.get(name))
    if changed:
        raise StudyError(f"Changed since the freeze: {', '.join(changed)}.")
    return saved["frozen_at"], digest(saved["content"])


def require_commit() -> None:
    """The rules must be in a commit before the first counted question."""
    names = [FREEZE.relative_to(ROOT).as_posix(), *CODE, "evals/hosted_study/prompts"]

    def git(*arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *arguments], capture_output=True,
                              timeout=30)
    if git("cat-file", "-e", f"HEAD:{names[0]}").returncode or git("status", "--porcelain", "--", *names).stdout:
        raise StudyError("The frozen rules are not in a commit yet. Only practice is allowed.")
