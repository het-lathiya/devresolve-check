"""Ask the questions of the study. The reading and the loop are those of the local model."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from pathlib import Path
from time import monotonic
from typing import Any, Literal

from devresolve.catalog.loader import CatalogError
from devresolve.contracts import ReleaseEntry
from devresolve.extraction.provider import ask
from devresolve.local_model import prompts
from devresolve.local_model.proposing import LocalProposer
from devresolve.local_model.reading import LocalReader, invented
from devresolve.local_model.writer import Reply, Turn, first_object, parsed
from devresolve.search.agent import run_agent
from devresolve.search.session import Budget
from devresolve.search.verifier import Checked
from evals.benchmark.schema import Snippet, SystemInput
from evals.search_study.freeze import SECONDS as SEARCH_SECONDS

from .client import Client, NoAnswer, Stop
from .rules import (
    ANSWERS, REPEATS, SEARCH, SEARCH_RUNS, SEARCH_TOKENS, STEP_SECONDS, case_key, judge_request, judged, note_request, notes,
    pairs, prompt, repeated, request,
)


def verdict(row: dict[str, Any]) -> tuple[str | None, str | None]:
    """The answer of the model and its sentence, or None and the reason why the answer cannot be used."""
    if row["status"] != "answered":
        return None, f"no answer: {row['status'].replace('_', ' ')}"
    if row["ended"] != "end":
        return None, "cut off" if row["ended"] == "length" else "blocked"
    try:
        found = parsed(first_object(row["text"]))
    except (ValueError, RecursionError, CatalogError):
        return None, "no whole object"
    if not isinstance(found, dict) or set(found) != {"reason", "answer"} or not isinstance(found["reason"], str) or (
            not isinstance(found["answer"], str) or found["answer"] not in ANSWERS):
        return None, "another form"
    return found["answer"], found["reason"]


def judge(client: Client) -> None:
    for name, case in judged():
        client.ask("judge", f"judge/{case_key(name, case)}", judge_request(case.view()))


def repeat(client: Client) -> None:
    """A whole pass before the next one, so that the same question does not follow at once."""
    chosen = repeated(judged())
    for time in range(2, REPEATS + 2):
        for name, case in chosen:
            client.ask("repeat", f"repeat-{time}/{case_key(name, case)}", judge_request(case.view()))


class HostedWriter:
    """Answers like the writer of the local model, so that the same reader and the same loop can use it."""

    def __init__(self, asked: Callable[[Sequence[Turn], str], dict[str, Any]]):
        self.asked = asked

    def write(self, shared: Sequence[Turn], turn: str, most: int, seconds: float) -> Reply:
        # The limits of the local model are not used. The study has its own, and they stand in the request.
        row = self.asked(shared, turn)
        if row["status"] == "timeout":
            raise TimeoutError
        if row["status"] != "answered":
            raise NoAnswer(row["status"])
        # A blocked answer has no text. It is read like any other unusable one.
        return Reply(row["text"], "length" if row["ended"] == "length" else "end", row["tokens_in"],
                     row["tokens_out"] + row["tokens_thought"], row["seconds"])


class HostedReader(LocalReader):
    system_type: Literal["hosted_model"] = "hosted_model"


class HostedProposer(LocalProposer):
    system_type: Literal["hosted_model"] = "hosted_model"


def read_note(client: Client, task: str, entry: ReleaseEntry) -> dict[str, Any]:
    """One note, with the reader and the checks of the local model."""
    def asked(_: Sequence[Turn], note: str) -> dict[str, Any]:
        return client.ask(task, f"{task}-note/{entry.id}", note_request(note))
    reader = HostedReader(HostedWriter(asked))
    # No second limit of time here: the request has its own, and waiting for the pace is no fault of the model.
    outcome = ask(entry, prompts.prompt(prompts.WITH_EXAMPLES), reader, 3600.0)
    if client.stopped:
        raise Stop(client.stopped)
    reply = reader.reply
    return {"note": entry.id, "status": outcome.status, "problem": reader.problem, "unusable": reader.unusable,
            "rejected": dict(invented(outcome.checked.rejected if outcome.checked else ())),
            "records": outcome.checked.extraction.model_dump(mode="json")["records"] if outcome.checked else [],
            "text": reply and reply.text, "ended": reply and reply.ended, "seconds": reply and round(reply.seconds, 2)}


def read_notes(client: Client) -> list[dict[str, Any]]:
    return [read_note(client, "notes", entry) for entry in notes()]


def search_turns() -> tuple[Turn, ...]:
    """The rules, and the example about an invented engine that the local model gets too."""
    (_, _), *example = prompts.search_turns(prompts.SEARCH)
    return ("system", prompt(SEARCH).text), *example


def search_pair(client: Client, task: str, pair: str, check: Callable[[str, dict[str, Any]], Checked],
                runs: int = SEARCH_RUNS, start: str | None = None) -> dict[str, Any]:
    """One search. Saved answers are read again in their order, so a search can go on after a stop."""
    calls, tried, limited, group = [0], [], [False], f"{start or task}/{pair}"

    def asked(shared: Sequence[Turn], turn: str) -> dict[str, Any]:
        calls[0] += 1
        (_, system), *examples = shared
        body = request(system, [*examples, ("user", turn)])
        try:
            return client.ask(task, f"{group}/{calls[0]}", body, group=group)
        except NoAnswer:
            limited[0] = True
            raise

    def checked(given: dict[str, Any]) -> Checked:
        tried.append(json.dumps(given, sort_keys=True))
        return check(pair, given)

    proposer = HostedProposer(HostedWriter(asked), search_turns())
    waited = client.waited
    # Waiting for the pace of the service is not time of the search.
    result = run_agent(pair, proposer, checked, Budget(runs, SEARCH_SECONDS, SEARCH_TOKENS),
                       provider_seconds=STEP_SECONDS, clock=lambda: monotonic() - (client.waited - waited))
    with client.one_at_a_time:
        if client.stopped:
            raise Stop(client.stopped)
    return {"system": "search-hosted-model", "pair": pair,
            "state": "too_many_requests" if limited[0] and result.state != "found" else result.state,
            "tries": result.search.runs, "undecided": result.search.undecided, "verdict": result.search.verdict,
            "found": result.search.found, "repeated_tries": len(tried) - len(set(tried)), "look_ups": result.look_ups,
            "question": result.question is not None, "failures": list(result.failures),
            "requests": sum(item["group"] == group for item in client.requests),
            "seconds": round(sum(call.reply.seconds for call in proposer.calls), 1),
            "calls": [{"problem": call.problem, "seconds": round(call.reply.seconds, 2)} for call in proposer.calls]}


def saved_searches(freeze_digest: str, folder: Path) -> dict[str, dict[str, Any]]:
    path = folder / "search.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
    return {row["pair"]: row for row in rows if row["freeze"] == freeze_digest}


def search(client: Client, freeze_digest: str, folder: Path) -> None:
    """Both environments of the verifier run here. The verifier alone says whether results differ."""
    from devresolve.search.verifier import PairVerifier
    done = saved_searches(freeze_digest, folder)
    with PairVerifier() as verifier:
        for pair in pairs():
            if pair not in done:
                row = {"freeze": freeze_digest, **search_pair(client, "search", pair, verifier.check)}
                with (folder / "search.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(row) + "\n")


def practice_view(item: dict[str, Any]) -> SystemInput:
    old, new = (Snippet(**item[side]) for side in ("old", "new"))
    # The intent is needed by the type and is never sent.
    return SystemInput(old=old, new=new, prior="1.3.2", target="1.8.0", intent="Practice.")
