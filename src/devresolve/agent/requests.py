"""Send one request at a time, count it in a file before it is sent, and save the untouched reply.

The counter, the pace, the lock and the stops are those of the hosted study. New here: limits for each folder, tools in
the body, and the saved content parts, because the service wants its thought signatures back exactly as it sent them.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import digest
from evals.hosted_study import client
from evals.hosted_study.client import FAILURES, PACE_SECONDS, STOPS, TRIES, NoAnswer, Stop
from evals.hosted_study.rules import TEMPERATURE, THINKING

MOST_TOKENS = 2048
FINAL = ("answered", "unreadable")


def request(system: str, contents: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
            schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """The whole body. Tools without a schema may be called. With a schema the reply is an answer and never a call."""
    settings: dict[str, Any] = {"temperature": TEMPERATURE, "candidateCount": 1, "maxOutputTokens": MOST_TOKENS,
                                "thinkingConfig": {"thinkingLevel": THINKING}}
    if schema:
        settings |= {"responseMimeType": "application/json", "responseJsonSchema": schema}
    body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents, "generationConfig": settings}
    if tools:
        body |= {"tools": [{"functionDeclarations": tools}],
                 "toolConfig": {"functionCallingConfig": {"mode": "NONE" if schema else "AUTO"}}}
    return body


def read_reply(raw: bytes) -> dict[str, Any]:
    """The row of the hosted study, with the content parts of the model as they came."""
    row = client.read_answer(raw)
    parts = None
    if row["status"] == "answered":
        candidates = client.content(raw).get("candidates")
        first = candidates[0] if isinstance(candidates, list) and candidates else {}
        content = first.get("content") if isinstance(first, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
    fits = isinstance(parts, list) and all(isinstance(part, dict) for part in parts)
    return {**row, "parts": parts if fits else []}


class Requests(client.Client):
    """The counter of one folder. `limits` names each task and "reserve", which pays for every repeat."""

    system_type = "hosted_model"

    def __init__(self, post: Callable[[bytes], tuple[int, bytes]], folder: Path, *, limits: dict[str, int], total: int,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        super().__init__(post, folder, clock=clock, sleep=sleep)
        self.limits, self.total = limits, total

    def limit(self, task: str) -> int:
        return self.limits.get(task, 0)

    def ask(self, task: str, key: str, body: dict[str, Any]) -> dict[str, Any]:
        """The saved reply, or a new one. A key that has its reply is never sent again.

        A request without a reply is asked at most twice more. That is also true for one that a crash cut off: it was
        counted, nobody knows whether it arrived, and its number is never used again. The returned row also says how
        many requests this key needed and how many seconds they took together.
        """
        with self.one_at_a_time:
            question = digest(body)
            tried = self.tried(key)
            if any(item["body"] != question for item in tried):
                raise Stop("A saved request has the same name and other words. Nothing is sent.")
            while not tried or tried[-1]["status"] not in FINAL:
                lost = sum(item["status"] in FAILURES for item in tried)
                if tried and (lost >= TRIES or self.used()["reserve"] >= self.limit("reserve")):
                    break
                tried.append(self.send("reserve" if tried else task, key, question, body))
            return {"parts": [], "text": None, **tried[-1], "tries": len(tried),
                    "all_seconds": round(sum(item.get("seconds", 0.0) for item in tried), 3)}

    def send(self, task: str, key: str, question: str, body: dict[str, Any]) -> dict[str, Any]:
        self.require_open()
        used, limit = self.used()[task], self.limit(task)
        if len(self.requests) >= self.total or used >= limit:
            self.stopped = (f"The limit of requests is reached: {len(self.requests)} of {self.total}, "
                            f"{task} {used} of {limit}.")
            raise Stop(self.stopped)
        if self.requests:
            self.pause(min(PACE_SECONDS, self.requests[-1]["time"] + PACE_SECONDS - self.clock()))
        counted = {"number": len(self.requests) + 1, "task": task, "key": key, "body": question, "time": self.clock()}
        # Counted first. A crash after this line loses a request and never sends one too many.
        self.requests.append(counted)
        replace_file(self.counter, (json.dumps(self.requests, indent=0) + "\n").encode("ascii"))
        started, wait = time.perf_counter(), 0.0
        try:
            status, raw = self.post(json.dumps(body).encode("utf-8"))
        except NoAnswer as failure:
            row: dict[str, Any] = {"status": str(failure)}
        else:
            if status == 200:
                row = read_reply(raw)
            elif status == 429:
                kind, wait = client.limit_of(raw)
                row = {"status": kind}
            else:
                row = {"status": "service_error" if status >= 500 or status == 408 else "refused"}
            row["http"] = status
        row = {**counted, "seconds": round(time.perf_counter() - started, 3), **row}
        if row["status"] == "daily_limit":
            row["go_on"] = client.go_on_after(datetime.fromtimestamp(self.clock(), timezone.utc)).timestamp()
        self.save(row)
        if row["status"] == "daily_limit":
            self.stopped = self.daily(row["go_on"])
        elif row["status"] in STOPS:
            self.stopped = STOPS[row["status"]]
        if self.stopped:
            raise Stop(self.stopped)
        self.pause(wait)
        return row
