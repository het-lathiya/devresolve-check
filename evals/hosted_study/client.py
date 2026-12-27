"""Send one question at a time to the hosted model, and count it in a file before it is sent.

The counter has a limit for each task and one for the whole study. Every answer is saved at once, so a later start asks
only what has no answer yet. The key is read by this program alone. It goes into one header and into nothing else.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
from ssl import create_default_context
from threading import RLock
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPSHandler, ProxyHandler, Request, build_opener

from devresolve_server.environment import root_environment
from devresolve_server.generation_provider import GEMINI_MODEL, NoRedirect
from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import digest
from devresolve.contracts import ROOT

# Ignored by Git. It holds the counter and the text of every answer.
FOLDER = ROOT / "data" / "generated" / "hosted_study"
MODEL = GEMINI_MODEL
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
# The ordered name, or the same name with the number or the date of one fixed version. A preview is another model.
ACCEPTED_NAME = re.compile(rf"(?:models/)?{re.escape(MODEL)}(?:-\d{{3}}|-\d{{2}}-\d{{2,4}})?")
LIMITS = {"practice": 15, "judge": 71, "repeat": 40, "notes": 34, "search": 91, "reserve": 19}
TOTAL = 270
PAIR_LIMIT = 7
# Ten requests a minute at most. An even pace never needs a long wait in the middle of a search.
PACE_SECONDS = 6.1
SECONDS = 30.0
# The first request for a question, and at most two more from the reserve when no answer came back.
TRIES = 3
MOST_BYTES = 262_144
LONGEST_WAIT = 90.0
FAILURES = ("no_connection", "timeout", "service_error", "too_fast", "interrupted")
STOPS = {"wrong_model": "The answer does not name the ordered model. Nothing more is sent.",
         "refused": "The service refused the request itself, for example because of the key. Nothing more is sent.",
         "unknown_limit": "The service names a limit but not which one. Nothing more is sent now. Go on after an hour."}


class Stop(RuntimeError):
    """Nothing more may be sent now. The text never holds a key or a text of the service."""


class NoAnswer(RuntimeError):
    """The request left, and nothing usable of the service came back."""


def key_from_settings() -> str | None:
    """The key of the local settings, or None. Only this process reads them."""
    os.environ["DEVRESOLVE_LOAD_ENV"] = "true"
    key = root_environment().get("GEMINI_API_KEY", "")
    return key if key and all(33 <= ord(char) <= 126 for char in key) else None


def service(key: str, opener: Any = None) -> Callable[[bytes], tuple[int, bytes]]:
    """One fixed address, checked certificates, no redirect and no proxy."""
    opener = opener or build_opener(ProxyHandler({}), NoRedirect(), HTTPSHandler(context=create_default_context()))

    def post(body: bytes) -> tuple[int, bytes]:
        request = Request(URL, data=body, method="POST",
                          headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        try:
            try:
                with opener.open(request, timeout=SECONDS) as response:
                    return response.status, response.read(MOST_BYTES + 1)
            except HTTPError as error:
                with error:
                    return error.code, error.read(MOST_BYTES)
        except TimeoutError:
            raise NoAnswer("timeout") from None
        except URLError as error:
            raise NoAnswer("timeout" if isinstance(error.reason, TimeoutError) else "no_connection") from None
        except (OSError, HTTPException):
            raise NoAnswer("no_connection") from None
    return post


def content(raw: bytes) -> dict[str, Any]:
    try:
        found = json.loads(raw)
    except (ValueError, RecursionError):
        return {}
    return found if isinstance(found, dict) else {}


def limit_of(raw: bytes) -> tuple[str, float]:
    """Which limit a 429 names, and how long to wait. The names are those of the error details of the service."""
    error = content(raw).get("error")
    details = error.get("details") if isinstance(error, dict) else None
    details = [item for item in details if isinstance(item, dict)] if isinstance(details, list) else []
    names, wait = [], None
    for item in details:
        violations = item.get("violations")
        names += [str(one.get("quotaId", "")) for one in violations if isinstance(one, dict)] if isinstance(
            violations, list) else []
        if found := re.fullmatch(r"(\d{1,6})(?:\.\d+)?s", str(item.get("retryDelay", ""))):
            wait = float(found[1]) + 1
    if any("PerDay" in name for name in names):
        return "daily_limit", 0.0
    if any("PerMinute" in name for name in names) or wait is not None and wait <= LONGEST_WAIT:
        return "too_fast", min(wait or 60.0, LONGEST_WAIT)
    return "unknown_limit", 0.0


def go_on_after(now: datetime) -> datetime:
    """The day of the service ends at midnight Pacific time. 08:00 UTC is the later of its two forms."""
    today = now.astimezone(timezone.utc).replace(hour=8, minute=0, second=0, microsecond=0)
    return today if now < today else today + timedelta(days=1)


def number(value: Any) -> int:
    return value if type(value) is int and value >= 0 else 0


def read_answer(raw: bytes) -> dict[str, Any]:
    """The parts of a good reply that are saved. Whether its text can be used is decided later."""
    found = content(raw)
    usage = found.get("usageMetadata") if isinstance(found.get("usageMetadata"), dict) else {}
    row = {"model": None, "text": None, "ended": None, "tokens_in": number(usage.get("promptTokenCount")),
           "tokens_out": number(usage.get("candidatesTokenCount")),
           "tokens_thought": number(usage.get("thoughtsTokenCount"))}
    if len(raw) > MOST_BYTES or not found:
        return {**row, "status": "unreadable"}
    name = found.get("modelVersion")
    if not isinstance(name, str) or not ACCEPTED_NAME.fullmatch(name):
        return {**row, "status": "wrong_model"}
    row["model"] = name
    candidates = found.get("candidates")
    first = candidates[0] if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict) else {}
    parts = first["content"].get("parts") if isinstance(first.get("content"), dict) else None
    text = "".join(part["text"] for part in parts if isinstance(part, dict) and isinstance(part.get("text"), str)
                   and not part.get("thought")) if isinstance(parts, list) else ""
    reason = first.get("finishReason")
    ended = {"STOP": "end", "MAX_TOKENS": "length"}.get(reason if isinstance(reason, str) else "", "blocked")
    return {**row, "status": "answered", "text": text, "ended": ended}


@contextmanager
def alone(folder: Path) -> Iterator[None]:
    """One process at a time. The system frees the lock when the process ends."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Stop("Another process of this study is still running.") from None
        yield


class Client:
    """The counter, the pace and the saved answers. Use it inside `alone`."""

    def __init__(self, post: Callable[[bytes], tuple[int, bytes]], folder: Path = FOLDER, *,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        self.post, self.clock, self.sleep = post, clock, sleep
        self.counter, self.answers = folder / "requests.json", folder / "answers.jsonl"
        self.waited = 0.0
        self.stopped: str | None = None
        # A search can stop waiting while a request is still open. The next one waits for it.
        self.one_at_a_time = RLock()
        folder.mkdir(parents=True, exist_ok=True)
        self.requests: list[dict[str, Any]] = (
            json.loads(self.counter.read_text(encoding="ascii")) if self.counter.is_file() else [])
        self.rows: list[dict[str, Any]] = [json.loads(line) for line in self.answers.read_text(
            encoding="utf-8").splitlines()] if self.answers.is_file() else []
        known = {(item["number"], item["key"]) for item in self.requests}
        if [item["number"] for item in self.requests] != list(range(1, len(self.requests) + 1)) or any(
                (row["number"], row["key"]) not in known for row in self.rows):
            raise Stop("The counter does not fit the saved answers. Nothing is sent.")

    def used(self) -> Counter:
        return Counter(item["task"] for item in self.requests)

    def require_open(self) -> None:
        """Remember a stop, also one of an earlier start, so that it costs no further request."""
        if self.stopped:
            raise Stop(self.stopped)
        last = self.rows[-1] if self.rows else {}
        if any(row["status"] == "wrong_model" for row in self.rows):
            raise Stop(STOPS["wrong_model"])
        if last.get("status") == "daily_limit" and self.clock() < last["go_on"]:
            raise Stop(self.daily(last["go_on"]))

    @staticmethod
    def daily(moment: float) -> str:
        when = datetime.fromtimestamp(moment, timezone.utc).strftime("%Y-%m-%d %H:%M")
        return f"The daily limit of the service is reached. Go on after {when} UTC. Nothing is asked twice then."

    def tried(self, key: str) -> list[dict[str, Any]]:
        """Every earlier request for this question. One without a saved row was cut off after it was counted."""
        saved = {row["number"]: row for row in self.rows}
        return [saved.get(item["number"], {**item, "status": "interrupted"})
                for item in self.requests if item["key"] == key]

    def ask(self, task: str, key: str, body: dict[str, Any], *, group: str | None = None) -> dict[str, Any]:
        """The saved answer, or a new one. A failure is asked again from the reserve, except in a search.

        In a search the loop itself asks again, and every request counts for its pair, which is the group.
        """
        with self.one_at_a_time:
            return self.asked(task, key, body, group)

    def asked(self, task: str, key: str, body: dict[str, Any], group: str | None) -> dict[str, Any]:
        question = digest(body)
        tried = self.tried(key)
        if any(item["body"] != question for item in tried):
            raise Stop(f"The question {key} is not the one that was asked before.")
        if tried and (tried[-1]["status"] in ("answered", "unreadable") or group and tried[-1]["status"] in FAILURES
                      and tried[-1]["status"] != "interrupted"):
            return tried[-1]
        while True:
            lost = sum(item["status"] in FAILURES for item in tried)
            pays = "reserve" if tried and task in ("judge", "repeat", "notes") else task
            if tried and (lost >= TRIES or pays == "reserve" and self.used()["reserve"] >= LIMITS["reserve"]):
                return tried[-1]
            row = self.send(pays, key, question, body, group)
            tried.append(row)
            if group or row["status"] not in FAILURES:
                return row

    def send(self, task: str, key: str, question: str, body: dict[str, Any], group: str | None) -> dict[str, Any]:
        self.require_open()
        if len(self.requests) >= TOTAL or self.used()[task] >= LIMITS[task]:
            self.stopped = (f"The limit of requests is reached: {len(self.requests)} of {TOTAL}, "
                            f"{task} {self.used()[task]} of {LIMITS[task]}.")
            raise Stop(self.stopped)
        if group and sum(item["group"] == group for item in self.requests) >= PAIR_LIMIT:
            raise NoAnswer("pair_limit")
        if self.requests:
            self.pause(min(PACE_SECONDS, self.requests[-1]["time"] + PACE_SECONDS - self.clock()))
        counted = {"number": len(self.requests) + 1, "task": task, "key": key, "group": group, "body": question,
                   "time": self.clock()}
        # Counted first. A crash after this line loses a request and never sends one too many.
        self.requests.append(counted)
        replace_file(self.counter, (json.dumps(self.requests, indent=0) + "\n").encode("ascii"))
        started, wait = time.perf_counter(), 0.0
        try:
            status, raw = self.post(json.dumps(body).encode("utf-8"))
        except NoAnswer as failure:
            row = {"status": str(failure)}
        else:
            if status == 200:
                row = read_answer(raw)
            elif status == 429:
                kind, wait = limit_of(raw)
                row = {"status": kind}
            else:
                row = {"status": "service_error" if status >= 500 or status == 408 else "refused"}
            row["http"] = status
        row = {**counted, "seconds": round(time.perf_counter() - started, 3), **row}
        if row["status"] == "daily_limit":
            row["go_on"] = go_on_after(datetime.fromtimestamp(self.clock(), timezone.utc)).timestamp()
        self.save(row)
        if row["status"] == "daily_limit":
            self.stopped = self.daily(row["go_on"])
        elif row["status"] in STOPS:
            self.stopped = STOPS[row["status"]]
        if self.stopped:
            raise Stop(self.stopped)
        self.pause(wait)
        return row

    def pause(self, seconds: float) -> None:
        if seconds > 0:
            self.waited += seconds
            self.sleep(seconds)

    def save(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        with self.answers.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
