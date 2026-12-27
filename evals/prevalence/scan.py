"""Fetch, check and delete every drawn project, and save what the check said before the next one starts.

The check runs as its own process, as a user would start it, from the root of this repository. The folder of a project
is never the working folder of a Python process, because Python would import from it.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
from threading import Event
import time
from typing import Any

from pydantic import ValidationError

from devresolve.catalog.result import CheckResult
from devresolve.contracts import ROOT

from .fetch import FetchError, fetch, workplace
from .sample import HERE, PRIVATE, StudyError, load_drawn, rules, save

SCANS, SOURCES = PRIVATE / "scans", PRIVATE / "sources"
WORKERS = 4


def command(python: str, project: Path) -> list[str]:
    return [python, "-m", "devresolve.cli", "check", str(project), "--prior", "1.3.2", "--target", "1.8.0",
            "--format", "json"]


def child(arguments: list[str], seconds: float) -> tuple[int, bytes]:
    environment = {**os.environ, "DEVRESOLVE_LOAD_ENV": "false", "PYTHONUTF8": "1"}
    done = subprocess.run(arguments, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=seconds)
    return done.returncode, done.stdout


def committed() -> bool:
    """Whether the rules and the code of this study are the committed ones."""
    changed = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", str(HERE)], capture_output=True,
                             check=True, timeout=60).stdout
    return not changed.strip()


def reachable() -> bool:
    """A project is only counted as not fetched when the service itself can be reached."""
    try:
        with socket.create_connection(("github.com", 443), 15):
            return True
    except OSError:
        return False


def one_finding(result: CheckResult, seed: int, identity: int) -> int | None:
    """The finding of this project that a reader may get. Chosen here, because the code is deleted afterwards."""
    return random.Random(f"{seed}-{identity}").randrange(len(result.findings)) if result.findings else None


def check_project(project: Path, given: dict[str, Any]) -> dict[str, Any]:
    """What the check says about one folder, or the reason why it says nothing."""
    limits = given["check"]
    try:
        code, output = child(command(sys.executable, project), limits["seconds"])
    except subprocess.TimeoutExpired:
        return {"state": "not_read", "reason": "check_time"}
    try:
        result = CheckResult.model_validate_json(json.dumps(json.loads(output)["result"]))
    except (ValueError, KeyError, ValidationError):
        return {"state": "not_read", "reason": "check_failed"}
    if code == 2 or result.status == "failed":
        return {"state": "not_read", "reason": "check_failed"}
    if not result.coverage.files_inspected:
        return {"state": "not_read", "reason": "no_file_read", "result": result.model_dump(mode="json")}
    try:
        code, output = child([sys.executable, "-m", "evals.prevalence", "read", str(project)], limits["read_seconds"])
        facts = json.loads(output) if not code else None
    except (subprocess.TimeoutExpired, ValueError):
        facts = None
    if facts is None:
        return {"state": "not_read", "reason": "imports_not_read", "result": result.model_dump(mode="json")}
    return {"state": "read", "reason": None, "result": result.model_dump(mode="json"), **facts}


def examine(item: dict[str, Any], given: dict[str, Any],
            fetcher: Callable[..., tuple[Path, dict]] = fetch) -> dict[str, Any]:
    """One project from the fetch to its record. The folder is gone afterwards, also after a failure."""
    rule = given["fetch"]
    record = {"number": item["number"], "id": item["id"], "commit": item["commit"],
              "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "left_out": {}}
    started = time.monotonic()
    if item["commit"] is None:
        return {**record, "state": "not_fetched", "reason": "no_commit", "seconds": 0.0}
    with workplace() as home:
        try:
            project, record["left_out"] = fetcher(
                item["clone_url"], item["commit"], home, largest=rule["largest_file_bytes"], seconds=rule["seconds"],
                attempts=rule["attempts"])
        except FetchError as error:
            return {**record, "state": "not_fetched", "reason": f"fetch_{error}",
                    "seconds": round(time.monotonic() - started, 1)}
        record |= check_project(project, given)
        chosen = None
        if record["state"] == "read":
            result = CheckResult.model_validate_json(json.dumps(record["result"]))
            chosen = one_finding(result, given["reading"]["seed"], item["id"])
            if chosen is not None:
                source = project.joinpath(*result.findings[chosen].path.split("/"))
                SOURCES.mkdir(parents=True, exist_ok=True)
                if source.is_file():
                    # The ending keeps it from being taken for code of this repository.
                    (SOURCES / f"{item['number']:03}.txt").write_bytes(source.read_bytes())
        return {**record, "chosen_finding": chosen, "seconds": round(time.monotonic() - started, 1)}


def scan_all(minutes: float) -> dict[str, int]:
    """Continue the study. A saved project is never asked again, whatever its answer was."""
    if not committed():
        raise StudyError("Commit the rules and the code of this study first.")
    given, drawn = rules(), load_drawn()
    left = [item for item in drawn if not (SCANS / f"{item['number']:03}.json").exists()]
    stop, end = Event(), time.monotonic() + minutes * 60

    def work(item: dict[str, Any]) -> None:
        if stop.is_set() or time.monotonic() > end:
            return
        record = examine(item, given)
        if record["state"] == "not_fetched" and record["reason"] != "no_commit" and not reachable():
            # The connection is down, which says nothing about the project.
            stop.set()
            return
        save(SCANS / f"{item['number']:03}.json", record)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(work, left))
    done = len(list(SCANS.glob("*.json"))) if SCANS.is_dir() else 0
    return {"drawn": len(drawn), "saved": done, "left": len(drawn) - done}
