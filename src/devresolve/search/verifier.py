"""Run one input through both sides of a pair and let the verifier's rules decide.

Only this module can say that two calls differ. One verifier run is one comparison of both sides on
one input. A process per version stays alive between inputs, because starting one takes seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import tempfile
from threading import Thread
from time import monotonic
from typing import Any

from devresolve.catalog.schema import PRIOR, TARGET
from devresolve.search.pairs import known_pair
from devresolve.search.schema import check_input
from devresolve.verifier.rules import compare
from devresolve.verifier.runner import (
    VerifierError, interpreter, process_environment, require_environments, stop_tree,
)

WORKER = Path(__file__).resolve().parent / "worker.py"
START_LIMIT = 120.0
INPUT_LIMIT = 30.0
MAX_ANSWER_BYTES = 131_072
DIFFERENT = frozenset({"breaks", "changed_default", "behaviour_change"})


@dataclass(frozen=True)
class Checked:
    verdict: str
    reasons: tuple[str, ...]

    @property
    def state(self) -> str:
        """A new warning beside equal results is no difference in behaviour, so it counts as equal."""
        return "different" if self.verdict in DIFFERENT else "undecided" if self.verdict == "unresolved" else "equal"


class Side:
    """One worker process. After a crash or a time-out the next input starts a new one."""

    def __init__(self, version: str, side: int):
        self.version, self.side = version, side
        self.process: subprocess.Popen | None = None
        self.environment: dict[str, str] | None = None

    def start(self) -> None:
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        # -P and -s keep the working directory and user packages off the import path.
        self.process = subprocess.Popen(
            [str(interpreter(self.version)), "-P", "-s", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, cwd=self.folder.name, env=process_environment(self.folder.name),
            start_new_session=os.name != "nt", creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.lines: Queue[bytes] = Queue()
        Thread(target=self.read, args=(self.process, self.lines), daemon=True).start()
        self.send({"version": self.version, "side": self.side})
        started = self.receive(START_LIMIT)
        self.environment = started.get("environment")
        if self.environment is None:
            self.stop()
            raise VerifierError(started.get("refused") or "A search worker did not start.")

    @staticmethod
    def read(process: subprocess.Popen, lines: Queue) -> None:
        """A thread reads, so that waiting for an answer can have a time limit. An empty line means the end."""
        try:
            with process.stdout as stream:
                while line := stream.readline(MAX_ANSWER_BYTES):
                    lines.put(line)
        except (OSError, ValueError):
            pass
        lines.put(b"")

    def send(self, message: dict[str, Any]) -> None:
        try:
            self.process.stdin.write(json.dumps(message, allow_nan=False).encode("ascii") + b"\n")
            self.process.stdin.flush()
        except OSError:
            # The process has ended. Reading its answer reports that.
            pass

    def receive(self, limit: float) -> dict[str, Any]:
        try:
            raw = self.lines.get(timeout=max(0.0, limit))
        except Empty:
            return {"outcome": "timeout"}
        try:
            return json.loads(raw)
        except ValueError:
            return {"outcome": "crash"}

    def ask(self, pair: str, given: dict[str, Any]) -> None:
        if self.process is None:
            self.start()
        self.send({"pair": pair, "input": given})

    def answer(self, limit: float) -> dict[str, Any]:
        message = self.receive(limit)
        if "refused" in message:
            self.stop()
            raise VerifierError(f"The worker refused the request. {message['refused']}")
        if "result" in message:
            return message["result"]
        self.stop()
        return message if message.get("outcome") in ("timeout", "crash") else {"outcome": "crash"}

    def stop(self) -> None:
        if self.process is not None:
            stop_tree(self.process)
            self.process.stdin.close()
            self.process = None
            self.folder.cleanup()


class PairVerifier:
    """Use as a context manager, so that the processes always end."""

    def __init__(self, input_limit: float = INPUT_LIMIT):
        require_environments()
        self.input_limit = input_limit
        self.sides = Side(PRIOR, 0), Side(TARGET, 1)

    def __enter__(self) -> PairVerifier:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def stop(self) -> None:
        for side in self.sides:
            side.stop()

    def results(self, pair: str, given: dict[str, Any]) -> list[dict[str, Any]]:
        """Both raw results. The request is checked here first, and again inside each worker."""
        check_input(known_pair(pair).space, given)
        try:
            for side in self.sides:
                side.ask(pair, given)
            others = [{name: value for name, value in side.environment.items() if name != "scikit_learn"}
                      for side in self.sides]
            if others[0] != others[1]:
                raise VerifierError("The environments differ in more than scikit-learn.")
            deadline = monotonic() + self.input_limit
            return [side.answer(deadline - monotonic()) for side in self.sides]
        except BaseException:
            # An unread answer would be taken for the answer to the next input.
            self.stop()
            raise

    def check(self, pair: str, given: dict[str, Any]) -> Checked:
        found = compare("deterministic", *self.results(pair, given), known_pair(pair).limits)
        return Checked(found["verdict"], tuple(found["reasons"]))
