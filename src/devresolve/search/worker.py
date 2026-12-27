"""Answers comparisons for one side of a pair, one after another, inside one of the two environments.

Started by devresolve.search.verifier. The first line names the version and the side. Every
further line is one request with a declared pair and one input. The worker checks both again.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
# Appended, so an installed package is never replaced by a file of this repository.
sys.path.append(str(ROOT))

from devresolve.search.pairs import known_pair  # noqa: E402
from devresolve.search.schema import check_input  # noqa: E402
from devresolve.verifier.registry import Refused  # noqa: E402
from devresolve.verifier.worker import VERSIONS, environment, private_output, send  # noqa: E402

MAX_LINE_BYTES = 4096
MAX_RESULT_BYTES = 100_000


def read_request(raw: bytes, fields: set[str]) -> dict[str, Any]:
    if len(raw) > MAX_LINE_BYTES:
        raise Refused("The request is too large.")
    try:
        request = json.loads(raw)
    except ValueError:
        raise Refused("The request is not valid JSON.") from None
    if not isinstance(request, dict) or set(request) != fields:
        raise Refused("The request does not have the expected fields.")
    return request


def answer(side: int, request: dict[str, Any]) -> dict[str, Any]:
    import numpy
    from devresolve.search.calls import run_call

    # Every call states its seed. This only covers code that would use the global generators.
    random.seed(0)
    numpy.random.seed(0)
    try:
        result = run_call(request["pair"], side, request["input"])
        size = len(json.dumps(result, allow_nan=False))
    except Exception as error:
        return {"outcome": "fault", "error": type(error).__name__}
    return result if size <= MAX_RESULT_BYTES else {"outcome": "fault", "error": "ResultTooLarge"}


def main() -> int:
    output, lines = private_output(), sys.stdin.buffer
    try:
        start = read_request(lines.readline(MAX_LINE_BYTES + 1), {"version", "side"})
        if start["version"] not in VERSIONS or type(start["side"]) is not int or start["side"] not in (0, 1):
            raise Refused("Unsupported version or side.")
        installed = environment()
        if installed["scikit_learn"] != start["version"]:
            raise Refused("This environment does not have the requested scikit-learn version.")
        send(output, {"environment": installed})
        while raw := lines.readline(MAX_LINE_BYTES + 1):
            request = read_request(raw, {"pair", "input"})
            check_input(known_pair(request["pair"]).space, request["input"])
            send(output, {"result": answer(start["side"], request)})
    except Refused as error:
        send(output, {"refused": str(error)})
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
