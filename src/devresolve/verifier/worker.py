"""Runs one registered fixture inside one of the two environments.

Started by the runner as its own process. It reads one JSON request from standard input and writes
two JSON lines to standard output: the installed versions, then the result. The first line is sent
before the fixture starts, so a fixture that crashes or hangs still has a known environment.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import platform
import random
import re
import sys
import sysconfig
from typing import Any, BinaryIO

ROOT = Path(__file__).resolve().parents[3]
MAX_REQUEST_BYTES = 16_384
MAX_RESULT_BYTES = 28_000
VERSIONS = ("1.3.2", "1.8.0")


def send(output: BinaryIO, value: dict[str, Any]) -> None:
    output.write(json.dumps(value, sort_keys=True, allow_nan=False).encode("ascii") + b"\n")
    output.flush()


def private_output() -> BinaryIO:
    """Keep the real standard output for results, so a print in a library cannot corrupt them."""
    output = os.fdopen(os.dup(1), "wb")
    sink = os.open(os.devnull, os.O_WRONLY)
    os.dup2(sink, 1)
    os.close(sink)
    return output


def read_request(raw: bytes) -> tuple[Any, dict[str, Any]]:
    # Appended, so an installed package is never replaced by a file of this repository.
    sys.path.append(str(ROOT))
    from devresolve.verifier.registry import Refused, check_request

    if len(raw) > MAX_REQUEST_BYTES:
        raise Refused("The request is too large.")
    try:
        request = json.loads(raw)
    except ValueError:
        raise Refused("The request is not valid JSON.") from None
    if not isinstance(request, dict) or set(request) != {"version", "fixture", "inputs", "seeds"}:
        raise Refused("The request does not have the expected fields.")
    if request["version"] not in VERSIONS:
        raise Refused("Unsupported version.")
    return check_request(request["fixture"], request["inputs"], request["seeds"]), request


def environment() -> dict[str, str]:
    import joblib
    import numpy
    import scipy
    import sklearn
    import threadpoolctl

    return {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": numpy.__version__,
            "scipy": scipy.__version__, "joblib": joblib.__version__, "threadpoolctl": threadpoolctl.__version__,
            "platform": re.sub(r"[^A-Za-z0-9_-]", "_", sysconfig.get_platform())[:40]}


def run_fixture(known: Any, request: dict[str, Any]) -> dict[str, Any]:
    import numpy

    # The module name comes from the registry, never from the request.
    module = importlib.import_module(f"devresolve.verifier.fixtures.{known.module}")
    # Fixtures pass their own seeds. This only covers code that would use the global generators.
    random.seed(0)
    numpy.random.seed(0)
    arguments = dict(request["inputs"])
    if known.seeded:
        arguments["seeds"] = request["seeds"]
    try:
        result = getattr(module, known.function)(**arguments)
        size = len(json.dumps(result, allow_nan=False))
    except Exception as error:
        return {"outcome": "fault", "error": type(error).__name__}
    return result if size <= MAX_RESULT_BYTES else {"outcome": "fault", "error": "ResultTooLarge"}


def main() -> int:
    output = private_output()
    raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    try:
        known, request = read_request(raw)
    except ValueError as error:
        send(output, {"refused": str(error)})
        return 3
    installed = environment()
    if installed["scikit_learn"] != request["version"]:
        send(output, {"refused": "This environment does not have the requested scikit-learn version."})
        return 3
    send(output, {"environment": installed})
    send(output, {"result": run_fixture(known, request)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
