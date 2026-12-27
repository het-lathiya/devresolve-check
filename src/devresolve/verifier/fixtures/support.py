"""Typed observations and guarded attempts, shared by every fixture."""

from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
import inspect
import json
from typing import Any
import warnings

import numpy as np
from scipy import sparse

from devresolve.verifier.values import write_number

MAX_VALUES = 1500
# These mean that the machine failed, not that the interface changed.
MACHINE_FAULTS = (MemoryError, OSError)


def plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    return write_number(value) if isinstance(value, float) else value


def observe(value: Any, align: str | None = None, link: str | None = None) -> dict[str, Any]:
    """Describe one output with its type, so that a change of type is visible beside equal values.

    align says which freedom the output has: grouping for cluster labels, sign-rows or sign-columns
    for vectors whose sign is arbitrary. Classifier coefficients have no such freedom.
    """
    if value is None or isinstance(value, (bool, int, float, str, np.generic)):
        return {"kind": "scalar", "type": type(value).__name__, "value": plain(value)}
    dense = value.toarray() if sparse.issparse(value) else value
    if not isinstance(dense, np.ndarray):
        raise TypeError("An observation must be a scalar, an array or a sparse matrix.")
    if dense.size > MAX_VALUES:
        raise ValueError("An observation is too large to save.")
    result = {"kind": "array", "container": type(value).__name__, "dtype": str(dense.dtype),
              "shape": list(dense.shape), "values": [plain(item) for item in dense.ravel()]}
    if align:
        result["align"] = align
    if link:
        result["link"] = link
    return result


def fingerprint(*arrays: Any) -> str:
    """Digest of generated data. Equal digests prove that both versions received the same input."""
    result = sha256()
    for array in arrays:
        array = np.asarray(array)
        result.update(f"{array.dtype}{array.shape}".encode("ascii"))
        result.update(json.dumps(array.tolist()).encode("utf-8") if array.dtype == object else array.tobytes())
    return result.hexdigest()


def signature_defaults(function: Callable, names: tuple[str, ...]) -> dict[str, Any]:
    """Defaults as each installed version declares them. A removed parameter is reported as absent."""
    parameters = inspect.signature(function).parameters
    return {name: observe(parameters[name].default) if name in parameters else {"kind": "absent"} for name in names}


def attempt(call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run only the call under test, and keep its warnings and the category of its error."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result: dict[str, Any] = {"outcome": "value", "observations": call()}
        except MACHINE_FAULTS:
            raise
        except Exception as error:
            result = {"outcome": "error", "error": {
                "type": type(error).__name__,
                "bases": [base.__name__ for base in type(error).__mro__[1:] if base.__module__ == "builtins"
                          and issubclass(base, Exception) and base is not Exception],
                "message": str(error).strip().splitlines()[0][:200] if str(error).strip() else ""}}
    unique = {(item.category.__name__, " ".join(str(item.message).split())[:300]): None for item in caught}
    result["warnings"] = [{"category": category, "message": message} for category, message in unique]
    return result


def attempt_seeds(seeds: list[int], call: Callable[[int], dict[str, Any]]) -> dict[str, Any]:
    """Collect one number per metric and seed. An error for any seed is the outcome of the attempt."""
    def every_seed() -> dict[str, Any]:
        rows = [call(seed) for seed in seeds]
        return {name: {"kind": "samples", "values": [plain(row[name]) for row in rows]} for name in rows[0]}
    return attempt(every_seed)
