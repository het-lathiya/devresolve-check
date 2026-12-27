"""Typed form for numbers that JSON cannot hold. Standard library only: both environments import it."""

from __future__ import annotations

import math
from typing import Any

NON_FINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}


def write_number(value: float) -> float | dict[str, str]:
    """NaN and infinity are results, not errors, so they are written on purpose and never by accident."""
    value = float(value)
    if math.isnan(value):
        return {"nonfinite": "nan"}
    if math.isinf(value):
        return {"nonfinite": "inf" if value > 0 else "-inf"}
    return value


def read_number(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) != {"nonfinite"} or value["nonfinite"] not in NON_FINITE:
            raise ValueError("Unknown typed number.")
        return NON_FINITE[value["nonfinite"]]
    return value
