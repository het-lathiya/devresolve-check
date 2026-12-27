"""Choose the program and its data by shared words, without a model.

This rival has the same information as version 2 of the agent: the code of the question fills in every argument, and one
line describes each data set. Only the choice of the program and its data is made by counting words. The rule is fixed.
"""

from __future__ import annotations

import re
from typing import Any

from devresolve.agent.answers import UNKNOWN
from devresolve.agent.comparing import Comparer
from devresolve.agent_2.arguments import DATA, FromCode, describe
from devresolve.verifier.registry import Refused
from evals.agent_study.fixed_order import SECONDS, verdict_of

WORD = re.compile(r"[a-z_]+|\d+(?:\.\d+)?")


def words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def score(first: str, second: str) -> float:
    """The number of shared words divided by the number of all words of both."""
    one, two = words(first), words(second)
    return len(one & two) / len(one | two) if one | two else 0.0


def candidates(described: list[dict[str, Any]]) -> list[tuple[str, dict[str, str], str]]:
    """Every program with each of its data sets, and the text that is compared with the question."""
    found = []
    for item in described:
        if isinstance(item["inputs"], dict):
            found += [(item["name"], {DATA: name}, line) for name, line in item["inputs"][DATA].items()]
        else:
            found.append((item["name"], {}, " ".join((item["what"], item.get("rows", "")))))
    return found


def answer(code: str, data: str, comparer: Comparer) -> dict[str, Any]:
    """The verdict of the first candidate that runs. The best score goes first, and equal ones keep their order."""
    asked, refused = FromCode(comparer, code), 0
    ranked = sorted(candidates(describe(asked.call)), key=lambda item: -score(item[2], data))
    for program, given, line in ranked:
        try:
            result, _ = asked.timed(program, given, 0, SECONDS)
        except Refused:
            refused += 1
            continue
        return {"verdict": verdict_of(result), "program": program, "data": given.get(DATA),
                "score": round(score(line, data), 4), "candidates": len(ranked), "refused": refused}
    return {"verdict": UNKNOWN, "program": None, "data": None, "score": None, "candidates": len(ranked), "refused": refused}
