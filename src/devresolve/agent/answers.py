"""The typed answer, how it is read, and the check of it that needs no model."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, get_args

from pydantic import Field, ValidationError

from devresolve.catalog.schema import Strict
from devresolve.local_model.writer import first_object, parsed

Verdict = Literal["result changes", "call fails", "same on the tested input", "cannot tell"]
VERDICTS: tuple[str, ...] = get_args(Verdict)
SAME, UNKNOWN = VERDICTS[2], VERDICTS[3]
# The explanation comes first, so the model writes its reason before its verdict.
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object", "required": ["explanation", "quotes", "comparisons", "verdict"], "additionalProperties": False,
    "properties": {
        "explanation": {"type": "string", "description": "One short sentence."},
        "quotes": {"type": "array", "maxItems": 5, "items": {
            "type": "object", "required": ["passage", "text"], "additionalProperties": False,
            "properties": {"passage": {"type": "string", "description": "The id of a returned passage."},
                           "text": {"type": "string", "description": "A few words of it, copied word for word."}}}},
        "comparisons": {"type": "array", "maxItems": 5, "items": {"type": "string"},
                        "description": "The ids of the comparisons that the answer rests on."},
        "verdict": {"type": "string", "enum": list(VERDICTS)}}}


class Quote(Strict):
    passage: Annotated[str, Field(min_length=1, max_length=300)]
    text: Annotated[str, Field(min_length=1, max_length=3000)]


class Answer(Strict):
    explanation: Annotated[str, Field(min_length=1, max_length=1000)]
    quotes: Annotated[tuple[Quote, ...], Field(max_length=10)]
    comparisons: Annotated[tuple[Annotated[str, Field(min_length=1, max_length=40)], ...], Field(max_length=10)]
    verdict: Verdict


def read_answer(row: dict[str, Any]) -> tuple[Answer | None, str | None]:
    """The whole answer, or None and the reason. Words around the object, such as a code fence, are not used."""
    if row.get("status") != "answered":
        return None, "no_answer"
    if row.get("ended") != "end":
        return None, "cut_off" if row.get("ended") == "length" else "blocked"
    try:
        content = parsed(first_object(row.get("text") or ""))
    except (ValueError, RecursionError):
        return None, "no_object"
    try:
        return Answer.model_validate_json(json.dumps(content)), None
    except ValidationError:
        return None, "wrong_form"


def plain(text: str) -> str:
    return " ".join(text.split())


def check(answer: Answer, passages: dict[str, str], comparisons: dict[str, dict[str, Any]]) -> list[str]:
    """What is wrong with the answer. An empty list means that the answer is supported.

    `passages` and `comparisons` hold what this run returned, and nothing else counts. Only white space is evened out.
    """
    problems = []
    for number, quote in enumerate(answer.quotes, 1):
        if quote.passage not in passages:
            problems.append(f"Quote {number} names a passage that was not returned.")
        elif not plain(quote.text) or plain(quote.text) not in plain(passages[quote.passage]):
            problems.append(f"Quote {number} does not stand in its passage word for word.")
    if any(name not in comparisons for name in answer.comparisons):
        problems.append("A named comparison does not exist in this run.")
    if answer.verdict == SAME and any(item["agree"] == "no" for item in comparisons.values()):
        problems.append("The answer says that the result is the same, and a comparison of this run shows a difference.")
    if answer.verdict != UNKNOWN and not answer.quotes and not answer.comparisons:
        problems.append("The answer names no quote and no comparison.")
    return problems
