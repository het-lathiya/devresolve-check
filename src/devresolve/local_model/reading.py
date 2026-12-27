"""Let the local model read one release note, in a short form that code turns into the records of the schema.

The model names one change: a quote, symbols, parameters and a kind. Code writes one record for each pair of a symbol and a
parameter, completes a name with the module of the note, and gives every field the same quote. The checks of
`src/devresolve/extraction` then empty every field that the quote or the note does not prove.
"""

from __future__ import annotations

from collections import Counter
import json
from typing import Any, Literal

from pydantic import ValidationError

from devresolve.catalog.loader import CatalogError
from devresolve.extraction.schema import (
    FIELDS, QuotedClass, QuotedParameter, QuotedSymbol, QuotedText, QuotedVersion,
)

from .writer import Reply, Turn, first_object, parsed

CHANGE = {"quote", "symbols", "parameters", "kind", "old", "new", "version"}
KINDS = {"symbol": QuotedSymbol, "parameter": QuotedParameter, "old_behaviour": QuotedText,
         "new_behaviour": QuotedText, "version": QuotedVersion, "change_class": QuotedClass}
MOST_TOKENS, SECONDS = 256, 60.0
Problem = Literal["invalid_output", "unsupported_field"]


def full_name(name: Any, module: str) -> Any:
    """The public path. A name with a module gets the name of the library, a bare one the module of the note."""
    if not isinstance(name, str) or name.startswith("sklearn."):
        return name
    name = name.removesuffix("()")
    if name[:1].islower() and "." in name:
        return f"sklearn.{name}"
    return f"{module}.{name}" if module.startswith("sklearn.") else name


def possible(name: str, value: Any, quote: str) -> dict[str, Any] | None:
    """A value that the field cannot hold, such as an unknown class, leaves the field empty."""
    given = {"value": value, "quote": quote}
    try:
        KINDS[name].model_validate_json(json.dumps(given))
    except ValidationError:
        return None
    return given


def records(content: Any, module: str) -> tuple[list[dict[str, Any]], int]:
    """The short form in full, and how many values no field can hold. A wrong shape is refused as a whole."""
    if not isinstance(content, dict) or "quote" not in content:
        raise ValueError("invalid_output")
    if set(content) - CHANGE:
        raise ValueError("unsupported_field")
    quote, symbols, parameters = content["quote"], content.get("symbols") or [], content.get("parameters") or []
    if quote is None:
        return [], 0
    if not isinstance(quote, str) or not isinstance(symbols, list) or not isinstance(parameters, list):
        raise ValueError("invalid_output")
    result: dict[str, dict[str, Any]] = {}
    unusable = 0
    for symbol in symbols or [None]:
        for parameter in parameters or [None]:
            values = {"symbol": full_name(symbol, module), "parameter": parameter, "old_behaviour": content.get("old"),
                      "new_behaviour": content.get("new"), "version": content.get("version"),
                      "change_class": content.get("kind")}
            record = {name: possible(name, values[name], quote) for name in FIELDS}
            unusable += sum(values[name] is not None and record[name] is None for name in FIELDS)
            # A name can be written twice. It is one record.
            if any(record.values()):
                result.setdefault(json.dumps([record["symbol"], record["parameter"]]), record)
    return list(result.values()), unusable


class LocalReader:
    """A provider for `extraction.provider.ask`. It keeps the last reply and problem, so that a study can count them."""

    system_type: Literal["local_model"] = "local_model"

    def __init__(self, writer: Any, examples: tuple[Turn, ...] = ()):
        self.writer, self.examples = writer, examples
        self.reply: Reply | None = None
        self.problem: Problem | None = None
        self.unusable = 0

    def extract(self, prompt: str, note: str, timeout: float) -> str:
        self.reply, self.problem, self.unusable = None, None, 0
        self.reply = self.writer.write([("system", prompt), *self.examples], note, MOST_TOKENS, min(timeout, SECONDS))
        if self.reply.ended == "time":
            raise TimeoutError
        try:
            content = parsed(first_object(self.reply.text), numbers_as_words=True)
        except (ValueError, RecursionError, CatalogError):
            self.problem = "invalid_output"
            # Given back as it is. The shared reader refuses it too, and nothing replaces it.
            return self.reply.text
        try:
            found, self.unusable = records(content, json.loads(note)["module"])
            return json.dumps({"records": found})
        except ValueError as error:
            self.problem = "unsupported_field" if str(error) == "unsupported_field" else "invalid_output"
            # Never the answer itself: written in the long form it would pass without the steps above.
            return json.dumps({"refused": self.problem})


def invented(rejected: Any) -> Counter:
    """How many fields were emptied, for each reason."""
    return Counter(reason for _, _, reason in rejected)
