"""The record that is taken from one release note, and the check that its words are really in the note.

A field is either empty or a value with a quote. The quote is an exact part of `text_without_tag`, compared
character by character: no change of case, of Unicode form or of white space is allowed. The value itself must follow
from the quote as well, so that a true quote cannot carry an invented value.
"""

from __future__ import annotations

from collections.abc import Callable
import re
from typing import Annotated, Any, Literal, get_args

from pydantic import Field, model_validator

from devresolve.catalog.schema import Parameter, Slug, Strict, Symbol, Text
from devresolve.contracts import Release, ReleaseEntry

EXTRACTION_VERSION = 1
# What the words say was done. This is not the effect on a user, such as "results change", which only a person labels.
ChangeClass = Literal["added", "removed", "deprecated", "renamed", "default_changed", "fixed"]
Quote = Annotated[str, Field(min_length=1, max_length=1200)]
# A class is only accepted with a quote that holds one of its words.
CLASS_WORDS: dict[str, re.Pattern[str]] = {
    "added": re.compile(r"\b(?:add(?:s|ed|ition)?|new|introduc(?:es?|ed)|exposed?)\b", re.I),
    "removed": re.compile(r"\b(?:remov(?:es?|ed|al)|dropp?(?:s|ed)?)\b", re.I),
    "deprecated": re.compile(r"\bdeprecat(?:es?|ed|ion|ing)\b", re.I),
    "renamed": re.compile(r"\brenam(?:es?|ed|ing)\b", re.I),
    "default_changed": re.compile(r"\bdefaults?\b", re.I),
    "fixed": re.compile(r"\bfix(?:es|ed)?\b", re.I),
}
assert set(CLASS_WORDS) == set(get_args(ChangeClass))


class QuotedSymbol(Strict):
    value: Symbol
    quote: Quote


class QuotedParameter(Strict):
    value: Parameter
    quote: Quote


class QuotedText(Strict):
    """A behaviour in the words of the note, for example a default value or a part of a sentence."""

    value: Text
    quote: Quote


class QuotedVersion(Strict):
    value: Release
    quote: Quote


class QuotedClass(Strict):
    value: ChangeClass
    quote: Quote


class Record(Strict):
    """One change. `version` is the version that the words connect with this change, not the release of the note."""

    symbol: QuotedSymbol | None
    parameter: QuotedParameter | None
    old_behaviour: QuotedText | None
    new_behaviour: QuotedText | None
    version: QuotedVersion | None
    change_class: QuotedClass | None

    @model_validator(mode="after")
    def says_something(self):
        if all(getattr(self, name) is None for name in FIELDS):
            raise ValueError("A record needs at least one field.")
        return self


FIELDS = tuple(Record.model_fields)


class Extraction(Strict):
    """Everything that was taken from one note. No record means that nothing could be taken without a guess."""

    extraction_version: Literal[1]
    entry_id: Slug
    records: tuple[Record, ...] = Field(max_length=60)

    @model_validator(mode="after")
    def once(self):
        keys = [(item.symbol and item.symbol.value, item.parameter and item.parameter.value) for item in self.records]
        if len(set(keys)) != len(keys):
            raise ValueError("A symbol with the same parameter is named once.")
        return self


def has_word(word: str, text: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])", text) is not None


def symbol_follows(value: str, quote: str, entry: ReleaseEntry) -> bool:
    """The quote names the object with its module, or the heading of the note gives the module."""
    path = value.removeprefix("sklearn.")
    if has_word(path, quote) and "." in path:
        return True
    inner = value.removeprefix(entry.module + ".")
    return entry.module.startswith("sklearn.") and inner != value and has_word(inner, quote)


FOLLOWS: dict[str, Callable[[str, str, ReleaseEntry], bool]] = {
    "symbol": symbol_follows,
    "parameter": lambda value, quote, _: has_word(value, quote),
    "old_behaviour": lambda value, quote, _: value in quote,
    "new_behaviour": lambda value, quote, _: value in quote,
    "version": lambda value, quote, _: re.search(rf"(?<![\d.]){re.escape(value)}(?!\.?\d)", quote) is not None,
    "change_class": lambda value, quote, _: CLASS_WORDS[value].search(quote) is not None,
}


def fault(name: str, value: Any, entry: ReleaseEntry) -> Literal["quote_not_in_text", "value_not_in_quote"] | None:
    """Why this field cannot be accepted. None means that the note proves it."""
    if value.quote not in entry.text_without_tag:
        return "quote_not_in_text"
    return None if FOLLOWS[name](value.value, value.quote, entry) else "value_not_in_quote"


class Checked(Strict):
    extraction: Extraction
    # Record number, field and reason for everything that was taken out.
    rejected: tuple[tuple[int, str, str], ...]


def check(extraction: Extraction, entry: ReleaseEntry) -> Checked:
    """Empty every field that the note does not prove. The other fields of the record stay."""
    if extraction.entry_id != entry.id:
        raise ValueError("The extraction belongs to another note.")
    rejected, records = [], {}
    for number, record in enumerate(extraction.records):
        fields = {name: getattr(record, name) for name in FIELDS}
        for name, value in fields.items():
            if value is not None and (reason := fault(name, value, entry)):
                rejected.append((number, name, reason))
                fields[name] = None
        if any(fields.values()):
            kept = Record(**fields)
            # Two records can become the same one when the field that told them apart is gone.
            records.setdefault((kept.symbol and kept.symbol.value, kept.parameter and kept.parameter.value), kept)
    return Checked(extraction=Extraction(extraction_version=EXTRACTION_VERSION, entry_id=entry.id,
                                         records=tuple(records.values())), rejected=tuple(rejected))
