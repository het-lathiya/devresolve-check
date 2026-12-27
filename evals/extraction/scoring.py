"""Compare records with the differences between the inventories of 1.3.2 and 1.8.0.

The inventory was made from the installed packages, without the release notes. It is no label of a note: it shows the
first and the last state, not the steps between them, and it holds signatures only. So one part of a record can be
settled by it, and the rest is counted as not comparable, never as right or wrong.

The unit is a pair of a note and a difference that the note names. A note names a difference when the last part of the
symbol and the parameter stand in its text as whole words. For a difference without a parameter the text must also
hold a word of the expected class. This choice reads only the text, never the records that are scored.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, NamedTuple

from devresolve.contracts import ReleaseEntry
from devresolve.extraction.schema import CLASS_WORDS, FIELDS, Extraction, Record, has_word

BASE = (1, 3, 2)
Result = Literal["match", "mismatch", "missing", "not_comparable"]
EXPECTED = {"parameter_added": "added", "name_added": "added", "alias_added": "added", "parameter_removed": "removed",
            "name_removed": "removed", "alias_removed": "removed", "name_deprecated": "deprecated",
            "default_changed": "default_changed"}
# Fields that the inventory can settle for at least some differences. It knows no release of a change.
COMPARED = ("symbol", "parameter", "old_behaviour", "new_behaviour", "change_class")
MARKERS = ("deprecated", "warn")
UNKNOWN = object()


class Pair(NamedTuple):
    entry: ReleaseEntry
    candidate: Mapping[str, Any]
    fields: dict[str, Result]
    record: Literal["exact", "mismatch", "incomplete", "missing"]


def after_base(entry: ReleaseEntry) -> bool:
    return tuple(map(int, entry.release.split("."))) > BASE


def tail(symbol: str) -> str:
    """The last name, with its class for a method. The module is often left out in a note."""
    *_, owner, last = symbol.split(".")
    return f"{owner}.{last}" if owner[:1].isupper() else last


def paths(candidate: Mapping[str, Any]) -> tuple[str, ...]:
    return (candidate["symbol"], *candidate["aliases"])


def default(side: Mapping[str, Any] | None) -> Any:
    """A simple default value of the signature, or UNKNOWN."""
    value = (side or {}).get("default")
    if value is None or value["type"] not in ("str", "int", "float", "bool", "none"):
        return UNKNOWN
    if value["type"] == "none":
        return None
    # Infinity is stored as a text.
    return UNKNOWN if value["type"] == "float" and isinstance(value["value"], str) else value["value"]


def expected_class(candidate: Mapping[str, Any]) -> str | None:
    if candidate["change"] == "default_changed" and default(candidate["target"]) in MARKERS:
        # The signature marks a deprecated parameter. "warn" announces a change that has not happened yet.
        return "deprecated" if default(candidate["target"]) == "deprecated" else None
    return EXPECTED.get(candidate["change"])


def names(entry: ReleaseEntry, candidate: Mapping[str, Any]) -> bool:
    text = entry.text_without_tag
    if not any(has_word(tail(path), text) for path in paths(candidate)):
        return False
    if candidate["parameter"] is not None:
        return has_word(candidate["parameter"], text)
    expected = expected_class(candidate)
    return expected is not None and CLASS_WORDS[expected].search(text) is not None


def value(record: Record, name: str) -> Any:
    item = getattr(record, name)
    return None if item is None else item.value


def same_default(words: str, known: Any) -> bool:
    try:
        found = ast.literal_eval(words)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        # Notes also write a text value without its quotation marks.
        found = words
    if isinstance(found, bool) or isinstance(known, bool) or found is None or known is None:
        return found is known
    return found == known if isinstance(found, (int, float)) == isinstance(known, (int, float)) else False


def compare_class(record: Record | None, expected: str | None) -> Result:
    if expected is None:
        return "not_comparable"
    found = record and value(record, "change_class")
    if found is None:
        return "missing"
    if found == expected:
        return "match"
    # A name is deprecated before it is removed, a rename shows as one removed and one added name, and a repair leaves
    # no trace in a signature. The two end states cannot tell whether such a class is right.
    return "not_comparable" if found in ("renamed", "fixed") or (found, expected) == ("deprecated", "removed") else "mismatch"


def compare_default(record: Record | None, name: str, candidate: Mapping[str, Any]) -> Result:
    known = default(candidate["prior" if name == "old_behaviour" else "target"])
    if candidate["change"] != "default_changed" or known is UNKNOWN or known in MARKERS:
        return "not_comparable"
    if record is not None and value(record, "change_class") not in (None, "default_changed"):
        return "not_comparable"
    words = record and value(record, name)
    if words is None:
        return "missing"
    return "match" if same_default(words, known) else "mismatch"


def compare_key(records: Sequence[Record], candidate: Mapping[str, Any], name: str, others: set[tuple[str, str | None]]) -> Result:
    """Judge the symbol among records with the right parameter, and the parameter among those with the right symbol."""
    parameter, symbols = candidate["parameter"], set(paths(candidate))
    if name == "parameter" and parameter is None:
        return "not_comparable"
    given = [(value(item, "symbol"), value(item, "parameter")) for item in records]
    if any(symbol in symbols and found == parameter for symbol, found in given):
        return "match"
    if name == "symbol":
        rivals = [(symbol, found) for symbol, found in given if parameter is not None and found == parameter and symbol]
    else:
        rivals = [(symbol, found) for symbol, found in given if symbol in symbols and found]
    # A record about another difference of the same note is not a wrong answer for this one.
    return "mismatch" if any(item not in others for item in rivals) else "missing"


def compare(entry: ReleaseEntry, extraction: Extraction, candidates: Iterable[Mapping[str, Any]]) -> list[Pair]:
    named = [item for item in candidates if names(entry, item)]
    others = {(path, item["parameter"]) for item in named for path in paths(item)}
    result = []
    for candidate in named:
        record = next((item for item in extraction.records if value(item, "symbol") in paths(candidate)
                       and value(item, "parameter") == candidate["parameter"]), None)
        fields: dict[str, Result] = {name: compare_key(extraction.records, candidate, name, others)
                                     for name in ("symbol", "parameter")}
        for name in ("old_behaviour", "new_behaviour"):
            fields[name] = compare_default(record, name, candidate)
        fields["change_class"] = compare_class(record, expected_class(candidate))
        found = set(fields.values())
        whole = ("missing" if record is None else "mismatch" if "mismatch" in found else
                 "incomplete" if "missing" in found else "exact")
        result.append(Pair(entry, candidate, fields, whole))
    return result


def share(pairs: Sequence[Pair], name: str, kind: Literal["precision", "coverage"]) -> tuple[int, int]:
    """Precision: right values of the compared ones. Coverage: right values of all that the inventory settles."""
    states = [pair.fields[name] for pair in pairs]
    right = states.count("match")
    return right, right + states.count("mismatch") + (states.count("missing") if kind == "coverage" else 0)


def record_share(pairs: Sequence[Pair], kind: Literal["precision", "coverage"]) -> tuple[int, int]:
    states = [pair.record for pair in pairs]
    return states.count("exact"), len(states) - (states.count("missing") if kind == "precision" else 0)


def summary(entries: Sequence[ReleaseEntry], extractions: Sequence[Extraction],
            candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    newer = [(entry, extraction) for entry, extraction in zip(entries, extractions, strict=True) if after_base(entry)]
    pairs = [pair for entry, extraction in newer for pair in compare(entry, extraction, candidates)]
    records = [record for extraction in extractions for record in extraction.records]
    known = {(path, item["parameter"]) for item in candidates for path in paths(item)}
    return {
        "notes": len(entries), "notes_with_a_record": sum(bool(item.records) for item in extractions),
        "records": len(records), "filled": {name: sum(getattr(item, name) is not None for item in records) for name in FIELDS},
        "notes_after_base": len(newer), "notes_with_a_pair": len({pair.entry.id for pair in pairs}), "pairs": pairs,
        "records_after_base": sum(len(extraction.records) for _, extraction in newer),
        "records_without_counterpart": sum((value(record, "symbol"), value(record, "parameter")) not in known
                                           for _, extraction in newer for record in extraction.records),
    }
