"""The open queries: their schema, their checks against the passages and their split by family."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Annotated, Iterable, Literal

from pydantic import Field, ValidationError, model_validator

from devresolve.catalog.schema import Slug, Strict, digest
from devresolve.contracts import Name

from .corpus import Passage, shared_relations

QUERIES = Path(__file__).resolve().parent / "queries.json"
HALVES = ("development", "check")
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Two queries that share more of their words than this are variants of one question.
VARIANT = 0.6


class QueryError(ValueError):
    """The queries are malformed or do not fit the passages."""


class Query(Strict):
    id: Slug
    family: Slug
    half: Literal["development", "check"]
    # The filter uses this field. The text never states a version.
    version: Literal["1.3.2", "1.8.0"]
    text: Annotated[str, Field(min_length=20, max_length=300)]
    api_named: bool
    # Every group is needed. Inside a group any one passage is enough, because all of them say the same.
    needed: Annotated[tuple[Annotated[tuple[Name, ...], Field(min_length=1, max_length=3)], ...],
                      Field(min_length=1, max_length=3)]

    @property
    def passages(self) -> tuple[str, ...]:
        return tuple(item for group in self.needed for item in group)

    @property
    def has_number(self) -> bool:
        return bool(re.search(r"(?<![A-Za-z_])\d", self.text))


class QueryFile(Strict):
    note: Annotated[str, Field(min_length=1, max_length=400)]
    queries: Annotated[tuple[Query, ...], Field(min_length=1, max_length=400)]

    @model_validator(mode="after")
    def consistent(self):
        if len({item.id for item in self.queries}) != len(self.queries):
            raise ValueError("A query id appears twice.")
        halves: dict[str, set[str]] = {}
        for item in self.queries:
            halves.setdefault(item.family, set()).add(item.half)
            if re.search(r"\b1\.\d+\.\d+\b", item.text):
                raise ValueError("The version belongs in its own field.")
        if any(len(found) > 1 for found in halves.values()):
            raise ValueError("A family is in both halves.")
        return self

    @property
    def digest(self) -> str:
        return digest(self.model_dump(mode="json"))

    def of(self, half: str) -> list[Query]:
        return [item for item in self.queries if item.half == half]


def load_queries(path: Path = QUERIES) -> QueryFile:
    try:
        return QueryFile.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        raise QueryError("The query file is missing or malformed.") from None


def names(passages: Iterable[Passage]) -> frozenset[str]:
    """Every public object and parameter in lower case. One letter is no name, because "a" is also a word."""
    found = set()
    for item in passages:
        if item.kind == "parameter":
            # A class function is a part of its own, so its class counts too.
            found.update(part for part in item.symbol.split(".")[1:] if part[:1].isupper())
            found.update((item.symbol.split(".")[-1], item.parameter))
    return frozenset(name.lower() for name in found if len(name) > 1)


def mentions_api(text: str, known: frozenset[str]) -> list[str]:
    """Names in the text, also when they are ordinary words such as "order". This is strict on purpose."""
    return sorted({word for word in WORD.findall(text) if word.lower() in known or "_" in word})


def slices(query: Query, relations: dict[tuple[str, str], str]) -> dict[str, str]:
    """The parts that a query belongs to. Any changed or added needed passage makes it changed."""
    found = {relations[tuple(item.split("/")[1:])] for group in query.needed for item in group[:1]}
    return {"half": query.half, "api": "named" if query.api_named else "not-named",
            "passage": "unchanged" if found == {"identical"} else "changed",
            "number": "yes" if query.has_number else "no"}


def check(content: QueryFile, passages: list[Passage]) -> None:
    """Every needed passage exists for the asked version, and a query without a name really has none."""
    known, by_id = names(passages), {item.id: item for item in passages}
    owners: dict[str, set[str]] = {}
    for query in content.queries:
        for item in query.passages:
            if item not in by_id or by_id[item].version != query.version:
                raise QueryError(f"{query.id} needs a passage that its version does not have.")
            owners.setdefault(by_id[item].symbol, set()).add(query.half)
        if query.api_named != bool(mentions_api(query.text, known)):
            raise QueryError(f"{query.id} is wrong about naming the API.")
    if any(len(halves) > 1 for halves in owners.values()):
        raise QueryError("Both halves need a passage of the same object.")
    bags = [(query.id, set(WORD.findall(query.text.lower()))) for query in content.queries]
    for index, (first, left) in enumerate(bags):
        for second, right in bags[index + 1:]:
            if len(left & right) > VARIANT * len(left | right):
                raise QueryError(f"{first} and {second} are variants of one question.")


def overview(content: QueryFile, passages: list[Passage]) -> dict[str, dict[str, int]]:
    relations = shared_relations(passages)
    rows = {}
    for half in HALVES:
        items = content.of(half)
        counted = Counter(f"{key}:{value}" for item in items for key, value in slices(item, relations).items()
                          if key != "half")
        rows[half] = {"queries": len(items), "families": len({item.family for item in items}),
                      **dict(sorted(counted.items()))}
    return rows
