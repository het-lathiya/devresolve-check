"""Read-only access to the public catalog: checked queries, stable pages and single entries."""

from pathlib import Path
import re
from typing import Annotated, Literal

from fastapi import Query, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BeforeValidator, Field

from .investigation_schemas import StrictModel
from .public_catalog import PublicCatalog, PublicEntry, PublicRun, RunId, Slug, read_public_catalog


PAGE_LIMIT = 50
STATUSES = {"verified": "verified", "documented_only": "documented only"}


def whole_number(value: object) -> object:
    """A query holds text. Take plain digits only, so that "1.0", "+1" and " 1" stay invalid."""
    return int(value) if isinstance(value, str) and re.fullmatch(r"[0-9]{1,6}", value) else value


class CatalogQuery(StrictModel):
    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]+$", max_length=160, description=(
        "Part of a symbol, alias, parameter or entry id. Upper and lower case are equal."))] | None = None
    family: Annotated[Slug, Field(description="Exact family name.")] | None = None
    status: Annotated[Literal["verified", "documented_only"], Field(description=(
        "verified: saved runs of both versions support the entry. documented_only: only documentation does."))] | None = None
    page: Annotated[int, Field(ge=1, le=10000), BeforeValidator(whole_number)] = 1
    page_size: Annotated[int, Field(ge=1, le=PAGE_LIMIT), BeforeValidator(whole_number)] = PAGE_LIMIT


class CatalogOrigin(StrictModel):
    """The two compared versions, and the digest of the full catalog behind this answer."""

    prior: Literal["1.3.2"]
    target: Literal["1.8.0"]
    catalog_digest: str


class CatalogPage(CatalogOrigin):
    # All entries that match the filters, on every page.
    total: int
    page: int
    page_size: int
    entries: tuple[PublicEntry, ...]


class CatalogEntry(CatalogOrigin):
    entry: PublicEntry
    # The runs in entry.run_ids, by id.
    runs: dict[RunId, PublicRun]


def catalog_query(request: Request, query: Annotated[CatalogQuery, Query()]) -> CatalogQuery:
    """Refuse a repeated parameter, because only one of its values would count."""
    names = [name for name, _ in request.query_params.multi_items()]
    if len(names) != len(set(names)):
        raise RequestValidationError([])
    return query


def no_query(request: Request) -> None:
    if request.query_params:
        raise RequestValidationError([])


class CatalogReader:
    def __init__(self, catalog: PublicCatalog):
        self.catalog = catalog
        self.origin = {"prior": catalog.prior, "target": catalog.target, "catalog_digest": catalog.catalog_digest}
        self.by_id = {entry.id: entry for entry in catalog.entries}
        # A line break cannot be part of a query, so a match never spans two names.
        self.names = {entry.id: "\n".join((entry.id, entry.symbol, *entry.aliases, entry.parameter or "")).lower()
                      for entry in catalog.entries}

    def page(self, query: CatalogQuery) -> CatalogPage:
        """The file is sorted by unique id, so the order is the same for every request."""
        name = query.name.lower() if query.name else ""
        found = [entry for entry in self.catalog.entries
                 if name in self.names[entry.id]
                 and (query.family is None or entry.family == query.family)
                 and (query.status is None or entry.status == STATUSES[query.status])]
        start = (query.page - 1) * query.page_size
        return CatalogPage(**self.origin, total=len(found), page=query.page, page_size=query.page_size,
                           entries=tuple(found[start:start + query.page_size]))

    def entry(self, entry_id: str) -> CatalogEntry | None:
        entry = self.by_id.get(entry_id)
        if entry is None:
            return None
        return CatalogEntry(**self.origin, entry=entry, runs={run: self.catalog.runs[run] for run in entry.run_ids})


def open_catalog(path: Path) -> CatalogReader | None:
    """None when the file is missing or damaged. Only the catalog endpoints depend on it."""
    try:
        return CatalogReader(read_public_catalog(path))
    except (OSError, ValueError, RecursionError):  # Deeply nested JSON exceeds the recursion limit.
        return None
