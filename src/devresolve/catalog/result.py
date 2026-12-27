"""Contract between the checker, the command line and the scoring tool."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_serializer, model_validator

from .schema import Digest, Evidence, Kind, Parameter, RunId, Slug, Strict, Symbol, Text, Verdict

Reason = Literal[
    "dynamic_value",         # a relevant argument is not a known literal
    "dynamic_arguments",     # *args or **kwargs can hide a relevant argument
    "positional_argument",   # a positional value may be the relevant argument
    "unresolved_name",       # shadowed, conditional, star-imported or rebound name
    "indirect_reference",    # a relevant function is passed on or stored, not called
    "dynamic_lookup",        # getattr or a similar lookup
    "untriaged_change",      # the call meets a change that has no reviewed entry in the catalog
    "unresolved_change",     # the call meets a change whose runs gave no clear result
    "notebook_cell",         # a cell that is not plain Python
    "unreadable_file",       # broken, oversized, linked or otherwise refused
    "scan_limit",            # a bound was reached, so later code was not read
    "excluded_folder",       # a build, vendor or generated folder that holds Python code
    "no_source_file",        # nothing to read at the given path
    "older_version_only",    # the code runs on older versions only and not on the target version
]
Location = Annotated[str, Field(min_length=1, max_length=2000)]
Line = Annotated[int, Field(ge=1)]


class Finding(Strict):
    """A call that meets every condition of a catalog entry."""

    id: Annotated[str, Field(pattern=r"^[0-9a-f]{24}$")]
    entry_id: Slug
    family: Slug
    path: Location
    cell: Line | None
    line: Line
    column: Line
    symbol: Symbol
    parameter: Parameter | None
    kind: Kind
    verdict: Verdict
    condition: Text
    condition_met: Literal[True]
    old_behaviour: Text
    new_behaviour: Text
    action: Text | None
    basis: Literal["verified", "documented_only"]
    evidence: tuple[Evidence, ...]
    run_ids: tuple[RunId, ...]
    # The finding of the same call that already makes it fail, and what that means for this one.
    blocked_by: Annotated[str, Field(pattern=r"^[0-9a-f]{24}$")] | None = None
    note: Text | None = None

    @model_validator(mode="after")
    def supported(self):
        if (self.basis == "verified") != bool(self.run_ids):
            raise ValueError("Only a verified finding cites saved runs.")
        if (self.blocked_by is None) != (self.note is None):
            raise ValueError("A finding behind another one says so.")
        return self

    @model_serializer(mode="wrap")
    def without_unset_link(self, handler):
        """Most findings have no link. They keep the fields that older reports have."""
        return {name: value for name, value in handler(self).items()
                if value is not None or name not in ("blocked_by", "note")}


class NotAnalysed(Strict):
    """Something relevant that the checker saw but could not decide."""

    path: Location
    cell: Line | None
    line: Line | None
    column: Line | None
    reason: Reason
    symbol: Symbol | None
    detail: Text
    entry_ids: tuple[Slug, ...]


class Coverage(Strict):
    files_inspected: Annotated[int, Field(ge=0)]
    files_skipped: Annotated[int, Field(ge=0)]
    # Environments, caches and version control, which are not code of the project.
    folders_excluded: Annotated[int, Field(ge=0)] = 0
    notebooks_inspected: Annotated[int, Field(ge=0)]
    cells_inspected: Annotated[int, Field(ge=0)]
    calls_checked: Annotated[int, Field(ge=0)]
    calls_without_known_change: Annotated[int, Field(ge=0)]
    calls_outside_catalog: Annotated[int, Field(ge=0)]


class CheckResult(Strict):
    result_version: Literal[1]
    status: Literal["complete", "partial", "failed"]
    prior: Literal["1.3.2"]
    target: Literal["1.8.0"]
    catalog_digest: Digest
    findings: tuple[Finding, ...]
    not_analysed: tuple[NotAnalysed, ...]
    coverage: Coverage

    @model_validator(mode="after")
    def consistent(self):
        ids = [finding.id for finding in self.findings]
        if len(set(ids)) != len(ids):
            raise ValueError("Finding ids must be unique.")
        if not {finding.blocked_by for finding in self.findings} <= {None, *ids}:
            raise ValueError("A finding names another finding of this check.")
        if self.status == "partial" and not self.not_analysed:
            raise ValueError("A partial check must name what it did not analyse.")
        return self

    @property
    def exit_code(self) -> int:
        """0 nothing found, 1 at least one finding, 2 failed scan, 3 undecided items only."""
        if self.status == "failed":
            return 2
        return 1 if self.findings else 3 if self.not_analysed else 0
