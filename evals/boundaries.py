"""Development-only input projection and independent-partition screening."""

from dataclasses import dataclass
from hashlib import sha256
import json
import re
import unicodedata

from devresolve_server.investigation_schemas import InvestigationInput


def digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False).encode("utf-8")).hexdigest()


def runtime_input(case: dict) -> InvestigationInput:
    """Project only the public request contract, even if metadata is nested."""
    fields = case["input"]
    return InvestigationInput(**{key: fields[key] for key in ("report", "target", "prior") if key in fields})


@dataclass(frozen=True)
class Reservation:
    input: dict
    family: str
    partition: str
    provenance: str
    reviewer: str | None = None
    duplicate_group: str | None = None


def tokens(report: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFKC", report).casefold())


def overlap(candidate: Reservation, exposed: list[Reservation]) -> set[str]:
    """Return flags for adjudication, never certify independence automatically."""
    flags = set()
    left = tokens(candidate.input["report"])
    for other in exposed:
        right = tokens(other.input["report"])
        exact = candidate.input == other.input
        union = set(left) | set(right)
        near = left == right or (len(union) >= 5 and len(set(left) & set(right)) / len(union) >= .85)
        if exact:
            flags.add("exact_duplicate")
        if near:
            flags.add("normalized_overlap")
        if candidate.family == other.family:
            flags.add("family_overlap")
        if candidate.duplicate_group and candidate.duplicate_group == other.duplicate_group:
            flags.add("duplicate_group_overlap")
        if other.partition == "starter" and (exact or near):
            flags.add("starter_overlap")
    return flags


def reservation_flags(candidate: Reservation, exposed: list[Reservation]) -> set[str]:
    flags = overlap(candidate, exposed)
    if candidate.partition not in {"migration_holdout", "scanner_holdout"}:
        flags.add("development_partition")
    if not candidate.provenance or not candidate.reviewer:
        flags.add("unjudged")
    return flags
