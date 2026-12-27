"""Merge verified entries with the triaged candidates. No text or verdict is invented here.

A verified entry comes from saved runs and always wins over the triage of the same symbol and
parameter. Every other entry is derived from candidates.json and is never marked as tested.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

from .loader import SOURCE, CatalogError, load_catalog, read_json
from .schema import CATALOG_VERSION, PRIOR, TARGET, Catalog, Entry

# An added parameter only gets an entry when calls that cannot know it are affected.
KINDS = {"name_removed": "removed", "name_deprecated": "deprecated", "name_added": "added",
         "alias_added": "added", "alias_removed": "removed", "parameter_removed": "removed",
         "parameter_added": "behaviour", "default_changed": "default_changed", "kind_changed": "behaviour",
         "position_changed": "behaviour"}
# Used only when a candidate could not be triaged. The change itself says which calls it can reach.
REACH = {"parameter_removed": "present", "default_changed": "absent", "parameter_added": "absent",
         "kind_changed": "positional", "position_changed": "positional"}

# *args and **kwargs take arguments of any name, so their own name never appears in a call.
COLLECTORS = {"var_positional", "var_keyword"}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", text).lower()).strip("-")


def family(candidate: dict[str, Any]) -> str:
    return slug(" ".join([candidate["symbol"].removeprefix("sklearn."), candidate["parameter"] or ""]))


def variants(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """One candidate for each alternative set of conditions. The conditions of an entry must all hold."""
    triage = candidate["triage"]
    sets = [triage["conditions"], *triage.get("alternatives", ())]
    return [{**candidate, "id": candidate["id"] + (f"-{number}" if number > 1 else ""),
             "triage": {**triage, "conditions": stated}} for number, stated in enumerate(sets, 1)]


def conditions(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    stated = candidate["triage"]["conditions"]
    if not stated and candidate["triage"]["status"] == "untriaged" and candidate["parameter"]:
        return [{"parameter": candidate["parameter"], "state": REACH[candidate["change"]]}]
    return [{**item, "state": "present"} if item["state"] == "keyword" else item for item in stated]


def position(candidate: dict[str, Any]) -> int | None:
    """None when only a keyword is affected, because a new name took over the same position."""
    if candidate["parameter"] is None or any(item["state"] == "keyword" for item in candidate["triage"]["conditions"]):
        return None
    return (candidate["prior"] or {}).get("position")


def derive(candidate: dict[str, Any]) -> Entry | None:
    """Return None when no existing call is affected, or when no condition can name the affected calls."""
    triage = candidate["triage"]
    if triage["status"] in ("adds", "no_effect") or (candidate["prior"] or {}).get("kind") in COLLECTORS:
        return None
    pending = triage["status"] == "untriaged"
    kind = KINDS[candidate["change"]]
    if kind == "removed" and triage["replacement"]:
        kind = "renamed"
    return Entry.model_validate_json(json.dumps({
        "id": slug(candidate["id"]), "family": family(candidate), "symbol": candidate["symbol"],
        "aliases": candidate["aliases"], "parameter": candidate["parameter"],
        "position": position(candidate),
        "kind": kind, "prior": PRIOR, "target": TARGET, "conditions": conditions(candidate),
        "old_behaviour": triage["old_behaviour"] or "Not established.",
        "new_behaviour": triage["new_behaviour"] or "Not established.",
        "action": triage["action"], "verdict": "not_tested", "evidence": triage["evidence"], "run_ids": [],
        "status": "untriaged" if pending else "documented_only", "reason": triage["reason"]}))


def covers(entry: Entry, candidate: dict[str, Any]) -> bool:
    """A verified entry replaces the triage of the same calls only.

    A parameter can have two changes, one for calls that pass it and one for calls that do not.
    """
    if (entry.parameter != candidate["parameter"]
            or {entry.symbol, *entry.aliases}.isdisjoint({candidate["symbol"], *candidate["aliases"]})):
        return False
    tested = next((item.state for item in entry.conditions if item.parameter == entry.parameter), None)
    listed = next((item["state"] for item in conditions(candidate) if item["parameter"] == entry.parameter), None)
    return tested == listed or (tested, listed) == ("present", "equals")


def merge(verified: list[Entry], candidates: list[dict[str, Any]]) -> Catalog:
    derived = [entry for listed in candidates for candidate in variants(listed)
               if not any(covers(item, candidate) for item in verified) if (entry := derive(candidate))]
    entries = sorted([*verified, *derived], key=lambda entry: entry.id)
    return Catalog.model_validate({"catalog_version": CATALOG_VERSION, "prior": PRIOR, "target": TARGET,
                                   "entries": tuple(entries)})


def expected(directory: Path = SOURCE) -> Catalog:
    current = load_catalog(directory)
    listed = read_json(directory / "candidates.json")
    if (listed["prior"], listed["target"]) != (PRIOR, TARGET):
        raise CatalogError("The candidates describe another upgrade.")
    return merge([entry for entry in current.entries if entry.status == "verified"], listed["candidates"])


def render(catalog: Catalog) -> bytes:
    text = json.dumps(catalog.model_dump(mode="json", exclude_unset=True), indent=2, sort_keys=True, ensure_ascii=True,
                      allow_nan=False)
    return (text + "\n").encode("ascii")


def summary(catalog: Catalog) -> dict[str, Any]:
    entries = catalog.entries
    return {"entries": len(entries), "families": len({entry.family for entry in entries}),
            "by_status": dict(sorted(Counter(entry.status for entry in entries).items())),
            "by_verdict": dict(sorted(Counter(entry.verdict for entry in entries).items())),
            "by_kind": dict(sorted(Counter(entry.kind for entry in entries).items()))}
