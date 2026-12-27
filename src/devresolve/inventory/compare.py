"""Compare two inventories and describe every difference as a candidate change.

Only names, signatures and defaults are compared. A parameter or a value that 1.8.0 deprecates
while its default stays the same, such as n_jobs of LogisticRegression, gives no candidate.
"""

from __future__ import annotations

from collections import Counter
import json
from typing import Any

from .environment import PRIOR, TARGET, validate
from .triage import STATUSES, decide, untriaged

SCHEMA_VERSION = 2
CHANGES = ("name_removed", "name_added", "alias_removed", "alias_added", "name_deprecated", "parameter_removed",
           "parameter_added", "default_changed", "kind_changed", "position_changed")


def paths_of(inventory: dict[str, Any]) -> dict[str, str]:
    """Map every public path to the symbol of the object that it names."""
    return {path: symbol for symbol, entry in inventory["names"].items() for path in (symbol, *entry["aliases"])}


def owner(path: str) -> str:
    return path.rpartition(".")[0]


def area(symbol: str) -> str:
    """Developer utilities are counted apart from the estimators, metrics and data tools."""
    return "utilities" if symbol.split(".")[1] == "utils" else "core"


def candidate(change: str, symbol: str, entry: dict[str, Any], prior: Any, target: Any,
              parameter: str | None = None, aliases: list[str] | None = None,
              listed: bool | None = None) -> dict[str, Any]:
    return {
        "id": ":".join(filter(None, (change, symbol, parameter))),
        "change": change, "area": area(symbol), "symbol": symbol,
        "aliases": sorted(entry.get("aliases", []) if aliases is None else aliases),
        "listed": entry["listed"] if listed is None else listed,
        "name_kind": entry["kind"], "parameter": parameter, "prior": prior, "target": target,
        "triage": untriaged(),
    }


def name_facts(entry: dict[str, Any]) -> dict[str, Any]:
    return {"kind": entry["kind"], "deprecated": entry["deprecated"]}


def parameter_facts(item: dict[str, Any]) -> dict[str, Any]:
    return {key: item[key] for key in ("kind", "position", "required", "default")}


def compare_signatures(symbol: str, prior: dict[str, Any], target: dict[str, Any]) -> list[dict[str, Any]]:
    before = {item["name"]: parameter_facts(item) for item in prior["parameters"]}
    after = {item["name"]: parameter_facts(item) for item in target["parameters"]}
    # True when either version lists the name in __all__.
    listed = prior["listed"] or target.get("listed", False)
    found = []

    def add(change: str, name: str):
        found.append(candidate(change, symbol, prior, before.get(name), after.get(name), name, listed=listed))

    for name in sorted(before.keys() | after.keys()):
        old, new = before.get(name), after.get(name)
        if new is None:
            add("parameter_removed", name)
        elif old is None:
            add("parameter_added", name)
        else:
            if (old["required"], old["default"]) != (new["required"], new["default"]):
                add("default_changed", name)
            if old["kind"] != new["kind"]:
                add("kind_changed", name)
            elif old["position"] != new["position"]:
                add("position_changed", name)
    return found


def missing_paths(names: dict[str, str], other: dict[str, str], importable: dict[str, Any]) -> list[str]:
    """Public paths of one version that the other cannot import. A missing class covers its functions."""
    lost = {path for path in names if path not in other and path not in importable}
    return sorted(path for path in lost if owner(path) not in lost and owner(path) not in importable)


def differences(prior: dict[str, Any], target: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    before, after = paths_of(prior), paths_of(target)
    found, skipped = [], []
    for change, inventory, paths, others, importable in (
        ("removed", prior, before, after, target["importable"]), ("added", target, after, before, prior["importable"]),
    ):
        lost = missing_paths(paths, others, importable)
        for symbol in sorted({paths[path] for path in lost}):
            entry = inventory["names"][symbol]
            every = [symbol, *entry["aliases"]]
            facts = name_facts(entry)
            sides = (facts, None) if change == "removed" else (None, facts)
            if all(path in lost for path in every):
                found.append(candidate(f"name_{change}", symbol, entry, *sides))
                continue
            # The object can still be reached under another public path.
            kept = [path for path in every if path not in lost]
            found += [candidate(f"alias_{change}", path, entry, *sides, aliases=kept) for path in every if path in lost]

    for symbol, entry in sorted(prior["names"].items()):
        path = next((path for path in (symbol, *entry["aliases"]) if path in after or path in target["importable"]), None)
        if path is None:
            if owner(symbol) in target["importable"]:
                skipped.append({"symbol": symbol, "reason": "class_only_importable_in_target"})
            continue
        other = target["names"][after[path]] if path in after else target["importable"][path]
        if other["deprecated"] and not entry["deprecated"]:
            found.append(candidate("name_deprecated", path, entry, name_facts(entry), name_facts(other),
                                   listed=entry["listed"] or other.get("listed", False)))
        if entry["parameters"] is not None and other["parameters"] is not None:
            found += compare_signatures(path, entry, other)
        elif entry["kind"] != "value" or other["kind"] != "value":
            sides = [version for version, item in ((PRIOR, entry), (TARGET, other)) if item["parameters"] is None]
            skipped.append({"symbol": path, "reason": f"no_signature_in_{'_and_'.join(sides)}"})
    return found, skipped


def listing_changes(prior: dict[str, Any], target: dict[str, Any]) -> dict[str, list[str]]:
    """Paths that both versions can import, but that only one of them presents as public."""
    before, after = paths_of(prior), paths_of(target)
    return {"only_prior": sorted(path for path in before if path not in after and path in target["importable"]),
            "only_target": sorted(path for path in after if path not in before and path in prior["importable"])}


def counts(candidates: list[dict[str, Any]]) -> dict[str, int]:
    return {"candidates": len(candidates), "names": len({item["symbol"] for item in candidates})}


def summarise(candidates: list[dict[str, Any]], prior: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    changes = Counter(item["change"] for item in candidates)
    triage = Counter(item["triage"]["status"] for item in candidates)
    return {
        **counts(candidates),
        "by_change": {change: changes[change] for change in CHANGES},
        "by_area": {name: counts([item for item in candidates if item["area"] == name])
                    for name in ("core", "utilities")},
        "by_triage": {status: triage[status] for status in STATUSES},
        "public_names": {"prior": len(prior["names"]), "target": len(target["names"])},
    }


def build(prior: dict[str, Any], target: dict[str, Any], decisions: dict[str, Any] | None = None,
          versions: tuple[str, str] = (PRIOR, TARGET)) -> dict[str, Any]:
    validate(prior, versions[0])
    validate(target, versions[1])
    candidates, skipped = differences(prior, target)
    candidates.sort(key=lambda item: (item["symbol"], CHANGES.index(item["change"]), item["parameter"] or ""))
    candidates = decide(candidates, decisions or {},
                        dict(zip(versions, (prior, target))), versions[1])
    return {
        "schema_version": SCHEMA_VERSION, "prior": versions[0], "target": versions[1],
        "summary": summarise(candidates, prior, target),
        "modules": {"added": sorted(set(target["modules"]) - set(prior["modules"])),
                    "removed": sorted(set(prior["modules"]) - set(target["modules"]))},
        "listing_changes": listing_changes(prior, target),
        "not_compared": sorted(skipped, key=lambda item: item["symbol"]),
        "import_errors": {"prior": prior["errors"], "target": target["errors"]},
        "candidates": candidates,
    }


def render(document: dict[str, Any]) -> bytes:
    return (json.dumps(document, indent=1, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
