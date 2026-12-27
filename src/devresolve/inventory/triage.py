"""Contract for one triage decision, and the checks that tie it to the two inventories."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError, model_validator

from devresolve.catalog.schema import Evidence, Literals, Parameter, Strict, Text, refuse_local_paths

from .environment import InventoryError

STATUSES = ("breaks", "changes_results", "warns", "adds", "no_effect", "untriaged")
EXPLAINED = frozenset({"breaks", "changes_results", "warns"})
PENDING = "Not yet compared with the documentation of both versions."
MODULE_SECTION = "Public names"


class CallCondition(Strict):
    """One fact about a call of the prior version that the decision is about.

    present: the parameter is given in any way. keyword and positional: only in that way.
    """

    parameter: Parameter
    state: Literal["absent", "present", "keyword", "positional", "equals"]
    value: Literals = None

    @model_validator(mode="after")
    def typed_value(self):
        if ("value" in self.model_fields_set) != (self.state == "equals"):
            raise ValueError("Only an equals condition carries a value.")
        return self


Conditions = Annotated[tuple[CallCondition, ...], Field(max_length=6)]


class Triage(Strict):
    status: Literal["breaks", "changes_results", "warns", "adds", "no_effect", "untriaged"]
    reason: Text
    # All conditions must hold. An empty list means every use of the name.
    conditions: Conditions = ()
    # Further complete sets, for effects that one set cannot describe: the call matches when any set holds.
    alternatives: tuple[Annotated[Conditions, Field(min_length=1)], ...] = Field(default=(), max_length=8)
    evidence: tuple[Evidence, ...] = Field(default=(), max_length=8)
    old_behaviour: Text | None = None
    new_behaviour: Text | None = None
    action: Text | None = None
    replacement: str | None = Field(default=None, min_length=1, max_length=240)

    @model_validator(mode="after")
    def complete(self):
        if self.status in EXPLAINED and not (self.evidence and self.old_behaviour and self.new_behaviour):
            raise ValueError("This status needs evidence and both behaviours.")
        if self.alternatives and not self.conditions:
            raise ValueError("Alternatives need conditions, because no conditions already mean every use.")
        texts = (self.reason, self.old_behaviour, self.new_behaviour, self.action, *(e.summary for e in self.evidence))
        if any(text is not None and not text.strip() for text in texts):
            raise ValueError("A text must not be blank.")
        refuse_local_paths(self.model_dump(mode="json"))
        return self


def untriaged(reason: str = PENDING) -> dict[str, Any]:
    return export(Triage(status="untriaged", reason=reason))


def export(triage: Triage) -> dict[str, Any]:
    result = triage.model_dump(mode="json")
    for stated in (result["conditions"], *result["alternatives"]):
        for condition in stated:
            if condition["state"] != "equals":
                del condition["value"]
    if not result["alternatives"]:
        del result["alternatives"]
    return result


def validated(key: str, value: Any) -> Triage:
    try:
        return value if isinstance(value, Triage) else Triage.model_validate(value)
    except ValidationError as error:
        first = error.errors(include_input=False, include_url=False)[0]
        place = ".".join(map(str, first["loc"])) or "content"
        raise InventoryError(f"The triage of {key} is invalid at {place}: {first['msg']}") from None


def find(inventory: dict[str, Any], path: str) -> dict[str, Any] | None:
    names = inventory["names"]
    return names.get(path) or next((entry for entry in names.values() if path in entry["aliases"]), None)


def is_found(evidence: Evidence, inventory: dict[str, Any]) -> bool:
    """Check that the cited place exists in the installed version. The summary is reviewed by a person."""
    if evidence.source == "signature" and evidence.section == MODULE_SECTION:
        return evidence.object in inventory["modules"]
    entry = find(inventory, evidence.object)
    if entry is None:
        return False
    if evidence.source == "docstring":
        return evidence.section in entry["sections"]
    if evidence.source == "signature":
        return {"Signature": entry["parameters"] is not None, "Deprecation": entry["deprecated"]}.get(
            evidence.section, False)
    return False  # The installed packages carry no changelog.


def decide(candidates: list[dict[str, Any]], decisions: dict[str, Any],
           inventories: dict[str, dict[str, Any]], target: str) -> list[dict[str, Any]]:
    """Attach every decision to its candidate and refuse one that the inventories contradict."""
    known = {item["id"]: item for item in candidates}
    unknown = sorted(set(decisions) - set(known))
    if unknown:
        raise InventoryError(f"There is no candidate {unknown[0]} to triage.")
    result = []
    for item in candidates:
        key = item["id"]
        if key not in decisions:
            result.append({**item, "triage": untriaged()})
            continue
        triage = validated(key, decisions[key])
        for evidence in triage.evidence:
            if evidence.version not in inventories or not is_found(evidence, inventories[evidence.version]):
                raise InventoryError(f"The triage of {key} cites {evidence.object}, {evidence.section}, "
                                     f"which is not in {evidence.version}.")
        entries = [entry for inventory in inventories.values() if (entry := find(inventory, item["symbol"]))]
        parameters = {parameter["name"] for entry in entries for parameter in entry["parameters"] or ()}
        stated = {condition.parameter for one in (triage.conditions, *triage.alternatives) for condition in one}
        if not stated <= parameters:
            raise InventoryError(f"The triage of {key} has a condition on an unknown parameter.")
        if triage.replacement is not None:
            new = find(inventories[target], item["symbol"])
            here = {parameter["name"] for parameter in (new or {}).get("parameters") or ()}
            if not (triage.replacement in known or triage.replacement in here
                    or find(inventories[target], triage.replacement)):
                raise InventoryError(f"The triage of {key} names a replacement that {target} does not have.")
        result.append({**item, "triage": export(triage)})
    return result
