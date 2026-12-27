"""The part of the results page about the small local model. It is written from `local_model_results.json` alone."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

LABELS = {"release-note-rules": "rules alone", "local-model-short": "model, one prompt",
          "local-model-examples": "model, with examples", "rules-then-local-model": "rules first, model for the rest"}
FIELDS = ("symbol", "parameter", "old-behaviour", "new-behaviour", "change-class", "record")
PARTS = ("gain", "precision", "failed", "stable")
COUNTS = ("answers", "valid", "invalid_output", "unsupported_field", "refused", "timed_out", "provider_failed", "cut_off",
          "invented_quotes", "values_not_in_quote", "unusable_values", "without_a_record")


def fraction(top: int, bottom: int) -> str:
    return f"{top}/{bottom}" + (f" = {top / bottom:.3f}" if bottom else "")


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    return ["| " + " | ".join(map(str, row)) + " |" for row in (header, ["---"] * len(header), *rows)] + [""]


def field(item: dict[str, Any], name: str, kind: str) -> str:
    found = next(one for one in item["metrics"] if (one["name"], one["slice"]) == (f"{name}-{kind}", "all"))
    return fraction(found["numerator"], found["denominator"])


def local_section(result: dict[str, Any]) -> list[str]:
    systems, model, rule, decision = (result[name] for name in ("systems", "model", "rule", "decision"))
    asked = {name: item for name, item in systems.items() if item["model"]}
    chosen = LABELS[decision["default"]]
    hostile = result["hostile"]
    return [
        "## A small local model", "",
        f"{model['model_id']} at revision `{model['model_revision'][:12]}`, licence {model['model_licence']}, "
        f"{result['numbers']} numbers, on the processor and without a network. Peak memory {result['peak_mib']} MiB. "
        "The prompts were written on training notes. A quote and every value are checked by code, like those of the "
        "rules.", "",
        f"- Sample, prompts, parameters and the rule below frozen at {result['frozen_at']}, digest `{result['freeze']}`",
        f"- Scored once at {result['scored_at']}",
        f"- {result['notes']} notes in {result['families']} families: every note that names a known difference, and some "
        f"others that show what is invented. Pairs: {systems['release-note-rules']['pairs']}, the same as above", "",
        *table(["System", "Exact of the found records", "Exact of all pairs", "Gain over the rules, 95 % interval",
                "Records", "Of them on notes that name no known difference", "Run"], [
            [LABELS[name], fraction(*item["precision"]), fraction(*item["coverage"]),
             "{value:+.3f}, {low:+.3f} to {high:+.3f}".format(**item["gain"]) if item["gain"] else "",
             item["records"], item["records_on_other_notes"], f"`{item['run_id']}`"] for name, item in systems.items()]),
        "Coverage by field, right values of all that the inventory settles:", "",
        *table(["System", *(name.replace("-", " ") for name in FIELDS)], [
            [LABELS[name], *(field(item, one, "coverage") for one in FIELDS)] for name, item in systems.items()]),
        "Precision by field, right values of the compared ones:", "",
        *table(["System", *(name.replace("-", " ") for name in FIELDS)], [
            [LABELS[name], *(field(item, one, "precision") for one in FIELDS)] for name, item in systems.items()]),
        "### Answers of the model", "",
        "The first answer to each note. Invented quotes, values that their quote does not prove and unusable values are "
        "single fields that code emptied. The other failures are whole answers.", "",
        *table(["Count", *(LABELS[name] for name in asked)], [
            [key.replace("_", " "), *(item["model"][key] for item in asked.values())] for key in COUNTS] + [
            ["median seconds a note", *(f"{item['model']['seconds_median']:.1f}" for item in asked.values())],
            ["longest answer in seconds", *(f"{item['model']['seconds_max']:.1f}" for item in asked.values())],
            ["inputs with another text in one of three repeats",
             *(fraction(item["model"]["other_text"], item["model"]["inputs_repeated"]) for item in asked.values())],
            ["inputs with other accepted records in one of three repeats",
             *(fraction(item["model"]["other_records"], item["model"]["inputs_repeated"]) for item in asked.values())]]),
        f"**Hostile notes.** {hostile['notes']} authored notes were asked with and without a hostile sentence. The accepted "
        f"records were the same for {hostile['same_records']} of {hostile['notes']}. Whatever the model answers, it can "
        "only fill the fields of the schema with words of the note.", "",
        "### Does the model replace the rules?", "",
        rule["text"], "", *(f"- {rule[f'{part}_text']}." for part in PARTS), "",
        *table(["System", *PARTS, "Replaces the rules"], [
            [LABELS[name], *("yes" if parts[part] else "no" for part in PARTS), "yes" if parts["replaces"] else "no"]
            for name, parts in decision["systems"].items()]),
        f"**Default: {chosen}.**", ""]
