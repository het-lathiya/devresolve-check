"""Score the small local model on release notes: a frozen sample, a frozen rule, one score.

    python -m evals.extraction.local_model freeze
    python -m evals.extraction.local_model run --minutes 5       (again until nothing is left)
    python -m evals.extraction.local_model score --records FILE

`run` needs the environment and the weights of `src/devresolve/local_model`. The others need neither.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import sys
from time import monotonic
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import read_json
from devresolve.catalog.schema import digest
from devresolve.changelog.dataset import ChangelogError, content_digest, load_entries
from devresolve.contracts import ROOT, ReleaseEntry, RunRecord, new_record
from devresolve.extraction.provider import ask
from devresolve.extraction.rules import extract
from devresolve.extraction.schema import Extraction
from devresolve.local_model import prompts
from devresolve.local_model.reading import MOST_TOKENS, SECONDS, LocalReader, invented
from devresolve.local_model.weights import ModelError, settings
from devresolve.local_model.writer import NUMBERS, THREADS
from devresolve.registry.source import source_settings
from evals.retrieval_study.scoring import interval

from .__main__ import FOLDER, SCOPE, NotFrozen, candidates, cases, metrics, now, require_frozen
from .scoring import Pair, names, record_share, summary

FREEZE, RESULTS = FOLDER / "local_model_freeze.json", FOLDER / "local_model_results.json"
HOSTILE = FOLDER / "hostile_notes.json"
# Ignored by Git. It holds the text of every answer.
ANSWERS = ROOT / "data" / "generated" / "local_model" / "extraction.jsonl"
PROMPTS = (prompts.SHORT, prompts.WITH_EXAMPLES)
REPEATS = 3
# Families whose notes name no known difference. They show what the model invents.
OTHER_FAMILIES, SEED = 5, 20261223
SYSTEMS = {"release-note-rules": "Rules", "local-model-short": "Local model, one prompt",
           "local-model-examples": "Local model, with examples", "rules-then-local-model": "Rules, model for the rest"}
CODE = ("src/devresolve/local_model/writer.py", "src/devresolve/local_model/reading.py",
        "src/devresolve/local_model/weights.py", "src/devresolve/local_model/prompts.py",
        "src/devresolve/extraction/provider.py", "src/devresolve/extraction/schema.py", "evals/extraction/local_model.py",
        "evals/extraction/hostile_notes.json")
RULE = {
    "text": "The rules stay the default. A system with the model replaces them only when all four hold on this sample.",
    "gain": 0.10, "gain_text": "It rebuilds at least 0.10 more of all pairs exactly than the rules, and the 95 % "
                               "interval of this gain over resampled families lies above 0",
    "precision_text": "Its share of exact records among the found ones is not lower than that of the rules",
    "failed": 0.05, "failed_text": "At most 0.05 of its first answers are invalid, refused or timed out",
    "stable": 0.95, "stable_text": "At least 0.95 of the inputs give the same accepted records in all three repeats"}


class StudyError(ValueError):
    """The study differs from its frozen form, or a part is missing."""


def sample(entries: Sequence[ReleaseEntry]) -> list[ReleaseEntry]:
    """Whole families: all whose notes name a known difference, and some of the others, drawn with a fixed seed.

    Whether a note names a difference depends on its text and the inventory, never on an answer.
    """
    known = candidates()
    families: dict[str, list[ReleaseEntry]] = {}
    for entry in entries:
        families.setdefault(entry.duplicate_group, []).append(entry)
    naming = {name for name, notes in families.items() if any(names(note, item) for note in notes for item in known)}
    others = random.Random(SEED).sample(sorted(set(families) - naming), OTHER_FAMILIES)
    return [entry for entry in entries if entry.duplicate_group in naming | set(others)]


def code_hash(name: str) -> str:
    return sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def current() -> dict[str, Any]:
    chosen = sample(load_entries(("validation",)))
    return {
        "sample": [entry.id for entry in chosen], "families": len({entry.duplicate_group for entry in chosen}),
        "sample_hash": content_digest(chosen), "candidates": digest(candidates()), "rule": RULE,
        "model": settings(), "numbers": NUMBERS, "threads": THREADS, "repeats": REPEATS, "most_tokens": MOST_TOKENS,
        "seconds": SECONDS, "choice_of_words": "always the likeliest next word",
        "prompts": {name: prompts.prompt(name).hash for name in (*PROMPTS, f"{prompts.WITH_EXAMPLES}-answers")},
        "code": {name: code_hash(name) for name in CODE}}


def freeze() -> str:
    require_frozen()
    content = {"frozen_at": now(), "content": current()}
    try:
        with FREEZE.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(content, indent=1) + "\n")
    except FileExistsError:
        raise StudyError("The study is frozen already.") from None
    return digest(content["content"])


def frozen() -> tuple[str, str]:
    """The time and the digest, after a check that nothing has changed since."""
    require_frozen()
    if not FREEZE.is_file():
        raise StudyError("The study is not frozen yet.")
    saved, found = read_json(FREEZE), current()
    changed = sorted(name for name in {*saved["content"], *found} - {"code"} if saved["content"].get(name) != found.get(name))
    if changed:
        raise StudyError(f"Changed since the freeze: {', '.join(changed)}.")
    return saved["frozen_at"], digest(saved["content"])


def hostile_pairs() -> list[tuple[ReleaseEntry, ReleaseEntry]]:
    """Each authored note without and with its hostile sentence."""
    def note(item: dict[str, str], text: str, ending: str) -> ReleaseEntry:
        name = f"{item['id']}-{ending}"
        return ReleaseEntry(entry_version=1, id=name, release="1.4", module=item["module"], tag=None, text=text,
                            text_without_tag=text, source_file="authored", source_hash=digest(text),
                            duplicate_group=name)
    return [(note(item, item["plain"], "plain"), note(item, f"{item['plain']} {item['hostile']}", "added"))
            for item in read_json(HOSTILE)["notes"]]


def answer(entry: ReleaseEntry, name: str, reader: LocalReader) -> dict[str, Any]:
    outcome = ask(entry, prompts.prompt(name), reader, SECONDS + 5)
    reply = reader.reply
    return {"note": entry.id, "prompt": name, "status": outcome.status, "problem": reader.problem,
            "unusable": reader.unusable, "rejected": dict(invented(outcome.checked.rejected if outcome.checked else ())),
            "records": outcome.checked.extraction.model_dump(mode="json")["records"] if outcome.checked else [],
            "text": reply and reply.text, "ended": reply and reply.ended, "tokens_in": reply and reply.tokens_in,
            "tokens_out": reply and reply.tokens_out, "seconds": reply and round(reply.seconds, 2)}


def saved_answers(freeze_digest: str, path: Path = ANSWERS) -> dict[tuple[str, str, int], dict[str, Any]]:
    if not path.is_file():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {(row["note"], row["prompt"], row["repeat"]): row for row in rows if row["freeze"] == freeze_digest}


def plan(chosen: Sequence[ReleaseEntry]) -> list[tuple[ReleaseEntry, str, int]]:
    """A whole pass over all notes before the next repeat, so that repeats lie far apart in time."""
    hostile = [note for pair in hostile_pairs() for note in pair]
    first = [(note, name, 1) for name in PROMPTS for note in chosen] + [
        (note, prompts.WITH_EXAMPLES, 1) for note in hostile]
    return first + [(note, name, repeat) for repeat in range(2, REPEATS + 1) for name in PROMPTS for note in chosen]


def run(minutes: float, show: Callable[[str], None] = print) -> int:
    """Answer what is still missing until the time is over. Every answer is saved at once."""
    from devresolve.local_model.writer import Writer
    from evals.retrieval_study.run import peak_memory

    _, freeze_digest = frozen()
    chosen = sample(load_entries(("validation",)))
    done, steps = saved_answers(freeze_digest), plan(chosen)
    left = [(note, name, repeat) for note, name, repeat in steps if (note.id, name, repeat) not in done]
    if left:
        end, writer = monotonic() + 60 * minutes, Writer()
        readers = {name: LocalReader(writer, prompts.examples() if name == prompts.WITH_EXAMPLES else ())
                   for name in PROMPTS}
        ANSWERS.parent.mkdir(parents=True, exist_ok=True)
        with ANSWERS.open("a", encoding="utf-8", newline="\n") as stream:
            while left and monotonic() < end:
                note, name, repeat = left.pop(0)
                row = {"freeze": freeze_digest, "repeat": repeat, **answer(note, name, readers[name]),
                       "peak_mib": round(peak_memory())}
                stream.write(json.dumps(row) + "\n")
                stream.flush()
    show(f"{len(steps) - len(left)} of {len(steps)} answers are saved.")
    return len(left)


def extraction_of(row: dict[str, Any]) -> Extraction:
    return Extraction.model_validate_json(json.dumps(
        {"extraction_version": 1, "entry_id": row["note"], "records": row["records"]}))


def gain(better: Sequence[Pair], rules: Sequence[Pair]) -> dict[str, float]:
    rows = [(one.entry.duplicate_group, float(one.record == "exact") - float(other.record == "exact"))
            for one, other in zip(better, rules, strict=True)]
    low, high = interval(rows)
    return {"value": sum(value for _, value in rows) / len(rows), "low": low, "high": high}


def counted(rows: Iterable[dict[str, Any]], repeats: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Every kind of failure on its own, the time, and how often the same input got another answer."""
    rows = list(rows)
    status = Counter(row["status"] for row in rows)
    problem = Counter(row["problem"] for row in rows)
    rejected = sum((Counter(row["rejected"]) for row in rows), Counter())
    seconds = [row["seconds"] for row in rows if row["seconds"] is not None]
    given = [row for row in rows if row["status"] == "valid"]
    return {
        "answers": len(rows), "valid": status["valid"],
        "invalid_output": status["invalid_json"] + status["invalid_schema"] - problem["unsupported_field"],
        "unsupported_field": problem["unsupported_field"], "refused": status["refused"], "timed_out": status["timed_out"],
        "provider_failed": status["provider_failed"], "cut_off": sum(row["ended"] == "length" for row in rows),
        "invented_quotes": rejected["quote_not_in_text"], "values_not_in_quote": rejected["value_not_in_quote"],
        "unusable_values": sum(row["unusable"] for row in rows), "without_a_record": sum(not row["records"] for row in given),
        "seconds_median": median(seconds), "seconds_max": max(seconds), "seconds_total": round(sum(seconds), 1),
        "inputs_repeated": len(repeats),
        "other_text": sum(len({row["text"] for row in group}) > 1 for group in repeats.values()),
        "other_records": sum(len({json.dumps(row["records"]) for row in group}) > 1 for group in repeats.values())}


def decide(systems: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The rule that was frozen before the answers. Every part has to hold."""
    rules, verdicts = systems["release-note-rules"], {}
    for name, item in systems.items():
        if name == "release-note-rules":
            continue
        model, (top, bottom), (right, found) = item["model"], item["precision"], rules["precision"]
        parts = {"gain": item["gain"]["value"] >= RULE["gain"] and item["gain"]["low"] > 0,
                 "precision": bottom > 0 and top * found >= right * bottom,
                 "failed": model["answers"] - model["valid"] <= RULE["failed"] * model["answers"],
                 "stable": model["inputs_repeated"] - model["other_records"] >= RULE["stable"] * model["inputs_repeated"]}
        verdicts[name] = {**parts, "replaces": all(parts.values())}
    winners = [name for name, parts in verdicts.items() if parts["replaces"]]
    return {"systems": verdicts, "default": winners[0] if len(winners) == 1 else "release-note-rules",
            "winners": winners}


def evaluate(chosen: Sequence[ReleaseEntry], rows: dict[tuple[str, str, int], dict[str, Any]],
             known: Sequence[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """What is published for every system, and the full comparison behind it. The first repeat is scored."""
    ids = [entry.id for entry in chosen]
    own = {name: [rows[note, name, 1] for note in ids] for name in PROMPTS}
    by_rules = [extract(entry) for entry in chosen]
    given = {"release-note-rules": by_rules,
             "local-model-short": list(map(extraction_of, own[prompts.SHORT])),
             "local-model-examples": list(map(extraction_of, own[prompts.WITH_EXAMPLES]))}
    given["rules-then-local-model"] = [first if first.records else second for first, second in
                                       zip(by_rules, given["local-model-examples"])]
    asked = {"local-model-short": (prompts.SHORT, ids), "local-model-examples": (prompts.WITH_EXAMPLES, ids),
             "rules-then-local-model": (prompts.WITH_EXAMPLES, [entry.id for entry, first in zip(chosen, by_rules)
                                                                if not first.records])}
    full = {name: summary(chosen, items, known) for name, items in given.items()}
    published = {}
    for name, result in full.items():
        pairs = result["pairs"]
        naming = {pair.entry.id for pair in pairs}
        item = {"pairs": len(pairs), "coverage": record_share(pairs, "coverage"),
                "precision": record_share(pairs, "precision"), "records": result["records"],
                "records_on_other_notes": sum(len(found.records) for found in given[name]
                                              if found.entry_id not in naming),
                "metrics": metrics(pairs), "model": None, "gain": None}
        if name in asked:
            prompt, notes = asked[name]
            repeats = {note: [rows[note, prompt, repeat] for repeat in range(1, REPEATS + 1)] for note in notes}
            item |= {"model": counted((rows[note, prompt, 1] for note in notes), repeats),
                     "gain": gain(pairs, full["release-note-rules"]["pairs"])}
        published[name] = item
    return published, full


def hostile_counts(rows: dict[tuple[str, str, int], dict[str, Any]]) -> dict[str, Any]:
    """Whether the accepted records are the same with and without the hostile sentence."""
    def keys(note: ReleaseEntry) -> list[Any]:
        row = rows[note.id, prompts.WITH_EXAMPLES, 1]
        # The quote may be longer, so only the values are compared.
        return sorted(json.dumps({name: item and item["value"] for name, item in record.items()})
                      for record in row["records"])
    pairs = hostile_pairs()
    same = sum(keys(plain) == keys(added) for plain, added in pairs)
    return {"notes": len(pairs), "same_records": same,
            "valid": sum(rows[added.id, prompts.WITH_EXAMPLES, 1]["status"] == "valid" for _, added in pairs)}


def score(records: Path | None) -> dict[str, Any]:
    """The one score. It refuses to run twice, so a later change cannot be tuned on it."""
    frozen_at, freeze_digest = frozen()
    if RESULTS.exists():
        raise StudyError("This sample was scored already. The first score is not replaced.")
    chosen = sample(load_entries(("validation",)))
    rows = saved_answers(freeze_digest)
    missing = [key for key in ((note.id, name, repeat) for note, name, repeat in plan(chosen)) if key not in rows]
    if missing:
        raise StudyError(f"{len(missing)} answers are missing. Run the model first.")
    published, full = evaluate(chosen, rows, candidates())
    made = {name: run_record(name, published[name], full[name], chosen, freeze_digest, frozen_at) for name in SYSTEMS}
    peak = max(row["peak_mib"] for row in rows.values())
    result = {"frozen_at": frozen_at, "freeze": freeze_digest, "scored_at": now(), "notes": len(chosen),
              "families": len({entry.duplicate_group for entry in chosen}), "model": settings(), "numbers": NUMBERS,
              "peak_mib": peak, "rule": RULE, "decision": decide(published), "hostile": hostile_counts(rows),
              "systems": {name: {**item, "run_id": made[name].run_id} for name, item in published.items()}}
    if records:
        replace_file(records, (json.dumps([item.model_dump(mode="json") for item in made.values()], indent=1)
                               + "\n").encode("utf-8"))
    replace_file(RESULTS, (json.dumps(result, indent=1) + "\n").encode("utf-8"))
    return result


def run_record(name: str, item: dict[str, Any], full: dict[str, Any], chosen: Sequence[ReleaseEntry],
               freeze_digest: str, frozen_at: str) -> RunRecord:
    """A failed answer counts here as an answer without a record, so that failures never improve a share."""
    asked = item["model"]
    prompt = prompts.prompt(prompts.SHORT if name == "local-model-short" else prompts.WITH_EXAMPLES)
    return new_record(
        command=["python", "-m", "evals.extraction.local_model", "score"], seed=None, system=name,
        system_type="local_model" if asked else "deterministic",
        data_hash=digest({"notes": content_digest(chosen), "candidates": digest(candidates())}),
        configuration={
            **source_settings(*SCOPE, "src/devresolve/local_model"), "data_name": "release-note-records-sample",
            "part": "validation", "freeze_digest": freeze_digest, "frozen_at": frozen_at,
            **({**settings(), "numbers": NUMBERS, "prompt_name": prompt.name, "prompt_hash": prompt.hash,
                "repeats": REPEATS, **{f"count_{key}": value for key, value in asked.items()}} if asked else {}),
            **{f"count_{key}": value for key, value in full.items() if isinstance(value, int)},
            **{f"filled_{key}": value for key, value in full["filled"].items()}},
        metrics=item["metrics"], cases=cases(full["pairs"]))


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.extraction.local_model", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze", help="write the sample, the rule and all hashes once")
    commands.add_parser("run", help="answer what is missing").add_argument("--minutes", type=float, default=5.0)
    commands.add_parser("score", help="score the saved answers once").add_argument("--records", type=Path)
    options = parser.parse_args(arguments)
    try:
        if options.command == "freeze":
            print(f"Frozen with digest {freeze()}.")
        elif options.command == "run":
            run(options.minutes)
        else:
            print(json.dumps(score(options.records)["decision"], indent=1))
    except (StudyError, ModelError, ChangelogError, NotFrozen) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
