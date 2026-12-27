"""Build the entries and the frozen split, and open them with checks.

The newest releases are the test part, kept in its own file. Scoring it needs a frozen choice and happens once.
Drawing the lists, labelling and the export read its notes without the tags. Each opening is logged.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import CatalogError, problem, read_json
from devresolve.catalog.schema import Digest, Literals, Slug, Strict, digest
from devresolve.contracts import ENTRY_VERSION, TAG_MARK, ReleaseEntry

from .collect import DATA, RAW, RELEASES, ROOT, manifest, normal
from .duplicates import CONTAINED, CONTAINED_MINIMUM, SHINGLE, SIMILAR, groups, near_pairs
from .parse import parse

Part = Literal["train", "validation", "test"]
PARTS: dict[str, tuple[str, ...]] = {"train": RELEASES[:RELEASES.index("1.4")], "validation": ("1.4", "1.5"),
                                     "test": ("1.6", "1.7", "1.8")}
FILES = {"train": "entries-train.json", "validation": "entries-validation.json", "test": "entries-test.json"}
WITHHELD = "entries-withheld.json"
LICENCE_FILE = "LICENSE-scikit-learn"
# Ignored by Git, so it only knows this computer. Every opening of the test part leaves a line here.
OPENINGS = ROOT / "data" / "generated" / "changelog" / "test_openings.jsonl"
# "scoring" is the opening for a score. "scored" follows when the score exists, and it ends the matter.
PURPOSES = ("drawing the lists", "drawing the shared items", "labelling", "scoring", "scored")
Time = Annotated[str, Field(pattern=r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")]
ENTRIES = TypeAdapter(list[ReleaseEntry])


class ChangelogError(ValueError):
    """The entries are missing, changed or would leak from one part into another."""


class TestPartClosed(ChangelogError):
    """The test part was asked for without a valid frozen choice, or it was scored already."""

    # The name starts like a test case, and a test runner should not collect it.
    __test__ = False


class Choice(Strict):
    """What was chosen on the validation part. It is written once, before the test part is opened."""

    choice_version: Literal[1]
    system: Slug
    settings: dict[Slug, Literals] = Field(max_length=40)
    # The labels and the data that led to the choice.
    labels_digest: Digest
    data: dict[Literal["train", "validation", "test"], Digest]
    frozen_at: Time
    digest: Digest

    @model_validator(mode="after")
    def intact(self):
        if self.digest != choice_digest(self.model_dump(mode="json")):
            raise ValueError("The choice was edited after it was frozen.")
        return self


def choice_digest(content: Mapping[str, Any]) -> str:
    return digest({key: value for key, value in content.items() if key != "digest"})


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def series(release: str) -> str:
    """The release a correction belongs to: 1.4.2 belongs to 1.4."""
    return ".".join(release.split(".")[:2])


def version(release: str) -> tuple[int, ...]:
    return tuple(map(int, release.split(".")))


def part_of(release: str) -> str:
    return next(part for part, releases in PARTS.items() if series(release) in releases)


def entries_from(files: Mapping[str, bytes], hashes: Mapping[str, str]) -> tuple[list[ReleaseEntry], dict, dict]:
    """All entries in the order of the releases, where to find them in the source, and what is not an entry."""
    items, unparsed = [], {}
    for path, content in files.items():
        parsed = parse(normal(content).decode("utf-8"))
        unparsed[path] = [{"reason": reason, "line": line} for reason, line in parsed.unparsed]
        items += [(version(item.release), item.line, path, item) for item in parsed.items]
    items.sort(key=lambda entry: entry[:2])
    numbers: Counter[str] = Counter()
    names = []
    for *_, item in items:
        # The name is also shown to a person, so it holds no tag. The module is a visible fact of the note.
        place = item.module.removeprefix("section:").removeprefix("sklearn.").replace(".", "-").replace("_", "-")
        stem = f"v{item.release.replace('.', '-')}-{place}"
        numbers[stem] += 1
        names.append(f"{stem}-{numbers[stem]:03d}")
    leaders = groups([item.text_without_tag for *_, item in items])
    entries = [ReleaseEntry(entry_version=ENTRY_VERSION, id=name, release=item.release, module=item.module,
                            tag=item.tag,
                            text=item.text, text_without_tag=item.text_without_tag, source_file=path,
                            source_hash=hashes[path], duplicate_group=names[leader])
               for name, leader, (_, _, path, item) in zip(names, leaders, items)]
    places = {name: {"line": line, "pull_requests": list(item.pull_requests)}
              for name, (_, line, _, item) in zip(names, items)}
    return entries, places, unparsed


def divide(entries: Iterable[ReleaseEntry]) -> tuple[dict[str, list[ReleaseEntry]], list[ReleaseEntry]]:
    """Split by release. When a group reaches into a later part, the earliest part keeps its members."""
    home: dict[str, str] = {}
    parts: dict[str, list[ReleaseEntry]] = {part: [] for part in PARTS}
    withheld = []
    for entry in entries:
        part = part_of(entry.release)
        if home.setdefault(entry.duplicate_group, part) == part:
            parts[part].append(entry)
        else:
            withheld.append(entry)
    return parts, withheld


def leaks(parts: Mapping[str, Sequence[ReleaseEntry]], *, compare_texts: bool = True) -> list[str]:
    """Everything that would carry an answer or a copy across the split. Names entries, never texts."""
    found = []
    names: set[str] = set()
    homes: dict[str, str] = {}
    for part, entries in parts.items():
        for entry in entries:
            if entry.id in names:
                found.append(f"{entry.id} is present twice")
            names.add(entry.id)
            if TAG_MARK.search(entry.text_without_tag):
                found.append(f"{entry.id} still shows its tag")
            if part_of(entry.release) != part:
                found.append(f"{entry.id} is not of a {part} release")
            if homes.setdefault(entry.duplicate_group, part) != part:
                found.append(f"group {entry.duplicate_group} is in {homes[entry.duplicate_group]} and {part}")
    if compare_texts:
        placed = [(part, entry) for part, entries in parts.items() for entry in entries]
        found += [f"{placed[left][1].id} and {placed[right][1].id} are near copies in two parts"
                  for left, right in near_pairs([entry.text_without_tag for _, entry in placed])
                  if placed[left][0] != placed[right][0]]
    return found


def content_digest(entries: Sequence[ReleaseEntry]) -> str:
    return digest([entry.model_dump(mode="json") for entry in entries])


def table(entries: Iterable[ReleaseEntry], key: str) -> dict[str, int]:
    values = (series(entry.release) if key == "series" else getattr(entry, key) or "none" for entry in entries)
    counts = Counter(values)
    return dict(sorted(counts.items(), key=lambda item: version(item[0]) if key in {"release", "series"}
                       else (-item[1], item[0])))


def counts(entries: list[ReleaseEntry], parts: Mapping[str, list[ReleaseEntry]], withheld: list[ReleaseEntry],
           unparsed: Mapping[str, list]) -> dict[str, Any]:
    members = defaultdict(list)
    for entry in entries:
        members[entry.duplicate_group].append(entry)
    copies = [group for group in members.values() if len(group) > 1]
    return {
        "entries": len(entries),
        "by_part": {part: {"entries": len(found), "groups": len({entry.duplicate_group for entry in found}),
                           "releases": table(found, "series"), "tags": table(found, "tag")}
                    for part, found in parts.items()}
        | {"withheld": {"entries": len(withheld)}},
        "by_release": table(entries, "release"), "by_module": table(entries, "module"), "by_tag": table(entries, "tag"),
        "duplicates": {"groups": len(members), "groups_with_copies": len(copies),
                       "entries_in_them": sum(map(len, copies)), "largest": max(map(len, copies), default=1),
                       "groups_over_parts": len({entry.duplicate_group for entry in withheld})},
        "not_an_entry": {"by_reason": dict(sorted(Counter(item["reason"] for found in unparsed.values()
                                                          for item in found).items())),
                         "places": dict(unparsed)}}


def lines(values: Sequence[Any]) -> bytes:
    """One entry on one line keeps a difference readable."""
    return ("[\n" + ",\n".join(json.dumps(value, ensure_ascii=False, sort_keys=True)
                               for value in values) + "\n]\n").encode("utf-8")


def pretty(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def built(raw: Path = RAW, frozen_at: str | None = None) -> dict[str, bytes]:
    """The content of every tracked file, made from the collected files alone."""
    sources = manifest(raw)
    notes = {item["path"]: (raw / item["path"]).read_bytes() for item in sources["files"]
             if item["path"].endswith(".rst")}
    entries, places, unparsed = entries_from(notes, {item["path"]: item["sha256"] for item in sources["files"]})
    parts, withheld = divide(entries)
    if found := leaks(parts):
        raise ChangelogError(f"The split leaks: {found[0]}.")
    split = {"split_version": 1, "parts": {part: list(releases) for part, releases in PARTS.items()},
             "duplicate_rule": {"words_in_a_row": SHINGLE, "similar_from": SIMILAR, "contained_from": CONTAINED,
                                "contained_minimum": CONTAINED_MINIMUM},
             "copies_over_parts": "The earliest part keeps its entries. Later copies are withheld from every part.",
             "effect_labels_when_frozen": 0, "frozen_at": frozen_at or now(),
             "digests": {**{part: content_digest(found) for part, found in parts.items()},
                         "withheld": content_digest(withheld)}}
    return {"sources.json": pretty(sources), "split.json": pretty(split),
            "counts.json": pretty(counts(entries, parts, withheld, unparsed)),
            "places.json": lines([{"id": name, **place} for name, place in places.items()]),
            **{FILES[part]: lines([entry.model_dump(mode="json") for entry in found]) for part, found in parts.items()},
            WITHHELD: lines([entry.model_dump(mode="json") for entry in withheld]),
            LICENCE_FILE: normal((raw / "COPYING").read_bytes())}


def read_split(data: Path = DATA) -> dict[str, Any]:
    try:
        return read_json(data / "split.json")
    except CatalogError as error:
        raise ChangelogError(str(error)) from None


def differences(raw: Path = RAW, data: Path = DATA) -> list[str]:
    """The tracked files that a rebuild would change. The time of the freeze is the only thing taken from them."""
    expected = built(raw, read_split(data)["frozen_at"])
    return [name for name, content in expected.items()
            if not (data / name).is_file() or normal((data / name).read_bytes()) != content]


def build(raw: Path = RAW, data: Path = DATA) -> None:
    """Write the files once. A frozen split is never replaced by another one."""
    if (data / "split.json").is_file():
        frozen = read_split(data)
        content = built(raw, frozen["frozen_at"])
        if json.loads(content["split.json"]) != frozen:
            raise ChangelogError("The split is frozen, and a rebuild would change it. Nothing was written.")
    else:
        content = built(raw)
    data.mkdir(parents=True, exist_ok=True)
    for name, value in content.items():
        replace_file(data / name, value)


def read_entries(path: Path, expected: str) -> list[ReleaseEntry]:
    try:
        entries = ENTRIES.validate_json(json.dumps(read_json(path)))
    except CatalogError as error:
        raise ChangelogError(str(error)) from None
    except ValidationError as error:
        raise ChangelogError(f"{path.name} is invalid: {problem(error)}") from None
    if content_digest(entries) != expected:
        raise ChangelogError(f"{path.name} does not match the frozen split.")
    return entries


def freeze_choice(path: Path, system: str, settings: Mapping[str, Any], labels_digest: str,
                  data: Path = DATA) -> Choice:
    """Write the choice once. A second choice needs another file, so that the first one stays visible."""
    split = read_split(data)
    content = {"choice_version": 1, "system": system, "settings": dict(settings), "labels_digest": labels_digest,
               "data": {part: split["digests"][part] for part in PARTS}, "frozen_at": now()}
    choice = Choice.model_validate_json(json.dumps({**content, "digest": choice_digest(content)}))
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(choice.model_dump_json(indent=2) + "\n")
    except FileExistsError:
        raise ChangelogError("A frozen choice exists already. It is not replaced.") from None
    return choice


def read_choice(path: Path | None, split: Mapping[str, Any]) -> Choice:
    if path is None:
        raise TestPartClosed("The test part stays closed until a choice is frozen on the validation part.")
    try:
        choice = Choice.model_validate_json(json.dumps(read_json(path)))
    except CatalogError as error:
        raise TestPartClosed(f"The test part stays closed: {error}") from None
    except ValidationError as error:
        raise TestPartClosed(f"The test part stays closed: {problem(error)}") from None
    if choice.data != {part: split["digests"][part] for part in PARTS}:
        raise TestPartClosed("The test part stays closed: the choice was frozen for other data.")
    return choice


class Opening(BaseModel):
    """The part of a log line that every purpose has. Other fields, such as the choice, may follow."""

    time: Time
    purpose: Literal[PURPOSES]


def require_unscored(log: Path = OPENINGS) -> None:
    """Refuse a second score. A log that cannot be read in full could hide the first one, so it refuses too."""
    if not log.exists():
        return
    try:
        content = log.read_bytes().decode("utf-8")
        if content and not content.endswith("\n"):
            raise ValueError
        found = [Opening.model_validate_json(line) for line in content.split("\n")[:-1]]
    except (OSError, ValueError):
        raise TestPartClosed("The test part stays closed: the log of the openings is damaged, so nobody can tell "
                             "whether the test part was scored.") from None
    if scored := next((item for item in found if item.purpose == "scored"), None):
        raise TestPartClosed(f"The test part stays closed: it was scored already at {scored.time}. It is scored once.")


def record_scoring(choice: str, log: Path = OPENINGS) -> None:
    """Written when the score exists and before anybody sees it. When this fails, the score is not shown."""
    require_unscored(log)
    record_opening("scored", {"choice": choice}, log)


def record_opening(purpose: str, detail: Mapping[str, Any], log: Path = OPENINGS) -> None:
    """Written before the texts are read. When this fails, the test part is not opened."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({"time": now(), "purpose": purpose, **detail}, sort_keys=True) + "\n")


def load_entries(parts: Sequence[str] = ("train", "validation"), *, choice: Path | None = None, data: Path = DATA,
                 log: Path = OPENINGS) -> list[ReleaseEntry]:
    """Entries of the named parts. The test part needs the file of a frozen choice and no earlier score."""
    if not parts or len(set(parts)) != len(parts) or not set(parts) <= set(PARTS):
        raise ChangelogError(f"Name each part once: {', '.join(PARTS)}.")
    split = read_split(data)
    if "test" in parts:
        require_unscored(log)
        frozen = read_choice(choice, split)
        record_opening("scoring", {"choice": frozen.digest}, log)
    loaded = {part: read_entries(data / FILES[part], split["digests"][part]) for part in parts}
    if found := leaks(loaded, compare_texts=False):
        raise ChangelogError(f"The split leaks: {found[0]}.")
    return [entry for part in parts for entry in loaded[part]]


def texts_for_labelling(*, data: Path = DATA, log: Path = OPENINGS) -> dict[str, str]:
    """The texts of all parts for a person who labels: without tag, release or module. The opening is recorded.

    Labels for the test part have to exist before it can be scored, so this needs no frozen choice.
    """
    split = read_split(data)
    record_opening("labelling", {}, log)
    return {entry.id: entry.text_without_tag for part in PARTS
            for entry in read_entries(data / FILES[part], split["digests"][part])}
