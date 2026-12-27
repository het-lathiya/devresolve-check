"""The passages: one for each documented parameter of both versions, and optionally notes of the releases between.

The text is the documentation of scikit-learn (BSD-3-Clause). It is rebuilt from the two installed versions into an
ignored folder. Only ids, counts and hashes are tracked.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from typing import Any, Iterable

from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import PRIOR, TARGET, digest
from devresolve.contracts import ROOT, ReleaseEntry
from devresolve.inventory.environment import ENVIRONMENTS, error_type, interpreter, minimal_variables

EXTRACT = Path(__file__).resolve().parent / "extract.py"
GENERATED = ROOT / "data" / "generated" / "retrieval_study"
CORPUS = GENERATED / "corpus.json"
VERSIONS = (PRIOR, TARGET)
# Set before anything was counted: the share of equal words, in order, by difflib's ratio.
NEAR = 0.90
STATUSES = ("identical", "near", "different", "one_version")


class CorpusError(ValueError):
    """The passages could not be built or are not the frozen ones. The message holds no local path."""


@dataclass(frozen=True)
class Passage:
    id: str
    kind: str  # parameter or note
    version: str  # the exact version of a parameter, or the release of a note
    symbol: str
    parameter: str
    context: str
    text: str

    @property
    def content(self) -> str:
        """What every system searches. The version is not part of it, so no system can rank by it."""
        return "\n".join(part for part in (self.context, self.text) if part)


def number(version: str) -> tuple[int, ...]:
    parts = tuple(int(part) for part in version.split("."))
    return parts + (0,) * (3 - len(parts))


def applies(passage: Passage, version: str) -> bool:
    """The version filter. A parameter belongs to one version, a note to every later one up to the target."""
    if version not in VERSIONS:
        raise CorpusError("Only the two exact versions are supported.")
    if passage.kind == "note":
        return number(PRIOR) < number(passage.version) <= number(version)
    return passage.version == version


def words(text: str) -> list[str]:
    return text.split()


def similarity(first: str, second: str) -> float:
    return SequenceMatcher(None, words(first), words(second), autojunk=False).ratio()


def relation(first: str, second: str) -> str:
    """Compare two texts of the same parameter. White space never counts."""
    if words(first) == words(second):
        return "identical"
    return "near" if similarity(first, second) >= NEAR else "different"


def extract(version: str, environment: Path, timeout: float = 180.0) -> dict[str, Any]:
    python = interpreter(environment)
    if python is None:
        raise CorpusError(f"The environment for scikit-learn {version} is missing.")
    try:
        done = subprocess.run([str(python), "-I", "-B", str(EXTRACT)], stdin=subprocess.DEVNULL, capture_output=True,
                              env=minimal_variables(), timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        raise CorpusError(f"The documentation of scikit-learn {version} could not be read.") from None
    if done.returncode:
        raise CorpusError(f"Reading scikit-learn {version} failed{error_type(done.stderr)}.")
    result = json.loads(done.stdout.decode("ascii"))
    if result["scikit_learn"] != version:
        raise CorpusError(f"The environment does not hold scikit-learn {version}.")
    return result


def parameter_passages(extracted: dict[str, Any]) -> list[Passage]:
    """An object with several public paths is one object, named by its shortest path."""
    version = extracted["scikit_learn"]
    return [Passage(f"{version}/{symbol}/{name}", "parameter", version, symbol, name,
                    f"{symbol} {name}\n{entry['summary']}", text)
            for symbol, entry in sorted(extracted["objects"].items())
            for name, text in sorted(entry["documented"].items())]


def note_passages(entries: Iterable[ReleaseEntry]) -> list[Passage]:
    """Notes that apply to the target, without their tag. Of a group of near copies only the first is kept.

    A note up to the prior version is left out. It tells what was new then, and the documentation of the prior
    version already states what holds there.
    """
    result, groups = [], set()
    for entry in sorted(entries, key=lambda item: item.id):
        item = Passage(f"note/{entry.release}/{entry.id}", "note", entry.release, "", "", entry.module,
                       entry.text_without_tag)
        if entry.duplicate_group not in groups and applies(item, TARGET):
            groups.add(entry.duplicate_group)
            result.append(item)
    return result


def corpus_digest(passages: Iterable[Passage]) -> str:
    return digest({item.id: sha256(" ".join(words(item.content)).encode("utf-8")).hexdigest() for item in passages})


def shared_relations(passages: Iterable[Passage]) -> dict[tuple[str, str], str]:
    """The relation of every documented parameter between the two versions."""
    texts: dict[tuple[str, str], dict[str, str]] = {}
    for item in passages:
        if item.kind == "parameter":
            texts.setdefault((item.symbol, item.parameter), {})[item.version] = item.text
    return {key: relation(*(found[version] for version in VERSIONS)) if len(found) == 2 else "one_version"
            for key, found in texts.items()}


def counts(passages: list[Passage]) -> dict[str, Any]:
    relations = list(shared_relations(passages).values())
    parameters = [item for item in passages if item.kind == "parameter"]
    return {"parameters": {version: sum(item.version == version for item in parameters) for version in VERSIONS},
            "objects": {version: len({item.symbol for item in parameters if item.version == version})
                        for version in VERSIONS},
            "notes": len(passages) - len(parameters),
            "shared": sum(item != "one_version" for item in relations),
            **{status: relations.count(status) for status in STATUSES}}


def build(environments: dict[str, Path] = ENVIRONMENTS, entries: Iterable[ReleaseEntry] = ()) -> list[Passage]:
    passages = [item for version in VERSIONS for item in parameter_passages(extract(version, environments[version]))]
    passages += note_passages(entries)
    if len({item.id for item in passages}) != len(passages):
        raise CorpusError("A passage id appears twice.")
    return passages


def save(passages: list[Passage], path: Path = CORPUS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_file(path, (json.dumps([vars(item) for item in passages], indent=0) + "\n").encode("ascii"))


def load(expected: str | None, path: Path = CORPUS) -> list[Passage]:
    try:
        passages = [Passage(**item) for item in json.loads(path.read_text(encoding="utf-8"))]
    except OSError:
        raise CorpusError("The passages are not built yet.") from None
    except (TypeError, ValueError):
        raise CorpusError("The saved passages are not readable.") from None
    if expected is not None and corpus_digest(passages) != expected:
        raise CorpusError("The saved passages are not the frozen ones.")
    return passages
