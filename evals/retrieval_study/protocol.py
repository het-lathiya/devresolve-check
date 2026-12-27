"""What is fixed before a system runs, what was chosen, and the single opening of the check half."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import digest

from . import corpus, models, queries, rank, scoring

FOLDER = Path(__file__).resolve().parent
PROTOCOL, CHOICE = FOLDER / "protocol.json", FOLDER / "choice.json"
OPENING, RESULTS = FOLDER / "opening.json", FOLDER / "results.json"
MEASURES = {
    "complete-at-5": "share of queries with every needed passage in the first five",
    "reciprocal-rank": f"mean of 1 / rank of the first needed passage, 0 when it is not in the first {rank.DEPTH}",
    "wrong-version": "passages in the first five that the version filter would refuse",
    "latency": "one warm question at a time, median and 95th percentile",
    "memory": "peak of the process that ran the system"}


class ProtocolError(ValueError):
    """A step was asked for in the wrong order, or something frozen was changed."""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def settings() -> dict[str, Any]:
    """Every number that could change a result. A test compares them with the frozen file."""
    return {"near": corpus.NEAR, "k1": rank.K1, "b": rank.B, "fusion_k": rank.FUSION_K, "depth": rank.DEPTH,
            "candidates": rank.CANDIDATES, "top": rank.TOP, "stop_words": digest(sorted(rank.STOP_WORDS)),
            "margin": scoring.MARGIN, "confidence": scoring.CONFIDENCE, "resamples": scoring.RESAMPLES,
            "seed": scoring.SEED, "simplicity": list(scoring.SIMPLICITY),
            "models": digest(json.loads(models.PINNED.read_text(encoding="utf-8")))}


def sealed(content: dict[str, Any]) -> dict[str, Any]:
    return {**content, "digest": digest(content)}


def read(path: Path) -> dict[str, Any]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ProtocolError(f"{path.name} is missing or not readable.") from None
    if content.get("digest") != digest({key: value for key, value in content.items() if key != "digest"}):
        raise ProtocolError(f"{path.name} was edited after it was written.")
    return content


def write_once(path: Path, content: dict[str, Any]) -> dict[str, Any]:
    if path.exists():
        raise ProtocolError(f"{path.name} exists already. It is written once.")
    result = sealed(content)
    replace_file(path, (json.dumps(result, indent=1) + "\n").encode("ascii"))
    return result


def freeze(content: queries.QueryFile, passages: list[corpus.Passage]) -> dict[str, Any]:
    """Fix queries, split, passages, measures and the rule for the choice. Nothing has run before this."""
    queries.check(content, passages)
    parameters = [item for item in passages if item.kind == "parameter"]
    return write_once(PROTOCOL, {
        "frozen_at": now(), "queries": content.digest, "corpus": corpus.corpus_digest(passages),
        "parameter_corpus": corpus.corpus_digest(parameters), "counts": corpus.counts(passages),
        "overview": queries.overview(content, passages), "split": "by family, in the order of a hash of its name",
        "measures": MEASURES, "settings": settings(),
        "clearly_worse": "the gap to the best system in complete-at-5 is larger than the margin, and the interval of "
                         "that gap over resampled families lies above zero",
        "choice_rule": "the first system in the order of simplicity that is not clearly worse on the development half"})


def frozen() -> tuple[dict[str, Any], queries.QueryFile]:
    """The protocol and the queries, after both were compared with what was frozen."""
    protocol, content = read(PROTOCOL), queries.load_queries()
    if content.digest != protocol["queries"]:
        raise ProtocolError("The queries are not the frozen ones.")
    if settings() != protocol["settings"]:
        raise ProtocolError("A setting is not the frozen one.")
    return protocol, content


def freeze_choice(protocol: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
    return write_once(CHOICE, {"frozen_at": now(), "protocol": protocol["digest"], **decision})


def open_check(protocol: dict[str, Any]) -> dict[str, Any]:
    """Open the check half. This needs the frozen choice and is possible once."""
    if not CHOICE.exists():
        raise ProtocolError("Freeze the choice on the development half first.")
    choice = read(CHOICE)
    if choice["protocol"] != protocol["digest"]:
        raise ProtocolError("The choice belongs to another protocol.")
    return write_once(OPENING, {"opened_at": now(), "protocol": protocol["digest"], "choice": choice["digest"],
                                "corpus": protocol["corpus"]})


def opened(protocol: dict[str, Any]) -> dict[str, Any]:
    if not OPENING.exists():
        raise ProtocolError("The check half is closed. It opens once, after the choice is frozen.")
    opening = read(OPENING)
    if (opening["protocol"], opening["choice"]) != (protocol["digest"], read(CHOICE)["digest"]):
        raise ProtocolError("The opening belongs to another protocol or choice.")
    return opening
