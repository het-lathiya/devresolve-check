"""Build and query the local, versioned scikit-learn evidence index."""

from contextlib import closing
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
from typing import TypedDict

from .sources import BY_ID, EXPECTED_IDS, SYMBOL_MODULES, TARGETS


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "metrics.json"
CORPUS = ROOT / "data" / "corpus.json"
INDEX = ROOT / "data" / "generated" / "metrics.sqlite"
MSE = "mean_squared_error"
RMSE = "root_mean_squared_error"
REQUIRED = {("1.3.2", MSE), ("1.8.0", MSE), ("1.8.0", RMSE)}
IDENTIFIERS = re.compile(r"\b[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)*\b", re.IGNORECASE | re.ASCII)
WORDS = re.compile(r"[a-z_][a-z0-9_]*|\d+", re.ASCII)
VALUE_PAIRS = re.compile(r"\b([a-z_][a-z0-9_]*)\s*=\s*['\"]?([a-z_][a-z0-9_]*|\d+)\b", re.ASCII)
STOP_WORDS = frozenset("a an and are as at be been but by can could did do does for from get got had has have how i if in into is it its just me my need of on or our please return should so still tell than that the their them then there these they this to try using use want was we were what when where which why will with would you your after before also now same older new version versions upgrade upgrading scikit sklearn learn python error errors exception keyword argument arguments parameter parameters unexpected call calls function functions class classes support supported rejects reject accepting accepts fails failed failing failure true false".split())
METRIC_PHRASES = ("root mean squared error", "mean squared error", "mean absolute error")
OUTSIDE_LIBRARY = re.compile(r"\b(?:pandas|pd|numpy|np|scipy|torch|tensorflow|tf|xgboost)\.[a-z_]\w*", re.IGNORECASE | re.ASCII)
RUNTIME_VERSION = re.compile(r"\b(?:running|imported|installed|runtime(?: version)?|notebook says|actual(?: version)?)\s*(?:scikit-learn|sklearn)?\s*(?:version\s*)?(?:is\s*|[:=]\s*)?(\d+\.\d+\.\d+)\b", re.IGNORECASE)
LEGACY_KEYWORDS = {MSE: "squared", "onehotencoder": "sparse", "agglomerativeclustering": "affinity"}
MAX_TERMS = 32
MAX_REPORT_LENGTH = 4000
TOP_K = 5


class Passage(TypedDict):
    source_id: str
    passage_id: str
    version: str
    symbol: str
    module: str
    url: str
    anchor: str
    section: str
    text: str
    sha256: str
    acquired_on: str
    verification: str


EXTRA_FIELDS = {"library", "qualified_symbol", "section_type", "parameter", "historical_version",
                "source_sha256", "section_sha256"}


def unique_passages(passages: list[dict]) -> list[dict]:
    by_id = {}
    for passage in passages:
        if not isinstance(passage, dict) or not isinstance(passage.get("passage_id"), str):
            raise ValueError("Invalid evidence record fields.")
        key = passage["passage_id"]
        if key in by_id and by_id[key] != passage:
            raise ValueError(f"Conflicting duplicate passage: {key}.")
        by_id[key] = passage
    return list(by_id.values())


def validate_corpus(passages: list[dict]) -> list[dict]:
    passages = unique_passages(passages)
    if {passage["passage_id"] for passage in passages} != EXPECTED_IDS:
        raise ValueError("Missing required evidence or unexpected expanded-corpus passage.")
    source_digests = {}
    for passage in passages:
        if set(passage) != set(Passage.__annotations__) | EXTRA_FIELDS:
            raise ValueError("Invalid expanded evidence record fields.")
        if any(not isinstance(value, str) for value in passage.values()):
            raise ValueError("Evidence fields must contain text.")
        spec = BY_ID.get(passage["source_id"])
        section = passage["parameter"] or passage["section_type"]
        expected_type = section if section in {"signature", "change"} else "parameter"
        section_label = {"signature": "signature and behavior", "change": "historical change note", "parameter": "parameter"}
        if (spec is None or section not in spec.sections or passage["passage_id"] != f"{spec.id}-{section}" or
                passage["version"] != spec.version or passage["symbol"] != spec.symbol or
                passage["module"] != f"sklearn.{spec.module}" or passage["qualified_symbol"] != spec.qualified or
                passage["library"] != "scikit-learn" or passage["url"] != spec.url or
                passage["historical_version"] != spec.historical_version or
                passage["section_type"] != expected_type or passage["section"] != section_label[expected_type] or
                passage["parameter"] != (section if expected_type == "parameter" else "") or
                (not spec.historical_version and passage["anchor"] != spec.qualified) or
                not re.fullmatch(r"[A-Za-z0-9_.:-]+", passage["anchor"]) or
                passage["verification"] not in {"verified", "development_summary"} or not passage["text"].strip()):
            raise ValueError(f"Invalid provenance for {passage['passage_id']}.")
        date.fromisoformat(passage["acquired_on"])
        if sha256(passage["text"].encode("utf-8")).hexdigest() != passage["sha256"]:
            raise ValueError(f"Evidence digest mismatch for {passage['passage_id']}.")
        for key in ("source_sha256", "section_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", passage[key]):
                raise ValueError(f"Invalid {key} for {passage['passage_id']}.")
        if source_digests.setdefault(spec.id, passage["source_sha256"]) != passage["source_sha256"]:
            raise ValueError(f"Inconsistent source digest for {spec.id}.")
    return passages


def load_evidence(source: Path) -> list[dict]:
    """Validate the bounded source manifest before touching the current index."""
    try:
        passages = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read evidence manifest: {source}") from exc
    if not isinstance(passages, list):
        raise ValueError("Evidence manifest must be a list.")
    if any(isinstance(passage, dict) and EXTRA_FIELDS.intersection(passage) for passage in passages):
        return validate_corpus(passages)
    seen = set()
    for passage in passages:
        if not isinstance(passage, dict) or set(passage) != set(Passage.__annotations__):
            raise ValueError("Invalid evidence record fields.")
        if any(not isinstance(value, str) or not value.strip() for value in passage.values()):
            raise ValueError("Evidence fields must contain nonempty text.")
        version, symbol = passage["version"], passage["symbol"]
        pair = (version, symbol)
        if pair not in REQUIRED or pair in seen:
            raise ValueError(f"Unexpected or duplicate evidence: {version} {symbol}")
        seen.add(pair)
        source_id = f"sklearn-{version}-{symbol}"
        url = (f"https://scikit-learn.org/{version.rsplit('.', 1)[0]}/modules/"
               f"generated/sklearn.metrics.{symbol}.html")
        if (passage["source_id"] != source_id or
            passage["passage_id"] != f"{source_id}-signature" or
            passage["url"] != url or passage["anchor"] != f"sklearn.metrics.{symbol}" or
            passage["module"] != "sklearn.metrics" or passage["section"] != "signature and behavior" or
            passage["verification"] not in {"verified", "development_summary"}):
            raise ValueError(f"Invalid provenance for {source_id}.")
        date.fromisoformat(passage["acquired_on"])
        if sha256(passage["text"].encode("utf-8")).hexdigest() != passage["sha256"]:
            raise ValueError(f"Evidence digest mismatch for {source_id}.")
    if seen != REQUIRED:
        raise ValueError(f"Missing required evidence: {sorted(REQUIRED - seen)}")
    return passages


def build_index(source: Path = CORPUS, index: Path = INDEX) -> int:
    passages = load_evidence(source)
    index.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=index.parent, suffix=".sqlite", delete=False) as file:
        temporary = Path(file.name)
    try:
        with closing(sqlite3.connect(temporary)) as db, db:
            db.execute("""CREATE VIRTUAL TABLE passages USING fts5(
                source_id UNINDEXED, passage_id UNINDEXED, version UNINDEXED,
                symbol, module UNINDEXED, url UNINDEXED, anchor UNINDEXED,
                section UNINDEXED, text, sha256 UNINDEXED, acquired_on UNINDEXED,
                verification UNINDEXED, historical_version UNINDEXED,
                tokenize = "unicode61 tokenchars '_'")""")
            db.executemany("""INSERT INTO passages VALUES (
                :source_id, :passage_id, :version, :symbol, :module, :url, :anchor,
                :section, :text, :sha256, :acquired_on, :verification, :historical_version)""",
                [{"historical_version": "", **passage} for passage in passages])
            db.execute("CREATE TABLE required_passages (passage_id TEXT PRIMARY KEY, version TEXT, symbol TEXT)")
            db.executemany("INSERT INTO required_passages VALUES (:passage_id, :version, :symbol)", passages)
            db.execute("INSERT INTO passages(passages) VALUES ('integrity-check')")
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Temporary index failed integrity check.")
        for version, symbol in sorted({(passage["version"], passage["symbol"]) for passage in passages}):
            result = search(symbol, version, temporary)
            if not any(row["symbol"] == symbol for row in result["sources"]):
                raise ValueError(f"Temporary index failed retrieval probe: {version} {symbol}.")
        migration = search("mean_squared_error squared=False RMSE", "1.8.0", temporary)
        if not {MSE, RMSE}.issubset({row["symbol"] for row in migration["sources"]}):
            raise ValueError("Temporary index failed RMSE migration probe.")
        temporary.replace(index)
    finally:
        temporary.unlink(missing_ok=True)
    return len(passages)


def exact_symbols(report: str) -> set[str]:
    matches = set()
    for token in IDENTIFIERS.findall(report.casefold()):
        symbol = token.rsplit(".", 1)[-1]
        module = SYMBOL_MODULES.get(symbol)
        if module and token in {symbol, f"{module}.{symbol}", f"sklearn.{module}.{symbol}"}:
            matches.add(symbol)
    return matches


def query_terms(report: str, exact: set[str]) -> list[str]:
    text = report.lower()
    phrases = [phrase for phrase in METRIC_PHRASES if phrase in text]
    pairs = [f"{name} {value}" for name, value in VALUE_PAIRS.findall(text) if len(name) <= 64 and len(value) <= 64]
    words = [word for word in WORDS.findall(text) if 1 < len(word) <= 64 and not word.isdigit() and word not in STOP_WORDS]
    return list(dict.fromkeys([*sorted(exact), *pairs, *phrases, *words]))[:MAX_TERMS]


def _candidate_rows(db: sqlite3.Connection, terms: list[str], exact: set[str], target: str | None) -> list[dict]:
    """Return the full matching pool. None target is reserved for offline evaluation."""
    query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
    symbols = sorted(exact) or [""]
    placeholders = ",".join("?" for _ in symbols)
    version_filter = "AND version = ?" if target is not None else ""
    version_parameters = [target] if target is not None else []
    matches = db.execute(f"""
        SELECT passage_id AS id, source_id, version, symbol, module, section,
               url AS canonical_url, anchor, url || '#' || anchor AS url,
               text, verification, historical_version, bm25(passages) AS bm25
        FROM passages
        WHERE passages MATCH ? {version_filter}
        ORDER BY CASE WHEN historical_version = '' THEN 0 ELSE 1 END,
                 CASE WHEN lower(symbol) IN ({placeholders}) THEN 0 ELSE 1 END,
                 bm25(passages), passage_id
        """, (query, *version_parameters, *symbols)).fetchall()
    return [dict(row) for row in matches]


def _prefer_module(rows: list[dict], module: str | None, exact: set[str]) -> list[dict]:
    if exact or module not in set(SYMBOL_MODULES.values()):
        return rows
    # Subtract three from doubled lexical position: at most one position of promotion.
    # Historical evidence remains below current-source evidence, regardless of module.
    return [row for _, row in sorted(enumerate(rows), key=lambda item: (
        bool(item[1]["historical_version"]),
        2 * item[0] - (3 if item[1]["module"] == f"sklearn.{module}" else 0),
        item[1]["id"],
    ))]


def search(report: str, target: str | None, index: Path = INDEX, *, module_predictor=None) -> dict:
    """Safe version-filtered search. The default path never loads an ML model."""
    return _search(report, target, index, filter_target=True, module_predictor=module_predictor)


def _search(report: str, target: str | None, index: Path, *, filter_target: bool, module_predictor=None) -> dict:
    result = {"target": target, "sources": []}
    if not isinstance(report, str) or not report.strip():
        return {**result, "status": "abstain", "reason": "Provide a report to search."}
    if len(report) > MAX_REPORT_LENGTH:
        return {**result, "status": "abstain", "reason": "Report exceeds the 4000 character limit."}
    if not target:
        return {**result, "status": "ask", "question": "What exact scikit-learn version is imported by the failing Python interpreter?"}
    if target not in TARGETS:
        return {**result, "status": "abstain", "reason": "Unsupported exact version. Supported targets are 1.3.2 and 1.8.0."}

    exact = exact_symbols(report)
    if any(version != target for version in RUNTIME_VERSION.findall(report)):
        return {**result, "status": "ask", "question": "The reported runtime version conflicts with the selected target. What exact scikit-learn version is imported by the failing Python interpreter?"}
    if target == "1.3.2" and re.search(r"unexpected keyword|rejects|not accept", report, re.IGNORECASE):
        if any(symbol in exact and re.search(rf"\b{keyword}\b", report, re.IGNORECASE) for symbol, keyword in LEGACY_KEYWORDS.items()):
            return {**result, "status": "ask", "question": "The selected snapshot documents that keyword. Which class or function and exact scikit-learn version are imported by the failing Python interpreter?"}
    if not exact and OUTSIDE_LIBRARY.search(report) and not re.search(r"\b(?:sklearn|scikit-learn)\b", report, re.IGNORECASE):
        return {**result, "status": "abstain", "reason": "The specified API is outside the supported scikit-learn scope."}
    terms = query_terms(report, exact)
    if not terms:
        return {**result, "status": "abstain", "reason": "No supported API evidence matches this report."}

    try:
        with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT passage_id, version, symbol FROM passages").fetchall()
            expected = {tuple(row) for row in db.execute("SELECT passage_id, version, symbol FROM required_passages")}
            legacy_ids = {f"sklearn-{version}-{symbol}-signature" for version, symbol in REQUIRED}
            if ({row[0] for row in expected} not in (legacy_ids, EXPECTED_IDS) or
                    len(rows) != len(expected) or {tuple(row) for row in rows} != expected):
                raise ValueError("Index is missing required evidence. Rebuild the index.")
            matches = _candidate_rows(db, terms, exact, target if filter_target else None)
    except sqlite3.Error as exc:
        raise ValueError("Evidence index unavailable or invalid. Run the index build command.") from exc
    baseline_ranks = {row["id"]: rank for rank, row in enumerate(matches, start=1)}
    prediction = {"module": None, "model_available": None, "model_identity": None}
    ranked = matches
    eligible = bool(matches and not exact and module_predictor is not None)
    if eligible:
        try:
            supplied = module_predictor(report)
            module = supplied.get("module")
            identity = supplied.get("model_identity")
            prediction = {"module": module if isinstance(module, str) and module in SYMBOL_MODULES.values() else None,
                          "model_available": supplied.get("model_available") is True,
                          "model_identity": identity if isinstance(identity, str) else None}
            if prediction["model_available"] and prediction["module"] is not None:
                ranked = _prefer_module(matches, prediction["module"], exact)
        except (OSError, ValueError, TypeError, AttributeError, RuntimeError, ImportError, KeyError):
            prediction = {"module": None, "model_available": False, "model_identity": None}
    diagnostics = {"candidate_count": len(matches), "exact_symbols": sorted(exact),
                   "preference_eligible": eligible, "model_available": prediction.get("model_available"),
                   "model_identity": prediction.get("model_identity"),
                   "predicted_module": prediction.get("module"),
                   "preference_applied": ranked != matches,
                   "top_five_changed": ranked[:TOP_K] != matches[:TOP_K],
                   "ranking": [{"id": row["id"], "rank": rank, "baseline_rank": baseline_ranks[row["id"]],
                                "bm25": row["bm25"], "exact_symbol": row["symbol"].lower() in exact}
                               for rank, row in enumerate(ranked[:TOP_K], start=1)]}
    if not matches:
        return {**result, "status": "abstain", "reason": "No matching evidence for the exact target.", "diagnostics": diagnostics}
    return {**result, "status": "retrieved", "sources": [
        {"rank": rank, **{key: value for key, value in row.items() if key != "bm25"},
         "retrieval_method": "lexical_module_preference" if rank != baseline_ranks[row["id"]] else "lexical"}
        for rank, row in enumerate(ranked[:TOP_K], start=1)
    ], "diagnostics": diagnostics}
