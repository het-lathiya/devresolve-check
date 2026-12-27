"""Check the small immutable index against the reviewed exact-version corpus."""

from contextlib import closing
from pathlib import Path
import sqlite3

from .investigation import REVIEWED_CORPUS, ReviewedEvidence
from .retrieval import Passage
from .sources import TARGETS


INDEX_VERSION = REVIEWED_CORPUS[:12]
INDEX_FIELDS = (*Passage.__annotations__, "historical_version")


class IndexReadiness:
    def __init__(self, index: Path, reviewed: ReviewedEvidence | None):
        self.index = index
        self.reviewed = reviewed

    def available(self) -> bool:
        if self.reviewed is None:
            return False
        expected = self.reviewed.records
        try:
            with closing(sqlite3.connect(self.index.resolve().as_uri() + "?mode=ro",
                                         uri=True, timeout=0.1)) as db:
                db.row_factory = sqlite3.Row
                if [row[0] for row in db.execute("PRAGMA quick_check")] != ["ok"]:
                    return False
                rows = db.execute("SELECT * FROM passages").fetchall()
                if len(rows) != len(expected) or {row["passage_id"] for row in rows} != expected.keys():
                    return False
                for row in rows:
                    original = expected[row["passage_id"]]
                    if set(row.keys()) != set(INDEX_FIELDS) or any(row[field] != original[field] for field in INDEX_FIELDS):
                        return False
                required = {tuple(row) for row in db.execute("SELECT passage_id, version, symbol FROM required_passages")}
                if required != {(record["passage_id"], record["version"], record["symbol"])
                                for record in expected.values()}:
                    return False
                for target in TARGETS:
                    probe = db.execute(
                        "SELECT passage_id FROM passages WHERE passages MATCH ? AND version = ?",
                        ('"mean_squared_error"', target),
                    ).fetchall()
                    if f"sklearn-{target}-mean_squared_error-signature" not in {row[0] for row in probe}:
                        return False
                return True
        except (sqlite3.Error, OSError, ValueError, IndexError, KeyError):
            return False
