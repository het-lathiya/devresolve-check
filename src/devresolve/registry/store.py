"""Read and write the registry. A run is written completely or not at all."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import subprocess

from pydantic import ValidationError

from devresolve.catalog.loader import problem
from devresolve.catalog.schema import canonical
from devresolve.contracts import ROOT, RunRecord

from .schema import APPLICATION_ID, MIGRATIONS, VERSION
from .traces import TraceRecord, read_trace

DATABASE = ROOT / "data" / "generated" / "registry" / "runs.sqlite"
BUSY_SECONDS = 30
MAX_BYTES = 256 * 1024 * 1024
# A configuration names at most one model of each role: ROLE_id, ROLE_revision, ROLE_hash and ROLE_licence.
ROLES = ("model", "reranker")
LISTED = """SELECT runs.run_id, time, system, system_type, code_sha, tree, data_hash, seed,
    (SELECT count(*) FROM results WHERE results.run_id = runs.run_id) AS cases,
    (SELECT count(*) FROM metrics WHERE metrics.run_id = runs.run_id) AS metrics
    FROM runs ORDER BY time, runs.run_id"""


class RegistryError(ValueError):
    """The registry or its input is missing, changed, unsupported or in conflict."""


def require_ignored(path: Path) -> None:
    """A database must never become part of a commit. Outside every repository there is nothing to protect."""
    path = path.resolve()
    folder = next(parent for parent in path.parents if parent.is_dir())
    try:
        status = subprocess.run(["git", "--no-optional-locks", "-C", str(folder), "check-ignore", "-q", "--",
                                 str(path)],
                                capture_output=True, timeout=30).returncode
    except (OSError, subprocess.SubprocessError):
        raise RegistryError("Git could not say whether the database is ignored.") from None
    if status != 0 and (status == 1 or path.is_relative_to(ROOT)):
        raise RegistryError("The database must be in a place that Git ignores.")


def unique(pairs: list[tuple[str, object]]) -> dict:
    if len(dict(pairs)) != len(pairs):
        raise RegistryError("A JSON object repeats a key.")
    return dict(pairs)


def read_records(path: Path) -> list[RunRecord]:
    """Check every record of a file before the first one is used."""
    try:
        if path.stat().st_size > MAX_BYTES:
            raise RegistryError(f"{path.name} is too large.")
        content = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
        raise RegistryError(f"{path.name} could not be read.") from None
    if type(content) is not list or not content:
        raise RegistryError(f"{path.name} is not a JSON array of runs.")
    return [read_record(item, f"Run {number} of {path.name}") for number, item in enumerate(content, 1)]


def read_record(content: object, label: str) -> RunRecord:
    try:
        return RunRecord.model_validate_json(json.dumps(content))
    except ValidationError as error:
        raise RegistryError(f"{label} is refused: {problem(error)}") from None


class Registry:
    """One open database. Opening it creates or upgrades the tables."""

    def __init__(self, path: Path, create: bool = True):
        if not create and not path.is_file():
            raise RegistryError("There is no registry yet. Record a run first.")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Transactions are started here and not by the module, so that each one is visible in the code.
        self.connection = sqlite3.connect(path, timeout=BUSY_SECONDS, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        try:
            self.connection.execute("PRAGMA foreign_keys = ON")
            self.connection.execute("PRAGMA synchronous = FULL")
            self.migrate()
        except sqlite3.DatabaseError as error:
            self.close()
            raise RegistryError(f"The registry could not be opened ({type(error).__name__}).") from None
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Registry:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    @contextmanager
    def writing(self) -> Iterator[sqlite3.Connection]:
        """Take the write lock at once. A second writer then waits instead of failing halfway."""
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            yield self.connection
            self.connection.execute("COMMIT")
        except BaseException:
            # Some errors, such as a full disk, have already ended the transaction.
            if self.connection.in_transaction:
                self.connection.execute("ROLLBACK")
            raise

    def pragma(self, name: str) -> int:
        return self.connection.execute(f"PRAGMA {name}").fetchone()[0]

    @property
    def version(self) -> int:
        return self.pragma("user_version")

    def migrate(self) -> None:
        if (self.version, self.pragma("application_id")) == (VERSION, APPLICATION_ID):
            return
        with self.writing() as connection:
            # Read again under the lock, because another process may have done the work meanwhile.
            version = self.version
            empty = not connection.execute("SELECT count(*) FROM sqlite_schema").fetchone()[0]
            if self.pragma("application_id") != APPLICATION_ID and not (empty and version == 0):
                raise RegistryError("This SQLite file is not a run registry.")
            if version > VERSION:
                raise RegistryError(f"The registry has version {version}. This code knows {VERSION} at most.")
            for step in range(version + 1, VERSION + 1):
                for statement in MIGRATIONS[step]:
                    connection.execute(statement)
            connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            connection.execute(f"PRAGMA user_version = {VERSION}")

    def rows(self, query: str, values: dict | tuple = ()) -> list[dict]:
        return [dict(row) for row in self.connection.execute(query, values)]

    def record(self, record: RunRecord) -> bool:
        """Save one run. False means that exactly this run was already there."""
        # A changed object could carry another id than its content, so it is checked again.
        record = read_record(record.model_dump(mode="json"), "The run")
        try:
            with self.writing() as connection:
                if connection.execute("SELECT 1 FROM runs WHERE run_id = ?", (record.run_id,)).fetchone():
                    if self.load(record.run_id) != record:
                        raise RegistryError(f"Run {record.run_id} is already saved with other content.")
                    return False
                add_run(connection, record)
                add_cases(connection, record)
                add_metrics(connection, record)
        except OverflowError:
            raise RegistryError("A whole number of the run is too large to be saved.") from None
        except sqlite3.DatabaseError as error:
            raise RegistryError(f"The run was not saved ({type(error).__name__}).") from None
        return True

    def load(self, run_id: str) -> RunRecord:
        """Rebuild the record. Its id is checked again, so a changed row is detected."""
        found = self.rows("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        if not found:
            raise RegistryError("No saved run has this id.")
        names = ("run_id", "record_version", "time", "code_sha", "tree", "data_hash", "seed", "system", "system_type")
        content = {name: found[0][name] for name in names}
        content |= {name: json.loads(found[0][name]) for name in ("command", "configuration")}
        content["metrics"] = self.rows("""SELECT name, slice, kind, numerator, denominator FROM metrics
            WHERE run_id = ? ORDER BY position""", (run_id,))
        content["cases"] = [
            {**row, "correct": None if row["correct"] is None else bool(row["correct"]),
             "values": json.loads(row["values"])}
            for row in self.rows("""SELECT cases.name AS "case", family, outcome, correct, case_values AS "values"
                FROM results JOIN cases ON cases.id = results.case_id WHERE run_id = ? ORDER BY position""", (run_id,))]
        return read_record(content, f"The saved run {run_id}")

    def save_trace(self, trace: TraceRecord) -> bool:
        trace = read_trace(trace.model_dump(mode="json"))
        try:
            with self.writing() as connection:
                if connection.execute("SELECT 1 FROM traces WHERE trace_id = ?", (trace.trace_id,)).fetchone():
                    return False
                connection.execute("INSERT INTO traces VALUES (?, ?, ?, ?, ?, ?)", (
                    trace.trace_id, trace.trace_version, trace.time, trace.system_type, trace.run_id, trace.outcome))
                connection.executemany("INSERT INTO trace_steps VALUES (?, ?, ?, ?, ?, ?)", [
                    (trace.trace_id, position, step.step, step.outcome, step.milliseconds, canonical(step.counts))
                    for position, step in enumerate(trace.steps)])
        except sqlite3.IntegrityError:
            raise RegistryError("The trace names a run that is not saved.") from None
        except sqlite3.DatabaseError as error:
            raise RegistryError(f"The trace was not saved ({type(error).__name__}).") from None
        return True

    def traces(self, outcome: str | None = None) -> list[TraceRecord]:
        """Every trace, or those with a step of this outcome."""
        found = self.rows("""SELECT * FROM traces WHERE :outcome IS NULL OR EXISTS (
            SELECT 1 FROM trace_steps WHERE trace_steps.trace_id = traces.trace_id AND trace_steps.outcome = :outcome)
            ORDER BY time, trace_id""", {"outcome": outcome})
        for trace in found:
            trace["steps"] = [{**row, "counts": json.loads(row["counts"])} for row in self.rows(
                "SELECT step, outcome, milliseconds, counts FROM trace_steps WHERE trace_id = ? ORDER BY position",
                (trace["trace_id"],))]
        return [read_trace(trace) for trace in found]


def text(configuration: dict, key: str) -> str | None:
    value = configuration.get(key)
    return value if type(value) is str else None


def add_run(connection: sqlite3.Connection, record: RunRecord) -> None:
    settings = record.configuration
    catalog, prompt = text(settings, "catalog_digest"), text(settings, "prompt_hash")
    if catalog:
        connection.execute("INSERT OR IGNORE INTO catalog_versions VALUES (?)", (catalog,))
    if prompt:
        connection.execute("INSERT OR IGNORE INTO prompts VALUES (?, ?)", (prompt, text(settings, "prompt_name")))
    connection.execute("""INSERT INTO runs (run_id, record_version, time, code_sha, tree, command, data_hash,
        configuration, seed, system, system_type, catalog_digest, prompt_hash, source_digest)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (
        record.run_id, record.record_version, record.time, record.code_sha, record.tree, canonical(record.command),
        record.data_hash, canonical(settings), record.seed, record.system, record.system_type, catalog, prompt,
        text(settings, "source_digest")))
    for role in ROLES:
        if text(settings, f"{role}_id"):
            # An empty text and not NULL, because two NULLs would count as two different models.
            model = tuple(text(settings, f"{role}_{part}") or "" for part in ("id", "revision", "hash", "licence"))
            connection.execute("""INSERT OR IGNORE INTO models (name, revision, hash, licence)
                VALUES (?, ?, ?, ?)""", model)
            connection.execute("""INSERT INTO run_models SELECT ?, ?, id FROM models
                WHERE (name, revision, hash, licence) = (?, ?, ?, ?)""", (record.run_id, role, *model))


def add_cases(connection: sqlite3.Connection, record: RunRecord) -> None:
    connection.executemany("INSERT OR IGNORE INTO cases (data_hash, name, family) VALUES (?, ?, ?)",
                           [(record.data_hash, item.case, item.family) for item in record.cases])
    known = {row["name"]: (row["id"], row["family"]) for row in connection.execute(
        "SELECT id, name, family FROM cases WHERE data_hash = ?", (record.data_hash,))}
    if any(known[item.case][1] != item.family for item in record.cases):
        raise RegistryError("Another run on the same data puts a case into another family.")
    connection.executemany("INSERT INTO results VALUES (?, ?, ?, ?, ?, ?)", [
        (record.run_id, known[item.case][0], position, item.outcome, item.correct, canonical(item.values))
        for position, item in enumerate(record.cases)])


def add_metrics(connection: sqlite3.Connection, record: RunRecord) -> None:
    connection.executemany("INSERT INTO metrics VALUES (?, ?, ?, ?, ?, ?, ?)", [
        (record.run_id, item.name, item.slice, position, item.kind, item.numerator, item.denominator)
        for position, item in enumerate(record.metrics)])
