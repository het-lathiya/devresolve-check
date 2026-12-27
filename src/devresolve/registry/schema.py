"""The tables of the registry, as numbered steps. A step is never edited after its release, only followed."""

from __future__ import annotations

# Marks the file as a registry, so that another SQLite file is never changed by mistake.
APPLICATION_ID = 0x44565252

VERSION_1 = (
    "CREATE TABLE catalog_versions (digest TEXT PRIMARY KEY) STRICT",
    "CREATE TABLE prompts (hash TEXT PRIMARY KEY, name TEXT) STRICT",
    """CREATE TABLE models (
        id INTEGER PRIMARY KEY, name TEXT NOT NULL, revision TEXT NOT NULL, hash TEXT NOT NULL, licence TEXT NOT NULL,
        UNIQUE (name, revision, hash, licence)) STRICT""",
    """CREATE TABLE runs (
        run_id TEXT PRIMARY KEY, record_version INTEGER NOT NULL, time TEXT NOT NULL, code_sha TEXT NOT NULL,
        tree TEXT NOT NULL CHECK (tree IN ('clean', 'changed')), command TEXT NOT NULL, data_hash TEXT NOT NULL,
        configuration TEXT NOT NULL, seed INTEGER, system TEXT NOT NULL,
        system_type TEXT NOT NULL CHECK (system_type IN ('deterministic', 'scripted', 'local_model', 'hosted_model',
            'provider_failure', 'fallback', 'unsupported', 'correct_refusal')),
        catalog_digest TEXT REFERENCES catalog_versions, prompt_hash TEXT REFERENCES prompts) STRICT""",
    "CREATE INDEX runs_by_system ON runs (system, data_hash, time)",
    """CREATE TABLE run_models (
        run_id TEXT NOT NULL REFERENCES runs, role TEXT NOT NULL, model_id INTEGER NOT NULL REFERENCES models,
        PRIMARY KEY (run_id, role)) STRICT, WITHOUT ROWID""",
    # The same case of the same data is one row, however many runs have scored it.
    """CREATE TABLE cases (
        id INTEGER PRIMARY KEY, data_hash TEXT NOT NULL, name TEXT NOT NULL, family TEXT,
        UNIQUE (data_hash, name)) STRICT""",
    """CREATE TABLE results (
        run_id TEXT NOT NULL REFERENCES runs, case_id INTEGER NOT NULL REFERENCES cases, position INTEGER NOT NULL,
        outcome TEXT NOT NULL, correct INTEGER CHECK (correct IN (0, 1)), case_values TEXT NOT NULL,
        PRIMARY KEY (run_id, case_id)) STRICT, WITHOUT ROWID""",
    # ANY keeps a whole number whole and a decimal number decimal.
    """CREATE TABLE metrics (
        run_id TEXT NOT NULL REFERENCES runs, name TEXT NOT NULL, slice TEXT NOT NULL, position INTEGER NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('share', 'mean', 'value')), numerator ANY NOT NULL,
        denominator INTEGER NOT NULL CHECK (denominator >= 0),
        PRIMARY KEY (run_id, name, slice)) STRICT, WITHOUT ROWID""",
)

VERSION_2 = (
    "ALTER TABLE runs ADD COLUMN source_digest TEXT",
    """UPDATE runs SET source_digest = json_extract(configuration, '$.source_digest')
        WHERE json_type(configuration, '$.source_digest') = 'text'""",
    """CREATE TABLE traces (
        trace_id TEXT PRIMARY KEY, trace_version INTEGER NOT NULL, time TEXT NOT NULL, system_type TEXT NOT NULL,
        run_id TEXT REFERENCES runs, outcome TEXT NOT NULL) STRICT""",
    """CREATE TABLE trace_steps (
        trace_id TEXT NOT NULL REFERENCES traces, position INTEGER NOT NULL, step TEXT NOT NULL, outcome TEXT NOT NULL,
        milliseconds REAL NOT NULL, counts TEXT NOT NULL,
        PRIMARY KEY (trace_id, position)) STRICT, WITHOUT ROWID""",
)

MIGRATIONS = {1: VERSION_1, 2: VERSION_2}
VERSION = max(MIGRATIONS)
