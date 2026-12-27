"""Read a catalog and prove that every verified entry has its saved run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .files import read_file
from .schema import PRIOR, TARGET, Catalog, Entry, Run

PACKAGED = Path(__file__).resolve().parent / "data"
SOURCE = Path(__file__).resolve().parents[3] / "data" / "catalog"
# An installed package carries its own copy. A checkout reads the tracked files.
DATA = PACKAGED if (PACKAGED / "changes.json").is_file() else SOURCE
MAX_BYTES = 8 * 1024 * 1024


class CatalogError(ValueError):
    """The catalog or one of its runs is missing, changed or inconsistent."""


class UnsupportedVersion(ValueError):
    """The requested version pair is not the one that the catalog covers."""


def require_versions(prior: str, target: str) -> None:
    if (prior, target) != (PRIOR, TARGET):
        raise UnsupportedVersion(f"Only the exact upgrade from {PRIOR} to {TARGET} is supported.")


def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise CatalogError("A JSON object repeats a key.")
    return result


def read_json(path: Path) -> Any:
    try:
        if path.stat().st_size > MAX_BYTES:
            raise CatalogError(f"{path.name} is too large.")
        return json.loads(read_file(path).decode("utf-8"), object_pairs_hook=unique_keys,
                          parse_constant=refuse_constant)
    except FileNotFoundError:
        raise CatalogError(f"{path.name} is missing.") from None
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise CatalogError(f"{path.name} could not be read.") from None


def refuse_constant(name: str):
    raise CatalogError(f"{name} is not valid JSON.")


def problem(error: ValidationError) -> str:
    first = error.errors(include_input=False, include_url=False)[0]
    return f"{'.'.join(map(str, first['loc'])) or 'content'}: {first['msg']}"


def load_run(directory: Path, run_id: str) -> Run:
    try:
        run = Run.model_validate_json(json.dumps(read_json(directory / f"{run_id}.json")))
    except ValidationError as error:
        raise CatalogError(f"Run {run_id} is invalid: {problem(error)}") from None
    if run.id != run_id:
        raise CatalogError(f"Run {run_id} is stored under another name.")
    return run


def check_runs(entry: Entry, runs: list[Run]) -> None:
    for run in runs:
        sides = (run.prior_environment.scikit_learn, run.target_environment.scikit_learn)
        if sides != (entry.prior, entry.target):
            raise CatalogError(f"Entry {entry.id} cites a run between other versions.")
    if entry.verdict not in {run.verdict for run in runs}:
        raise CatalogError(f"No saved run of entry {entry.id} supports its verdict.")


def load_catalog(directory: Path = DATA) -> Catalog:
    try:
        catalog = Catalog.model_validate_json(json.dumps(read_json(directory / "changes.json")))
    except ValidationError as error:
        raise CatalogError(f"The catalog is invalid: {problem(error)}") from None
    for entry in catalog.entries:
        if entry.run_ids:
            check_runs(entry, [load_run(directory / "runs", run_id) for run_id in entry.run_ids])
    return catalog
