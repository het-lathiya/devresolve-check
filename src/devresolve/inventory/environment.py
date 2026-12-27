"""Run the collector inside one comparison environment and check what it returns."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

PRIOR = "1.3.2"
TARGET = "1.8.0"
INVENTORY_VERSION = 1
ROOT = Path(__file__).resolve().parents[3]
ENVIRONMENTS = {PRIOR: ROOT / ".local" / "envs" / "sk132", TARGET: ROOT / ".local" / "envs" / "sk180"}
COLLECTOR = Path(__file__).resolve().parent / "collector.py"
TIMEOUT = 180.0
MAX_BYTES = 32 * 1024 * 1024
NAME_KINDS = {"class", "function", "class_function", "value"}
PARAMETER_KINDS = {"positional_only", "positional_or_keyword", "var_positional", "keyword_only", "var_keyword"}


class InventoryError(ValueError):
    """An inventory could not be produced or is not usable. The message holds no local path."""


def interpreter(environment: Path) -> Path | None:
    """Find the interpreter of a virtual environment on Windows or on POSIX."""
    for part in (("Scripts", "python.exe"), ("bin", "python")):
        path = environment.joinpath(*part)
        if path.is_file():
            return path
    return None


def minimal_variables() -> dict[str, str]:
    """Pass on only what the interpreter needs to start, so no setting or secret is inherited."""
    kept = {name: os.environ[name] for name in ("SYSTEMROOT", "TEMP", "TMP") if name in os.environ}
    return {**kept, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


def error_type(output: bytes) -> str:
    """Name the exception from the last line of a traceback, without its message."""
    lines = output.decode("utf-8", "replace").strip().splitlines()
    match = re.match(r"([A-Za-z_][\w.]*(?:Error|Exception|Interrupt))(?::|$)", lines[-1]) if lines else None
    return f" ({match[1]})" if match else ""


def collect(environment: Path, version: str, timeout: float = TIMEOUT, script: Path = COLLECTOR) -> dict[str, Any]:
    python = interpreter(environment)
    if python is None:
        raise InventoryError(f"The environment for scikit-learn {version} is missing or has no interpreter.")
    try:
        # -I ignores user packages and Python variables. -B leaves the environment unchanged.
        done = subprocess.run([str(python), "-I", "-B", str(script)], stdin=subprocess.DEVNULL, capture_output=True,
                              env=minimal_variables(), timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise InventoryError(f"The inventory of scikit-learn {version} took longer than {timeout:g} seconds.") from None
    except OSError:
        raise InventoryError(f"The interpreter for scikit-learn {version} could not be started.") from None
    if done.returncode:
        raise InventoryError(f"The inventory of scikit-learn {version} failed with exit code "
                             f"{done.returncode}{error_type(done.stderr)}.")
    return parse(done.stdout, version)


def refuse_constant(name: str):
    raise InventoryError(f"The inventory holds {name}, which is not valid JSON.")


def parse(content: bytes, version: str) -> dict[str, Any]:
    if len(content) > MAX_BYTES:
        raise InventoryError(f"The inventory of scikit-learn {version} is too large.")
    try:
        inventory = json.loads(content.decode("utf-8"), parse_constant=refuse_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise InventoryError(f"The inventory of scikit-learn {version} is not valid JSON.") from None
    validate(inventory, version)
    return inventory


def require(condition: bool, problem: str):
    if not condition:
        raise InventoryError(f"The inventory is malformed: {problem}.")


def is_strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def validate(inventory: Any, version: str):
    require(isinstance(inventory, dict), "it is not an object")
    require(inventory.get("inventory_version") == INVENTORY_VERSION, "unknown inventory version")
    if inventory.get("scikit_learn") != version:
        raise InventoryError(f"The environment does not hold scikit-learn {version}.")
    require(is_strings(inventory.get("modules")), "modules must be a list of names")
    require(isinstance(inventory.get("errors"), list)
            and all(isinstance(item, dict) and set(item) == {"name", "error"} and is_strings(list(item.values()))
                    for item in inventory["errors"]), "errors must name an object and an error type")
    for section in ("names", "importable"):
        require(isinstance(inventory.get(section), dict), f"{section} must be an object")
        for symbol, entry in inventory[section].items():
            validate_entry(symbol, entry, section)
    paths = [path for symbol, entry in inventory["names"].items() for path in (symbol, *entry["aliases"])]
    require(bool(paths), "it lists no public name")
    require(len(set(paths)) == len(paths), "a public path appears twice")


def validate_entry(symbol: str, entry: Any, section: str):
    require(isinstance(entry, dict) and entry.get("kind") in NAME_KINDS, f"{symbol} has no known kind")
    require(isinstance(entry.get("deprecated"), bool), f"{symbol} does not state its deprecation")
    require(is_strings(entry.get("sections")), f"{symbol} has no list of documented sections")
    require(section != "names" or is_strings(entry.get("aliases")), f"{symbol} has no list of aliases")
    require(section != "names" or isinstance(entry.get("listed"), bool), f"{symbol} does not state if it is listed")
    parameters = entry.get("parameters")
    require(parameters is None or isinstance(parameters, list), f"{symbol} has no list of parameters")
    for item in parameters or ():
        require(isinstance(item, dict) and isinstance(item.get("name"), str), f"{symbol} has an unnamed parameter")
        require(item.get("kind") in PARAMETER_KINDS and isinstance(item.get("required"), bool)
                and (item.get("position") is None or type(item["position"]) is int)
                and (item.get("default") is None or isinstance(item["default"], dict)),
                f"{symbol} has an incomplete parameter {item['name']}")
    names = [item["name"] for item in parameters or ()]
    require(len(set(names)) == len(names), f"{symbol} repeats a parameter")
