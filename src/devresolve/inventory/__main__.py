"""Command line: collect both inventories, compare them, or check the tracked result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from devresolve.catalog.files import read_file, replace_file

from .compare import build, render
from .decisions import DECISIONS
from .environment import ENVIRONMENTS, PRIOR, ROOT, TARGET, TIMEOUT, InventoryError, collect, parse

CANDIDATES = ROOT / "data" / "catalog" / "candidates.json"
INVENTORIES = ROOT / ".local" / "inventory"


def read(path: Path) -> bytes:
    try:
        return read_file(path)
    except OSError:
        raise InventoryError(f"{path.name} is missing or could not be read.") from None


def write(path: Path, content: bytes):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        replace_file(path, content)
    except OSError:
        raise InventoryError(f"{path.name} could not be written.") from None


def collect_both(options: argparse.Namespace) -> list[dict[str, Any]]:
    return [collect(options.prior_env, PRIOR, options.timeout), collect(options.target_env, TARGET, options.timeout)]


def print_summary(document: dict[str, Any]):
    print(json.dumps(document["summary"], indent=2))


def run_collect(options: argparse.Namespace) -> int:
    for inventory in collect_both(options):
        version = inventory["scikit_learn"]
        content = json.dumps(inventory, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
        write(options.inventories / f"{version}.json", content.encode("ascii"))
        print(f"scikit-learn {version}: {len(inventory['names'])} public names, {len(inventory['errors'])} import errors")
    return 0


def run_compare(options: argparse.Namespace) -> int:
    prior, target = (parse(read(options.inventories / f"{version}.json"), version) for version in (PRIOR, TARGET))
    document = build(prior, target, DECISIONS)
    write(options.candidates, render(document))
    print_summary(document)
    return 0


def run_check(options: argparse.Namespace) -> int:
    tracked = read(options.candidates)
    document = build(*collect_both(options), DECISIONS)
    expected = render(document)
    if tracked != expected and tracked.replace(b"\r\n", b"\n") != expected:
        print("The candidate file does not match the two environments.", file=sys.stderr)
        return 1
    print_summary(document)
    # A checkout may convert line endings, which changes no content.
    print("The candidate file is " + ("byte-identical." if tracked == expected else "identical except line endings."))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="python -m devresolve.inventory", description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for name, action, text in (("collect", run_collect, "list the public names of both environments"),
                               ("compare", run_compare, "write the candidate file from the saved inventories"),
                               ("check", run_check, "rebuild everything and compare with the candidate file")):
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(action=action)
        if name != "compare":
            command.add_argument("--prior-env", type=Path, default=ENVIRONMENTS[PRIOR])
            command.add_argument("--target-env", type=Path, default=ENVIRONMENTS[TARGET])
            command.add_argument("--timeout", type=float, default=TIMEOUT, help="seconds allowed for each environment")
        if name != "check":
            command.add_argument("--inventories", type=Path, default=INVENTORIES)
        if name != "collect":
            command.add_argument("--candidates", type=Path, default=CANDIDATES)
    return result


def main(arguments: list[str] | None = None) -> int:
    options = parser().parse_args(arguments)
    try:
        return options.action(options)
    except InventoryError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
