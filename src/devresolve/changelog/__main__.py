"""python -m devresolve.changelog collect | build | check | counts"""

from __future__ import annotations

import argparse
import json
import sys

from .collect import DATA, CollectError, collect
from .dataset import ChangelogError, build, differences, read_split


def show_counts() -> None:
    try:
        found = json.loads((DATA / "counts.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ChangelogError("The entries are not built yet.") from None
    # The single places are only useful in the file.
    found["not_an_entry"].pop("places")
    print(json.dumps({**found, "digests": read_split()["digests"]}, indent=2))


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m devresolve.changelog", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("collect", help="download the official release notes that are not present yet")
    commands.add_parser("build", help="write the entries; a frozen split is never changed")
    commands.add_parser("check", help="rebuild in memory and compare every tracked file")
    commands.add_parser("counts", help="show the counts of all parts, without any text")
    command = parser.parse_args(arguments).command
    try:
        if command == "collect":
            result = collect()
            print(json.dumps(result, indent=2))
            return 1 if result["failed"] else 0
        if command == "build":
            build()
        elif command == "check" and (changed := differences()):
            raise ChangelogError(f"A rebuild gives other data for {', '.join(changed)}.")
        show_counts()
    except (ChangelogError, CollectError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
