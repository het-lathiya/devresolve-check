"""python -m devresolve.catalog build | check"""

from __future__ import annotations

import argparse
import json
import sys

from .build import expected, render, summary
from .files import replace_file
from .loader import SOURCE, CatalogError


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m devresolve.catalog", description=__doc__)
    parser.add_argument("command", choices=("build", "check"))
    command = parser.parse_args(arguments).command
    path = SOURCE / "changes.json"
    try:
        catalog = expected()
        content = render(catalog)
        if command == "build":
            replace_file(path, content)
        elif path.read_bytes() != content:
            raise CatalogError("The catalog does not match its verified entries and triaged candidates.")
    except CatalogError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary(catalog), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
