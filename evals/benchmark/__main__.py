"""Score one system on a case file and print the report as JSON, or write the tracked results page."""

import argparse
import json
from pathlib import Path
import sys

from devresolve.catalog.loader import CatalogError

from .results import RESULTS, collect, render
from .schema import CASES, CaseError, LeakError, load_cases
from .scoring import report
from .systems import SYSTEMS, catalog


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.benchmark", description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--system", choices=sorted(SYSTEMS))
    action.add_argument("--write-results", action="store_true", help="score every system on the open cases")
    parser.add_argument("--cases", type=Path, help="case file for --system, default: the open cases")
    options = parser.parse_args(arguments)
    if options.write_results and options.cases:
        parser.error("the tracked results cover the open cases only")
    try:
        content = load_cases(options.cases or CASES)
        if options.write_results:
            reports = collect(content)
            RESULTS.write_text(render(content, reports), encoding="utf-8", newline="\n")
            print(f"Wrote {RESULTS.name}.")
            return int(any(item["errors"] for item in reports.values()))
        result = report(content, options.system, SYSTEMS[options.system]) | {"catalog_digest": catalog().digest}
    except (CaseError, LeakError, CatalogError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    # A low score is a result. A system that crashed is a failed measurement.
    return int(result["errors"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
