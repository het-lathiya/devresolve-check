"""Freeze the study, run one rival, test the agent loop, or write the results page."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import CatalogError
from devresolve.search.methods import METHODS
from devresolve.verifier.runner import VerifierError
from evals.search_study.freeze import StudyError, write_freeze
from evals.search_study.machinery import run_machinery
from evals.search_study.results import write_page, write_results
from evals.search_study.study import run_method
from evals.search_study.trace import write_trace


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.search_study", description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("freeze", help="write the freeze file, once")
    run = actions.add_parser("run", help="run one rival with every budget on every pair")
    run.add_argument("--method", choices=METHODS, required=True)
    loop = actions.add_parser("machinery", help="test the agent loop with prewritten replies")
    for command in (run, loop):
        command.add_argument("--records", type=Path, required=True, metavar="FILE", help="write the run records here")
    results = actions.add_parser("results", help="write results.json and results.md from the record files")
    results.add_argument("files", type=Path, nargs="+", metavar="FILE")
    actions.add_parser("page", help="write results.md again from the saved summaries")
    trace = actions.add_parser("trace", help="write one real search of the fixed tool order for the website")
    trace.add_argument("--pair", required=True, metavar="NAME")
    options = parser.parse_args(arguments)
    try:
        if options.action == "freeze":
            print(f"Frozen with digest {write_freeze()}.")
        elif options.action == "page":
            write_page()
            print("Wrote results.md.")
        elif options.action == "trace":
            found = write_trace(options.pair)
            print(f"Wrote the trace of {found.pair} with {len(found.steps)} steps. {found.outcome}")
        elif options.action == "results":
            write_results(options.files)
            print("Wrote results.json and results.md.")
        else:
            records = run_method(options.method) if options.action == "run" else run_machinery()
            content = [record.model_dump(mode="json") for record in records]
            replace_file(options.records, (json.dumps(content, indent=1) + "\n").encode("ascii"))
            print(f"Wrote {len(records)} records.")
            return int(any(case.correct is False for record in records for case in record.cases)
                       if options.action == "machinery" else 0)
    except (StudyError, VerifierError, CatalogError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
