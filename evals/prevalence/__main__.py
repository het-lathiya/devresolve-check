"""python -m evals.prevalence collect | scan | draw | count. The README explains each step."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from devresolve.catalog.loader import CatalogError
from devresolve.contracts import ROOT
from devresolve.registry.source import SourceError, source_digest

from . import counts, sample, scan
from .versions import read_project


def start_scan(minutes: float) -> dict:
    """The commit and the code of the check are saved before the first project, and never again."""
    started = sample.PRIVATE / "started.json"
    now = source_digest(*counts.CHECKER)
    if not started.exists() and scan.committed():
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, check=True,
                                timeout=60).stdout.decode("ascii").strip()
        sample.save(started, {"commit": commit, "checker_source": now})
    if started.exists() and sample.read_json(started)["checker_source"] != now:
        raise sample.StudyError("The check changed after the first project.")
    return scan.scan_all(minutes)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.prevalence", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("collect", help="ask for all candidates, draw the sample and save its commits, once")
    command = commands.add_parser("scan", help="fetch, check and delete each project that has no answer yet")
    command.add_argument("--minutes", type=float, default=60, help="start no new project after this time")
    commands.add_parser("draw", help="prepare the findings for the reader")
    commands.add_parser("count", help="write the totals to results.json")
    command = commands.add_parser("read", help="used by scan: imports and versions of one folder")
    command.add_argument("folder", type=Path)
    options = parser.parse_args(arguments)
    try:
        if options.command == "collect":
            found = sample.make_sample()
        elif options.command == "scan":
            found = start_scan(options.minutes)
        elif options.command == "read":
            found = read_project(options.folder)
        elif options.command == "draw":
            found = {"findings_to_read": counts.prepare_reading(counts.load_records(), sample.rules())}
        else:
            found = counts.write_results()
    except (sample.StudyError, CatalogError, SourceError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as error:
        # Only the kind, because the message can hold a path or a name.
        print(f"Error: {type(error).__name__}", file=sys.stderr)
        return 1
    print(json.dumps(found, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
