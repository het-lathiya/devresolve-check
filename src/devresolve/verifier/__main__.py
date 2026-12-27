"""Command line for the declared comparisons and their saved runs."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from devresolve.catalog.loader import SOURCE, CatalogError, load_run
from devresolve.verifier.comparisons import COMPARISONS
from devresolve.verifier.runner import (Repeat, VerifierError, repeat, require_environments, review, save,
                                           verify)

# From the worst state to the best one. A run is described by the worst state of its two sides.
NUMBERS = {"missing": "no numbers", "other": "other numbers", "within_tolerance": "numbers within the tolerance",
           "identical": "identical numbers"}
DATA = {"other": "other input data", "same": "same input data", "not_recorded": "input data not recorded"}


def chosen(names: list[str]) -> list[str]:
    unknown = [name for name in names if name not in COMPARISONS]
    if unknown:
        raise VerifierError(f"{len(unknown)} of the given names are not declared comparisons. Use list to see them.")
    return names or list(COMPARISONS)


def run_command(names: list[str], directory: Path, jobs: int) -> int:
    names = chosen(names)
    require_environments()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for outcome in pool.map(lambda name: verify(COMPARISONS[name]), names):
            if outcome.run:
                save(outcome.run, directory)
            print(f"{outcome.run.id if outcome.run else 'not saved':16}  {outcome.verdict:24}  {outcome.name}", flush=True)
    return 0


def sentence(saved: str, found: Repeat) -> str:
    """Verdict, numbers and input data, each on its own."""
    verdict = "same verdict" if found.same_verdict else f"ANOTHER VERDICT, saved as {saved}"
    numbers = next(text for state, text in NUMBERS.items() if state in found.numbers)
    return f"{verdict}, {numbers}, " + next(text for state, text in DATA.items() if state in found.data)


def totals(repeats: list[Repeat]) -> list[str]:
    numbers = Counter(state for found in repeats for state in found.numbers)
    data = Counter(state for found in repeats for state in found.data)
    sides = 2 * len(repeats)
    return [
        "",
        f"Verdicts: {sum(found.same_verdict for found in repeats)} of {len(repeats)} the same. Only another verdict "
        "is a failure.",
        f"Raw results: {numbers['identical']} of {sides} identical, {numbers['within_tolerance']} within the tolerance "
        f"of their run, {numbers['other']} of {sides} with other numbers, {numbers['missing']} missing.",
        f"Input data: {data['same']} of {sides} the same, {data['other']} other, {data['not_recorded']} without a digest.",
        f"Same verdict, other numbers: {sum(found.same_verdict and 'other' in found.numbers for found in repeats)} "
        f"of {len(repeats)} runs.",
    ]


def check_command(ids: list[str], directory: Path, rerun: bool, jobs: int) -> int:
    runs = [load_run(directory, name) for name in ids or sorted(path.stem for path in directory.glob("*.json"))]
    if not runs:
        raise VerifierError("There are no saved runs to check.")
    if rerun:
        require_environments()
    failed = 0
    for run in runs:
        problems = review(run)
        failed += bool(problems)
        print(f"{run.id}  {run.verdict:24}  {' '.join(problems) or 'consistent'}", flush=True)
    if rerun:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            repeats = []
            for run, found in zip(runs, pool.map(repeat, runs)):
                repeats.append(found)
                failed += not found.same_verdict
                print(f"{run.id}  {found.verdict:24}  rerun: {sentence(run.verdict, found)}", flush=True)
        print("\n".join(totals(repeats)))
    return 1 if failed else 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m devresolve.verifier", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the declared comparisons")
    run = commands.add_parser("run", help="execute declared comparisons and save their runs")
    run.add_argument("names", nargs="*", help="comparison names, default all")
    check = commands.add_parser("check", help="check saved runs against the current code and rules")
    check.add_argument("ids", nargs="*", help="run ids, default all saved runs")
    check.add_argument("--rerun", action="store_true", help="also execute them again in both environments")
    for command in (run, check):
        command.add_argument("--directory", type=Path, default=SOURCE / "runs", help="folder of the saved runs")
        command.add_argument("--jobs", type=int, choices=range(1, 9), default=2, help="comparisons at the same time")
    options = parser.parse_args(arguments)
    try:
        if options.command == "list":
            print("\n".join(f"{item.name}  ({item.fixture}, {item.rule})" for item in COMPARISONS.values()))
            return 0
        if options.command == "run":
            return run_command(options.names, options.directory, options.jobs)
        return check_command(options.ids, options.directory, options.rerun, options.jobs)
    except (VerifierError, CatalogError, ValueError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
