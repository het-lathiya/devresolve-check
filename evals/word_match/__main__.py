"""A simple rival without a model for both agent studies, added after their scores.

    python -m evals.word_match run      answer the 48 questions once, needs the two environments of the verifier
    python -m evals.word_match count    count the saved answers, needs nothing else

It sends no request.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any

from devresolve.agent.answers import SAME
from devresolve.agent.comparing import Comparer
from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import read_json
from devresolve.catalog.schema import refuse_local_paths
from devresolve.contracts import ROOT
from devresolve.verifier.runner import VerifierError
from evals.agent_study import questions as first
from evals.agent_study.fixed_order import CHANGES, FAILS
from evals.agent_study_2 import questions as second

from .matching import answer

STUDIES = {"second": second, "first": first}
RESULTS = Path(__file__).resolve().parent / "results.json"
# Ignored by Git. It holds the finished comparisons, so a stopped start can go on.
FOLDER = ROOT / "data" / "generated" / "word_match"
# Each comparison starts two processes.
AT_ONCE = 4


def run(results: Path = RESULTS) -> None:
    if results.exists():
        raise FileExistsError("The questions were answered already. The first answers are not replaced.")
    comparer, found = Comparer(FOLDER), {}
    with ThreadPoolExecutor(AT_ONCE) as threads:
        for name, study in STUDIES.items():
            items = study.load_questions()
            rows = threads.map(lambda item: {"question": item.id, **answer(item.code, item.data, comparer)}, items)
            found[name] = list(rows)
    refuse_local_paths(found)
    replace_file(results, (json.dumps(found, indent=1) + "\n").encode("ascii"))


def counted(rows: list[dict[str, Any]], right: dict[str, str]) -> dict[str, Any]:
    if [row["question"] for row in rows] != list(right):
        raise ValueError("The saved answers do not fit the questions.")
    changed = [row for row in rows if right[row["question"]] in (CHANGES, FAILS)]
    misses = {row["question"]: {"answer": row["verdict"], "in_our_list": right[row["question"]]}
              for row in rows if row["verdict"] != right[row["question"]]}
    return {"right": [len(rows) - len(misses), len(rows)],
            "dangerous": [sum(row["verdict"] == SAME for row in changed), len(changed)], "misses": misses}


def count(results: Path = RESULTS) -> dict[str, Any]:
    """Count the saved answers against the frozen lists of right answers of both studies."""
    saved = read_json(results)
    return {name: counted(saved[name], {key: item.answer for key, item in study.load_answers().items()})
            for name, study in STUDIES.items()}


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.word_match", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "count"))
    try:
        if parser.parse_args(arguments).command == "run":
            run()
        print(json.dumps(count(), indent=1))
    except (OSError, ValueError, VerifierError) as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
