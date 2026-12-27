"""Compare four ways to find the right passage for an exact version."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from devresolve.catalog.files import replace_file

from . import corpus, models, protocol, queries, run, scoring


def build(options: argparse.Namespace) -> None:
    from devresolve.changelog.dataset import load_entries

    passages = corpus.build(entries=load_entries())
    corpus.save(passages)
    print(json.dumps({"digest": corpus.corpus_digest(passages), **corpus.counts(passages)}, indent=1))


def freeze(options: argparse.Namespace) -> None:
    result = protocol.freeze(queries.load_queries(), corpus.load(None))
    shown = ("frozen_at", "queries", "corpus", "counts", "overview")
    print(json.dumps({key: result[key] for key in shown}, indent=1))


def embed(options: argparse.Namespace) -> None:
    passages = corpus.load(protocol.read(protocol.PROTOCOL)["corpus"])
    if options.parameters_only:
        passages = [item for item in passages if item.kind == "parameter"]
    print(json.dumps(models.embed(passages)))


def measure(options: argparse.Namespace) -> None:
    words = ["python", "-m", "evals.retrieval_study", "run", "--system", options.system, "--half", options.half]
    words += [f"--{name.replace('_', '-')}" for name in ("unfiltered", "parameters_only", "repeat")
              if getattr(options, name)]
    made, short = run.run(options.system, options.half, not options.unfiltered, not options.parameters_only,
                          options.repeat, words)
    if options.records:
        options.records.parent.mkdir(parents=True, exist_ok=True)
        replace_file(options.records, (json.dumps([made.model_dump(mode="json")], indent=1) + "\n").encode("ascii"))
    print(json.dumps({"system": made.system, "half": options.half, **short}))


def choose(options: argparse.Namespace) -> None:
    fixed, content = protocol.frozen()
    runs = run.saved()["runs"]
    found = {name: runs[run.key(name, "development", True)] for name in scoring.SIMPLICITY
             if run.key(name, "development", True) in runs}
    if len(found) < len(scoring.SIMPLICITY) or any(item["corpus"] != fixed["corpus"] for item in found.values()):
        raise protocol.ProtocolError("Every system needs a development run on the frozen passages first.")
    decision = scoring.choose(content.of("development"), {name: item["queries"] for name, item in found.items()})
    decision["runs"] = {name: item["run_id"] for name, item in found.items()}
    print(json.dumps(protocol.freeze_choice(fixed, decision), indent=1))


def open_check(options: argparse.Namespace) -> None:
    print(json.dumps(protocol.open_check(protocol.frozen()[0]), indent=1))


def write_results(options: argparse.Namespace) -> None:
    from .results import PAGE, render

    replace_file(PAGE, render().encode("utf-8"))
    print(f"Wrote {PAGE.name}.")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="python -m evals.retrieval_study", description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    steps = {}
    for name, action, text in (
            ("build", build, "read the passages from the two installed versions and the open release notes"),
            ("fetch-models", lambda options: models.fetch(), "download the two pinned models"),
            ("freeze", freeze, "fix queries, passages, measures and rules, once and before any run"),
            ("embed", embed, "compute the vectors of all passages"),
            ("run", measure, "score one system on one half"),
            ("choose", choose, "freeze the choice from the development half, once"),
            ("open-check", open_check, "open the check half, once and only after the choice"),
            ("write-results", write_results, "write results.md from the saved results")):
        steps[name] = commands.add_parser(name, help=text, description=text)
        steps[name].set_defaults(action=action)
    for name in ("embed", "run"):
        steps[name].add_argument("--parameters-only", action="store_true", help="leave the release notes out")
    steps["run"].add_argument("--system", choices=run.SYSTEMS, required=True)
    steps["run"].add_argument("--half", choices=queries.HALVES, required=True)
    steps["run"].add_argument("--unfiltered", action="store_true", help="control without the version filter")
    steps["run"].add_argument("--repeat", action="store_true", help="run again and compare with the first result")
    steps["run"].add_argument("--records", type=Path, help="write the run record to this file")
    return result


def main(arguments: list[str] | None = None) -> int:
    options = parser().parse_args(arguments)
    try:
        options.action(options)
    except (corpus.CorpusError, queries.QueryError, models.ModelError, protocol.ProtocolError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
