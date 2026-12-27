"""Ask the agent what an upgrade does to one call.

    python -m devresolve.agent ask QUESTION --billing-is-off [--thread NAME] [--no-pause] [--langsmith]
    python -m devresolve.agent continue THREAD --billing-is-off [--langsmith]
    python -m devresolve.agent decide THREAD approve|reject|again [--billing-is-off]
    python -m devresolve.agent threads
    python -m devresolve.agent compare-loop          the scripted examples in the graph and in an ordinary loop

--scripted takes the place of --billing-is-off. Then the replies, the passages and the results are prewritten, and
nothing needs a key or a network. `ask --scripted` without a question takes the first example.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from devresolve.catalog.schema import digest
from devresolve.registry.store import RegistryError
from devresolve.verifier.runner import VerifierError, require_environments
from evals.hosted_study.client import Stop, alone, key_from_settings, service
from evals.retrieval_study.corpus import CorpusError

from . import plain, scripted
from .comparing import Comparer
from .documents import Documentation
from .requests import Requests

LIMITS, TOTAL = {"agent": 14, "reserve": 6}, 20


def parts(options: argparse.Namespace, folder: Path) -> dict[str, Any]:
    """The model, the documentation and the comparer: prewritten ones, or the real ones."""
    if options.scripted:
        return {"model": scripted.Scripted(scripted.example_reply, folder), "folder": folder,
                "documentation": Documentation(scripted.PASSAGES),
                "comparer": Comparer(folder / "comparisons", scripted.prewritten_side)}
    require_environments()
    documentation = Documentation.load()
    key = key_from_settings()
    if key is None:
        raise Stop("There is no key in the local settings.")
    return {"model": Requests(service(key), folder, limits=LIMITS, total=TOTAL), "folder": folder,
            "documentation": documentation, "comparer": Comparer(folder / "comparisons")}


def view(result: dict[str, Any]) -> dict[str, Any]:
    """What is printed. An answer that failed the check stands under another name, so nobody takes it for proven."""
    supported = result["supported"]
    return {**{name: result[name] for name in ("thread", "status", "question")},
            "answer" if supported else "answer_not_supported": result["answer"], "problems": result["problems"],
            "comparisons": result["comparisons"],
            "passages": {name: result["passages"][name] for quote in (result["answer"] or {}).get("quotes", ())
                         if (name := quote["passage"]) in result["passages"]},
            **{name: result[name] for name in ("requests", "repeats", "tool_calls", "refused", "tokens_in",
                                               "tokens_out", "seconds", "decision")}}


def compare_loop(times: int = 20) -> dict[str, Any]:
    """Every example in both forms. The replies are the same, so a difference would be a fault of one of the two."""
    from . import graph
    rows, seconds = [], {"graph": 0.0, "loop": 0.0}
    documentation = Documentation(scripted.PASSAGES)
    with TemporaryDirectory(ignore_cleanup_errors=True) as place:
        for number, question in enumerate(scripted.EXAMPLES, 1):
            for turn in range(times):
                found, folders = {}, {name: Path(place) / f"{name}-{number}-{turn}" for name in seconds}
                for name, folder in folders.items():
                    given = {"thread": f"example-{number}", "documentation": documentation,
                             "model": scripted.Scripted(scripted.example_reply, folder),
                             "comparer": Comparer(folder / "comparisons", scripted.prewritten_side)}
                    started = perf_counter()
                    found[name] = graph.run_question(question, folder=folder, **given) if name == "graph" else (
                        plain.run_question(question, **given))
                    seconds[name] += perf_counter() - started
            calls = {name: [{key: value for key, value in step.items() if key != "seconds"} for step in result["steps"]]
                     for name, result in found.items()}
            rows.append({"question": question, "same_answer": found["graph"]["answer"] == found["loop"]["answer"],
                         "same_calls": calls["graph"] == calls["loop"], "requests": found["graph"]["requests"],
                         "tool_calls": found["graph"]["tool_calls"]})
    questions = times * len(rows)
    return {"questions": rows, "milliseconds_for_one_question": {
        name: round(1000 * total / questions, 1) for name, total in seconds.items()}}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="python -m devresolve.agent", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = result.add_subparsers(dest="command", required=True)
    ask, go_on, decide = (commands.add_parser(name) for name in ("ask", "continue", "decide"))
    threads = commands.add_parser("threads")
    commands.add_parser("compare-loop")
    ask.add_argument("question", nargs="?")
    ask.add_argument("--thread", help="a name for this run. Without it the name comes from the question")
    ask.add_argument("--no-pause", action="store_true", help="do not wait for a person, and keep no answer")
    for command in (go_on, decide):
        command.add_argument("thread")
    decide.add_argument("decision", choices=("approve", "reject", "again"))
    for command in (ask, go_on, decide, threads):
        command.add_argument("--scripted", action="store_true", help="prewritten replies and results")
    for command in (ask, go_on, decide):
        command.add_argument("--billing-is-off", action="store_true", help="the owner of the key has said so")
        command.add_argument("--langsmith", action="store_true",
                             help="send the question and its finished trace to LangSmith. Off without this switch")
    return result


def run(options: argparse.Namespace, folder: Path) -> list[dict[str, Any]]:
    from . import graph, store
    if options.command == "threads":
        return graph.listed(folder)
    if options.command == "ask":
        question = options.question or next(iter(scripted.EXAMPLES))
        thread = store.require_name(options.thread or f"question-{digest(question)[:8]}")
        return [graph.run_question(question, thread=thread, person=not options.no_pause, **parts(options, folder))]
    if options.command == "decide":
        # Only another round needs the model and its tools.
        given = parts(options, folder) if options.scripted or options.decision == "again" else {
            "model": None, "documentation": None, "comparer": None, "folder": folder}
        return [graph.decide(options.thread, options.decision, **given)]
    known = {item["thread"]: item for item in graph.listed(folder)}
    if options.thread not in known:
        raise ValueError("There is no thread with this name.")
    if known[options.thread]["status"] != "unfinished":
        return [known[options.thread]]
    return [graph.run_question(known[options.thread]["question"], thread=options.thread, **parts(options, folder))]


def main(arguments: list[str] | None = None) -> int:
    commands = parser()
    options = commands.parse_args(arguments)
    live = options.command in ("ask", "continue") or getattr(options, "decision", None) == "again"
    if live and options.scripted == options.billing_is_off:
        commands.error("give either --scripted or --billing-is-off")
    if options.command == "ask" and not options.scripted and not options.question:
        commands.error("ask needs a question")
    if getattr(options, "langsmith", False) and options.scripted:
        commands.error("--scripted uses no network, so it does not go together with --langsmith")
    try:
        if options.command == "compare-loop":
            print(json.dumps(compare_loop(), indent=1))
            return 0
        from .store import FOLDER
        folder = FOLDER / "scripted" if options.scripted else FOLDER
        with alone(folder):
            results = run(options, folder)
        if options.command == "threads":
            print(json.dumps([{name: item[name] for name in ("thread", "status", "requests", "question")}
                              for item in results], indent=1))
            return 0
        print(json.dumps(view(results[0]), indent=1))
        if results[0]["status"] == "waiting":
            mode = " --scripted" if options.scripted else ""
            print(f"Waiting for a person: decide {results[0]['thread']} approve, reject or again{mode}",
                  file=sys.stderr)
        if options.langsmith:
            from . import outside_trace
            sent = outside_trace.send(results[0], outside_trace.key_from_settings())
            print(f"Sent to LangSmith: {'yes' if sent else 'no'}.", file=sys.stderr)
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] not in ("langgraph", "langsmith"):
            raise
        print("stopped: Install src/devresolve/requirements-graph.txt in an environment of its own.", file=sys.stderr)
        return 2
    except (Stop, ValueError, VerifierError, CorpusError, RegistryError) as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
