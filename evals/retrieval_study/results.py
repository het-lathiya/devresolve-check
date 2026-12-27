"""The results page, written from the saved results and the frozen files only."""

from __future__ import annotations

from typing import Any, Sequence

from . import protocol, rank, run, scoring
from .queries import Query, load_queries

PAGE = protocol.FOLDER / "results.md"
SLICES = ("api", "passage", "number")
BASE = scoring.SIMPLICITY[0]
Runs = dict[str, dict[str, Any]]


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(row) + " |" for row in (header, ["---"] * len(header), *rows)] + [""]


def share(rows: Sequence[dict]) -> str:
    found = sum(row["complete"] for row in rows)
    return f"{found}/{len(rows)} = {found / len(rows):.3f}" if rows else "0/0"


def mean_rank(rows: Sequence[dict]) -> str:
    return f"{sum(row['reciprocal_rank'] for row in rows) / len(rows):.3f}" if rows else "none"


def wrong(rows: Sequence[dict]) -> str:
    return f"{sum(row['wrong_version'] for row in rows)}/{sum(len(row['top']) for row in rows)}"


def shown(row: dict) -> str:
    """The rank of every needed passage. A dash means that it is not among the kept ones."""
    return ", ".join("-" if item is None else str(item) for item in row["ranks"])


def repeated(item: dict[str, Any]) -> str:
    again = item.get("repeat")
    return f"`{again['run_id']}`, {again['same']}/{again['of']} the same" if again else "none"


def system_table(runs: Runs, half: str, filtered: bool, notes: bool = True) -> list[str]:
    rows = []
    for name in scoring.SIMPLICITY:
        item = runs.get(run.key(name, half, filtered, notes))
        if item:
            values = list(item["queries"].values())
            rows.append([name, share(values), mean_rank(values), wrong(values), f"{item['latency_median_ms']:.1f}",
                         f"{item['latency_p95_ms']:.1f}", f"{item['peak_memory_mib']:.0f}", f"`{item['run_id']}`",
                         repeated(item)])
    return table(["System", "All needed in the first five", "Mean reciprocal rank", "Wrong-version passages",
                  "Median ms", "95th percentile ms", "Peak MiB", "Run", "Repeat"], rows)


def slice_table(runs: Runs, queries: Sequence[Query], half: str) -> list[str]:
    found = {name: runs[run.key(name, half, True)] for name in scoring.SIMPLICITY}
    parts = found[BASE]["slices"]
    labels = sorted({f"{key}:{parts[query.id][key]}" for query in queries for key in SLICES})
    rows = []
    for label in labels:
        key, value = label.split(":")
        chosen = [query.id for query in queries if parts[query.id][key] == value]
        rows.append([label, *(f"{share([item['queries'][name] for name in chosen])}, "
                              f"{mean_rank([item['queries'][name] for name in chosen])}" for item in found.values())])
    return table(["Slice", *found], rows)


def changes(runs: Runs, queries: Sequence[Query], half: str) -> list[str]:
    base, lines = runs[run.key(BASE, half, True)]["queries"], []
    for name in scoring.SIMPLICITY[1:]:
        other = runs[run.key(name, half, True)]["queries"]
        found = scoring.compared(queries, base, other)
        lines += [f"#### {name} against {BASE}, {half} half: {len(found['better'])} better, "
                  f"{len(found['worse'])} worse, {len(queries) - len(found['better']) - len(found['worse'])} the same", ""]
        for word, items in found.items():
            listed = "; ".join(f"{item} ({shown(base[item])} → {shown(other[item])})" for item in items)
            lines += [f"- {word}: {listed or 'none'}"]
        lines += [""]
    return lines


def steps(choice: dict[str, Any], runs: Runs, queries: Sequence[Query]) -> list[str]:
    """The frozen rule applied one system at a time, from the simplest one, with exact counts."""
    def found(name: str) -> int:
        return sum(runs[run.key(name, "development", True)]["queries"][query.id]["complete"] for query in queries)

    best, lines = found(choice["best"]), []
    for name in scoring.SIMPLICITY:
        item = choice["gaps"][name]
        lines.append(f"{len(lines) + 1}. `{name}` found {found(name)} of {len(queries)}. The gap is {best} - {found(name)} "
                     f"= {best - found(name)} queries, {item['gap']:.4f}. Larger than {scoring.MARGIN:.2f}: "
                     f"{'yes' if item['gap'] > scoring.MARGIN else 'no'}. Lower end of the interval above zero: "
                     f"{'yes' if item['low'] > 0 else 'no'} ({item['low']:.4f}). Clearly worse: "
                     f"{'yes, so the next one is tried' if choice['clearly_worse'][name] else 'no, so the rule stops here'}.")
        if not choice["clearly_worse"][name]:
            break
    simplest = scoring.SIMPLICITY[0]
    lines += ["", f"So the rule as it was written gives `{choice['choice']}`."]
    if choice["choice"] != simplest and found(choice["choice"]) == found(simplest):
        lines += ["", f"**No clear winner.** `{simplest}` and `{choice['choice']}` found the same number of queries, "
                  f"{found(simplest)} of {len(queries)}. The rule compares each system with the best one and never with "
                  "each other, so it does not see this tie. The project prefers the simpler system in a tie, and by that "
                  f"principle `{simplest}` would stay. The development half gives no reason to replace it. The choice "
                  "file is kept as it was frozen, no system was run again, and the product keeps its present search."]
    return [*lines, ""]


def render() -> str:
    fixed, choice, content, runs = (protocol.read(protocol.PROTOCOL), protocol.read(protocol.CHOICE), load_queries(),
                                    run.saved()["runs"])
    opening = protocol.read(protocol.OPENING) if protocol.OPENING.exists() else None
    counts, halves = fixed["counts"], ["development", *(["check"] if opening else [])]
    percent = {name: f"{counts[name]} ({counts[name] / counts['shared']:.1%})"
               for name in ("identical", "near", "different")}
    families = len({item.family for item in content.queries})
    lines = [
        "# Results of the retrieval study", "",
        "Written by `python -m evals.retrieval_study write-results`. Do not edit this file by hand.", "",
        "The queries are authored development queries of this project, and nobody outside it has checked them. They are "
        "**not independent**, and their number is small. The README defines every system, measure and rule.", "",
        "## What was frozen", "",
        f"- Protocol: `{fixed['digest']}`, frozen {fixed['frozen_at']}, before any system ran",
        f"- Queries: `{fixed['queries']}`, {len(content.queries)} in {families} families",
        f"- Passages: `{fixed['corpus']}`",
        f"- Choice by the frozen rule: `{choice['choice']}`, frozen {choice['frozen_at']} on the development half. "
        "There is no clear winner, see [the choice](#the-choice)",
        f"- Check half: opened {opening['opened_at']}, once" if opening else "- Check half: closed",
        "- Repeat: a later run of the same system on the same queries, with the number of queries that got the same "
        "ranks. It changes no result", "",
        "## Passages", "",
        *table(["Kind", "Count"], [
            ["Parameters of 1.3.2", str(counts["parameters"]["1.3.2"])],
            ["Parameters of 1.8.0", str(counts["parameters"]["1.8.0"])],
            ["Release notes after 1.3.2, one per group of near copies", str(counts["notes"])],
            ["Parameters documented in both versions", str(counts["shared"])],
            ["of these: identical", percent["identical"]],
            [f"of these: nearly identical, at least {fixed['settings']['near']:.2f} equal words", percent["near"]],
            ["of these: different", percent["different"]],
            ["Parameters documented in one version only", str(counts["one_version"])]])]
    lines += ["## Queries by half", "", *table(["Part", *halves], [
        [name, *(str(fixed["overview"][half].get(name, 0)) for half in halves)]
        for name in fixed["overview"]["development"]])]
    for half in halves:
        queries = content.of(half)
        lines += [f"## {half.capitalize()} half", "",
                  "### With the version filter", "", *system_table(runs, half, True),
                  "### Control without the filter", "", *system_table(runs, half, False),
                  "### Parts of the queries", "", "All needed in the first five, then the mean reciprocal rank.", "",
                  *slice_table(runs, queries, half)]
        if half == "development":
            lines += ["### The same queries without the release notes", "", *system_table(runs, half, True, False)]
    lines += ["## The choice", "",
              f"> {fixed['choice_rule'][0].upper()}{fixed['choice_rule'][1:]}.", "",
              f"The best system on the development half is {choice['best']}. "
              f"A system is clearly worse when {fixed['clearly_worse']}. "
              f"The margin is {scoring.MARGIN:.2f} and the interval covers {scoring.CONFIDENCE:.0%}.", "",
              *table(["System", "Gap to the best", "Interval", "Clearly worse"], [
                  [name, f"{item['gap']:.3f}", f"{item['low']:.3f} to {item['high']:.3f}",
                   "yes" if choice["clearly_worse"][name] else "no"] for name, item in choice["gaps"].items()]),
              "The rule, one system at a time:", "", *steps(choice, runs, content.of("development"))]
    if opening:
        rows = {name: runs[run.key(name, "check", True)]["queries"] for name in scoring.SIMPLICITY}
        gaps = {name: scoring.gap(content.of("check"), rows[name], rows[choice["choice"]])
                for name in scoring.SIMPLICITY if name != choice["choice"]}
        lines += ["On the check half, the gap of every other system over the choice. "
                  "This is a report and changes nothing.", "",
                  *table(["System", "Gap over the choice", "Interval"], [
                      [name, f"{item['gap']:.3f}", f"{item['low']:.3f} to {item['high']:.3f}"]
                      for name, item in gaps.items()])]
    lines += [f"## Every query that got better or worse than with {BASE}", "",
              "First by completeness, then by the rank of the first needed passage. In brackets: the ranks of the "
              f"needed passages before and after. A dash means that the passage is not among the first {rank.DEPTH}.", ""]
    for half in halves:
        lines += changes(runs, content.of(half), half)
    lines += ["## Every query", "", "The rank of each needed passage, with the version filter.", ""]
    rows = []
    for half in halves:
        found = [runs[run.key(name, half, True)] for name in scoring.SIMPLICITY]
        parts = found[0]["slices"]
        rows += [[query.id, half, query.version, parts[query.id]["api"], parts[query.id]["passage"],
                  *(shown(item["queries"][query.id]) for item in found)] for query in content.of(half)]
    lines += table(["Query", "Half", "Version", "API name", "Passage", *scoring.SIMPLICITY], rows)
    return "\n".join(lines).rstrip("\n") + "\n"
