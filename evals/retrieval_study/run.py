"""Run one system on one half, measure it and keep what the results page and the record need."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
import statistics
import sys
from time import perf_counter
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import digest
from devresolve.contracts import RunRecord, new_record
from devresolve.registry.source import source_settings

from . import models, protocol as frozen_protocol, rank, scoring
from .corpus import Passage, applies, corpus_digest, load, shared_relations
from .queries import Query, slices

SYSTEMS = scoring.SIMPLICITY
REPEATS = 1
MEASURED = ("latency_median_ms", "latency_p95_ms", "peak_memory_mib")
# Every file that a run imports or reads, and no other. A test compares it with the modules that are really loaded.
# The results page and the choice are made later and are not listed.
SCOPE = ("src/devresolve/__init__.py", "src/devresolve/catalog/__init__.py", "src/devresolve/catalog/files.py",
         "src/devresolve/catalog/schema.py", "src/devresolve/contracts.py",
         "src/devresolve/inventory/__init__.py", "src/devresolve/inventory/environment.py",
         "src/devresolve/registry/__init__.py", "src/devresolve/registry/source.py",
         *(f"evals/retrieval_study/{name}" for name in (
             "__init__.py", "__main__.py", "corpus.py", "models.json", "models.py", "protocol.json", "protocol.py",
             "queries.json", "queries.py", "rank.py", "run.py", "scoring.py")))


def peak_memory() -> float:
    """The largest memory of this process so far, in MiB."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        *((name, ctypes.c_size_t) for name in (
                            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage",
                            "PeakPagefileUsage"))]
        counters, kernel = Counters(), ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        size = ctypes.sizeof(counters)
        if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), size):
            raise OSError("The memory of the process could not be read.")
        return counters.PeakWorkingSetSize / 2**20
    import resource

    used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return used / (2**20 if sys.platform == "darwin" else 2**10)


def build(system: str, passages: Sequence[Passage], filtered: bool) -> rank.Search:
    """Put one system together. Only the systems with a model load one."""
    if system == "bm25":
        return rank.bm25_search(passages, filtered)
    dense = models.dense_search(passages, models.Embedder(), filtered)
    if system == "dense":
        return dense
    fusion = rank.fusion_search(rank.bm25_search(passages, filtered), dense)
    if system == "fusion":
        return fusion
    return rank.rerank_search(fusion, {item.id: item.content for item in passages}, models.Reranker().score)


def evaluate(queries: Sequence[Query], passages: Sequence[Passage], search: rank.Search,
             repeats: int = REPEATS) -> tuple[dict[str, dict], list[float]]:
    """Rank every question once to warm up, then again with a clock. Both must agree."""
    allowed = {version: {item.id for item in passages if applies(item, version)}
               for version in {query.version for query in queries}}
    first = {query.id: search(query.text, query.version) for query in queries}
    times = []
    for _ in range(repeats):
        for query in queries:
            started = perf_counter()
            again = search(query.text, query.version)
            times.append(1000 * (perf_counter() - started))
            if [item for item, _ in again] != [item for item, _ in first[query.id]]:
                raise frozen_protocol.ProtocolError(f"{query.id} was ranked differently on a repeat.")
    return {query.id: scoring.measure(query, [item for item, _ in first[query.id]], allowed[query.version])
            for query in queries}, times


def percentile(values: Sequence[float], share: float) -> float:
    return sorted(values)[math.ceil(share * len(values)) - 1]


def model_settings(system: str) -> dict[str, Any]:
    """The names, revisions and hashes of the models that a system uses."""
    found: dict[str, Any] = {}
    for role, prefix in (("embedder", "model"), ("reranker", "reranker"))[:{"bm25": 0, "rerank": 2}.get(system, 1)]:
        model = models.pinned(role)
        found |= {f"{prefix}_id": model["id"], f"{prefix}_revision": model["revision"],
                  f"{prefix}_hash": model["files"]["model.safetensors"], f"{prefix}_licence": model["licence"]}
    return found


def record(name: str, system: str, half: str, filtered: bool, content: dict[str, Any], queries: Sequence[Query],
           parts: dict[str, dict[str, str]], command: Sequence[str]) -> RunRecord:
    """The shared record. Every mean can be computed again from the values of the cases."""
    rows = content["queries"]
    cases = [{"case": query.id, "family": query.family, "correct": rows[query.id]["complete"],
              "outcome": "all-needed" if rows[query.id]["complete"] else "not-all-needed",
              "values": {"complete-at-5": int(rows[query.id]["complete"]),
                         "reciprocal-rank": rows[query.id]["reciprocal_rank"],
                         "wrong-version": rows[query.id]["wrong_version"], **parts[query.id],
                         "ranks": ",".join(str(item) for item in rows[query.id]["ranks"]),
                         "top": " ".join(rows[query.id]["top"])}} for query in queries]
    metrics = [{"name": label.replace("_", "-"), "kind": "value", "numerator": content[label], "denominator": 1}
               for label in MEASURED]
    chosen = {"all": cases}
    for case in cases:
        for key in ("half", "api", "passage", "number"):
            chosen.setdefault(f"{key}:{case['values'][key]}", []).append(case)
    for label, items in chosen.items():
        for metric, kind in (("complete-at-5", "share"), ("reciprocal-rank", "mean"), ("wrong-version", "mean")):
            metrics.append({"name": metric, "slice": label, "kind": kind, "denominator": len(items),
                            "numerator": sum(item["values"][metric] for item in items)})
    return new_record(
        command=list(command), data_hash=digest([content["query_digest"], content["corpus"], half]),
        configuration={**source_settings(*SCOPE), "corpus": content["corpus"], "half": half, "version_filter": filtered,
                       "k1": rank.K1, "b": rank.B, "fusion_k": rank.FUSION_K, "depth": rank.DEPTH,
                       "candidates": rank.CANDIDATES, "threads": models.THREADS, "repeats": REPEATS,
                       **model_settings(system)},
        seed=None, system=name, system_type="deterministic" if system == "bm25" else "local_model",
        metrics=metrics, cases=cases)


def saved() -> dict[str, Any]:
    if not frozen_protocol.RESULTS.exists():
        return {"runs": {}}
    return json.loads(frozen_protocol.RESULTS.read_text(encoding="utf-8"))


def key(system: str, half: str, filtered: bool, notes: bool = True) -> str:
    return "/".join((half, system if filtered else f"{system}-unfiltered", "all" if notes else "parameters-only"))


def run(system: str, half: str, filtered: bool = True, notes: bool = True, repeat: bool = False,
        command: Sequence[str] = ()) -> tuple[RunRecord, dict[str, Any]]:
    """Score a system. A run on the check half needs the opening, and its result is never replaced.

    After the choice the development results are final too. A repeat is stored beside the first result.
    """
    protocol, content = frozen_protocol.frozen()
    if half == "check":
        frozen_protocol.opened(protocol)
        if not notes:
            raise frozen_protocol.ProtocolError("The check half is scored on the final passages only.")
    place = key(system, half, filtered, notes)
    before = saved()["runs"].get(place)
    if before and not repeat and (half == "check" or frozen_protocol.CHOICE.exists()):
        raise frozen_protocol.ProtocolError(f"{place} is scored already. Use --repeat to run it again.")
    if repeat and not before:
        raise frozen_protocol.ProtocolError(f"{place} has no saved result to repeat.")
    passages = load(protocol["corpus"])
    relations = shared_relations(passages)
    if not notes:
        passages = [item for item in passages if item.kind == "parameter"]
    chosen = content.of(half)
    rows, times = evaluate(chosen, passages, build(system, passages, filtered))
    result = {"query_digest": content.digest, "corpus": corpus_digest(passages), "queries": rows,
              "latency_median_ms": round(statistics.median(times), 2),
              "latency_p95_ms": round(percentile(times, 0.95), 2), "peak_memory_mib": round(peak_memory(), 1)}
    result["slices"] = {item.id: slices(item, relations) for item in chosen}
    name = system if filtered else f"{system}-unfiltered"
    made = record(name, system, half, filtered, result, chosen, result["slices"], command)
    result = {"run_id": made.run_id, "time": made.time, **result}
    # Read again at the end, so that a run that finished in the meantime is kept.
    everything = saved()
    if repeat:
        same = sum(before["queries"][item]["top"] == rows[item]["top"] and before["queries"][item]["ranks"] ==
                   rows[item]["ranks"] for item in rows)
        short = {"same": same, "of": len(rows)}
        everything["runs"][place]["repeat"] = {
            "run_id": made.run_id, "time": made.time, **short, **{label: result[label] for label in MEASURED}}
    else:
        short = {"complete": sum(row["complete"] for row in rows.values()), "of": len(rows)}
        everything["runs"][place] = result
    everything["runs"] = dict(sorted(everything["runs"].items()))
    replace_file(frozen_protocol.RESULTS, (json.dumps(everything, indent=1) + "\n").encode("ascii"))
    return made, short
