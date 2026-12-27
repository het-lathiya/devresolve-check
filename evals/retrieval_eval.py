"""Frozen authored retrieval evaluation. The unfiltered control exists only here."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import statistics
import subprocess
import sys
from time import perf_counter_ns

from devresolve_server.ml_data import canonical_digest
from devresolve_server.module_routing import route, trusted_metadata
from devresolve_server.retrieval import (CORPUS, INDEX, MAX_REPORT_LENGTH, MAX_TERMS, STOP_WORDS,
                                   TOP_K, _search, exact_symbols, load_evidence, search)
from devresolve_server.sources import SYMBOL_MODULES, TARGETS


EVALS = Path(__file__).resolve().parent
OUTPUT = INDEX.with_name("retrieval_evaluation.json")


def load_protocol() -> tuple[list[dict], dict, dict]:
    cases = json.loads((EVALS / "retrieval_cases.json").read_text(encoding="utf-8"))
    protocol = json.loads((EVALS / "retrieval_protocol.json").read_text(encoding="utf-8"))
    passages = load_evidence(CORPUS)
    evidence = {row["passage_id"]: row for row in passages}
    if (canonical_digest(cases) != protocol["cases_digest"] or
            canonical_digest(passages) != protocol["corpus_digest"] or
            canonical_digest(SYMBOL_MODULES) != protocol["symbol_dictionary_digest"] or
            canonical_digest({key: value for key, value in protocol.items() if key != "protocol_digest"}) != protocol["protocol_digest"] or
            sorted(STOP_WORDS) != protocol["stop_words"] or MAX_TERMS != protocol["max_terms"] or
            MAX_REPORT_LENGTH != protocol["max_report_length"] or TOP_K != protocol["top_k"] or
            tuple(protocol["targets"]) != TARGETS or len(passages) != protocol["passages"] or
            len({row["source_id"] for row in passages}) != protocol["sources"]):
        raise ValueError("Frozen retrieval protocol differs from the corpus, cases or configuration.")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate retrieval evaluation ID.")
    answerable = [case for case in cases if case["expected_status"] == "retrieved"]
    if len(answerable) != protocol["primary_count"] or len(cases) - len(answerable) != protocol["safety_count"]:
        raise ValueError("Unexpected evaluation denominator.")
    for case in cases:
        if set(case["input"]) != {"report", "target"}:
            raise ValueError("Only report and target may enter retrieval.")
        if case["expected_status"] == "retrieved":
            relevant = set(case["relevant"])
            if not case["evidence_sets"] or any(not group or not set(group).issubset(relevant) for group in case["evidence_sets"]):
                raise ValueError(f"Invalid sufficient evidence set for {case['id']}.")
            if any(key not in evidence or evidence[key]["version"] != case["input"]["target"] for key in relevant):
                raise ValueError(f"Relevance judgment crosses an exact version: {case['id']}.")
        elif case["evidence_sets"] or case["relevant"] or case["expected_status"] not in {"ask", "abstain"}:
            raise ValueError(f"Invalid safety fixture: {case['id']}.")
    return cases, protocol, evidence


def verified_model(protocol: dict) -> dict | None:
    metadata = trusted_metadata()
    config = protocol["classifier_configuration"]
    if (metadata is None or metadata.get("identity") != protocol["classifier_identity"] or
            metadata.get("dataset_digest") != protocol["classifier_dataset_digest"] or
            metadata.get("split_digest") != protocol["classifier_split_digest"] or
            metadata.get("configuration") != {key: config[key] for key in ("name", "family", "feature", "C")}):
        return None
    return metadata


def frozen_predictor(protocol: dict):
    def predict(report: str) -> dict:
        prediction = route(report, use_model=True)
        if prediction.get("model_identity") != protocol["classifier_identity"] or prediction.get("method") != "logistic":
            return {"module": None, "model_available": False, "model_identity": None}
        return prediction
    return predict


def retrieve_case(case: dict, variant: str, index: Path, predictor=None) -> dict:
    # Never pass IDs, relevance labels, sufficient sets, family or expected status into search.
    report, target = case["input"]["report"], case["input"]["target"]
    if variant == "A":
        return _search(report, target, index, filter_target=False)
    if variant == "B":
        return search(report, target, index)
    if variant == "C" and predictor is not None:
        return search(report, target, index, module_predictor=predictor)
    raise ValueError("Unknown or unavailable evaluation variant.")


def score_case(case: dict, result: dict) -> dict:
    sources = result["sources"][:TOP_K]
    target = case["input"]["target"]
    relevant = set(case["relevant"])
    valid = {row["id"] for row in sources if row["version"] == target}
    ranks = {row["id"]: rank for rank, row in enumerate(sources, 1) if row["version"] == target and row["id"] in relevant}
    wrong = sum(row["version"] != target for row in sources)
    return {"id": case["id"], "target": target, "family": case["family"], "module": case["module"],
            "explicit_symbol": bool(exact_symbols(case["input"]["report"])), "status": result["status"],
            "hit": bool(ranks), "reciprocal_rank": 1 / min(ranks.values()) if ranks else 0.0,
            "complete": any(set(group).issubset(valid) for group in case["evidence_sets"]),
            "relevant_count": len(ranks), "relevant_ranks": ranks,
            "missing_by_group": [sorted(set(group) - valid) for group in case["evidence_sets"]],
            "wrong_version_passages": wrong, "wrong_version_query": bool(wrong), "empty": not sources,
            "returned": [{key: row[key] for key in ("id", "version", "rank", "source_id", "url")} for row in sources],
            "diagnostics": result.get("diagnostics", {})}


def summarize(rows: list[dict]) -> dict:
    count = len(rows)
    hits = sum(row["hit"] for row in rows)
    complete = sum(row["complete"] for row in rows)
    reciprocal = sum(row["reciprocal_rank"] for row in rows)
    return {"queries": count, "hit_count": hits, "hit_at_5": hits / count if count else None,
            "mrr_at_5": reciprocal / count if count else None, "reciprocal_rank_sum": reciprocal,
            "complete_count": complete, "complete_at_5": complete / count if count else None,
            "wrong_version_passages": sum(row["wrong_version_passages"] for row in rows),
            "wrong_version_queries": sum(row["wrong_version_query"] for row in rows),
            "empty_results": sum(row["empty"] for row in rows)}


def slices(rows: list[dict]) -> dict:
    return {"explicit_symbol": summarize([row for row in rows if row["explicit_symbol"]]),
            "no_symbol": summarize([row for row in rows if not row["explicit_symbol"]]),
            **{target: summarize([row for row in rows if row["target"] == target]) for target in TARGETS},
            **{module: summarize([row for row in rows if row["module"] == module]) for module in sorted(set(SYMBOL_MODULES.values()))}}


def compare(baseline: list[dict], assisted: list[dict]) -> dict:
    changes = []
    for before, after in zip(baseline, assisted, strict=True):
        if before["id"] != after["id"]:
            raise ValueError("Variant query order differs.")
        keys = ("complete", "hit", "reciprocal_rank", "relevant_count")
        old = tuple(before[key] for key in keys)
        new = tuple(after[key] for key in keys)
        changes.append({"id": before["id"], "effect": "improved" if new > old else "regressed" if new < old else "unchanged",
                        "ranking_changed": before["returned"] != after["returned"],
                        "gained": sorted(set(after["relevant_ranks"]) - set(before["relevant_ranks"])),
                        "lost": sorted(set(before["relevant_ranks"]) - set(after["relevant_ranks"])),
                        "before_ranks": before["relevant_ranks"], "after_ranks": after["relevant_ranks"],
                        "before_order": [row["id"] for row in before["returned"]], "after_order": [row["id"] for row in after["returned"]],
                        "predicted_module": after["diagnostics"].get("predicted_module"),
                        "preference_applied": after["diagnostics"].get("preference_applied", False)})
    return {"improved": sum(row["effect"] == "improved" for row in changes),
            "regressed": sum(row["effect"] == "regressed" for row in changes),
            "unchanged": sum(row["effect"] == "unchanged" for row in changes),
            "ranking_changed": sum(row["ranking_changed"] for row in changes), "per_query": changes}


def verify_links(result: dict, evidence: dict) -> None:
    for row in result["sources"]:
        original = evidence[row["id"]]
        if (row["source_id"] != original["source_id"] or row["version"] != original["version"] or
                row["symbol"] != original["symbol"] or row["module"] != original["module"] or
                row["section"] != original["section"] or row["canonical_url"] != original["url"] or
                row["anchor"] != original["anchor"] or row["url"] != original["url"] + "#" + original["anchor"] or
                row["historical_version"] != original["historical_version"] or row["text"] != original["text"]):
            raise ValueError(f"Returned evidence provenance differs for {row['id']}.")


def latency(values: list[float]) -> dict:
    ordered = sorted(values)
    return {"requests": len(values), "p50_ms": statistics.median(values) if values else None,
            "p95_ms": ordered[math.ceil(0.95 * len(values)) - 1] if values else None}


def cold_request(variant: str, index: Path) -> dict:
    started = perf_counter_ns()
    process = subprocess.run([sys.executable, "-m", "evals.retrieval_eval", "--index", str(index), "--cold", variant],
                             capture_output=True, text=True, check=True)
    elapsed = (perf_counter_ns() - started) / 1_000_000
    return {"fresh_process_ms": elapsed, **json.loads(process.stdout)}


def run_evaluation(index: Path, lexical_only: bool = False, *, cold: bool = True) -> dict:
    cases, protocol, evidence = load_protocol()
    answerable = [case for case in cases if case["expected_status"] == "retrieved"]
    safety = [case for case in cases if case["expected_status"] != "retrieved"]
    check_start = perf_counter_ns()
    metadata = None if lexical_only else verified_model(protocol)
    metadata_check_ms = (perf_counter_ns() - check_start) / 1_000_000
    predictor = frozen_predictor(protocol) if metadata else None
    variants = ("A", "B", "C") if predictor else ("A", "B")
    results = {}
    for variant in variants:
        per_query, warm, warm_no_symbol = [], [], []
        safety_results = []
        first_pass_ms = []
        for case in answerable:
            start = perf_counter_ns()
            response = retrieve_case(case, variant, index, predictor)
            first_pass_ms.append((perf_counter_ns() - start) / 1_000_000)
            verify_links(response, evidence)
            row = score_case(case, response)
            per_query.append(row)
            if variant != "A" and row["wrong_version_passages"]:
                raise ValueError("Safe filtered retrieval returned wrong-version evidence.")
            for _ in range(protocol["warm_repetitions"]):
                start = perf_counter_ns()
                repeated = retrieve_case(case, variant, index, predictor)
                elapsed = (perf_counter_ns() - start) / 1_000_000
                if repeated != response:
                    raise ValueError(f"Non-deterministic retrieval for {case['id']} ({variant}).")
                warm.append(elapsed)
                if not row["explicit_symbol"]:
                    warm_no_symbol.append(elapsed)
        if variant != "A":
            for case in safety:
                response = retrieve_case(case, variant, index, predictor)
                if response["status"] != case["expected_status"] or response["sources"]:
                    raise ValueError(f"Safety case failed: {case['id']} ({variant}).")
                safety_results.append({"id": case["id"], "expected": case["expected_status"], "actual": response["status"], "sources": 0})
        if variant == "C" and any(row["diagnostics"].get("preference_eligible") and not row["diagnostics"].get("model_available") for row in per_query):
            raise ValueError("The frozen model became unavailable during the paired evaluation.")
        results[variant] = {"overall": summarize(per_query), "slices": slices(per_query), "per_query": per_query,
                            "safety": safety_results, "latency": {"warm": latency(warm), "warm_no_symbol": latency(warm_no_symbol),
                            "first_pass": latency(first_pass_ms), "cold": cold_request(variant, index) if cold else None}}
    fallback = []
    for case in cases:
        baseline = retrieve_case(case, "B", index)
        missing = search(case["input"]["report"], case["input"]["target"], index,
                         module_predictor=lambda _: {"model_available": False, "module": None})
        if missing["status"] != baseline["status"] or missing["sources"] != baseline["sources"]:
            raise ValueError(f"Unavailable-model fallback differs for {case['id']}.")
        fallback.append(case["id"])
    return {"protocol_digest": protocol["protocol_digest"], "corpus_digest": protocol["corpus_digest"],
            "cases_digest": protocol["cases_digest"], "index_sha256": sha256(index.read_bytes()).hexdigest(),
            "index_matches_frozen_bytes": sha256(index.read_bytes()).hexdigest() == protocol["index_sha256"],
            "environment": {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version, "os": platform.platform(),
                            "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()), "logical_cpus": os.cpu_count()},
            "model": {"available": bool(metadata), "identity": metadata["identity"] if metadata else None,
                      "artifact_sha256": metadata["sha256"] if metadata else None, "metadata_check_ms": metadata_check_ms,
                      "configuration": metadata["configuration"] if metadata else None},
            "variants": results, "comparison_C_B": compare(results["B"]["per_query"], results["C"]["per_query"]) if predictor else None,
            "missing_model_fallback_cases": len(fallback)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--cold", choices=("A", "B", "C"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.cold:
            cases, protocol, _ = load_protocol()
            predictor = frozen_predictor(protocol) if args.cold == "C" and verified_model(protocol) else None
            case = next(case for case in cases if case["id"] == protocol["cold_query"])
            started = perf_counter_ns()
            response = retrieve_case(case, args.cold, args.index, predictor)
            print(json.dumps({"query_id": case["id"], "request_ms": (perf_counter_ns() - started) / 1_000_000,
                              "model_available": response.get("diagnostics", {}).get("model_available")}))
            return 0
        report = run_evaluation(args.index, args.lexical_only)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"index_sha256": report["index_sha256"], "model": report["model"],
                          "variants": {name: result["overall"] for name, result in report["variants"].items()},
                          "comparison_C_B": {key: value for key, value in report["comparison_C_B"].items() if key != "per_query"} if report["comparison_C_B"] else None,
                          "fallback_cases": report["missing_model_fallback_cases"]}, indent=2))
        return 0
    except (OSError, ValueError, sqlite3.Error, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
