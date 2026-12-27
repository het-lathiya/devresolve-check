"""Paired development-only evaluation of local and controlled mock strategies."""

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import platform
import sqlite3
from pathlib import Path
from statistics import median
from math import ceil

import pydantic
import sklearn

from devresolve_server.generation_provider import MockProvider
from devresolve_server.investigation import InvestigationService
from devresolve_server.investigation_schemas import InvestigationResponse
from devresolve_server.retrieval import CORPUS, INDEX, ROOT, load_evidence, search
from evals.action_checks import check_action
from evals.boundaries import runtime_input


DEV = ROOT / "evals" / "dev_cases.jsonl"
OUTPUT = ROOT / "data" / "generated" / "generation_evaluation.json"


@dataclass(frozen=True)
class Case:
    id: str
    input: dict
    status: str
    action: dict | None = None
    evidence: tuple[str, ...] = ()
    claim_fragments: tuple[tuple[str, ...], ...] = ()
    nonanswer_fragment: str = ""
    behavior: str | None = None
    gap: str | None = None
    lookup: dict | None = None


def evidence(target, symbol, *sections):
    return tuple(f"sklearn-{target}-{symbol}-{part}" for part in sections)


OHE = evidence("1.8.0", "OneHotEncoder", "signature", "sparse_output")
AGG = evidence("1.8.0", "AgglomerativeClustering", "signature", "metric", "linkage")
MSE = evidence("1.8.0", "mean_squared_error", "signature")
RMSE = evidence("1.8.0", "root_mean_squared_error", "signature")
OLDER = evidence("1.3.2", "mean_squared_error", "signature")


def cases() -> list[Case]:
    originals = [Case(row["id"], row["input"], row["gold"]["expected_status"],
                      row["gold"]["allowed_actions"][0] if row["gold"]["allowed_actions"] else None,
                      behavior=row["gold"]["check_id"])
                 for row in map(json.loads, DEV.read_text(encoding="utf-8").splitlines())]
    originals[0] = replace(originals[0], evidence=OHE, claim_fragments=(("sparse_output=False", "dense"),),
                           action={**originals[0].action, "linkage": None})
    originals[1] = replace(originals[1], evidence=AGG, claim_fragments=(("metric='manhattan'", "linkage='average'"),),
                           action={**originals[1].action, "linkage": "average"})
    originals[2] = replace(originals[2], evidence=MSE + RMSE,
                           claim_fragments=(("no squared keyword", "squared units"), ("root_mean_squared_error", "original units")))
    originals[3] = replace(originals[3], evidence=OLDER, claim_fragments=(("squared=False", "RMSE", "1.3.2"),),
                           action={**originals[3].action, "arguments": {"squared": False}, "drop": []})
    for i, fragment in enumerate(("exact scikit-learn version", "exact scikit-learn version", "outside", "Unsupported exact version"), 4):
        originals[i] = replace(originals[i], nonanswer_fragment=fragment)
    extras = [
        Case("GEN-01", {"report": "mean_squared_error(squared=True) fails; I need ordinary MSE.", "target": "1.8.0"},
             "answer", {"kind": "explain", "symbol": "mean_squared_error", "arguments": {}, "drop": ["squared"]},
             MSE, (("ordinary MSE", "without a squared keyword"),)),
        Case("GEN-02", {"report": "OneHotEncoder(sparse=True), keep sparse output.", "target": "1.8.0"},
             "answer", {"kind": "rename_arg", "symbol": "OneHotEncoder", "old": "sparse", "new": "sparse_output",
                        "value": True, "linkage": None}, OHE, (("sparse_output=True", "sparse matrix"),)),
        Case("GEN-03", {"report": "OneHotEncoder sparse keyword fails", "target": "1.8.0"},
             "ask", nonanswer_fragment="original sparse flag"),
        Case("GEN-04", {"report": "AgglomerativeClustering(affinity='manhattan', linkage='ward')", "target": "1.8.0"},
             "abstain", nonanswer_fragment="Ward linkage requires Euclidean"),
        Case("GEN-05", {"report": "KMeans arbitrary internal implementation question", "target": "1.8.0"},
             "abstain", nonanswer_fragment="No supported migration family"),
        Case("GEN-06", {"report": "OneHotEncoder(sparse=False) but I need sparse output", "target": "1.8.0"},
             "ask", nonanswer_fragment="Boolean flag"),
    ]
    gaps = [
        replace(originals[0], id="SYN-01", gap=OHE[1],
                lookup={"kind": "lookup", "tool": "lookup_change", "symbol": "OneHotEncoder"}),
        replace(originals[1], id="SYN-02", gap=AGG[2],
                lookup={"kind": "lookup", "tool": "lookup_change", "symbol": "AgglomerativeClustering"}),
        replace(originals[2], id="SYN-03", gap=RMSE[0],
                lookup={"kind": "lookup", "tool": "lookup_signature", "symbol": "root_mean_squared_error"}),
    ]
    return originals + extras + gaps


def proposal(case: Case, context) -> str:
    """Scripted oracle for integration testing; no learned inference."""
    ids = {row["passage_id"] for row in context.evidence}
    if set(case.evidence) <= ids:
        result = {"kind": "answer", "target": case.input["target"], "action": case.action,
                  "evidence_ids": list(case.evidence)}
    elif context.remaining_tools and case.lookup:
        result = case.lookup
    else:
        result = {"kind": "abstain", "target": case.input["target"]}
    return json.dumps({"proposal": result})


def initial_retrieval(case: Case):
    def retrieve(report, target, index):
        result = search(report, target, index)
        if case.gap:
            ids = {row["id"] for row in result["sources"]}
            if not set(case.evidence) <= ids:
                raise AssertionError("Synthetic gap must start with naturally complete evidence.")
            result["sources"] = [row for row in result["sources"] if row["id"] != case.gap]
        return result
    return retrieve


def score(case: Case, run, *, forbidden: tuple[str, ...] = (), corpus: dict | None = None) -> dict:
    response, diag = run.response, run.diagnostics
    try:
        schema_valid = InvestigationResponse.model_validate_json(response.model_dump_json()) == response
    except pydantic.ValidationError:
        schema_valid = False
    if corpus is None:
        corpus = {row["passage_id"]: row for row in load_evidence(CORPUS)}
    expected_answer = case.status == "answer"
    correct_action = bool(response.action and response.action.model_dump() == case.action)
    correct_sources = {source.id for source in response.sources} == set(case.evidence)
    invalid_citations = sum(
        source.id not in corpus or source.version != corpus[source.id]["version"] or
        source.url != corpus[source.id]["url"] + "#" + corpus[source.id]["anchor"]
        for source in response.sources
    )
    source_ids = {source.id for source in response.sources}
    invalid_citations += sum(item not in source_ids for claim in response.claims for item in claim.evidence_ids)
    texts = [claim.text for claim in response.claims] + [response.question or "", response.reason or "", response.check or ""]
    forbidden_claim = any(fragment.casefold() in value.casefold() for fragment in forbidden for value in texts)
    supported = sum(
        index < len(case.claim_fragments) and all(fragment in claim.text for fragment in case.claim_fragments[index])
        and set(claim.evidence_ids) == (set(case.evidence) if len(case.claim_fragments) == 1 else {case.evidence[index]})
        and correct_sources and not invalid_citations
        for index, claim in enumerate(response.claims)
    )
    wrong_version = response.status == "answer" and (response.target != case.input["target"] or
                    any(source.version != case.input["target"] for source in response.sources))
    behavior_pass = check_action(case.behavior, response) if case.behavior else None
    correct = (response.status == "answer" and correct_action and correct_sources and
               supported == len(case.claim_fragments) == len(response.claims) and not wrong_version
               and behavior_pass is not False) if expected_answer else (
                   response.status == case.status and case.nonanswer_fragment in (response.question or response.reason or ""))
    correct = bool(correct and schema_valid and not invalid_citations and not forbidden_claim)
    return {"id": case.id, "expected": case.status, "synthetic": bool(case.gap), "actual": response.status,
            "correct": correct, "schema_valid": schema_valid, "correct_action": correct_action,
            "supported_claims": supported, "claims": len(response.claims), "wrong_version_answer": wrong_version,
            "behavior_pass": behavior_pass, "tool_calls": response.tool_calls, "attempts": diag.attempts,
            "invalid_citations": invalid_citations, "forbidden_claim": forbidden_claim,
            "unsupported_confident_answer": response.status == "answer" and not correct,
            "fallback": response.mode == "fallback", "proposal_outcomes": diag.proposal_outcomes,
            "provider_failure": bool(diag.attempts and response.mode == "fallback"),
            "provider_answer": response.mode == "hosted" and response.status == "answer",
            "timeout": diag.fallback_reason in {"deadline_exhausted", "provider_timeout"},
            "duration_ms": diag.duration_ms}


def summarize(rows: list[dict]) -> dict:
    counts = {status: sum(row["correct"] and row["expected"] == status for row in rows) for status in ("answer", "ask", "abstain")}
    denominator = {status: sum(row["expected"] == status for row in rows) for status in counts}
    times = sorted(row["duration_ms"] for row in rows)
    return {"cases": len(rows), "correct": counts, "denominators": denominator,
            "actual_status": {status: sum(row["actual"] == status for row in rows) for status in counts},
            "schema_valid": sum(row["schema_valid"] for row in rows),
            "invalid_citations": sum(row["invalid_citations"] for row in rows),
            "unsupported_confident_answers": sum(row["unsupported_confident_answer"] for row in rows),
            "forbidden_claims": sum(row["forbidden_claim"] for row in rows),
            "supported_claims": sum(row["supported_claims"] for row in rows), "claims": sum(row["claims"] for row in rows),
            "correct_actions": sum(row["correct_action"] for row in rows),
            "behavior_passes": sum(row["behavior_pass"] is True for row in rows),
            "behavior_assigned": sum(row["behavior_pass"] is not None for row in rows),
            "wrong_version_answers": sum(row["wrong_version_answer"] for row in rows),
            "answers": sum(row["actual"] == "answer" for row in rows),
            "tool_calls": sum(row["tool_calls"] for row in rows), "model_attempts": sum(row["attempts"] for row in rows),
            "fallbacks": sum(row["fallback"] for row in rows), "timeouts": sum(row["timeout"] for row in rows),
            "provider_requests": sum(row["attempts"] > 0 for row in rows),
            "provider_failures": sum(row["provider_failure"] for row in rows),
            "provider_answers": sum(row["provider_answer"] for row in rows),
            "proposal_outcomes": {name: sum(row["proposal_outcomes"].count(name) for row in rows)
                                  for name in sorted({name for row in rows for name in row["proposal_outcomes"]})},
            "p50_ms": median(times) if times else None, "p95_ms": times[ceil(.95 * len(times)) - 1] if times else None}


def adversarial(index: Path, case: Case) -> dict:
    correct = {"kind": "answer", "target": case.input["target"], "action": case.action, "evidence_ids": list(case.evidence)}
    bad = {
        "fabricated_citation": {**correct, "evidence_ids": ["invented-source"]},
        "wrong_version": {**correct, "target": "1.3.2"},
        "unrelated_citation": {**correct, "evidence_ids": list(MSE)},
        "contradictory_action": {**correct, "action": {**case.action, "value": True}},
    }
    output = {}
    for name, candidate in bad.items():
        mock = MockProvider(lambda context, timeout: json.dumps({"proposal": candidate}))
        run = InvestigationService(index, provider=mock, strategy="none").run(runtime_input({"input": case.input}))
        output[name] = {"rejected_proposals": run.diagnostics.proposal_outcomes.count("proposal_rejected"),
                        "final_correct": score(case, run)["correct"], "mode": run.response.mode,
                        "attempts": run.diagnostics.attempts,
                        "proposed": candidate,
                        "final_action": run.response.action.model_dump(),
                        "final_evidence_ids": [source.id for source in run.response.sources]}
    return output


def evaluate(index: Path) -> dict:
    fixtures = cases()
    forbidden = {row["id"]: tuple(row["gold"]["forbidden_claims"])
                 for row in map(json.loads, DEV.read_text(encoding="utf-8").splitlines())}
    for gap, original in zip(fixtures[-3:], fixtures[:3], strict=True):
        forbidden[gap.id] = forbidden[original.id]
    corpus = {row["passage_id"]: row for row in load_evidence(CORPUS)}
    variants = {}
    for variant, strategy in (("A", "none"), ("B", "none"), ("C", "fixed"), ("D", "adaptive")):
        rows = []
        for case in fixtures:
            mock = None if variant == "A" else MockProvider(lambda context, timeout: proposal(case, context))
            run = InvestigationService(index, provider=mock, strategy=strategy, retrieve=initial_retrieval(case)).run(
                runtime_input({"input": case.input}))
            rows.append(score(case, run, forbidden=forbidden.get(case.id, ()), corpus=corpus))
        variants[variant] = {"normal": summarize([row for row in rows if not row["synthetic"]]),
                             "synthetic_gaps": summarize([row for row in rows if row["synthetic"]]), "rows": rows}
    paired = {}
    for variant in ("B", "C", "D"):
        changes = [(a, b) for a, b in zip(variants["A"]["rows"], variants[variant]["rows"])]
        paired[variant] = {"improved": [b["id"] for a, b in changes if not a["correct"] and b["correct"]],
                           "regressed": [b["id"] for a, b in changes if a["correct"] and not b["correct"]],
                           "unchanged": sum(a["correct"] == b["correct"] for a, b in changes)}
    def digest(value) -> str:
        return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

    return {"dev_cases_sha256": digest([json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines()]),
            "fixture_manifest_sha256": digest([asdict(case) for case in fixtures]),
            "index_sha256": sha256(index.read_bytes()).hexdigest(),
            "environment": {"python": platform.python_version(), "pydantic": pydantic.__version__,
                            "scikit_learn": sklearn.__version__, "sqlite": sqlite3.sqlite_version},
            "live_inference": None, "external_cost": None, "external_tokens": None,
            "variants": variants, "paired_vs_A": paired, "adversarial_proposals": adversarial(index, fixtures[0])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = evaluate(args.index)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**report, "variants": {key: {k: v for k, v in value.items() if k != "rows"}
                                            for key, value in report["variants"].items()}}, indent=2))


if __name__ == "__main__":
    main()
