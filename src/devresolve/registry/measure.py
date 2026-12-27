"""Fixed development measurements that need no model, no network and no secret. The gate runs them."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

from devresolve.catalog.schema import digest
from devresolve.contracts import ROOT, RunRecord, new_record

from .source import source_settings

# Every file that the measured systems import or read, so that an edit elsewhere does not make a run look outdated.
# A test compares it with what Python really imports. The catalog and the cases are named by their own digests.
BENCHMARK_SCOPE = (
    "src/devresolve_server/__init__.py", "src/devresolve_server/environment.py", "src/devresolve_server/execution.py",
    "src/devresolve_server/generation_provider.py", "src/devresolve_server/investigation.py", "src/devresolve_server/investigation_policy.py",
    "src/devresolve_server/investigation_schemas.py", "src/devresolve_server/retrieval.py", "src/devresolve_server/sources.py",
    "src/devresolve/__init__.py", "src/devresolve/catalog/__init__.py", "src/devresolve/catalog/files.py",
    "src/devresolve/catalog/loader.py", "src/devresolve/catalog/result.py", "src/devresolve/catalog/schema.py",
    "src/devresolve/checker.py", "src/devresolve/comparison.py", "src/devresolve/compatibility.py",
    "src/devresolve/contracts.py", "src/devresolve/edits.py", "src/devresolve/evidence.py",
    "src/devresolve/other_files.py", "src/devresolve/registry/__init__.py",
    "src/devresolve/registry/measure.py", "src/devresolve/registry/source.py", "src/devresolve/repairs.py",
    "src/devresolve/scanner.py", "src/devresolve/uses.py", "data/corpus.json", "evals/benchmark/__init__.py",
    "evals/benchmark/schema.py", "evals/benchmark/scoring.py", "evals/benchmark/systems.py")
SCANNER_SCOPE = (
    "src/devresolve_server/__init__.py", "src/devresolve_server/sources.py", "src/devresolve/__init__.py",
    "src/devresolve/catalog/__init__.py", "src/devresolve/catalog/files.py", "src/devresolve/catalog/loader.py",
    "src/devresolve/catalog/result.py", "src/devresolve/catalog/schema.py", "src/devresolve/contracts.py",
    "src/devresolve/registry/__init__.py", "src/devresolve/registry/measure.py", "src/devresolve/registry/source.py",
    "src/devresolve/scanner.py", "evals/fixtures/scanner_dev",
    "evals/scanner_dev_eval.py")
OPEN, HELD_BACK, SCANNER = "open-cases", "held-back-pairs", "scanner-calls"
# Written and frozen before the rules of the catalog comparison, and scored once. Now only a regression check.
PAIRS = ROOT / "tests" / "fixtures" / "repairs" / "pairs.json"
RIGHT = ("correct", "correct_abstention")


def share(name: str, part: str, pair: tuple[int, int]) -> dict:
    return {"name": name, "slice": part, "kind": "share", "numerator": pair[0], "denominator": pair[1]}


def benchmark_case(item) -> dict:
    """One scored case. Its values say for every measure whether the case counts, so a total can be recounted."""
    from evals.benchmark.scoring import counts
    values = {name.replace("_", "-"): pair[0] for name, pair in counts([item]).items() if pair[1]}
    right = item.outcome in RIGHT
    return {"case": item.case.id, "family": item.case.family, "outcome": item.outcome.replace("_", "-"),
            "correct": True if right else None if item.outcome in ("undecided", "error") else False,
            "values": {**values, "right": int(right), "error": int(item.error is not None),
                       "kind": item.case.kind.replace("_", "-"), "label": item.case.label.replace("_", "-"),
                       "decision": item.decision, "safety-critical": "yes" if item.case.safety_critical else "no"}}


def benchmark_metrics(scored: list) -> list[dict]:
    from evals.benchmark.scoring import counts, family_status
    parts, families = {"all": scored}, defaultdict(list)
    for item in scored:
        parts.setdefault(f"kind:{item.case.kind.replace('_', '-')}", []).append(item)
        families[item.case.family].append(item)
        if item.case.safety_critical:
            parts.setdefault("safety-critical:yes", []).append(item)
    rows = []
    for part, items in {**parts, **{f"family:{name}": items for name, items in sorted(families.items())}}.items():
        rows += [share(name.replace("_", "-"), part, pair) for name, pair in counts(items).items()]
        rows.append(share("right", part, (sum(item.outcome in RIGHT for item in items), len(items))))
    statuses = [family_status(items) for items in families.values()]
    failed, passed = statuses.count("failed"), statuses.count("passed")
    return [*rows, share("error", "all", (sum(item.error is not None for item in scored), len(scored))),
            share("failed-families", "all", (failed, failed + passed))]


def benchmark(data_name: str, path: Path | None = None, systems: tuple[str, ...] | None = None) -> list[RunRecord]:
    """Benchmark systems on one case file. The name of the file's set goes into every record."""
    from evals.benchmark.schema import CASES, load_cases
    from evals.benchmark.scoring import ask
    from evals.benchmark.systems import SYSTEMS, catalog
    content, settings = load_cases(path or CASES), source_settings(*BENCHMARK_SCOPE)
    records = []
    for name in systems or SYSTEMS:
        scored = [ask(SYSTEMS[name], case) for case in content.cases]
        records.append(new_record(
            command=["python", "-m", "devresolve.registry", "gate"], data_hash=content.digest, seed=None,
            configuration={**settings, "data_name": data_name, "catalog_digest": catalog().digest}, system=name,
            system_type="deterministic", metrics=benchmark_metrics(scored),
            cases=[benchmark_case(item) for item in scored]))
    return records


def scanner() -> list[RunRecord]:
    """The scanner on its authored development calls. The files are read and never run."""
    from devresolve.scanner import scan
    from evals.scanner_dev_eval import EXPECTED, ROOT as FILES
    files = {path.name: sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
             for path in sorted(FILES.glob("*.py"))}
    outcome = scan(FILES)
    found = {(call.path, call.line, call.symbol) for call in outcome.calls if call.resolution == "resolved"}
    cases = [{"case": f"{path}:{line}:{symbol}", "family": path.removesuffix(".py"),
              "outcome": ("found" if key in found else "missed") if key in EXPECTED else "false-call",
              "correct": key in EXPECTED and key in found,
              "values": {"expected-found": int(key in found)} if key in EXPECTED else {}}
             for key in sorted(EXPECTED | found) for path, line, symbol in [key]]
    return [new_record(
        command=["python", "-m", "devresolve.registry", "gate"], seed=None,
        configuration={**source_settings(*SCANNER_SCOPE), "data_name": SCANNER}, system="scanner",
        data_hash=digest([files, sorted(EXPECTED)]), system_type="deterministic", cases=cases,
        metrics=[share("expected-found", "all", (len(found & EXPECTED), len(EXPECTED))),
                 {"name": "false-calls", "kind": "value", "numerator": len(found - EXPECTED), "denominator": 1},
                 {"name": "incomplete-scans", "kind": "value", "numerator": int(outcome.status != "complete"),
                  "denominator": 1}])]


# The key is the name of the data. A new measurement joins the gate by one entry here and its limits in
# evals/gate_limits.json.
SUITES: dict[str, Callable[[], list[RunRecord]]] = {
    OPEN: lambda: benchmark(OPEN),
    HELD_BACK: lambda: benchmark(HELD_BACK, PAIRS, ("checker", "checker-with-comparison", "catalog-comparison")),
    SCANNER: scanner}
