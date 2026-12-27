"""Offline index builder and search command."""

import argparse
import json
from pathlib import Path
import sqlite3

from .retrieval import CORPUS, INDEX, build_index, load_evidence, search


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build the index from local evidence")
    build.add_argument("--source", type=Path, default=CORPUS)
    validate = commands.add_parser("validate", help="Validate the local source manifest")
    validate.add_argument("--source", type=Path, default=CORPUS)
    lookup = commands.add_parser("search", help="Retrieve evidence for an exact target")
    lookup.add_argument("report")
    lookup.add_argument("--target")
    investigate = commands.add_parser("investigate", help="Return a structured grounded investigation")
    investigate.add_argument("report")
    investigate.add_argument("--target")
    investigate.add_argument("--prior")
    investigate.add_argument("--strategy", choices=("none", "fixed", "adaptive"), default="fixed")
    scan_command = commands.add_parser("scan", help="Statically inspect supported calls in a local Python repository")
    scan_command.add_argument("root", type=Path)
    scan_command.add_argument("--max-files", type=int, default=500)
    scan_command.add_argument("--max-file-bytes", type=int, default=262144)
    scan_command.add_argument("--max-total-bytes", type=int, default=16777216)
    scan_command.add_argument("--max-depth", type=int, default=20)
    scan_command.add_argument("--max-nodes", type=int, default=20000)
    scan_command.add_argument("--max-entries", type=int, default=5000)
    scan_command.add_argument("--max-calls", type=int, default=5000)
    scan_command.add_argument("--max-diagnostics", type=int, default=100)
    compatibility = commands.add_parser("compatibility", help="Review scanned calls against exact versions")
    compatibility.add_argument("root", type=Path)
    compatibility.add_argument("--prior")
    compatibility.add_argument("--target")
    comparison = commands.add_parser("compare", help="Compare two explicit local Python snapshots")
    comparison.add_argument("before", type=Path)
    comparison.add_argument("after", type=Path)
    comparison.add_argument("--prior")
    comparison.add_argument("--target")
    report_command = commands.add_parser("report", help="Export a versioned local migration report")
    report_command.add_argument("--sample", action="store_true")
    report_command.add_argument("--root", type=Path)
    report_command.add_argument("--before", type=Path)
    report_command.add_argument("--after", type=Path)
    report_command.add_argument("--prior")
    report_command.add_argument("--target")
    report_command.add_argument("--output-dir", type=Path)
    review_command = commands.add_parser("review", help="Conduct a transient human migration review")
    review_command.add_argument("--sample", action="store_true")
    review_command.add_argument("--report", type=Path)
    review_command.add_argument("--engine", choices=("loop", "graph"), default="loop")
    review_command.add_argument("--scripted-demo", action="store_true")
    review_command.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "build":
            count = build_index(args.source, args.index)
            print(f"Indexed {count} passages into {args.index}")
        elif args.command == "validate":
            print(f"Validated {len(load_evidence(args.source))} passages")
        elif args.command == "search":
            print(json.dumps(search(args.report, args.target, args.index), indent=2))
        elif args.command == "scan":
            from dataclasses import asdict
            from devresolve.scanner import ScanLimits, scan
            limits = ScanLimits(**{name: getattr(args, name) for name in ScanLimits.__dataclass_fields__})
            result = scan(args.root, limits)
            print(json.dumps(asdict(result), indent=2))
            return 0 if result.status == "complete" else 1
        elif args.command == "compatibility":
            from dataclasses import asdict
            from devresolve.scanner import scan
            from devresolve.compatibility import CompatibilityReviewer
            result = scan(args.root)
            reviewer = CompatibilityReviewer(args.index)
            findings = [reviewer.review(call, args.prior, args.target).model_dump(mode="json") for call in result.calls]
            print(json.dumps({"scan": asdict(result), "findings": findings}, indent=2))
            return 0 if result.status == "complete" else 1
        elif args.command == "compare":
            from dataclasses import asdict
            from devresolve.comparison import compare
            from devresolve.compatibility import CompatibilityReviewer
            result = compare(args.before, args.after, args.prior, args.target, CompatibilityReviewer(args.index))
            print(json.dumps({"status": result.status, "before": asdict(result.before),
                              "after": asdict(result.after),
                              "findings": [finding.model_dump(mode="json") for finding in result.findings]}, indent=2))
            return 0 if result.status == "complete" else 1
        elif args.command == "report":
            from devresolve.reports import ROOT, SAMPLE_ROOT, export_report, generate_report, sample_report
            inputs = [path for path in (args.root, args.before, args.after) if path is not None]
            output = args.output_dir or ROOT / "data/generated/migration-review"
            if args.sample:
                if inputs or args.prior is not None or args.target is not None:
                    raise ValueError("The sample has fixed snapshots and versions.")
                inputs = [SAMPLE_ROOT]
            if any(output.resolve().is_relative_to(path.resolve()) for path in inputs):
                raise ValueError("Choose an export directory outside the inspected snapshots.")
            report = (sample_report(args.index) if args.sample else
                      generate_report(root=args.root, before=args.before, after=args.after,
                                      prior=args.prior, target=args.target, index=args.index))
            export_report(report, output)
            print(json.dumps({"report_id": report.report_id, "summary": report.summary.model_dump()}, indent=2))
            return 1 if report.summary.result in ("scan_failed", "partial_analysis") else 0
        elif args.command == "review":
            from devresolve.reports import ROOT
            from devresolve.workflow import run_cli
            return run_cli(sample=args.sample, report_path=args.report, mode=args.engine, scripted=args.scripted_demo,
                           output=args.output_dir or ROOT / "data/generated/review-workflow", index=args.index)
        else:
            from .investigation import InvestigationService
            from .investigation_schemas import InvestigationInput
            from pydantic import ValidationError
            try:
                request = InvestigationInput(report=args.report, target=args.target, prior=args.prior)
            except ValidationError:
                parser.exit(2, "Error: Provide a nonempty report of at most 4000 characters and valid text fields.\n")
            service = InvestigationService.from_environment(args.index, strategy=args.strategy)
            print(service.investigate(request).model_dump_json(indent=2))
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
