"""The devresolve command: report known scikit-learn changes in a local project."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import os
from pathlib import Path
import re
import secrets
import sys

from .catalog.loader import DATA, CatalogError, UnsupportedVersion, load_catalog, require_versions
from .catalog.result import CheckResult, Finding, NotAnalysed
from .catalog.schema import PRIOR, TARGET
from .checker import check_path
from .repair_report import PAIR_FORMATS
from .repairs import compare_paths
from .sarif import NOTES, REASONS, action, basis, change, clean, condition, md, place, render_sarif

EXIT_CODES = """exit codes:
  0  the check finished, with no finding and nothing listed as not analysed;
     environments, caches and version control are counted but never read
  1  at least one finding
  2  wrong use or a failed check: unsupported version, missing path,
     broken catalog, refused output file, or a project that could not be read
  3  no finding, but something was not analysed, or the path holds
     no Python file or notebook to read

An empty result does not mean that a project is safe to upgrade.
Only changes listed in the catalog are checked."""
PAIR_EXIT_CODES = EXIT_CODES + """

exit codes with --before and --after:
  0  the comparison finished. Every listed call is preserved, which saved runs
     prove. Unedited calls that meet no listed change are only counted. No
     other file differs, apart from documentation such as .md and .txt
  1  at least one call behaves differently on the target version
  2  wrong use or a failed check, as above
  3  no change was found, but a call is undecided or rests on the documentation
     alone, or something was not analysed, or another file differs, such as
     a settings or requirements file. Its effect is not judged"""
COVERAGE = {
    "files_inspected": "Files inspected",
    "files_skipped": "Files skipped",
    "folders_excluded": "Folders excluded (environments, caches, version control)",
    "notebooks_inspected": "Notebooks inspected",
    "cells_inspected": "Notebook cells inspected",
    "calls_checked": "Calls checked against the catalog",
    "calls_without_known_change": "Checked calls that meet no listed change",
    "calls_outside_catalog": "Calls to functions that are not in the catalog",
}
STATUSES = {
    "complete": "complete",
    "partial": "partial, some code was not analysed",
    "failed": "failed, the project could not be checked",
}


class UsageError(ValueError):
    """A request that is refused. Its message never contains a path or other input."""


class Parser(argparse.ArgumentParser):
    def error(self, message: str):
        # argparse repeats the given values, and those can be private paths.
        if not message.startswith("the following arguments are required"):
            named = re.match(r"argument [^:]+: (?:invalid choice|expected one argument|must not be empty)", message)
            message = named.group() if named else "unrecognized arguments"
        self.print_usage(sys.stderr)
        self.exit(2, f"Error: {message}\n")


def given_path(value: str) -> Path:
    # An empty value, often an unset variable in a script, would mean the current folder.
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return Path(value)


def build_parser() -> Parser:
    parser = Parser(prog="devresolve", description=__doc__, epilog=EXIT_CODES, allow_abbrev=False,
                    formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check", help="Report calls that break or change between two exact versions", allow_abbrev=False,
        description=f"Report scikit-learn calls that break or change between {PRIOR} and {TARGET}.\n"
                    "The code is only read. It is never imported or run.",
        epilog=PAIR_EXIT_CODES, formatter_class=argparse.RawDescriptionHelpFormatter)
    check.add_argument("path", type=given_path, nargs="?", help="project to inspect")
    check.add_argument("--before", type=given_path, metavar="OLD",
                       help="with --after and without a path: compare the code before an edit, on the version in use "
                            "now, with the code after it, on the version to upgrade to")
    check.add_argument("--after", type=given_path, metavar="NEW", help="the code after the edit")
    # Both versions are required. A default would be a guess about the project.
    check.add_argument("--prior", required=True, metavar="VERSION", help=f"version in use now, only {PRIOR}")
    check.add_argument("--target", required=True, metavar="VERSION", help=f"version to upgrade to, only {TARGET}")
    check.add_argument("--format", choices=tuple(FORMATS), default="text", help="report format (default: text)")
    check.add_argument("--output", type=given_path, metavar="FILE",
                       help="write the report to this file, outside the inspected project, instead of printing it")
    check.add_argument("--catalog", type=given_path, default=DATA, metavar="DIR",
                       help="use another catalog directory with changes.json and runs/")
    return parser


def evidence_lines(finding: Finding) -> list[str]:
    return [f"{item.version}, {item.source}, {item.object}, section {item.section}: {item.summary}"
            for item in finding.evidence] or ["none listed"]


def finding_facts(finding: Finding, result: CheckResult, first: int | None, blocking: int | None
                  ) -> list[tuple[str, str]]:
    """The same facts in the same order for the text and the Markdown report.

    A project often repeats one call many times. The explanation of a catalog entry
    is then written once, at its first finding, and later findings point to it.
    """
    met = [("Change", change(finding)), ("Condition met", condition(finding))]
    if finding.note:
        met.append(("Note", f"{finding.note} Finding {blocking} makes it fail."))
    if first is not None:
        return [*met, ("Details and action", f"same as finding {first}"), ("Catalog entry", finding.entry_id)]
    return [
        *met,
        (f"In {result.prior}", finding.old_behaviour),
        (f"In {result.target}", finding.new_behaviour),
        ("Action", action(finding)),
        ("Basis", basis(finding)),
        *(("Evidence", line) for line in evidence_lines(finding)),
        ("Catalog entry", finding.entry_id),
    ]


def open_facts(item: NotAnalysed) -> list[tuple[str, str]]:
    facts = [("Reason", REASONS[item.reason]), ("Detail", item.detail)]
    if item.entry_ids:
        facts.append(("Catalog entries", ", ".join(item.entry_ids)))
    return facts


def heading(item: Finding | NotAnalysed) -> str:
    parameter = f"parameter {item.parameter}" if isinstance(item, Finding) and item.parameter else ""
    parts = [item.path, place(item), item.symbol or "", parameter]
    return ", ".join(part for part in parts if part)


def sections(result: CheckResult) -> list[tuple[str, str, list[tuple[str, list[tuple[str, str]]]]]]:
    first: dict[str, int] = {}
    findings = []
    numbers = {item.id: number for number, item in enumerate(result.findings, 1)}
    for number, item in enumerate(result.findings, 1):
        findings.append((heading(item), finding_facts(item, result, first.get(item.entry_id),
                                                      numbers.get(item.blocked_by))))
        first.setdefault(item.entry_id, number)
    return [
        ("Findings", "No listed change was found.", findings),
        ("Not analysed", "No undecided call or unread file to report."
         + (" Excluded folders were not read. See Coverage." if result.coverage.folders_excluded else ""),
         [(heading(item), open_facts(item)) for item in result.not_analysed]),
    ]


def summary(result: CheckResult) -> list[tuple[str, str]]:
    return [("Upgrade", f"scikit-learn {result.prior} to {result.target}"), ("Status", STATUSES[result.status]),
            ("Catalog", result.catalog_digest)]


def render_text(result: CheckResult) -> str:
    lines = ["DevResolve check", *(f"{name}: {value}" for name, value in summary(result))]
    for title, empty, items in sections(result):
        lines += ["", f"{title}: {len(items)}"]
        if not items:
            lines.append(f"  {empty}")
        for number, (name, facts) in enumerate(items, 1):
            lines += ["", f"  {number}. {clean(name)}"]
            lines += [f"     {label}: {clean(value)}" for label, value in facts]
    lines += ["", "Coverage", *(f"  {label}: {getattr(result.coverage, name)}" for name, label in COVERAGE.items())]
    lines += ["", "Please note", *(f"  - {note}" for note in NOTES)]
    return "\n".join(lines) + "\n"


def render_markdown(result: CheckResult) -> str:
    lines = ["# DevResolve check", "", *(f"- {name}: {md(value)}" for name, value in summary(result))]
    for title, empty, items in sections(result):
        lines += ["", f"## {title}: {len(items)}"]
        if not items:
            lines += ["", empty]
        for number, (name, facts) in enumerate(items, 1):
            lines += ["", f"### {number}. {md(name)}", ""]
            lines += [f"- **{label}:** {md(value)}" for label, value in facts]
    lines += ["", "## Coverage", "", "| Measure | Count |", "| --- | ---: |"]
    lines += [f"| {label} | {getattr(result.coverage, name)} |" for name, label in COVERAGE.items()]
    lines += ["", "## Please note", "", *(f"- {note}" for note in NOTES)]
    return "\n".join(lines) + "\n"


def render_json(result: CheckResult) -> str:
    """The unchanged result, with the meaning of its codes beside it."""
    used = sorted({item.reason for item in result.not_analysed})
    report = {"tool": "devresolve", "exit_code": result.exit_code, "notes": list(NOTES),
              "reasons": {name: REASONS[name] for name in used}, "result": result.model_dump(mode="json")}
    return json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


FORMATS: dict[str, Callable[[CheckResult], str]] = {
    "text": render_text, "json": render_json, "markdown": render_markdown, "sarif": render_sarif}


def output_file(output: Path, root: Path) -> Path:
    """Resolve the report file, and refuse one that could change the inspected project."""
    # Windows would write to a hidden stream, a device or a file with another name.
    if os.name == "nt" and (re.search(r'[<>:"|?*]|[. ]$', output.name) or output.is_reserved()):
        raise UsageError("The output file name is not a plain file name on Windows.")
    if output.is_symlink() or output.is_junction():
        raise UsageError("The output file must not be a link.")
    try:
        target = output.parent.resolve(strict=True) / output.name
        inside = any(part.samefile(root) for part in (target, *target.parents) if part.exists())
    except OSError:
        raise UsageError("The folder of the output file does not exist or cannot be read.") from None
    if inside:
        raise UsageError("The output file must be outside the inspected project.")
    if not output.name or (target.exists() and not target.is_file()):
        raise UsageError("The output must be a regular file.")
    return target


def save(report: bytes, target: Path) -> None:
    """Write beside the target and then replace it, so a failure leaves no partial report."""
    staged = target.with_name(f".{target.name}.{secrets.token_hex(8)}.tmp")
    try:
        with staged.open("xb") as stream:
            stream.write(report)
            stream.flush()
            os.fsync(stream.fileno())
        staged.replace(target)
    except OSError:
        raise UsageError("The output file could not be written.") from None
    finally:
        staged.unlink(missing_ok=True)


def inspected(args: argparse.Namespace) -> list[Path]:
    """The one project, or the two copies of it."""
    copies = [args.before, args.after]
    if args.path is not None and copies == [None, None]:
        roots = [args.path]
    elif args.path is None and None not in copies:
        roots = copies
    else:
        raise UsageError("Give either a path, or both --before and --after.")
    if not all(root.exists() for root in roots):
        raise UsageError("The path to check does not exist.")
    if len({root.is_file() for root in roots}) > 1:
        raise UsageError("--before and --after must be two files or two folders.")
    return roots


def check(args: argparse.Namespace) -> int:
    require_versions(args.prior, args.target)
    roots = inspected(args)
    targets = [output_file(args.output, root) for root in roots] if args.output else []
    target = targets[0] if targets else None
    catalog = load_catalog(args.catalog)
    if len(roots) == 2:
        result = compare_paths(*roots, catalog, args.prior, args.target, directory=args.catalog)
        report = PAIR_FORMATS[args.format](result).encode("utf-8")
    else:
        result = check_path(*roots, catalog, args.prior, args.target)
        report = FORMATS[args.format](result).encode("utf-8")
    if target:
        save(report, target)
    else:
        # Bytes keep UTF-8 and LF on Windows, where the text stream would change both.
        sys.stdout.buffer.write(report)
        sys.stdout.buffer.flush()
    return result.exit_code


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return check(args)
    except (UsageError, UnsupportedVersion, CatalogError) as error:
        problem = str(error)
    except KeyboardInterrupt:
        problem = "The check was stopped."
    except Exception as error:
        # A traceback would print local paths, and its exit code 1 would mean a finding.
        problem = f"The check failed unexpectedly ({type(error).__name__})."
    print(f"Error: {problem}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
