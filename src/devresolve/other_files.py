"""Compare the files of two copies of a project that the scan of the code does not read.

A changed number in a settings file or another version in a requirements file can change what an unedited call does.
The files are only compared byte by byte. Their content is never interpreted and never reaches the result.

Every file counts, whatever its type, with two exceptions: documentation, and the folders of environments, caches and
version control. Code in a folder that the scan leaves out, such as build or vendor, is compared here. A link is never
followed. What could not be compared is named as well, so that no gap is silent.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Literal

from .catalog.result import Location
from .catalog.schema import Strict, Text
from .checker import GAPS, location
from .scanner import (EXCLUDED, FOREIGN, Coverage, ScanLimitError, ScanLimits, foreign, safe_read, shown_name,
                      source_file, unsafe, walk_files)

DOCUMENTATION = {".md", ".markdown", ".rst", ".txt", ".adoc"}
DOCUMENTS = {"license", "licence", "copying", "notice", "authors", "changelog", "readme"}
DETAILS = {
    "changed": "The content differs. Its effect is not judged.",
    "added": "The file is only in the copy after the edit. Its effect is not judged.",
    "removed": "The file is only in the copy before the edit. Its effect is not judged.",
}


class OtherFile(Strict):
    """A file beside the code that differs or could not be compared. Nothing of its content is kept."""

    path: Location
    change: Literal["changed", "added", "removed", "not_compared", "not_listed"]
    detail: Text


def documentation(relative: str) -> bool:
    """Whether a file only documents. A text file that names packages or builds something does more than that."""
    path = PurePosixPath(relative.casefold())
    if path.suffix == ".txt":
        return not ("requirements" in path.name or "constraints" in path.name or path.name == "cmakelists.txt"
                    or "requirements" in path.parts[:-1])
    return path.suffix in DOCUMENTATION or path.name in DOCUMENTS


def read_by_the_scan(path: Path, root: Path) -> bool:
    return source_file(path) and not any(part.casefold() in EXCLUDED or part.startswith(".")
                                         for part in path.relative_to(root).parts[:-1])


def listing(root: Path, limits: ScanLimits) -> tuple[dict[str, tuple[Path, int]], dict[str, str]]:
    """The files that count, with their sizes, and every place that was not looked into, with the reason."""
    files: dict[str, tuple[Path, int]] = {}
    gaps: dict[str, str] = {}

    def wanted(path: Path) -> bool:
        # In a second worktree .git is a file with an absolute path.
        return not (documentation(path.relative_to(root).as_posix()) or path.name.casefold() in FOREIGN
                    or read_by_the_scan(path, root))

    def diagnose(relative: str, code: str):
        # After the file limit the rest of the folder is unknown as well.
        gaps.setdefault((relative.rpartition("/")[0] or ".") if code == "file_limit" else relative, code)

    def inspect(path: Path, relative: str):
        files[relative] = path, path.stat(follow_symlinks=False).st_size

    walk_files(root, limits, Coverage(), wanted, diagnose, inspect, lambda path, *_: foreign(path), shown_name)
    return files, gaps


def compare_others(before: Path, after: Path, limits: ScanLimits, listed: set[str]
                   ) -> tuple[tuple[OtherFile, ...], dict[str, int]]:
    """The other files that differ, and the counts for the coverage. The listed places are already in the report."""
    counts = {"other_files_equal": 0, "other_files_changed": 0, "other_files_not_compared": 0}
    if any(unsafe(root) or not root.is_dir() for root in (before, after)):
        return (), counts
    roots = [root.resolve(strict=True) for root in (before, after)]
    (old, old_gaps), (new, new_gaps) = (listing(root, limits) for root in roots)
    gaps = new_gaps | old_gaps
    differing: dict[str, str] = {}
    unknown = {path: code for path, code in gaps.items() if path not in listed}
    read = total = 0

    def same(path: str) -> bool:
        nonlocal read, total
        size = old[path][1]
        # The limits of the scan, counted apart from it, and in the same way for both copies.
        for code, reached in (("byte_limit", size > limits.max_file_bytes), ("file_limit", read >= limits.max_files),
                              ("aggregate_byte_limit", total + size > limits.max_total_bytes)):
            if reached:
                raise ScanLimitError(code)
        read, total = read + 1, total + size
        first, second = (safe_read(side[path][0], root, limits.max_file_bytes)
                         for side, root in zip((old, new), roots, strict=True))
        return first == second

    for path in sorted(old.keys() | new.keys(), key=lambda name: (name.casefold(), name)):
        if any(part in gaps for part in (path, *map(str, PurePosixPath(path).parents))):
            continue  # one copy was not read there, so a missing file says nothing
        if path not in new:
            differing[path] = "removed"
        elif path not in old:
            differing[path] = "added"
        elif old[path][1] != new[path][1]:
            differing[path] = "changed"
        else:
            try:
                if same(path):
                    counts["other_files_equal"] += 1
                else:
                    differing[path] = "changed"
            except (OSError, RuntimeError, ScanLimitError) as error:
                unknown[path] = str(error) if isinstance(error, ScanLimitError) else "unreadable_file"
    counts |= {"other_files_changed": len(differing), "other_files_not_compared": len(unknown)}
    found = [OtherFile(path=location(path), change=change, detail=DETAILS[change])
             for path, change in differing.items()]
    found += [OtherFile(path=location(path), change="not_compared", detail=GAPS[code][1])
              for path, code in sorted(unknown.items(), key=lambda item: (item[0].casefold(), item[0]))]
    if (omitted := len(found) - limits.max_diagnostics) > 0:
        found[limits.max_diagnostics:] = [OtherFile(
            path=".", change="not_listed", detail=f"{omitted} more files differ or were not compared.")]
    return tuple(found), counts
