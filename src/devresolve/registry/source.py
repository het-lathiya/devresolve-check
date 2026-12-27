"""One hash over the product code that a run depends on.

A published run is often made before its commit exists, so its record names the commit before it and a changed
tree. With this hash a reader can check afterwards that the committed code is the code that was run.
"""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
import re
import subprocess

from devresolve.catalog.schema import digest
from devresolve.contracts import ROOT

SCOPE = tuple(name for name in ("src/devresolve_server", "src/devresolve", "evals") if (ROOT / name).is_dir())
# Pages and results are written after a run, so they cannot be part of what the run depends on.
WRITTEN_LATER = re.compile(r"\.md$|(?:^|[/_-])results\.(?:json|jsonl|csv)$"
                           r"|^evals/(?:published_runs|gate_limits)\.json$")
PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*")


class SourceError(ValueError):
    """The source files cannot be listed, or the asked part of the repository does not exist."""


def files_below(root: Path, scope: Sequence[str]) -> list[str]:
    """Every file of the scope without caches, for a copy of the project without Git."""
    found = [path.relative_to(root) for part in scope
             for path in ([root / part] if (root / part).is_file() else (root / part).rglob("*")) if path.is_file()]
    return [path.as_posix() for path in found if path.suffix != ".pyc"
            and not any(part == "__pycache__" or part.endswith("_cache") for part in path.parts)]


def source_files(*scope: str, root: Path = ROOT) -> list[str]:
    """Tracked and new files below the scope. Files that Git ignores do not count.

    A download as a ZIP file has no Git, so there every file of the folder counts, except caches.
    """
    scope = scope or SCOPE
    for part in scope:
        if not PART.fullmatch(part) or not (root / part).exists():
            raise SourceError("A scope is an existing file or folder, named from the root of the repository.")
    if (root / ".git").exists():
        try:
            listed = subprocess.run(["git", "--no-optional-locks", "-C", str(root), "ls-files", "-z", "--cached",
                                     "--others", "--exclude-standard", "--", *scope],
                                    check=True, capture_output=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            raise SourceError("Git could not list the source files.") from None
        listed = listed.decode("utf-8").split("\0")
    else:
        listed = files_below(root, scope)
    names = {name for name in listed if name and not WRITTEN_LATER.search(name)}
    # A deleted file stays listed until it is committed. The commit will not hold it either.
    return sorted(name for name in names if (root / name).is_file())


def source_digest(*scope: str, root: Path = ROOT) -> str:
    """Hash names and content. Line endings are normalised, because a checkout may change them."""
    files = source_files(*scope, root=root)
    if not files:
        raise SourceError("The scope holds no source file.")
    return digest({name: sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for name in files})


def source_settings(*scope: str) -> dict[str, str]:
    """The configuration keys of a run. A narrow scope stays valid when unrelated code changes later."""
    return {"source_digest": source_digest(*scope), "source_scope": ",".join(sorted(scope or SCOPE))}


def source_state(configuration: dict) -> str:
    """Whether this checkout holds the code of the run: same, different or not_recorded."""
    saved, scope = configuration.get("source_digest"), configuration.get("source_scope")
    if type(saved) is not str:
        return "not_recorded"
    try:
        current = source_digest(*(scope.split(",") if type(scope) is str else ()))
    except SourceError:
        return "different"
    return "same" if current == saved else "different"
