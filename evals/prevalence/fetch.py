"""Fetch one commit of a project and write out the few files that the study reads. Nothing of the project is run.

There is no checkout. Git only stores the objects, and the wanted files are copied from there as plain bytes. So no
hook, no filter, no link and no attribute of the project has any effect.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import tempfile

from devresolve.scanner import source_file

from .versions import states_versions

COMMIT = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
# Names that Windows reads as something else than a plain file.
UNSAFE_PART = re.compile(r'[<>:"\\|?*\x00-\x1f]|[. ]$|^(?:con|prn|aux|nul|com\d|lpt\d)(?:\.|$)', re.I)
PROTOCOLS = "https"
PLAIN_FILES = {"100644", "100755"}


class FetchError(RuntimeError):
    """A project could not be fetched. The message is one of a few fixed words."""


def settings(home: Path) -> dict[str, str]:
    """An environment in which Git knows no user, no login, no hook and no setting of this computer."""
    kept = {name: value for name, value in os.environ.items() if name.upper() in (
        "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "SSL_CERT_FILE", "SSL_CERT_DIR")}
    return {**kept, "HOME": str(home), "USERPROFILE": str(home), "XDG_CONFIG_HOME": str(home),
            "GIT_CONFIG_GLOBAL": str(home / "empty"), "GIT_CONFIG_NOSYSTEM": "1", "GIT_ATTR_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "GIT_LFS_SKIP_SMUDGE": "1", "GIT_NO_LAZY_FETCH": "1",
            "GIT_ALLOW_PROTOCOL": PROTOCOLS}


def options(home: Path) -> list[str]:
    values = {"core.hooksPath": str(home / "hooks"), "credential.helper": "", "core.symlinks": "false",
              "core.longpaths": "true", "core.fsmonitor": "false", "submodule.recurse": "false",
              "protocol.version": "2", "gc.auto": "0", "maintenance.auto": "false"}
    return [part for name, value in values.items() for part in ("-c", f"{name}={value}")]


def fetch_command(home: Path, store: Path, commit: str, largest: int) -> list[str]:
    return ["git", *options(home), "-C", str(store), "fetch", "--quiet", "--depth=1", "--no-tags",
            "--no-recurse-submodules", "--no-write-fetch-head", f"--filter=blob:limit={largest}", "source", commit]


def remove(folder: Path) -> None:
    """Git marks its objects as read-only, and Windows does not delete such files."""

    def again(function, path, _):
        os.chmod(path, stat.S_IWRITE)
        function(path)

    shutil.rmtree(folder, onexc=again)


@contextmanager
def workplace() -> Iterator[Path]:
    """A new empty folder outside the repository. It is deleted in every case."""
    folder = Path(tempfile.mkdtemp(prefix="public-code-"))
    try:
        (folder / "hooks").mkdir()
        (folder / "empty").write_bytes(b"")
        yield folder
    finally:
        remove(folder)


def run(command: list[str], home: Path, seconds: float, given: bytes = b"") -> bytes:
    try:
        done = subprocess.run(command, cwd=home, env=settings(home), input=given, capture_output=True, timeout=seconds)
    except subprocess.TimeoutExpired:
        raise FetchError("time") from None
    except OSError:
        raise FetchError("git") from None
    if done.returncode:
        raise FetchError("refused")
    return done.stdout


def head_of(address: str) -> str | None:
    """The commit at the head of the default branch, or None when nobody answers for it."""
    with workplace() as home:
        for _ in range(3):
            try:
                answer = run(["git", *options(home), "ls-remote", address, "HEAD"], home, 60).decode("ascii", "replace")
            except FetchError:
                continue
            commit = answer.split("\t")[0].strip()
            return commit if COMMIT.fullmatch(commit) else None
    return None


def wanted(name: str) -> bool:
    path = PurePosixPath(name)
    return source_file(Path(path.name)) or states_versions(path)


def write_out(home: Path, store: Path, commit: str, target: Path) -> dict[str, int]:
    """Copy the wanted files to the target. Count those that were not fetched or cannot be written."""
    git = ["git", *options(home), "-C", str(store)]
    left = {"too_large": 0, "no_plain_name": 0, "link": 0}
    names: dict[str, list[str]] = {}
    for line in run([*git, "ls-tree", "-r", "-z", "--full-tree", commit], home, 120).split(b"\0"):
        if not line:
            continue
        facts, raw = line.split(b"\t", 1)
        mode, kind, blob = facts.decode("ascii").split(" ")
        name = raw.decode("utf-8", "replace")
        if kind != "blob" or not wanted(name):
            continue
        if mode not in PLAIN_FILES:
            left["link"] += 1
        elif any(UNSAFE_PART.search(part) or part.casefold() == ".git" for part in name.split("/")) or "\ufffd" in name:
            left["no_plain_name"] += 1
        else:
            names.setdefault(blob, []).append(name)
    if not names:
        return left
    given = "".join(f"{blob}\n" for blob in names).encode("ascii")
    present = []
    for line in run([*git, "cat-file", "--batch-check"], home, 120, given).decode("ascii").splitlines():
        blob, state = line.split(" ")[:2]
        if state == "missing":
            left["too_large"] += len(names[blob])
        else:
            present.append(blob)
    content = run([*git, "cat-file", "--batch"], home, 300, "".join(f"{blob}\n" for blob in present).encode("ascii"))
    place = 0
    for blob in present:
        end = content.index(b"\n", place)
        size = int(content[place:end].split(b" ")[2])
        data = content[end + 1:end + 1 + size]
        place = end + 2 + size
        for name in names[blob]:
            path = target.joinpath(*name.split("/"))
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                # "x" also refuses a second name that differs from the first only in its case.
                with path.open("xb") as stream:
                    stream.write(data)
            except OSError:
                left["no_plain_name"] += 1
    return left


def fetch(address: str, commit: str, home: Path, *, largest: int, seconds: float, attempts: int) -> tuple[Path, dict]:
    """The folder with the wanted files of one commit, and what was left out."""
    if not COMMIT.fullmatch(commit):
        raise FetchError("no_commit")
    for attempt in range(1, attempts + 1):
        store = home / f"store-{attempt}"
        try:
            run(["git", *options(home), "init", "--quiet", "--bare", "--template=", str(store)], home, 60)
            run(["git", *options(home), "-C", str(store), "remote", "add", "source", address], home, 60)
            run(fetch_command(home, store, commit, largest), home, seconds)
            break
        except FetchError:
            if attempt == attempts:
                raise
    # An older Git does not know GIT_NO_LAZY_FETCH and would ask the remote for each file that was left out.
    run(["git", *options(home), "-C", str(store), "config", "--local", "--remove-section", "remote.source"], home, 60)
    target = home / "project"
    target.mkdir()
    return target, write_out(home, store, commit, target)
