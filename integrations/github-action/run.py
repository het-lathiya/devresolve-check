"""Compare the scikit-learn calls of two Git revisions with `devresolve check --before --after`.

The settings come from environment variables, so that no value from a pull request passes through a shell:

  DEVRESOLVE_REPOSITORY  the checkout with the history of both revisions
  DEVRESOLVE_BASE        the revision that the change starts from
  DEVRESOLVE_HEAD        the revision with the change
  DEVRESOLVE_PRIOR       the scikit-learn version in use now
  DEVRESOLVE_TARGET      the scikit-learn version to upgrade to
  DEVRESOLVE_FAIL_ON     changed, unproved or never
  DEVRESOLVE_OUTPUT      a folder for devresolve.sarif and summary.md, outside the checkout

Both copies come out of the Git objects as plain bytes. No file of the project is imported, installed or run, and
no filter, hook or attribute of the project applies. The exit code is 0 when the policy accepts the comparison, 1
when it does not, and 2 when there was no comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(ROOT))

from devresolve.other_files import documentation  # noqa: E402
from devresolve.sarif import md  # noqa: E402
from devresolve.scanner import ScanLimits  # noqa: E402

SUFFIXES = (".py", ".pyw", ".ipynb")
MAX_FILES = 5000
MAX_FILE_BYTES = 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_LISTING = 64 * 1024 * 1024
# The checker looks at this many files and folders of one copy.
MAX_ENTRIES = ScanLimits().max_entries
MAX_SHOWN = 20
TIMEOUT = 600
FAILING = {"changed": (1,), "unproved": (1, 3), "never": ()}
ANSWERS = {
    0: "Every listed call keeps its behaviour, which saved runs prove. Calls that meet no listed change are only "
       "counted.",
    1: "At least one call behaves differently on the target version.",
    3: "No change was found, but something is undecided, only documented or not analysed, or another file differs.",
}
# The command runs in the folder of the checker, never in the project.
COMMAND = [sys.executable, "-I", "-c", "import sys; sys.path.insert(0, sys.argv.pop(1)); "
           "from devresolve.cli import main; raise SystemExit(main())", str(ROOT), "check"]


class Refused(Exception):
    """There is no comparison. The text never repeats a name or a value from the project."""


class Blob(NamedTuple):
    identifier: str
    path: str
    parts: tuple[str, ...] | None  # None for a name that cannot be written
    size: int
    problem: str | None  # why the file cannot be given to the checker


@dataclass
class Copy:
    side: str
    files: int = 0
    # Path and reason of each file that the checker should have seen and could not be given.
    left_out: list[tuple[str, str]] = field(default_factory=list)


class Repository:
    def __init__(self, folder: Path):
        # Windows looks for a program in the current folder first, and that could be the project.
        os.environ["NoDefaultCurrentDirectoryInExePath"] = "1"
        git = shutil.which("git")
        if git is None:
            raise Refused("Git was not found.")
        self.command = [str(Path(git).resolve()), "--no-pager", "--literal-pathspecs", "-C", str(folder)]
        # Objects that are missing are not fetched, and replaced objects are not followed.
        self.environment = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")} | {
            "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1", "GIT_TERMINAL_PROMPT": "0"}

    def git(self, *arguments: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run([*self.command, *arguments], env=self.environment, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=TIMEOUT)

    def commit(self, revision: str, name: str) -> str:
        if not revision.strip():
            raise Refused(f"No {name} revision was given. Outside a pull request it must be set.")
        # A leading dash would be an option of Git.
        if revision.startswith("-") or not revision.isprintable():
            raise Refused(f"The {name} revision is not a revision name.")
        done = self.git("rev-parse", "--verify", "--quiet", revision + "^{commit}")
        if done.returncode:
            raise Refused(f"The {name} revision is not in this checkout. Check out the full history (fetch-depth: 0).")
        return done.stdout.decode("ascii").strip()

    def start(self, base: str, head: str) -> str:
        """Where the change left the base branch, so that later work on that branch is no part of the comparison."""
        done = self.git("merge-base", base, head)
        if done.returncode:
            raise Refused("The two revisions share no history here. Check out the full history (fetch-depth: 0).")
        return done.stdout.decode("ascii").strip()

    def files(self, commit: str, copy: Copy) -> tuple[list[Blob], dict[bytes, Blob]]:
        """The Python files and notebooks of a revision that can be written, and every other file by its path."""
        done = self.git("ls-tree", "-r", "-z", "--long", "--full-tree", commit)
        if done.returncode or len(done.stdout) > MAX_LISTING:
            raise Refused(f"The files of the {copy.side} revision could not be listed.")
        found, others, total = [], {}, 0
        for line in done.stdout.split(b"\0")[:-1]:
            facts, _, raw = line.partition(b"\t")
            mode, kind, identifier, size = facts.decode("ascii").split()
            # A link or a submodule can hold a whole package. A link such as notes.md cannot be imported.
            folder = mode == "160000" or mode == "120000" and b"." not in raw.rsplit(b"/", 1)[-1]
            path = raw.decode("utf-8", "backslashreplace")
            parts, problem = safe_parts(raw), None
            if mode == "160000":
                problem = "it is a submodule"
            elif kind != "blob" or mode == "120000":
                problem = "it is a link"
            elif parts is None:
                problem = "its name cannot be written safely on this system"
            elif int(size) > MAX_FILE_BYTES:
                problem = f"it is larger than {MAX_FILE_BYTES} bytes"
            blob = Blob(identifier, path, parts, 0 if problem else int(size), problem)
            if not folder and not raw.lower().endswith(tuple(suffix.encode() for suffix in SUFFIXES)):
                others[raw] = blob
            elif problem:
                copy.left_out.append((path, problem))
            else:
                found.append(blob)
                total += blob.size
        if len(found) + len(copy.left_out) > MAX_FILES or total > MAX_TOTAL_BYTES:
            raise Refused(f"The project has more than {MAX_FILES} source files or {MAX_TOTAL_BYTES} bytes of source.")
        return found, others

    def write(self, blobs: list[Blob], folder: Path, copy: Copy) -> None:
        folder.mkdir()
        with tempfile.TemporaryFile() as wanted, tempfile.TemporaryFile() as contents:
            wanted.write("".join(f"{blob.identifier}\n" for blob in blobs).encode("ascii"))
            wanted.seek(0)
            # Without a filter option this gives the stored bytes.
            done = subprocess.run([*self.command, "cat-file", "--batch"], env=self.environment, stdin=wanted,
                                  stdout=contents, stderr=subprocess.DEVNULL, timeout=TIMEOUT)
            contents.seek(0)
            for blob in blobs:
                header = contents.readline().decode("ascii", "replace").split()
                if done.returncode or header[:2] != [blob.identifier, "blob"]:
                    raise Refused(f"A file of the {copy.side} revision is missing in this checkout.")
                data = contents.read(int(header[2]))
                contents.read(1)
                target = folder.joinpath(*blob.parts)
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Exclusive, because two names can be one file where upper and lower case are the same.
                    with target.open("xb") as stream:
                        stream.write(data)
                    copy.files += 1
                except OSError:
                    copy.left_out.append((blob.path, "its name cannot be written safely on this system"))


def places(parts: tuple[str, ...]) -> set[tuple[str, ...]]:
    """A file and the folders that it needs."""
    return {parts[:end] for end in range(1, len(parts) + 1)}


def add_differing(sources: list[list[Blob]], others: list[dict[bytes, Blob]], copies: list[Copy]) -> None:
    """Give the checker the other files that differ. Equal ones have the same object in Git and are not written.

    A file is written for both copies or for none, or it would look removed. The limits keep room for the source.
    """
    entries = {place for blobs in sources for blob in blobs for place in places(blob.parts)}
    total = max(sum(blob.size for blob in blobs) for blobs in sources)
    count, over = max(map(len, sources)), 0
    for raw in sorted(others[0].keys() | others[1].keys()):
        old, new = (files.get(raw) for files in others)
        path = (old or new).path
        # The same text can be a file on one side and the target of a link on the other.
        if documentation(path) or old and new and (old.identifier, old.problem) == (new.identifier, new.problem):
            continue
        given = [(blob, *side) for blob, *side in zip((old, new), sources, copies, strict=True) if blob]
        if any(blob.problem for blob, *_ in given):
            for blob, _, copy in given:
                if blob.problem:
                    copy.left_out.append((path, blob.problem))
            continue
        more = places((old or new).parts) - entries
        size = max(blob.size for blob, *_ in given)
        if len(entries) + len(more) > MAX_ENTRIES or count >= MAX_FILES or total + size > MAX_TOTAL_BYTES:
            over += 1
            continue
        entries |= more
        count, total = count + 1, total + size
        for blob, blobs, _ in given:
            blobs.append(blob)
    if over:
        copies[1].left_out.append((".", f"{over} more files that differ are over the limits"))


def safe_parts(raw: bytes, windows: bool = os.name == "nt") -> tuple[str, ...] | None:
    """The parts of a path that stays inside its folder, or None. A tree made by hand can hold any name."""
    try:
        parts = tuple(raw.decode("utf-8").split("/"))
    except UnicodeDecodeError:
        return None
    for part in parts:
        if part in ("", ".", "..") or part.casefold() == ".git":
            return None
        if windows and (re.search(r'[<>:"\\|?*\x00-\x1f]|[. ]$', part) or PureWindowsPath(part).is_reserved()):
            return None
    return parts


def check(before: Path, after: Path, prior: str, target: str, sarif: Path) -> int:
    """Run the command. One report holds all that the summary needs, so the code is compared once."""
    done = subprocess.run([*COMMAND, "--before", str(before), "--after", str(after), f"--prior={prior}",
                           f"--target={target}", "--format", "sarif", "--output", str(sarif)],
                          cwd=sarif.parent, stdin=subprocess.DEVNULL, capture_output=True, timeout=TIMEOUT)
    if done.returncode not in ANSWERS:
        # The command names no path and no value in its errors.
        text = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise Refused(text[-1].removeprefix("Error: ") if text else "One of the two copies could not be read.")
    return done.returncode


def note_left_out(log: dict, copies: list[Copy]) -> None:
    """Name the files that the command never saw in its report, or the report would look complete."""
    run = log["runs"][0]
    left_out = [(copy.side, path, reason) for copy in copies for path, reason in copy.left_out]
    if not left_out:
        return
    known = run["tool"]["driver"]["notifications"]
    known.append({"id": "not_extracted", "shortDescription": {"text": "A file was not given to the checker."}})
    run["invocations"][0]["toolExecutionNotifications"] += [{
        "descriptor": {"id": "not_extracted", "index": len(known) - 1},
        "level": "warning",
        "message": {"text": f"Not analysed in the {side} revision, because {reason}."},
        "locations": [{"physicalLocation": {"artifactLocation": {
            "uri": quote(path, safe="/"), "uriBaseId": "SRCROOT"}}}],
    } for side, path, reason in left_out]
    run["properties"]["status"] = "partial"


def numbers(log: dict) -> dict[str, int]:
    found = log["runs"][0]["properties"]["pairs"]
    return {name: found.get(name, 0) for name in ("changed", "undecided", "documented", "preserved")}


def spot(item: dict) -> str:
    place = item["locations"][0]
    path = unquote(place["physicalLocation"]["artifactLocation"]["uri"])
    line = place["physicalLocation"].get("region", {}).get("startLine")
    where = f", line {line}" if line else "".join(f", {cell['name']}" for cell in place.get("logicalLocations", ()))
    return md(path + where)


def listed(title: str, items: list[dict]) -> list[str]:
    if not items:
        return []
    lines = ["", f"### {title}: {len(items)}", ""]
    lines += [f"- **{spot(item)}:** {md(item['message']['text'])}" for item in items[:MAX_SHOWN]]
    if len(items) > MAX_SHOWN:
        lines.append(f"- {len(items) - MAX_SHOWN} more are in the SARIF file.")
    return lines


def summary(log: dict, code: int, accepted: bool, fail_on: str) -> str:
    run = log["runs"][0]
    facts = run["properties"]
    lines = [
        "## DevResolve", "",
        # An answer that the policy only accepts is no good result, so it is not called passed.
        f"**{('Not blocked' if code else 'Passed') if accepted else 'Failed'}** with the policy fail-on: {fail_on}. "
        f"{ANSWERS[code]}", "",
        f"scikit-learn {facts['prior']} to {facts['target']}. Calls: "
        + ", ".join(f"{count} {name}" for name, count in numbers(log).items())
        + f". Unedited calls that meet no listed change: {facts['coverage']['unedited_without_known_change']}.",
        *listed("Changed", run["results"]),
        *listed("Not proved", run["invocations"][0]["toolExecutionNotifications"]), "",
        "Only calls in the catalog of changes are checked. An empty result does not mean that the project is safe to "
        "upgrade. The code was read and never run.",
    ]
    return "\n".join(lines) + "\n"


def append(variable: str, text: str) -> None:
    if name := os.environ.get(variable):
        with open(name, "a", encoding="utf-8", newline="\n") as stream:
            stream.write(text)


def compare() -> int:
    setting = {name: os.environ.get(f"DEVRESOLVE_{name}", "") for name in (
        "REPOSITORY", "BASE", "HEAD", "PRIOR", "TARGET", "FAIL_ON", "OUTPUT")}
    if setting["FAIL_ON"] not in FAILING:
        raise Refused(f"fail-on must be one of {', '.join(FAILING)}.")
    if not setting["REPOSITORY"] or not setting["OUTPUT"]:
        raise Refused("The checkout and the output folder must be given.")
    checkout, output = Path(setting["REPOSITORY"]).resolve(), Path(setting["OUTPUT"]).resolve()
    if output.is_relative_to(checkout):
        raise Refused("The output folder must be outside the checkout.")
    repository = Repository(checkout)
    head = repository.commit(setting["HEAD"], "head")
    base = repository.start(repository.commit(setting["BASE"], "base"), head)
    output.mkdir(parents=True, exist_ok=True)
    sarif = output / "devresolve.sarif"
    sarif.unlink(missing_ok=True)
    copies = [Copy("base"), Copy("head")]
    with tempfile.TemporaryDirectory(prefix="devresolve-") as temporary:
        folders = [Path(temporary) / copy.side for copy in copies]
        sources, others = map(list, zip(*(repository.files(commit, copy)
                                          for commit, copy in zip((base, head), copies, strict=True))))
        add_differing(sources, others, copies)
        for blobs, folder, copy in zip(sources, folders, copies, strict=True):
            repository.write(blobs, folder, copy)
        code = check(*folders, setting["PRIOR"], setting["TARGET"], sarif)
    log = json.loads(sarif.read_text(encoding="utf-8"))
    note_left_out(log, copies)
    if code == 0 and any(copy.left_out for copy in copies):
        code = 3
    log["runs"][0]["invocations"][0]["exitCode"] = code
    sarif.write_text(json.dumps(log, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    accepted = code not in FAILING[setting["FAIL_ON"]]
    text = summary(log, code, accepted, setting["FAIL_ON"])
    (output / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    append("GITHUB_STEP_SUMMARY", text)
    counts = numbers(log)
    append("GITHUB_OUTPUT", "".join(f"{name}={value}\n" for name, value in {
        "result": code, **counts, "sarif-file": sarif, "summary-file": output / "summary.md"}.items()))
    # Counts only. A file name in the log could imitate a command to the runner.
    print(f"DevResolve: {', '.join(f'{count} {name}' for name, count in counts.items())}. {ANSWERS[code]}")
    return 0 if accepted else 1


def main() -> int:
    try:
        return compare()
    except Refused as error:
        problem = str(error)
    except Exception as error:
        problem = f"The check failed unexpectedly ({type(error).__name__})."
    append("GITHUB_STEP_SUMMARY", f"## DevResolve\n\n**Not checked.** {md(problem)}\n")
    print(f"Error: {problem}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
