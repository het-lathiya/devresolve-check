"""Download the release notes of scikit-learn from one fixed commit of its own repository.

A file that is present with the recorded hash is not downloaded again, so a stopped run continues.
"""

from __future__ import annotations

from collections.abc import Callable
from hashlib import sha1, sha256
import json
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from devresolve.catalog.files import replace_file

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "release_notes"
DATA = ROOT / "data" / "changelog"
REPOSITORY = "scikit-learn/scikit-learn"
TAG = "1.8.0"
# What the tag pointed to when the files were first collected. A moved tag is refused.
COMMIT = "646da0f072a8afef6a980aa427a710311e67eb9d"
LICENCE = "BSD-3-Clause"
RELEASES = ("0.20", "0.21", "0.22", "0.23", "0.24", "1.0", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7", "1.8")
FILES = (*(f"doc/whats_new/v{release}.rst" for release in RELEASES), "doc/whats_new/changelog_legend.inc", "COPYING")
API = f"https://api.github.com/repos/{REPOSITORY}"
CLIENT = "changelog-collector/1.0"
MAX_BYTES = 1024 * 1024
ATTEMPTS = 3

Fetch = Callable[[str], bytes]


class CollectError(ValueError):
    """A source is missing, changed or was refused."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise CollectError("A redirect was refused.")


def address(path: str) -> str:
    return f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{path}"


def fetch(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": CLIENT, "Accept": "*/*"})
    try:
        with build_opener(NoRedirect()).open(request, timeout=30) as response:
            content = response.read(MAX_BYTES + 1)
    except HTTPError as error:
        raise CollectError(f"HTTP {error.code}") from None
    except (URLError, TimeoutError, OSError):
        raise CollectError("The connection failed or timed out.") from None
    if len(content) > MAX_BYTES:
        raise CollectError("The file is too large.")
    return content


def normal(content: bytes) -> bytes:
    """The same content on every system, whatever its line endings."""
    return content.replace(b"\r\n", b"\n")


def git_blob(content: bytes) -> str:
    """The name that Git gives this content. It can be compared with the official file listing."""
    return sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


def resolve_tag(get: Fetch = fetch) -> str:
    """Follow the tag to its commit and refuse another one than the recorded commit."""
    target = json.loads(get(f"{API}/git/ref/tags/{TAG}"))["object"]
    if target["type"] == "tag":
        target = json.loads(get(f"{API}/git/tags/{target['sha']}"))["object"]
    if target["type"] != "commit" or target["sha"] != COMMIT:
        raise CollectError(f"The tag {TAG} no longer points to the recorded commit.")
    return target["sha"]


def recorded(data: Path = DATA) -> dict[str, dict[str, Any]]:
    path = data / "sources.json"
    return {item["path"]: item
            for item in json.loads(path.read_text(encoding="utf-8"))["files"]} if path.is_file() else {}


def intact(content: bytes, known: dict[str, Any] | None) -> bool:
    return known is None or sha256(normal(content)).hexdigest() == known["sha256"]


def collect(raw: Path = RAW, data: Path = DATA, get: Fetch = fetch,
            wait: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Return what was downloaded, what was present and what failed. Failures do not stop the other files."""
    known = recorded(data)
    result: dict[str, Any] = {"downloaded": [], "present": [], "failed": [], "failed_attempts": 0}
    try:
        resolve_tag(get)
    except (CollectError, KeyError, ValueError) as error:
        # The commit is fixed, so the files can still be collected. The report says that the tag was not checked.
        result["failed"].append({"address": f"{API}/git/ref/tags/{TAG}", "reason": str(error)})
    for path in FILES:
        target = raw / path
        if target.is_file() and path in known and intact(target.read_bytes(), known[path]):
            result["present"].append(path)
            continue
        reason = ""
        for attempt in range(1, ATTEMPTS + 1):
            try:
                content = get(address(path))
                if not intact(content, known.get(path)):
                    raise CollectError("The content differs from the recorded hash.")
                target.parent.mkdir(parents=True, exist_ok=True)
                replace_file(target, content)
                result["downloaded"].append(path)
                break
            except CollectError as error:
                reason = str(error)
                result["failed_attempts"] += 1
                if attempt < ATTEMPTS:
                    wait(attempt)
        else:
            result["failed"].append({"address": address(path), "reason": reason})
    return result


def manifest(raw: Path = RAW) -> dict[str, Any]:
    """Describe the collected files. The same files always give the same description."""
    files = []
    for path in FILES:
        target = raw / path
        if not target.is_file():
            raise CollectError(f"{path} is missing. Run the collect command.")
        content = normal(target.read_bytes())
        files.append({"path": path, "address": address(path), "sha256": sha256(content).hexdigest(),
                      "git_blob": git_blob(content), "bytes": len(content), "lines": content.count(b"\n")})
    return {"repository": f"https://github.com/{REPOSITORY}", "tag": TAG, "commit": COMMIT, "licence": LICENCE,
            "licence_file": "LICENSE-scikit-learn", "files": files}
