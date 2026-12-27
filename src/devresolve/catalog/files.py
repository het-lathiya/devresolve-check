"""Replace a tracked file in one step, so that a reader sees the old content or the new content.

A reader never gets a part of the file. On Windows it can be refused for some milliseconds instead, so
reading waits a moment and tries again.
"""

from __future__ import annotations

import os
from pathlib import Path
import secrets
import time

ATTEMPTS = 200
READ_ATTEMPTS = 50
PAUSE_SECONDS = 0.01


def read_file(path: Path) -> bytes:
    for attempt in range(1, READ_ATTEMPTS + 1):
        try:
            return path.read_bytes()
        except PermissionError:
            if attempt == READ_ATTEMPTS:
                raise
            time.sleep(PAUSE_SECONDS)
    raise AssertionError("The last attempt returns or raises.")


def replace_file(path: Path, content: bytes) -> None:
    """Write beside the file, then rename. Windows refuses the rename while a reader has the file open."""
    staged = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        with staged.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(1, ATTEMPTS + 1):
            try:
                os.replace(staged, path)
                return
            except PermissionError:
                if attempt == ATTEMPTS:
                    raise
                time.sleep(PAUSE_SECONDS)
    finally:
        staged.unlink(missing_ok=True)
