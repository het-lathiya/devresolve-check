"""The saved state of every thread, in one SQLite file that Git ignores."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
import re
import sqlite3
from typing import Any

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from devresolve.contracts import ROOT
from devresolve.registry.store import require_ignored

FOLDER = ROOT / "data" / "generated" / "agent"
FILE = "threads.sqlite"
THREAD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}")
PLAIN = (str, int, float, bool, type(None))


class NotPlain(TypeError):
    """The state holds something other than plain data."""


def require_plain(value: Any) -> None:
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise NotPlain("A key of the state is not a text.")
        for item in value.values():
            require_plain(item)
    elif type(value) is list:
        for item in value:
            require_plain(item)
    elif type(value) not in PLAIN:
        raise NotPlain("The state may hold plain data only.")


def serializer() -> JsonPlusSerializer:
    """No pickle, and no class except the few that LangGraph itself needs for an interrupt."""
    return JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=None, allowed_json_modules=None)


def require_name(thread: str) -> str:
    """The name is a part of file names, so it holds nothing that could lead to another folder."""
    if not isinstance(thread, str) or not THREAD.fullmatch(thread):
        raise ValueError("A thread name has 1 to 120 letters, digits, dots, hyphens or underscores.")
    return thread


@contextmanager
def opened(folder: Path) -> Iterator[SqliteSaver]:
    path = folder / FILE
    # Git ignores every SQLite file, so the replies beside it are looked at too.
    for name in (FILE, "answers.jsonl"):
        require_ignored(folder / name)
    folder.mkdir(parents=True, exist_ok=True)
    # The saver has a lock of its own, and LangGraph may write from another thread.
    with closing(sqlite3.connect(path, timeout=30, check_same_thread=False)) as connection:
        saver = SqliteSaver(connection, serde=serializer())
        saver.setup()
        # FULL also survives a loss of power. The saver has just switched the file to WAL.
        connection.execute("PRAGMA synchronous = FULL")
        yield saver


def names(saver: SqliteSaver) -> list[str]:
    with saver.cursor(transaction=False) as cursor:
        return [row[0] for row in cursor.execute("SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id")]
