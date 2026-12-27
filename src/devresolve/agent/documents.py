"""Search the documentation of one exact version. The passages are the frozen ones of the retrieval study."""

from __future__ import annotations

import ast
from collections.abc import Sequence
import json
from pathlib import Path

from devresolve.contracts import ROOT
from evals.retrieval_study.corpus import CORPUS, VERSIONS, CorpusError, Passage, corpus_digest, load
from evals.retrieval_study.rank import TOP, bm25_search

PROTOCOL = ROOT / "evals" / "retrieval_study" / "protocol.json"


class Documentation:
    """BM25 with the version filter before the ranking. A passage of the other version is never ranked."""

    def __init__(self, passages: Sequence[Passage]):
        self.texts = {item.id: item.content for item in passages}
        self.digest = corpus_digest(passages)
        self.ranked = bm25_search(passages)

    @classmethod
    def load(cls, path: Path = CORPUS) -> Documentation:
        """Refuse passages that are not the frozen ones."""
        return cls(load(json.loads(PROTOCOL.read_text(encoding="utf-8"))["corpus"], path))

    def search(self, query: str, version: str) -> list[dict[str, str]]:
        if version not in VERSIONS:
            raise CorpusError("Only the two exact versions are supported.")
        return [{"id": name, "text": self.texts[name]} for name, _ in self.ranked(query, version)[:TOP]]


def code_query(code: str) -> str:
    """The scikit-learn names of a code and the keywords given to them, each once and in their order.

    Always the same words for the same code, for systems in which no model writes the query. The code is read as text
    and never runs. A code that cannot be read is its own query.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return code
    known: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name.split(".")[0] == "sklearn":
                    known[item.asname or "sklearn"] = item.name if item.asname else "sklearn"
        elif isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] == "sklearn":
            known |= {item.asname or item.name: f"{node.module}.{item.name}" for item in node.names}

    def full_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return known.get(node.id)
        if isinstance(node, ast.Attribute) and (start := full_name(node.value)):
            return f"{start}.{node.attr}"
        return None

    calls = [(node.lineno, node.col_offset, name, [item.arg for item in node.keywords if item.arg])
             for node in ast.walk(tree) if isinstance(node, ast.Call) and (name := full_name(node.func))]
    found = [word for *_, name, keywords in sorted(calls) for word in (name, *keywords)]
    # A name that is only imported still says what the code is about.
    return " ".join(dict.fromkeys(found or known.values()))
