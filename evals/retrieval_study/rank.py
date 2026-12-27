"""BM25, rank fusion and the version filter, written with the standard library only.

Every setting here is a usual default from the literature. None was tuned on the queries.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
import math
import re

from .corpus import VERSIONS, Passage, applies

K1 = 1.5
B = 0.75
FUSION_K = 60
DEPTH = 100  # how many passages of each ranking are kept and fused
CANDIDATES = 30  # how many of them the reranker reads
TOP = 5

WORD = re.compile(r"[A-Za-z0-9_]+")
PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
STOP_WORDS = frozenset(
    "a about above after all also am an and any are as at be because been before below between both but by can could "
    "did do does doing down during each few for from further had has have having he her here him his how i if in into "
    "is it its itself just me more most my myself no nor not now of off on once only or other our out over own same "
    "she should so some such than that the their them then there these they this those through to too under until up "
    "us very was we were what when where which while who whom why will with would you your".split())

Ranking = list[tuple[str, float]]
# A search takes a question and a version, and returns passage ids with scores, best first.
Search = Callable[[str, str], Ranking]


def singular(word: str) -> str:
    """Harman's S stemmer: three rules for plurals and nothing else."""
    if len(word) > 3 and word.endswith("ies") and not word.endswith(("eies", "aies")):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and not word.endswith(("aes", "ees", "oes")):
        return word[:-1]
    if len(word) > 2 and word.endswith("s") and not word.endswith(("us", "ss")):
        return word[:-1]
    return word


def tokens(text: str) -> list[str]:
    """Words without stop words. A name such as n_init or KMeans counts whole and by its parts."""
    found = []
    for word in WORD.findall(text):
        parts = PART.findall(word)
        whole = word.lower()
        found += [whole] if len(parts) < 2 else [whole, *(part.lower() for part in parts)]
    return [singular(word) for word in found if word not in STOP_WORDS]


def ordered(scores: Iterable[tuple[str, float]], depth: int = DEPTH) -> Ranking:
    """Best first. Equal scores are ordered by id, so that a ranking is the same on every run."""
    return sorted(scores, key=lambda item: (-item[1], item[0]))[:depth]


class BM25:
    """Okapi BM25 with the idf that is never negative: ln(1 + (N - df + 0.5) / (df + 0.5))."""

    def __init__(self, documents: dict[str, list[str]]):
        self.ids = list(documents)
        lengths = [len(words) for words in documents.values()]
        average = sum(lengths) / len(lengths) if any(lengths) else 1.0
        self.norms = [K1 * (1 - B + B * length / average) for length in lengths]
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for index, words in enumerate(documents.values()):
            for word, count in Counter(words).items():
                self.postings.setdefault(word, []).append((index, count))

    def idf(self, word: str) -> float:
        found = len(self.postings.get(word, ()))
        return math.log(1 + (len(self.ids) - found + 0.5) / (found + 0.5))

    def scores(self, query: Sequence[str]) -> dict[str, float]:
        """Only passages that share a word with the question get a score."""
        result: dict[int, float] = {}
        for word, times in Counter(query).items():
            weight = times * self.idf(word)
            for index, count in self.postings.get(word, ()):
                result[index] = result.get(index, 0.0) + weight * count * (K1 + 1) / (count + self.norms[index])
        return {self.ids[index]: score for index, score in result.items()}


def fuse(rankings: Sequence[Sequence[str]], depth: int = DEPTH) -> Ranking:
    """Reciprocal rank fusion: every list adds 1 / (60 + rank). Only ranks count, never scores."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1 / (FUSION_K + rank)
    return ordered(scores.items(), depth)


def scopes(passages: Sequence[Passage], filtered: bool) -> dict[str, list[Passage]]:
    """The passages that a question about each version may see.

    The filter comes first: a system is built from this list, so a passage of the other version is not ranked,
    not counted in a word statistic and not in the matrix. Without the filter every version sees everything,
    which exists only as a control.
    """
    return {version: [item for item in passages if not filtered or applies(item, version)] for version in VERSIONS}


def bm25_search(passages: Sequence[Passage], filtered: bool = True) -> Search:
    if filtered:
        indexes = {version: BM25({item.id: tokens(item.content) for item in items})
                   for version, items in scopes(passages, True).items()}
    else:
        indexes = dict.fromkeys(VERSIONS, BM25({item.id: tokens(item.content) for item in passages}))
    return lambda text, version: ordered(indexes[version].scores(tokens(text)).items())


def fusion_search(first: Search, second: Search) -> Search:
    return lambda text, version: fuse([[item for item, _ in search(text, version)] for search in (first, second)])


def rerank_search(first: Search, contents: dict[str, str], score: Callable[[str, list[str]], list[float]]) -> Search:
    """Read the first candidates again together with the question. The others keep their place behind them."""
    def search(text: str, version: str) -> Ranking:
        found = first(text, version)
        head = [item for item, _ in found[:CANDIDATES]]
        if not head:
            return []
        best = ordered(zip(head, score(text, [contents[item] for item in head])))
        # Later candidates get a score below the last one, so that the order stays one list.
        floor = best[-1][1]
        return best + [(item, floor - place) for place, (item, _) in enumerate(found[CANDIDATES:], 1)]
    return search
