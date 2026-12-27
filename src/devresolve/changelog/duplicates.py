"""Group notes that say nearly the same, so that a copy never ends up on both sides of the split."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import re

SHINGLE = 3
# Chosen by reading pairs of the training and validation releases, before the split and before any label.
# From 0.5 on, two notes differ in little more than the name of a class.
SIMILAR = 0.5
# A short note that is repeated inside a longer one is a copy too.
CONTAINED = 0.8
CONTAINED_MINIMUM = 6


def shingles(text: str) -> frozenset[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return frozenset(tuple(words[start:start + SHINGLE]) for start in range(max(1, len(words) - SHINGLE + 1)))


def near(common: int, left: int, right: int) -> bool:
    smaller = min(left, right)
    return common / (left + right - common) >= SIMILAR or (smaller >= CONTAINED_MINIMUM
                                                           and common / smaller >= CONTAINED)


def near_pairs(texts: Sequence[str]) -> list[tuple[int, int]]:
    """Compare only notes that share three words in a row. Others cannot be near copies."""
    parts = [shingles(text) for text in texts]
    seen: dict[tuple[str, ...], list[int]] = defaultdict(list)
    pairs = []
    for index, own in enumerate(parts):
        common = Counter(other for item in own for other in seen[item])
        pairs += [(other, index) for other, count in common.items() if near(count, len(parts[other]), len(own))]
        for item in own:
            seen[item].append(index)
    return sorted(pairs)


def groups(texts: Sequence[str]) -> list[int]:
    """For each note the place of the first note of its group. Copies of copies belong together."""
    leader = list(range(len(texts)))

    def first(index: int) -> int:
        while leader[index] != index:
            index = leader[index]
        return index

    for left, right in near_pairs(texts):
        low, high = sorted((first(left), first(right)))
        leader[high] = low
    return [first(index) for index in range(len(texts))]
