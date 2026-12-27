"""The baselines. Their settings were written before any of them was scored, and nothing is tuned.

scikit-learn is imported only when a trained model runs, because the other systems and the tests do not need it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import random
import re

from .scoring import Prediction

SEEDS = (0, 1, 2, 3, 4)
VECTORS = {"lowercase": True, "ngram_range": (1, 2), "min_df": 2, "sublinear_tf": True, "token_pattern": r"(?u)\b\w+\b"}
STRENGTH = 1.0
FOLDS = 3


@dataclass(frozen=True)
class Training:
    texts: Sequence[str]
    labels: Sequence[str]
    # Near copies stay in one fold when a model is calibrated on its own training notes.
    groups: Sequence[str]


@dataclass(frozen=True)
class System:
    name: str
    kind: str
    predict: Callable[[Training, Sequence[str], int], list[Prediction]]
    settings: dict[str, object]


# Both lists are read from the top, and the first match wins. The first one follows the labelling guide.
EFFECT_RULES = (
    ("silent",
     r"(?:may|might|can|could|will) (?:now )?(?:produce|give|lead to|result in|return) different"
               r"|different (?:results?|models?|predictions?)"
               r"|incorrect(?:ly)?|wrong(?:ly)?"
                r"|default (?:value )?(?:of .{1,80} )?(?:is|was|has been|were) (?:now )?changed"
               r"|now defaults to|preserves? (?:the )?(?:float|dtype)"),
    ("breaks",
     r"\b(?:was|were|has been|have been|is|are) (?:now )?removed\b"
               r"|now raises?\b|raises? an? (?:\W?\w*error|exception)|no longer (?:supports?|accepts?)|keyword-only"),
    ("warns", r"deprecat|will be removed|futurewarning|now warns|raises? a (?:\W?\w*)?warning"),
    ("adds", r"\badd(?:s|ed)?\b|\bnew\b|now (?:supports?|accepts?|allows?|works?)|\bsupport for\b|can now|introduc"),
    ("none", r""))
TAG_RULES = (
    ("fix", r"\bfix|\bbug\b|incorrect|wrong|regression|no longer (?:raises?|fails?|crash)|correctly"),
    ("api", r"deprecat|renamed?\b|removed\b|will be removed|default value"),
    ("efficiency", r"faster|speed|memory|efficien|performance|parallel"),
    ("feature", r"\badd(?:s|ed)?\b|\bnew\b|now supports?|support for"),
    ("enhancement", r""))


def rules(which: Sequence[tuple[str, str]]) -> Callable[[Training, Sequence[str], int], list[Prediction]]:
    def predict(_: Training, texts: Sequence[str], __: int) -> list[Prediction]:
        return [Prediction(next(name for name, pattern in which if re.search(pattern, text, re.I))) for text in texts]
    return predict


def majority(training: Training, texts: Sequence[str], _: int) -> list[Prediction]:
    """The most frequent class, with the shares of the training part as probabilities."""
    counts = Counter(training.labels)
    chances = {name: count / len(training.labels) for name, count in sorted(counts.items())}
    best = min(counts, key=lambda name: (-counts[name], name))
    return [Prediction(best, chances) for _ in texts]


def named(classes: Sequence[str], rows: Sequence[Sequence[float]]) -> list[dict[str, float]]:
    return [{str(name): float(value) for name, value in zip(classes, row)} for row in rows]


def logistic(seed: int, strength: float = STRENGTH):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=strength, class_weight="balanced", max_iter=2000, random_state=seed)


def fitted_logistic(features, labels: Sequence[str], targets, seed: int,
                    strength: float = STRENGTH) -> list[Prediction]:
    model = logistic(seed, strength).fit(features, list(labels))
    return [Prediction(max(chances, key=chances.get), chances)
            for chances in named(model.classes_, model.predict_proba(targets))]


def tfidf_logistic(training: Training, texts: Sequence[str], seed: int) -> list[Prediction]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectors = TfidfVectorizer(**VECTORS)
    features = vectors.fit_transform(training.texts)
    return fitted_logistic(features, training.labels, vectors.transform(texts), seed)


def shuffled(training: Training, texts: Sequence[str], seed: int) -> list[Prediction]:
    """The same model with the training labels in random order. It must fall to the level of chance."""
    labels = list(training.labels)
    random.Random(seed).shuffle(labels)
    return tfidf_logistic(Training(training.texts, labels, training.groups), texts, seed)


def length_only(training: Training, texts: Sequence[str], seed: int) -> list[Prediction]:
    """Knows only how long a note is. What it reaches is not understanding."""
    def sizes(values: Sequence[str]) -> list[list[float]]:
        return [[math.log(len(value)), math.log(len(value.split()) or 1), math.log(value.count("\n") + 1)]
                for value in values]
    from sklearn.preprocessing import StandardScaler
    scale = StandardScaler().fit(sizes(training.texts))
    return fitted_logistic(scale.transform(sizes(training.texts)), training.labels, scale.transform(sizes(texts)), seed)


def tfidf_svm(training: Training, texts: Sequence[str], seed: int) -> list[Prediction]:
    """A linear SVM gives distances. A second model turns them into probabilities.

    It learns that on held-out folds of the training part.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    def distances(some: Sequence[str], labels: Sequence[str], targets: Sequence[str]):
        vectors = TfidfVectorizer(**VECTORS)
        model = LinearSVC(C=STRENGTH, class_weight="balanced", random_state=seed, max_iter=5000)
        model.fit(vectors.fit_transform(some), list(labels))
        values = model.decision_function(vectors.transform(targets))
        # Two classes give one column.
        return list(model.classes_), [[-value, value] for value in values] if values.ndim == 1 else values.tolist()

    classes, values = distances(training.texts, training.labels, texts)
    found = [str(classes[max(range(len(row)), key=row.__getitem__)]) for row in values]
    held = held_out(training, seed, distances, classes)
    if held is None:
        return [Prediction(name) for name in found]
    model = logistic(seed).set_params(class_weight=None).fit(held, list(training.labels))
    return [Prediction(name, chances) for name,
            chances in zip(found, named(model.classes_, model.predict_proba(values)))]


def held_out(training: Training, seed: int, distances: Callable, classes: list) -> list[list[float]] | None:
    """Distances of notes that the model did not see. None when a fold lacks a class, which happens with few labels."""
    from sklearn.model_selection import StratifiedGroupKFold
    if min(Counter(training.labels).values()) < FOLDS:
        return None
    held: list[list[float]] = [[]] * len(training.texts)
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
    for known, hidden in folds.split(training.texts, training.labels, training.groups):
        seen, rows = distances([training.texts[place] for place in known], [training.labels[place] for place in known],
                               [training.texts[place] for place in hidden])
        if seen != classes:
            return None
        for place, row in zip(hidden, rows):
            held[place] = row
    return held


def systems(target: str) -> dict[str, System]:
    text = {"words": "1-2", "min_df": VECTORS["min_df"], "sublinear_tf": True, "C": STRENGTH,
            "class_weight": "balanced"}
    chosen = EFFECT_RULES if target == "effects" else TAG_RULES
    return {system.name: system for system in (
        System("majority", "deterministic", majority, {}),
        System("keyword-rules", "deterministic", rules(chosen),
               {"rules": len(chosen), "order": ",".join(name for name, _ in chosen)}),
        System("tfidf-logistic-regression", "local_model", tfidf_logistic, text),
        System("tfidf-linear-svm", "local_model", tfidf_svm,
               {**text, "probabilities": "logistic model on held-out training folds", "folds": FOLDS}),
        System("length-only", "local_model", length_only, {"C": STRENGTH, "class_weight": "balanced"}),
        System("shuffled-labels", "local_model", shuffled, text))}
