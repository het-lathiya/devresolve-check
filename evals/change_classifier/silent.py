"""Does a release note announce a silent change? Two classes, one choice on validation, one score on the test part.

"silent" is the class of the labelling guide. The other four classes are too rare to be learned one by one, so they
become "other". The label files stay as they are, because the classes are joined here, in memory.

The rule, the floor and every setting were fixed before any of these systems was scored on effects.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import digest
from devresolve.changelog.dataset import (DATA, OPENINGS, Choice, TestPartClosed, freeze_choice, load_entries, now,
                                             part_of, read_choice, read_split, record_scoring, require_unscored)
from devresolve.contracts import ReleaseEntry, RunRecord, new_record
from devresolve.registry.source import source_settings

from .effects import FOLDER, UNSURE, LabelError
from .models import SEEDS, System, Training, logistic, systems
from .runs import Labelled, divided, labels_digest, library, measure, with_effects
from .scoring import Prediction
from .training import (FEATURES, FROZEN, MARGIN, PYTHON, RUNS, SIMPLE, SOURCES, TRANSFORMER, compared, described,
                       one_seed, require_apart, require_classes, require_open)

SILENT, OTHER = "silent", "other"
CLASSES = (OTHER, SILENT)
RULES = "keyword-rules"
# From simple to complex. The rule walks through them in this order.
CANDIDATES = (RULES, SIMPLE, TRANSFORMER)
# Shown beside the candidates and never chosen.
CONTROLS = ("majority", FROZEN, "length-only", "shuffled-labels")
TRAINED = (SIMPLE, FROZEN, TRANSFORMER)
# A larger system must win by the margin and also in this many of the five seeds.
SEEDS_NEEDED = 4
# The choice must find this share of the silent notes and beat the majority, or it is called not useful enough.
FLOOR = 0.6
FIRST = 10
Z = 1.959963984540054
TOTALS = Path(__file__).resolve().parent / "effects-results.json"
DATA_NAME = "release-note-effects-test"


def two_classes(labelled: Labelled) -> Labelled:
    return [(entry, SILENT if label == SILENT else OTHER) for entry, label in labelled]


def system(name: str) -> System:
    """The fixed settings of a system, with the answers of the rules joined to two classes."""
    if name in TRAINED:
        return described(name)
    found = systems("effects")[name]
    if name != RULES:
        return found

    def joined(training: Training, texts: Sequence[str], seed: int) -> list[Prediction]:
        return [Prediction(SILENT if item.label == SILENT else OTHER) for item in found.predict(training, texts, seed)]
    return replace(found, predict=joined)


def scored(labelled: Labelled, part: str, folder: Path, python: Path,
           run: Callable[..., dict[str, Any]]) -> list[dict[str, Any]]:
    """Every system on one part, learned from the training part only."""
    found = {item["system"].name: item for item in compared(labelled, folder, TRAINED, SEEDS, part, python, run)}
    return [found.get(name) or measure(system(name), labelled, part) for name in (*CANDIDATES, *CONTROLS)]


def each_seed(result: Mapping[str, Any]) -> list[float]:
    """The macro-F1 of all five seeds. One run stands for all of them when a system has no random step."""
    values = [score["macro_f1"] for *_, score in result["runs"]]
    return values if len(values) > 1 else values * len(SEEDS)


def one_answer(result: Mapping[str, Any]) -> list[Prediction]:
    """One answer for each note: the class with the highest probability, as a mean over the seeds."""
    runs = [found for _, found, _ in result["runs"]]
    if runs[0][0].chances is None:
        return list(runs[0])
    rows = [{name: mean(row.chances.get(name, 0.0) for row in rows) for name in CLASSES} for rows in zip(*runs)]
    return [Prediction(max(row, key=row.get), row) for row in rows]


def among_first(truth: Sequence[str], order: Sequence[float], size: int = FIRST) -> float:
    """Silent notes among the first ones when sorted by probability.

    Notes with the same probability have no order, so they count with the number that a random order would give.
    """
    groups = defaultdict(list)
    for right, value in zip(truth, order, strict=True):
        groups[value].append(right == SILENT)
    found, left = 0.0, size
    for value in sorted(groups, reverse=True):
        taken = min(left, len(groups[value]))
        found += taken * sum(groups[value]) / len(groups[value])
        left -= taken
    return found


def wilson(count: int, total: int) -> list[float]:
    """The 95% interval of a share."""
    share, square = count / total, Z ** 2 / total
    middle, half = share + square / 2, (square * share * (1 - share) + square ** 2 / 4) ** .5
    return [max(0.0, (middle - half) / (1 + square)), min(1.0, (middle + half) / (1 + square))]


def totals(result: Mapping[str, Any]) -> dict[str, Any]:
    """The numbers of one system. No note and no single answer is in them."""
    truth, answers = [label for _, label in result["asked"]], one_answer(result)
    labels, seeds = [item.label for item in answers], each_seed(result)
    silent = truth.count(SILENT)
    hits = sum(one == two == SILENT for one, two in zip(truth, labels))
    right = sum(one == two for one, two in zip(truth, labels))
    order = [float(item.label == SILENT) if item.chances is None else item.chances[SILENT] for item in answers]
    return {"system": result["system"].name,
            "macro_f1": {"each_seed": seeds, "mean": mean(seeds), "lowest": min(seeds), "highest": max(seeds)},
            "random_step": not result["seeds_change_nothing"],
            "silent_found": [hits, silent], "silent_found_interval": wilson(hits, silent),
            "false_alarms": [labels.count(SILENT) - hits, len(truth) - silent],
            "right": [right, len(truth)], "right_interval": wilson(right, len(truth)),
            "silent_among_first": among_first(truth, order)}


def decide(found: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The frozen rule: a larger system replaces the present choice only with a clear gain in most seeds."""
    scores = {item["system"]: item["macro_f1"]["each_seed"] for item in found}
    chosen, steps = CANDIDATES[0], []
    for name in CANDIDATES[1:]:
        gain = mean(scores[name]) - mean(scores[chosen])
        better = sum(new > old for new, old in zip(scores[name], scores[chosen], strict=True))
        # A gain of exactly 0.03 must not fail because of the last digit of a float.
        replaces = gain >= MARGIN - 1e-9 and better >= SEEDS_NEEDED
        steps.append({"system": name, "against": chosen, "gain": gain, "better_seeds": better, "replaces": replaces})
        chosen = name if replaces else chosen
    return {"system": chosen, "steps": steps}


def floor(found: Sequence[Mapping[str, Any]], chosen: str) -> dict[str, Any]:
    """Whether the choice is useful enough. The answer never leads to another choice."""
    by_name = {item["system"]: item for item in found}
    hits, silent = by_name[chosen]["silent_found"]
    enough = hits / silent >= FLOOR - 1e-9
    above = by_name[chosen]["macro_f1"]["mean"] > by_name["majority"]["macro_f1"]["mean"]
    return {"finds_enough": enough, "above_majority": above, "met": enough and above}


def numbers_of_notes(labelled: Labelled, entries: Sequence[ReleaseEntry], annotator: str,
                     folder: Path) -> dict[str, dict[str, int]]:
    """How many notes of each part have each class. Unsure ones are counted here and used nowhere."""
    from .labels import read_labels
    unsure = {item.id for item in read_labels(annotator, folder).labels if item.label == UNSURE}
    counts: dict[str, Counter] = defaultdict(Counter)
    for entry, label in labelled:
        counts[part_of(entry.release)][label] += 1
    for entry in entries:
        counts[part_of(entry.release)][UNSURE] += entry.id in unsure
    return {part: {name: count[name] for name in (SILENT, OTHER, UNSURE)} for part, count in counts.items()}


def leading_words(labelled: Labelled, details: Sequence[Mapping[str, Any]], size: int = 10) -> list[dict[str, Any]]:
    """What counts most for "silent" in the word-count model: the largest weights, as a mean over its five seeds.

    A word that the model of a seed does not use counts as 0 there.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    known = divided(labelled, "train")
    weights: dict[str, float] = defaultdict(float)
    for seed, chosen in zip(SEEDS, details, strict=True):
        vectors = TfidfVectorizer(lowercase=True, min_df=2, sublinear_tf=True, **FEATURES[chosen["chosen_features"]])
        rows = vectors.fit_transform([entry.text_without_tag for entry, _ in known])
        model = logistic(seed, chosen["chosen_strength"]).fit(rows, [label for _, label in known])
        # With two classes the model has one row of weights, and it points to the second class.
        sign = 1 if model.classes_[1] == SILENT else -1
        for word, weight in zip(vectors.get_feature_names_out(), model.coef_[0]):
            weights[str(word)] += sign * float(weight) / len(SEEDS)
    first = sorted(weights, key=lambda word: (-weights[word], word))[:size]
    return [{"word": word, "weight": round(weights[word], 3)} for word in first]


def frozen_settings(name: str) -> dict[str, Any]:
    """The settings of the choice, the rule, the floor and the code, so that no later edit passes as the choice."""
    return {**{key.replace("_", "-").lower(): value for key, value in system(name).settings.items()},
            "classes": ",".join(CLASSES), "seeds": ",".join(map(str, SEEDS)), "margin": MARGIN,
            "seeds-needed": SEEDS_NEEDED, "floor": FLOOR, "source": source_settings(*SOURCES)["source_digest"]}


def save_totals(content: Mapping[str, Any], path: Path) -> None:
    replace_file(path, (json.dumps(content, indent=1, ensure_ascii=True) + "\n").encode("ascii"))


def read_totals(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise LabelError(f"{path.name} is missing or damaged.") from None


def mistakes_page(result: Mapping[str, Any], labels: Mapping[str, str]) -> str:
    """For the person who labelled, in the private folder. It holds texts beside labels, so it never enters Git."""
    lines = ["# Validation notes that the choice got wrong", "",
             f"System: {result['system'].name}. Private: this page shows labels. Reading it is optional, and nothing "
             "has to be changed. Labels stay as they are.", ""]
    for (entry, right), answer in zip(result["asked"], one_answer(result), strict=True):
        if answer.label != right:
            sure = "" if answer.chances is None else f", probability of silent {answer.chances[SILENT]:.2f}"
            lines += [f"## {entry.id}", "", f"Your label: {labels[entry.id]}. The program said: {answer.label}{sure}.",
                      "", *(f"> {line}" for line in entry.text_without_tag.splitlines()), ""]
    return "\n".join(lines) + "\n"


def train_silent(annotator: str, *, folder: Path = FOLDER, runs: Path = RUNS["effects"], data: Path = DATA,
                 path: Path = TOTALS, python: Path = PYTHON,
                 run: Callable[..., dict[str, Any]] = one_seed) -> dict[str, Any]:
    """Train on the training part, compare on the validation part, and save the choice once."""
    from .labels import MISTAKES, choice_path, is_ignored
    place = choice_path("silent", annotator, folder)
    if place.exists():
        raise LabelError("A choice was saved already. It is not made again, because more tries would find a lucky one.")
    if not is_ignored(runs / MISTAKES):
        raise LabelError("The folder for the private page is not ignored by Git, so nothing is trained.")
    entries = load_entries(data=data)
    original = with_effects(entries, annotator, folder)
    labelled = two_classes(original)
    require_open(labelled, "validation")
    require_apart(labelled)
    require_classes(labelled, CLASSES)
    results = scored(labelled, "validation", runs, python, run)
    found = [totals(item) for item in results]
    chosen = decide(found)
    by_name = {item["system"].name: item for item in results}
    words = leading_words(labelled, by_name[SIMPLE]["details"])
    choice = freeze_choice(place, chosen["system"], frozen_settings(chosen["system"]), labels_digest(original), data)
    content = {"results_version": 1, "seeds": list(SEEDS), "margin": MARGIN, "seeds_needed": SEEDS_NEEDED, "floor": FLOOR,
               "notes": numbers_of_notes(labelled, entries, annotator, folder),
               "validation": {"systems": found, "steps": chosen["steps"]},
               "choice": choice.model_dump(mode="json"), "words": words, "test": None}
    save_totals(content, path)
    runs.mkdir(parents=True, exist_ok=True)
    page = mistakes_page(by_name[chosen["system"]], {entry.id: label for entry, label in original})
    replace_file(runs / MISTAKES, page.encode("utf-8"))
    return content


def score_silent(annotator: str, *, folder: Path = FOLDER, runs: Path = RUNS["effects"], data: Path = DATA,
                 path: Path = TOTALS, log: Path = OPENINGS, python: Path = PYTHON,
                 run: Callable[..., dict[str, Any]] = one_seed) -> tuple[dict[str, Any], list[RunRecord]]:
    """Score the frozen choice on the test part, once, with every other system beside it in the same opening.

    Everything is compared before the file is opened. The others are shown for comparison and cannot change the choice.
    """
    from .labels import choice_path
    require_unscored(log)
    place = choice_path("silent", annotator, folder)
    choice = read_choice(place, read_split(data))
    if choice.system not in CANDIDATES or choice.settings != frozen_settings(choice.system):
        raise TestPartClosed("The test part stays closed: the code or the settings changed after the choice was frozen.")
    if choice.labels_digest != labels_digest(with_effects(load_entries(data=data), annotator, folder)):
        raise TestPartClosed("The test part stays closed: the training or validation labels changed after the choice was "
                             "frozen.")
    content = read_totals(path)
    if content.get("choice") != choice.model_dump(mode="json") or content.get("test") is not None:
        raise TestPartClosed(f"The test part stays closed: {path.name} does not show this choice, or it has a score.")
    entries = load_entries(("train", "validation", "test"), choice=place, data=data, log=log)
    labelled = two_classes(with_effects(entries, annotator, folder))
    if {label for _, label in divided(labelled, "test")} != set(CLASSES):
        raise LabelError("The test part needs notes of both classes.")
    results = scored(labelled, "test", runs, python, run)
    found = [totals(item) for item in results]
    truth = [label for _, label in results[0]["asked"]]
    content |= {"notes": numbers_of_notes(labelled, entries, annotator, folder),
                "test": {"scored_at": now(), "systems": found, "floor": floor(found, choice.system),
                         "among_first": FIRST, "expected_among_first": among_first(truth, [0.0] * len(truth))}}
    kept = records(results, found, labelled, choice, read_split(data)["digests"])
    record_scoring(choice.digest, log)
    # The command shows the score first and saves it then, because it cannot be taken again when the saving fails.
    return content, kept


def records(results: Sequence[Mapping[str, Any]], found: Sequence[Mapping[str, Any]], labelled: Labelled, choice: Choice,
            split: Mapping[str, str]) -> list[RunRecord]:
    """One record for each system, with totals only. Its counts come from the mean of the five seeds."""
    fixed = source_settings(*SOURCES) | library() | {
        "data_name": DATA_NAME, "target": "effects", "classes": ",".join(CLASSES), "scored_part": "test",
        "labels": "private", "choice": choice.digest, "seeds": ",".join(map(str, SEEDS)),
        "training_notes": len(divided(labelled, "train"))}
    data = digest({"split": split, "target": DATA_NAME, "labels": choice.labels_digest})
    kept = []
    for result, item in zip(results, found, strict=True):
        shares = (("silent-found", item["silent_found"]), ("false-silent", item["false_alarms"]),
                  ("right-answers", item["right"]))
        metrics = [{"name": name, "kind": "share", "numerator": top, "denominator": bottom}
                   for name, (top, bottom) in shares]
        metrics += [{"name": "macro-f1", "kind": "value", "numerator": item["macro_f1"]["mean"], "denominator": 1},
                    {"name": "silent-in-first-ten", "kind": "mean", "numerator": item["silent_among_first"],
                     "denominator": FIRST}]
        kept.append(new_record(
            command=["python", "-m", "evals.change_classifier", "test-silent"], data_hash=data, seed=None,
            system=item["system"], system_type=result["system"].kind,
            configuration={**fixed, **{f"model.{key}": value for key, value in result["system"].settings.items()}},
            metrics=metrics, cases=[]))
    return kept
