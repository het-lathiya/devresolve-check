"""Train on the training releases, score on the validation releases, and open the test releases once at the end.

Two targets exist. "effects" are the labels of a person. "tags" are the marks of the scikit-learn project, such as
|Fix|. Tags say what kind of work was done and not what it does to existing code, so they only check the plumbing.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import repeat
from pathlib import Path
import platform
from statistics import mean
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import digest
from devresolve.changelog.collect import DATA
from devresolve.changelog.dataset import (OPENINGS, ChangelogError, Choice, TestPartClosed, freeze_choice,
                                             load_entries, part_of, read_choice, read_split, record_scoring,
                                             require_unscored)
from devresolve.contracts import ReleaseEntry, RunRecord, new_record
from devresolve.registry.source import source_settings

from .effects import FOLDER, UNSURE, LabelError
from .models import SEEDS, VECTORS, System, Training, systems
from .scoring import BINS, Prediction, brier, score

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.md"
# Everything that a run imports. The page and the guide are written for people and do not change a result.
SCOPE = ("src/devresolve/catalog/files.py", "src/devresolve/catalog/loader.py", "src/devresolve/catalog/schema.py",
         "src/devresolve/changelog", "src/devresolve/contracts.py", "src/devresolve/registry/source.py",
         "evals/change_classifier")
TAGS = ("api", "efficiency", "enhancement", "feature", "fix", "major-feature")
Labelled = list[tuple[ReleaseEntry, str]]


def with_tags(entries: Sequence[ReleaseEntry]) -> Labelled:
    """Notes without a tag or with several tags have no single right answer."""
    return [(entry, entry.tag) for entry in entries if entry.tag in TAGS]


def with_effects(entries: Sequence[ReleaseEntry], annotator: str, folder: Path = FOLDER) -> Labelled:
    from .labels import read_labels
    file = read_labels(annotator, folder)
    if file is None:
        raise LabelError(f"There are no labels of {annotator} yet.")
    known = {item.id: item.label for item in file.labels if item.label != UNSURE}
    return [(entry, known[entry.id]) for entry in entries if entry.id in known]


def labels_digest(labelled: Labelled) -> str:
    """Training and validation labels only. Labels of the test part may be added after a choice was frozen."""
    return digest(sorted((entry.id, label) for entry, label in labelled if part_of(entry.release) != "test"))


def divided(labelled: Labelled, part: str) -> Labelled:
    return [pair for pair in labelled if part_of(pair[0].release) == part]


def measure(system: System, labelled: Labelled, part: str = "validation") -> dict[str, Any]:
    """One result for each seed. When all seeds agree in every probability, there is one result and it says so."""
    known, asked = divided(labelled, "train"), divided(labelled, part)
    if len({label for _, label in known}) < 2 or not asked:
        raise LabelError(f"At least two classes in the training part and one label in the {part} part are needed.")
    # The model sees the text without its tag and nothing else about a note.
    training = Training([entry.text_without_tag for entry, _ in known], [label for _, label in known],
                        [entry.duplicate_group for entry, _ in known])
    texts, truth = [entry.text_without_tag for entry, _ in asked], [label for _, label in asked]
    runs = [(seed, system.predict(training, texts, seed)) for seed in SEEDS]
    same = all(found == runs[0][1] for _, found in runs)
    return {"system": system, "asked": asked, "seeds_change_nothing": same,
            "runs": [(None if same else seed, found, score(truth, found)) for seed,
                     found in (runs[:1] if same else runs)]}


def measured(labelled: Labelled, target: str) -> list[dict[str, Any]]:
    return [measure(system, labelled) for system in systems(target).values()]


def library() -> dict[str, str]:
    try:
        import numpy
        import sklearn
    except ImportError:
        return {}
    return {"scikit_learn": sklearn.__version__, "numpy": numpy.__version__, "python": platform.python_version()}


def case(entry: ReleaseEntry, label: str, found: Prediction) -> dict[str, Any]:
    right = found.label == label
    values: dict[str, Any] = {"label": label, "accuracy": int(right), "recall": int(right)}
    if found.chances is not None:
        values |= {"confidence": found.chances[found.label], "brier": brier(label, found.chances)}
    return {"case": entry.id, "family": entry.module, "outcome": found.label, "correct": right, "values": values}


def metrics(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    found = [{"name": "accuracy", "kind": "share", "numerator": result["correct"], "denominator": result["cases"]},
             {"name": "macro-f1", "kind": "value", "numerator": result["macro_f1"], "denominator": 1}]
    found += [{"name": "recall", "slice": f"label:{name}", "kind": "share", "numerator": value["found"],
               "denominator": value["of"]}
              for name, value in result["recall"].items()]
    if result["brier"] is not None:
        found += [{"name": "brier", "kind": "mean", "numerator": result["brier"] * result["cases"],
                   "denominator": result["cases"]},
                  {"name": "calibration-error", "kind": "value", "numerator": result["calibration_error"],
                   "denominator": 1}]
    return found


def records(results: Sequence[Mapping[str, Any]], labelled: Labelled, target: str, part: str = "validation",
            command: str | None = None, scope: Sequence[str] = SCOPE) -> list[RunRecord]:
    """Labels of a person are private. Their records hold totals and no single case."""
    split = read_split()
    words = [command] if command else ["test" if part == "test" else "baselines", "--target", target]
    fixed = source_settings(*scope) | library() | {
        "target": target, "scored_part": part, "calibration_bins": BINS, "seeds": ",".join(map(str, SEEDS)),
        "training_notes": len(divided(labelled, "train"))}
    data = digest({"split": split["digests"], "target": target, "part": part, "labels": labels_digest(labelled)})
    return [new_record(command=["python", "-m", "evals.change_classifier", *words],
                       data_hash=data, seed=seed, system=result["system"].name, system_type=result["system"].kind,
                       configuration={**fixed,
                                      **{f"model.{key}": value for key, value in result["system"].settings.items()},
                                      **more, "seeds_change_nothing": result["seeds_change_nothing"]},
                       metrics=metrics(values),
                       cases=[case(entry, label, one) for (entry, label), one in zip(result["asked"], found)]
                       if target == "tags" else [])
            for result in results
            # Some systems choose a setting or stop at another epoch with every seed.
            for (seed, found, values), more in zip(result["runs"], result.get("details") or repeat({}))]


def write_records(path: Path, found: Sequence[RunRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_file(path, ("[\n" + ",\n".join(item.model_dump_json() for item in found) + "\n]\n").encode("utf-8"))


def summary(result: Mapping[str, Any]) -> dict[str, Any]:
    """The mean over the seeds, and the lowest and highest macro-F1."""
    scores = [values for _, _, values in result["runs"]]
    stated = scores[0]["brier"] is not None
    names = scores[0]["recall"]
    labels = {tuple(item.label for item in found) for _, found, _ in result["runs"]}
    seeds = "labels and probabilities" if len(labels) > 1 else "probabilities only"
    if result["seeds_change_nothing"]:
        seeds = "no effect"
    return {"system": result["system"].name, "seeds": seeds,
            "cases": scores[0]["cases"], "correct": mean(item["correct"] for item in scores),
            "macro_f1": mean(item["macro_f1"] for item in scores),
            "macro_f1_range": [min(item["macro_f1"] for item in scores), max(item["macro_f1"] for item in scores)],
            "recall": {name: {"found": mean(item["recall"][name]["found"] for item in scores), "of": names[name]["of"]}
                       for name in names},
            "calibration_error": mean(item["calibration_error"] for item in scores) if stated else None,
            "brier": mean(item["brier"] for item in scores) if stated else None}


def freeze(name: str, labelled: Labelled, path: Path) -> Choice:
    """Fix one system after the validation scores and before the test part is opened."""
    chosen = systems("effects").get(name)
    if chosen is None:
        raise ChangelogError(f"Choose one of {', '.join(systems('effects'))}.")
    return freeze_choice(path, name, frozen_settings(chosen), labels_digest(labelled))


def frozen_settings(system: System) -> dict[str, Any]:
    """Settings, features and the source code itself, so that a later edit does not pass as the frozen choice."""
    return {**{key.replace("_", "-").lower(): value for key, value in system.settings.items()},
            "features": digest({key: str(value) for key, value in VECTORS.items()}),
            "source": source_settings(*SCOPE)["source_digest"]}


def test_choice(path: Path, annotator: str, folder: Path = FOLDER, data: Path = DATA,
                log: Path = OPENINGS) -> tuple[list, Labelled]:
    """Score the frozen choice on the test releases, once. Everything is compared before the file is opened.

    A run that stops before its score exists leaves the line "scoring" and does not count. The line "scored" does.
    """
    require_unscored(log)
    choice = read_choice(path, read_split(data))
    chosen = systems("effects").get(choice.system)
    if chosen is None:
        raise TestPartClosed("The test part stays closed: this command does not score the system of this choice.")
    known = with_effects(load_entries(data=data), annotator, folder)
    if choice.settings != frozen_settings(chosen):
        raise TestPartClosed("The test part stays closed: the code or the settings changed "
                             "after the choice was frozen.")
    if choice.labels_digest != labels_digest(known):
        raise TestPartClosed("The test part stays closed: the training or validation labels changed "
                             "after the choice was frozen.")
    labelled = with_effects(load_entries(("train", "validation", "test"), choice=path, data=data, log=log), annotator,
                            folder)
    found = [measure(chosen, labelled, "test")]
    record_scoring(choice.digest, log)
    return found, labelled


test_choice.__test__ = False


def number(value: float) -> str:
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.1f}"


def row(item: Mapping[str, Any], names: Sequence[str]) -> str:
    low, high = item["macro_f1_range"]
    span = f"{item['macro_f1']:.3f}" + (f" ({low:.3f} to {high:.3f})" if low != high else "")
    stated = [f"{item[key]:.3f}" if item[key] is not None else "none" for key in ("calibration_error", "brier")]
    recall = [f"{number(item['recall'][name]['found'])}/{item['recall'][name]['of']}" for name in names]
    return "| " + " | ".join([item["system"], item["seeds"], f"{number(item['correct'])}/{item['cases']}", span,
                              *recall, *stated]) + " |"


def page(found: Sequence[Mapping[str, Any]], labelled: Labelled) -> str:
    """The tracked page of the plumbing check. It is only written for tags."""
    names = sorted(found[0]["recall"])
    counts = Counter(label for _, label in divided(labelled, "train"))
    head = ["System", "Seeds change", "Correct", "Macro-F1", *(f"Recall {name}" for name in names), "Calibration error",
            "Brier"]
    sizes = {part: len(divided(labelled, part)) for part in ("train", "validation")}
    shares = ", ".join(f"{name} {counts[name]}" for name in sorted(counts))
    return f"""# Plumbing check on tags

**These are not results about breaking or silent changes.** The systems learned the tags that the scikit-learn
project puts on its own notes. A tag names the kind of work. A `Fix` can change results, stop code or change
nothing. No effect label is used on this page. The check only shows that data, training and scoring work together.

The tag was removed from the text. Words such as "Fixed a bug" stay, because they are part of the note, so a tag is
easier to guess than an effect.

These systems were not tuned. [The check of the training code](training-results.md) compares a tuned one with a small
encoder on the same notes.

This check used training and validation notes only. No system that learned tags has been scored on the test releases.
The test notes are not unread: drawing the lists, labelling and the export for a second person read them, without
their tags. Every opening through the loader is logged on the computer where it happens.

Trained on {sizes["train"]} notes of 0.20 to 1.3: {shares}.
Scored on {sizes["validation"]} notes of 1.4 and 1.5. Notes without a tag or with several tags are left out.

| {" | ".join(head)} |
| {" | ".join("---" for _ in head)} |
{chr(10).join(row(item, names) for item in found)}

Seeds: every system ran with the seeds {", ".join(map(str, SEEDS))}. "no effect" means that all five runs gave the
same labels and probabilities, because the method has no random step. Five equal runs are one result and not five
confirmations. For the linear SVM the seed also chooses the folds that turn distances into probabilities. Where runs
differ, the counts are means, and brackets show the lowest and highest macro-F1.

Macro-F1 is the mean over the classes that occur in the scored part. The calibration error compares the probability
of the predicted class with the real accuracy in {BINS} bins of equal width. The Brier score is the squared distance
over all classes, from 0 to 2. `keyword-rules` gives no probability. The labels of `shuffled-labels` were put in
random order before training.

Repeat: `python -m evals.change_classifier baselines --target tags --write-results`
"""


__all__ = ["RESULTS", "freeze", "measured", "page", "records", "summary", "test_choice", "with_effects",
           "with_tags", "write_records"]
