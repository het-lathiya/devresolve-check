"""Compare a small fine-tuned encoder with a tuned word-count model: the same notes, the same seeds, no test part.

    python -m evals.change_classifier.training --system tuned-tfidf --seed 0

This checks the code on the tags of the scikit-learn project and needs no private label. The word counts run here. The
encoder runs in a process of its own, with the Python of the optional environment. Every finished seed is saved, so a
stopped command continues where it stopped.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
import json
from pathlib import Path
import random
from statistics import mean, stdev
import subprocess
import sys
from typing import Any

from devresolve.catalog.files import replace_file
from devresolve.catalog.schema import digest
from devresolve.changelog.dataset import (DATA, ChangelogError, TestPartClosed, freeze_choice, leaks, load_entries,
                                             part_of)
from devresolve.contracts import ROOT, RunRecord
from devresolve.registry.source import source_settings

from .effects import EFFECTS, FOLDER, LabelError
from .models import SEEDS, System, Training, fitted_logistic, majority
from .runs import (SCOPE, Labelled, divided, labels_digest, number, records, summary, with_tags,
                   write_records)
from .scoring import Prediction, macro_f1, score

PAGE = Path(__file__).resolve().parent / "training-results.md"
PYTHON = ROOT / ".local" / "envs" / "retrieval" / "Scripts" / "python.exe"
PINNED = "evals/retrieval_study/models.json"
# What a finished seed depends on. The two files of the retrieval study check and load the encoder.
SOURCES = (*SCOPE, "evals/retrieval_study/models.py", PINNED)
RUNS = {"tags": ROOT / "data" / "generated" / "training", "effects": ROOT / "data" / "private" / "training"}

# Everything below was fixed before any score of this comparison was seen.
FOLDS = 5
STRENGTHS = (0.3, 1.0, 3.0, 10.0, 30.0)
FEATURES: dict[str, dict[str, Any]] = {
    "words": {"ngram_range": (1, 1), "token_pattern": r"(?u)\b\w+\b"},
    "words-and-pairs": {"ngram_range": (1, 2), "token_pattern": r"(?u)\b\w+\b"},
    "letters": {"analyzer": "char_wb", "ngram_range": (2, 5)}}
HELD_OUT = 0.15
COMMON = {"batch": 16, "length": 128, "weight_decay": 0.01, "warm_up": 0.1, "dropout": 0.1, "clip": 1.0, "threads": 4}
ENCODERS = {"frozen-encoder": {**COMMON, "epochs": 60, "patience": 10, "encoder_rate": 0.0, "head_rate": 1e-2},
            "fine-tuned-encoder": {**COMMON, "epochs": 4, "patience": 2, "encoder_rate": 5e-5, "head_rate": 1e-3}}
# Few notes make short epochs. Then the encoder gets more of them, up to this number of steps.
STEPS = 320
SIMPLE, FROZEN, TRANSFORMER = "tuned-tfidf", "frozen-encoder", "fine-tuned-encoder"
SYSTEMS = ("majority", SIMPLE, FROZEN, TRANSFORMER)
# The encoder needs another 100 MB and another library. A smaller gain than this does not pay for them.
MARGIN = 0.03
# With fewer notes than this, one note moves the recall of a class by more than a fifth.
MINIMUM = {"train": 10, "validation": 5}
TITLES = {"train": "training", "validation": "validation"}


def require_open(labelled: Labelled, part: str) -> None:
    """This comparison never touches the test releases, whoever asks and however the notes got here."""
    if part != "validation" or any(part_of(entry.release) == "test" for entry, _ in labelled):
        raise TestPartClosed("The test part stays closed. Training and choosing use the training and validation "
                             "releases only, and a separate decision opens the test releases later.")


def require_classes(labelled: Labelled, classes: Sequence[str] = EFFECTS) -> None:
    """Refuse before any training when a class is missing or too rare to be learned or scored."""
    short = []
    for part, least in MINIMUM.items():
        counts = Counter(label for _, label in divided(labelled, part))
        short += [f"{name} {counts[name]} of {least} in the {TITLES[part]} part"
                  for name in classes if counts[name] < least]
    if short:
        raise LabelError(f"There are too few labels to train and compare: {', '.join(short)}. Label more notes. "
                         "Unsure does not count.")


def require_apart(labelled: Labelled) -> None:
    """The split was checked when it was frozen. This looks again at exactly the notes that a model gets."""
    if found := leaks({part: [entry for entry, _ in divided(labelled, part)] for part in ("train", "validation")}):
        raise ChangelogError(f"The split leaks: {found[0]}.")


def hold_out(labels: Sequence[str], groups: Sequence[str], share: float, seed: int) -> list[int]:
    """Places of training notes that only decide when the training stops: a share of every class, near copies together.

    Every class keeps at least one group for the training.
    """
    members = defaultdict(list)
    for place, group in enumerate(groups):
        members[group].append(place)
    by_class = defaultdict(list)
    for group, places in members.items():
        by_class[labels[places[0]]].append(group)
    chosen = []
    for label in sorted(by_class):
        names = sorted(by_class[label])
        random.Random(f"{seed}:{label}").shuffle(names)
        wanted, taken = max(1, round(share * sum(len(members[name]) for name in names))), 0
        for name in names[:-1]:
            if taken >= wanted:
                break
            chosen += members[name]
            taken += len(members[name])
    return sorted(chosen)


def tuned_tfidf(training: Training, asked: Sequence[str], seed: int) -> dict[str, Any]:
    """Choose features and strength on folds of the training part, then fit once on all of it."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import StratifiedGroupKFold

    def vectors(name: str):
        return TfidfVectorizer(lowercase=True, min_df=2, sublinear_tf=True, **FEATURES[name])

    folds = list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(training.texts, training.labels,
                                                                                    training.groups))
    scores = {}
    for name in FEATURES:
        found = {strength: [""] * len(training.texts) for strength in STRENGTHS}
        for known, hidden in folds:
            features = vectors(name)
            seen = features.fit_transform([training.texts[place] for place in known])
            unseen = features.transform([training.texts[place] for place in hidden])
            for strength in STRENGTHS:
                rows = fitted_logistic(seen, [training.labels[place] for place in known], unseen, seed, strength)
                for place, row in zip(hidden, rows):
                    found[strength][place] = row.label
        # One score over all folds. A rare class has too few notes for a score of each fold.
        scores |= {(name, strength): macro_f1(training.labels, labels) for strength, labels in found.items()}
    # The first one wins a tie, and the order goes from simple to large.
    name, strength = max(scores, key=scores.get)
    features = vectors(name)
    rows = fitted_logistic(features.fit_transform(training.texts), training.labels, features.transform(asked), seed,
                           strength)
    classes = sorted(set(training.labels))
    return {"classes": classes, "chances": [[row.chances[label] for label in classes] for row in rows],
            "features": name, "strength": strength, "folds_macro_f1": scores[name, strength]}


def stored(path: Path, compute: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """A finished seed is read again and not computed again. Its name holds a hash of everything it depends on."""
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    result = compute()
    replace_file(path, json.dumps(result).encode("utf-8"))
    return result


def run_encoder(job: dict[str, Any], target: Path, python: Path) -> dict[str, Any]:
    """Start the encoder in its own environment. It gets the texts of the scored notes and not their labels."""
    if not python.is_file():
        raise LabelError("The encoder needs the optional environment with torch. The README says how to create it.")
    source = target.with_suffix(".job")
    replace_file(source, json.dumps(job).encode("utf-8"))
    try:
        code = subprocess.run([str(python), "-m", "evals.change_classifier.encoder", str(source), str(target)],
                              cwd=ROOT).returncode
    finally:
        source.unlink(missing_ok=True)
    if code or not target.is_file():
        raise LabelError(f"The encoder stopped with code {code}. The same command continues after the last epoch.")
    return json.loads(target.read_text(encoding="utf-8"))


def schedule(settings: dict[str, Any], notes: int) -> dict[str, Any]:
    """The settings with the number of epochs for this number of training notes."""
    epochs = max(settings["epochs"], -(-STEPS // -(-notes // settings["batch"])))
    return {**settings, "epochs": epochs, "patience": max(settings["patience"], epochs // 4)}


def one_seed(name: str, training: Training, asked: Sequence[str], seed: int, folder: Path,
             python: Path = PYTHON) -> dict[str, Any]:
    settings, held = {"folds": FOLDS, "strengths": STRENGTHS, "features": list(FEATURES)}, []
    if name in ENCODERS:
        held = hold_out(training.labels, training.groups, HELD_OUT, seed)
        settings = schedule(ENCODERS[name], len(training.texts) - len(held))
    job = {"system": name, "seed": seed, "settings": settings, "texts": list(training.texts),
           "labels": list(training.labels), "asked": list(asked), "held_out": held,
           "source": source_settings(*SOURCES)["source_digest"]}
    job["key"] = digest([job, list(training.groups)])
    path = folder / f"{name}-{seed}-{job['key'][:16]}.json"
    if name in ENCODERS:
        return stored(path, lambda: run_encoder(job, path, python))
    return stored(path, lambda: tuned_tfidf(training, asked, seed))


def predictions(result: dict[str, Any]) -> list[Prediction]:
    rows = [dict(zip(result["classes"], row)) for row in result["chances"]]
    return [Prediction(max(chances, key=chances.get), chances) for chances in rows]


def described(name: str) -> System:
    """The fixed settings of a system. It has no function of its own, because one_seed runs it."""
    if name == "majority":
        return System(name, "deterministic", majority, {})
    if name == SIMPLE:
        return System(name, "local_model", None, {
            "features": ",".join(FEATURES), "strengths": ",".join(map(str, STRENGTHS)), "tuning_folds": FOLDS,
            "class_weight": "balanced"})
    return System(name, "local_model", None, {**ENCODERS[name], "steps": STEPS, "held_out_share": HELD_OUT,
                                              "class_weight": "balanced"})


def details(name: str, result: dict[str, Any]) -> dict[str, Any]:
    """What one seed adds to its record: the settings it chose, or the encoder and where the training stopped."""
    if name == SIMPLE:
        return {"chosen_features": result["features"], "chosen_strength": result["strength"]}
    model = json.loads((ROOT / PINNED).read_text(encoding="utf-8"))["embedder"]
    return {"model_id": model["id"], "model_revision": model["revision"], "model_hash": digest(model["files"]),
            "model_licence": model["licence"], "torch": result["torch"], "transformers": result["transformers"],
            "epochs_run": len(result["history"]), "best_epoch": result["best_epoch"],
            "training_seconds": result["training_seconds"]}


def study(labelled: Labelled, folder: Path, *, names: Sequence[str] = SYSTEMS, seeds: Sequence[int] = SEEDS,
          part: str = "validation", python: Path = PYTHON,
          run: Callable[..., dict[str, Any]] = one_seed) -> list[dict[str, Any]]:
    """Every system with every seed, in the form that the pages and the records of the baselines use."""
    require_open(labelled, part)
    require_apart(labelled)
    return compared(labelled, folder, names, seeds, part, python, run)


def compared(labelled: Labelled, folder: Path, names: Sequence[str], seeds: Sequence[int], part: str, python: Path,
             run: Callable[..., dict[str, Any]]) -> list[dict[str, Any]]:
    """The training itself. It does not ask whether a part is open, so every caller has to."""
    known, asked = divided(labelled, "train"), divided(labelled, part)
    training = Training([entry.text_without_tag for entry, _ in known], [label for _, label in known],
                        [entry.duplicate_group for entry, _ in known])
    texts, truth = [entry.text_without_tag for entry, _ in asked], [label for _, label in asked]
    results = []
    for name in names:
        if name == "majority":
            found = [(None, majority(training, texts, 0), {})]
        else:
            rows = [(seed, run(name, training, texts, seed, folder, python)) for seed in seeds]
            found = [(seed, predictions(row), details(name, row)) for seed, row in rows]
        results.append({"system": described(name), "asked": asked, "seeds_change_nothing": name == "majority",
                        "runs": [(seed, rows, score(truth, rows)) for seed, rows, _ in found],
                        "details": [more for *_, more in found]})
    return results


def totals(result: dict[str, Any]) -> dict[str, Any]:
    """Macro-F1 and accuracy of every seed, their mean and their standard deviation."""
    scores = [values for *_, values in result["runs"]]
    found = {"system": result["system"].name, "seeds": [seed for seed, *_ in result["runs"]],
             "cases": scores[0]["cases"]}
    for name, values in (("macro_f1", [item["macro_f1"] for item in scores]),
                         ("accuracy", [item["correct"] / item["cases"] for item in scores])):
        found[name] = {"each_seed": values, "mean": mean(values), "spread": stdev(values) if len(values) > 1 else None}
    return found


def decide(found: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The frozen rule. Only the fine-tuned encoder can replace the simple model, the frozen one is a comparison."""
    means = {item["system"]: item["macro_f1"]["mean"] for item in found}
    gain = means[TRANSFORMER] - means[SIMPLE]
    # A gain of exactly 0.03 must not fail because of the last digit of a float.
    return {"system": TRANSFORMER if gain >= MARGIN - 1e-9 else SIMPLE, "gain": gain, "needed": MARGIN}


def train_effects(labelled: Labelled, annotator: str, *, folder: Path = FOLDER, runs: Path = RUNS["effects"],
                  data: Path = DATA, python: Path = PYTHON,
                  run: Callable[..., dict[str, Any]] = one_seed) -> dict[str, Any]:
    """Train every system on the labels of a person, choose with the frozen rule, and save the choice once."""
    from .labels import choice_path
    path = choice_path("training", annotator, folder)
    if path.exists():
        raise LabelError("A choice was saved already. It is not made again, because more tries would find a lucky one.")
    require_open(labelled, "validation")
    require_classes(labelled)
    found = [totals(item) for item in study(labelled, runs, python=python, run=run)]
    choice = decide(found)
    settings = {key.replace("_", "-"): value for key, value in described(choice["system"]).settings.items()}
    freeze_choice(path, choice["system"], {**settings, "source": source_settings(*SOURCES)["source_digest"],
                                           "gain": choice["gain"], "needed-gain": MARGIN,
                                           "seeds": ",".join(map(str, SEEDS))}, labels_digest(labelled), data)
    return {"systems": found, "choice": choice}


def study_records(results: Sequence[dict[str, Any]], labelled: Labelled) -> list[RunRecord]:
    return records(results, labelled, "tags", command="check-training", scope=SOURCES)


def table_row(item: dict[str, Any], key: str, title: str) -> str:
    values = item[key]
    seeds = [f"{value:.3f}" for value in values["each_seed"]]
    # One run stands for all seeds of a system without a random step.
    cells = [*(seeds if len(seeds) > 1 else seeds * len(SEEDS)), f"{values['mean']:.3f}",
             "no random step" if values["spread"] is None else f"{values['spread']:.3f}"]
    return f"| {item['system']} | {title} | {' | '.join(cells)} |"


def study_page(results: Sequence[dict[str, Any]], labelled: Labelled) -> str:
    """The tracked page of the comparison on tags."""
    found = [totals(item) for item in results]
    choice = decide(found)
    more = {item["system"].name: item["details"] for item in results}
    rows = [table_row(item, key, title) for key, title in (("macro_f1", "macro-F1"), ("accuracy", "accuracy"))
            for item in found]
    names = sorted(results[0]["runs"][0][2]["recall"])
    recall = [" | ".join([item["system"], *(f"{number(item['recall'][name]['found'])}/{item['recall'][name]['of']}"
                                            for name in names)]) for item in map(summary, results)]
    counted = Counter(f"{item['chosen_features']} with C {item['chosen_strength']:g}" for item in more[SIMPLE])
    chosen = ", ".join(f"{name} ({count} of {len(SEEDS)} seeds)" for name, count in counted.items())
    stops = {name: ", ".join(f"{item['best_epoch']} of {item['epochs_run']}" for item in more[name])
             for name in ENCODERS}
    notes = len(divided(labelled, "train"))
    seconds = mean(item["training_seconds"] for item in more[TRANSFORMER])
    fine, frozen, model = ENCODERS[TRANSFORMER], ENCODERS[FROZEN], more[TRANSFORMER][0]
    verdict = "would replace" if choice["system"] == TRANSFORMER else "would not replace"
    return f"""# Check of the training code on tags

**These are not results about breaking or silent changes.** Every system learned the tags that the scikit-learn
project puts on its own notes. A tag names the kind of work and not its effect on existing code. The numbers show that
the training code works from the text to the score. They say nothing about how well effects can be learned.

Trained on {notes} notes of 0.20 to 1.3 and scored on {found[0]["cases"]} notes of 1.4 and 1.5.
The test releases were not opened.

| System | Score | {" | ".join(f"Seed {seed}" for seed in SEEDS)} | Mean | Spread |
| --- | --- | {" | ".join("---" for _ in SEEDS)} | --- | --- |
{chr(10).join(rows)}

Spread is the standard deviation over the seeds. It shows the effect of chance in training. It does not show how much
the scores would move with other notes, and with {found[0]["cases"]} notes that is several hundredths.

Right answers for each tag, as a mean over the seeds:

| System | {" | ".join(names)} |
| --- | {" | ".join("---" for _ in names)} |
{chr(10).join(f"| {row} |" for row in recall)}

## The systems

- `majority` always names the most frequent tag.
- `{SIMPLE}` is a logistic regression on word or letter counts. For each seed, {len(FEATURES) * len(STRENGTHS)} settings
  were compared on {FOLDS} folds of the training part. Chosen: {chosen}.
- `{FROZEN}` keeps the encoder as it is and trains one new layer on its vectors.
  Best epoch for each seed: {stops[FROZEN]}.
- `{TRANSFORMER}` trains the encoder and the new layer. Best epoch for each seed:
  {stops[TRANSFORMER]}. One seed took {seconds:.0f} seconds on average, on {fine["threads"]} threads of a processor.

The encoder is `{model["model_id"]}` ({model["model_licence"]}),
revision `{model["model_revision"]}`. Its settings were fixed before any score was seen, and they were
not tuned:

| Setting | {FROZEN} | {TRANSFORMER} |
| --- | --- | --- |
| Most epochs, and epochs without a gain | {frozen["epochs"]}, {frozen["patience"]} | {fine["epochs"]}, {fine["patience"]} |
| Rate of the encoder | not trained | {fine["encoder_rate"]:g} |
| Rate of the new layer | {frozen["head_rate"]:g} | {fine["head_rate"]:g} |

Both use AdamW, batches of {fine["batch"]}, at most {fine["length"]} word pieces, dropout {fine["dropout"]:g}, class weights,
and a warm-up over the first {fine["warm_up"]:.0%} of the steps.

With fewer training notes, `{TRANSFORMER}` gets more epochs, up to {STEPS} steps in all.

A seed decides the start values, the order of the notes, the dropout, the folds, and which {HELD_OUT:.0%} of the training
notes decide when to stop. Near copies always stay together. The encoders therefore learn from fewer notes than
`{SIMPLE}`, which uses all of them after its settings are chosen.

## The rule for the real run

The fine-tuned encoder replaces the simple model only when its mean macro-F1 on the validation part is at least
{MARGIN} higher. On tags the difference is {choice["gain"]:+.3f}, so it {verdict} the simple model here. No choice was
saved from tags. The [study of silent changes](effects-results.md) asked for the same gain, and also for a better score
in at least 4 of 5 seeds.

Repeat: `python -m evals.change_classifier.training --write-results`
"""


def tag_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--system", action="append", choices=SYSTEMS, help="only this one, may be repeated")
    parser.add_argument("--seed", action="append", type=int, choices=SEEDS, help="only this one, may be repeated")
    parser.add_argument("--records", type=Path, help="write the runs as a JSON array")
    parser.add_argument("--write-results", action="store_true", help="write the tracked page, for the full comparison")
    parser.add_argument("--torch-python", type=Path, default=PYTHON, help="the Python of the optional environment")


def check_on_tags(options: argparse.Namespace) -> None:
    """The whole way from the text to the score, on the validation part. No private label is read."""
    labelled = with_tags(load_entries())
    found = study(labelled, RUNS["tags"], names=options.system or SYSTEMS, seeds=options.seed or SEEDS,
                  python=options.torch_python)
    if options.records:
        write_records(options.records, study_records(found, labelled))
    if options.write_results:
        PAGE.write_text(study_page(found, labelled), encoding="utf-8", newline="\n")
    print(json.dumps({"target": "Tags of the scikit-learn project. They are not effects.", "scored_part": "validation",
                      "systems": [totals(item) for item in found]}, indent=2))


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.change_classifier.training",
                                     description="Compare the encoder with a tuned baseline, on tags.")
    tag_arguments(parser)
    options = parser.parse_args(arguments)
    if options.write_results and (options.system or options.seed):
        parser.error("the tracked page needs every system and every seed")
    try:
        check_on_tags(options)
    except (ChangelogError, LabelError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except subprocess.SubprocessError:
        print("Error: A record names its commit, so --records needs a copy with Git.", file=sys.stderr)
        return 1
    except OSError as error:
        # The message of the system would show a path of this computer.
        print(f"Error: A file could not be read or written ({type(error).__name__}).", file=sys.stderr)
        return 1
    except ImportError:
        print("Error: This check needs scikit-learn and numpy.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
