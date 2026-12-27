"""The tracked page of "silent or other", from the totals file. It reads no label and no note.

    python -m evals.change_classifier.silent_page
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .effects import LabelError
from .silent import CONTROLS, OTHER, RULES, SILENT, TOTALS, read_totals
from .training import SIMPLE

PAGE = Path(__file__).resolve().parent / "effects-results.md"
LIMITS = (
    "One person labelled all notes. There is no second set of labels and no agreement score. The model card asked for "
    "the agreement of two people before a result is published. **This condition was not met.**",
    "The person who labelled had gone through 150 of the notes with another person before, and that person had looked "
    "some notes up.",
    "The person who labelled also read the notes of the test part, without release, module and tag.",
    "The test is small, so the intervals are wide. With about 35 notes, one note can move the score by about 0.03, "
    "and a silent note by more, because they are few.",
    "The labels come from the text of a note and not from running code. The real effect can differ.",
    "The encoder keeps 15% of the training notes apart to know when to stop, and its settings were not tuned. The word "
    "counts were tuned and learn from all training notes. The comparison is in their favour.",
    "One library and one way of writing. Nothing is known about other projects.")
SETS = {"train": "Training, 0.20 to 1.3", "validation": "Validation, 1.4 and 1.5", "test": "Test, 1.6 to 1.8"}


def table(head: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (head, ["---"] * len(head), *rows))


def of(pair: Sequence[int]) -> str:
    return f"{pair[0]} of {pair[1]}"


def percent(pair: Sequence[float]) -> str:
    return f"{100 * pair[0]:.0f} to {100 * pair[1]:.0f}%"


def headline(chosen: Mapping[str, Any], met: bool) -> str:
    """The result in one paragraph. A simple winner and a missed floor are named first."""
    found = (f"On the test part, `{chosen['system']}` found {of(chosen['silent_found'])} silent notes and called "
             f"{of(chosen['false_alarms'])} other notes silent.")
    kept = {RULES: "The simple keyword rules were kept. No trained model was clearly better on the validation part.",
            SIMPLE: "The simple word counts were chosen. The encoder was not clearly better on the validation part.",
            }.get(chosen["system"], f"`{chosen['system']}` was chosen on the validation part.")
    return f"**{'Useful enough by the rule that was fixed before' if met else 'Not useful enough'}.** {kept} {found}"


def higher(systems: Sequence[Mapping[str, Any]], chosen: Mapping[str, Any]) -> str:
    """Who did better on the test part than the choice. It is said openly, and it never leads to another choice."""
    above = [item for item in systems if item["macro_f1"]["mean"] > chosen["macro_f1"]["mean"]]
    if not above:
        return "No other system had a higher mean macro-F1 on the test part."
    names = ", ".join(f"`{item['system']}` ({item['macro_f1']['mean']:.3f})" for item in above)
    control = (" The control that knows only the length of a note is among them."
               if "length-only" in {item["system"] for item in above} else "")
    return (f"Higher on the test part than the choice: {names}.{control} This changes nothing: the choice was fixed "
            "before, a test score never chooses, and with so few notes the order can be chance.")


def step(item: Mapping[str, Any]) -> str:
    verdict = "It replaced the choice." if item["replaces"] else "The simpler system stayed."
    return (f"- `{item['system']}` against `{item['against']}`: {item['gain']:+.3f} in mean macro-F1, better in "
            f"{item['better_seeds']} of 5 seeds. {verdict}")


def counted(item: Mapping[str, Any], expected: float | None = None) -> list[str]:
    score = item["macro_f1"]
    spread = f" ({score['lowest']:.3f} to {score['highest']:.3f})" if score["lowest"] != score["highest"] else ""
    row = [f"`{item['system']}`", f"{score['mean']:.3f}{spread}",
           f"{of(item['silent_found'])} ({percent(item['silent_found_interval'])})", of(item["false_alarms"]),
           f"{of(item['right'])} ({percent(item['right_interval'])})"]
    return row if expected is None else [*row, f"{item['silent_among_first']:.1f}"]


def render(totals: Mapping[str, Any]) -> str:
    if totals["test"] is None:
        raise LabelError("The page is written when the test score exists.")
    test, choice, validation = totals["test"], totals["choice"], totals["validation"]["systems"]
    by_name = {item["system"]: item for item in test["systems"]}
    chosen, majority = by_name[choice["system"]], by_name["majority"]
    share = chosen["silent_found"][0] / chosen["silent_found"][1]
    notes = [[SETS[part], *(totals["notes"][part][name] for name in (SILENT, OTHER, "unsure"))] for part in SETS]
    seeds = [[f"`{item['system']}`", *(f"{value:.3f}" for value in item["macro_f1"]["each_seed"]),
              f"{item['macro_f1']['mean']:.3f}", of(item["silent_found"]), of(item["false_alarms"])]
             for item in validation]
    words = ", ".join(f"`{item['word']}`" for item in totals["words"])
    controls = ", ".join(f"`{name}`" for name in CONTROLS)
    head = ["System", "Macro-F1, mean (lowest to highest)", "Silent notes found (95% interval)", "False alarms",
            "Right answers (95% interval)"]
    floor = test["floor"]
    first, expected = test["among_first"], test["expected_among_first"]
    return f"""# Silent or not: what a release note says

Written by `python -m evals.change_classifier.silent_page` from `effects-results.json`. Do not edit it by hand.

{headline(chosen, floor['met'])}

{higher(test["systems"], chosen)}

**Question:** can a program tell from the text of one scikit-learn release note whether the change is silent? Silent
means: code that ran without an error before can now give a different result, with no new error or warning. The result
can differ in numbers, order, shape or type.

No model from this page is used by the check, the API or the debugger.

## The notes

A person labelled 200 notes with the [guide](LABELLING.md) and its five classes. The program keeps `silent` and joins
the classes `breaks`, `warns`, `adds` and `none` to `other`, because they are too rare to be learned one by one. Unsure
notes are left out of training and scoring.

{table(["Part and releases", "Silent", "Other", "Unsure, left out"], notes)}

## The rule and the floor

Both were committed before any of these systems was scored on effects.

- Start with `keyword-rules`. Then `tuned-tfidf` and `fine-tuned-encoder` follow. Each one replaces the present choice
  only when its mean macro-F1 on the validation part is at least {totals['margin']} higher **and** it is better in at
  least {totals['seeds_needed']} of 5 seeds. In every other case the simpler system stays.
- With about 35 validation notes, one note can move the score by about 0.03. The rule cannot see smaller differences.
  Only {totals['notes']['validation'][SILENT]} validation notes are silent, and one of these moves it by more than that.
- Floor for the test: the choice finds at least {totals['floor']:.0%} of the silent notes, and its mean macro-F1 is
  above `majority`. Below the floor this page says "not useful enough". That never leads to another choice.

## Validation: the choice

{table(["System", *(f"Seed {seed}" for seed in totals["seeds"]), "Mean", "Silent notes found", "False alarms"], seeds)}

The seeds show macro-F1. A system without a random step has the same number five times.

{chr(10).join(step(item) for item in totals["validation"]["steps"])}

Frozen choice: `{choice['system']}`, {choice['frozen_at']}, digest `{choice['digest']}`.

## Test: one score

Every system learned from the training part only. All were scored in one opening of the test releases. The program
refuses a second one. Time of the score: {test['scored_at']}.

{table([*head, f"Silent among the first {first}"], (counted(item, expected) for item in test["systems"]))}

- For the counts each system gives one answer for each note: the mean of the probabilities of its five seeds.
- The intervals are 95% Wilson intervals. False alarms are other notes that were called silent.
- The last column sorts the notes by the probability of silent. A random order would give {expected:.1f} silent notes
  among the first {first}. Notes with the same probability have no order, so they count with the number that a random
  order among them would give. `keyword-rules` gives no probability, so its notes form two such groups.

**The floor was {'met' if floor['met'] else 'missed'}.**

- Silent notes that the choice found: {share:.0%}. {'Enough' if floor['finds_enough'] else 'Too few'}.
- Mean macro-F1 of the choice: {chosen['macro_f1']['mean']:.3f}, and of `majority`: {majority['macro_f1']['mean']:.3f}.
  {'Above' if floor['above_majority'] else 'Not above'} it.

## Controls

These are only for comparison and could not be chosen: {controls}.

`majority` always names the most frequent class. `frozen-encoder` trains one new layer on an encoder that stays as it
is. `length-only` knows only how long a note is. Where it does as well as a system that reads the words, that system has
not shown that it understands a note. `shuffled-labels` learned from training labels in random order, so what it reaches
is chance.

## The words that count most for silent

In the word-count model, as a mean over its five seeds:

{words}

These are weights of one model on few notes. They do not explain why a change is silent. When the model of a seed
counts groups of letters, a group can stand here in place of a word.

## Limits

{chr(10).join(f"- {item}" for item in LIMITS)}

## What can be checked

The labels are private, so nobody can count these numbers again without them. `evals/published_runs.json` marks
the labels of these runs as private. The rule and the floor were saved before the choice, and the choice before the score.
"""


def write(source: Path = TOTALS, page: Path = PAGE) -> None:
    page.write_text(render(read_totals(source)), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write()
