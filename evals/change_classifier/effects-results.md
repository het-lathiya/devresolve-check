# Silent or not: what a release note says

Written by `python -m evals.change_classifier.silent_page` from `effects-results.json`. Do not edit it by hand.

**Not useful enough.** The simple word counts were chosen. The encoder was not clearly better on the validation part. On the test part, `tuned-tfidf` found 4 of 11 silent notes and called 2 of 23 other notes silent.

Higher on the test part than the choice: `fine-tuned-encoder` (0.762), `frozen-encoder` (0.720), `length-only` (0.704). The control that knows only the length of a note is among them. This changes nothing: the choice was fixed before, a test score never chooses, and with so few notes the order can be chance.

**Question:** can a program tell from the text of one scikit-learn release note whether the change is silent? Silent
means: code that ran without an error before can now give a different result, with no new error or warning. The result
can differ in numbers, order, shape or type.

No model from this page is used by the check, the API or the debugger.

## The notes

A person labelled 200 notes with the [guide](LABELLING.md) and its five classes. The program keeps `silent` and joins
the classes `breaks`, `warns`, `adds` and `none` to `other`, because they are too rare to be learned one by one. Unsure
notes are left out of training and scoring.

| Part and releases | Silent | Other | Unsure, left out |
| --- | --- | --- | --- |
| Training, 0.20 to 1.3 | 32 | 89 | 4 |
| Validation, 1.4 and 1.5 | 5 | 28 | 5 |
| Test, 1.6 to 1.8 | 11 | 23 | 3 |

## The rule and the floor

Both were committed before any of these systems was scored on effects.

- Start with `keyword-rules`. Then `tuned-tfidf` and `fine-tuned-encoder` follow. Each one replaces the present choice
  only when its mean macro-F1 on the validation part is at least 0.03 higher **and** it is better in at
  least 4 of 5 seeds. In every other case the simpler system stays.
- With about 35 validation notes, one note can move the score by about 0.03. The rule cannot see smaller differences.
  Only 5 validation notes are silent, and one of these moves it by more than that.
- Floor for the test: the choice finds at least 60% of the silent notes, and its mean macro-F1 is
  above `majority`. Below the floor this page says "not useful enough". That never leads to another choice.

## Validation: the choice

| System | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean | Silent notes found | False alarms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword-rules` | 0.459 | 0.459 | 0.459 | 0.459 | 0.459 | 0.459 | 0 of 5 | 0 of 28 |
| `tuned-tfidf` | 0.727 | 0.764 | 0.761 | 0.727 | 0.764 | 0.749 | 3 of 5 | 2 of 28 |
| `fine-tuned-encoder` | 0.637 | 0.618 | 0.760 | 0.807 | 0.569 | 0.678 | 2 of 5 | 2 of 28 |
| `majority` | 0.459 | 0.459 | 0.459 | 0.459 | 0.459 | 0.459 | 0 of 5 | 0 of 28 |
| `frozen-encoder` | 0.588 | 0.665 | 0.569 | 0.542 | 0.564 | 0.585 | 2 of 5 | 6 of 28 |
| `length-only` | 0.453 | 0.453 | 0.453 | 0.453 | 0.453 | 0.453 | 4 of 5 | 16 of 28 |
| `shuffled-labels` | 0.431 | 0.491 | 0.505 | 0.529 | 0.473 | 0.486 | 0 of 5 | 1 of 28 |

The seeds show macro-F1. A system without a random step has the same number five times.

- `tuned-tfidf` against `keyword-rules`: +0.290 in mean macro-F1, better in 5 of 5 seeds. It replaced the choice.
- `fine-tuned-encoder` against `tuned-tfidf`: -0.070 in mean macro-F1, better in 1 of 5 seeds. The simpler system stayed.

Frozen choice: `tuned-tfidf`, 2026-12-26T12:33:46Z, digest `79bc4b4fbe439770d382762a742dd6faf926f598ae781a7bf22103d5f87d0097`.

## Test: one score

Every system learned from the training part only. All were scored in one opening of the test releases. The program
refuses a second one. Time of the score: 2026-12-26T12:50:08Z.

| System | Macro-F1, mean (lowest to highest) | Silent notes found (95% interval) | False alarms | Right answers (95% interval) | Silent among the first 10 |
| --- | --- | --- | --- | --- | --- |
| `keyword-rules` | 0.494 | 1 of 11 (2 to 38%) | 0 of 23 | 24 of 34 (54 to 83%) | 3.7 |
| `tuned-tfidf` | 0.628 (0.598 to 0.647) | 4 of 11 (15 to 65%) | 2 of 23 | 25 of 34 (57 to 85%) | 6.0 |
| `fine-tuned-encoder` | 0.762 (0.701 to 0.798) | 8 of 11 (43 to 90%) | 4 of 23 | 27 of 34 (63 to 90%) | 8.0 |
| `majority` | 0.404 | 0 of 11 (0 to 26%) | 0 of 23 | 23 of 34 (51 to 81%) | 3.2 |
| `frozen-encoder` | 0.720 (0.621 to 0.787) | 7 of 11 (35 to 85%) | 3 of 23 | 27 of 34 (63 to 90%) | 7.0 |
| `length-only` | 0.704 | 7 of 11 (35 to 85%) | 5 of 23 | 25 of 34 (57 to 85%) | 6.0 |
| `shuffled-labels` | 0.394 (0.261 to 0.490) | 0 of 11 (0 to 26%) | 0 of 23 | 23 of 34 (51 to 81%) | 1.0 |

- For the counts each system gives one answer for each note: the mean of the probabilities of its five seeds.
- The intervals are 95% Wilson intervals. False alarms are other notes that were called silent.
- The last column sorts the notes by the probability of silent. A random order would give 3.2 silent notes
  among the first 10. Notes with the same probability have no order, so they count with the number that a random
  order among them would give. `keyword-rules` gives no probability, so its notes form two such groups.

**The floor was missed.**

- Silent notes that the choice found: 36%. Too few.
- Mean macro-F1 of the choice: 0.628, and of `majority`: 0.404.
  Above it.

## Controls

These are only for comparison and could not be chosen: `majority`, `frozen-encoder`, `length-only`, `shuffled-labels`.

`majority` always names the most frequent class. `frozen-encoder` trains one new layer on an encoder that stays as it
is. `length-only` knows only how long a note is. Where it does as well as a system that reads the words, that system has
not shown that it understands a note. `shuffled-labels` learned from training labels in random order, so what it reaches
is chance.

## The words that count most for silent

In the word-count model, as a mean over its five seeds:

`of`, `the`, `from`, `with`, `bug`, `point`, `use`, `dtype`, `one`, `see`

These are weights of one model on few notes. They do not explain why a change is silent. When the model of a seed
counts groups of letters, a group can stand here in place of a word.

## Limits

- One person labelled all notes. There is no second set of labels and no agreement score. The model card asked for the agreement of two people before a result is published. **This condition was not met.**
- The person who labelled had gone through 150 of the notes with another person before, and that person had looked some notes up.
- The person who labelled also read the notes of the test part, without release, module and tag.
- The test is small, so the intervals are wide. With about 35 notes, one note can move the score by about 0.03, and a silent note by more, because they are few.
- The labels come from the text of a note and not from running code. The real effect can differ.
- The encoder keeps 15% of the training notes apart to know when to stop, and its settings were not tuned. The word counts were tuned and learn from all training notes. The comparison is in their favour.
- One library and one way of writing. Nothing is known about other projects.

## What can be checked

The labels are private, so nobody can count these numbers again without them. `evals/published_runs.json` marks
the labels of these runs as private. The rule and the floor were saved before the choice, and the choice before the score.
