# Model card: effect of a release note (draft)

**Status: measured once for one smaller question, not useful enough, and not released.** Too few notes of the rare classes exist to learn all five. So the only trained question is: is the change of this note silent or not? The frozen choice, a word-count model, found 4 of 11 silent notes of the test part. The floor was 60%. There is no result for the five classes, and no weights are kept or published.

| | |
| --- | --- |
| Task | From the text of one scikit-learn release note, name its effect on existing code. Measured: silent or not |
| Classes | `silent` and `other`. `other` joins the four remaining classes of the [guide](../evals/change_classifier/LABELLING.md): stops code, warns, adds something, no visible effect |
| Input | One note in English, without its tag, release and module |
| Output | A probability for each class. Leaving a note open when the evidence is weak is planned and not built |
| Used in the product | No. The website, the API and the checker do not use it |
| Texts | 2,122 notes of scikit-learn 0.20 to 1.8, BSD-3-Clause |
| Split | By release: training 0.20 to 1.3, validation 1.4 and 1.5, test 1.6 to 1.8 |
| Labels | 200 notes by one person. Unsure notes are left out: 121 are used for training, 33 for validation, 34 for the test. No model writes, completes or corrects a label |

## The one result

| Test part, 34 notes | Silent notes found | False alarms | Macro-F1, mean of five seeds |
| --- | --- | --- | --- |
| Word counts, the frozen choice | 4 of 11 | 2 of 23 | 0.628 |
| Fine-tuned encoder, not chosen | 8 of 11 | 4 of 23 | 0.762 |
| Length of the note only, a control | 7 of 11 | 5 of 23 | 0.704 |
| Fixed keyword rules, not chosen | 1 of 11 | 0 of 23 | 0.494 |
| Always the largest class | 0 of 11 | 0 of 23 | 0.404 |

The choice misses the floor. The control did better than the choice, so the word counts have not shown that they understand a note. The encoder did better here, but it was worse on the validation releases, where the choice was made. The test part was opened once and is closed. [All systems, intervals and the rule](../evals/change_classifier/effects-results.md).

## The check of the training code

The same code was first tried on tags. A tuned word-count model and a small fine-tuned encoder, `all-MiniLM-L6-v2` (Apache-2.0), were compared with five seeds on the tags that the scikit-learn project puts on its notes, such as `Fix` or `API Change`. **A tag is not an effect.** A fix can stop code, change results or do nothing. Those numbers show that data, training and scoring fit together, and nothing about breaking or silent changes. They are in [training-results.md](../evals/change_classifier/training-results.md). No trained weights are kept.

## Other models that were measured

Neither of them is the model of this card. The check and the public website use neither. A small local model and one hosted model, `gemini-3.5-flash-lite`, were asked to read release notes and to search for inputs. The hosted model was also asked to judge edits: it decided all 64 cases that can be decided, but accepted 12 of 33 changed calls. With 5 passages of the documentation for each version it accepted 11 of 33. As an agent with documents and tools it had 15 of 24 right answers, and the same tools in a fixed order without a model had 18. That is one small hosted model with one prompt for each task, on two days and on our own cases, and it may have seen the documentation of scikit-learn in its training. No model labelled the effect of a note. The numbers are in the [results](../RESULTS.md#a-hosted-model).

## The conditions for a published result

These were written before any effect was scored. The part about four seeds was added to the rule in the code before the first score, and to this card after it. **The second one was not met, and the result is published all the same, with this note beside it.**

1. Labels by a person: at least 10 training and 5 validation notes in every class. The command refuses to train with fewer. Met for the two classes, with exactly 5 silent validation notes. Not met for the five classes.
2. The agreement between two people on the same 150 notes, so that a score can be read against it. **Not met.** One person labelled all notes. There is no second set of labels and no agreement score.
3. One system chosen and frozen on the validation releases. The encoder replaces the word counts only when its mean macro-F1 over five seeds is at least 0.03 higher and it is better in at least 4 of them. Met.
4. One score on the test releases, taken once. Met.

## Known limits

- A note tells what its author thought worth saying. The real effect can differ.
- The person who labelled also read the notes of the test part, without release, module or tag. Later rule changes are not blind.
- That person had gone through 150 of the notes with another person before, who had looked some notes up.
- The test has 11 silent notes, so one note moves the recall by 9 points and the intervals are wide.
- Trained on one library and one way of writing. Nothing is known about other projects.

## Not meant for

Deciding that an upgrade is safe, replacing the catalog and its saved runs, or judging the work of the scikit-learn developers.
