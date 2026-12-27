# Release notes of scikit-learn as single entries

2,122 notes from the official release notes 0.20 to 1.8, including their corrections, taken from `doc/whats_new/` of the [scikit-learn repository](https://github.com/scikit-learn/scikit-learn) at tag 1.8.0. `sources.json` gives the commit, the address, the hash and the size of every file.

The texts are the work of the scikit-learn developers under the BSD-3-Clause licence, see `LICENSE-scikit-learn`. They were changed as described below.

| File | Content |
| --- | --- |
| `entries-train.json` | 1,571 notes of 0.20 to 1.3 |
| `entries-validation.json` | 258 notes of 1.4 and 1.5 |
| `entries-test.json` | 290 notes of 1.6 to 1.8. Kept apart, and scored only with a frozen choice, once |
| `entries-withheld.json` | 3 later copies of notes in an earlier part. They are in no part |
| `split.json` | The frozen split: releases, rule for copies, time and content digests |
| `counts.json` | Counts by part, release, module and tag, and what is not an entry |
| `places.json` | Line in the source and pull request numbers for each entry |

```sh
python -m devresolve.changelog collect   # download what is missing into data/raw/release_notes/
python -m devresolve.changelog build     # write the files; refuses to change the frozen split
python -m devresolve.changelog check     # rebuild in memory and compare every byte
python -m devresolve.changelog counts    # counts without texts
```

Python code reads the notes with `load_entries()` from `devresolve.changelog.dataset`. It returns training and validation notes. The test part needs the file of a frozen choice, and it stays closed after its first score.

The test part was scored once, on 26 December 2026, for the question [silent or not](../../evals/change_classifier/effects-results.md). It is closed now on the computer of that score, also for every other question about these notes. The test notes were not unread before: drawing the lists, labelling and the export for a second person read them, without their tags. Every opening through the loader is logged on the computer where it happens.

## What an entry is

- Every list item is an entry. An item whose nested items carry tags of their own is split, and each part keeps the introducing sentence.
- Running text is not an entry, for example highlights or the announcement of keyword-only arguments. `counts.json` lists the 107 paragraphs and one note box with their lines.
- Lists of contributors are left out, and names are removed from the notes. Pull request numbers at the end of a note move to `places.json`. A few sentences that ended in such a number now end early.
- References become plain names in backticks. Wrapped lines are joined. A nested item starts a new line.
- `module` is the heading, for example `sklearn.cluster`, or `section:` and a name for other headings.
- 91 notes have no tag. 22 have different tags and get `several`, because choosing one would be a guess.

## Copies

Two notes are near copies when they share half of their three-word sequences, or when a short one is almost contained in a longer one. The limit was set by reading pairs of training and validation notes, before the split and before any label. 71 groups hold 163 notes. Three groups reached from one part into a later one. The earlier part keeps its notes, and the later copies are withheld. The same change in quite different words is not found.

Similar notes below the limit remain in different parts. Examples are `v1-3-0-neighbors-001` and `v1-4-0-neighbors-002`, `v0-22-0-metrics-018` and `v1-6-0-metrics-007`, and the sentence pattern of `v1-5-0-array-api-001`, which other notes repeat. This can raise scores slightly. The limit and the split stay as they were frozen.
