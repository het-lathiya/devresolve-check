# Upgrade benchmark

This tool measures how well a system judges scikit-learn calls for the exact upgrade from 1.3.2 to 1.8.0.

```text
python -m evals.benchmark --system always-accept
python -m evals.benchmark --system always-flag
python -m evals.benchmark --system checker
python -m evals.benchmark --system checker-with-comparison
python -m evals.benchmark --system catalog-comparison
python -m evals.benchmark --write-results
```

With `--system` the command prints JSON. `--write-results` scores every system and writes [results.md](results.md).
This copy cannot run `checker-with-comparison`, because that system needs the server code of the private
project. So `--write-results` refuses here, and the page and its numbers for that system come from the private project.
A test fails when that page no longer matches the code, the catalog or the cases. The command exits with 0 when the
scoring finished, 1 when the system raised an error or returned something that is not a decision, and 2 when the cases or the arguments are invalid. A low score is a
result, so it does not change the exit code.

## The cases

`cases.json` holds **authored development cases, not independent**. `reviewer` is null because nobody outside the
project has checked them. The change catalog that the checker reads and these cases were made in the same
project, from the same documentation, so they can share the same mistakes and gaps. They help to build and compare
systems. **A score on them is not evidence of general accuracy**, and it does not show how the checker performs on
other people's code.

The cases and labels are fixed. A label changes only because of a documented fact or a saved run, never because a
system misses the case.

Calls in the cases are data. They are parsed to check their syntax and are never imported, evaluated or run.

| Kind | Old and new call | Label |
|---|---|---|
| `correct_repair` | different | `preserved`: the new call does on 1.8.0 what the old call did on 1.3.2 |
| `silent_wrong_repair` | different | `changed`: the new call runs, but does something else |
| `upgrade_no_edit` | the same text | `preserved` or `changed`. A new error, a new warning or another documented setting is a change |
| `not_decidable` | either | `not_decidable`: the text does not settle it, for example because of `**options` |

`safety_critical` marks a changed case that gives no error and no new warning on 1.8.0. Nothing but a check would
tell the developer. A call that stops with an error is `changed`, but not safety-critical.

Each case cites facts. A fact names the version, the object, the section and the exact words in the installed
package. A fact without a quote says that a parameter is absent from the signature. `needs_run` says what the
documentation cannot establish. A label with that note comes from documentation and is not a tested result.

The loader refuses unknown fields, other versions, repeated ids and near copies. A near copy has the same label
and the same code after local names, keyword order and numbers are ignored. The same code with another number
may appear again with another label, because that is a useful contrast. A copy with another string value is not
detected.

## What a system sees

A system is a function from `SystemInput` to `accept`, `flag` or `undecided`. The input holds the old snippet, the
new snippet, the two versions and the intent. It has no id, family, kind, label, evidence, author or reviewer.
Before every call the tool checks the type and fields of the input, and looks for words that tell the outcome in
the input, the id and the family. It stops when it finds one. This word list cannot catch every possible hint.

`accept` means that the new call keeps the old behaviour. `flag` means that it does not. `undecided` means that
the text does not settle it.

| Label | accept | flag | undecided |
|---|---|---|---|
| `preserved` | correct | false alarm | undecided |
| `changed` | false acceptance | correct | undecided |
| `not_decidable` | unsupported decision | unsupported decision | correct abstention |

An exception or an invalid return value counts as undecided and as an error. It is never correct, not even on a
`not_decidable` case.

## The systems

| System | Reads | Can see | Cannot see |
|---|---|---|---|
| `always-accept`, `always-flag` | nothing | nothing | everything. They are baselines |
| `checker` | the new snippet | whether the code as it is now meets a change in the catalog | that an earlier edit was wrong |
| `checker-with-comparison` | both snippets | the same, and whether an edit kept the metric, encoder output or clustering | an edit to any other function |
| `catalog-comparison` | both snippets | what the whole catalog and its saved runs say about the edit | an edit that no saved run or documented fact covers |

**Why `checker` reads the new snippet.** A developer runs `devresolve check` on the code as it is now, before the
upgrade. In an `upgrade_no_edit` case that is the old call, because both are the same. In a repair case the old call
has already been replaced and is no longer in the project. `mean_squared_error(y_true, y_pred)` is a valid call that
gives the same result on both versions. Nothing in it says that it replaced `squared=False`. The checker therefore
accepts a silent wrong repair whenever the catalog covers the new call and no change applies to it. This is a limit
of reading one snapshot. It is counted as false acceptance and every such case is listed in the results.

The opposite also happens. `AdaBoostClassifier(random_state=0)` is a correct replacement for `algorithm="SAMME"`, but
the same text in code that was never edited means SAMME.R on 1.3.2. The checker cannot tell the two apart and flags
both. That counts as a false alarm.

**How `checker` decides.** The snippet is written to a temporary folder and only read. The first rule that fits
decides:

1. At least one finding: `flag`.
2. A failed scan or at least one item that was not analysed: `undecided`.
3. At least one call of a scikit-learn function outside the catalog, or no scikit-learn call at all: `undecided`.
4. Otherwise: `accept`.

Rule 3 exists because `accept` claims that nothing changed. For a function without an entry the catalog holds no
evidence for that claim, and silence is not evidence. The command itself reports such calls only as a count and
exits with 0 when there is nothing else, so its exit code is weaker than `accept` here. The rule was fixed before the
first score was computed.

**How `checker-with-comparison` decides.** It adds the existing comparison of two snapshots, with the old and the new
snippet in two temporary folders:

1. A finding of the checker, or a changed behaviour or a needed migration in the comparison: `flag`.
2. The checker is undecided, or the call was not edited: the decision of the checker.
3. The call was edited and the comparison confirms that the behaviour is preserved: `accept`.
4. The call was edited and the comparison cannot tell: `undecided`. The checker did not look at the edit, so nothing
   supports accepting it.

The comparison covers `mean_squared_error`, `root_mean_squared_error`, `OneHotEncoder` and
`AgglomerativeClustering` with a few arguments. It works from the reviewed local documentation, without a model.

**How `catalog-comparison` decides.** It runs `devresolve check --before --after` on both snippets:

1. At least one pair that changed: `flag`.
2. A failed scan, an unread place, a pair that is undecided, a call outside the catalog or an edit outside the
   calls: `undecided`. A repair that only the documentation supports is also `undecided`, because nobody ran it.
3. Every edited pair is proved by saved runs, or the call was not edited and meets no known change: `accept`.

The undecided open cases had been grouped by their reason before the rules were written. The open cases are
therefore development cases for this system, more than for the older ones. The reason for each undecided case is in
[results.md](results.md). Another 20 pairs were written and frozen before the rules, and first scored when
the rules were finished. Since then they are a regression check.
They come from the same project, so they are held back and not independent: the labels of 6 pairs cite a saved run, for
4 of them the system names the same run in its answer, and 2 pairs repeat the edit of an open case on a related
class. At first the system reported
a change for 1 of the 3 pairs that the text does not settle. A general rule written afterwards leaves all 3 open. This repeats the score:

```sh
python -m evals.benchmark --system catalog-comparison --cases tests/fixtures/repairs/pairs.json
```

## Measures

A value is null when its denominator is 0.

| Measure | By case | By family |
|---|---|---|
| False acceptance | accepted `changed` cases / all `changed` cases | families with at least one / families with a `changed` case |
| False alarm | flagged `preserved` cases / all `preserved` cases | families with at least one / families with a `preserved` case |
| Coverage | accepted or flagged decidable cases / all decidable cases | families with every decidable case decided / families with a decidable case |
| Selective accuracy | correct decisions / all accepted or flagged cases | families with every decision correct / families with a decision |
| Correct abstention | undecided `not_decidable` cases / all `not_decidable` cases | families with all of them undecided / families with a `not_decidable` case |

- Undecided cases stay in the denominators of false acceptance and false alarm, and they lower coverage. Always
  read these measures together: a system that decides nothing has no false acceptance and no coverage.
- `not_decidable` cases are not part of false acceptance, false alarm or coverage. A decision on one is wrong, so
  it lowers selective accuracy.

**Failed families.** A family fails when at least one of its safety-critical cases fails, which means that the
system accepted it. Other correct cases cannot make up for it. A family passes when all its safety-critical cases
are flagged. It is `incomplete` when none was accepted and at least one was undecided or gave an error. The rate
is failed / (failed + passed). Incomplete families are counted separately, so that a system cannot earn a low
rate by deciding nothing.

## Intervals

Cases of one family are related, so whole families are resampled, never single cases. Families for which a
measure has no cases are left out. The 95% interval holds the 2.5% and 97.5% points of 10,000 resamples with the
fixed seed 20260.

When a measure is 0 in every family, or 1 in every family, resampling would give an interval without width. The
tool then uses the exact two-sided 95% binomial limit (Clopper-Pearson) with the number of families `n`:

- 0 in every family: from 0 to `1 - 0.025 ** (1 / n)`
- 1 in every family: from `0.025 ** (1 / n)` to 1

For the measures by case this is a limit on the share of families with a failure, not on the share of cases. When
neither method gives an interval with width, the bounds are null.

These intervals describe this set of a few authored families only. The families were chosen on purpose and
are not a random sample of scikit-learn or of real projects.
