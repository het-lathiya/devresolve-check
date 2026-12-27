# Benchmark card

What the DevResolve upgrade benchmark is, and what its numbers do not show. The definitions are in [the benchmark's own page](../evals/benchmark/README.md), the scores in [results.md](../evals/benchmark/results.md).

| | |
| --- | --- |
| Question | Does this edited or unedited scikit-learn call still do on 1.8.0 what the old call did on 1.3.2? |
| Open cases | 51 cases in 15 families: 25 changed, 22 preserved, 4 that the text does not settle |
| Dangerous cases | 16 changed cases give no error and no new warning |
| Held-back pairs | 20 more pairs, written and frozen before the rules of the pair check and scored once. Since then a regression check |
| Origin | The change catalog, the checker and the cases come from the same project |
| Checked by somebody outside the project | 0 cases |
| Source of a label | A quoted sentence, a signature or source code of the installed package. The labels of 6 of the 20 pairs also cite a saved run |
| Private cases | None has been scored |

## The most important limit

**The catalog, the checker and the cases come from the same project, and nobody outside it has checked them.** A mistake or a gap in what the project knows can be in the catalog, in the checker and in the cases at the same time, and the score would still look good. The open cases were also used while the rules were written. A high score shows that the checker does what it was built to do. It is **not evidence of accuracy on other people's code**.

## Other limits

- The families were chosen on purpose. They are not a random sample of scikit-learn or of real projects.
- The intervals describe these 15 families and nothing beyond them. Many groups are small.
- The cases are short snippets with visible settings. Real projects pass settings through variables, files and wrappers, and there the checker answers "undecided" more often.
- Only the upgrade from exactly 1.3.2 to exactly 1.8.0 is covered.
- A hosted model was asked twice about these 71 cases, once without and once with passages of the documentation. Both times it accepted changed calls. The 24 questions of the study of an agent are other questions, not part of this benchmark.
- A label describes the documented or tested behavior. For one of your datasets the difference can be zero, or larger.

## How to read a score

Read false acceptance, false alarm and coverage together. A tool that never decides has no false acceptance. The most serious error is false acceptance on a dangerous case, because nothing else would warn the developer. The results count these by family, so many easy cases cannot hide one bad family.

## What would make it stronger

Cases written outside the project by someone who has not read the catalog, labels checked outside the project, and real code that nobody here has seen.

## Use

Good for: finding regressions, comparing two versions of the checker, showing which kinds of edits are missed. Not good for: claiming an accuracy, ranking tools of other authors, or deciding that an upgrade is safe.
