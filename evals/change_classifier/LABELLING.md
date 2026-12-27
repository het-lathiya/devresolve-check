# How to label a release note

One question: **what happens to code that worked with the release before, when only scikit-learn is updated and the code stays the same?**

Judge from the text alone. Do not look up the release, the pull request or the documentation. The tool shows no tag, release or module, because "Fix", "1.8" or "Changed models" would suggest an answer.

## The five classes

| Key | Class | What the user of unchanged code meets |
| --- | --- | --- |
| 1 | `breaks` | The code stops with an error that it did not give before: something was removed, renamed without the old name, or is refused now |
| 2 | `silent` | The code runs, gives no new warning, and returns something else: other numbers, order, shape, type or default |
| 3 | `warns` | The code runs with the same result and shows a new warning, for example a deprecation |
| 4 | `adds` | Nothing changes for working code. Something new is possible, or something that failed before works now |
| 5 | `none` | Nothing that a user of the public interface could see, except speed, memory, documentation or the words of a message |
| u | unsure | The text does not settle it |

## When several classes fit

Take the first one that applies: **`silent`, `breaks`, `warns`, `adds`, `none`.** An error or a warning tells the user that something happened. A silent change does not, so it must not be hidden behind another class.

A change counts even if it needs a special parameter or unusual data. Do not judge how many users it affects.

## Bug fixes

The word "fix" is not a class. Ask what the old release did with the same call:

| The old release | The new release | Class |
| --- | --- | --- |
| returned a wrong result | returns the right one | `silent`. The number in the user's report changes, and nobody tells them |
| stopped with an error or crashed | works | `adds` |
| accepted a bad input | raises an error | `breaks` |
| showed a warning that was wrong | shows none | `none` |
| gave an unclear message | gives a clear one | `none` |
| gave a random result despite a fixed seed | gives a stable one | `silent` |
| not said: "Fixed a bug in X" | not said | unsure |

A fix that brings back the behaviour of an older release is still a change against the release directly before. The note seldom says which one the user had. Label what it describes.

## Other borderline cases

- **Deprecated:** `warns`, also when the note announces the removal. **Removed after a deprecation:** `breaks`.
- **A default will change later:** `warns` if a warning is mentioned or it is a deprecation. **A default is changed now:** `silent`, even if it was announced long ago.
- **Renamed:** `warns` when the old name still works with a warning, `breaks` when it does not work.
- **A new parameter:** `adds` when its default keeps the old behaviour, `silent` when the default does something else.
- **Output keeps `float32`, or becomes another type or container:** `silent`.
- **Faster or less memory:** `none`. If the text says that results can differ, `silent`.
- **"May give different results":** `silent`. "May" is enough.
- **Another exception type:** `breaks`. Code that caught the old type stops.
- **Stricter validation:** `breaks`. **Validation moved from the constructor to `fit`:** `none`, unless the text says that something is accepted or refused now that was not before.
- **Only for authors of their own estimators:** judge for the code that uses the named function.
- **A new requirement, for example a minimum Python version:** `breaks`.
- **A list of names without a statement:** unsure.

## Unsure

Use it whenever you would have to guess, and write a note if the reason is interesting. It is a valid answer: these notes are left out of training and scoring, and their number is reported.

When two people are compared, **unsure counts as a class of its own**. The number of notes, the plain agreement and Cohen's kappa cover every note, so nobody improves them by leaving out hard ones. The same three numbers are also given for the notes where both named one of the five classes. Kappa has no value when both people used one and the same class for everything.
