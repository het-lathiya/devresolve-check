# Using the check

`check` reads Python code and compares the scikit-learn calls that it can see with a [list of changes](CATALOG.md) between exactly 1.3.2 and 1.8.0. With the code before and after an edit it says whether the edit keeps the old result. Your code is only read. It is never imported or run.

On this page: [a project](#check-a-project-before-an-upgrade), [an edit](#check-an-edit), [how good the answers are](#how-good-the-answers-are), [pull requests and other tools](#use-the-check-from-other-tools).

## Before you start

You need Python 3.12, a copy of this repository and a network connection for the first install. scikit-learn is not needed. The versions of the packages are fixed, so use an environment of its own. In the root folder of the repository, the one that holds `README.md`, on macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
devresolve check path/to/project --prior 1.3.2 --target 1.8.0
```

In Windows PowerShell the first two lines are `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. `python -m devresolve.cli check` below is the same command as `devresolve check`.

Without a copy, look at the sample checks on the [website](https://dev-resolve.vercel.app/#check). That page shows saved answers and runs no code.

## Check a project before an upgrade

```sh
python -m devresolve.cli check path/to/project --prior 1.3.2 --target 1.8.0
```

`check` reads Python files (`.py`, `.pyw`) and notebooks and compares their scikit-learn calls with the list of changes, called the catalog. It reports calls that break, give another result or give a new warning. The code is only read. It is never imported or run, and scikit-learn does not have to be installed.

Each finding names the file, the line, the condition that the call meets, the behavior in both versions and an action if one is known. It also says if the change was **verified** by a saved run on both versions or is **only documented**. Whatever could not be analysed is listed with a reason. It is never counted as fine.

| Exit code | Meaning |
| ---: | --- |
| 0 | Finished, nothing found and nothing left unanalysed |
| 1 | At least one finding |
| 2 | Wrong use or a failed check, for example another version |
| 3 | No finding, but something could not be analysed |

`--format` accepts `text`, `json`, `markdown` and `sarif`. `--output FILE` writes the report to a file outside the project.

Two kinds of places are marked, so that you can tell them from open problems:

- **Code for older versions only.** A call behind `if parse(sklearn.__version__) < parse("1.4"):`, or in the `except ImportError:` part after a failed import of a name that 1.8.0 has, does not run on 1.8.0. It is no finding. It is listed as not analysed with the reason `older_version_only`, so the exit code is 3 when nothing else is found. This needs a certain text: a known parser such as `packaging.version.parse`, a written version, and names with one value in the file. Behind any other condition, such as a comparison of two plain texts, a helper of another package or an earlier `return`, the call is reported as if it always runs.
- **A call that already fails.** `LogisticRegression(penalty="l1", multi_class="ovr")` has two findings, and `multi_class` alone makes the call fail on 1.8.0. The other finding stays and says: "This applies once the call works again." In JSON it has the fields `note` and `blocked_by`, with the id of the finding that comes first.

An empty result does not mean that an upgrade is safe. These uses are **missed without a message**:

- Methods and attributes of an object, such as `model.set_params(n_init=5)`.
- Parameter grids, such as `{"onehotencoder__sparse": [True, False]}` for a grid search, and other names inside text: `scoring="..."`, `eval` strings and configuration files.
- A scikit-learn name that another module of the project passes on, such as `from project.compat import KMeans`.
- A module that is loaded by a name known only while the program runs, such as `pydoc.locate`, `pytest.importorskip` and `sys.modules[...]`.
- An argument that neither version knows, such as `n_jobs` of `KMeans`. The check holds the listed changes and no full signatures. A finding for another argument of such a call is shown without the note above.
- An effect that depends on the data, when the entry cannot say so, and every change that the [catalog does not contain](CATALOG.md#limits-of-the-catalog).

Stub files (`.pyi`) and files without the ending `.py`, `.pyw` or `.ipynb` are not read. Environments, caches and version control folders are skipped and counted. Any other hidden folder, and a `build`, `dist`, `vendor` or `generated` folder, is listed as not analysed when it holds Python code. Notebooks are read when their kernel runs Python. In other notebooks a cell that names a relevant function is listed as not analysed.

## Check an edit

A repair can remove the error and still change the result. Give the code before and after the edit to see that:

```sh
python -m devresolve.cli check --before old/ --after new/ --prior 1.3.2 --target 1.8.0
```

To repeat this example, create both folders outside the repository and give their paths. `old/model.py` is

```python
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error

groups = KMeans(15)
error = mean_squared_error(actual, predicted, squared=False)
```

In `new/model.py` line 4 became `KMeans(15, n_init=10)`, and `squared=False` was only removed. The exit code is 1, and the output is shortened:

```text
Status: complete
Calls: 1 changed, 0 undecided, 0 documented, 1 preserved

Changed: 1
  1. model.py, line 5, column 9, sklearn.metrics.mean_squared_error
     Before: model.py, line 5, column 9, sklearn.metrics.mean_squared_error, squared is False
     After: model.py, line 5, column 9, sklearn.metrics.mean_squared_error, squared is not set
     Reason: Saved runs of exactly this edit show another behaviour.

Preserved: 1
  1. model.py, line 4, column 10, sklearn.cluster.KMeans
     Before: model.py, line 4, column 10, sklearn.cluster.KMeans, n_init is not set
     After: model.py, line 4, column 10, sklearn.cluster.KMeans, n_init is 10
     Reason: Saved runs give the same result before and after exactly this edit. For a clustering this means the same groups, not always the same group numbers: with more groups than different rows, when both versions give a ConvergenceWarning, equal groups can get other numbers.
```

| Answer | Meaning |
| --- | --- |
| preserved | Saved runs of this edit, or of the call that was not edited, agree on both versions, for the inputs of those runs |
| changed | A saved run or a documented fact shows another result, a new error or a new warning |
| documented | Only the documentation supports the edit. Nobody ran it, so it is never called preserved |
| undecided | Anything else, with a reason. Also a new call that runs on older versions only |

The exit code is 0 when every listed call is preserved and nothing is open, 1 when something changed, 2 for wrong use or a failed check, and 3 when something is undecided, documented only or unread, or when another file differs. Other lines that were edited, added, removed or moved are counted and not judged, and they also give 3. When two folders are compared, every other file, such as a settings or requirements file, is compared by content only. One that was changed, added or removed is named with its path, its effect is not judged, and the exit code is 3. Text files such as `.md` and `.txt` are taken as documentation and left out, apart from requirements and constraints files. The report names what is not followed, such as a changed caller or an unchanged decorator.

Three limits matter most:

- **SGD classes.** Their stopping rule changed. It was tested without `tol` and with a few numbers. For another number `check` cannot say what happens: the scan lists the call as not analysed, and the comparison of old and new code says undecided.
- **`KMeans`.** Preserved means the same groups. With more groups than different rows, equal groups can get another number on 1.8.0. The report says so, and it says undecided when the project may use the numbers.
- **Types.** Some metrics return a `float` in place of a `numpy.float64`. The comparison says undecided when the code may need the old type.

All other limits are in [limits of the catalog](CATALOG.md#limits-of-the-catalog).

## How good the answers are

**What the catalog holds:** 200 changes. 58 were tested with 239 saved runs: 49 show a difference, and 9 show none on the tested inputs or none beyond chance. The other 142 come from the documentation only.

**How well it works:** on 51 authored development cases the check of the new code alone accepts 13 of 25 changed results. With the old and the new code it accepts 0 of 25 and decides 35 of 47 cases. On 20 further pairs, written before the rules, it accepts 0 of 8 and decides 11 of 17, all of them right, and it leaves all 3 pairs open that the text does not settle. This is a repaired score. At the first scoring it decided 12 of 17, reported one of the 3 open pairs as changed, and 12 of its 13 decisions were right. The cases and the rules come from the same project, and nobody outside it has checked them. **There is no independent score.** The [upgrade benchmark](../evals/benchmark/README.md) lists every missed case, and the [results](../RESULTS.md) describe the other measurements.

## Use the check from other tools

| Tool | What it does | State |
| --- | --- | --- |
| [GitHub Action](../integrations/github-action/README.md) | Compares the code before and after a pull request, writes a summary and a SARIF file, and can fail the pull request | Tested on one computer. Not published, and never run on GitHub |
| [MCP server](../integrations/mcp/README.md) | Gives a program one tool, `check_migration`, for two snippets | [One saved run](../integrations/mcp/client-check.json) with the official client, 4 cases in 3 modes. Not published |

A test sends the same 13 pairs through the command line, the Action and the MCP server and requires the same answer. None of them runs the code that it reads.
