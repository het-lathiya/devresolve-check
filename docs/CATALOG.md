# Change catalog and upgrade check

`devresolve check` reads a project and reports the scikit-learn calls that break or change between exactly 1.3.2 and 1.8.0. It uses a catalog of changes. This page explains how an entry gets into the catalog, what its status means and how to repeat the evidence.

## From two installed versions to a finding

| Step | Command | Result |
| --- | --- | --- |
| 1. Inventory | `python -m devresolve.inventory compare` | `data/catalog/candidates.json`: every difference between the public names, parameters, defaults and positions of the two versions, each with a triage decision |
| 2. Comparison runs | `python -m devresolve.verifier run <name>` | Runs one reviewed fixture in both environments and compares the results |
| 3. Catalog | `python -m devresolve.catalog build` | `data/catalog/changes.json`: the verified entries, plus an entry for every other candidate that affects an existing call |
| 4. Check | `python -m devresolve.cli check <path> --prior 1.3.2 --target 1.8.0` | Findings, and everything that could not be analysed |

Steps 1 and 2 need two environments. Step 3 reads tracked files only. Step 4 needs neither scikit-learn nor the environments.

## What a status means

| Status | Meaning |
| --- | --- |
| `verified` | At least one saved run on both versions shows the stated verdict. The verdict can also be that the tested inputs gave the same result. The loader refuses the entry when the run is missing or was edited. |
| `documented_only` | The documentation or the signature shows the change, for most entries in both versions and for a few in 1.8.0 only. Nobody ran it. |
| `untriaged` | A difference was found and its effect is not known. A call that meets it is reported as not analysed. |

A verdict describes the tested inputs. **There is no verdict that says "safe".** Other inputs can behave differently, and a change inside scikit-learn that alters no name, parameter or default is found only if somebody tested it.

## How two results are compared

- Both sides run in separate processes with the same NumPy, SciPy, joblib and threadpoolctl versions. Only scikit-learn differs.
- Results are equal within a stated tolerance. Cluster labels are compared as groups, and the free sign of a vector is aligned first.
- Results that depend on a seed are compared over at least 30 seeds. The question is whether swapping the two versions explains the difference. When the seeds can neither show a shift nor exclude one, the verdict is `unresolved`.
- A time-out or crash is `unresolved` and never a change.
- `changed_default` is used only when stating the earlier default on both sides removes the difference.
- An action that an entry with runs recommends was itself run and compared.

The rules and tolerances are at the top of `src/devresolve/verifier/rules.py`.

## Repeat the evidence

Create the environments with Python 3.12. They are ignored by Git. In Windows PowerShell:

```powershell
py -3.12 -m venv .local\envs\sk132
.local\envs\sk132\Scripts\python.exe -m pip install --only-binary :all: -r src/devresolve/verifier/requirements-sk132.txt
py -3.12 -m venv .local\envs\sk180
.local\envs\sk180\Scripts\python.exe -m pip install --only-binary :all: -r src/devresolve/verifier/requirements-sk180.txt
```

On macOS or Linux:

```sh
python3.12 -m venv .local/envs/sk132
.local/envs/sk132/bin/python -m pip install --only-binary :all: -r src/devresolve/verifier/requirements-sk132.txt
python3.12 -m venv .local/envs/sk180
.local/envs/sk180/bin/python -m pip install --only-binary :all: -r src/devresolve/verifier/requirements-sk180.txt
```

```sh
python -m devresolve.catalog check            # changes.json matches its sources
python -m devresolve.verifier check           # every saved run still gives its verdict
python -m devresolve.verifier check --rerun   # run everything again
```

With the same two environments, `python -m devresolve.inventory check` reproduces `candidates.json` byte for byte.

A rerun reports three things and never mixes them:

| Report | Meaning | Fails |
| --- | --- | --- |
| Verdict | The answer of the comparison, for example `breaks` | yes, when it is another one |
| Numbers | Identical, within the tolerance of the run, or other numbers | no, but they are counted |
| Input data | Whether the generated data has the same digest | no, but it is counted |

Another operating system rounds differently, already while the data is generated. The verdict can hold while some digits
do not. The tolerance is part of the saved run and is not widened for this.

Only fixtures in `src/devresolve/verifier/fixtures/` are run. A request names a fixture and gives values from a fixed list. Code, paths and imports cannot be passed in. Code from a scanned project is never run.

The tests that need the environments are skipped with a reason when these are missing, and `-v` shows it. The long ones also need a variable: `DEVRESOLVE_VERIFIER_TESTS=1` runs the fixtures on both versions, and `DEVRESOLVE_DIFFERENTIAL_TEST=1` compares calls that are drawn at random.

## Limits of the catalog

- Methods of an object, such as `model.fit`, are not part of the inventory. Some public names have no signature that can be compared. `candidates.json` gives their number.
- The triage was made inside the project from the installed documentation, and nobody outside it has checked it. The tests prove that a cited place exists, not that the reading of it is right.
- The comparison sees names, parameters, defaults and positions. It does not see a parameter that kept its default and became deprecated, such as `n_jobs` of `LogisticRegression`, or a value that is refused only for some data, such as `solver="liblinear"` with three classes. Such a change has an entry only if somebody tested it.
- A documented entry can apply to more calls than are really affected when the effect depends on the data. The comparison of old and new code then answers undecided, with the reason `unseen_condition`.
- When saved runs agree only on average over many random seeds, the comparison answers undecided with `random_variation`. When the project changes a setting outside the call, for example with `set_params`, the answer is `changed_elsewhere`. Other edits can take an answer back too: `changed_definition` for a value that an edited line, an edited file or the global random seed can change, `argument_order` for arguments that act on each other, `cannot_run` for code that Python refuses, `old_name_read` for a setting that is read under its removed name, `version_dependent` for code that asks which version is installed, `shared_random_state` for a call that draws random numbers together with a changed one, and `own_package` for a project with its own folder named `sklearn`. Five more reasons look at the whole project: `group_numbers`, `result_type` for a metric or a score whose type matters, `name_still_used` for a name that the edit removed and another place still needs, `setting_read` for an edited setting that is read back, and `warning_watched` for code that reacts to warnings.
- The changed stopping rule of the SGD classes has entries for a missing `tol` and for a few numbers only. Another number can change the result too. The comparison answers undecided there, and the scan of one copy lists the call as not analysed. A missing `eta0` with the schedules `constant`, `invscaling` or `adaptive` has its own entries for `SGDClassifier` and `SGDOneClassSVM`: 1.3.2 refuses the call and 1.8.0 trains with 0.01.
- With more groups than different rows, `KMeans` and `k_means` can give equal groups other numbers on 1.8.0. For these two, preserved means the same groups and not the same group numbers, and the answer says so. When the project uses the labels, the centres, `transform`, `predict` or `n_iter_` in a way that is not on a short list of harmless uses, the answer is undecided with `group_numbers`. The check of one copy cannot list every `KMeans`, so its notes say it.
- Some metrics, such as `mean_squared_error`, and the `score` of many estimators return a `numpy.float64` on 1.3.2 and a `float` on 1.8.0. The value is the same, but a `float` has no `round` method or `item`, and dividing by zero is an error. The catalog has no condition for the use of a result, so this is no entry. The comparison answers undecided with `result_type`, and the check of one copy lists such a metric call as not analysed. Metrics outside the catalog, such as `accuracy_score`, change in the same way and are not reported.
- The comparison of two folders reads only Python files and notebooks. Every other file, such as a settings file, a requirements file or data, is compared by content. One that was changed, added or removed is named with its path and gives exit code 3, and its effect is not judged. Documentation is left out: `.md`, `.markdown`, `.rst`, `.adoc`, `.txt` and names such as `LICENSE`. Text files for requirements and constraints and `CMakeLists.txt` count. A setting in another `.txt` file is not seen. Environments, caches and version control are never read. A link, a file over 256 KiB with an unchanged size, and files over the limit of 500 files or 16 MiB in all are named as not compared.
- A function that collected extra keywords in 1.3.2 and refuses them now, such as `density`, has a candidate but no entry, because no fixed parameter name identifies the affected calls.
- A verified entry with an unchanged result was tested on a few small data sets. It is not a proof for other data.
- The saved runs were made on one Windows computer. Another processor can round differently.
