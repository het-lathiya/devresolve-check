# Public code study: how many projects hold an affected call

*In a fixed sample of public projects, how many contain a call that is affected by a change of the list?*

The check reads 200 public projects as text. **A match means that the result can change, not that it did.** No project
was installed, imported or run. Projects with a topic and stars are not typical code, so the shares describe this
sample and not all Python code.

```text
python -m evals.prevalence collect      the candidate list, the draw and the commits
python -m evals.prevalence scan         fetch, check and delete each project, again until nothing is left
python -m evals.prevalence draw         40 findings for a reader
python -m evals.prevalence count        write results.json
```

**What is not here:** the list with the names and the commits of the projects, and what the check said about each. So this count cannot be repeated in this copy, and `scan`, `draw` and `count` stop. `collect` stops too, because the sample is drawn once. The rules, the code and the totals are here to be read.

## Rules

[rules.json](rules.json) was written before the list was collected, and no rule is changed after the first check of a
project. `scan` refuses to start while a file of this folder differs from the last commit.

- **Sample.** Public repositories on GitHub with Python as their main language, the topic `scikit-learn` or `sklearn`,
  at least 5 stars, a push in the last 24 months, a licence that GitHub recognises and at most 200 MB. No fork and no
  archived project. The list is sorted by the number of the repository, and 200 are drawn with a fixed seed.
- **Nobody is replaced.** A project that cannot be fetched or read, or that never imports scikit-learn, stays in the
  200 and is counted under its own heading.
- **Fetch.** One saved commit, without history, submodules or files over 5 MB, into a temporary folder. Only Python
  files, notebooks and files that state versions are written out. Git runs without hooks, filters, stored logins and
  settings of the computer.
- **Limits.** 600 seconds for a fetch, 300 for the check, 120 for reading imports and versions. The check has limits of
  its own, for example 500 files of 256 KB. What it leaves out is counted by reason.
- **Privacy.** Git holds rules, seed, totals and the hash of the list. The list with names and commits stays on the
  computer of the study. No project is named.

## Counts

| Count | A call counts when |
|---|---|
| `any_finding` | it meets the condition of any listed change |
| `condition_met` | saved runs on both versions confirmed that change |
| `silent` | that confirmed change gives another result on 1.8.0 without an error or a warning |
| `fails` | that confirmed change makes the old call fail on 1.8.0 |
| `documentation_only` | only the documentation names that change |

`silent` and `fails` are parts of `condition_met`. "Silent" has the meaning of the Changes page: a saved run of the same
call gives a value on both versions, the values differ, and 1.8.0 warns of nothing. A test compares the changes with
those of the page. One call can meet several changes, so calls of two rows must not be added.

A project counts once in each row. Each share is given twice, of all 200 drawn projects and of those that were read
and import scikit-learn, with a 95% Wilson interval. Tests, examples and documentation are counted apart from other
code, by the names of folders and files in the rules.

A place that the check could not decide is no finding. It stands in `not_analysed` with its reason.

**Versions.** What the requirements, constraints, packaging and conda files of the root folder, or of a folder in it,
say about scikit-learn: only versions below 1.4, also 1.4 or newer, or nothing. Statements that disagree are `unclear`.

## Check for false hits

One finding is drawn from each project, then 40 of these projects. In a separate reading, apart from the work on the
check, the code around each one is called right, wrong or unclear with a reason. This reading was done inside the
project and is no independent review. A fault of the check is counted and described, and
not repaired in this study.

The published numbers were measured before the check was repaired and still contain both faults: calls that run on
older versions only, and a second change of a call that already fails. The repair covers most of these forms. An argument
that neither version knows, such as `n_jobs` of `KMeans`, is still not noticed.

## Results file

`results.json` holds totals only. The command refuses a text that looks like a name, a path or an address.

```text
study, rules_hash, sample_hash, scanned_at, checker_commit, checker_source, catalog_digest, candidates, drawn
projects        fetched, read, with_scikit_learn, not_fetched, not_read, no_scikit_learn, reasons
shares          any_finding, condition_met, silent, fails, documentation_only. Each of them:
                projects, of_drawn {of, share, low, high}, of_scikit_learn {of, share, low, high},
                calls, calls_in_tests_or_examples, projects_in_other_code
only_documentation   projects with findings of that kind and no other
undecided       projects, projects_without_a_finding, calls. The setting that decides is not visible
not_analysed    reason: {projects, calls_or_files}
top_changes     id, projects, projects_in_other_code, calls, calls_in_tests_or_examples, basis, silent
versions        below_1_4, allows_1_4, says_nothing, unclear
versions_with_silent   the same four, for the projects of the row silent
left_out        projects and files: over 5 MB, or with a name that cannot be written
reading         drawn, right, wrong, unclear, causes, or null before the reading
checker_faults  description, findings, projects
```

`sample_hash` is the hash of the drawn list with its commits, which `sample.json` holds too. `share`, `low` and `high`
are fractions from 0 to 1.
