# Licences

This page says which licence file covers what. It lists the parts of others that this repository contains.

**The code of this repository is under the [MIT licence](../LICENSE).** It is one part of a private project. The other parts of that project, such as the website and its server, are not covered by this licence.

## Texts of scikit-learn

| Part | Licence | File |
| --- | --- | --- |
| The summaries of the documentation in `data/catalog/` | Short texts of this project about facts in the documentation of scikit-learn, each with the place that it comes from. The documentation is under BSD-3-Clause, by the scikit-learn developers | [`data/changelog/LICENSE-scikit-learn`](../data/changelog/LICENSE-scikit-learn) |
| Short quotes from docstrings, signatures and source code in `evals/benchmark/cases.json` and `tests/fixtures/repairs/pairs.json` | BSD-3-Clause, by the scikit-learn developers | The same file |
| The release notes in `data/changelog/` | BSD-3-Clause, by the scikit-learn developers | The same file. [The page next to it](../data/changelog/README.md) says how the texts were changed |

## Installed or downloaded, not contained

| Part | Where it comes from |
| --- | --- |
| The Python packages in `pyproject.toml` and in the optional environments | `pip` installs them, each with its own licence. |
| scikit-learn 1.3.2 and 1.8.0 | `pip` installs them for the tests and for the runs. BSD-3-Clause |
| The model `all-MiniLM-L6-v2` | Downloaded by a command that you start, into an ignored folder, only to repeat a study. Apache-2.0 |
