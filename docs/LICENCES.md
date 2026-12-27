# Licences

This page says which licence file covers what. It lists the parts of others that this repository contains.

**The code of this repository is under the [MIT licence](../LICENSE).** It is a copy from a private project. What stays only in that project is not covered by this licence.

## In the website

| Part | Licence | File |
| --- | --- | --- |
| React 19.3.1, React DOM 19.3.1, Scheduler 0.28.0 and Zod 4.6.7 | MIT | `third-party-licenses.md`. The build writes it into `frontend/dist/` from the packages that are in the page, and the website serves it. It is not tracked |
| The fonts Instrument Sans and Geist Mono, both from `@fontsource-variable` 5.3.1 | SIL Open Font License 1.1 | [`frontend/public/font-licenses.txt`](../frontend/public/font-licenses.txt), served with the website. The font files are the unchanged files of the packages |

The other packages in `frontend/package.json` build and test the page. They are not part of it.

## Texts of scikit-learn

| Part | Licence | File |
| --- | --- | --- |
| The summaries of the documentation in `data/corpus.json`, `data/metrics.json` and `data/catalog/`, which the website shows too | Short texts of this project about facts in the documentation of scikit-learn, each with the place that it comes from. The documentation is under BSD-3-Clause, by the scikit-learn developers | [`data/changelog/LICENSE-scikit-learn`](../data/changelog/LICENSE-scikit-learn). The website serves an exact copy, [`frontend/public/scikit-learn-license.txt`](../frontend/public/scikit-learn-license.txt), and links to it at the bottom of every page. A test compares both files |
| Short quotes from docstrings, signatures and source code in `evals/benchmark/cases.json` and `tests/fixtures/repairs/pairs.json`, and the passages in the saved examples of `evals/agent_study/` | BSD-3-Clause, by the scikit-learn developers | The same file |
| The release notes in `data/changelog/`, and the parts of them in `evals/` | BSD-3-Clause, by the scikit-learn developers | The same file. [The page next to it](../data/changelog/README.md) says how the texts were changed |

## Installed or downloaded, not contained

| Part | Where it comes from |
| --- | --- |
| The Python packages in `pyproject.toml` and `requirements*.txt` and in the optional environments | `pip` installs them, each with its own licence. The container image is built from `python:3.12.14-slim`, whose parts keep their own licences, and holds the packages of the server: MIT, BSD-3-Clause, Apache-2.0 and PSF-2.0 |
| LangGraph, its SQLite store with `aiosqlite` and `sqlite-vec`, and the LangSmith client | `pip` installs them in an environment of their own, only for the agent. MIT. `sqlite-vec` can also be used under Apache-2.0 |
| scikit-learn 1.3.2 and 1.8.0 | `pip` installs them for the tests and for the runs. BSD-3-Clause |
| The model `all-MiniLM-L6-v2`, and for other studies `ms-marco-MiniLM-L6-v2` and `Qwen2.5-0.5B-Instruct` | Downloaded by a command that you start, into an ignored folder, only to repeat a study. Apache-2.0. The [model card](MODEL_CARD.md), the [retrieval study](../evals/retrieval_study/README.md) and the [local model page](../src/devresolve/local_model/README.md) have the details |
