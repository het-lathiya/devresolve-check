# DevResolve check

**A scikit-learn upgrade can change your results without an error, and this tool finds such calls.** It covers the upgrade from 1.3.2 to 1.8.0 and only reads your code. It called 0 of 25 changed calls preserved, but these are our own test cases, and nobody outside the project has checked them.

## A real example

The same line on the same 600 generated points:

```python
KMeans(n_clusters=15, random_state=0).fit(X).inertia_  # lower is better
```

| 1.3.2 | 1.8.0 | 1.8.0 with `n_init=10` |
| ---: | ---: | ---: |
| 949.92 | 981.81 | 949.92 |

On 1.8.0 no message says that the result is worse. The number of starts went from ten to one. Saved runs: [`a82dd7c25608f0a7`](data/catalog/runs/a82dd7c25608f0a7.json) without the repair, [`7b74fe73ee372b5c`](data/catalog/runs/7b74fe73ee372b5c.json) with it.

<img src="docs/images/start-page.png" width="620" alt="The start page of the website. A code window shows an edited file with an answer beside each call: KMeans changed, OneHotEncoder preserved, mean_squared_error changed.">

## Install and run

You need Python 3.12 and a virtual environment. scikit-learn is not needed. In a copy of this repository:

```sh
python -m pip install .
devresolve check path/to/project --prior 1.3.2 --target 1.8.0
devresolve check --before old/ --after new/ --prior 1.3.2 --target 1.8.0
```

The first check lists calls that break or change. The second says for each call whether an edit keeps the old result. To see it at once, give the folders `before` and `after` in `samples/upgrade-evaluation-pipeline`: 4 calls changed, 3 undecided, 4 preserved, and exit code 1 because something changed. [All options and answers](docs/USING_THE_CHECK.md).

## The main result and its limit

| On 51 open cases, with old and new code | Result |
| --- | --- |
| Changed calls called preserved | **0 of 25** |
| Cases decided, of those that can be decided | 35 of 47, all 35 right. The other 12 stay open |
| Independent cases | **0** |

The rules and the cases come from the same project, and nobody outside it has checked them. **There is no independent score.** 0 of 25 does not mean that the true rate is 0: one more pair, written to fool the check, is still called preserved.

## How it works

```mermaid
flowchart LR
  V["Both versions of scikit-learn"] --> R["Reviewed test programs, every run saved"]
  D["Documentation"] --> L["List of changes"]
  R --> L
  C["Your code, read as text"] --> F["Fixed rules"]
  L --> F
  F --> A["preserved, changed, documented or undecided"]
```

The list has 200 changes. 58 were tested with 239 saved runs on both versions. The other 142 come from the documentation only, and the report says so for each. No model decides. [Architecture](docs/ARCHITECTURE.md), [the list](docs/CATALOG.md).

## What failed

- **A classifier that finds silent changes in release notes.** Word counts found 4 of 11, below the floor of 60%. The length of a note alone found 7. A small encoder found 8, but it was not chosen, because the choice was made before the test.
- **A hosted model that judges edits.** `gemini-3.5-flash-lite` accepted 9 of 25 changed calls in the same 51 cases.

Neither is part of the check. [All results](RESULTS.md).

## Repeat the numbers

```sh
python -m pip install -e .
python -m evals.benchmark --system catalog-comparison
python -m unittest discover -s tests -t .
python -m devresolve.verifier check a82dd7c25608f0a7 7b74fe73ee372b5c --rerun
```

In the score, `by_case` holds the counts of the table above: `false_acceptance`, `coverage` and `selective_accuracy`. The tests need several minutes, and `-v` shows why some are skipped. The last command runs the example again. It needs [two more environments](docs/CATALOG.md#repeat-the-evidence), one for each version of scikit-learn.

[`evals/published_runs.json`](evals/published_runs.json) holds the totals of the measured runs. It is saved evidence and was not edited, so its commands still hold the old package name. `EXPORT.json` lists the hash of every file here and the private commit that this copy was made from.

## Limits

- One library, two exact versions.
- An empty report does not mean that an upgrade is safe. Some uses are [missed without a message](docs/USING_THE_CHECK.md#check-a-project-before-an-upgrade).
- Settings that come from variables, files or wrappers often stay undecided.
- The [GitHub Action](integrations/github-action/README.md) and the [MCP server](integrations/mcp/README.md) are not published. The Action has never run on GitHub.

## Website, licence and sources

The [website](https://dev-resolve.vercel.app) shows saved answers of the check. The website and its server are not in this repository. A sleeping server can need minutes, see the [report about that fault](docs/COLD_START.md). This repository is a copy of one part of a private project and is written by a command, so changes are made there.

Built by Het Lathiya. [MIT licence](LICENSE). Texts of scikit-learn stay under BSD-3-Clause, see [licences](docs/LICENCES.md). More: [benchmark card](docs/BENCHMARK_CARD.md), [model card](docs/MODEL_CARD.md), [training code](evals/change_classifier/README.md).
