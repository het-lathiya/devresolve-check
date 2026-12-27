# Architecture

How the check, the verifier and the evidence fit together. The website and its server belong to the private project and are not in this repository.

```mermaid
flowchart LR
  subgraph Evidence
    V["verifier: runs a reviewed fixture on both versions"] --> R["data/catalog/runs"]
    R --> C["data/catalog/changes.json"]
    D["Documentation of both versions"] --> C
  end
  subgraph Check
    S["scanner: reads code as text"] --> K["checker: one project"]
    S --> P["repairs: before and after an edit"]
  end
  C --> K
  C --> P
  R --> P
  K --> O["text, JSON, Markdown or SARIF"]
  P --> O
```

## The parts

| Part | Where | What it does |
| --- | --- | --- |
| Scanner | `src/devresolve/scanner.py` | Parses Python files and notebooks with `ast` and finds the scikit-learn calls. It never imports or runs them |
| Check of a project | `src/devresolve/checker.py` | Compares each call with the conditions in the list of changes |
| Comparison of an edit | `src/devresolve/repairs.py`, with `edits.py`, `uses.py`, `evidence.py` and `other_files.py` | Matches the calls of the old and the new code and decides: preserved, changed, documented or undecided. The rules and their order are at the top of the file |
| Command and formats | `src/devresolve/cli.py`, `sarif.py`, `repair_report.py` | `devresolve check` and its four formats |
| List of changes | `data/catalog/changes.json`, read by `src/devresolve/catalog/` | One entry for each change, with its condition, its status and its evidence |
| Verifier | `src/devresolve/verifier/` | Runs reviewed fixtures in two environments, one for each version, and compares the results |
| Saved runs | `data/catalog/runs/` | One file for each comparison: inputs, seeds, package versions, results, verdict and the hash of the code |
| Integrations | `integrations/` | A [GitHub Action](../integrations/github-action/README.md) and an [MCP server](../integrations/mcp/README.md) around the same check. They add no rule |
| Benchmark | `evals/benchmark/` | Scores the check on [51 open cases](../evals/benchmark/README.md) |

## From a call to an answer

1. The scanner reads each file as text and resolves the names of the calls. It has fixed limits for files, bytes and depth. What it cannot read or resolve is listed with a reason.
2. The loader reads the list of changes. It refuses a tested entry when its saved run is missing or was edited.
3. For one project, a call that meets the condition of an entry is a finding.
4. For an edit, each old call is matched with its new call. The answer is preserved only when saved runs of this edit, or of the unedited call, agree on both versions. When only the documentation supports an edit, the answer is documented. Anything else that is not shown to change is undecided.
5. Edits around the call, other files and later uses of the result can take an answer back. They never make it stronger.

## From two versions to a saved run

1. A comparison names a fixture and gives values from a fixed list. No code, path or import can be passed in.
2. Each side runs in a process of its own, with the same NumPy and SciPy. Only scikit-learn differs. The process gets no setting and no credential of the caller.
3. Fixed rules compare both results within a stated tolerance and give a verdict. No verdict says "safe".
4. The run is saved with an id that is a hash of its content. [The catalog page](CATALOG.md#repeat-the-evidence) shows how to repeat it.

## Decisions and their cost

- **Rules and no model.** The same input gives the same answer, and each answer names its evidence. The cost is narrow coverage: a change that is not in the list is not found.
- **Preserved needs a saved run.** The documentation alone is never enough. The cost is that many calls stay undecided.
- **Your code is never run.** The check can read code that you do not trust, and it needs no scikit-learn. The cost is that values known only while the program runs are not seen.
- **Two exact versions.** Every other version is refused and never replaced by the nearest one.
