# GitHub Action: check the scikit-learn calls of a pull request

This Action compares the Python code before and after a pull request. It says for each scikit-learn call whether the new code does on 1.8.0 what the old code did on 1.3.2. It is made for the pull request that upgrades scikit-learn.

**Not published.** It is in no marketplace, this repository does not run it in its own workflows, and it was tested only on one computer. It has not run on GitHub yet.

## What it does

1. It finds the commit where the pull request left its base branch.
2. It writes the Python files and notebooks of that commit and of the pull request into two temporary folders, and every other file that differs between the two. Documentation such as `.md` and `.txt` is left out, but requirements files are not.
3. It runs `devresolve check --before OLD --after NEW --prior 1.3.2 --target 1.8.0`.
4. It writes a SARIF file and a short Markdown summary, and applies your policy.

The comparison covers the whole project and not only the edited lines. A call that nobody edited can behave differently after the upgrade, and that is the most dangerous case.

## Use

```yaml
on: pull_request
permissions:
  contents: read
jobs:
  scikit-learn:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4
        with:
          fetch-depth: 0
          persist-credentials: false
      - uses: het-lathiya/devresolve-check/integrations/github-action@FULL_COMMIT_SHA
        with:
          prior: "1.3.2"
          target: "1.8.0"
          fail-on: changed
```

`fetch-depth: 0` is needed, because the old code comes from the Git history. Use the event `pull_request`. Do not use `pull_request_target`, which gives a workflow more rights than this check needs.

| Input | Meaning |
| --- | --- |
| `prior`, `target` | Required. Only 1.3.2 and 1.8.0 are supported. Another version is refused. |
| `base`, `head` | The two revisions. The defaults are those of the pull request. |
| `fail-on` | `changed` (default): fail when a call behaves differently. `unproved`: also fail when something is undecided, only documented or not analysed, or when another file differs. `never`: only report. |

A check that could not be made always fails, whatever the policy is. The outputs are `result`, the four counts `changed`, `undecided`, `documented` and `preserved`, `sarif-file` and `summary-file`.

`FULL_COMMIT_SHA` is a placeholder. Write the full id of one of the commits of this repository in its place, so that the code that runs cannot change later. Anybody can read this repository, so no token and no access setting is needed. The runner downloads the whole repository at the commit that you name, because the checker and the catalog are outside this folder.

## Rights

`contents: read` is enough. No secret is used. The Action does not upload the SARIF file. If you want it in the code scanning page, add a step with `github/codeql-action/upload-sarif`, pinned to a full commit SHA that you have checked, and give only that job `security-events: write`.

## What it does not do

- It never imports, installs or runs code of the project. The files are read from the Git objects as plain bytes. Git attributes, filters and hooks do not apply.
- It does not follow links or submodules and does not fetch missing objects.
- It changes no file and writes no comment.
- It does not say that a project is safe to upgrade. Only calls in the catalog of changes are checked.

The Action downloads Python packages: `pydantic` and what it needs, with the versions in `requirements.txt`, into an environment of its own.

## Limits

- A renamed file has no counterpart, so its listed calls are undecided.
- Other files that differ are given to the checker only while it has room for 5,000 files and folders. The summary says how many were left out.
- A revision may have 5,000 source files and 64 MiB of source. More is refused. The checker itself reads 500 files and 256 KiB per file and lists the rest as not analysed. A change in such a file is not found: the result is then 3 and not 1, and with `fail-on: changed` the step passes.
- Another file that differs, such as a settings or requirements file, is listed under "Not proved" and gives the result 3. Its effect is not judged, so with `fail-on: changed` the step passes. A text file that is taken as documentation is not seen.
- Links, submodules, files over 1 MiB and names that the system cannot hold are listed in the summary as not analysed.
- The summary shows 20 entries of each kind. The SARIF file has all of the calls and names up to 100 other files.

## Test it locally

```sh
python -m unittest discover -s tests -t . -p test_integration_action.py
```

To try it on a repository of your own, set the variables at the top of `run.py` and start `python -I integrations/github-action/run.py`.
