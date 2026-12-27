# MCP server: check a scikit-learn migration edit

This server gives one tool, `check_migration`, to a program that speaks the Model Context Protocol over standard input and output. The tool compares two snippets: the code in use now with scikit-learn 1.3.2, and the same code after an edit for 1.8.0. It says for each scikit-learn call whether the behaviour is preserved, changed, documented or undecided.

**Not published.** The server is in no registry and no package. It runs from a copy of this repository.

## Use

The server needs Python 3.12 and `pydantic` in the version of `pyproject.toml`, which `python -m pip install .` installs in an [environment of its own](../../docs/USING_THE_CHECK.md#before-you-start). `PYTHON` below is the interpreter of that environment, and the path starts in the root folder of this repository. The program that uses it starts one command:

```text
PYTHON integrations/mcp/server.py
```

| Argument | Meaning |
| --- | --- |
| `before` | The Python code in use now, as text |
| `after` | The Python code after the edit, as text |
| `prior` | Only `1.3.2` |
| `target` | Only `1.8.0` |

Another version is refused with a message and never guessed. The answer is the report of `devresolve check --before --after --format json`, as a typed result with an output schema and as text. `exit_code` is 0 when every listed call is preserved, 1 when a call changes and 3 when something is not proved.

## What it does not do

- It never imports or runs a snippet. A snippet is parsed as data.
- It opens no network connection and takes no path. It writes the two snippets into a temporary folder of its own and removes it after the answer. It reads only its own code and the catalog.
- It stores and logs nothing that it was given.
- It does not say that code is safe. Only calls in the catalog of changes are checked.

## Protocol

| Client | What the server answers |
| --- | --- |
| Revision 2026-07-28, which has no handshake | `server/discover`, `tools/list`, `tools/call`. Each request names its version in `_meta`. |
| Revisions 2025-11-25 and 2025-06-18 | `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call` |

A wrong argument is a tool error with a message that says what to change. A wrong message is a JSON-RPC error. There are no batches, subscriptions, progress messages or other tools. The list of tools never changes, so `subscriptions/listen` is answered as an unknown method.

## Limits

- 64 KiB for each snippet and 1 MiB for one message. The next message is still read after one that is too large.
- One call at a time. A running call cannot be cancelled.
- A snippet that is not valid Python gets an error and no partial answer.
- The catalog is read once. Restart the server after a change of the catalog.

## Test it locally

```sh
python -m unittest discover -s tests -t . -p test_integration_mcp.py
```

These tests use a small client of their own. [client-check.json](client-check.json) is the record of a run with the official client of the protocol, the Python package `mcp` 2.4.1, on Windows on 24 December 2026. The client connected in three modes, twice with revision 2026-07-28 and once with the handshake of 2025-11-25. In each mode it found the tool and asked four cases:

| Case | Expected | Got |
| --- | --- | --- |
| the edit states the old default | `exit_code` 0 | 0 |
| the call is not edited | `exit_code` 1 | 1 |
| the new value is not visible | `exit_code` 3 | 3 |
| another target version | refused | refused |

The record proves these cases with this client on this system, and nothing about another client. Revision 2025-06-18 was asked only by the small client. A test fails when the server, the pinned client or an answer changes after the record. To make it again, use an environment of its own:

```sh
python -m venv .local/envs/mcp
.local/envs/mcp/bin/python -m pip install --only-binary :all: -r integrations/mcp/requirements-check.txt
.local/envs/mcp/bin/python integrations/mcp/check_client.py .venv/bin/python --write
```

On Windows the folder is `Scripts` instead of `bin`. Without `--write` the command only shows the answers.
