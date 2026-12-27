# An agent for one upgrade question

*What happens to this call after the upgrade?* A hosted model gets the question, searches the documentation of
scikit-learn 1.3.2 and 1.8.0, lets a reviewed program run on both versions, and then answers. A check without a model
looks at the answer. The agent is a local experiment. The live website does not use it.

The example commands need no key and no network. Their replies, passages and results are prewritten. Work in a Git
clone. In a downloaded archive every command but `compare-loop` stops, because it asks Git whether the saved state is
ignored.

```sh
python -m pip install -e . -r src/devresolve/requirements-graph.txt       # in an environment of its own
python -m devresolve.agent ask --scripted                        # ask the first example and wait for a person
python -m devresolve.agent decide THREAD approve --scripted      # approve, reject or again
python -m devresolve.agent threads --scripted                    # every thread and its state
python -m devresolve.agent continue THREAD --scripted            # go on after a crash
python -m devresolve.agent compare-loop                          # the graph beside an ordinary loop
```

`python -m devresolve.agent ask "your question" --billing-is-off` asks the hosted model. The flag is the word of the
owner of the key that billing is off. It needs the setting `GEMINI_API_KEY` in the environment or in the file `.env` of
the root folder, the two environments of [docs/CATALOG.md](../../../docs/CATALOG.md) and the built
passages of the [retrieval study](../../../evals/retrieval_study/README.md). This folder allows 20 requests in total.
`--no-pause` does not wait for a person and keeps no answer.

## The graph

```text
start -> model <-> tools
         model -> check -> pause -> save -> end
                           pause -> model, once more
                  check -> save, when no person is asked
```

| Step | What it does |
| --- | --- |
| model | sends one request. The reply is tool calls or an answer |
| tools | checks and runs every call of the reply, in its order |
| check | compares the answer with what the tools returned. No model is asked |
| pause | waits until a person approves, rejects or asks once more |
| save | writes the trace, and the answer if it was approved |

## The two tools

| Tool | Input | Returns |
| --- | --- | --- |
| `search_documentation` | a query, and the version 1.3.2 or 1.8.0 | at most 5 passages with their ids |
| `run_comparison` | the name of a reviewed program, input values, a number of seeds | the values or the error of both versions, and whether they agree |

The search is BM25. The passages of the other version are taken out before the ranking.

**No code of a model ever runs.** The model names one of 14 programs of the [verifier](../verifier) and gives values.
Each value is checked against its typed limits before a process starts. A refused call gets a short reason and counts
as a tool call.

The model sees the programs, their inputs and the word `yes`, `no`, `by_chance` or `not_decided`. It does not see our
list of changes, our saved runs, the verdict of the verifier or its reasons.

A question, a passage and a result are data. The prompt says so, but the protection is in the code: whatever a text
says, only the two tools exist and their inputs are checked.

## Limits for one question

| Limit | Value |
| --- | --- |
| requests to the model | 4. The last one may only answer |
| tool calls | 6, refused ones included |
| comparisons | 3 |
| seconds of work | 120, for requests and tools together. Waiting between requests and for a person is not counted |

A comparison gets the time that is left, less 25 seconds for the answer. When 25 seconds or less are left, the next
request may only answer. That request has its own limit of 30 seconds, and a failed one is asked again, so a question
can take longer than 120 seconds. A call beyond the sixth gets a refusal and does nothing.

## The answer and its check

An answer has one sentence, word for word quotes with the ids of their passages, the ids of the comparisons and one of
four verdicts: `result changes`, `call fails`, `same on the tested input` or `cannot tell`. The check asks:

1. Does each quote stand in a passage that this run returned? Only white space is evened out.
2. Does each comparison exist in this run?
3. Does it say `same on the tested input` although any comparison of this run shows a difference?
4. Does each verdict except `cannot tell` name a quote or a comparison?

If one of these fails, the answer is marked as not supported. The check proves where an answer comes from. It does not
prove that the answer is right, for example when the comparison ran on other data than the question.

## The saved state

Each question is a thread. Its state is in `data/generated/agent/threads.sqlite`, which Git ignores. It is saved before
the next step starts. The state is plain data: no pickle, and a class in a changed file is not loaded.

A step can run again after a crash. So a request is counted in a file before it is sent, and its reply is saved under a
fixed key. A finished comparison is saved under the hash of its inputs and its code. A step that runs again finds both.

| The process is killed | After the restart |
| --- | --- |
| between two steps | the same answer and the same number of requests |
| after the reply, before the state is saved | the same. The saved reply is used |
| while a request is open | one request more. Nobody knows whether the first one arrived, so it stays counted |

A request without a reply is asked at most twice more. The reserve pays for that. When the reserve is empty, the
question ends without an answer. A comparison that ran out of time is not saved, because it can finish another time.

The model signs its tool calls. The service refuses the next request if a signature is missing, so the state keeps them
unchanged. They are in no result, no report and no trace.

## The pause

`ask` waits for a person. Only an approved answer is written to `data/generated/agent/kept/`, one file for each. A
person can also approve an answer that is not supported. The file then says so. `again` starts one more round with new
limits, once.

## Traces

Each finished question has a trace in `data/generated/agent/traces/`: steps, times, tokens and outcomes, in the form of
the [run registry](../registry/traces.py).

LangSmith is off. `--langsmith` with a `LANGSMITH_API_KEY` in the local settings turns it on for one command. A variable
alone cannot turn it on.

- The question, the steps, the passages, the results and the answer are sent after the run, to the project
  `devresolve-agent`. So use it only for questions that may leave the computer.
- The automatic tracing of LangGraph is not used, because it would send the whole state with the signatures.
- A text with a local path or a secret setting is left out as a whole, and the secret filter of the package runs too.
  Facts about the computer, the repository and its variables are not sent.
- If the key is missing or the service fails, the program says `no` and the result stays the same.

## What LangGraph adds, and what it costs

[plain.py](plain.py) is the same agent as an ordinary loop. Both use the steps in [loop.py](loop.py). On the five
scripted questions both give the same answers and the same calls. So the graph does not make an answer better.

| | Graph | Ordinary loop |
| --- | --- | --- |
| goes on after a crash | yes | no. The saved replies help, but the loop starts at the beginning |
| waits for a person, also for days | yes | no |
| keeps every earlier state of a question | yes, in the file. No command shows it | no |
| lines of code beside the shared steps | 238, in `graph.py` and `store.py` | 18 |
| packages beside those of the server | 33, about 19 MB | 0 |
| time to load | about 7 seconds | about 2 seconds |
| one scripted question | 183 to 352 ms | 52 to 69 ms |

The times are from one Windows computer that was busy with other work, so they are only rough. The question times come
from three runs of `compare-loop`. A real question takes seconds, so the extra time does not matter there. For this small
agent the saved state and the pause are the only reasons for LangGraph.

## Not known

- The scripted tests show that the limits, the check and the restart work. They say nothing about how good the answers
  of a model are.
- The programs use fixed data. A question about other data can only get a similar comparison.
- A new warning of a version is not shown to the model. It sees values and errors.
