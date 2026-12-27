# An agent with documentation and tools on 24 questions

*Does an agent that searches the documentation and runs both versions answer better than simpler ways?* The
[agent](../../src/devresolve/agent/README.md) and three other systems get the same 24 questions about an upgrade from
scikit-learn 1.3.2 to 1.8.0. A second question uses the 71 cases of the [earlier study](../hosted_study/README.md): do
documents help the model to judge an edit? Every rule on this page is fixed in `freeze.json` and in a commit before the
first counted request. The page `results.md` is written by a command.

> **Read every number here with this in mind.** One small hosted model, one prompt for each system and 24 questions of
> our own, about two versions of one library. The right answers come from saved runs of the same programs that the agent
> can call. So an agent that finds the right program and the right inputs repeats the experiment that made the answer.
> Nobody outside this project has scored anything. The live website uses no model, and that stays so.

```text
python -m evals.agent_study ready                                 # is a key in the local settings? yes or no
python -m evals.agent_study questions                             # draw the questions once
python -m evals.agent_study practice --billing-is-off [--part P]  # invented questions, before the freeze
python -m evals.agent_study freeze                                # write the rules once, then commit them
python -m evals.agent_study run [TASK ...] --billing-is-off       # go on where the last start stopped
python -m evals.agent_study rival                                 # the fixed order without a model, no request
python -m evals.agent_study status                                # the counter
python -m evals.agent_study score --records FILE                  # count the saved answers once, without a network
python -m evals.agent_study page                                  # write the results page
```

The task `agent` needs the environment of `src/devresolve/requirements-graph.txt`. All other commands run in the usual
one. With `--langsmith` the finished questions of the agent are also sent to LangSmith. That is off by default, and a
missing key or a failure changes nothing.

## The questions

A question shows the code of one call, says in plain words which data it gets, how often it runs and which numbers are
looked at, and asks what happens. It never holds an answer or the name of a program. It says how far two numbers may
differ, because "the result changes" needs a limit. Fixed templates write the texts, so all kinds of answers are
described in the same way.

| Right answer | Questions | Where it comes from |
| --- | --- | --- |
| result changes | 10 | a saved run of the same call on both versions |
| call fails | 6 | the same |
| same on the tested input | 5 | the same |
| cannot tell | 3 | written by us: the code leaves open what decides the answer, and no program calls it |

- The 21 questions are drawn with seed 20261227 from the verified entries of the catalog, without the entries "within
  random variation". Each class is shuffled and walked through. A run is used once, and no two questions show the same
  call on the same data. The same seed gives the order of the 24.
- **At most 3 questions come from one family, not 2 as planned.** Two families are kept for the practice. The other 8
  have saved runs of the same call on both versions. Two from each would give 16 questions, and 21 are needed.
- The right answer is the verdict of the run, not the opinion of a person or a model. It stands in
  [answers.json](answers.json), apart from [questions.json](questions.json), and no system reads it.

## The four systems

| System | Requests at most | What it gets |
| --- | --- | --- |
| Gemini alone | 24 | the question |
| Gemini with documents | 24 | the question and 5 passages for each version |
| The agent | 96 | the question, a search and the programs, at most 4 requests for one question |
| Fixed order, no model | 0 | the same search and the same programs |

The three prompts say the same about the task, the answers and the form. The passages come from the frozen passages of
the [retrieval study](../retrieval_study/README.md), with the exact version filtered before the ranking. For the systems
in which no model writes a search, the names in the code are the search words. Both systems with documents are told not
to answer from memory. The model alone has nothing else.

**The fixed order is the main rival.** It searches both versions and takes the first program of the list that can call
the name in the code. It gives the program the arguments of the code that the program takes, with values that it allows,
and the first allowed value for everything else that must be set. An argument that the program does not take is left
out. An error on 1.8.0 alone means "call fails". Results that do not agree mean "result changes", results that agree
mean "same on the tested input". Everything else is "cannot tell". It answers only after the freeze. A simpler form
without the arguments of the code is counted as a note.

> **Known before the freeze:** a trial of the code showed which programs and inputs this rival picks for the 24
> questions. They fit the name in 21 of 21 questions and are those of the saved run in 11 of 21. No result and no score
> was seen, and neither the rival nor the questions changed afterwards.

**Our own check is no rival here.** Its list was made from these runs, so it knows the answers.

## What is counted

- Right answers of 24. The answer counts, also when it is not supported.
- **The dangerous error:** the result changes or the call fails, and the answer says "same on the tested input".
- "Cannot tell" although a run gives an answer, and an answer although nobody can know it.
- Quotes that stand word for word in a passage, and answers that the check of the agent supports. The model alone has no
  passages, so nothing is counted for it.
- Whether one of its programs can call the name in the question. Stricter: whether it was the program and the inputs of
  the saved run. Another program with equal data does not count there, and the number of seeds is not compared.
- Requests, tokens and seconds for one question. Waiting between two requests does not count as time.
- An answer that cannot be used is not right. It stays in the total.

Counts stand first, with 95% Wilson intervals beside them. They describe these questions and no other code.

**The floor.** The agent is called useful only if it has at least 18 of 24 right answers, at most 1 dangerous error, and
at least as many right answers as the fixed order without a model. A tie goes to the fixed order: the agent can then
still meet the floor, but the first choice is the simpler system. Whatever comes out, the live website stays without a
model and the check does not change.

## Documents for judging an edit

The 71 cases, the prompt, the settings and the reading of the answers are those of the [earlier
study](../hosted_study/README.md). New are one paragraph in the prompt and 5 passages for each version. The search words
are the names in both codes. The answers are compared with the saved ones without documents and with
`catalog-comparison`, our best check, which accepted none of the 33 changed calls. The two rounds were asked on
different days.

## The requests

| Task | Requests at most |
| --- | --- |
| `practice` | 15, invented questions and edits from [practice.json](practice.json) |
| `alone`, `documents` | 24 each |
| `agent` | 96 |
| `judge` | 71 |
| `reserve` | 20, a request again after one that brought no answer |

Together at most 250. The counter, the pace of one request every 6.1 seconds, the stop at the daily limit and the check
of the model name are those of the earlier study. A request is counted in a file before it is sent, every answer is
saved at once, and a later start asks nothing twice. `run` needs the word of the owner that billing is off, and the
rules in a commit. Each question is scored once, and a second score is refused.

The practice used all of its 15 requests. It showed one fault of ours: the list of programs wrote allowed values in
brackets, and the model sent `["ignore"]` where the program takes `"ignore"`. The list, the prompt and the refusal now
say that an input is one single value. No practice request was left, so this last form of the prompt was tried only
with prewritten replies before the freeze.

The counter, the raw answers and the saved state of the agent stay in `data/generated/agent_study/`, which Git ignores.

## The files after the score

| File | Holds |
| --- | --- |
| `results.json` | written once by `score`. A pair such as `[18, 24]` is a count and its total |
| `example.json` | the steps of the agent for the first question in the frozen order, chosen before any answer was known |
| `example_with_program.json` | the same for the first question in the order that a program covers. It was named at the same time, because nothing can be compared for the first one |
| `failure.json` | the same for its first wrong answer, when there is one |
| `causes_results.json` | written by hand after the score: one cause for every wrong answer of the agent |
| `results.md` | written by `page` |

| Key of `results.json` | Holds |
| --- | --- |
| `frozen_at`, `freeze`, `first_request_at` | times, and the hash of the rules |
| `model`, `requests` | the name in the answers, and requests, failures, tokens and seconds for each task |
| `right_answers` | the right answer of each question |
| `systems` | for each system every measure with `count` and `interval`, and the means for one question |
| `floor` | `text`, `right`, `dangerous`, `fixed_order_right`, `met`, `first_choice` |
| `fixed_order_without_arguments` | the note about the simpler form |
| `judge` | `sets`, `together`, `paired` and `outcomes` of the 71 cases |
| `runs` | for each run `system`, `data_name` and `cases`, so that the private project counts again |

`causes_results.json` has a `note` and `cases`, which gives each wrong question one of five causes: `search`, `choice of
the program`, `inputs`, `reading the result` or `wording`. `page` refuses another word, a missing question and one too
many. `wrong_in_our_list` names an answer of our own list that turned out to be wrong.

## What came out

Written after the score. **The agent misses the floor.** It has 15 of 24 right answers and 3 dangerous errors. The fixed
order without a model has 18 of 24 and also 3. The first choice is the fixed order. [All tables](results.md).

**One right answer in our list is wrong.** For `q07` the list says "same on the tested input", but the call fails on
1.8.0. The code that drew the questions compared the inputs of both versions with `==`, and Python calls `0` and `False`
equal. The rules were frozen, so the list, that code and the score were not changed. With the answer repaired the agent
has 16 of 24 and the fixed order 19 of 24, so the floor is missed all the same. The results page shows both counts.
