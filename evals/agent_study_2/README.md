# The second version of the agent on 24 new questions

*Does the agent answer better when the code fills in the arguments and the model cannot?* In the
[first study](../agent_study/README.md) the agent had 15 of 24 right answers, and the same tools in a fixed order without
a model had 18. In 6 of its 9 wrong answers it gave the test program an argument that is not in the code of the user.
[Version 2](../../src/devresolve/agent_2/README.md) reads the arguments from the code. Here it gets 24 new questions,
beside version 1 and the fixed order. Every rule on this page is fixed in `freeze.json` and in a commit before the first
counted request.

> **Read every number here with this in mind.** 24 questions of our own and one small hosted model. The right answers
> come from saved runs of the same programs that the systems can call. In every question with a run the arguments are
> plain values, besides `random_state=seed`, so the parser is tested only on easy code. The data of each such question
> are those of a program, and the data of a user never are. The families overlap with the first study. Nobody outside
> this project has scored anything. The live website uses no model, and that stays so.

**Correction after the score.** Reading the arguments from the code repaired the agent, from 15 to 22 right answers. But a
[simple method that matches words](../word_match/README.md) with the same information and no model gets 24 of 24. So the
model adds nothing on these questions and is not used. The frozen rule was met against the fixed order, but that rival was
too weak, because it does not read what a question says about its data. The [results page](results.md) is written by a
command from the frozen score and does not have this rival, so read it together with this correction.

```text
python -m evals.agent_study_2 questions                          # draw the questions once
python -m evals.agent_study_2 practice ID ... --billing-is-off   # agent 2 on questions of the first study
python -m evals.agent_study_2 freeze                             # write the rules once, then commit them
python -m evals.agent_study_2 run --billing-is-off               # both agents, go on where the last start stopped
python -m evals.agent_study_2 rival                              # the fixed order without a model, no request
python -m evals.agent_study_2 status                             # the counter
python -m evals.agent_study_2 score                              # count the saved answers once, without a network
python -m evals.agent_study_2 page                               # write the results page
```

`practice` and `run` need the environment of `src/devresolve/requirements-graph.txt`. All other commands run in the usual
one.

## What came out

| | Agent 1 | Agent 2 | Word matching, no model, added later | Fixed order, no model |
| --- | --- | --- | --- | --- |
| Right answers | 15/24 | 22/24 | 24/24 | 17/24 |
| Dangerous errors | 9/16 | 0/16 | 0/16 | 5/16 |
| Comparisons with an argument that is not in the code | 7/21 | 0/19 | not counted | not counted |

**By the two frozen rules agent 2 is useful, and better than agent 1.** The rules compare it with the
fixed order only. It got all 15 questions right that agent 1 got right, and 7 more. [Every number, every question and both
wrong answers](results.md). The run took 124 requests, and none was lost.

Two things made the difference, and only one of them is about arguments:

- **The arguments.** In 7 of its 9 wrong answers agent 1 changed the call. In 5 it added an argument, mostly `n_init`,
  which hides the new default. In 2 it left one out (`eta0`, `average`), and the call then did not fail. Agent 2 has no way
  to do either.
- **The data.** In the other 2 agent 1 ran another program with other data. Agent 2 reads one line about each data set,
  which agent 1 does not have. The fixed order never reads what a question says about its data. It takes the first data
  of the first program that fits. All 6 questions that agent 2 got right and the fixed order did not depend on that
  choice. In this study a question always describes the data of some program, so there is always an exact match to find.
  With the data of a user there is none, and this advantage can be smaller or gone. The word matching reads the same line
  and has the same advantage without a model.

The numbers of the first study are no measure for this one. The fixed order has 17 here and had 18 there, on other
questions.

## The three systems

| System | Requests at most | What it is |
| --- | --- | --- |
| Agent 1 | 96 | version 1 with its prompt, unchanged |
| Agent 2 | 96 | version 2. The model names a program and its data. The code gives every argument of the call |
| Fixed order, no model | 0 | the main rival of the first study, unchanged |

Both agents have the same model, settings and limits: at most 4 requests, 6 tool calls, 3 comparisons and 120 seconds for
one question. They answer each question one after the other and take turns in going first. Each system has its own saved
comparisons, so none gains time from another.

**The 24 questions of the first study were used to develop version 2.** So they say nothing about version 2 any more, and
no score for them is given. The development took 40 requests on 14 of them, and the prompt and the lines about the data
changed in between. The last version of the text was tried on two questions only, `q11` and `q12`, and the limit cut off
`q12`. What a second reading of the code found after that was repaired and tested with prewritten answers, without a
request.

## The questions

| Right answer | Questions | Where it comes from |
| --- | --- | --- |
| result changes | 10 | a saved run of the same call on both versions |
| call fails | 6 | the same |
| same on the tested input | 5 | the same |
| cannot tell | 3 | new ones: the code leaves open what decides the answer, and no program calls it |

- The templates, the wording and the drawing are those of the first study. The seed is 20261228.
- No run and no call of the first study comes back, and no question has the code of an old one. That includes the run that
  repairs its answer for `q07`. Two new questions can show the same code with other data.
- **No measurement comes twice.** `KMeans()` and `KMeans(init="k-means++")` are two calls with the same values, because
  the second only writes out a default. Such a pair would count one fact as two questions, so only one of them can come,
  and none that the first study has measured already.
- **At most 4 questions come from one family.** The first study took up to 3 of each. Without its runs, 3 would leave
  hardly any choice: the 10 changed calls would need 3 from each of three families and the only one that is left of a
  fourth. The two practice families of the first study stay out.
- **The fault behind `q07` is repaired.** The first drawing compared the inputs of both versions with `==`, and Python
  calls `0` and `False` equal. Here the types count too. The old file is unchanged, because it is frozen.
- **A call that already fails on 1.3.2 is left out,** because the question says that the code ran there. A call is also
  left out when two saved runs of it give different answers. There is none at the moment.
- The right answers stand in [answers.json](answers.json), apart from [questions.json](questions.json). No system reads
  them. No system had answered a new question before the freeze.

## The two rules

1. **Useful:** agent 2 has at least 18 of 24 right answers, at most 1 dangerous error, and at least as many right answers
   as the fixed order. A tie goes to the fixed order: the rule can then still be met, but the first choice is the simpler
   system.
2. **Better than before:** agent 2 has more right answers than agent 1 on these questions, and not more dangerous errors.

Each question is scored once. The result is published, whatever it is.

A score of this study and one of the first study must not be compared directly, because the questions differ. That is why
agent 1 answers the new questions too.

## What is counted

- Right answers. The answer counts, also when it is not supported.
- **The dangerous error:** the result changes or the call fails, and the answer says "same on the tested input".
- "Cannot tell" although a run gives an answer, an answer although nobody can know it, and answers that cannot be used.
- Answers that the check of the agent supports, and those that are supported and right. The check of version 2 has one
  rule more. The fixed order has no check.
- Requests, tokens and seconds.
- How often an agent gave an argument that does not stand in the code with the same value and type. It is counted twice:
  in the calls that the model asked for, refused ones included, and in the comparisons that a program really ran.
- For each two systems, the questions that only one of them got right.

Counts stand first, with 95% Wilson intervals beside them.

## The requests

| Task | Requests at most |
| --- | --- |
| `practice` | 40, agent 2 on questions of the first study |
| `agent-1`, `agent-2` | 96 each |
| `reserve` | 18, a request again after one that brought no answer |

Together at most 250. The counter, the pace and the stop at the daily limit are those of the first study. A request is
counted in a file before it is sent. The counter, the raw answers and the saved states stay in
`data/generated/agent_study_2/`, which Git ignores.

**A request that brings no answer stops the whole start.** The next start asks it again from the reserve, at most twice.
Without this rule an outage of the network would end every question as a wrong answer of an agent, while the fixed order
needs no network.

## The files after the score

| File | Holds |
| --- | --- |
| `results.json` | written once by `score`: times, requests, `systems` with every count, `pairs`, `rules`, and `rows` with each question, from which all counts can be made again |
| `causes_results.json` | written after the score: a `note`, one cause for every wrong answer of agent 2, and `wrong_in_our_list` when an answer of our own list is wrong |
| `results.md` | written by `page` |
