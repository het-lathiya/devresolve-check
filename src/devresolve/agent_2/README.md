# The agent, version 2

*What happens to this call after the upgrade?* The [first agent](../agent/README.md) often gave the test program an
argument that is not in the user's code. It then answered a question that nobody had asked. In version 2 the arguments
come from the code, and the model cannot touch them. Everything else is the first agent: the same search, the same 14
programs, the same limits and the same saved state. It is a local experiment. The live website does not use it.

This folder has no command of its own. The [second study](../../../evals/agent_study_2/README.md) runs it, and the
tests run it with prewritten replies, without a key or a network:

```sh
python -m unittest tests.test_agent_2 tests.test_agent_2_graph
```

**Result:** in the [second study](../../../evals/agent_study_2/README.md) it got 22 of 24 new questions right. Matching words
without a model gets [24 of 24](../../../evals/word_match/README.md) with the same information. Version 1 got 15 and the
fixed order without a model 17. Version 2 called 0 of 16 changed or failing calls the same.

So reading the arguments from the code repaired the agent, but the model adds nothing on these questions and is not used.
The frozen rule was met against the fixed order, and that rival was too weak, because it does not read the data. The
questions are our own, and their data are always the data of a program, which makes the choice easy. The live website uses
no model.

## What is new

| | Version 1 | Version 2 |
| --- | --- | --- |
| arguments of the call | the model writes them | read from the code |
| what the model gives for a comparison | program, every input, number of seeds | program and data |
| seeds | 30 to 60, chosen by the model | always 60 |
| programs that the model sees | all 14 | those that can call the name in the code, or one sentence that there is none |
| what the model reads about the data of a program | one line for each program | also how the rows of each data set are made |
| an answer without a comparison | accepted | goes back once when a program fits |
| an answer against its comparison | only "same" beside a difference is marked | every contradiction goes back once and is then marked |

## Arguments from the code

[call.py](call.py) reads the one scikit-learn call of a code as text. The code never runs. [arguments.py](arguments.py)
fills the inputs of the program. There is no way around it: the comparer of version 1 gets only what this file returns.

Nothing is guessed and nothing is dropped. The comparison is refused with a short reason when

- the program does not take an argument of the code, or not this value,
- a value does not stand in the call: a variable, a function call, a calculation, `*args` or `**settings`,
- the code changes the object after the call, such as `model.n_init = 10`, `set_params` or `partial_fit`,
- the program needs an argument that the code does not give,
- the program always sets something else, such as 4 clusters where the code asks for 15,
- the code gives an argument without its name, or gives more arguments to `fit`,
- the model gives anything besides the data.

A refused comparison counts as a tool call. The model can then choose another program or other data, or answer "cannot
tell". A code with no scikit-learn call, or with more than one, fits no program. The same holds when the code gives the
name again, for example with an import from another package.

Two arguments are special. `random_state=seed`, a single variable, is allowed for a program that runs 60 seeds, because
the program sets it. A fixed number is refused, there and in a line such as `seed = 7`. `sample_weight` holds rows and
no setting, so the code only says whether it is given.

## The check

The check of version 1 stays. New is one question: does the verdict fit the comparisons that the answer names?

| The comparison shows | Verdict that fits |
| --- | --- |
| an error only on 1.8.0 | call fails |
| another difference | result changes |
| equal, or different only by chance | same on the tested input |

When the answer names none, all comparisons of the run count. "Cannot tell" claims nothing, so it never contradicts. The
model gets a contradiction back once, if one of the 4 requests is left. If it stays, the answer is marked as not
supported. **The check never replaces a verdict.** A second try without a usable reply leaves the first answer as it was.

## Limits

4 requests, 6 tool calls, 3 comparisons and 120 seconds for one question, as before. An answer that goes back uses one
of the 4 requests. The last request may only answer, so an answer that goes back then can no longer run a comparison.

## Not known

- The programs use fixed data. Whether the data of a program fit the question is still the choice of the model.
- The check compares a verdict with a comparison. It cannot see that the comparison ran on other data.
- The reader of the code knows direct calls. It does not follow a variable, a loop or a second file.
