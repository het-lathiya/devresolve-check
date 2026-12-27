# Word matching, a simple rival without a model

*Does the model in version 2 of the agent add anything?* In the [second study](../agent_study_2/README.md) version 2 got
22 of 24 questions right and the fixed order without a model 17. But the fixed order never reads what a question says about
its data, and version 2 does. So that rival was too weak. This one gets the same information as version 2 and has no
model, and it gets 24 of 24.

> **This is a check of our own claim and no new benchmark.** The rival was added after the score, by a review that had seen
> the questions. The questions always describe a data set of one of our programs, which makes matching easy. With the data
> of a user neither way is tested.

## What came out

| | Right answers | Changed or failing calls called the same |
| --- | --- | --- |
| The 24 questions of the second study | 24/24 | 0/16 |
| The 24 questions of the first study | 23/24 | 0/16 |

**The model adds nothing on these questions, and it is not used.** What repaired the agent is that the code fills in the
arguments. The choice of the program and its data, which is all that is left for the model, is made as well by counting
words.

The one miss is `q07` of the first study. The rival says that the call fails, and our own list says "same". The list is
wrong there, as the [results of that study](../agent_study/results.md) say. It is frozen, so the miss is counted.

Version 2 was developed on the questions of the first study, so it has no score there to compare with.

## The rule

1. The parser of version 2 reads the call, and the code fills in the arguments, exactly as for the agent.
2. The candidates are every program that can call the name, with each of its data sets. The text of a candidate is the line
   that version 2 reads about the data set. A program without a choice of data has its description and its line about its
   own rows.
3. A text becomes a set of words in lower case: `[a-z_]+|\d+(?:\.\d+)?`. The score is the number of shared words divided by
   the number of all words of both, against what the question says about its data.
4. The candidates are tried from the highest score down, in the given order when equal. One that the parser refuses is
   skipped. The first that runs gives the verdict. Without a candidate the answer is "cannot tell".

The rule was fixed before this run and not tuned.

## Run it

```text
python -m evals.word_match count    # count the saved answers of results.json, needs nothing else
python -m evals.word_match run      # answer the questions, needs the two environments of the verifier
```

It sends no request. `run` refuses to replace saved answers, so delete `results.json` first to repeat it. The finished
comparisons stay in `data/generated/word_match/`, which Git ignores.
