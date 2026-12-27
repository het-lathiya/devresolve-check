# Search study: find an input on which two calls differ

Given an old call for scikit-learn 1.3.2 and a new call for 1.8.0, a method proposes inputs. The verifier runs both
calls on each input and decides. The search ends at the first difference, or it reports that none was found in N
tries. **"None found" is a statement about the tried inputs, never a proof that two calls are equal.**

```text
python -m evals.search_study run --method fixed-inputs --records FILE
python -m evals.search_study run --method random-inputs --records FILE
python -m evals.search_study run --method fixed-tool-order --records FILE
python -m evals.search_study run --method property-based --records FILE
python -m evals.search_study machinery --records FILE
python -m evals.search_study results FILE...
```

The study needs the two environments of the verifier. The property-based method also needs an environment of its own,
`.local/envs/search`, made from [requirements.txt](requirements.txt), and is started with the Python of that
environment. `results` reads the record files and writes `results.json` and [results.md](results.md). A test checks
that the page matches the summary.

In this copy the package has another name, so the hashes of the code in `freeze.json` do not fit here. A run still compares everything else of the frozen form. The answers of the local model are not here.

## Inputs

Every method uses one typed schema, `src/devresolve/search/schema.py`: number of rows, columns, target outputs and
classes, noise, value range, distribution, dtype, data seed, and the values of declared parameters. An input holds
values only. It has no field for code, a path, an import or a comparison rule. The parent process checks it, and the
worker checks it again before it builds the table. The calls themselves are prewritten in `calls.py`.

One **verifier run** is one comparison of both sides on one input. Estimators that use `random_state` receive the
same fixed value on both sides, as a part of the input. Their results are then deterministic, so one run settles one
input. The rule is always `deterministic`, with the tolerance of the catalog's own comparisons. This is stricter
than the catalog's rule over many seeds: a call whose results only vary within the seed variation can still differ
for one `random_state`.

A new warning beside equal results counts as equal. A crash, a time-out or a failure outside the call is undecided.
It uses up a run and is never counted as "none found" when nothing else was decided.

## Pairs

`pairs.json` holds 13 pairs that differ on some allowed input and 13 that should be equal, from ten families of
verified catalog entries. Each label names the condition that matters and the saved runs behind it.

- A **differing** pair has a witness, an allowed input on which the verifier found the difference before the freeze.
  Witnesses were looked for near the stated condition: 11 pairs needed at most 2 tries, one needed 5 and
  `sgd-regressor-tol-omitted` needed 15. No method was used for that, and no method sees a witness.
- An **equal** pair rests on the saved runs and on the bounds of its schema. It was not searched before the freeze.
  For the squared error pairs float32 is left out, because the source code of both versions shows that the result
  type changes.

Some differing pairs show their difference on almost every input, others need a rare condition. The mix was chosen on
purpose, so the shares depend on it.

## Methods

A method sees the two calls, the schema and one look-up of the pair's catalog entry. It does not see the name of the
pair, its label, its condition or its witness.

| Method | What it does |
|---|---|
| `fixed-inputs` | The middle, the lowest and the highest values, then a list that spreads evenly over all fields. |
| `random-inputs` | Every field on its own with equal chance for all values. Seeds 0 to 9. |
| `property-based` | Hypothesis 6.130.13 with the property "both calls agree". Seeds 0 to 9. |
| `fixed-tool-order` | Looks up the evidence, sweeps the parameters that it names, sweeps every other field from the middle input, then uses random inputs with seed 0. |

Only `fixed-tool-order` uses the look-up, although all methods may. A seed starts the same random stream for every
pair, so the pairs of one seed are not fully independent.

The property-based search has no shrinking, because it ends at the first difference. The tool repeats a failing input
once to confirm it, and the study answers from memory then, so this is not a verifier run. Its example count equals
the budget, and no example database is kept.

Budgets are 5, 20 and 50 verifier runs, with a limit of 120 seconds for one search. Each budget is a search of its
own. Pairs, schema, budgets, seeds, fixed lists and code were frozen in `freeze.json` before the first study run. A
run refuses to start after a change.

## Measures

- **Found**: searches on differing pairs that ended with a difference.
- **False alarm**: searches on equal pairs that ended with a claimed difference. Only the verifier can claim one. So a
  false alarm means that the label is wrong for the allowed inputs, or that the tolerance is too narrow. A method
  cannot cause one by a wrong opinion.

A difference on an equal pair is reported as a finding. The label is not changed afterwards.

## Reading the results

- No equal pair gave a difference in any search, so there was no false alarm to explain. This supports the 13 labels
  on the tried inputs only.
- With 50 runs all four methods find most differing pairs, 0.86 to 0.92 of the searches. These pairs do not show a
  clear winner.
- Three pairs separate the methods. `sgd-average-number` needs one exact number, which the methods that try the ends
  of a range find at once and random inputs often miss. `msle-root-from-minus-five` needs values in a narrow band, and
  both fixed lists miss it with every budget. `sgd-regressor-tol-omitted` is rare: with 50 runs one of ten random
  searches finds it, and five of ten property-based ones.
- Both fixed lists find `sgd-regressor-tol-omitted`, but by luck: a method without a seed has one try at luck for each
  pair, and here the data seed and `random_state` of its list happened to fit.
- With 5 runs the property-based search is not better than random inputs. It starts with the simplest inputs, which
  often hide a difference.

**A condition that was wrong.** The frozen condition of `sgd-regressor-tol-omitted` says that the target is almost an
exact line. A check after the runs repeated the searches of the other three methods with 50 runs. It looked at all
three inputs that they found, and all have clear noise, 0.42 to 0.98. In each of them 1.8.0 stops one epoch earlier.
Its stopping rule adds the penalty to the loss, so the comparison with `tol` can turn at another epoch on any data.
The label "differs" holds. The text of the condition is kept as it was frozen.

## Agent loop

`src/devresolve/search/agent.py` lets a provider choose each step: look up the evidence once, run inputs, ask one
question, or stop. The loop owns the pair, the tools and the budgets.

- One step has at most two provider attempts, retries included. A refusal is not tried again.
- Runs, tokens and time are hard limits. A proposal with more inputs than runs left is refused as a whole.
- Tokens are counted as four characters each, rounded up, for the text sent and the text received.
- The question is recorded. Without an answer the loop continues, and a second question is refused.
- Evidence, answers and errors are passed on as data. They cannot change a tool, a budget or the pair.
- A failure ends as `invalid_output`, `unknown_tool`, `refused`, `timeout`, `over_budget` or `provider_error`, with
  the system type `provider_failure`. An allowed fallback to the fixed tool order has the type `fallback`, and an
  undeclared pair the type `unsupported`. None of them counts as "none found" for the provider.

`machinery` runs this loop with **prewritten replies on toy pairs only**. That tests the loop and says nothing about a
model. The section below is about a small local model in the same loop. A hosted model was not used, so its row in the
results says "not measured". It was measured later, with 5 runs, in the
[study of a hosted model](../hosted_study/README.md).

The four methods without a model were run a second time about 11 hours after the freeze, because the reports of the
verifier had changed. The frozen files and the frozen catalog were the same, and every published number was equal to the
number of the first run. The published runs are those of the second time.

## A small local model

```text
python -m evals.search_study.local_model freeze
python -m evals.search_study.local_model run --minutes 5        with the Python of .local/envs/retrieval, several times
python -m evals.search_study.local_model score --records FILE   once
python -m evals.search_study page
```

[The model](../../src/devresolve/local_model/README.md) takes the place of the provider in this loop. It names only the
settings that it wants to change, and code fills in the others with their middle value. The loop checks the whole input,
and the verifier alone says whether results differ.

- `search-local-model` sees the verdict of every try and may look up the evidence once.
- `search-local-model-one-answer` gets the evidence and gives one answer without any feedback. This shows what the
  feedback is worth.
- The prompt was written on three toy pairs, never on a study pair. Its example is about an invented engine with settings
  that no pair has. An earlier example used real settings, and the model copied them word for word.
- Pairs, limits and measures are those of the study. The budget is 5 runs. Larger ones were left out before any result was
  seen, because one answer takes seconds on this computer.
- A search that ends with an unusable answer counts as not found and stays in the row of the model.

What the scored run says, beside [the results](results.md):

- **The model loses clearly.** With feedback it finds 2 of 13 differing pairs with 5 runs. In the same study the fixed
  input list finds 8 of 13 and the fixed tool order 10 of 13. It stays an experiment, and nothing uses it.
- **Most searches never tested anything.** Only 10 of 26 reached the verifier once or more. In the others the model named
  settings that do not exist or gave up. Half of the 32 tries repeated an earlier input of the same search.
- **No false alarm.** This is the work of the verifier, which alone says whether results differ. It is no merit of the
  model.
- **The rival does not show what feedback is worth.** All 26 single answers were unusable, 18 of them because the last
  closing bracket was missing and 3 because they reached the limit of 200 words and parts of words. The rival failed at
  the form, so the two rows say nothing about the quality of its inputs. The reader was not made milder after the freeze.
- All searches took 15 minutes of computing.

## One search for the website

`python -m evals.search_study trace --pair NAME` runs one real search of the fixed tool order with 20 runs and writes
`example_trace.json`. The notes in it are made from the inputs, and the verdicts come from the verifier.

## Limits

- The pairs, the conditions and the methods come from the same project, and nobody outside it has checked them.
- 26 pairs in ten families are few. A share of 13 pairs moves by 0.08 with each pair.
- Tables are small, with at most 80 rows and 80 columns, and one kind of generator makes them.
- Both sides run on one machine with one thread.
