# A hosted model on our own cases

*Is plain asking worth as much as the check?* One hosted model, `gemini-3.5-flash-lite` on the free tier, gets the cases
that the other systems were measured on. Every rule on this page was fixed in [freeze.json](freeze.json) and in a commit
before the first counted question. The [results](results.md) are written by a command.

> **Read every number here with this in mind.** One small hosted model, one prompt for each task, one day and our own
> cases. The model may have seen the documentation of scikit-learn in its training. For judging an edit it got no
> documentation, because the question is what plain asking is worth. In the search it could look up our summary of the
> change. The check does not use it.

```text
python -m evals.hosted_study ready                                 is a key in the local settings? yes or no
python -m evals.hosted_study practice --billing-is-off [--part P]  invented examples, before the freeze
python -m evals.hosted_study freeze                                write the rules once, then commit them
python -m evals.hosted_study run [TASK ...] --billing-is-off       go on where the last start stopped
python -m evals.hosted_study status                                the counter
python -m evals.hosted_study score --records FILE                  count the saved answers once, without a network
python -m evals.hosted_study page                                  write the results page
```

In this copy the package has another name, so the hashes of the code in `freeze.json` do not fit here. A run still compares everything else of the frozen form. The saved answers of the model are not here either, so `score` cannot count them again.

## The tasks

| Task | Requests at most | What is asked |
| --- | --- | --- |
| `practice` | 15 | [invented edits](practice.json), notes of the training part and an invented pair, to write the prompts |
| `judge` | 71 | the 51 open cases and the 20 pairs of the [benchmark](../benchmark/README.md), once each |
| `repeat` | 40 | 20 of these cases, drawn with seed 20261226, twice more |
| `notes` | 34 | the [frozen sample](../extraction/local_model_freeze.json) of release notes that the local model read |
| `search` | 91 | the 13 pairs of the [search study](../search_study/README.md) that differ, at most 7 for one pair |
| `reserve` | 19 | a question again, after a request that brought no answer |

Together at most 270. `run` needs the word of the owner that billing is off, and the rules in a commit.

**Judge.** The model sees both codes and both versions, and nothing else. The other systems get the intent of a case too,
but none of them reads it, so it is not sent. The answer is `preserved`, `changed` or `cannot tell` with one sentence.
They count as accept, flag and undecided. An answer that cannot be used counts as not decided. It stays in the row of
the model and is never a right abstention.

**The rule for the product.** The check stays as it is, whatever comes out. The model is a candidate for a later study
only if it accepts no changed call on the 71 cases and decides more of the decidable cases than `catalog-comparison`,
our best check. No choice is made from this result.

**Release notes.** The prompt, the three examples, the reader and the checks are those of the
[local model](../../src/devresolve/local_model/README.md). The differences: the rules of the prompt stand in the field for
system text, the earlier answers have the role `model`, an answer may have 1,024 tokens and not 256, the time limit is
30 seconds and not 60, and writing does not stop at the first whole object. The reader uses that object alone.

**Search.** The loop, the budget of 5 runs and the verifier are those of the search study. The prompt has one sentence
more than for the local model, not to stop while inputs are left, because in practice the model stopped at once.
The model can look up our summary of the change from the catalog, and it sees the verdicts of its earlier tries.
Waiting between two requests does not count as time of the search. A pair that needs more than 7 requests is not
found. Equal pairs are not asked, because the verifier decides and they cannot give a false alarm.

## The requests

- The counter is written to a file before a request is sent, so a crash can lose a request and never adds one. Failures
  and repeats count.
- One request every 6.1 seconds at most, from one process at a time. Every answer is saved at once, and a later start
  asks nothing twice.
- No answer means: no connection, 30 seconds without an answer, an error of the service, or its limit for a minute. Such
  a question is asked at most twice more, from the reserve. After that it has no usable answer. In a search the loop
  asks again itself, inside the 7 requests.
- At the daily limit the program stops and says when to go on.
- Each answer has to name `gemini-3.5-flash-lite`, alone or with the number or date of one fixed version. Another name
  ends the study, and a preview is another name.
- The key goes into one header. It is never printed, saved or put into an address.
- The temperature is 0, thinking stays at `MINIMAL`, the level that this model has by default. **The documentation of
  the service says that this model ignores the temperature**, so the same question can get another answer. The task
  `repeat` measures how often that happens.

The counter and the raw answers stay in `data/generated/hosted_study/`, which Git ignores.

## results.json

`score` writes it once. The numbers of the other systems come from their saved runs. A pair such as `[0, 25]` is a count
and its total.

| Key | Holds |
| --- | --- |
| `frozen_at`, `freeze`, `first_request_at` | times, and the hash of the rules |
| `model` | `model_id`, and `names_in_answers` |
| `requests` | `limit`, `sent`, `all`, and `tasks` with `requests`, `answered`, `failures`, `tokens_in`, `tokens_out`, `tokens_thought`, `seconds_median`, `seconds_total` for each task |
| `judge.sets` | for `open-cases` and `held-back-pairs` one row for each system: `system`, `system_type`, `run_id`, `false_acceptance`, `false_alarm`, `coverage`, `selective_accuracy`, `correct_abstention`, `right`. The model is `hosted-model` |
| `judge.together` | the same pairs over all 71 cases, by system |
| `judge.families` | the same pairs, by set, family and system |
| `judge.rule` | `text`, `changed_accepted`, `decided`, `best_check_decided`, `candidate` |
| `judge.outcomes` | for each case `case`, `data_name`, `family`, `kind`, `label`, `answer`, `outcome` and the decision `best_check` |
| `repeat` | `cases`, `asked`, `other_answer`, `changed`, `run_id` |
| `notes` | `notes`, `pairs`, `families`, and `rows` with `system`, `system_type`, `run_id`, `rebuilt`, `right_of_found`, `records`, `answers` |
| `search` | `pairs`, `verifier_runs`, `states`, and `rows` with `system`, `system_type`, `run_id`, `found`, `families` |
| `runs` | for each run of the model `system`, `data_name` and `cases`, so that `trace --all --tracked-only` counts again |

The runs of the model have the type `hosted_model` and are saved in the
run registry of the private project. `causes_results.json` holds the cause of every wrong answer, sorted
by hand after the score.
