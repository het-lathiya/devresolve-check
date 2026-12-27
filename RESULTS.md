# Results

What was measured, with the limits of each number and the run behind it. The [README](README.md) has the short version, and [the studies](docs/STUDIES.md) tell more about each one.

> **Read every number here with this in mind.** The cases, queries, pairs and rules come from the same project, and nobody outside it has checked them. The cases are development cases. **There is no independent score.** A number describes its own small set and not other code.

## From a number to its run

A run has an id of 16 characters, for example `ab26d0e41d6d85f9`. Search for it in [`evals/published_runs.json`](evals/published_runs.json). The entry gives the time, the command, the data hash, the settings and the totals. The file is saved evidence from the private project and was not edited, so its commands still hold the old package name, and its commits are commits of that project. It holds totals and no single cases. Where the labels are private, `cases` is 0.

| Study | Is its code in this repository? | Can you repeat it here? |
| --- | --- | --- |
| [Judging an edit](#judging-an-edit) | yes, [`evals/benchmark`](evals/benchmark/README.md) | yes, without the rows `checker-with-comparison` and `hosted-model` |
| [Public projects](#public-projects) | yes, [`evals/prevalence`](evals/prevalence/README.md) | no, the names of the projects stay private |
| [Silent changes](#silent-changes-from-release-notes) | the rule and the [training code](evals/change_classifier/README.md) | no, the labels are private |
| [Hosted model](#a-hosted-model) | yes, [`evals/hosted_study`](evals/hosted_study/README.md), and [`evals/extraction`](evals/extraction/README.md) for release notes | only the fixed rules for release notes |
| [Agent](#an-agent-with-documents-and-tools) | yes, [`evals/agent_study`](evals/agent_study/README.md) | only the fixed order without a model |
| [Search for inputs](#search-for-an-input-that-shows-a-difference) | yes, [`evals/search_study`](evals/search_study/README.md) | the methods without a model, with [both versions](docs/CATALOG.md#repeat-the-evidence) |
| [Retrieval](#retrieval) | yes, [`evals/retrieval_study`](evals/retrieval_study/README.md) | yes, with both versions and two public models |

## Judging an edit

*Does the new call do on 1.8.0 what the old call did on 1.3.2?* 51 open cases in 15 families.

| System | Reads | Changed calls accepted | Decidable cases decided | Decisions that were right | Undecidable cases left open | Run |
| --- | --- | --- | --- | --- | --- | --- |
| `checker` | new code | 13/25 | 39/47 | 25/40 | 3/4 | `994949e90ab9890a` |
| `checker-with-comparison` | both | 0/25 | 22/47 | 21/22 | 4/4 | `c2ad8e46f481f46b` |
| `catalog-comparison` | both | 0/25 | 35/47 | 35/35 | 4/4 | `ab26d0e41d6d85f9` |
| `hosted-model` | both | 9/25 | 47/47 | 34/51 | 0/4 | `a9be2941d4989d83` |

`checker` is `devresolve check PATH`. `catalog-comparison` is `devresolve check --before OLD --after NEW`. `checker-with-comparison` uses an older comparison that needs the server code.

20 more pairs were written and frozen before the rules. They were scored once when the rules were finished, and since then they are a regression check:

| System | Reads | Changed calls accepted | Decidable cases decided | Decisions that were right | Undecidable cases left open | Run |
| --- | --- | --- | --- | --- | --- | --- |
| `checker` | new code | 6/8 | 16/17 | 10/18 | 1/3 | `c9ba2967cd60a006` |
| `checker-with-comparison` | both | 0/8 | 3/17 | 3/4 | 2/3 | `fb5e04445e621ee8` |
| `catalog-comparison` | both | 0/8 | 11/17 | 11/11 | 3/3 | `fc725b4ce0544b82` |
| `hosted-model` | both | 3/8 | 17/17 | 10/20 | 0/3 | `a8259fdef93ecaaf` |

This is a repaired score. At the first scoring `catalog-comparison` decided 12 of 17 pairs, and 12 of its 13 decisions were right. No run of that first scoring was published.

Five more sets were written to fool the comparison. Each new set found new gaps, so more gaps are likely. The sets stand in `tests/fixtures/repairs/`, from `hostile.json` to `hostile_fifth.json`, and the tests repeat them:

| Set | Pairs or projects | Unsafe answer at the first run | Unsafe answer now |
| --- | --- | --- | --- |
| First | 30 | 4 | 0 |
| Second | 61 | 41 | 1 |
| Third | 40 | 23 | 0 |
| Fourth, the ones that were kept | 97 | 83 | 1 |
| Fifth | 25 | 1 | 0 |

Two gaps are left. In one pair a number changed in a YAML file. The call is still called preserved, but the report names the file and does not end with success. In one project the check of a single copy does not list every `KMeans` call.

**Limits.** 0 wrong accepts in 25 cases does not mean that the true rate is 0: by family, the 95% limit is 0.285. The undecided cases had been sorted by reason before the rules were written. The labels of 6 of the 20 pairs cite a saved run, for 4 of them `catalog-comparison` names the same run in its answer, and 2 pairs repeat the edit of an open case. The five sets show repairs and give no estimate for new code. [Method](evals/benchmark/README.md), [every missed case of the systems of this project on the open cases](evals/benchmark/results.md).

## Public projects

*How many public projects contain a call that a listed change affects?* 200 projects were drawn from 364 on GitHub with Python as their main language, a scikit-learn topic, at least 5 stars and a push in the last 24 months. Each was read as text at one commit and never run. 190 of them import scikit-learn.

| Projects with at least one such call | Of all drawn projects | 95% interval | Of those that import scikit-learn | 95% interval | Calls | Of these in tests, examples or documentation |
| --- | --- | --- | --- | --- | --- | --- |
| Meets the condition of any listed change | 65/200 (32.5%) | 26.4 to 39.3% | 65/190 (34.2%) | 27.8 to 41.2% | 538 | 369 |
| Meets the condition of a change that saved runs confirmed | 45/200 (22.5%) | 17.3 to 28.8% | 45/190 (23.7%) | 18.2 to 30.2% | 316 | 244 |
| Of these, silent: another result without an error or a warning | 39/200 (19.5%) | 14.6 to 25.5% | 39/190 (20.5%) | 15.4 to 26.8% | 285 | 239 |
| Of these, the old call fails on 1.8.0. Only tested failures count | 11/200 (5.5%) | 3.1 to 9.6% | 11/190 (5.8%) | 3.3 to 10.1% | 28 | 5 |
| Meets a change that only the documentation supports | 43/200 (21.5%) | 16.4 to 27.7% | 43/190 (22.6%) | 17.3 to 29.1% | 227 | 125 |

**Limits.** A match means that the result *can* change, not that it did. Projects with a topic and stars are not typical code. In 16 of the 39 projects with a tested silent change the call is only in tests, examples or documentation. 40 findings were read inside the project: 35 were right, 5 wrong. The two faults behind the wrong ones were repaired later for most forms, and the numbers still contain them. No project is named. The study has no run id, because it is a count and no scored run. [Rules and method](evals/prevalence/README.md), [totals](evals/prevalence/results.json).

## Silent changes from release notes

*Can a program tell from the text of a release note that a change is silent?* Silent means that old code still runs without a new error or warning and gives another result. **Not well enough.** A person labelled 200 notes. 121 were used for training, 33 for validation and 34 for the test. Unsure notes were left out. The test part was scored once.

| System | Silent notes found | False alarms | Right answers | Macro-F1, mean of five seeds | Run |
| --- | --- | --- | --- | --- | --- |
| Tuned word counts, **the frozen choice** | 4 of 11 | 2 of 23 | 25 of 34 | 0.628 | `4e494c81004b3c7d` |
| Fine-tuned encoder, not chosen | 8 of 11 | 4 of 23 | 27 of 34 | 0.762 | `35759fb7dff7aa36` |
| Encoder that stays as it is, one new layer | 7 of 11 | 3 of 23 | 27 of 34 | 0.720 | `ef7080161091dee7` |
| Fixed keyword rules, `keyword-rules` | 1 of 11 | 0 of 23 | 24 of 34 | 0.494 | `64475a2d8e7a76f1` |
| Length of the note only, a control | 7 of 11 | 5 of 23 | 25 of 34 | 0.704 | `877ec559ed43fa19` |
| Always the largest class | 0 of 11 | 0 of 23 | 23 of 34 | 0.404 | `81e9c75c5d3ad3d8` |
| Labels in random order, a control | 0 of 11 | 0 of 23 | 23 of 34 | 0.394 | `418d0afa8075133e` |

The floor was fixed before training: at least 60% of the silent notes. The choice found 36%, so it is missed. The length of a note alone did better than the word counts, so these have not shown that they understand a note. The encoder did better on the test, but it had been worse on the validation notes, 0.678 against 0.749. The rule chooses on validation only, and a test score never chooses.

**Limits.** With 11 silent test notes the order can be chance. One person labelled all notes, there is no second set of labels and no agreement score. That person also read the test notes, without their tags. The labels come from the text of a note and not from running code. They are private, so nobody can count these numbers again without them. No model is part of the check. [All systems, the validation scores and the rule](evals/change_classifier/effects-results.md), [training code](evals/change_classifier/README.md). [Model card](docs/MODEL_CARD.md).

## A hosted model

*Is it enough to show a model the old and the new code and to ask?* `gemini-3.5-flash-lite` got both texts and the two version numbers, and no documentation. Its rows stand in [Judging an edit](#judging-an-edit). Both sets together, 71 cases:

| System | Changed calls accepted | Decidable cases decided | Decisions that were right | False alarms | Undecidable cases left open |
| --- | --- | --- | --- | --- | --- |
| `catalog-comparison` | 0/33 | 46/64 | 46/46 | 0/31 | 7/7 |
| `hosted-model` | 12/33 | 64/64 | 44/71 | 8/31 | 0/7 |

It decides more than the check and is wrong more often. It never answered that it cannot tell. The same model and two other systems also read 34 release notes, which hold 74 known differences:

| System | Differences rebuilt completely | Right, of the records that can be compared | Run |
| --- | --- | --- | --- |
| Fixed rules | 32/74 | 32/34 | `d2d31334334f4a54` |
| Small local model | 10/74 | 10/23 | `e7ceb0baade0db94` |
| Hosted model | 39/74 | 39/49 | `eb7ba4eb6533da82` |

**Limits.** It is one small hosted model, with one prompt for each task, on one day and on our own cases. It may have seen the documentation of scikit-learn in its training. Another model or another prompt can answer in another way. [How it was asked](evals/hosted_study/README.md), [its wrong answers](evals/hosted_study/results.md#wrong-answers-of-the-model), [the release notes](evals/extraction/results.md).

## An agent with documents and tools

*Does a model answer better when it may search the documentation and run both versions?* 24 questions show the code of one call and ask what happens to it from 1.3.2 to 1.8.0. The model is `gemini-3.5-flash-lite`. It names a reviewed test program and input values, and no code of it runs. Questions, prompts and the goal were fixed before the first counted request.

| System | Right answers | Changed or failing calls called the same | Cannot tell, although an answer exists | Run |
| --- | --- | --- | --- | --- |
| Model alone | 13/24 | 4/16 | 2/21 | `51552721eada2b8b` |
| Model with 5 passages of each version | 11/24 | 2/16 | 10/21 | `41ea6b49ade0fc8e` |
| Agent | 15/24 | 3/16 | 1/21 | `df21e33606ae11f6` |
| The same tools in a fixed order, no model | 18/24 | 3/16 | 2/21 | `7b72c559886e74b7` |

**The agent missed its goal** of at least 18 right answers and at most 1 changed or failing call named the same. In all 3 of these errors it gave the program a value that the code does not have, and in 2 of them this hid a new default. One answer in our own list was wrong. The score stays as it was fixed. With that answer repaired the agent has 16 right answers and the fixed order 19.

**A second version met its goal on 24 other questions. A method without a model did better.** The code of the question fills in every argument, and the model reads one line about each data set. It got 22/24 right, matching words without a model 24/24, and it called 0/16 changed or failing calls the same. The first version got 15/24 with 9/16 on these questions, the fixed order 17/24 with 5/16. Do not compare this with the table, because the questions differ. So reading the arguments from the code repaired the agent, from 15 to 22. But a simple method with the same information and no model gets 24, so the model adds nothing on these questions and is not used. The frozen rule was met against the fixed order. That rival was too weak, because it does not read what a question says about its data, and all 6 questions that the second version got right and the fixed order did not depend on choosing the data. The word matching was added after the score, by a review that had seen the questions, so it is a check of this claim and no new benchmark. A question always describes the data of one of our programs, which makes matching easy. With the data of a user neither way is tested. The totals of both are not in `published_runs.json`. [Rules](evals/agent_study_2/README.md), [every question](evals/agent_study_2/results.md), [word matching](evals/word_match/README.md).

The 71 cases above were also asked again with passages of the documentation. The model then accepted 11/33 changed calls, before 12/33, and gave 2/31 false alarms, before 8/31.

**Limits.** One small model, one prompt, our own questions about one library. The right answers come from runs of the same programs that the agent can call. [Rules](evals/agent_study/README.md), [every question and every wrong answer](evals/agent_study/results.md).

## Search for an input that shows a difference

*Given two calls, which method finds an input where they differ?* 13 pairs that differ and 13 that should be equal. A cell gives the pairs that were found.

| Method | 5 runs | 20 runs | 50 runs | False alarms, 50 runs |
| --- | --- | --- | --- | --- |
| Fixed inputs | 8/13 | 12/13 | 12/13 | 0/13 |
| Fixed tool order | 10/13 | 11/13 | 12/13 | 0/13 |
| Random inputs, 10 seeds | 85/130 | 105/130 | 112/130 | 0/130 |
| Property-based, 10 seeds | 81/130 | 109/130 | 119/130 | 0/130 |
| Small local model with feedback | 2/13 | not measured | not measured | 0/13 with 5 runs |
| The same model, one answer | 0/13 | not measured | not measured | 0/13 with 5 runs |
| Hosted model with feedback | 7/13 | not measured | not measured | not measured |

| Method | Run with 5 | Run with 20 | Run with 50 |
| --- | --- | --- | --- |
| Fixed inputs | `ea6ae9609153737d` | `640d2b9c7eedd530` | `c2e3065a45b565e8` |
| Fixed tool order | `b476768876efda54` | `e6c8622af63ce09e` | `0bfae39046ee1138` |
| Random inputs | `c1d9b43c85673ba3` | `d4672c43565dcb32` | `9e0d33b3a6c922f1` |
| Property-based | `db3894d90bf4724c` | `85ab39b1991f04ad` | `bcb482be35b33ed2` |
| Small local model with feedback | `ccdf50f06dfd1e37` | not measured | not measured |
| The same model, one answer | `d468dd1f07b6904d` | not measured | not measured |
| Hosted model with feedback | `46bbde323dca0b0b` | not measured | not measured |

**Limits.** 85/130 means 13 pairs with 10 seeds each, not 130 different pairs. No method is clearly best at 50 runs. The local model is Qwen2.5-0.5B-Instruct, a very small one, and says nothing about larger ones. [Method](evals/search_study/README.md), [every pair](evals/search_study/results.md).

## Retrieval

*Which search finds the documented parameter for the exact version, when both versions say nearly the same?* 110 queries, split by family into 54 for development and 56 for one check. The count is the queries with every needed passage in the first five.

| System | Development | Check, scored once | Wrong-version passages, check | Without the version filter, check | Runs: development, check, check without the filter |
| --- | --- | --- | --- | --- | --- |
| BM25 | 44/54 | 44/56 | 0/280 | 125/280 | `9ad06eb7ef60bbcc`, `519843a5b80ff745`, `8036af6e64020fbe` |
| Dense vectors | 44/54 | 49/56 | 0/280 | 120/280 | `9ad40312a2fd2f48`, `91930df2efad3fdf`, `b58bee7228bfd2fe` |
| Rank fusion | 45/54 | 52/56 | 0/280 | 129/280 | `8b82a0134340cabe`, `d893afc21fc4f30d`, `879c29401bd45d64` |
| Fusion and reranker | 48/54 | 51/56 | 0/280 | 125/280 | `d0fd3da9886f5aa1`, `9530155b6c868ef8`, `1a79ff1c1c12161c` |

**Limits.** No clear winner. With the filter a wrong-version passage cannot appear, because it is removed before the ranking, so 0 is no achievement of a system. The queries were written after the passages had been read. The check in this repository uses none of these systems. It looks a call up in a list. [Method](evals/retrieval_study/README.md), [every query](evals/retrieval_study/results.md).
