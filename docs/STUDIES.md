# Offline studies

Most of these measurements need no network. Three do: the [count in public code](#how-often-the-changes-appear-in-public-code) reads projects from GitHub, and a hosted model is asked over the network, [alone](#can-a-hosted-model-judge-an-edit) and [as an agent](#ask-a-model-with-documents-and-tools).

> **Read every number here with this in mind.** The cases, queries, pairs and rules come from the same project, and nobody outside it has checked them. The cases are development cases. **There is no independent score.** A number describes its own small set and not other code. One small hosted model was measured, with one prompt for each task and on two days.

Each result page is written by a command and names its data hash. [Trace a number](#trace-a-number) shows how to find the run behind it.

## Judge an upgrade edit

*Does the new call do on 1.8.0 what the old call did on 1.3.2?* 51 open cases in 15 families, and 20 pairs that were written before the rules. The pairs were scored for the first time when the rules were finished. Since then they are a regression check.

| Open cases | Reads | Changed calls accepted | Decidable cases decided | Decisions that were right | Undecidable cases left open |
| --- | --- | --- | --- | --- | --- |
| `checker` | new code | 13/25 | 39/47 | 25/40 | 3/4 |
| `checker-with-comparison` | both | 0/25 | 22/47 | 21/22 | 4/4 |
| `catalog-comparison` | both | 0/25 | 35/47 | 35/35 | 4/4 |
| `hosted-model` | both | 9/25 | 47/47 | 34/51 | 0/4 |

| 20 pairs | Reads | Changed calls accepted | Decidable cases decided | Decisions that were right | Undecidable cases left open |
| --- | --- | --- | --- | --- | --- |
| `checker` | new code | 6/8 | 16/17 | 10/18 | 1/3 |
| `checker-with-comparison` | both | 0/8 | 3/17 | 3/4 | 2/3 |
| `catalog-comparison` | both | 0/8 | 11/17 | 11/11 | 3/3 |
| `hosted-model` | both | 3/8 | 17/17 | 10/20 | 0/3 |

At the first scoring `catalog-comparison` decided 12/17 pairs, 12/13 of them right. A later review found edits outside these cases that it wrongly called preserved: moved lines, and settings that no saved run had. The rules became stricter, and one pair that was accepted correctly is now undecided. No case here had shown the defect.

It also reported a documented change of `BaggingClassifier` in `row-sampling-01`, although the text does not settle whether the call is affected. A general rule now leaves such calls open: a change that depends on data or on later calls is undecided when the code does not show them. The rule was written after the case was known, so 3/3 is a repair and not new evidence. A set of 30 pairs was written to fool the comparison. On the first run it called 4 of them preserved although a setting was changed outside the call. All 30 now get a safe answer. A second set has 61 more pairs, and in each of them the behaviour really differs. The first run called a call in 41 of them preserved, for example because the global random seed, a number in another file or the order of two arguments had changed. 60 of the 61 are now undecided. In the last one a number changed in a YAML file, which the comparison does not read. A third set of 40 pairs aims at other places, such as imports, version checks, shared random numbers and code that jumps. The first run gave 23 of them an answer that was not safe. Now all 40 get a safe answer. A fourth set had 113 projects, and 91 got an answer that was not safe at the first run. 97 of them are kept in this test, 83 of them unsafe at first. One is left: the check of one copy does not list every `KMeans`. After these repairs came a fifth set of 25 more pairs, and 1 was unsafe at the first run. That small number is no independent test. All five sets come from inside the project, and nobody outside it has checked them. They and their first results stay in the tests. They show repairs, so they are no estimate for new code. Each new set found new gaps, so more gaps are likely.

Another check draws calls at random instead of writing them. It drew 23,000 new pairs and ran every call that was named preserved, or that had nothing listed, on both versions with eight data sets. Of 6,896 results for preserved pairs, 250 had other group numbers and none had other groups. Of 14,400 results with nothing listed, 517 had other group numbers, 16 were refused by both versions with another name of the error, and none differed in another way. The data sets and the calls come from this project too. `tests/test_repairs_differential.py` draws the same pairs again and prints these numbers when `DEVRESOLVE_DIFFERENTIAL_TEST=1` is set and both comparison environments are installed.

The undecided open cases had been sorted by reason before the new rules were written, so the open cases say little about new code. The pairs are not independent either: the labels of 6 of them cite a saved run, for 4 of these the check names the same run in its answer, and 2 pairs repeat the edit of an open case on a related class. 0 wrong accepts in 8 or 25 cases does not mean that the true rate is 0: by family, the 95% limit for the open cases is 0.285. A case stays undecided when only the documentation supports it. [Method](../evals/benchmark/README.md), [results](../evals/benchmark/results.md).

## Find the right passage for the exact version

*Which search finds the documented parameter when both versions say nearly the same?* Of 3,624 parameters that both versions document, 86.3% have identical text, 5.4% nearly identical and 8.3% different. 110 authored queries, split by family.

| System | Queries with every needed passage in the first five: development | Check, scored once | Wrong-version passages, check | Without the filter, check |
| --- | --- | --- | --- | --- |
| BM25 | 44/54 | 44/56 | 0/280 | 125/280 |
| Dense vectors | 44/54 | 49/56 | 0/280 | 120/280 |
| Rank fusion | 45/54 | 52/56 | 0/280 | 129/280 |
| Fusion and reranker | 48/54 | 51/56 | 0/280 | 125/280 |

**No clear winner.** The rule that was fixed in advance gives dense vectors when it is read word for word, but BM25 and dense vectors found the same number of development queries. In a tie the simpler system should stay. The [results](../evals/retrieval_study/results.md#the-choice) show the calculation. With the filter, no wrong-version passage can appear, because it removes them before the ranking. Its measured gain on the check half is in complete queries: BM25 39 to 44, dense vectors 44 to 49, fusion 48 to 52 and the reranker 45 to 51, of 56. **The product keeps its present search.** Notes of the releases 1.6 to 1.8 are not in the passages. [Method](../evals/retrieval_study/README.md), [results](../evals/retrieval_study/results.md).

## Search for an input that shows a difference

*Given two calls, which method finds an input where they differ?* 13 pairs that differ and 13 that should be equal, in 10 families. Only the verifier decides.

| Method | 5 runs | 20 runs | 50 runs | False alarms, 50 runs |
| --- | --- | --- | --- | --- |
| Fixed inputs | 8/13 | 12/13 | 12/13 | 0/13 |
| Fixed tool order | 10/13 | 11/13 | 12/13 | 0/13 |
| Random inputs, 10 seeds | 85/130 | 105/130 | 112/130 | 0/130 |
| Property-based, 10 seeds | 81/130 | 109/130 | 119/130 | 0/130 |
| Small local model with feedback | 2/13 | not measured | not measured | 0/13 with 5 runs |
| The same model, one answer | 0/13 | not measured | not measured | 0/13 with 5 runs |
| Hosted model with feedback | 7/13 | not measured | not measured | not measured, only the 13 pairs that differ |

85/130 means 13 pairs with 10 seeds each, not 130 different pairs. No method is clearly best at 50 runs. The agent loop was first tested with a scripted provider. That tests budgets, refusals and failures, and says nothing about a model.

**A small language model did worse than every other method.** Qwen2.5-0.5B-Instruct (Apache-2.0) chose the inputs on this computer without a network. With feedback it reached the verifier in 10 of 26 searches, and 16 of its 32 tries repeated an earlier input. Asked once, all 26 answers were unusable, most of them because the last bracket was missing. So the two rows do not show what feedback is worth. They describe one very small model, and not larger ones. [Method](../evals/search_study/README.md), [results](../evals/search_study/results.md).

The hosted model had the same loop, the same 5 runs and at most 7 requests for one pair. Its prompt has one sentence more than that of the local model. In this search it could look up our summary of the change. The longest search needed 6 requests, so no pair reached that limit. Of the 6 pairs that it did not find, it stopped before the first try in 2 and with tries left in 3. In 1 it used all 5. [More about this model](#can-a-hosted-model-judge-an-edit).

## Can a hosted model judge an edit

*Is it enough to show a model the old and the new code and to ask?* `gemini-3.5-flash-lite` got both texts and the two version numbers, which is all that the other systems read of a case. Our check also has its list of changes. The model answered preserved, changed or cannot tell, with one sentence. **For judging an edit it got no documentation**, because the question is what plain asking is worth. In the search it could look up our summary of the change.

Its rows stand beside the other systems in [Judge an upgrade edit](#judge-an-upgrade-edit). **It decides more than our check and is wrong more often.** Over all 71 cases it decided 64 of 64 cases that can be decided, and our best check, `catalog-comparison`, 46. But 44 of 71 decisions were right (95% interval 50 to 72%), against 46 of 46 of that check. It accepted 12 of 33 changed calls as unchanged (22 to 53%) and reported a change in 8 of 31 unchanged ones (14 to 43%). The check did neither. Cases of one family are not independent, so the true ranges are wider. It never answered that it cannot tell, so it left 0 of 7 undecidable cases open. An answer that cannot be used counts as not decided, and there were 0 in 71 cases. It took 213 of at most 270 requests, 15 of them for practice, and 16 brought no answer, because of an error of the service. Those questions were asked again.

- **The same question again.** 20 cases, drawn before the start, were asked twice more. The temperature was 0, but the documentation of the service says that this model ignores it. The answer changed in 2 of 20.
- **Why it was wrong.** The 27 wrong answers were sorted by reading them inside the project. In 5 it decided although the code leaves a needed value open. In 6 it did not notice what changed in the library. In 5 it took a new name of a parameter for another behaviour. In 7 it compared with a wrong old value. In 2 it missed a part of the edit, and in 2 it named a change that did not happen. A second reading moved three of them. In four of the cases with an open value (`squared-error-10`, `kmeans-n-init-07`, `dynamic-lookup-01` and `row-sampling-01`) the model only says that the code is the same or stays compatible, so they could also stand with the group that does not notice a change. [All of them, and one example for and one against the model](../evals/hosted_study/results.md#wrong-answers-of-the-model).
- **Release notes.** On the 34 notes and 74 pairs of the [section below](#release-notes) it rebuilt 39 of 74, more than the rules with 32 and the local model with 10. Of its comparable records 39 of 49 were right, against 32 of 34 for the rules. Without the one large note it is 19 of 54 against 12 of 54.
- **Search.** It found 7 of 13 pairs, more than the local model with 2, and fewer than the fixed inputs with 8 and the fixed tool order with 10. See the [table above](#search-for-an-input-that-shows-a-difference).

**What this does not show.** It is one small hosted model, with one prompt for each task, on one day and on our own cases. Other models and other prompts can give other answers. The model may have seen the documentation of scikit-learn in its training, and this study cannot tell. The rule was fixed before the first counted request: the check stays as it is, whatever comes out. The model would be a candidate for a later study only if it accepted no changed call in the 71 cases and decided more of them than the best check. It is no candidate, because it accepted changed calls. [Method](../evals/hosted_study/README.md), [results](../evals/hosted_study/results.md).

## Ask a model with documents and tools

*Does a model answer better when it may search the documentation and run both versions?* 24 questions show the code of one call and ask what happens to it from 1.3.2 to 1.8.0. 21 were drawn by a fixed seed from the changes with saved runs, and 3 have no answer that these tools can find. An [agent](../src/devresolve/agent/README.md) built with LangGraph may search the documentation of one exact version and name a reviewed test program with input values. No code of a model runs. Questions, answers, prompts and the goal were in a commit before the first counted request.

| 24 questions | Right answers | Changed or failing calls called the same | Cannot tell, although an answer exists | Answers with accepted evidence |
| --- | --- | --- | --- | --- |
| Gemini alone | 13/24 | 4/16 | 2/21 | not counted |
| Gemini with 5 passages of each version | 11/24 | 2/16 | 10/21 | 23/24 |
| The agent | 15/24 | 3/16 | 1/21 | 14/24 |
| The same tools in a fixed order, no model | 18/24 | 3/16 | 2/21 | not counted |

**The agent missed its goal, and the fixed order was better.** The goal was at least 18 right answers, at most 1 changed or failing call named the same, and at least as many right answers as the fixed order. The model is `gemini-3.5-flash-lite`. With 24 questions the 95% intervals overlap: 43 to 79% for the agent and 55 to 88% for the fixed order.

- **Why it was wrong.** Of its 9 wrong answers 5 came from the inputs, 2 from the choice of the program and 1 from the form of the answer. The last one is a mistake of ours, see the next point. In all 3 cases in which it called a change the same, it gave the program a value that the code does not have, such as `dual=True`. In 2 of them this hid a new default. In the third the program also had other data than the question, and there no difference beyond chance shows.
- **One right answer in our list was wrong.** For `q07` the list says "same", but the call fails on 1.8.0. The code that drew the questions compared `0` with `False`, which Python calls equal. The rules were fixed, so the score stays. With this answer repaired the agent has 16 and the fixed order 19 right answers. The goal is missed all the same.
- **Quotes.** Only 5 of its 14 quotes were accepted. In the other 9 it wrote the text of the passage, twice slightly changed, in the place of its id.
- **Documents for judging an edit.** The 71 cases [above](#can-a-hosted-model-judge-an-edit) were asked again with passages. The model then accepted 11 of 33 changed calls, before 12, and reported a change in 2 of 31 unchanged ones, before 8. 51 of 70 decisions were right, before 44 of 71. So documents took away false alarms and hardly any wrong accept. Our check accepted 0 of 33.
- **Requests.** It took 215 of at most 250 requests, 15 of them for practice. 6 brought no answer because of an error of the service and were asked again.

**What this does not show.** It is one small model with one prompt for each system, on one day, and 24 questions of our own about one library. At most 3 come from one family. The right answers come from runs of the same programs that the agent can call, so finding the right program repeats the experiment. Another model, or a prompt that forbids values which are not in the code, can do better. The website and the check use no model, whatever had come out. [Method](../evals/agent_study/README.md), [results](../evals/agent_study/results.md).

**A second version met its goal on 24 other questions. A method without a model did better.** In [version 2](../src/devresolve/agent_2/README.md) the code of the question fills in every argument, and the model reads one line about each data set. It got 22/24 right, matching words without a model 24/24, and it called 0/16 changed or failing calls the same. Version 1 got 15/24 with 9/16 on these questions, the fixed order 17/24 with 5/16. The 95% intervals are 74 to 98%, 43 to 79% and 51 to 85%. These scores and those of the table cannot be compared, because the questions differ. So reading the arguments from the code repaired the agent, from 15 to 22. But a simple method with the same information and no model gets 24, so the model adds nothing on these questions and is not used. The frozen rule was met against the fixed order. That rival was too weak, because it does not read what a question says about its data, and all 6 questions that version 2 got right and the fixed order did not depend on choosing the data. The word matching was added after the score, by a review that had seen the questions, so it is a check of this claim and no new benchmark. A question always describes the data of one of our programs, which makes matching easy. With the data of a user neither way is tested. [Method](../evals/agent_study_2/README.md), [results](../evals/agent_study_2/results.md), [word matching](../evals/word_match/README.md).

## How often the changes appear in public code

*How many public projects contain a call that a listed change affects?* The rules, the seed and the commits were saved before the first scan. Of 364 public projects on GitHub with Python as their main language, the topic `scikit-learn` or `sklearn`, at least 5 stars, a licence that GitHub recognises, a push in the last 24 months and at most 200 MB, 200 were drawn. Forks and archived projects were left out. Nothing was replaced after the draw. Each project was fetched at one commit, read as text and deleted. For the reading of the findings, one source file of each of the 65 projects with a finding stayed on the computer of the study. No code of a project was run or installed.

All 200 could be fetched and read. 190 import scikit-learn, and 10 never do.

| Projects with at least one such call | Of all drawn projects | 95% interval | Of those that import scikit-learn | 95% interval | Calls | Of these in tests, examples or documentation |
| --- | --- | --- | --- | --- | --- | --- |
| Meets the condition of any listed change | 65/200 (32.5%) | 26.4 to 39.3% | 65/190 (34.2%) | 27.8 to 41.2% | 538 | 369 |
| Meets the condition of a change that saved runs confirmed | 45/200 (22.5%) | 17.3 to 28.8% | 45/190 (23.7%) | 18.2 to 30.2% | 316 | 244 |
| Of these, silent: another result without an error or a warning | 39/200 (19.5%) | 14.6 to 25.5% | 39/190 (20.5%) | 15.4 to 26.8% | 285 | 239 |
| Of these, the old call fails on 1.8.0. Only tested failures count | 11/200 (5.5%) | 3.1 to 9.6% | 11/190 (5.8%) | 3.3 to 10.1% | 28 | 5 |
| Meets a change that only the documentation supports | 43/200 (21.5%) | 16.4 to 27.7% | 43/190 (22.6%) | 17.3 to 29.1% | 227 | 125 |

One project can stand in several rows. In 16 of the 39 projects with a tested silent change the call is only in tests, examples or documentation. 20 projects have only findings that the documentation alone supports.

The ten most frequent changes:

| Change | Basis | Projects | Of these outside tests, examples and documentation | Calls |
| --- | --- | --- | --- | --- |
| `svm.LinearSVC`, `dual` | tested, silent | 18 | 6 | 85 |
| `cluster.KMeans`, `n_init` | tested, silent | 17 | 11 | 104 |
| `ensemble.HistGradientBoostingClassifier`, `categorical_features` | documentation only | 10 | 6 | 31 |
| `datasets.fetch_openml`, `parser` | documentation only | 9 | 5 | 38 |
| `ensemble.HistGradientBoostingRegressor`, `categorical_features` | documentation only | 9 | 5 | 21 |
| `linear_model.SGDClassifier`, `tol` | tested, silent | 9 | 5 | 20 |
| `linear_model.LogisticRegression`, `penalty` | documentation only | 8 | 5 | 29 |
| `ensemble.AdaBoostClassifier`, `algorithm` | tested, silent | 8 | 5 | 17 |
| `linear_model.LogisticRegression`, `multi_class` | documentation only | 7 | 3 | 21 |
| `ensemble.BaggingClassifier`, `max_samples` | documentation only | 7 | 2 | 13 |

**Versions.** 123 of the 190 projects allow 1.4 or newer, 16 only older versions, 44 say nothing and 7 are unclear. Of the 39 with a tested silent change, 27 allow 1.4 or newer. Some of these projects may already run on a version that has the change. The study cannot tell.

**What the check could not decide or read.** 650 calls in 57 projects stayed undecided, because the code does not show the setting that decides. 18 of these projects have no finding. Other places were not analysed at all. The word is the reason that the report gives:

| Reason | Projects | Calls or files |
| --- | --- | --- |
| `indirect_reference` | 46 | 460 |
| `unreadable_file` | 36 | 168 |
| `untriaged_change` | 21 | 73 |
| `dynamic_arguments` | 19 | 125 |
| `excluded_folder` | 16 | 17 |
| `scan_limit` | 15 | 88 |
| `unresolved_name` | 10 | 36 |
| `dynamic_lookup` | 9 | 38 |
| `dynamic_value` | 8 | 29 |
| `notebook_cell` | 4 | 42 |

**Were the findings right?** 40 findings of all kinds were drawn, at most one from a project, and the code around each was read: 35 right (95% interval 74 to 95%), 5 wrong, 0 unclear. Right means that the code meets the stated condition. In at least 6 of the 35 the reader saw that the change has no effect at that place, for example because the object is never fitted. This reading was done inside the project, so it is no independent check. The wrong ones show two faults of the check. In 3 the call or the import was only for older versions, behind a version check or after a failed import of the new name. In 2 the call already fails on 1.8.0 because of another argument, so the listed effect is never reached. The study counted both faults and did not repair them. The check was repaired later for most of these forms. An argument that neither version knows, such as `n_jobs` of `KMeans`, is still not noticed. The numbers above were measured before the repair and still contain both faults.

**What this does not show.** A match means that the result *can* change, not that it did. Whether it changes depends on the data and on the rest of the code, and in some places it cannot. The projects were not run, so nobody knows how large a difference would be. Projects with such a topic and with stars are not typical code. The counts can be too low: the check reads at most 500 files of a project, leaves out files over 256 KB and misses some uses. They can also be too high, and 5 of 40 findings that were read were wrong. No project is named here or in Git. [Method](../evals/prevalence/README.md), [totals](../evals/prevalence/results.json).

## Release notes

2,122 notes of scikit-learn 0.20 to 1.8 were collected and split by release before any effect label existed: 1,571 for training, 258 for validation, 290 for the test, and 3 later copies in no part. The test part was scored once, for the first point below, after a choice had been frozen. It is closed now. Drawing the lists and labelling had read the test notes before, without their tags, and every opening through the loader is logged on the computer where it happens. [Data](../data/changelog/README.md).

- **Can a program tell from a note that a change is silent? Not well enough.** A person labelled 200 notes with the [guide](../evals/change_classifier/LABELLING.md), and no model and no rule suggested a label. Of 34 scored test notes 11 are silent. The frozen choice, tuned word counts, found 4 of them (95% interval 15 to 65%) and called 2 of the 23 others silent. The floor that was fixed before training was 60%, so it is missed. Mean macro-F1 was 0.628, against 0.404 for always naming the largest class.
  - **A model that knows only the length of a note found 7 of 11**, with 5 false alarms and a macro-F1 of 0.704. So the word counts did not show that they understand a note.
  - The fine-tuned encoder found 8 of 11, with 4 false alarms and 0.762. On the validation part it had been worse than the word counts, 0.678 against 0.749, so the rule did not choose it. A test score never chooses, and with so few notes the order can be chance.
  - The fixed keyword rules found 1 of 11, with 0 false alarms and a macro-F1 of 0.494.
  - One person labelled all notes. There is no second set of labels and no agreement score, although the [model card](MODEL_CARD.md) asked for one. That person had gone through 150 of the notes with another person before, who had looked some up, and also read the notes of the test part. The labels come from the text of a note and not from running code.
  - No product part uses any of these models. [All numbers, the rule and the limits](../evals/change_classifier/effects-results.md).
- **Tags are not effects.** As a check of the tooling, simple baselines learned scikit-learn's own tags. The best one named 130 of 214 validation tags correctly. The largest class alone gives 92. The page of these baselines is not in this copy.
- **The training code was checked on the same tags** with five seeds. Mean macro-F1 was 0.548 for tuned word counts, 0.487 for a small encoder that stays as it is, and 0.610 for the same encoder after fine-tuning. The fine-tuned one varied most, from 0.549 to 0.669. With seed 3 it was below the word counts of the same seed, 0.549 against 0.556. This shows that the code works, and not how well effects can be learned. [Results](../evals/change_classifier/training-results.md).
- **Rules that read a note** fill a typed record and quote the words behind each field. On the validation notes they reproduced 32 of 74 pairs of a note and a known difference completely, and found none of 11 changed defaults. **One note gives 20 of these 32**, because it names two new parameters of ten functions. Without it the count is 12 of 54, and only 8 of the 27 notes were read completely. Wrong values were rare where a comparison was possible, but 29 of 63 records had nothing to compare with. [Method](../evals/extraction/README.md), [results](../evals/extraction/results.md).
- **The same small language model did not replace the rules.** On 34 validation notes with the same 74 pairs it rebuilt none with one prompt and 10 with examples. The rules rebuilt 32. The rules first and the model for the rest gave 35, but only 35 of its 48 comparable records were right, against 32 of 34 for the rules alone. The gain of 0.041 is below the 0.10 that was fixed in advance. In 3 of 5 written notes a hostile sentence made the model lose the change. No product part uses it. [Choice of the model](../src/devresolve/local_model/README.md).

## Trace a number

Every run id in [the results](../RESULTS.md) stands in [published_runs.json](../evals/published_runs.json) with its command, its settings and its totals. The commands `gate` and `trace`, which count these numbers again, stay in the private project. They also use its database of runs and the private labels. For most runs a file that they depend on changed after the run, for example because the check was repaired later. The numbers that the tracked files can prove were counted again with the later code in that project, and they are the same.

Runs of different kinds are never added together. A scripted run, a local model, a provider failure and a fallback are separate records. When a local model gives an unusable answer, the failure stays in the row of that model and counts as not found, so that failures cannot improve its share.

## Repeat the studies

The judge runs in the environment of the [README](../README.md#repeat-the-numbers). A saved record names its commit, so a command with `--records` needs a Git checkout and not only a downloaded folder. The others need more, and their tests are skipped with a reason without it:

| Study | Needs |
| --- | --- |
| Retrieval | the two [comparison environments](CATALOG.md#repeat-the-evidence), `evals/retrieval_study/requirements.txt` and two public models |
| Search | the two comparison environments, and `evals/search_study/requirements.txt` for the property-based method |
| Release notes | nothing for the tracked data. Collecting them again needs the network |
| Hosted model | a key of your own and the network. Today's model can answer in another way |
| Agent | the same key and network, the two comparison environments, the packages of `src/devresolve/requirements-graph.txt` and the passages of the retrieval study. The score of the frozen questions is refused a second time. The word matching needs only the two environments |
| Public code | Git and the network. A new draw finds other projects, because the list on GitHub changes. The names of the drawn projects are not in this copy |

## Older reports

Three reports of 20 December 2026 describe the first version of the server: [the documentation and the issues](../reports/data_audit.md), [a classifier for the module of an issue](../reports/module_routing.md) and [its first search](../reports/retrieval_evaluation.md). The collected issues are not in Git, so only the search can be repeated without them.

## What is not in this copy

- The labels of single release notes, and the tools that wrote and compared them. So the numbers of the silent change study cannot be counted again here.
- The tools for private cases. No private case has been scored.
- The names of the scanned public projects, and the saved answers of the models.
- The commands of the run registry, and the notes for running the hosts.
