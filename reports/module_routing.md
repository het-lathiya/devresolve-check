# Supervised module-routing experiment

> This report describes the state of 20 December 2026, commit `af5e2b4`. Its results are not changed. The commit is one of the private project.

## Objective and data

Predict one of the scikit-learn modules **metrics**, **preprocessing** or **cluster** from a sanitized report. This is an offline classification experiment. Retrieval quality requires a separate comparison on version-specific evidence, and migration correctness requires evidence-backed claims and behavioral checks.

The public GitHub Issues API acquisition on 20 December 2026 used the three verified target labels `module:metrics`, `module:preprocessing`, and `module:cluster`. Each initial stratum requested at most 100 records per module: oldest and newest open/closed issues (`sort=created`, `direction=asc` or `desc`, `state=open` or `closed`), retaining at most 50 eligible issues per stratum. Twelve requests initially retained 268; a pre-training extension of three requests for the second oldest-closed page per module brought the total to 324. All requests were unauthenticated, with no API errors and 14/60 requests remaining at the last response (reserve eight). No further requests were needed.

| Acquisition count | Value |
| --- | ---: |
| Records fetched | 1456 |
| Pull requests excluded | 962 |
| Single-relevant-label issue records before identity/quality filtering | 494 |
| Duplicate identities during acquisition | 136 |
| Missing relevant labels / multiple relevant labels | 0 / 0 |
| Invalid identities / unusable descriptions / unexpected modules | 0 / 0 / 0 |
| Stratum quota exclusions | 34 |
| Collected candidates | 324 |
| Open / closed | 158 / 166 |

| Class | Single-label fetched | Collected | With pilot before dedup | Frozen |
| --- | ---: | ---: | ---: | ---: |
| metrics | 153 | 108 | 118 | 108 |
| preprocessing | 156 | 107 | 117 | 107 |
| cluster | 185 | 109 | 119 | 109 |
| Total | 494 | 324 | 354 | 324 |

All 30 pilot issue identities overlapped the new collection and were deduplicated, preferring the more thoroughly sanitized reacquired records. The pilot remains a separate private snapshot. Exact normalized content and transitive token-set Jaccard grouping at 0.85 (at least five tokens) found zero exact or near-duplicate pairs in the frozen candidates. Ambiguous duplicate-family targets are excluded; only the earliest chronological member of a single-label group is eligible. There were no conflicting identities or groups. Synthetic tests cover exact, near and transitive groups, so the real absence of matches does not imply the absence of paraphrases.

Creation-year counts cover 2011–2016 (45), 2017–2020 (200), and 2021–2026 (79). Individual years are 2011 (1), 2012 (2), 2013 (2), 2014 (6), 2015 (17), 2016 (17), 2017 (25), 2018 (41), 2019 (43), 2020 (91), 2021 (44), 2022 (11), 2023 (4), 2024 (3), 2025 (10), and 2026 (7).

The label-focused convenience sample favors older and newest accessible reports and is unrepresentative of natural issue prevalence. PR-heavy records limited the yield. Non-target labels are ignored when exactly one target module label is present. Current body text can have been edited after creation, particularly for closed issues. Historical report versions were unavailable from this endpoint; the experiment therefore cannot establish which text was observable at issue creation.

### Privacy and leakage controls

Feature text contains the sanitized title and problem-description portion up to 4,000 characters. Structured author information, labels, issue metadata, URLs, emails, mentions, known author logins, credential-like patterns, issue/PR references and recognized solution/resolution sections are removed or excluded. The feature table has a join key and text, with label and identity tables separate; the learner receives text only. Raw HTTP responses stay in memory. The frozen snapshot retains group membership, state and creation/update metadata privately. Six representative records per class (old/middle/recent, three open and three closed) were checked for obvious identifier and resolution markers and repeat sanitization; all 18 had zero detected markers or changes. This heuristic audit cannot guarantee removal of free-form names, unrecognized secrets or edits. Additional manual review is required before any public use of issue-level material.

Documentation evidence, authored regression examples and independent end-to-end holdout material are isolated from the classifier. No evaluation answer key supplies a feature or label. Duplicate groups and cutoffs were fixed before fitting, and all training transformations use only the training text.

## Frozen chronological partitions

The snapshot contains 324 eligible real issues. The cutoffs are the nearest 70% and 85% chronological positions, with creation timestamp then issue number as deterministic ordering. Each duplicate group contributes at most one eligible issue. Identities and eligible groups are disjoint across the partitions. No example was moved after validation scoring.

| Partition | metrics | preprocessing | cluster | Total | Creation UTC range |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 88 | 52 | 87 | 227 | 2011-11-15 to 2020-09-06 |
| Validation | 10 | 26 | 12 | 48 | 2020-09-19 to 2021-04-07 |
| Classifier test | 10 | 29 | 10 | 49 | 2021-04-14 to 2026-12-15 |

All classes have training support and both evaluation partitions exceed the predefined minimum of five per class. Evaluation support is still small, with substantial preprocessing prevalence shift relative to training. The independent end-to-end holdout remains a separate future dataset.

- Snapshot digest: `619af43a792dff06c1bc582be3af59b04397c7b9490376d730698ae543311f05`
- Split digest: `1cda6c0a695a3aa593c92e9214210cd501bda4d4f66b419eae33045362558498`
- Frozen selection digest: `122abdd31d92bb0bf55fe54856693cac531c41c97a207538cb72aa6a2542ca3b`

## Models and selection protocol

Python 3.12.14, scikit-learn 1.8.0, NumPy 2.3.5, SciPy 1.17.0, joblib 1.6.0, threadpoolctl 3.8.0, cloudpickle 3.1.3. The controlled training script uses CPU sklearn pipelines and seed 42. Word features use TF-IDF unigrams/bigrams (`min_df=2`, `max_features=20000`, word-token pattern permitting single characters). Character features use `char_wb` 3–5 grams (`min_df=2`, `max_features=30000`). The combined configuration is a FeatureUnion of the two. Default TF-IDF weighting, L2 normalization and lowercase apply. LogisticRegression uses `lbfgs`, `max_iter=1000`, and LinearSVC uses `dual=auto`, `max_iter=5000`. Both try C=0.5 and C=2.0 with default class weighting, giving twelve configurations. Vocabulary and IDF are fit on training inputs alone.

The majority baseline uses DummyClassifier `most_frequent` on training labels. The exact-symbol baseline recognizes API identifiers found in the versioned corpus (mean_squared_error, root_mean_squared_error, mean_absolute_error, OneHotEncoder, OrdinalEncoder, AgglomerativeClustering, KMeans). Multiple symbols in the same module agree; unknown/no recognized or conflicting module symbols abstain. The full-coverage variant fills abstentions using the training majority class. Abstentions count as incorrect against the original true labels. All scores use the same fixed partition and class order metrics, preprocessing, cluster. Zero-support/undefined class scores are set to zero, and an empty slice has null scores.

Macro F1 is primary. The predefined tolerance is 0.02 below the best validation macro F1, within which word, character and combined feature representations are preferred in that order, followed by logistic over SVM and lower C. The procedure selects one candidate per model family and an overall candidate, then freezes the selection, dictionary, package versions and dataset/split digests before the five final test comparisons. The final test never selects a new candidate.

## Validation results

Per-class cells show precision/recall/F1 using the class supports 10/26/12. Confusion matrices are rows of actual labels and columns of predicted labels in the order metrics, preprocessing, cluster; exact-symbol matrices have a fourth abstain column. Values are rounded to four decimals; matrices contain actual integer counts.

| Configuration | Macro F1 | Weighted F1 | Accuracy | Coverage | Abstain | Metrics P/R/F1 | Preprocessing P/R/F1 | Cluster P/R/F1 | Confusion matrix |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| majority | 0.1149 | 0.0718 | 0.2083 | 1.0000 | 0.0000 | 0.2083 / 1.0000 / 0.3448 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | `10,0,0; 26,0,0; 12,0,0` |
| exact_symbol | 0.3533 | 0.3515 | 0.2292 | 0.2500 | 0.7500 | 1.0000 / 0.1000 / 0.1818 | 1.0000 / 0.1923 / 0.3226 | 0.8333 / 0.4167 / 0.5556 | `1,0,0,9; 0,5,1,20; 0,0,5,7` |
| exact_symbol_majority | 0.4346 | 0.4023 | 0.4167 | 1.0000 | 0.0000 | 0.2703 / 1.0000 / 0.4255 | 1.0000 / 0.1923 / 0.3226 | 0.8333 / 0.4167 / 0.5556 | `10,0,0; 20,5,1; 7,0,5` |
| logistic-word-C0.5 | 0.5030 | 0.4689 | 0.5000 | 1.0000 | 0.0000 | 0.3043 / 0.7000 / 0.4242 | 1.0000 / 0.2308 / 0.3750 | 0.5789 / 0.9167 / 0.7097 | `7,0,3; 15,6,5; 1,0,11` |
| logistic-word-C2 | 0.6280 | 0.6358 | 0.6250 | 1.0000 | 0.0000 | 0.3500 / 0.7000 / 0.4667 | 1.0000 / 0.4615 / 0.6316 | 0.6875 / 0.9167 / 0.7857 | `7,0,3; 12,12,2; 1,0,11` |
| logistic-char-C0.5 | 0.7617 | 0.7741 | 0.7708 | 1.0000 | 0.0000 | 0.5714 / 0.8000 / 0.6667 | 1.0000 / 0.6538 / 0.7907 | 0.7059 / 1.0000 / 0.8276 | `8,0,2; 6,17,3; 0,0,12` |
| logistic-char-C2 | 0.8180 | 0.8368 | 0.8333 | 1.0000 | 0.0000 | 0.6667 / 0.8000 / 0.7273 | 1.0000 / 0.7692 / 0.8696 | 0.7500 / 1.0000 / 0.8571 | `8,0,2; 4,20,2; 0,0,12` |
| logistic-combined-C0.5 | 0.7432 | 0.7529 | 0.7500 | 1.0000 | 0.0000 | 0.5333 / 0.8000 / 0.6400 | 1.0000 / 0.6154 / 0.7619 | 0.7059 / 1.0000 / 0.8276 | `8,0,2; 7,16,3; 0,0,12` |
| logistic-combined-C2 | 0.7877 | 0.8179 | 0.8125 | 1.0000 | 0.0000 | 0.5833 / 0.7000 / 0.6364 | 1.0000 / 0.7692 / 0.8696 | 0.7500 / 1.0000 / 0.8571 | `7,0,3; 5,20,1; 0,0,12` |
| svm-word-C0.5 | 0.6954 | 0.7213 | 0.7083 | 1.0000 | 0.0000 | 0.4375 / 0.7000 / 0.5385 | 1.0000 / 0.6154 / 0.7619 | 0.6875 / 0.9167 / 0.7857 | `7,0,3; 8,16,2; 1,0,11` |
| svm-word-C2 | 0.7644 | 0.8015 | 0.7917 | 1.0000 | 0.0000 | 0.5385 / 0.7000 / 0.6087 | 1.0000 / 0.7692 / 0.8696 | 0.7333 / 0.9167 / 0.8148 | `7,0,3; 5,20,1; 1,0,11` |
| svm-char-C0.5 | 0.8246 | 0.8566 | 0.8542 | 1.0000 | 0.0000 | 0.7000 / 0.7000 / 0.7000 | 1.0000 / 0.8462 / 0.9167 | 0.7500 / 1.0000 / 0.8571 | `7,0,3; 3,22,1; 0,0,12` |
| svm-char-C2 | 0.8246 | 0.8566 | 0.8542 | 1.0000 | 0.0000 | 0.7000 / 0.7000 / 0.7000 | 1.0000 / 0.8462 / 0.9167 | 0.7500 / 1.0000 / 0.8571 | `7,0,3; 3,22,1; 0,0,12` |
| svm-combined-C0.5 | 0.8058 | 0.8372 | 0.8333 | 1.0000 | 0.0000 | 0.6364 / 0.7000 / 0.6667 | 1.0000 / 0.8077 / 0.8936 | 0.7500 / 1.0000 / 0.8571 | `7,0,3; 4,21,1; 0,0,12` |
| svm-combined-C2 | 0.8246 | 0.8566 | 0.8542 | 1.0000 | 0.0000 | 0.7000 / 0.7000 / 0.7000 | 1.0000 / 0.8462 / 0.9167 | 0.7500 / 1.0000 / 0.8571 | `7,0,3; 3,22,1; 0,0,12` |


Character TF-IDF logistic regression with C=2.0 achieved validation macro F1 0.8180. Character TF-IDF SVM with C=0.5 achieved 0.8246. Their difference (0.0066) is within the predefined 0.02 tolerance, so the candidate is logistic-char-C2. The best SVM finalist is svm-char-C0.5. This choice was frozen before evaluating the classifier test examples.

## Final classifier test results

Support is metrics=10, preprocessing=29, cluster=10 (49 total). All full-coverage models predict one class; exact-symbol coverage is 14/49, with 35 abstentions. Exact-symbol predictions that did occur were correct on this sample. Majority predicts metrics because training has 88 metrics and 87 cluster examples, despite preprocessing being the largest test class. This illustrates the historical distribution shift.

| Configuration | Macro F1 | Weighted F1 | Accuracy | Coverage | Abstain | Metrics P/R/F1 | Preprocessing P/R/F1 | Cluster P/R/F1 | Confusion matrix |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| majority | 0.1130 | 0.0692 | 0.2041 | 1.0000 | 0.0000 | 0.2041 / 1.0000 / 0.3390 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | `10,0,0; 29,0,0; 10,0,0` |
| exact_symbol | 0.4229 | 0.4426 | 0.2857 | 0.2857 | 0.7143 | 1.0000 / 0.2000 / 0.3333 | 1.0000 / 0.3103 / 0.4737 | 1.0000 / 0.3000 / 0.4615 | `2,0,0,8; 0,9,0,20; 0,0,3,7` |
| exact_symbol_majority | 0.4536 | 0.4614 | 0.4490 | 1.0000 | 0.0000 | 0.2703 / 1.0000 / 0.4255 | 1.0000 / 0.3103 / 0.4737 | 1.0000 / 0.3000 / 0.4615 | `10,0,0; 20,9,0; 7,0,3` |
| logistic-char-C2 | 0.9160 | 0.9198 | 0.9184 | 1.0000 | 0.0000 | 0.7692 / 1.0000 / 0.8696 | 1.0000 / 0.8621 / 0.9259 | 0.9091 / 1.0000 / 0.9524 | `10,0,0; 3,25,1; 0,0,10` |
| svm-char-C0.5 | 0.9563 | 0.9594 | 0.9592 | 1.0000 | 0.0000 | 0.9091 / 1.0000 / 0.9524 | 1.0000 / 0.9310 / 0.9643 | 0.9091 / 1.0000 / 0.9524 | `10,0,0; 1,27,1; 0,0,10` |


The selected candidate achieved macro F1 0.9160 and accuracy 45/49 (91.84%). Its approximate 95% Wilson accuracy interval is 0.8081 to 0.9678. The SVM finalist scored 47/49 (95.92%), with an interval of 0.8629 to 0.9887. These descriptive binomial intervals apply to the fixed convenience sample. Small per-class supports, substantial class imbalance and temporal selection bias limit any comparison. Candidate selection remains frozen at the validation-based decision.

### Naturally occurring no-symbol slice

The frozen dictionary identifies 35 of 49 classifier test reports with no recognized supported API symbol. Their class supports are 8 metrics, 20 preprocessing and 7 cluster. These are the same trained models and the corresponding subset of the existing test partition, without masking or additional tuning.

| Configuration | Macro F1 | Weighted F1 | Accuracy | Coverage | Abstain | Metrics P/R/F1 | Preprocessing P/R/F1 | Cluster P/R/F1 | Confusion matrix |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| majority | 0.1240 | 0.0850 | 0.2286 | 1.0000 | 0.0000 | 0.2286 / 1.0000 / 0.3721 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | `8,0,0; 20,0,0; 7,0,0` |
| exact_symbol | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | `0,0,0,8; 0,0,0,20; 0,0,0,7` |
| exact_symbol_majority | 0.1240 | 0.0850 | 0.2286 | 1.0000 | 0.0000 | 0.2286 / 1.0000 / 0.3721 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | `8,0,0; 20,0,0; 7,0,0` |
| logistic-char-C2 | 0.9203 | 0.9176 | 0.9143 | 1.0000 | 0.0000 | 0.7273 / 1.0000 / 0.8421 | 1.0000 / 0.8500 / 0.9189 | 1.0000 / 1.0000 / 1.0000 | `8,0,0; 3,17,0; 0,0,7` |
| svm-char-C0.5 | 0.9718 | 0.9719 | 0.9714 | 1.0000 | 0.0000 | 0.8889 / 1.0000 / 0.9412 | 1.0000 / 0.9500 / 0.9744 | 1.0000 / 1.0000 / 1.0000 | `8,0,0; 1,19,0; 0,0,7` |


The selected candidate has macro F1 0.9203 (32/35 correct). Other API names, module vocabulary, error terminology and repeated issue templates can still supply strong lexical signals even when the small supported-symbol dictionary does not match. Duplicate grouping reduces overlap under the defined heuristic, while paraphrases and edited bodies remain possible. Explicit label fields and known resolution passages are excluded; unrecognized solution information and historical vocabulary differences may remain. These observations measure module label prediction, not the accuracy of retrieved evidence or proposed migrations.

### Error analysis and candidate use

The selected candidate made four errors, all on preprocessing reports. Three were predicted as metrics and one as cluster. Three had no recognized symbol and one contained a matching supported symbol. A local nonidentifying diagnostic found all four reports were longer than 1,000 characters, one contained a common template heading and none included literal true/predicted module names. The rule-first interface would honor a matching exact symbol. The combined routing policy has yet to be evaluated. An authored ambiguous diagnostic, "The categorical matrix has incorrect output dimensions.", produced a metrics prediction with uncalibrated probability 0.3548 when explicitly enabled. The weak score and plausible alternate module illustrate the need for soft preferences.

The validation-selected model artifact is available locally for explicit diagnostic use. LogisticRegression probabilities have not been calibrated. LinearSVC returns decision margins. The routing interface gives deterministic exact-symbol predictions first, abstains for conflicting supported modules, and falls back safely when a trained model is unavailable or incompatible. No hard module filtering is introduced. The default search path remains deterministic, version-aware and keyless; optional model routing is **disabled by default** pending a separate retrieval comparison.

## Reproduction

Install optional ML dependencies with `python -m pip install -r requirements-ml.txt`. The normal offline unittest suite uses safe synthetic fixtures without private issue material. Use a new private directory for each collection, frozen dataset and experiment.

```sh
python -m devresolve_server.ml_data collect --output data/private/ml/collection-new
python -m devresolve_server.ml_data collect --previous data/private/ml/collection-new --output data/private/ml/collection-extended
python -m devresolve_server.ml_data prepare --pilot data/private/issues/PILOT/candidates.json --collection data/private/ml/collection-extended --output data/private/ml/frozen-new
python -m devresolve_server.ml_data split --dataset data/private/ml/frozen-new
python -m devresolve_server.ml_data validate --dataset data/private/ml/frozen-new
python -m devresolve_server.ml_experiment train --dataset data/private/ml/frozen-new --run data/private/ml/experiment-new
python -m devresolve_server.ml_experiment evaluate --dataset data/private/ml/frozen-new --run data/private/ml/experiment-new
python -m unittest discover -s tests -t . -v
python -m devresolve_server.module_routing "The categorical matrix has incorrect output dimensions." --use-model
```

The public API changes over time. Repeating acquisition is a new convenience sample; reproducing these exact scores requires the private frozen snapshot, split and selection with the recorded digests. A second CPU run on those frozen inputs reproduced the full validation selection and final aggregate metrics exactly. The clean repository contains the pipeline, safe synthetic tests and aggregate statistics. Generated artifacts and all issue-level datasets, labels, raw responses, feature vocabularies and private split memberships remain excluded from Git and deployment contexts.
