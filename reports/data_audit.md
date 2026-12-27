# Documentation corpus and issue data audit

> This report describes the state of 20 December 2026, commit `eb97e48`. Its results are not changed. The commit is one of the private project.

## Documentation

On 20 December 2026, the bounded acquisition retrieved and verified 12 official scikit-learn pages. The corpus stores 20 authored evidence summaries in `data/corpus.json`. Three original metrics passages retain their IDs and text. No duplicate stable IDs or identical summary digests within a snapshot were present. The offline tests also exercise repeated identical records, conflicting IDs, wrong patches, drift and failed temporary-index probes.

| Module | 1.3.2 sources / passages | 1.8.0 sources / passages |
| --- | ---: | ---: |
| metrics | 1 / 1 | 4 / 4 |
| preprocessing | 2 / 4 | 2 / 3 |
| cluster | 1 / 4 | 2 / 4 |
| Total | 4 / 9 | 8 / 11 |

The additional sources are official change records and nearby APIs (mean absolute error, ordinal encoding and k-means). The manifest stores version-specific links and historical context. All underlying documentation is attributed to the scikit-learn developers (BSD License).

## Real issue pilot

Acquisition at `2026-12-20T05:40:11Z` used unauthenticated public GitHub endpoints for [scikit-learn issues](https://api.github.com/repos/scikit-learn/scikit-learn/issues) and labels. Two label pages exposed 120 names including `module:metrics`, `module:preprocessing` and `module:cluster`. No credentials were needed. The final acquisition completed seven API requests, with 29 of 60 hourly requests remaining at its last response and no API errors.

The pilot samples oldest open records (`state=open`, `sort=created`, `direction=asc`), independently querying each discovered target label. It requests 15 records per page and stops at 10 eligible unique issues per module or three pages per module. The separate unfiltered sample uses the same state and ordering without requiring any label and requests two pages of 15 records. The sampler reads the API's pagination indicator and constructs the next bounded request itself.

| Count | Module-focused sample | Separate unfiltered sample |
| --- | ---: | ---: |
| Records fetched | 45 | 30 |
| Pull requests excluded | 4 | 1 |
| Unique real issues | 41 | 29 |
| No relevant module label | 0 | 24 |
| No labels at all | 0 | 0 |
| Multiple relevant labels | 0 | 0 |
| Single relevant label | 41 | 5 |
| Duplicate issue identities | 0 | 0 |
| Duplicate normalized content | 0 | 0 |
| Near duplicates (heuristic) | 0 | 0 |
| Quota exclusions | 11 | 0 |
| Eligible selected/diagnostic count | 30 | 5 |

Selected pilot candidates include 10 metrics, 10 preprocessing and 10 cluster issues. The unfiltered sample's missing-relevant-label frequency is 24/29 (82.8%) and multiple-relevant-label frequency is 0/29 (0%). Five unfiltered issues had exactly one relevant module label (one preprocessing, four cluster). These are separate denominators, and the unfiltered sample contributes no training candidates. In particular, missing relevant labels can coexist with other labels.

Sampling was adapted after the first bounded attempt (`state=all`, newest first, 10 records/page, two pages/label and three unfiltered pages). It selected 1/60 module-focused records (59 PRs); the unfiltered sample contained 1/30 real issues (29 PRs). A second attempt used newest open records (15/page, at most three pages/label, two unfiltered pages) and selected 23/135 (96 PRs; 3 metrics, 10 preprocessing, 10 cluster), with 7/30 real unfiltered issues (23 PRs). The final oldest-open sample met the pilot quota. Counts from these attempts are not pooled because the sampling frames differ. Old open issues are a convenience sample with age, survivorship, triage and classification bias; the observed fractions are descriptive for this sampled set.

### Privacy and duplicates

Public responses are processed in memory. Only private sanitized candidates and aggregate observations are saved, in ignored `data/private/issues/`. Candidate records store issue numbers, creation and update times and duplicate-group identifiers separately from feature text and module targets. The candidate features contain sanitized title and body text, with explicit labels, URLs, emails, mentions, common token patterns, paths and IP addresses removed or masked. Structured author metadata, comments, resolution metadata and recognized resolution passages are excluded. Raw responses are discarded. Free-text personal names, unrecognized secrets or resolution text may survive heuristics, so manually review candidates before training. The API exposes current issue-body content, which may have been edited after creation; creation-time splits alone cannot establish when every feature was first observable.

Duplicate identities are removed by issue number. Exact normalized content (case folded words) and token-set Jaccard similarity of at least 0.85 with five or more tokens identify potential near duplicates. Group IDs refer to sanitized normalized content and are recorded privately. The pilot observed no duplicates under this heuristic, which cannot establish the absence of paraphrases. Before splitting a larger acquisition, review close matches, merge transitive duplicate groups and exclude or quarantine subsequent duplicates; recompute the groups on the frozen candidate snapshot. No issue text is included in this report.

## Proposed evaluation separation

Maintain four distinct datasets:

1. Documentation retrieval corpus: versioned official evidence, no issue labels or answer keys.
2. Supervised module-classification candidates: private, sanitized issues with labels and chronological metadata stored separately from features.
3. Eight authored development cases: regression and development exercises only, isolated from inference and corpus data.
4. Independent end-to-end holdout: distinct, independently judged cases collected later from different problem reports and behavior checks.

### Module classifier

Freeze the candidate issue IDs, acquisition date, creation dates, labels and duplicate groups before fitting. Sort distinct reviewed issues by creation timestamp, resolving timestamp ties with issue number. Select chronological cutoffs nearest 70% train, 15% validation and 15% test without changing cutoffs based on future scores. Quarantine later copies of groups crossing a cutoff, and exclude groups spanning a boundary when their membership is ambiguous. Record the cutoff dates, retained counts and class support; inadequate class support means real-data evaluation remains unresolved.

Train vocabulary, TF-IDF, feature selection and any learned transforms on the training set only. Use validation for model choices; inspect the test partition only after freezing them. Do not include label fields, label-change text, identities, timestamps, comments, resolution details or answer keys as features. Single-module labels are the initial classification targets; exclude missing labels and multi-module issues from that task and report their counts separately. Labeling reflects triage, and a correct predicted module cannot establish a proposed API repair's behavioral correctness.

### Independent end-to-end holdout

Aim for 20–30 independently judged cases if enough genuinely distinct migration families and real reports exist. Sample across all supported targets, modules, clarifications and abstentions, including cases without explicit API names. Exclude the eight authored development examples, their close paraphrases, overlapping issue families and any cases whose answer keys informed implementation or tuning. Freeze reports, exact target, evidence sets, expected action or abstention, forbidden claims and trusted observable behavior checks before evaluation. Keep the answer key and scorer isolated from runtime input and retrieval data. Report retrievability, correctness, appropriate clarification and abstention and behavioral check outcomes separately. The classifier test partition measures module prediction only; the independent holdout measures end-to-end behavior.

The pilot supplies data-quality observations and candidate material. No classifier, blind holdout or model performance result exists yet.
