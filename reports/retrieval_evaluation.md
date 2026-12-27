# Version-aware retrieval and supervised module preference

> This report describes the state of 20 December 2026, commit `b9fa4d9`. Its results are not changed. The commit is one of the private project. A later study with other queries is in [Studies](../docs/STUDIES.md).

## Scope and decision

This offline development experiment measures whether exact snapshot filtering and the frozen supervised module classifier improve retrieval of the evidence needed for scikit-learn API migration and lookup. The deterministic version-filtered lexical baseline (B) remains the default. The optional classifier (C) matched B on all aggregate evidence metrics, changed one ranking, and incurred substantially higher CPU latency.

The experiment uses the unchanged reviewed corpus of 12 official sources and 20 passages, covering scikit-learn 1.3.2 (4 sources, 9 passages) and 1.8.0 (8 sources, 11 passages). The supported modules are metrics, preprocessing and cluster. The old lexical implementation retrieved explicit migration identifiers and returned no evidence for two inspected natural-language reports about dense categorical output and metric/linkage distance. The new lexical policy recognizes these technical descriptions. All three variants below share this revised policy so the comparison isolates version filtering and supervised preference.

## Frozen inputs and judgments

The [case manifest](../evals/retrieval_cases.json) preserves four answerable starter examples and four starter safety examples, adds fourteen authored answerable queries and five safety fixtures, and associates answerable cases with specific relevant passage IDs and sufficient groups. The primary denominator is 18 answerable cases (9 explicit-symbol, 9 naturally authored no-symbol, 6 targeting 1.3.2, 12 targeting 1.8.0, 6 per module). The separate safety denominator is 9.

There are three distinct migration families (RMSE, dense OneHotEncoder, AgglomerativeClustering metric and linkage) and three neighboring lookup families (mean absolute error, OrdinalEncoder, KMeans). Paraphrases exercise retrieval variation within these families. Passage content was inspected before freezing relevance judgments and before comparing ranking variants. RMSE replacement requires the target MSE signature and the RMSE signature when the query asks about the migration. Older squared=False behavior is judged against the 1.3.2 signature. The encoder cases require target argument and dense behavior as appropriate to their question. For RET-02 either older encoder parameter passage provides sufficient dense behavior evidence. Clustering migration cases require the target signature and relevant parameter descriptions where the query asks about the transition and preservation of the intended distance and linkage. Historical release notes are useful contextual material with a separately recorded historical version. Current signature and behavior claims require current API evidence.

The existing starter evaluation examples remain intact. The independent end-to-end holdout is reserved for later evaluation. No private classifier test reports enter these retrieval cases. Runtime receives only report and target. Relevance IDs, required sets, expected status and family labels are confined to evaluation code and fixtures. The index contains reviewed documentation only.

The [frozen protocol](../evals/retrieval_protocol.json) records complete identities, the fixed stopword list, classifier configuration and metric definitions.

- Logical corpus SHA-256 `c259a96f6c5cef1ca5db82ee66ecf7612b08d903e389236000b11e37f42a33ba`
- Original index byte SHA-256 `48227c3229be6f509a4da03556c4b515299283d7b4d0f4f6f966421664ecdcc9`
- Rebuilt index byte SHA-256 `1a46ce358cbb9abeda1616d89ebd58c843d70d6e1fd2c57fe0ec01812a5d3abb`
- Case manifest logical SHA-256 `109e8daec339c647be4a002fb9d128be9d608abc8bbfa02e2b56a27430d711f8`
- Exact symbol dictionary SHA-256 `79ca58b6639375c3c78166639836b6dfcb80593b1b73bd4836923ab0b3c8e309`
- Protocol SHA-256 `378e7cd8cc5543e36f53ffdaf56e49d2c96cd01c2a855b34785e626ae2e89740`
- Frozen classifier selection identity `122abdd31d92bb0bf55fe54856693cac531c41c97a207538cb72aa6a2542ca3b`
- Trusted local model artifact SHA-256 `093d6b68466f19d4abc07fc74ad21984cf186c6639a9b2b911ebe23345433f38`

The frozen classifier is the validation-selected LogisticRegression with character TF-IDF (char_wb, 3-5 grams), C=2, min_df=2, maximum vocabulary 30,000 and random seed 42. See the [module routing report](module_routing.md). Local model metadata and artifact digest matched the frozen selection and supported environment. No new training or selection was performed.

## Ranking configuration

- Normalize technical ASCII tokens to lowercase and preserve underscores. The FTS5 unicode61 tokenizer includes underscores in token characters. Extract exact full dotted, module-qualified and short API symbols by whole token. This keeps mean_squared_error distinct from root_mean_squared_error. Include parameter-value pairs and metric phrases, then other technical terms after removing the frozen stopwords. Construct a quoted OR expression of at most 32 distinct terms. Limit report text to 4,000 characters.
- Use parameterized SQL. Rank the full matching pool by current API before historical change context, exact-symbol match within each tier, ascending FTS5 BM25, then stable passage ID.
- A uses the global lexical pool for the offline experimental control. B restricts that pool to the requested exact version in the SQL query, before final top-five selection. C uses B and permits a trusted model prediction only where there are matching candidates and no exact supported symbol.
- For C, within each existing tier, use twice the lexical ordinal minus 3 for candidates belonging to the predicted supported module, twice the ordinal for all other candidates, and original lexical order as a tie-break. A preferred candidate can pass at most one preceding candidate per tier. Keep every eligible candidate through reranking, then truncate to five. Missing, invalid, unsupported or unavailable model predictions preserve B. Exact symbol queries bypass the model.
- Search returns up to five candidates with source/passage identities, exact snapshot, symbol, module, section, URL, anchor, text and rank. Separate diagnostics include the BM25 score, lexical rank and model preference status. Missing targets and recognizable version conflicts ask for clarification. Unsupported targets and unsupported or unusable reports abstain. The global control is internal to the evaluator.

## Metrics

Hit@5 is the number of queries with at least one judged relevant exact-target passage divided by 18. MRR@5 is the sum of reciprocal ranks of the first such passage divided by 18 (zero for a miss). Complete evidence@5 counts queries with every member of at least one sufficient evidence set within the top five. Wrong-version passages count every returned passage with a different snapshot, and wrong-version queries count reports with at least one such passage. Empty counts queries returning no passages. Safety cases are evaluated separately. C/B changes are classified lexicographically by complete evidence, hit, reciprocal rank and relevant passage count, with ranking changes also recorded independently.

## Results

| Variant | Hit@5 | MRR@5 | Complete evidence@5 | Wrong-version passages | Wrong-version queries | Empty results |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 18/18 (100.00%) | 0.8102 | 13/18 (72.22%) | 42 | 16/18 | 0/18 |
| B | 18/18 (100.00%) | 0.9722 | 18/18 (100.00%) | 0 | 0/18 | 0/18 |
| C | 18/18 (100.00%) | 0.9722 | 18/18 (100.00%) | 0 | 0/18 | 0/18 |

All nine safety cases returned the expected clarification or abstention with zero sources in B and C. Simulating unavailable model state reproduced the B status and ordered source IDs for all 27 cases. The supervised model was available for all nine eligible answerable queries and predicted the expected relevant module for eight of them. All nine explicit-symbol cases bypassed it.

### Slices

Each row reports Hit@5, MRR@5, complete evidence@5 and wrong-version passages/queries. The proportions use the slice size shown. All empty counts are zero. Every slice is small and the module and version slices overlap the explicit/no-symbol slices.

| Slice | Variant | Hit@5 | MRR@5 | Complete | Wrong passages | Wrong queries |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| explicit_symbol | A | 9/9 | 0.8056 | 7/9 | 18 | 7/9 |
| explicit_symbol | B | 9/9 | 1.0000 | 9/9 | 0 | 0/9 |
| explicit_symbol | C | 9/9 | 1.0000 | 9/9 | 0 | 0/9 |
| no_symbol | A | 9/9 | 0.8148 | 6/9 | 24 | 9/9 |
| no_symbol | B | 9/9 | 0.9444 | 9/9 | 0 | 0/9 |
| no_symbol | C | 9/9 | 0.9444 | 9/9 | 0 | 0/9 |
| 1.3.2 | A | 6/6 | 0.8750 | 5/6 | 16 | 6/6 |
| 1.3.2 | B | 6/6 | 1.0000 | 6/6 | 0 | 0/6 |
| 1.3.2 | C | 6/6 | 1.0000 | 6/6 | 0 | 0/6 |
| 1.8.0 | A | 12/12 | 0.7778 | 8/12 | 26 | 10/12 |
| 1.8.0 | B | 12/12 | 0.9583 | 12/12 | 0 | 0/12 |
| 1.8.0 | C | 12/12 | 0.9583 | 12/12 | 0 | 0/12 |
| metrics | A | 6/6 | 0.8333 | 6/6 | 13 | 5/6 |
| metrics | B | 6/6 | 1.0000 | 6/6 | 0 | 0/6 |
| metrics | C | 6/6 | 1.0000 | 6/6 | 0 | 0/6 |
| preprocessing | A | 6/6 | 1.0000 | 5/6 | 13 | 5/6 |
| preprocessing | B | 6/6 | 1.0000 | 6/6 | 0 | 0/6 |
| preprocessing | C | 6/6 | 1.0000 | 6/6 | 0 | 0/6 |
| cluster | A | 6/6 | 0.5972 | 2/6 | 16 | 6/6 |
| cluster | B | 6/6 | 0.9167 | 6/6 | 0 | 0/6 |
| cluster | C | 6/6 | 0.9167 | 6/6 | 0 | 0/6 |

### Per-query evidence coverage

Each entry lists all relevant exact-target passage ranks. The passage suffixes below expand to exact IDs by prefixing `sklearn-{target}-` (for example `sklearn-1.8.0-OneHotEncoder-signature`). Coverage is marked **complete** or **incomplete** according to the frozen sufficient groups. Missing required IDs can be reconstructed from the [case manifest](../evals/retrieval_cases.json). The separate wrong column counts wrong-version passages in A. All B and C rows have zero wrong-version passages.

| Case | Target | A relevant ranks / coverage | A wrong | B relevant ranks / coverage | C relevant ranks / coverage | C predicted module |
| --- | --- | --- | ---: | --- | --- | --- |
| DEV-01 | 1.8.0 | `OneHotEncoder-sparse_output`@1, `OneHotEncoder-signature`@5 (complete) | 3 | `OneHotEncoder-sparse_output`@1, `OneHotEncoder-signature`@2 (complete) | `OneHotEncoder-sparse_output`@1, `OneHotEncoder-signature`@2 (complete) | bypass |
| DEV-02 | 1.8.0 | `AgglomerativeClustering-signature`@2, `AgglomerativeClustering-metric`@3 (incomplete) | 3 | `AgglomerativeClustering-signature`@1, `AgglomerativeClustering-metric`@2, `AgglomerativeClustering-linkage`@3 (complete) | `AgglomerativeClustering-signature`@1, `AgglomerativeClustering-metric`@2, `AgglomerativeClustering-linkage`@3 (complete) | bypass |
| DEV-03 | 1.8.0 | `mean_squared_error-signature`@2, `root_mean_squared_error-signature`@3 (complete) | 2 | `mean_squared_error-signature`@1, `root_mean_squared_error-signature`@2 (complete) | `mean_squared_error-signature`@1, `root_mean_squared_error-signature`@2 (complete) | bypass |
| DEV-04 | 1.3.2 | `mean_squared_error-signature`@1 (complete) | 3 | `mean_squared_error-signature`@1 (complete) | `mean_squared_error-signature`@1 (complete) | bypass |
| RET-01 | 1.3.2 | `OneHotEncoder-sparse`@1, `OneHotEncoder-signature`@4 (complete) | 2 | `OneHotEncoder-sparse`@1, `OneHotEncoder-signature`@3 (complete) | `OneHotEncoder-sparse`@1, `OneHotEncoder-signature`@3 (complete) | bypass |
| RET-02 | 1.3.2 | `OneHotEncoder-sparse_output`@1, `OneHotEncoder-sparse`@3 (complete) | 2 | `OneHotEncoder-sparse_output`@1, `OneHotEncoder-sparse`@2 (complete) | `OneHotEncoder-sparse_output`@1, `OneHotEncoder-sparse`@2 (complete) | preprocessing |
| RET-03 | 1.8.0 | `OneHotEncoder-sparse_output`@1 (complete) | 3 | `OneHotEncoder-sparse_output`@1 (complete) | `OneHotEncoder-sparse_output`@1 (complete) | preprocessing |
| RET-04 | 1.8.0 | `OneHotEncoder-sparse_output`@1 (incomplete) | 3 | `OneHotEncoder-sparse_output`@1, `OneHotEncoder-signature`@3 (complete) | `OneHotEncoder-sparse_output`@1, `OneHotEncoder-signature`@3 (complete) | preprocessing |
| RET-05 | 1.3.2 | `AgglomerativeClustering-metric`@4, `AgglomerativeClustering-linkage`@5 (incomplete) | 3 | `AgglomerativeClustering-metric`@1, `AgglomerativeClustering-linkage`@2, `AgglomerativeClustering-signature`@3, `AgglomerativeClustering-affinity`@4 (complete) | `AgglomerativeClustering-metric`@1, `AgglomerativeClustering-linkage`@2, `AgglomerativeClustering-signature`@3, `AgglomerativeClustering-affinity`@4 (complete) | bypass |
| RET-06 | 1.3.2 | `AgglomerativeClustering-metric`@1, `AgglomerativeClustering-linkage`@4 (complete) | 2 | `AgglomerativeClustering-metric`@1, `AgglomerativeClustering-linkage`@3 (complete) | `AgglomerativeClustering-metric`@1, `AgglomerativeClustering-linkage`@3 (complete) | cluster |
| RET-07 | 1.8.0 | `AgglomerativeClustering-signature`@2, `AgglomerativeClustering-metric`@3 (incomplete) | 3 | `AgglomerativeClustering-signature`@1, `AgglomerativeClustering-metric`@2, `AgglomerativeClustering-linkage`@3 (complete) | `AgglomerativeClustering-signature`@1, `AgglomerativeClustering-metric`@2, `AgglomerativeClustering-linkage`@3 (complete) | cluster |
| RET-08 | 1.8.0 | `AgglomerativeClustering-metric`@3 (incomplete) | 3 | `AgglomerativeClustering-metric`@2, `AgglomerativeClustering-linkage`@3 (complete) | `AgglomerativeClustering-metric`@2, `AgglomerativeClustering-linkage`@4 (complete) | metrics |
| RET-09 | 1.8.0 | `mean_squared_error-signature`@2, `root_mean_squared_error-signature`@3 (complete) | 2 | `mean_squared_error-signature`@1, `root_mean_squared_error-signature`@2 (complete) | `mean_squared_error-signature`@1, `root_mean_squared_error-signature`@2 (complete) | metrics |
| RET-10 | 1.3.2 | `mean_squared_error-signature`@1 (complete) | 4 | `mean_squared_error-signature`@1 (complete) | `mean_squared_error-signature`@1 (complete) | metrics |
| RET-11 | 1.8.0 | `root_mean_squared_error-signature`@1 (complete) | 0 | `root_mean_squared_error-signature`@1 (complete) | `root_mean_squared_error-signature`@1 (complete) | bypass |
| RET-12 | 1.8.0 | `mean_absolute_error-signature`@1 (complete) | 2 | `mean_absolute_error-signature`@1 (complete) | `mean_absolute_error-signature`@1 (complete) | metrics |
| RET-13 | 1.8.0 | `OrdinalEncoder-signature`@1 (complete) | 0 | `OrdinalEncoder-signature`@1 (complete) | `OrdinalEncoder-signature`@1 (complete) | bypass |
| RET-14 | 1.8.0 | `KMeans-signature`@1 (complete) | 2 | `KMeans-signature`@1 (complete) | `KMeans-signature`@1 (complete) | bypass |

### Evidence provenance

The following complete sets from B cover the primary migration families. The passage IDs and ranks refer to the named query. Stored source URLs and anchors were validated against all 12 locally cached official pages, verifying declared exact snapshot metadata and section digests. The URLs below use version-series documentation routes (1.3 and 1.8) whose cached page metadata establishes the patch. Current live URL availability was outside this offline run.

| Query | Rank | Passage and source link |
| --- | ---: | --- |
| DEV-04 | 1 | [`sklearn-1.3.2-mean_squared_error-signature`](https://scikit-learn.org/1.3/modules/generated/sklearn.metrics.mean_squared_error.html#sklearn.metrics.mean_squared_error) |
| DEV-03 | 1 | [`sklearn-1.8.0-mean_squared_error-signature`](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.mean_squared_error.html#sklearn.metrics.mean_squared_error) |
| DEV-03 | 2 | [`sklearn-1.8.0-root_mean_squared_error-signature`](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.root_mean_squared_error.html#sklearn.metrics.root_mean_squared_error) |
| RET-01 | 1 | [`sklearn-1.3.2-OneHotEncoder-sparse`](https://scikit-learn.org/1.3/modules/generated/sklearn.preprocessing.OneHotEncoder.html#sklearn.preprocessing.OneHotEncoder) |
| RET-01 | 3 | [`sklearn-1.3.2-OneHotEncoder-signature`](https://scikit-learn.org/1.3/modules/generated/sklearn.preprocessing.OneHotEncoder.html#sklearn.preprocessing.OneHotEncoder) |
| DEV-01 | 1 | [`sklearn-1.8.0-OneHotEncoder-sparse_output`](https://scikit-learn.org/1.8/modules/generated/sklearn.preprocessing.OneHotEncoder.html#sklearn.preprocessing.OneHotEncoder) |
| DEV-01 | 2 | [`sklearn-1.8.0-OneHotEncoder-signature`](https://scikit-learn.org/1.8/modules/generated/sklearn.preprocessing.OneHotEncoder.html#sklearn.preprocessing.OneHotEncoder) |
| RET-05 | 1 | [`sklearn-1.3.2-AgglomerativeClustering-metric`](https://scikit-learn.org/1.3/modules/generated/sklearn.cluster.AgglomerativeClustering.html#sklearn.cluster.AgglomerativeClustering) |
| RET-05 | 2 | [`sklearn-1.3.2-AgglomerativeClustering-linkage`](https://scikit-learn.org/1.3/modules/generated/sklearn.cluster.AgglomerativeClustering.html#sklearn.cluster.AgglomerativeClustering) |
| RET-05 | 3 | [`sklearn-1.3.2-AgglomerativeClustering-signature`](https://scikit-learn.org/1.3/modules/generated/sklearn.cluster.AgglomerativeClustering.html#sklearn.cluster.AgglomerativeClustering) |
| RET-05 | 4 | [`sklearn-1.3.2-AgglomerativeClustering-affinity`](https://scikit-learn.org/1.3/modules/generated/sklearn.cluster.AgglomerativeClustering.html#sklearn.cluster.AgglomerativeClustering) |
| DEV-02 | 1 | [`sklearn-1.8.0-AgglomerativeClustering-signature`](https://scikit-learn.org/1.8/modules/generated/sklearn.cluster.AgglomerativeClustering.html#sklearn.cluster.AgglomerativeClustering) |
| DEV-02 | 2 | [`sklearn-1.8.0-AgglomerativeClustering-metric`](https://scikit-learn.org/1.8/modules/generated/sklearn.cluster.AgglomerativeClustering.html#sklearn.cluster.AgglomerativeClustering) |
| DEV-02 | 3 | [`sklearn-1.8.0-AgglomerativeClustering-linkage`](https://scikit-learn.org/1.8/modules/generated/sklearn.cluster.AgglomerativeClustering.html#sklearn.cluster.AgglomerativeClustering) |

The old MSE signature explicitly permits squared=False for RMSE. The target MSE signature lacks that keyword and the target RMSE signature provides the replacement. The older encoder parameter evidence specifies sparse=False and the target sparse_output description specifies False for dense output. The old and new clustering parameter descriptions cover affinity/metric, Manhattan distance and linkage. Target signatures remain available separately.

### Observed failures and classifier effects

The unfiltered control returned 42 wrong-version passages across 16 reports, and five reports lacked complete exact-target evidence. For DEV-02 the global order was old metric, target signature, target metric, old affinity, old linkage. The required target linkage lost its slot. Restricting candidates to the exact snapshot before top-five selection restores the target signature, metric and linkage at ranks 1, 2 and 3. Filtering a global top five afterwards would leave only the two target passages and lose recall.

Across 18 answerable cases C improved 0, regressed 0 and was unchanged on the frozen metric ordering for 18. One ranking changed (RET-08), where the model predicted metrics for a cluster query. The B and C full orders were:

| Passage ID | B rank | C rank |
| --- | ---: | ---: |
| `sklearn-1.8.0-AgglomerativeClustering-signature` | 1 | 1 |
| `sklearn-1.8.0-AgglomerativeClustering-metric` | 2 | 2 |
| `sklearn-1.8.0-AgglomerativeClustering-linkage` | 3 | 4 |
| `sklearn-1.8.0-root_mean_squared_error-signature` | 4 | 3 |

The classifier promoted unrelated RMSE evidence from fourth to third and moved the required linkage from third to fourth. Required evidence gained: 0. Required evidence lost: 0. The change had no material effect on the frozen metrics. A synthetic ranking test separately demonstrates that a deliberately incorrect module preference preserves alternate candidates, and a controlled cross-version test demonstrates loss when the global top five contains only wrong-version passages. These tests are excluded from the primary evaluation aggregate.

## Latency

Local single-process measurements on Windows 11, Intel64 Family 6 Model 186 Stepping 2, 16 logical CPUs, Python 3.12.14 and SQLite 3.53.1. Warm measurements include five repetitions per each of 18 query reports (90 per variant), with 45 eligible no-symbol requests. The first pass includes one request per query. Cold measurements are single fresh-process invocations on RET-02 and include a request timer and an elapsed subprocess timer. OS caches were retained. These are wall-clock durations from the primary run, not service throughput measurements.

| Variant | Warm p50 (ms) | Warm p95 (ms) | No-symbol p50 (ms) | No-symbol p95 (ms) | First-pass p50 (ms) | First-pass p95 (ms) | Cold request (ms) | Cold process total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1.33 | 2.68 | 1.32 | 1.54 | 1.31 | 10.48 | 2.37 | 390.15 |
| B | 1.89 | 2.51 | 1.56 | 2.18 | 1.94 | 3.02 | 1.93 | 306.14 |
| C | 60.99 | 192.81 | 166.65 | 196.70 | 62.85 | 2411.25 | 2147.95 | 2618.84 |

The primary classifier metadata check took 35.26 ms outside the per-query comparison. C verifies and loads the trusted local artifact on each eligible request. Its first eligible request also includes ML library imports. The repeat evaluation rebuilt the index to identical bytes and reproduced all ranks, predictions, metrics, comparison classifications and safety outcomes exactly. Warm timing varied on the second run as follows.

| Variant | Requests | Warm p50 (ms) | Warm p95 (ms) |
| --- | ---: | ---: | ---: |
| A | 90 | 1.62 | 6.84 |
| B | 90 | 1.45 | 2.49 |
| C | 90 | 71.56 | 200.98 |

## Reproduction and limitations

Run from the project root using Python 3.12 in the existing environment or an environment prepared from the pinned dependencies in the [README](../README.md).

```sh
python -m devresolve_server validate
python -m devresolve_server build
python -m unittest discover -s tests -t . -v
python -m evals.retrieval_eval --lexical-only
python -m evals.retrieval_eval
python -m evals.retrieval_eval --output data/generated/retrieval_evaluation_repeat.json
```

The evaluator verifies the frozen manifest, corpus, dictionary and protocol digests, validates returned evidence against its stored metadata, and writes detailed query results, diagnostics and timings to an ignored generated JSON file. Normal offline retrieval and lexical evaluation require the reviewed corpus and SQLite FTS5. The optional C experiment requires the trusted frozen model with matching metadata and pinned ML dependencies, or the equivalent reproducible private training state specified in the module routing report. Without that artifact the evaluator runs A/B and identifies C as unavailable. Safe normal retrieval never depends on the model.

The small authored suite has repeated evidence families and only six reports per module. Its complete filtered coverage demonstrates the selected scope, and further independent examples are needed to estimate generalization to other user reports, APIs, or versions. The source corpus is deliberately bounded. The latency measurements reflect local filesystem and import costs, and the cached source check establishes stored provenance. Independent end-to-end migration evaluation, answer generation, dense retrieval, and deployment performance remain outside this comparison.

The version-filtered lexical baseline achieves complete evidence and zero wrong-version passages on the frozen development suite. The private supervised experiment adds no measurable evidence benefit and adds CPU cost. Keep B as the reproducible default and retain C as an optional controlled offline experiment.
