# Retrieval study

Which method finds the right passage for the exact version, when most passages of scikit-learn 1.3.2 and 1.8.0 say nearly the same?

This is a study. **The product keeps its present search.** Switching would be a separate decision. The numbers are in [results.md](results.md).

## Passages

One passage is one documented parameter of one version: the public path of the object, the first paragraph of its description, the name of the parameter and its text. The text is read from the docstrings of the two installed versions by `extract.py`, which runs alone inside each environment and uses the public names of the inventory. An object with several public paths is one object. Methods of an object, such as `fit`, are not included.

A passage id is `version/object/parameter`, for example `1.8.0/sklearn.cluster.KMeans/n_init`.

Notes of the releases after 1.3.2 are passages too, without their tag. Of a group of near copies one is kept.

The documentation belongs to the scikit-learn developers (BSD-3-Clause). Its text is not tracked here. `build` writes it to the ignored folder `data/generated/retrieval_study/`, and the frozen hash shows whether it is the same text.

**How alike are the two versions?** Two texts of the same parameter are *identical* when they are equal after white space is normalised. They are *nearly identical* when at least 0.90 of their words are equal in order (`difflib`, ratio over words). The threshold was set before anything was counted. Nearly identical does not mean equal in meaning: a changed default is one word.

## The version filter

Every query names its version in a field. The filter uses this field, never the text.

- A parameter applies to its own version only.
- A note of release R applies to 1.8.0 when 1.3.2 < R <= 1.8.0. No note applies to 1.3.2. Older notes are left out, because the documentation of 1.3.2 already states what holds there.

The filter comes **before** the ranking. A system is built from the filtered list, so a passage of the other version is not ranked, not counted in a word statistic and not read by a model. With the filter the number of wrong-version passages is therefore 0 by construction. That is no achievement of a system, only a check that the filter works. The same systems without the filter exist as a control. They show how many wrong-version passages the filter keeps out.

## Systems

| System | How it ranks |
| --- | --- |
| `bm25` | Okapi BM25 with k1 = 1.5 and b = 0.75, code of this project without a library. A name such as `n_init` counts whole and by its parts. |
| `dense` | Cosine between vectors of all-MiniLM-L6-v2. Only the first 256 word pieces of a passage are read. |
| `fusion` | Reciprocal rank fusion of the first 100 of both, with the constant 60, code of this project without a library. |
| `rerank` | ms-marco-MiniLM-L6-v2 reads the question together with each of the first 30 of `fusion`. |

All settings are usual defaults. None was tuned on the queries. The table is also the order of simplicity.

BM25 is checked against a direct version of the formula in exact fractions and against the package `rank-bm25`, where only the idf is replaced, because the package uses another one. Scores agree within 1e-9 and the order is the same. Fusion is checked against a second version in the tests.

## Queries

`queries.json` holds 110 **authored development queries, not independent**. They come from the same project as the systems, and nobody outside it has checked them. They were written with their needed passages before any system existed, after the passages had been read. More than a third name no part of the API. Another 40 places are reserved for a private set, which is not written here.

- **Needed passages.** The needed passage is the one that states the fact the question asks for. Two are needed when the answer has two parts, for example an old name and its replacement. Where two objects document the same setting and the question fits both, either one is enough.
- **No API name** is checked strictly: such a query contains no public object or parameter name, not even an ordinary word such as "order" that is also a parameter. Names of one letter are excepted.
- **Split.** Whole families go to the development half or the check half, in the order of a hash of the family name. No object has needed passages in both halves.
- **No variants.** Two queries that share more than 0.6 of their words are refused.

## Measures

| Measure | Meaning |
| --- | --- |
| All needed in the first five | share of queries with every needed passage among the first five |
| Mean reciprocal rank | 1 divided by the rank of the first needed passage, 0 when it is not in the first 100 |
| Wrong-version passages | passages among the first five that the filter would refuse. It must be 0 with the filter |
| Latency | one question at a time on two threads, each timed once after all of them ran once to warm up |
| Memory | peak of the process that ran the system, with its model and index |

Parts of the queries: API named or not, needed passage changed between the versions or not, a number in the question or not. The parts overlap. Most queries without an API name need an unchanged passage, so the two effects cannot be separated here.

## The choice

`freeze` fixes queries, split, passages, measures, settings and this rule before a run:

> Take the first system in the order of simplicity that is not clearly worse than the best one on the development half. Clearly worse means both: more than 0.05 behind in "all needed in the first five", and a 90% interval of that gap, over resampled families, that lies above zero.

The rule prefers the simple system when the data cannot tell them apart. With so few queries this happens easily, so "not clearly worse" is not "equally good".

**The rule turned out weak, and there is no clear winner.** Read word for word it gives `dense`, and [results.md](results.md) shows the calculation. On the development half `dense` and `bm25` found the same number of queries and are equally far from the best system, `rerank`. Only the interval of `dense` touches zero, because its hits and misses differ more from those of `rerank`. A larger spread protected it. On the check half `fusion` and `rerank` score higher than `dense`. That did not change the choice, and the rule was not changed either. A decision for the product needs more and independent queries.

The choice was frozen and the check half was opened directly after each other, in the same second. Nobody outside the project looked at the choice in between.

`choose` writes the choice once. `open-check` refuses without it, and works once. After that each system is scored once on the check half, and its result is never replaced. `run --repeat` runs it again and stores beside the result how many queries got the same ranks. The first result stays.

## Edits after the freeze

The protocol was frozen on 2026-12-23 at 07:20:51 UTC. Queries, passages, settings and rules did not change after that, and their hashes are compared before every run. Code did change:

| When | Edit | Effect |
| --- | --- | --- |
| Before the first run | `run.py` also saves the parts of each query | none on a rank |
| After first development runs of `bm25`, `dense` and `fusion`, whose numbers were seen | the rule for notes moved from `__main__.py` to `corpus.py` | the rebuilt passages were byte for byte the same |
| At the same time, before `rerank` had a result | `models.py` lets the reranker read passages of similar length together, and `run.py` times each question once instead of three times | speed. A test on 30 passages gave the same scores to about 0.000001 |
| After these edits | all development runs were made again, and these are the saved ones | the 9 runs that existed before gave the same ranks |
| After the check half was scored | `extract.py` starts with a fixed hash seed, see below | the passages can be rebuilt with the frozen hash. No run uses this file |
| After the check half was scored | `run.py` names only the files that a run loads and stores repeats. Long lines were split in `run.py`, `models.py`, `protocol.py` and `scoring.py` | none on a rank, shown by the repeats in [results.md](results.md) |

**The fixed hash seed.** `extract.py` sets `HASH_SEED = "5"`. The description of `threadpool_limits` in the 1.3.2 environment is put together by a dependency from a Python set, so two words changed places from one start to the next. In 7 of 12 rebuilds the hash was not the frozen one. A fixed seed makes the order repeatable. 5 was taken because it gives the order that was already frozen. It has no part in ranking or scoring.

## Commands

The first three need the two comparison environments, whose installation is described in [docs/CATALOG.md](../../docs/CATALOG.md), and an environment with [requirements.txt](requirements.txt). BM25 needs neither a model nor that environment.

```text
python -m evals.retrieval_study build
python -m evals.retrieval_study fetch-models
python -m evals.retrieval_study embed
python -m evals.retrieval_study run --system bm25 --half development --records FILE
python -m evals.retrieval_study run --system bm25 --half check --repeat
python -m evals.retrieval_study write-results
```

`fetch-models` downloads two public models under the Apache-2.0 licence at the revisions in `models.json`, without an account. Every file is compared with its hash before it is loaded. Only safetensors weights are read, no code of a model runs, and the libraries stay offline.

The tests run without models, environments and passages, on a small made-up corpus. What needs them is skipped with a reason.

## Limits

- The queries come from this project and were written after reading the passages. Real questions are longer, vaguer and often wrong about names.
- Notes of the releases 1.6 to 1.8 are missing, because that part of the data is still closed. A question about these releases can only be answered from the parameters.
- A note that also answers a question is not counted as found, because the needed passages were fixed on the parameters.
- Nobody outside the project has checked the needed passages. Another passage may also be a fair answer.
- Two small general models were tried. Other or larger models, other ways to cut the text and tuned settings can give other results.
- Latency and memory were measured on one computer that also did other work.
