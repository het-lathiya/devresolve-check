# Training a small encoder on release notes

This folder holds the training code behind two results: a check on tags, which you can repeat, and the [silent change study](effects-results.md), which you cannot. No trained model is part of `devresolve check`.

**The question of the study:** does the text of a scikit-learn release note tell that a change is silent, so that old code still runs without a new error or warning and gives another result? **The answer was not useful enough.** [The results](../../RESULTS.md#silent-changes-from-release-notes) have the numbers.

## What is here

| File | What it does |
| --- | --- |
| `encoder.py` | The training loop in plain PyTorch: batches with a mask, a loss weighted by class, AdamW, warm-up, dropout, early stopping, and a checkpoint after every epoch |
| `training.py` | Compares four systems with the same notes and five seeds: the largest class, tuned word counts, the encoder as it is with one new layer, and the fine-tuned encoder |
| `models.py` | The simple models and the fixed keyword rules |
| `scoring.py` | Macro-F1, accuracy, Brier score and calibration error |
| `silent.py` | The rule of the silent change study: two classes, one choice on the validation notes, one score on the test notes |
| [LABELLING.md](LABELLING.md) | What the five classes mean |
| [training-results.md](training-results.md) | The check on tags |
| [effects-results.md](effects-results.md) | The silent change study. `effects-results.json` holds the same totals |

**What is not here:** the labels and the tool that a person labelled with. The labels are private. **So nobody can count the numbers of the silent change study again without them**, and `silent.py` is here to be read and not to be run. The notes themselves are in [`data/changelog`](../../data/changelog/README.md).

## Check the training code

The scikit-learn project puts tags such as `Fix` or `API Change` on its notes. The check learns these tags. **A tag is not an effect**, so it shows that the code works from the text to the score and nothing about silent changes. It reads the training and the validation notes and never the test notes.

In the environment of the [README](../../README.md#repeat-the-numbers), with scikit-learn 1.8.0 added:

```sh
python -m pip install -r requirements-ml.txt
python -m evals.change_classifier.training --system tuned-tfidf --seed 0
```

The macro-F1 of this seed was 0.526. `--system majority` works in the same way.

## With the encoder

`frozen-encoder` and `fine-tuned-encoder` need PyTorch, an environment of their own and a model file of about 100 MB. The model is `all-MiniLM-L6-v2` (Apache-2.0). `evals/retrieval_study/models.json` pins its revision and the hash of every file, and a file with another hash is refused.

```sh
python3.12 -m venv .local/envs/retrieval
.local/envs/retrieval/bin/python -m pip install --only-binary :all: --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
.local/envs/retrieval/bin/python -m pip install --only-binary :all: -r evals/retrieval_study/requirements.txt
.local/envs/retrieval/bin/python -m pip install --no-deps -e .
python -c "from evals.retrieval_study.models import fetch; fetch(roles=['embedder'])"
python -m evals.change_classifier.training --system fine-tuned-encoder --seed 0 --torch-python .local/envs/retrieval/bin/python
```

On Windows the folder is `Scripts` in place of `bin`, and `--torch-python` can be left out. The fourth line makes this package visible there and leaves the versions of the study alone. The fifth downloads the model from Hugging Face without an account. One seed took about six minutes on four threads of a processor. A stopped command continues where it stopped.

## Limits

- With few labels one note moves a score a lot. Read the counts and not only the shares.
- The settings of the encoder were fixed and not tuned. The word counts were tuned, so the comparison is in their favour.
- A note says what its author thought worth saying. The real effect can differ.
