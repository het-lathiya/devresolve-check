# Check of the training code on tags

**These are not results about breaking or silent changes.** Every system learned the tags that the scikit-learn
project puts on its own notes. A tag names the kind of work and not its effect on existing code. The numbers show that
the training code works from the text to the score. They say nothing about how well effects can be learned.

Trained on 1506 notes of 0.20 to 1.3 and scored on 214 notes of 1.4 and 1.5.
The test releases were not opened.

| System | Score | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean | Spread |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority | macro-F1 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | no random step |
| tuned-tfidf | macro-F1 | 0.526 | 0.549 | 0.561 | 0.556 | 0.549 | 0.548 | 0.013 |
| frozen-encoder | macro-F1 | 0.485 | 0.479 | 0.466 | 0.488 | 0.515 | 0.487 | 0.018 |
| fine-tuned-encoder | macro-F1 | 0.602 | 0.669 | 0.662 | 0.549 | 0.567 | 0.610 | 0.054 |
| majority | accuracy | 0.430 | 0.430 | 0.430 | 0.430 | 0.430 | 0.430 | no random step |
| tuned-tfidf | accuracy | 0.584 | 0.603 | 0.607 | 0.593 | 0.603 | 0.598 | 0.009 |
| frozen-encoder | accuracy | 0.579 | 0.570 | 0.565 | 0.575 | 0.584 | 0.575 | 0.007 |
| fine-tuned-encoder | accuracy | 0.734 | 0.720 | 0.738 | 0.673 | 0.706 | 0.714 | 0.026 |

Spread is the standard deviation over the seeds. It shows the effect of chance in training. It does not show how much
the scores would move with other notes, and with 214 notes that is several hundredths.

Right answers for each tag, as a mean over the seeds:

| System | api | efficiency | enhancement | feature | fix | major-feature |
| --- | --- | --- | --- | --- | --- | --- |
| majority | 0/31 | 0/20 | 0/40 | 0/25 | 92/92 | 0/6 |
| tuned-tfidf | 24.2/31 | 15.2/20 | 9.6/40 | 10.6/25 | 66.4/92 | 2/6 |
| frozen-encoder | 22.6/31 | 15.2/20 | 14/40 | 4/25 | 64.8/92 | 2.4/6 |
| fine-tuned-encoder | 25.2/31 | 19/20 | 16/40 | 16.8/25 | 75/92 | 0.8/6 |

## The systems

- `majority` always names the most frequent tag.
- `tuned-tfidf` is a logistic regression on word or letter counts. For each seed, 15 settings
  were compared on 5 folds of the training part. Chosen: words-and-pairs with C 10 (1 of 5 seeds), words-and-pairs with C 3 (2 of 5 seeds), words-and-pairs with C 1 (1 of 5 seeds), words with C 3 (1 of 5 seeds).
- `frozen-encoder` keeps the encoder as it is and trains one new layer on its vectors.
  Best epoch for each seed: 18 of 33, 12 of 27, 9 of 24, 10 of 25, 29 of 44.
- `fine-tuned-encoder` trains the encoder and the new layer. Best epoch for each seed:
  3 of 4, 4 of 4, 4 of 4, 2 of 4, 4 of 4. One seed took 377 seconds on average, on 4 threads of a processor.

The encoder is `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0),
revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Its settings were fixed before any score was seen, and they were
not tuned:

| Setting | frozen-encoder | fine-tuned-encoder |
| --- | --- | --- |
| Most epochs, and epochs without a gain | 60, 10 | 4, 2 |
| Rate of the encoder | not trained | 5e-05 |
| Rate of the new layer | 0.01 | 0.001 |

Both use AdamW, batches of 16, at most 128 word pieces, dropout 0.1, class weights,
and a warm-up over the first 10% of the steps.

With fewer training notes, `fine-tuned-encoder` gets more epochs, up to 320 steps in all.

A seed decides the start values, the order of the notes, the dropout, the folds, and which 15% of the training
notes decide when to stop. Near copies always stay together. The encoders therefore learn from fewer notes than
`tuned-tfidf`, which uses all of them after its settings are chosen.

## The rule for the real run

The fine-tuned encoder replaces the simple model only when its mean macro-F1 on the validation part is at least
0.03 higher. On tags the difference is +0.061, so it would replace the simple model here. No choice was
saved from tags. The [study of silent changes](effects-results.md) asked for the same gain, and also for a better score
in at least 4 of 5 seeds.

Repeat: `python -m evals.change_classifier.training --write-results`
