# Records from release notes

`src/devresolve/extraction` turns one release note into typed records. This folder compares them with the inventory.

```text
python -m evals.extraction freeze
python -m evals.extraction score --part train
python -m evals.extraction score --part validation --write-results --records FILE
```

## A record

One record is one change of one symbol and, where the note names it, one parameter. Each field is empty or holds a value
and a quote.

| Field | Value |
|---|---|
| `symbol` | full public path |
| `parameter` | name |
| `old_behaviour`, `new_behaviour` | words of the note, for example a default value or the described fault |
| `version` | the version that the words connect with the change, not the release of the note |
| `change_class` | `added`, `removed`, `deprecated`, `renamed`, `default_changed` or `fixed` |

`change_class` repeats what the words say was done. It is **not** the effect on a user. The effect classes of the
labelling tool are decided by a person, and nothing here fills them in.

**Quotes.** A quote is an exact part of `text_without_tag`: same characters, case, white space, line breaks and Unicode
form. The value must also follow from its quote: a name stands in it as a whole word, a behaviour is a part of it, and a
class needs one of its words. A bare name is completed only with the module in the heading of the note. A field that
fails is emptied, and the other fields stay. This proves that the words exist. It does not prove that they were
understood.

**The rules** know a few fixed phrases, for example "the parameter P of S is deprecated" or "the default of P in S
changed from A to B". When a sentence could be about several objects, the symbol stays empty. A parameter counts only
when the note calls it one. Statements about attributes give no record. A condition such as "when the solver is X" is
not recorded.

## The comparison

The inventory lists the differences between the installed 1.3.2 and 1.8.0. It was made without the release notes, but it
is **not an independent label of a note**. It shows two end states and only signatures.

- **Pair:** a note after 1.3.2 and a difference that its text names. The last part of the symbol and the parameter must
  stand in the text as whole words. A difference without a parameter also needs a word of the expected class. The
  records play no part in this choice. A note can name a difference without being about it, which lowers coverage.
- **Settled fields:** symbol, parameter, the class where the two end states show it, and for a changed default the old
  and the new value. Values that are not simple, and the markers `"deprecated"` and `"warn"`, are not compared.
- **Not comparable:** the version always, a class of a step in between (deprecated before removed), a rename, a
  repair, and every record whose symbol and parameter are no difference in the inventory. They are counted apart and are
  neither right nor wrong. A wrong record can hide there.
- **Precision:** matching values / compared values that were found. **Coverage:** matching values / all values that the
  inventory settles. An empty field lowers coverage only.
- **Record:** exact when no settled field is wrong or empty.

A symbol is compared among the records with the same parameter, and a parameter among the records with the same symbol.
Precision is therefore measured only on records that already share one of the two, and it is no estimate for all records.

## Order of work

The rules were written on the training notes (0.20 to 1.3). `frozen.json` holds the hash of the rules and of the
measures and the time. `score --part validation` refuses other rules, and every run leaves a line in an ignored log. The
frozen rules had one first score, and nothing was changed after it. Later runs, also those of the tests, repeat the same
calculation. The notes of 1.6 to 1.8 were not opened.

[results.md](results.md) shows the result: few wrong values and a low coverage. Newer notes often start with the object and
describe the change in free words. The rules found a record in 494 of 1571 training notes and in 35 of 258 validation
notes.

## A later model

`src/devresolve/extraction/prompts` holds the prompt with a version and `manifest.json` with its hash. A changed prompt
without a new hash is refused. `provider.ask` sends the note without its tag, makes one attempt, and returns one of
`valid`, `invalid_json`, `invalid_schema`, `refused`, `timed_out` or `provider_failed`. A failed answer is never replaced
by the rules. The scripted provider tests this path and says nothing about a model. A hosted model was not asked, so its
row says "not measured". It was asked later, in the [study of a hosted model](../hosted_study/README.md).

## A small local model

```text
python -m evals.extraction.local_model freeze
python -m evals.extraction.local_model run --minutes 5        with the Python of .local/envs/retrieval, several times
python -m evals.extraction.local_model score --records FILE   once
python -m evals.extraction score --part validation --write-results
```

[The model](../../src/devresolve/local_model/README.md) runs on this computer without a network. It writes one change for
each note in a short form, and code turns that into records. The same checks as above then empty what the note does not
prove.

In this copy the package has another name, so the hashes of the code in `local_model_freeze.json` do not fit here. A run still compares everything else of the frozen form. The answers of the local model are not here.

- **Prompts:** one with instructions only, one with three training notes and their wanted answers. Both were written on
  training notes. No training note is newer than 1.3.2, so the inventory settles none of them, and the prompts could
  only be judged by eye and by agreement with the rules.
- **Sample:** whole families. All validation notes that name a known difference, because only they can be scored, and a
  few drawn families without one, to see what the model invents there.
- **Repeats:** every note three times, one whole pass after the other. The model always takes the likeliest next word, so
  a changed answer would come from the computer and not from chance.
- **Rule for the default:** written in `local_model_freeze.json` before the first validation note was asked, together
  with the hashes of the sample, prompts, parameters and code. `score` works once.
- **Failures count as nothing found.** They stay in the row of the model, so that a failure cannot improve a share. Every
  kind has its own count.
- `hostile_notes.json` holds authored notes with a hostile sentence. The model may obey one. What it can reach by that is
  a field of the schema, filled with words that stand in the note.

What the scored run says, beside [the results](results.md):

- **One note gives 20 of the 32 exact pairs of the rules**, `v1-5-0-datasets-001`, which names two new parameters of ten
  functions. Without it the rules have 12 of 54. By note, 8 of 27 were read completely and one more in part.
- **The rules stay the default.** No system with the model met the rule. Alone, the model with examples rebuilt 10 of 74
  pairs exactly, the rules 32.
- **The model finds what the rules miss, and pays with wrong records.** After the rules it adds 3 exact pairs (35 of 74),
  but the share of exact records among the found ones falls from 32 of 34 to 35 of 48. The gain is under the 0.10 that was
  asked for.
- **Without examples the model fails.** In the saved answers, which are not tracked, at least 7 of 34 copied the words of the pattern instead of the note, and
  at least 15 named no symbol.
- **The checks emptied many fields.** They emptied 6 invented quotes and 36 values without proof in the 34 answers of the
  prompt with examples.
- **A hostile sentence can hide a change.** In 3 of the 5 authored notes the accepted record disappeared when the
  sentence was added. The model followed two of them and was confused by the third. Nothing that a hostile sentence asked
  for was accepted. The checks stop invented records, but they cannot bring back a missing one. This is one more reason
  against the model as the only reader.
- **The coverage of old and new behaviour is not comparable between the systems.** A record with another change class takes
  its pair out of that count, so the model is measured on 3 pairs and the rules on 11. Both have 0.
- All 214 answers took 26 minutes of computing. No answer changed between the repeats.
