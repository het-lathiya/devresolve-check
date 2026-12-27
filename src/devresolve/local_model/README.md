# A small local language model

An optional tool for two studies. The product does not use it and never needs it.

## The choice, written before any answer of a model was seen

**Qwen2.5-0.5B-Instruct**, at the revision in [model.json](model.json).

| Question | Answer |
|---|---|
| Licence | Apache-2.0. The model repository says it in its card and holds the full text in its file `LICENSE`, which is downloaded and checked too |
| Fits this computer | 494 million parameters in one safetensors file of 988 MB, about 2 GB as 32-bit numbers. The computer has 15.7 GB of memory, of which 2 to 3 GB are free |
| Runs on the processor | Yes. This processor has no fast 16-bit arithmetic, so 16-bit numbers would save memory and lose speed. If 2 GB are not free, the weights of the linear layers become 8-bit whole numbers |
| Own code of the model | None. The network is a part of the transformers library |
| Suits the task | Its card names structured answers such as JSON as a trained skill. Both jobs ask for JSON |

Looked at and not chosen:

- **Qwen3-0.6B** (Apache-2.0): 20 % more memory, and it writes long thoughts before the answer unless that is turned off.
- **SmolLM2-360M-Instruct** (Apache-2.0): fits more easily, but is smaller. It is the replacement if 0.5 billion
  parameters do not fit.
- **Qwen3.5-0.8B** (Apache-2.0): reads pictures too, and needs about 3.5 GB as 32-bit numbers.
- **Granite 4.0 1B** (Apache-2.0): needs more than 6 GB as 32-bit numbers.

A model of this size is the weakest useful one. A poor result says something about this model with these prompts on
this computer, and nothing about larger models.

## What a trial on training notes changed

- **8-bit numbers were rejected.** They were about five times faster, but the model then ignored its instructions. The
  same request with 32-bit numbers gave the right answer, so the fault was in the numbers and not in the request.
- **One change for each note.** With a list of changes the model often went on without an end. The key `class` was
  read as a class of Python, so it is called `kind` now.

- **No example without a change.** With one, the model answered "no change" for most notes that state one. Without it,
  it matched 6 of 13 records of the rules on nine training notes, against 3 of 13 with it, and it still invents some.
- **The example of the search is about an invented engine.** With real settings in the example the model copied them word
  for word, so a find would have come from the example.

- **One flat input for each step.** The model could not close nested JSON with many settings. In a step it now writes
  the settings beside the name of the tool, and code builds the input.

All of this was seen on training notes and toy pairs, before a validation note or a study pair was asked.

## How it works

| File | What it does |
|---|---|
| `weights.py` | downloads the pinned files once, compares the hash of every file before each start, and blocks the network of the process |
| `writer.py` | the only file that needs torch. Messages go in, text comes out, always with the likeliest next word |
| `reading.py` | turns the short answer about a note into records. The checks of `src/devresolve/extraction` then empty every field that the note does not prove |
| `proposing.py` | turns the short answer about inputs into a step of the search loop. The loop checks it again |
| `prompts.py`, `prompts/` | the prompts with their hashes. They were written on training notes and on toy pairs |

**What the model cannot do.** It returns text and has no tool. Code reads one JSON object from it. An answer has no
field for code, a path or a comparison rule, and an unknown field refuses the whole answer. The words of a note or of
the evidence go into the part of the user only, and control marks of the chat form in them are read as plain text.
Whether two results differ is decided by the verifier alone.

**What a hostile text can still do.** It can make the model miss a change. In the scored run this happened with 3 of 5
authored notes. Nothing that such a text asked for was accepted.

## Commands

```text
python -c "from devresolve.local_model.weights import fetch; fetch()"       once, about 1 GB, needs the network
python -m unittest discover -s tests -t . -p test_local_model.py            with the Python of the environment
python -m evals.extraction.local_model freeze | run | score
python -m evals.search_study.local_model freeze | run | score
```

The environment `.local/envs/retrieval` of the retrieval study already holds the packages of
[requirements.txt](requirements.txt). Without it the tests of the real model are skipped, and all others run.

The results stand in [the release-note study](../../../evals/extraction/results.md) and in
[the search study](../../../evals/search_study/results.md).
