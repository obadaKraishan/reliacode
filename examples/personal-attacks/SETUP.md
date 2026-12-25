# The set-up, fixed before the first model call

Everything here was written down and committed on 25 December 2026, before either model saw a
comment. Nothing in it was changed after a result was known. The history of the repository has the
time of this file, and the ledgers in `results/` have the times of the first calls, in UTC.

## What the models are asked

- **Codebook:** `codebook.yaml`, with two variables: `attack` (yes or no) and `aggression` (four
  levels in order). Its content hash is
  `sha256:a049598d125a6292392b2267f2a57f49560568cfb4d383f7c6bb6135a906565a`.
- **Prompt:** the one that reliacode builds from the codebook with `recipe="per_unit"`. One request
  for each comment asks both questions, because each coder answered both. Its hash is
  `sha256:ab5c4b3b1c8721f74233fc2b996180ba4eb2180c8be7ad9ad2a6c8dcd3a86f13`.
- **Comments:** as the source has them, with line breaks and tabs in the place of the words that the
  source writes for them, and without blank space at both ends. No comment is cut. Each model codes
  each comment of the archive once.
- **An answer that cannot be used** is asked for once more. If the second one cannot be used either,
  the code is missing.

## The two models

Both run on one computer, in a second Ollama that is started for this study only:

```bash
export OLLAMA_HOST=127.0.0.1:11435 OLLAMA_CONTEXT_LENGTH=16384
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1
ollama serve
```

- **It listens on this computer only,** on a port of its own. Ollama's models on the internet are
  switched off, and the script refuses any other address, so no comment leaves the computer.
- **It has one model in memory and answers one request at a time.** Its context of 16,384 tokens
  holds the prompt, the comment and the answers. No comment has more than 10,000 bytes, so none has
  more than 10,000 tokens, and every one fits.
- **It deletes nothing.** Without `OLLAMA_NOPRUNE=1`, Ollama deletes files at its start that belong
  to no model, such as an unfinished download, and both Ollamas share one folder of models.
- **The order:** first `granite4:3b`, then `gpt-oss:20b`. No other program uses a model at the same
  time, so the times are the models' own. If one does, the run stops, and it goes on later from its
  state file.

| Setting | `granite4:3b` | `gpt-oss:20b` |
|---|---|---|
| Temperature | 0 | 0 |
| Seed | 20261225 | 20261225 |
| Reasoning | none | effort `low` |
| Longest answer | 100 tokens | 2,000 tokens, the reasoning included |
| Context | 16,384 tokens | 16,384 tokens |
| Form of the answer | a JSON Schema with the codes of both variables | the same |
| Cost | nothing per token | nothing per token |

## The samples

All are simple random samples, drawn one after the other with the seed 20261225 from the 115,864
comments in the order of their revision ids. `samples.json` has our own numbers, and one hash over
each list of revision ids.

- **6,000 comments** are the archive. They are numbered in the order of the draw. One of them is
  empty: it stays in the archive, it is not sent to a model, and its code counts as missing.
  Comments with the same text stay in too.
- **300 of the 6,000** give the human codes for the prevalence.
- **20 other comments** test that the scripts and the models work. They are in no figure. For
  `gpt-oss:20b`, they are also asked at the model's own effort, to see that the setting has an
  effect.

Before each run, the five longest comments of the archive are sent once, to see that the server
takes them. These answers are dropped.

## The human standards

- **Attack: the vote.** A comment is an attack when more than half of its coders marked one.
- **Aggression: the middle level.** The coders chose one of seven points. The friendly points count
  as neutral, which is `none`. One, two and three minus signs are `slight`, `clear` and `very`. A
  comment gets the middle level of its coders, and the lower one when two are in the middle.

The same two rules give the standard of a group of coders, or of all coders but one.

## The figures

`figures.py` computes them. It was written before the first call too, and tried with invented
answers.

1. **People, on all 115,864 comments.** Alpha over all codes with its 95% interval (1,000
   resamples), and alpha for each kind of sample, for both questions. For the aggression also
   without the order of the levels, and with all seven points. What the two standards give. One
   coder, drawn at random, against the standard of the others. One, three and five coders against
   ten others, on the comments with 15 coders or more, and five against five others, on those with
   ten or more. Each of these comparisons is the average of five draws.
2. **Each model against the standards, on the archive.** Percent agreement, alpha with its 95%
   interval (2,000 resamples, seed 20261225) and a table of the standard by the model's code. For
   the aggression also alpha without the order. Beside them, on the same comments: one coder
   against the others (the average of 50 draws), and a coder who never sees an attack or any
   aggression.
3. **The two models against each other,** for both questions: percent agreement, and alpha with its
   interval.
4. **The share of attacks in the archive,** for each model: from the model's codes alone, from the
   300 human codes alone, from both with PPI++, and from the vote on all 6,000 comments. The same
   for 1,000 other samples of 300: how many intervals hold the share from all votes, and how wide
   they are. The shares of the four levels are in the supplement of the methods text only.
5. **An attack without aggression.** How often `attack` and `none` stand together: in each model's
   codes, in the codes of the single coders, and in the two standards.
6. **Missing codes,** by the vote and by the middle level.
7. **Calls, tokens, cost, time and memory** of each model. The time is the sum of the calls, without
   the pauses after a stop.

The figures are reported as they come. The study stops, and says so, when more than 2% of a model's
comments have no code after the second ask.
