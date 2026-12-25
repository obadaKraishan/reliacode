# The set-up, fixed before the first model call

Everything here was written down and committed in the evening of 24 December 2026 (US Central Time),
before either model saw a headline. Nothing in it was changed after a result was known. The history
of the repository has the time of this file, and the runs in `results/` have the times of the first
calls, in UTC.

## What the models are asked

- **Codebook:** `codebook.yaml`, one variable, the tone about the economy.
  Its content hash is `sha256:67b0a56853171487768c0d79daeb4e0e5b0a6722c5d180cdc4490806916eca44`.
- **Prompt:** the one that reliacode builds from the codebook, one request per headline. Its hash is
  `sha256:f6dbb41726624782c7aedb3e74ae7b28faca5d5a7783d2684d1455dce00142b2`.
- **Headlines:** as they were published, in Dutch, without the date or the name of the medium. Each
  model codes all 6,322 once: the 284 with an agreed tone and the 6,038 others.
- **An answer that cannot be used** is asked for once more. If the second one cannot be used either,
  the code is missing.

## The two models

| Setting | `granite4:3b` | `claude-haiku-5-5` |
|---|---|---|
| Where it runs | on one computer, with Ollama | at Anthropic, through the Message Batches API |
| Temperature | 0 | cannot be set for this model |
| Seed | 20261224 | cannot be set for this model |
| Thinking | none | adaptive, effort `medium` (the model's own default) |
| Longest answer | 50 tokens | 700 tokens, the thinking included |
| Form of the answer | a JSON Schema with the three codes | the same |
| Cost | nothing per token | at most 2.00 US dollars in all |

## The samples

Both are simple random samples with the seed 20261224, and their ids are in `samples.json`.

- **300 of the 6,038 headlines** give the human codes for the prevalence.
- **20 headlines for a test** check that the scripts and the models work. They come from the
  headlines that have no human code in the files, and they are in no figure.

## The figures

1. **The published ones, made again.** Percent agreement and ordinal alpha with the agreed tone for
   one crowd coder, a vote of three and a vote of five crowd coders, one student and a vote of three
   students. Also the alpha of the students' reliability sample.
2. **Each model against the agreed tone** on the 284 headlines: ordinal alpha with its 95% interval
   (2,000 resamples, seed 20261224), percent agreement, and a table of the agreed tone by the
   model's code.
3. **The share of each tone among the 6,038 headlines,** for each model: from the model's codes
   alone, from the 300 human codes alone, from both with PPI++, and from all 6,038 human codes.
4. **Calls, tokens, cost and time** of each model, the second asks and the missing codes.
5. **Two checks on chance.** The figures of the published "one student" for the average of 1,000
   random draws of a student. And the intervals of point 3 for 1,000 other samples of 300: how many
   hold the share from all 6,038 human codes, and how wide they are.

The figures are reported as they come. The study stops, and says so, when more than 2% of a model's
answers cannot be used after the second ask.
