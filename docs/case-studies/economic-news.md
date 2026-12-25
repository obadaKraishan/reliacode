# Tone of economic news

This page takes real data through every step of reliacode. Two language models, a small free one
and a hosted one, code the tone of 6,322 Dutch headlines about the economy. People coded the same
headlines before, so you can see how well the models do, what they cost, and which of their
figures you can trust.

Say you have an archive of headlines, and you want to know how much of the news about the economy
is negative, neutral or positive. Can a language model do the coding? That is two questions:

1. Does the model code a headline as well as a person does?
2. Do its codes give the right share of each tone in the whole archive?

## In short

- **Claude Haiku 5.5 codes about as well as one crowd coder.** Its alpha with the tone that the
  authors of the data agreed on is 0.76, with a 95% interval of [0.70, 0.81]. One crowd coder
  reaches 0.75, and one trained student 0.80. The small model, `granite4:3b`, reaches 0.61 [0.52,
  0.70].
- **Counting a model's codes gives the wrong shares.** The model that codes better is even further
  off: Claude Haiku 5.5 finds 56.5% neutral headlines, where the human codes say 44.3%.
  `granite4:3b` finds 41.1% negative ones, where they say 32.7%.
- **300 human codes put this right.** PPI++ uses them to correct each model's shares. Every
  corrected share is within 3 points of the one from all human codes, and every interval holds it.
  The gain over the 300 codes alone is modest: with Claude Haiku 5.5, the intervals are 11% to 26%
  narrower.
- **It costs little.** Claude Haiku 5.5 took 10 minutes and 0.18 US dollars. `granite4:3b` took 14
  minutes on a fast Mac, and it is free.

## The data

The headlines and the human codes come from van Atteveldt, van der Velden and Boukes (2021), who
compared ways to measure the tone of Dutch news about the economy. The authors [published
both](https://github.com/vanatteveldt/ecosent) under the MIT License. The headlines are from 2015,
and each has one of three tones: negative, neutral or positive. This page uses two sets of them:

- **284 headlines with an agreed tone.** The three authors coded them, discussed every
  disagreement and left out the headlines that stayed ambiguous. This tone is the standard for the
  first question.
- **6,038 headlines with one student's code.** The students were trained for the task, and each
  headline was coded by one of them. This page calls these codes the student's. The headlines are
  the archive of the second question.

Some headlines read the same: 77 texts occur more than once, and 7 of the 6,038 headlines have the
same text as one of the 284. They stay in, as in the authors' files.

For the 284 headlines, the files also hold the codes of crowd coders and of several students. The
paper reports how well these people agree with the agreed tone, and reliacode gives the same
figures. The brackets hold the figures in the paper:

| Who coded | Headlines | Agreement (in the paper) | Alpha (in the paper) |
| --- | --- | --- | --- |
| One crowd coder | 284 | 71.9% (72%) | 0.752 (0.75) |
| Vote of three crowd coders | 284 | 76.9% (77%) | 0.807 (0.81) |
| Vote of five crowd coders | 284 | 76.8% (77%) | 0.814 (0.81) |
| One student | 280 | 81.8% (82%) | 0.816 (0.82) |
| Vote of three students | 107 | 87.9% (88%) | 0.900 (0.90) |

[Alpha](../reliability.md) is Krippendorff's alpha for codes with an order. It is 1 when two
coders always agree, and 0 when they agree no more often than chance would make them.

One published figure cannot be matched exactly. The paper gives an alpha of 0.80 for the students
among each other, on 148 headlines. The public file has 154 headlines that two or more students
coded, and their alpha is 0.795 [0.732, 0.845].

## 1. Fix the set-up first

If you change a codebook until the model does well on your test headlines, the figures for these
headlines come out too good. So the codebook, the settings, the samples and the list of figures
were [written down and published](../../examples/economic-news/SETUP.md) before either model saw a
headline. Nothing in them was changed after that.

The [codebook](../../examples/economic-news/codebook.yaml) has one variable, `tone`, with three
codes in order. It follows the instructions that the authors gave their crowd coders. It is in
English, with invented examples, and the headlines stay in Dutch. This is one of the three codes:

```yaml
- code: neutral
  level: 0
  definition: >
    The headline states a fact without saying whether it is good or bad,
    holds good and bad news together, or leaves open which of the two it is.
  examples:
    - text: Average house costs 240,000 euros
      note: The headline does not say whether that is high or low.
    - text: Exports pick up, but shops stay empty
      note: Good and bad news together.
```

## 2. Let the models code the headlines

The code on this page runs in a copy of the repository, once a script has fetched the headlines.
[Run it again](#run-it-again) has the commands. Start `uv run python` there and read the codebook
and the headlines:

```python
import csv
from pathlib import Path

import reliacode

study = Path("examples/economic-news")
codebook = reliacode.load_codebook(study / "codebook.yaml")

source = study / "data/data/intermediate/sentences_ml.csv"
with source.open(encoding="utf-8", newline="") as file:
    headlines = {row["id"]: row["headline"] for row in csv.DictReader(file)}
```

**`granite4:3b`** is a small, free model by IBM. It runs on your own computer with
[Ollama](https://ollama.com). For the study, it took 14 minutes on a fast Mac:

```python
granite = reliacode.OpenAICompatibleBackend(
    "http://localhost:11434/v1",
    "granite4:3b",
    temperature=0,
    seed=20261224,
    max_tokens=50,
    timeout=300,
)
local = reliacode.code(codebook, headlines, backend=granite)
```

**Claude Haiku 5.5** is a hosted model by Anthropic. reliacode ships no prices, so you write down
the ones you read. These are Anthropic's, for a million tokens:

```python
prices = reliacode.PriceTable(
    currency="USD",
    read_on="2026-12-24",
    prices={
        "claude-haiku-5-5": reliacode.ModelPrice(
            input_per_million=0.10,
            output_per_million=0.50,
            cache_write_1h_per_million=0.20,
            cache_read_per_million=0.01,
            batch_discount=0.5,
        )
    },
)
```

**The next lines cost money,** and they need an API key. They also send the headlines to
Anthropic. These are public, but read [Privacy](../privacy.md) before you send texts of your own.
All requests go as one batch, which costs half as much as sending them one by one:

```python
haiku = reliacode.AnthropicBackend(
    "claude-haiku-5-5",
    thinking={"type": "adaptive"},
    effort="medium",
    max_tokens=700,
    cache="1h",
)
ledger = reliacode.Ledger("haiku-ledger.jsonl", prices=prices)
batch = reliacode.code_in_batches(
    codebook, headlines, backend=haiku, state="haiku-state.json", ledger=ledger
)
```

This model may think before it answers, which is its own default. `granite4:3b` answers at once.
Both models first coded 20 other headlines, to see that everything works and what a call costs.

**You can go on without asking a model.** These lines read the study's own run and its ledger from
the repository. They use the `prices` from above:

```python
import gzip

saved = study / "results" / "claude-haiku-5-5"
record = gzip.decompress((saved / "run.json.gz").read_bytes())
batch = reliacode.BatchRun.model_validate_json(record)

lines = gzip.decompress((saved / "ledger.jsonl.gz").read_bytes())
Path("saved-ledger.jsonl").write_bytes(lines)
ledger = reliacode.Ledger("saved-ledger.jsonl", prices=prices)
```

This is what the two runs took, without the 20 headlines of the test:

|  | granite4:3b | Claude Haiku 5.5 |
| --- | --- | --- |
| Headlines | 6,322 | 6,322 |
| Calls | 6,322 | 6,322 |
| Asked a second time | 0 | 0 |
| Without a code | 0 | 0 |
| Input tokens | 4,456,643 | 7,596,334 |
| of these, from the cache | 4,330,805 | 7,377,774 |
| Output tokens | 44,254 | 544,423 |
| Cost in US dollars | 0.00 | 0.18 |
| Minutes | 14 | 10 |

`granite4:3b` ran on a Mac Studio (M5 Max), and another computer can need much longer. Every
answer of both models could be used at the first try. Most input tokens came from a cache, because
the codebook is the same in every request. At Anthropic, a token from the cache costs a tenth of a
new one.

## 3. Compare each model with the agreed tone

The first question needs the agreed tone and the model's codes for the 284 headlines:

```python
def as_rows(coder, tones):
    return [
        {"unit": unit, "coder": coder, "variable": "tone", "value": tone}
        for unit, tone in tones.items()
    ]


with open(study / "human_codes.csv", encoding="utf-8", newline="") as file:
    people = list(csv.DictReader(file))

agreed = {row["id"]: row["tone"] for row in people if row["set"] == "agreed"}

codes = reliacode.read_codes(codebook, as_rows("the agreed tone", agreed), run=batch.run)
reliability = reliacode.variable_reliability(
    codebook, codes, "tone", coders=["the agreed tone", "model"], seed=20261224
)
alpha = reliability.alpha
print(f"alpha {alpha.value:.2f} [{alpha.interval.low:.2f}, {alpha.interval.high:.2f}]")
```

```text
alpha 0.76 [0.70, 0.81]
```

With `run=local`, the same lines give the figures of `granite4:3b`. Here are both models beside
the people:

| Who coded | Headlines | Agreement | Alpha [95% interval] |
| --- | --- | --- | --- |
| One crowd coder, on average | 284 | 72% | 0.75 |
| One student, on average | 280 | 79% | 0.80 |
| granite4:3b | 284 | 71% | 0.61 [0.52, 0.70] |
| Claude Haiku 5.5 | 284 | 76% | 0.76 [0.70, 0.81] |

Claude Haiku 5.5 does about as well as one crowd coder. One student does a little better, but the
interval of Claude Haiku 5.5 holds that figure too. `granite4:3b` does worse than both. Still, it
does better than the best machine-learning model in the paper, which learned from the students'
codes and reached 0.50. The best dictionary reached 0.34.

The next table shows what kind of mistakes the models make:

| Model | Agreed tone | Coded negative | Coded neutral | Coded positive |
| --- | --- | --- | --- | --- |
| granite4:3b | negative | 80 | 14 | 5 |
| granite4:3b | neutral | 29 | 79 | 4 |
| granite4:3b | positive | 9 | 22 | 42 |
| Claude Haiku 5.5 | negative | 64 | 34 | 1 |
| Claude Haiku 5.5 | neutral | 4 | 102 | 6 |
| Claude Haiku 5.5 | positive | 0 | 23 | 50 |

`granite4:3b` is quick to see bad news: it coded 29 of the 112 neutral headlines as negative.
Claude Haiku 5.5 is careful. It differs from the agreed tone on 68 headlines, and 57 of these are
negative or positive ones that it coded as neutral. It gave the opposite tone once, and
`granite4:3b` did so 14 times.

## 4. Count the tones in the archive

The second question is about the 6,038 headlines. In a real study, nobody would have coded all of
them. But you can have people code a few hundred. So this study draws 300 of the headlines at
random and takes the student's codes of these 300 only. That gives three ways to estimate the
share of each tone:

- **The model alone:** count the model's codes.
- **The 300 alone:** count the human codes in the sample.
- **Both, with PPI++:** count the model's codes, and correct the count by the mistakes that the
  model makes on the 300 headlines. [Prevalence](../prevalence.md) explains how.

This is the third way, for Claude Haiku 5.5:

```python
import json

student = {row["id"]: row["tone"] for row in people if row["set"] == "archive"}
with open(study / "samples.json", encoding="utf-8") as file:
    sample = json.load(file)["sample_of_300"]

model = {row["unit"]: row["tone"] for row in batch.run.table() if row["unit"] in student}
gold = {unit: student[unit] for unit in sample}
rows = as_rows("model", model) + as_rows("the student", gold)

codes = reliacode.read_codes(codebook, rows)
prevalence = reliacode.variable_prevalence(codebook, codes, "tone", gold="the student")
for row in prevalence.table():
    low, high = row["ppi_low"], row["ppi_high"]
    print(f"{row['code']:<8} {row['ppi']:.1%} [{low:.1%}, {high:.1%}]")
```

```text
negative 31.5% [26.9%, 36.1%]
neutral  45.9% [40.7%, 51.1%]
positive 23.6% [20.0%, 27.1%]
```

In this archive, students did code all 6,038 headlines, so you can check each estimate. The last
column has the share from all of these codes. First `granite4:3b`:

| Tone | The model alone | The 300 alone | Both, with PPI++ | All human codes |
| --- | --- | --- | --- | --- |
| negative | 41.1% | 29.3% [24.2%, 34.5%] | 30.3% [25.6%, 34.9%] | 32.7% |
| neutral | 39.3% | 48.7% [43.0%, 54.3%] | 47.0% [41.7%, 52.4%] | 44.3% |
| positive | 19.5% | 22.0% [17.3%, 26.7%] | 23.3% [19.4%, 27.3%] | 23.1% |

And Claude Haiku 5.5:

| Tone | The model alone | The 300 alone | Both, with PPI++ | All human codes |
| --- | --- | --- | --- | --- |
| negative | 24.4% | 29.3% [24.2%, 34.5%] | 31.5% [26.9%, 36.1%] | 32.7% |
| neutral | 56.5% | 48.7% [43.0%, 54.3%] | 45.9% [40.7%, 51.1%] | 44.3% |
| positive | 19.1% | 22.0% [17.3%, 26.7%] | 23.6% [20.0%, 27.1%] | 23.1% |

**A model alone gives the wrong shares, and its codes do not tell you so.** Claude Haiku 5.5 puts
the share of neutral headlines 12.2 points too high, because most of its mistakes go in that
direction. `granite4:3b` puts the share of negative ones 8.5 points too high. So the better alpha
did not bring better shares. Alpha says how often coders differ, and not which way.

**With 300 human codes, both models come close.** Each share with PPI++ is within 3 points of the
one from all human codes, and each interval holds it.

One sample can be lucky, so the same was done with 1,000 other random samples of 300. The next
table says how many of their intervals hold the share from all human codes, and in brackets how
wide the intervals are on average:

| Tone | The 300 alone | With granite4:3b | With Claude Haiku 5.5 |
| --- | --- | --- | --- |
| negative | 95.1% (10.6 points) | 94.8% (9.5 points) | 95.3% (8.8 points) |
| neutral | 96.2% (11.2 points) | 95.9% (10.7 points) | 95.8% (10.0 points) |
| positive | 95.3% (9.5 points) | 95.2% (8.2 points) | 94.8% (7.1 points) |

All three ways hold the share in about 95 of 100 samples, as a 95% interval should. The model's
codes make the intervals narrower: by 11% to 26% with Claude Haiku 5.5, and by 4% to 14% with
`granite4:3b`. That is a real gain, but a modest one. The human codes still do most of the work.

## 5. Print the methods text

```python
methods = reliacode.methods_text(
    codebook,
    run=batch,
    ledger=ledger.summary(),
    reliability=reliability,
    prevalence=prevalence,
    units="headlines",
)
print(methods.text_markdown)
```

reliacode writes this text from the records above. The day is in UTC:

> The model `claude-haiku-5-5` coded 6,322 headlines for the one variable of the codebook "Tone of
> economic news headlines" (version 1.0, sha256:67b0a5685317) on 25 December 2026 (UTC). Each
> request held one of the headlines, asked for one variable and went to api.anthropic.com, with at
> most 700 output tokens, a JSON Schema for the answer, effort `medium`, the thinking setting
> `{"type": "adaptive"}` and API version 2026-10-21 (prompt sha256:f6dbb4172662); no temperature
> was sent. The requests went as 1 batch through the Message Batches API; an answer's day is the
> day its batch ended. Each answer was checked against the codebook's codes: every first answer
> could be used, and no code is missing. The coding took 6,322 calls with 7,596,334 input and
> 544,423 output tokens, and cost 0.18 USD at the prices read on 24 December 2026.
>
> Agreement between the agreed tone and the model was Krippendorff's alpha = 0.76 for "Tone about
> the economy" (ordinal; 95% CI [0.70, 0.81]; 76% agreement; 284 headlines). The interval is a
> percentile bootstrap interval over headlines (2,000 resamples, seed 20261224).
>
> The share of each code of "Tone about the economy" among 6,038 of the 6,322 headlines the model
> coded was estimated by prediction-powered inference (PPI++; Angelopoulos, Duchi & Zrnic, 2023),
> which corrects the model's codes by the gold codes of 300 headlines. The gold codes are those of
> the student. The weight of the model's codes, λ, was tuned for each code. The 95% intervals are
> normal intervals, and they assume that the gold headlines are a random sample of the headlines.
> Table S5 gives each estimate beside the figures from the gold headlines alone and from the
> model's codes alone. Computed with reliacode 0.1.0.dev0.

`methods.still_to_write` lists what no record holds and you have to add, such as where the
headlines come from. [Methods text](../methods.md) has more on this.

## What the figures mean, and what they do not

- **The standard is one person's code.** "All human codes" means the code of one trained student
  for each headline. That is not the truth: one student reaches an alpha of about 0.80 with the
  authors' agreed tone. PPI++ corrects a model toward the student's codes, with the student's
  mistakes in them.
- **The models may have seen these data.** The headlines and their codes have been public for
  years. A model that met them in its training can do better here than it would on your own texts.
- **This is one task.** It is about the tone of Dutch headlines from 2015, with a codebook that
  was written before any result was known and not improved afterward. Other texts, languages and
  codebooks give other figures. So check a model on your own texts before you use its codes.
- **This is no contest between the two models.** They differ in size, and only one of them thinks
  before it answers.

## Run it again

You need git and [uv](https://docs.astral.sh/uv/), which installs the rest. The last line makes
every figure on this page again:

```bash
git clone https://github.com/obadaKraishan/reliacode
cd reliacode
uv run python examples/economic-news/figures.py
```

It takes less than a minute and asks no model. It reads the codes of the people and of the models
from the repository, and it says whether every figure is the same as the published one.

The repository holds no headline. To run the code on this page, fetch the headlines from their
source. The script refuses a file that is not the one this study used:

```bash
uv run python examples/economic-news/load.py
```

The [folder of this study](../../examples/economic-news/) has everything else: the codes, the
runs, the ledgers, both methods texts with their supplements, and the script that asks the models
again.

## References

- Angelopoulos, A. N., Duchi, J. C., & Zrnic, T. (2023). *PPI++: Efficient prediction-powered
  inference* (arXiv:2311.01453). arXiv. https://doi.org/10.48550/arXiv.2311.01453
- van Atteveldt, W., van der Velden, M. A. C. G., & Boukes, M. (2021). The validity of sentiment
  analysis: Comparing manual annotation, crowd-coding, dictionary approaches, and machine learning
  algorithms. *Communication Methods and Measures, 15*(2), 121-140.
  https://doi.org/10.1080/19312458.2020.1869198
