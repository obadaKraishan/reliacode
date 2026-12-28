# reliacode

**Validated LLM content analysis for communication research.**\
[Documentation](https://obadakraishan.github.io/reliacode/) · [Quickstart](https://obadakraishan.github.io/reliacode/quickstart.html) · Case studies: [economic news](https://obadakraishan.github.io/reliacode/case-studies/economic-news.html), [personal attacks](https://obadakraishan.github.io/reliacode/case-studies/personal-attacks.html)

reliacode helps researchers use large language models as coders in quantitative content
analysis without giving up the standards we hold human coders to. You write the codebook once, in
YAML: variables, categories, definitions, examples and decision rules. reliacode then runs it
against any OpenAI-compatible model, such as a local Ollama model, a vLLM server or a hosted API.
It measures agreement with human coders (Krippendorff's alpha and Cohen's kappa, with bootstrap
confidence intervals), and corrects prevalence estimates with prediction-powered inference. It
also keeps a ledger of tokens and cost, and writes a methods text and a supplement that report the
model, the prompt, the codebook's content hash and the reliability, so the analysis can be audited
and repeated.

> **Status: early development.** The codebook format, the `code()` runner, the ledger, the
> reliability module, prevalence with prediction-powered inference and the methods text exist so
> far. Two case studies take real data through all of them:
> [6,322 headlines](https://obadakraishan.github.io/reliacode/case-studies/economic-news.html) with
> a local and a hosted model, and
> [6,000 comments](https://obadakraishan.github.io/reliacode/case-studies/personal-attacks.html)
> with local models only. Nothing is on PyPI yet, and the API will change before v0.1.0.

## Codebooks
A codebook is a YAML file. Here is a shortened version of
[`examples/codebooks/news_frames.yaml`](https://github.com/obadaKraishan/reliacode/blob/main/examples/codebooks/news_frames.yaml):

```yaml
name: news-frames
unit_of_analysis: One news article (headline and body text).
variables:
  - name: dominant_frame
    definition: The frame that most shapes how the article presents its main event or issue.
    decision_rules:
      - If two frames are equally prominent, code the one that appears first in the article.
    categories:
      - code: conflict
        definition: The article emphasizes disagreement between individuals, groups or institutions.
        examples:
          - Opposition leaders accused the minister of misleading parliament.
      - code: economic
        definition: The article stresses financial gains, losses or costs.
```

```python
import reliacode

codebook = reliacode.load_codebook("examples/codebooks/news_frames.yaml")
codebook.variable("dominant_frame").codes  # ('conflict', 'human_interest', 'economic', ...)
codebook.content_hash()  # 'sha256:b4bdbacd...', to report with results
```

If something is wrong, loading stops with a list of every problem, each with its line number and
a fix, such as `Line 4, variable "dominant_frame": "defintion" is not a recognized field. Did
you mean "definition"?`. Ordinal variables, the full list of checks and the hash recipe are
described in [The codebook format](https://obadakraishan.github.io/reliacode/codebook-format.html).

## Coding texts
`reliacode.code()` codes every text for every variable with a model, checks each answer against
the codebook's codes, and records how each code was obtained. With a local
[Ollama](https://ollama.com) server, no text leaves your computer:

```python
backend = reliacode.OpenAICompatibleBackend("http://localhost:11434/v1", "granite4:3b")
run = reliacode.code(codebook, ["The library stays open late in exam week."], backend=backend)
run.table()  # one row per text, with one code per variable
```

An answer that is not one of the codes is asked again once, then recorded as missing with the
raw answers kept. Every result records the model, the endpoint, the parameters, the codebook's
content hash, the prompt hash and the time. Hosted services work the same way, with the API key
read from an environment variable; text sent to them leaves your computer.

By default each variable gets its own call. With `recipe="per_unit"`, one call per text asks for
all the variables together, and rules across variables can be stated in the prompt and checked
in the answer:

```python
rule = reliacode.Rule(
    text="Severity is none if and only if incivility_form is none.",
    variables=["incivility_form", "severity"],
    check=lambda codes: (codes["severity"] == "none") == (codes["incivility_form"] == "none"),
)
run = reliacode.code(codebook, texts, backend=backend, recipe="per_unit", rules=[rule])
```

A model that refuses a temperature takes `temperature=None`, and extra request fields such as
`{"reasoning_effort": "low"}` go in `extra_body`. Both are recorded with every answer. See
[Backends](https://obadakraishan.github.io/reliacode/backends.html).

For Claude models, `reliacode.AnthropicBackend` uses Anthropic's own API. It can cache the
codebook part of the prompt that every call shares, and `reliacode.code_in_batches()` sends a
run as Message Batches at half price. A state file lets a stopped run start again without
sending anything twice:

```python
backend = reliacode.AnthropicBackend("claude-haiku-5-5", max_tokens=4000, cache="1h")
batch_run = reliacode.code_in_batches(
    codebook, texts, backend=backend, state="run-state.json", recipe="per_unit", rules=[rule]
)
```

## Ledger
A ledger records every call `code()` makes: the model, the input and output tokens the server
reported, the latency, the tries and the outcome, tied to the codebook hash, the prompt hash and
a hash of the text. It never holds the coded text, the model's answer or the API key. With
prices you supply (reliacode ships none), it adds up the cost, and a budget stops a run before
it passes a limit:

```python
prices = reliacode.PriceTable(
    currency="USD",
    read_on="2026-11-19",
    prices={"example-model": reliacode.ModelPrice(input_per_million=0.5, output_per_million=1.5)},
)  # an invented model and invented prices
ledger = reliacode.Ledger("ledger.jsonl", prices=prices, budget=reliacode.Budget(cost_limit=5))
run = reliacode.code(codebook, texts, backend=backend, ledger=ledger)
ledger.summary().total  # calls, tokens in and out, cost, and the calls that could not be counted
```

A count the server did not report stays missing and is never taken as zero. See
[The ledger](https://obadakraishan.github.io/reliacode/ledger.html).

## Reliability
reliacode measures how far coders agree, whether they are human coders, a model and human
coders, or two models. It gives Krippendorff's alpha (nominal or ordinal, as the codebook says)
for any number of coders and Cohen's kappa for two. Each figure has a bootstrap confidence
interval with a recorded seed, and sits beside the percent agreement, the number of units and
each coder's share of each code. Human codes come from a CSV file with the columns `unit`,
`coder`, `variable` and `value`, and the model's codes come from its run:

```python
codes = reliacode.read_codes(codebook, "human_codes.csv", run=run)  # the model is "model"
result = reliacode.codebook_reliability(codebook, codes, seed=20261124)
result.table()  # one row per variable: alpha and kappa with their intervals, units, agreement
```

A figure that is not defined, such as alpha when every value is the same code, is `None` with a
reason, never 0 or 1. See [Reliability](https://obadakraishan.github.io/reliacode/reliability.html).

## Prevalence
When a model codes every unit and gold coders code a random sample, prediction-powered
inference (PPI++) estimates how common each code is. It takes the model's share over all units
and corrects it by the model's errors on the gold sample. The interval stays valid whatever the
model's errors are, and is narrower than the gold sample alone would give. Each estimate sits
beside the classical estimate from the gold sample alone, the model-only share, the weight the
model's codes got and how many gold units the estimate is worth. Gold samples can be simple or
stratified, and gold codes can come from one coder or several:

```python
codes = reliacode.read_codes(codebook, "gold_codes.csv", run=run)  # the model is "model"
result = reliacode.codebook_prevalence(codebook, codes, gold=["anna", "ben"])
result.table()  # one row per variable and code: PPI, classical and model-only estimates
```

The estimate assumes the gold units are a random sample of the units the model coded (within
strata, when `strata=` is given). See [Prevalence](https://obadakraishan.github.io/reliacode/prevalence.html).

## Methods text
`reliacode.methods_text()` turns the records of a study into text for a paper, in Markdown and in
LaTeX: up to three short paragraphs for the methods section, and a supplement with the tables, the
notes and the prompts behind them:

```python
methods = reliacode.methods_text(
    codebook,
    run=run,
    ledger=ledger.summary(),
    reliability=reliacode.codebook_reliability(codebook, codes, seed=20261124),
    prevalence=reliacode.codebook_prevalence(codebook, codes, gold=["anna", "ben"]),
    units="comments",
)
methods.save("methods.md", "supplement.md")  # or "methods.tex" and "supplement.tex"
methods.still_to_write  # what no record holds, such as how the coders were trained
```

It computes nothing: every figure is a record's own figure, rounded for print, and what is missing
is said. The ids of the units, the coded texts and the model's answers stay out of both, but the
names of the coders and the words of the codebook are printed, so read both before you publish
them. See [Methods text](https://obadakraishan.github.io/reliacode/methods.html).

## Planned modules (v0.1)
| Module | What it does | Status |
|---|---|---|
| Codebook | YAML codebooks validated with pydantic, with plain-language error messages and a stable content hash | done |
| Backend adapter | One `code()` runner for any OpenAI-compatible endpoint | done ([#1](https://github.com/obadaKraishan/reliacode/issues/1)) |
| Cost ledger | Tokens, cost and timing for every call | done ([#2](https://github.com/obadaKraishan/reliacode/issues/2)) |
| Reliability | Krippendorff's alpha and Cohen's kappa with bootstrap CIs | done ([#3](https://github.com/obadaKraishan/reliacode/issues/3)) |
| One call per unit | All of a text's variables in one call, with rules across variables checked in the answer | done ([#22](https://github.com/obadaKraishan/reliacode/issues/22)) |
| Anthropic's own API | Prompt caching and Message Batches, with cache and batch prices in the ledger and a resume that never pays twice | done ([#24](https://github.com/obadaKraishan/reliacode/issues/24)) |
| PPI | Prediction-powered inference for prevalence estimates | done ([#4](https://github.com/obadaKraishan/reliacode/issues/4)) |
| Methods exporter | A methods text and its supplement in Markdown and LaTeX, written from the records | done ([#5](https://github.com/obadaKraishan/reliacode/issues/5)) |

The [documentation site](https://obadakraishan.github.io/reliacode/) is done ([#6](https://github.com/obadaKraishan/reliacode/issues/6)), and so are two case studies on public human-coded data: the [tone of economic news](https://obadakraishan.github.io/reliacode/case-studies/economic-news.html) ([#7](https://github.com/obadaKraishan/reliacode/issues/7)), and [personal attacks and aggression](https://obadakraishan.github.io/reliacode/case-studies/personal-attacks.html) with local models only ([#8](https://github.com/obadaKraishan/reliacode/issues/8)). The [v0.1.0 milestone](https://github.com/obadaKraishan/reliacode/milestone/1) tracks the schedule.

## Development
```bash
git clone https://github.com/obadaKraishan/reliacode
cd reliacode
uv sync                 # Python 3.10+; installs pydantic, PyYAML, httpx, and ruff and pytest
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
See [CONTRIBUTING.md](https://github.com/obadaKraishan/reliacode/blob/main/CONTRIBUTING.md) for how to report problems and propose changes.

## License
MIT, see [LICENSE](https://github.com/obadaKraishan/reliacode/blob/main/LICENSE).
