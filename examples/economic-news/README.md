# Case study: the tone of economic news

Two language models code the tone of 6,322 Dutch headlines about the economy, and their codes are
compared with the codes of people. The page
[Tone of economic news](https://obadakraishan.github.io/reliacode/case-studies/economic-news.html)
tells the story, with the figures and what they mean. This folder has everything behind it.

## Make every figure again

You need git and [uv](https://docs.astral.sh/uv/), which installs the rest.

```bash
git clone https://github.com/obadaKraishan/reliacode
cd reliacode
uv run python examples/economic-news/figures.py
```

The last line is the one command. It takes less than a minute and asks no model. It prints the
tables of the page and says whether every figure is the same as the committed one.

## The data

The headlines and the human codes come from this study:

> van Atteveldt, W., van der Velden, M. A. C. G., & Boukes, M. (2021). The validity of sentiment
> analysis: Comparing manual annotation, crowd-coding, dictionary approaches, and machine learning
> algorithms. *Communication Methods and Measures, 15*(2), 121-140.
> <https://doi.org/10.1080/19312458.2020.1869198>

The authors published them at <https://github.com/vanatteveldt/ecosent> under the MIT License, which
is in `LICENSE-ecosent.txt`. The study reads commit
[`9c4c612`](https://github.com/vanatteveldt/ecosent/tree/9c4c6120af2ef4a08494c27a4d9e077b98402b51).
Please cite the authors when you use their codes.

**This folder has codes and no headline.** To get the headlines from their source, run:

```bash
uv run python examples/economic-news/load.py
```

It saves the files in `data/`, which git ignores, and refuses a file whose SHA-256 is not the one
in the script. It also checks that `human_codes.csv` and `samples.json` follow from the files.

`human_codes.csv` has one row for each code, with the headline's id, the coder and the tone:

| Set | Headlines | Whose codes |
|---|---|---|
| `agreed` | 284 | the tone that the authors agreed on |
| `crowd` | 284 | five crowd coders for each headline |
| `students` | 280 | the student coders, one or more for each headline |
| `one_student` | 280 | the student whom the paper drew at random for each headline |
| `three_students` | 107 | the vote of three students, from the paper |
| `reliability` | 154 | the students' reliability sample, without television news |
| `archive` | 6,038 | one student for each of the other headlines |

## The models and their terms

| | `granite4:3b` | Claude Haiku 5.5 |
|---|---|---|
| Maker | IBM | Anthropic |
| Version | 3.4 billion parameters, quantized (Q4_K_M), Ollama id `89962fcc7523` | `claude-haiku-5-5` |
| Where it ran | on a Mac Studio (M5 Max, 64 GB) with Ollama 0.40.25 | at Anthropic, through the Message Batches API |
| Terms | Apache License 2.0 | Anthropic's [Commercial Terms of Service](https://www.anthropic.com/legal/commercial-terms), effective June 17, 2025: the customer "owns its Outputs", and "Anthropic may not train models on Customer Content from Services" |

## The files

| File | What it is |
|---|---|
| `SETUP.md` | the set-up and the list of figures, fixed before the first model call |
| `codebook.yaml` | the codebook, in our own words after the instructions of the paper's authors |
| `samples.json` | the ids of the 300 headlines for the prevalence and of the 20 for a test |
| `load.py` | fetches the headlines and draws the samples |
| `ask_models.py` | asks the models |
| `figures.py` | makes every figure, table and methods text |
| `results/model_codes.csv` | the code of each model for each headline |
| `results/figures.json`, `results/tables.md` | every figure, and the tables of the page |
| `results/<model>/run.json.gz` | the record of the run: each answer with its settings and times |
| `results/<model>/ledger.jsonl.gz` | the ledger of the run: one line per call |
| `results/<model>/test-ledger.jsonl.gz` | the ledger of the 20 calls for the test, which are in no figure |
| `results/<model>/methods.md`, `supplement.md` | the methods text and its supplement, as reliacode wrote them |

## Ask the models again

`granite4:3b` is free and runs on your own computer. Claude Haiku 5.5 costs money: see the page for
what this study paid. Each model takes three steps, and `ask_models.py` explains them:

```bash
uv run python examples/economic-news/ask_models.py test granite4:3b
uv run python examples/economic-news/ask_models.py run granite4:3b
uv run python examples/economic-news/ask_models.py keep granite4:3b
```

The last step replaces the committed run of this model. `figures.py --write` then makes the figures
from it. New answers can differ from the old ones: a hosted model can change, and a local one can
answer a little differently on another computer.
