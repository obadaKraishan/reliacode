# Case study: personal attacks and aggression

**A warning first.** The comments of this study hold insults, slurs and threats, and real people
wrote them. The repository holds none of them, and no script here shows one. You need them only to
ask the models again.

Two language models code 6,000 comments from Wikipedia's discussions, and no comment leaves the
computer. The models say whether a comment contains a personal attack, and how aggressive it is.
Their codes are compared with those of people. The page
[Personal attacks and aggression](https://obadakraishan.github.io/reliacode/case-studies/personal-attacks.html)
tells the story, with the figures and what they mean. This folder has everything behind it.

## Make every figure again

You need git and [uv](https://docs.astral.sh/uv/), which installs the rest.

```bash
git clone https://github.com/obadaKraishan/reliacode
cd reliacode
uv run python examples/personal-attacks/figures.py
```

The last line is the one command. It asks no model and needs no comment. It takes less than a minute
on a new computer and a few minutes on an old one, with up to 2 GB of memory. It prints the tables
of the page and says whether every figure is the same as the committed one.

## The data

The comments and the human codes come from this study:

> Wulczyn, E., Thain, N., & Dixon, L. (2017). Ex machina: Personal attacks seen at scale. In
> *Proceedings of the 26th International Conference on World Wide Web* (pp. 1391-1399).
> <https://doi.org/10.1145/3038912.3052591>

The authors published them on figshare as the Wikipedia Talk Labels. Three files are used here:

| Record | Version | Files |
|---|---|---|
| [Personal Attacks](https://doi.org/10.6084/m9.figshare.4054689) | 6 | `attack_annotated_comments.tsv` with the comments, and `attack_annotations.tsv` |
| [Aggression](https://doi.org/10.6084/m9.figshare.4267550) | 5 | `aggression_annotations.tsv` |

**The license.** The authors'
[page on the data](https://meta.wikimedia.org/w/index.php?title=Research:Detox/Data_Release&oldid=26608781)
says: "These datasets are released under a CC0 public domain dedication. If you're using this data
in your research, please provide attribution via the recommended citation below." That citation is:

> Wulczyn, E., Thain, N., & Dixon, L. (2016). *Wikipedia Detox* [Data set]. figshare.
> <https://doi.org/10.6084/m9.figshare.4054689>

**This folder has counts, and no comment.** At least eight people coded each comment, and they
answered both questions:

| File | Rows | What it has |
|---|---|---|
| `votes.csv` | 515 | for all 115,864 comments, by the way they were chosen: how many have so many coders and so many marks for an attack |
| `points.csv` | 10,116 | for the same comments: how many have so many coders at each of the seven points, from very friendly to very aggressive |
| `human_codes.csv` | 6,000 | one row for each comment that the models code: its coders, how many of them marked an attack, how many of these gave no minus sign, and how many chose each of the four levels |

Table 1 of the paper counts 115,737 comments, and the files hold 115,864. The shares of attacks in
that table come out the same.

**There are people behind the comments.** The revision id of a comment leads to its author. So no
file here has a revision id, a user name or the id of a coder, and the comments have numbers of our
own. Still, whoever has the public files can make the link again, because the script that draws the
samples is here too. Please do not use it to look somebody up. A code says how readers saw one
comment. It is no verdict on the person who wrote it.

To get the comments from their source, run:

```bash
uv run python examples/personal-attacks/load.py --fetch
```

It prints a warning and downloads 136 MB into `data/`, which git ignores. It refuses a file whose
SHA-256 is not the one in the script, and it checks that `samples.json` and the tables above follow
from the files. Delete `data/` when you are done.

## The models and their terms

| | `granite4:3b` | `gpt-oss:20b` |
|---|---|---|
| Maker | IBM | OpenAI |
| Version | 3.4 billion parameters, quantized (Q4_K_M), Ollama id `89962fcc7523` | 20.9 billion parameters, quantized (MXFP4), Ollama id `f38aa0c53da5` |
| Size on the disk | 2.1 GB | 13.8 GB |
| Where it ran | on a Mac Studio (M5 Max, 64 GB) with Ollama 0.40.25 | on the same one |
| Terms | Apache License 2.0 | Apache License 2.0 |

## The files

| File | What it is |
|---|---|
| `SETUP.md` | the set-up and the list of figures, fixed before the first model call |
| `codebook.yaml` | the codebook, in our own words after the two questions that the coders got |
| `samples.json` | our numbers of the 300 comments for the prevalence, and one hash over the revision ids of each of the other two samples |
| `votes.csv`, `points.csv`, `human_codes.csv` | the codes of the people, as counts |
| `load.py` | fetches the comments, draws the samples and makes the tables of counts |
| `ask_models.py` | asks the models |
| `figures.py` | makes every figure, table and methods text |
| `results/model_codes.csv` | the codes of both models for each comment, by our number |
| `results/figures.json`, `results/tables.md` | every figure, and the tables of the page |
| `results/<model>/run.json.gz` | the record of the run: each answer with its settings and times |
| `results/<model>/ledger.jsonl.gz` | the ledger of the run: one line per call. Where reliacode writes the hash of a text, this file has the hash of our number |
| `results/<model>/starts-and-stops.jsonl` | when the run started, stopped and ended, with the id of the model |
| `results/<model>/methods.md`, `supplement.md` | the methods text and its supplement, as reliacode wrote them |
| the other ledgers in `results/<model>/` | the calls before the run, which are in no figure: the 20 comments of the test, and the five longest ones |

## Ask the models again

Both models are free and run on your own computer with [Ollama](https://ollama.com). Fetch the
comments first, as above, and then the models:

```bash
ollama pull granite4:3b
ollama pull gpt-oss:20b
```

Start a second Ollama for the study in a terminal window of its own, and leave that window open:

```bash
export OLLAMA_HOST=127.0.0.1:11435 OLLAMA_CONTEXT_LENGTH=16384
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1
ollama serve
```

These lines are for macOS and Linux. In the PowerShell of Windows, set each variable like this:
`$env:OLLAMA_HOST = "127.0.0.1:11435"`. `SETUP.md` says what each one is for.

Each model takes four steps, and `ask_models.py` explains them:

```bash
uv run python examples/personal-attacks/ask_models.py test granite4:3b
uv run python examples/personal-attacks/ask_models.py longest granite4:3b
uv run python examples/personal-attacks/ask_models.py run granite4:3b
uv run python examples/personal-attacks/ask_models.py keep granite4:3b
```

After a stop, the line with `run` goes on where the run was. The last step replaces the committed
run of this model, and `figures.py --write` then makes the figures from it. New answers can differ
from the old ones, because a model can answer a little differently on another computer.
