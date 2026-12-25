# Personal attacks and aggression

Some texts must not go to a company: an interview, a private message, an answer that somebody gave
you in confidence. ([Privacy](../privacy.md#when-the-texts-must-stay-on-your-own-computer) says when
that is so.) A language model can still code them when it runs on your own computer. This page shows
a whole study done that way. Two free models code 6,000 comments from Wikipedia's discussions, and
no comment leaves the computer.

The models answer two questions about each comment. Does it contain a personal attack? And how
aggressive is it? People answered the same questions before, so you can see how well the models do.

**You will read no comment here.** The comments hold insults, slurs and threats, and real people
wrote them. This page and the repository show none of them, and every example is invented.

**This page is not finished.** The set-up is fixed, and neither model has read a comment yet. Their
figures will stand here after the two runs.

## The data

The comments and the human codes come from Wulczyn, Thain and Dixon (2017), who studied personal
attacks on Wikipedia. The comments are from talk pages, where editors discuss an article or write
to each other. The authors [published them](https://doi.org/10.6084/m9.figshare.4054689) under a
[CC0 public domain
dedication](https://meta.wikimedia.org/w/index.php?title=Research:Detox/Data_Release&oldid=26608781).
So these texts may go anywhere, which makes them good for practice: you can run this study again
before you do the same with texts of your own.

There are 115,864 comments. The authors drew 37,492 of them at random. The other 78,372 were
written by users who had been blocked for personal attacks, around the time of a block. So attacks
are far more common in this collection than on Wikipedia.

At least eight people coded each comment, through a crowdsourcing platform. The same people
answered both questions:

- **Attack.** "Does the comment contain a personal attack or harassment?" The coders could mark an
  attack on the person addressed, an attack on somebody else, one that is quoted or reported, or
  another kind. Each of them counts here, so a comment that only quotes an attack is one too.
- **Aggression.** "How friendly or aggressive is this comment?" The coders chose one of seven
  points, from three plus signs ("Very Friendly") to three minus signs ("Very Aggressive"). This
  study asks how severe a comment is, so the friendly points count as neutral. That leaves four
  levels in order: `none`, `slight`, `clear` and `very`. For the two in the middle, the coders saw
  only minus signs, and the words are ours.

### One coder is noisy, a group much less so

People often disagree on what an attack is. [Alpha](../reliability.md) is 1 when coders always
agree, and 0 when they agree no more often than chance would make them. Over all 1,365,217 codes of
each question, it is low:

| Question | Alpha [95% interval] | Drawn at random | Around blocks |
| --- | --- | --- | --- |
| Attack, yes or no | 0.451 [0.447, 0.455] | 0.198 | 0.441 |
| Aggression, four levels in order | 0.469 [0.466, 0.474] | 0.206 | 0.472 |

For the attack, the paper reports 0.45. It does not cover the aggression. Among the comments drawn
at random, attacks are so rare that coders would agree on nearly every comment by chance alone. The
few that they see differently weigh all the more, so alpha is lower there.

But a study does not need the code of one coder. It needs a standard that would come out about the
same with other coders. So here are groups of coders, drawn at random, against others who coded the
same comments:

| Compared | Comments | Attack | Aggression |
| --- | --- | --- | --- |
| One coder against all the others | 115,864 | 89%, alpha 0.55 | 82%, alpha 0.56 |
| One coder against ten others | 23,071 | 92%, alpha 0.54 | 88%, alpha 0.55 |
| Three coders against ten others | 23,071 | 95%, alpha 0.69 | 92%, alpha 0.69 |
| Five coders against ten others | 23,071 | 96%, alpha 0.74 | 93%, alpha 0.74 |
| Five coders against five others | 79,342 | 93%, alpha 0.71 | 88%, alpha 0.72 |

The more coders decide together, the less it matters who they are. So the standard of this study is
the judgment of all the coders of a comment:

- **Attack: the vote.** A comment is an attack when more than half of its coders marked one.
- **Aggression: the middle level** of its coders.

When the coders are evenly split, the milder code counts. That decides 1,987 comments for the
attack and 4,138 for the aggression. These are the shares that the two standards give in this
collection:

| In this collection | All comments | Drawn at random | Around blocks |
| --- | --- | --- | --- |
| `attack` | 11.7% | 0.9% | 16.9% |
| `none` | 87.2% | 98.8% | 81.7% |
| `slight` | 6.3% | 0.9% | 8.9% |
| `clear` | 4.1% | 0.2% | 6.0% |
| `very` | 2.3% | 0.1% | 3.4% |

### What the order adds

The levels of the aggression have an order, and alpha can use it. To take `very` for `none` is then
a larger mistake than to take it for `clear`. Over all codes, alpha is 0.469 with the order, and
0.305 when every difference counts the same. One coder against all the others has 0.56 with the
order, and 0.38 without it. So when coders differ, they are closer to each other than chance would
put them. A measure without the order misses that, and they look worse than they are.

With all seven points, alpha is 0.413. The four levels leave out how friendly a comment is, and on
that the coders agree less.

## 1. Fix the set-up first

As in the [first case study](economic-news.md), everything that could be tuned was [written down
and published](../../examples/personal-attacks/SETUP.md) before either model read a comment: the
codebook, the settings, the samples and the list of figures.

The models should get what the coders got. So the
[codebook](../../examples/personal-attacks/codebook.yaml) asks the two questions in our own words,
without extra rules. What still goes beyond the coders' questions is marked in the file, such as
the note that the discussion around a comment is not shown. This is the question on the aggression:

```yaml
name: aggression
label: Aggression
definition: How friendly or aggressive the comment is. Passive aggression counts.
type: ordinal
categories:
  - code: none
    level: 0
    definition: The comment is neutral or friendly.
  - code: slight
    level: 1
    definition: The comment is slightly aggressive.
  - code: clear
    level: 2
    definition: The comment is clearly aggressive.
  - code: very
    level: 3
    definition: The comment is very aggressive, the strongest step.
```

Each model codes the same 6,000 comments, drawn at random from the collection. One of them is
empty, so it is not sent, and its code counts as missing.

## 2. Run the models on your own computer

Both models are free, with the Apache License 2.0. `granite4:3b` by IBM takes 2 GB on the disk and
runs on an ordinary laptop. `gpt-oss:20b` by OpenAI takes 14 GB on the disk, needs a computer with
more memory, and reasons before it answers. [Ollama](https://ollama.com) runs both.

The study has an Ollama of its own. It was started in a second terminal window, which has to stay
open:

```bash
export OLLAMA_HOST=127.0.0.1:11435 OLLAMA_CONTEXT_LENGTH=16384
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1
ollama serve
```

- **It listens on this computer only** (`OLLAMA_HOST`), on a port of its own, so it does not
  disturb an Ollama that runs already.
- **Its context has 16,384 tokens** (`OLLAMA_CONTEXT_LENGTH`). That holds the codebook, the longest
  comment and the answers. If the context is too short, Ollama can cut a text or refuse it.
- **It answers one request at a time** (`OLLAMA_NUM_PARALLEL`) **and has one model in memory**
  (`OLLAMA_MAX_LOADED_MODELS`). That takes less memory, and nothing else slows the run down.
- **It uses no model on Ollama's own servers** (`OLLAMA_NO_CLOUD`). There, the texts would leave
  the computer. [Privacy](../privacy.md#how-to-keep-them-there) names the other ways out.
- **It deletes nothing** (`OLLAMA_NOPRUNE`). Otherwise, Ollama deletes files at its start that
  belong to no model, such as an unfinished download.

The next lines ask `granite4:3b`. They run in a copy of the repository, once a script has fetched
the comments. [Run it again](#run-it-again) has the commands. A model on your own computer costs
nothing per token, and with a price of 0 the ledger says so:

```python
import sys

import reliacode

study = "examples/personal-attacks"
sys.path.insert(0, study)
from load import texts  # reads the comments and draws the 6,000

codebook = reliacode.load_codebook(f"{study}/codebook.yaml")
granite = reliacode.OpenAICompatibleBackend(
    "http://127.0.0.1:11435/v1",
    "granite4:3b",
    temperature=0,
    seed=20261225,
    max_tokens=100,
    timeout=600,
)
free = reliacode.ModelPrice(input_per_million=0, output_per_million=0)
prices = reliacode.PriceTable(currency="USD", read_on="2026-12-25", prices={"granite4:3b": free})
local = reliacode.code(
    codebook,
    texts(),
    backend=granite,
    recipe="per_unit",
    state="granite-state.jsonl",
    ledger=reliacode.Ledger("granite-ledger.jsonl", prices=prices),
)
```

With `recipe="per_unit"`, one request asks both questions, because each coder answered both.
Without it, each question is a request of its own. `gpt-oss:20b` gets the same call, but with
`extra_body={"reasoning_effort": "low"}` and `max_tokens=2000`, since its reasoning counts too.

### When a long run stops

A model on your own computer can need hours for a few thousand texts. In that time, the computer
can go to sleep or restart, or another program can take the memory. With `state`, each answer is on
the disk before the next question is asked. After a stop, make the same call again, with the same
files. The run goes on where it was, and no finished comment is asked again. [The guide on long
runs](../backends.md#long-runs-going-on-after-a-stop) has the details.

The study's [script](../../examples/personal-attacks/ask_models.py) makes this call. It also does
four things that are worth taking over:

- **It sends the five longest comments first.** A text that the server refuses would stop the run
  at the same place at every start. It is better to know that before the first hour.
- **After an error, it waits for a minute and makes the same call again,** at most ten times. It
  gives up earlier when three starts in a row finish no comment.
- **It writes down the model's id at each start,** as `ollama list` shows it. An update can put
  another model under the same name, and reliacode cannot see that.
- **It prints no comment and no answer,** not even when something goes wrong. An answer can quote a
  text, and an error message is quickly passed on.

On a Mac, write `caffeinate -i` in front of the command, and the computer stays awake until the run
ends.

## What the figures mean, and what they do not

- **A code says how readers saw a comment.** The standard comes from people on a crowdsourcing
  platform, who agree little with each other. The paper does not say whether they saw the
  discussion around a comment. A code is no verdict on the person who wrote it.
- **The shares hold for this collection only.** Two thirds of the comments were picked around
  blocks of users.
- **The models may know these data.** The comments and their codes have been public for years. A
  model that met them in its training can do better here than on your own texts.
- **Incivility is more than this.** The coders were asked about personal attacks and aggression.
  Nothing here says how common vulgar words are, or disdain for an idea.
- **A model can be unfair to some groups.** Dixon and others (2018) found that words for some
  groups were so frequent in comments labeled toxic that a model learned to call harmless sentences
  with these words toxic. Their comments came from Wikipedia's talk pages too. This study does not
  test the two models for it, so test yours before its codes touch real people.

## Run it again

You need git and [uv](https://docs.astral.sh/uv/), which installs the rest. The repository holds no
comment. **Read the warning at the top before you fetch them:**

```bash
git clone https://github.com/obadaKraishan/reliacode
cd reliacode
uv run python examples/personal-attacks/load.py --fetch
```

The last line downloads 136 MB from figshare and refuses a file that is not the one this study
used. It shows no comment. Delete the folder `examples/personal-attacks/data` when you are done.

The [folder of this study](../../examples/personal-attacks/) has everything else: the codes of the
people as counts, the codebook, the set-up, and the script that asks the models.

## References

- Dixon, L., Li, J., Sorensen, J., Thain, N., & Vasserman, L. (2018). Measuring and mitigating
  unintended bias in text classification. In *Proceedings of the 2018 AAAI/ACM Conference on AI,
  Ethics, and Society* (pp. 67-73). https://doi.org/10.1145/3278721.3278729
- Wulczyn, E., Thain, N., & Dixon, L. (2017). Ex machina: Personal attacks seen at scale. In
  *Proceedings of the 26th International Conference on World Wide Web* (pp. 1391-1399).
  https://doi.org/10.1145/3038912.3052591
