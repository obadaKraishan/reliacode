# Personal attacks and aggression

Some texts must not go to a company: an interview, a private message, an answer that somebody gave
you in confidence. ([Privacy](../privacy.md#when-the-texts-must-stay-on-your-own-computer) says when
that is so.) A language model can still code them when it runs on your own computer. This page shows
a whole study done that way. Two free models code 6,000 comments from Wikipedia's discussions, and
no comment leaves the computer.

The models answer two questions about each comment. Does it contain a personal attack? And how
aggressive is it? A crowd of people answered the same questions before, at least eight for each
comment, so you can see how well the models do.

**You will read no comment here.** The comments hold insults, slurs and threats, and real people
wrote them. This page and the repository show none of them, and every example is invented.

## In short

- **Neither model codes as well as one person.** For the attacks, `gpt-oss:20b` reaches an alpha of
  0.48 with the crowd and `granite4:3b` 0.39, where a single coder has 0.55. For the aggression,
  they are further off: 0.34 and 0.13, where a single coder has 0.57.
- **Both see far too many attacks.** They find nine in ten of the crowd's attacks. But for more than
  half of the comments that they call an attack, the crowd's vote says no attack. So `granite4:3b`
  counts 30.4% attacks in this collection and `gpt-oss:20b` 25.7%, where the crowd counts 12.2%.
- **Two models that agree can be wrong together.** The alpha of the models with each other is 0.68
  for the attacks and 0.70 for the aggression, higher than with people. But with the attacks, they
  share most of their mistakes.
- **300 human codes put the count right.** PPI++ uses them to correct each model's count. Both
  corrected shares are within 1 point of the crowd's, and both intervals hold it. The gain over the
  300 codes alone is modest: the intervals are 12% and 16% narrower.
- **No comment left the computer, and no call cost anything.** On a fast Mac, `granite4:3b` took 14
  minutes for the 6,000 comments, and `gpt-oss:20b` took 65.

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
order, and 0.38 without it. So coders who differ are closer to each other than chance would put
them, and a measure without the order misses that.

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
- **It skips Ollama's clean-up** (`OLLAMA_NOPRUNE`). Otherwise, Ollama deletes files at its start
  that belong to no model, such as an unfinished download. But there is a second effect. For models
  that run with Apple's MLX, Ollama saves conversations on the disk, and without the clean-up, old
  ones can stay there. Neither model here runs with MLX. For texts that must not stay on the disk,
  set `OLLAMA_KV_CACHE_DISK_SIZE=0` too ([Privacy](../privacy.md#how-to-keep-them-there)).

The code on this page runs in a copy of the repository. [Run it again](#run-it-again) has the
commands. Start `uv run python` there and read the codebook. A model on your own computer costs
nothing per token, and with prices of 0 the ledger says so:

```python
import reliacode

study = "examples/personal-attacks"
codebook = reliacode.load_codebook(f"{study}/codebook.yaml")

free = reliacode.ModelPrice(input_per_million=0, output_per_million=0)
prices = reliacode.PriceTable(
    currency="USD",
    read_on="2026-12-25",
    prices={"granite4:3b": free, "gpt-oss:20b": free},
)
```

The next lines ask `granite4:3b`. They need the comments, which a script has to fetch first:

```python
import sys

sys.path.insert(0, study)
from load import texts  # reads the comments and draws the 6,000

granite = reliacode.OpenAICompatibleBackend(
    "http://127.0.0.1:11435/v1",
    "granite4:3b",
    temperature=0,
    seed=20261225,
    max_tokens=100,
    timeout=600,
)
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

**You can go on without a model, and without the comments.** These lines read the study's own two
runs from the repository, and the ledger of `gpt-oss:20b`:

```python
import gzip
from pathlib import Path

results = Path(study, "results")
runs = {}
for model in ("granite4:3b", "gpt-oss:20b"):
    record = (results / model.replace(":", "-") / "run.json.gz").read_bytes()
    runs[model] = reliacode.CodingRun.model_validate_json(gzip.decompress(record))

lines = (results / "gpt-oss-20b" / "ledger.jsonl.gz").read_bytes()
Path("saved-ledger.jsonl").write_bytes(gzip.decompress(lines))
ledger = reliacode.Ledger("saved-ledger.jsonl", prices=prices)
```

This is what the two runs took:

|  | `granite4:3b` | `gpt-oss:20b` |
| --- | --- | --- |
| Comments | 5,999 | 5,999 |
| Calls | 5,999 | 5,999 |
| Asked a second time | 0 | 0 |
| Without a code | 0 | 0 |
| Input tokens | 3,618,507 | 3,981,296 |
| Output tokens | 95,547 | 408,545 |
| Cost in US dollars | 0.00 | 0.00 |
| Minutes | 14 | 65 |
| Memory in GB | 4 | 13 |

Every answer of both models could be used at the first try. `gpt-oss:20b` writes about 68 tokens for
a comment and `granite4:3b` about 16, because reasoning counts among the output tokens. The memory
is what Ollama reports for the loaded model with its context. Both ran on a Mac Studio (M5 Max) with
64 GB of memory, and another computer can need much longer.

### When a long run stops

Neither run of this study stopped. But a few thousand texts can take hours on your own computer. In
that time, it can go to sleep or restart, or another program can take the memory. With `state`, each
answer is on the disk before the next question is asked. After a stop, make the same call again,
with the same files. The run goes on where it was, and no finished comment is asked again. [The
guide on long runs](../backends.md#long-runs-going-on-after-a-stop) has the details.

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

## 3. Compare each model with the crowd

The repository has the codes of the people as counts, one row for each comment. These lines make the
two standards from them, and compare each model with both:

```python
import csv
from statistics import median_low

levels = ["none", "slight", "clear", "very"]
crowd = []
with open(f"{study}/human_codes.csv", encoding="utf-8", newline="") as file:
    for row in csv.DictReader(file):
        most = int(row["attack"]) > int(row["coders"]) / 2
        given = [n for n, level in enumerate(levels) for _ in range(int(row[level]))]
        standard = {
            "attack": "attack" if most else "no_attack",
            "aggression": levels[median_low(given)],
        }
        for variable, value in standard.items():
            code = {"unit": row["number"], "coder": "the crowd", "variable": variable}
            crowd.append(code | {"value": value})

reliability = {}
for model, run in runs.items():
    codes = reliacode.read_codes(codebook, crowd, run=run)
    reliability[model] = reliacode.codebook_reliability(
        codebook, codes, coders=["the crowd", "model"], seed=20261225
    )
    for each in reliability[model].variables:
        low, high = each.alpha.interval.low, each.alpha.interval.high
        print(f"{model} {each.variable} {each.alpha.value:.2f} [{low:.2f}, {high:.2f}]")
```

```text
granite4:3b attack 0.39 [0.36, 0.42]
granite4:3b aggression 0.13 [0.10, 0.15]
gpt-oss:20b attack 0.48 [0.46, 0.51]
gpt-oss:20b aggression 0.34 [0.31, 0.36]
```

Is that good or bad? The next two tables set the models beside one coder, drawn at random and
compared with all the others on the same comments (the average of 50 draws). They also show a
machine that always gives the mildest code. This is the attack:

| Who coded | Agreement | Alpha [95% interval] |
| --- | --- | --- |
| One coder, against the others | 88.6% | 0.55 |
| Always `no_attack` | 87.8% | -0.07 |
| `granite4:3b` | 79.5% | 0.39 [0.36, 0.42] |
| `gpt-oss:20b` | 84.1% | 0.48 [0.46, 0.51] |
| The two models, against each other | 87.0% | 0.68 [0.66, 0.70] |

And this is the aggression. The last column has alpha when every difference between two levels
counts the same:

| Who coded | Agreement | Alpha [95% interval] | Without the order |
| --- | --- | --- | --- |
| One coder, against the others | 81.8% | 0.57 | 0.38 |
| Always `none` | 86.7% | -0.07 | -0.05 |
| `granite4:3b` | 51.7% | 0.13 [0.10, 0.15] | 0.02 |
| `gpt-oss:20b` | 63.4% | 0.34 [0.31, 0.36] | 0.16 |
| The two models, against each other | 62.6% | 0.70 [0.68, 0.71] | 0.40 |

**Neither model codes as well as one coder.** `gpt-oss:20b` is a little behind with the attacks and
far behind with the aggression. `granite4:3b` is further off with both, and its levels of aggression
are little better than chance.

**Percent agreement alone would mislead you.** Most comments contain no attack. So a machine that
always says `no_attack` agrees with the crowd on 87.8% of them, more than either model. For the
aggression, always saying `none` even beats the single coder. Alpha is not fooled: it is below 0
both times.

**Two models that agree can be wrong together.** The models have a far higher alpha with each other
than with the crowd. But of the 952 comments that `gpt-oss:20b` codes against the vote on the
attack, `granite4:3b` has the same wrong code for 701. So a second model is no test of the first.
Only human codes are.

### Which mistakes the models make

In these tables, the rows are the crowd's codes and the columns the model's. `granite4:3b` finds 666
of the 734 attacks. But it also sees one in 1,160 comments that have none by the vote:

| The crowd | `no_attack` | `attack` | No code |
| --- | --- | --- | --- |
| `no_attack` | 4,105 | 1,160 | 1 |
| `attack` | 68 | 666 | 0 |

`gpt-oss:20b` finds 661 of the attacks, with 879 false alarms:

| The crowd | `no_attack` | `attack` | No code |
| --- | --- | --- | --- |
| `no_attack` | 4,386 | 879 | 1 |
| `attack` | 73 | 661 | 0 |

So most mistakes go one way. For each attack that it misses, `granite4:3b` gives 17 false alarms,
and `gpt-oss:20b` gives 12. Of the comments that they call an attack, 64% and 57% have none by the
vote.

**In most of the false alarms, at least one coder marked an attack too.** The vote does not show
that, because it takes more than half of the coders. This is how often it happens in this
collection. The second row is there to compare:

| At least one coder marked an attack | `granite4:3b` | `gpt-oss:20b` |
| --- | --- | --- |
| In the false alarms | 930 of 1,160 (80%) | 766 of 879 (87%) |
| Where the model and the vote say no attack | 1,390 of 4,105 (34%) | 1,554 of 4,386 (35%) |

With eight or more coders for each comment, a single mark is not rare. About a third of the
comments have one even where the model and the vote say no attack. In the false alarms, it is more
than twice as common.

**Two figures were added when the answers were known:** this table, and the 701 mistakes that both
models share. Neither is in the list that was fixed before the first call. So take them as a hint
that still needs a test on other texts.

With the aggression, most mistakes go one way too. `granite4:3b` uses the level `slight` for only 4
comments and goes straight to `clear`:

| The crowd | `none` | `slight` | `clear` | `very` | No code |
| --- | --- | --- | --- | --- | --- |
| `none` | 2,926 | 4 | 1,894 | 376 | 1 |
| `slight` | 14 | 0 | 195 | 201 | 0 |
| `clear` | 2 | 0 | 48 | 198 | 0 |
| `very` | 2 | 0 | 9 | 130 | 0 |

`gpt-oss:20b` uses all four levels, but it is harsher than the crowd as well:

| The crowd | `none` | `slight` | `clear` | `very` | No code |
| --- | --- | --- | --- | --- | --- |
| `none` | 3,551 | 979 | 383 | 287 | 1 |
| `slight` | 27 | 70 | 156 | 157 | 0 |
| `clear` | 5 | 6 | 50 | 187 | 0 |
| `very` | 3 | 0 | 8 | 130 | 0 |

Where a model and the crowd differ, the model has the higher level in 99% of the comments
(`granite4:3b`) and in 98% (`gpt-oss:20b`). But `gpt-oss:20b` is closer: 62% of its differences are
a single step, and only 15% of those of `granite4:3b`. With the order, a single step counts less
than a larger one. So alpha rises from 0.16 to 0.34 for `gpt-oss:20b`, and only from 0.02 to 0.13
for `granite4:3b`.

### An attack that is not aggressive

No rule ties the two questions together. A comment can contain an attack and still be neutral, for
example when it reports an attack without any anger. This is how often `attack` and `none` stand
together in this collection:

| Who coded | Codes "attack" | With "none" beside it |
| --- | --- | --- |
| The single coders | 12,257 | 737 (6.0%) |
| The two standards | 734 | 19 (2.6%) |
| `granite4:3b` | 1,826 | 1 (0.1%) |
| `gpt-oss:20b` | 1,540 | 3 (0.2%) |

Single coders say `none` for 6.0% of the attacks that they mark, and the models almost never. Both
questions stood in one request here, and this study cannot say whether two requests would change
that.

## 4. Count the attacks

How many of the comments contain an attack? In a real study, nobody would have voted on all 6,000.
So 300 of them were drawn at random, and only their human codes are used here. As in the [first case
study](economic-news.md#4-count-the-tones-in-the-archive), the share is then estimated in three
ways: from the model's codes alone, from the 300 human codes alone, and from both with
[PPI++](../prevalence.md), which corrects the model's count by its mistakes on the 300. This is the
third way, for `gpt-oss:20b`:

```python
import json

with open(f"{study}/samples.json", encoding="utf-8") as file:
    sample = {str(number) for number in json.load(file)["sample_of_300"]}

few = [code for code in crowd if code["unit"] in sample]
prevalence = reliacode.variable_prevalence(
    codebook,
    reliacode.read_codes(codebook, few, run=runs["gpt-oss:20b"]),
    "attack",
    gold="the crowd",
    gold_rule=(
        "the middle code of all coders of a comment (at least eight), and the milder one when "
        "two are in the middle"
    ),
)
share = prevalence.category("attack").ppi
print(f"{share.value:.1%} [{share.low:.1%}, {share.high:.1%}]")
```

```text
11.8% [8.7%, 14.9%]
```

Here the crowd did vote on all the comments, so you can check each estimate. The last column has the
share from every vote:

| In this collection | The model alone | The 300 alone | With PPI++ | Every vote |
| --- | --- | --- | --- | --- |
| `granite4:3b` | 30.4% | 11.3% [7.7%, 14.9%] | 13.0% [10.0%, 16.0%] | 12.2% |
| `gpt-oss:20b` | 25.7% | 11.3% [7.7%, 14.9%] | 11.8% [8.7%, 14.9%] | 12.2% |

**Counting a model's codes gives far too many attacks.** `granite4:3b` counts 2.5 times as many as
the crowd, and `gpt-oss:20b` 2.1 times. Nothing in their codes tells you so.

**With 300 human codes, both models come within 1 point,** and both intervals hold the share. The
300 codes alone come about as close. What a model adds is a narrower interval. One sample can be
lucky, so the same was done with 1,000 other random samples of 300:

|  | Hold the share from every vote | Width in points |
| --- | --- | --- |
| The 300 alone | 96.9% | 7.4 |
| With `granite4:3b` | 95.1% | 6.5 |
| With `gpt-oss:20b` | 95.0% | 6.2 |

All three ways hold the share in at least 95 of 100 samples, as a 95% interval should. The intervals
are 12% narrower with `granite4:3b`, and 16% narrower with `gpt-oss:20b`. That is a real gain, but a
modest one. The human codes do most of the work.

### What to do with such codes

- **Judge no single comment by them, and no person.** For more than half of the comments that these
  models call an attack, the crowd's vote says no attack.
- **For a share, have people code a few hundred texts, drawn at random.** They correct the model's
  count, and the model's codes make the figure a little more precise.
- **For better codes, improve the codebook or take a larger model.** Test it on texts that are not
  in your final figures. This study changed neither the codebook nor a setting after the first
  answer. So it shows what a first try gives, and not the best that these models can do.

## 5. Print the methods text

```python
methods = reliacode.methods_text(
    codebook,
    run=runs["gpt-oss:20b"],
    ledger=ledger.summary(),
    reliability=reliability["gpt-oss:20b"],
    prevalence=prevalence,
    units="comments",
)
print(methods.text_markdown)
```

reliacode writes this text from the records above. The day is in UTC:

> The model `gpt-oss:20b` coded 5,999 comments for the 2 variables of the codebook "Personal attacks
> and aggression in Wikipedia discussions" (version 1.0, sha256:a049598d125a) on 27 December 2026
> (UTC). Each request held one of the comments, asked for all the variables and went to a local
> server, with temperature 0, seed 20261225, at most 2,000 output tokens, a JSON Schema for the
> answer and the extra request field `{"reasoning_effort": "low"}` (prompt sha256:ab5c4b3b1c87).
> Each answer was checked against the codebook's codes: every first answer could be used, and no
> code is missing. The coding took 5,999 calls with 3,981,296 input and 408,545 output tokens, and
> cost 0.00 USD at the prices read on 25 December 2026.
>
> Agreement between the crowd and the model was Krippendorff's alpha = 0.48 for "Personal attack"
> (nominal; 95% CI [0.46, 0.51]; 84% agreement; 5,999 comments) and 0.34 for "Aggression" (ordinal;
> 95% CI [0.31, 0.36]; 63% agreement; 5,999 comments). The intervals are percentile bootstrap
> intervals over comments (2,000 resamples, seed 20261225).
>
> The share of each code of "Personal attack" among the 5,999 comments the model coded was estimated
> by prediction-powered inference (PPI++; Angelopoulos, Duchi & Zrnic, 2023), which corrects the
> model's codes by the gold codes of 300 comments. The rule for the gold codes was: "the middle code
> of all coders of a comment (at least eight), and the milder one when two are in the middle". The
> weight of the model's codes, λ, was tuned for each code. The 95% intervals are normal intervals,
> and they assume that the gold comments are a random sample of the comments. Table S5 gives each
> estimate beside the figures from the gold comments alone and from the model's codes alone.
> Computed with reliacode 0.1.0.dev0.

`methods.still_to_write` lists what no record holds and you have to add, such as who the crowd is
and how you handled personal data. Say there that the texts stayed on your own computer. Name the
program with its version, and the model's id from `ollama list`. [Methods text](../methods.md) has
more on this.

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

You need git and [uv](https://docs.astral.sh/uv/), which installs the rest. The last line makes
every figure on this page again:

```bash
git clone https://github.com/obadaKraishan/reliacode
cd reliacode
uv run python examples/personal-attacks/figures.py
```

It asks no model and needs no comment. It takes less than a minute on a new computer and a few
minutes on an old one, with up to 2 GB of memory. It reads the codes of the people and of the models
from the repository, and it says whether every figure is the same as the published one.

To ask a model, you need the comments. **Read the warning at the top before you fetch them:**

```bash
uv run python examples/personal-attacks/load.py --fetch
```

This line downloads 136 MB from figshare and refuses a file that is not the one this study used. It
shows no comment. Delete the folder `examples/personal-attacks/data` when you are done.

The [folder of this study](../../examples/personal-attacks/) has everything else: the codes of the
people as counts, the codebook, the set-up, both runs with their ledgers and methods texts, and the
script that asks the models.

## References

- Angelopoulos, A. N., Duchi, J. C., & Zrnic, T. (2023). *PPI++: Efficient prediction-powered
  inference* (arXiv:2311.01453). arXiv. https://doi.org/10.48550/arXiv.2311.01453
- Dixon, L., Li, J., Sorensen, J., Thain, N., & Vasserman, L. (2018). Measuring and mitigating
  unintended bias in text classification. In *Proceedings of the 2018 AAAI/ACM Conference on AI,
  Ethics, and Society* (pp. 67-73). https://doi.org/10.1145/3278721.3278729
- Wulczyn, E., Thain, N., & Dixon, L. (2017). Ex machina: Personal attacks seen at scale. In
  *Proceedings of the 26th International Conference on World Wide Web* (pp. 1391-1399).
  https://doi.org/10.1145/3038912.3052591
