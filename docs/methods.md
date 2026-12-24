# Methods text: a methods section and its supplement, from the records

reliacode records how every code was obtained: the model and its settings, the prompts, the calls
and their cost, how far the coders agree and how each share was estimated.
`reliacode.methods_text()` turns these records into text for a paper: up to three short
paragraphs for the methods section, and a supplement with the tables, the notes and the prompts
behind them. Both come in Markdown and in LaTeX, with the same words.

It computes nothing: every figure is a record's own figure, rounded for print. It claims nothing
that no record holds, such as that the coders worked independently, and it says what is missing.
What only you can say comes as a list beside the text.

## An example

A model coded 2,000 invented comments, 1,000 from a forum and 1,000 from a news site, with the
codebook in [`examples/codebooks/incivility.yaml`](../examples/codebooks/incivility.yaml). Two
coders, anna and ben, coded 100 comments from each site for the variable `incivility_form`. The
study kept four files: the run, saved as in [docs/backends.md](backends.md), the ledger, the
coders' codes and the site of each comment.

```python
import csv
from pathlib import Path

import reliacode

codebook = reliacode.load_codebook("examples/codebooks/incivility.yaml")
saved = Path("coding-run.json").read_text(encoding="utf-8")
run = reliacode.CodingRun.model_validate_json(saved)

prices = reliacode.PriceTable(
    currency="USD",
    read_on="2026-11-19",
    prices={"example-model": reliacode.ModelPrice(input_per_million=0.5, output_per_million=1.5)},
)  # an invented model and invented prices
ledger = reliacode.summarize(reliacode.read_ledger("ledger.jsonl"), prices)

codes = reliacode.read_codes(codebook, "human_codes.csv", run=run)  # the model is "model"
people = reliacode.variable_reliability(
    codebook, codes, "incivility_form", coders=["anna", "ben"], seed=20261224
)
model = reliacode.variable_reliability(
    codebook, codes, "incivility_form", coders=["anna", "model"], seed=20261224
)

with open("sites.csv", encoding="utf-8", newline="") as file:
    sites = {row["unit"]: row["site"] for row in csv.DictReader(file)}
prevalence = reliacode.variable_prevalence(
    codebook, codes, "incivility_form", gold=["anna", "ben"], strata=sites
)
```

Give `methods_text()` the codebook, the records you have, and the plural noun for what was coded:

```python
methods = reliacode.methods_text(
    codebook,
    run=run,
    ledger=ledger,
    reliability=[people, model],
    prevalence=prevalence,
    units="comments",
)
print(methods.text_markdown)
```

It prints this text (every figure in it comes from the invented data):

> The model `example-model`, which the server named `example-model-2026-10`, coded 2,000 comments
> for the 2 variables of the codebook "Incivility in reader comments (example)" (version 0.1,
> sha256:0a56109f1da2) between 2 and 4 December 2026 (UTC). Each request held one of the comments,
> asked for all the variables and went to api.example.org, with temperature 0, seed 7, at most 200
> output tokens and a JSON Schema for the answer (prompt sha256:800190f91c21). Each answer was
> checked against the codebook's codes: 31 of the 2,000 first answers could not be used as they
> were and the model was asked once more, and 3 of the 4,000 codes are missing. The coding took
> 2,033 calls with 1,903,211 input and 41,022 output tokens, and cost 1.01 USD at the prices read
> on 19 November 2026. The tokens and the cost leave out 2 failed calls, which could not be
> counted.
>
> Agreement between anna and ben was Krippendorff's alpha = 0.94 for "Main form of incivility"
> (nominal; 95% CI [0.90, 0.98]; 97% agreement; 200 comments). Agreement between anna and the model
> was Krippendorff's alpha = 0.84 for "Main form of incivility" (nominal; 95% CI [0.76, 0.91]; 91%
> agreement; 200 comments). The intervals are percentile bootstrap intervals over comments (2,000
> resamples, seed 20261224). No agreement is reported for "Severity".
>
> The share of each code of "Main form of incivility" among the 2,000 comments the model coded was
> estimated by prediction-powered inference (PPI++; Angelopoulos, Duchi & Zrnic, 2023), which
> corrects the model's codes by the gold codes of 200 comments from 2 strata. The gold codes are
> those of anna and ben; where they differ (6 comments), each code counts as the share of the coders
> who gave it. The weight of the model's codes, λ, was tuned for each code. The 95% intervals are
> normal intervals, and they assume that the gold comments are a random sample of the comments
> within each stratum. The 95% intervals of "Accusation of lying", "Vulgarity" and "Pejorative for
> speech" may fall short of 95% coverage, because few gold comments have the code or lack it: fewer
> than 10 in the whole sample, or fewer than 5 in a stratum with at least 10% of the comments. Table
> S7 gives each estimate beside the figures from the gold comments alone and from the model's codes
> alone. Computed with reliacode 0.1.0.

`methods.text_latex`, `methods.supplement_markdown` and `methods.supplement_latex` hold the rest.
Save the text and the supplement in the format you work in:

```python
methods.save("methods.md", "supplement.md")
methods.save("methods.tex", "supplement.tex")
```

The end of a file's name picks its format. A file that exists is replaced, so make your own
changes in a copy. You can see the whole supplement of this example in
[`tests/fixtures/methods/supplement.md`](../tests/fixtures/methods/supplement.md).

For Word, convert the Markdown files, for example with [pandoc](https://pandoc.org):
`pandoc supplement.md -o supplement.docx`. Its reader of LaTeX leaves out some signs, so start from
the `.md` files.

## What you still have to write

The text holds what the records hold. A reader needs more, and `still_to_write` lists it, with
only the points that fit what you gave:

```python
for point in methods.still_to_write:
    print("-", point)
```

```text
- The model's provider, its size and where to find it, and any change made to it, such as fine-tuning.
- Where the comments come from, and how they were chosen.
- How the comments for the agreement figures were chosen, and why that many.
- How the gold comments were drawn. The prevalence intervals assume a random sample within each stratum.
- Who anna and ben are, how they were trained, whether they worked independently of each other and of the model, and how their differences were settled.
- How personal data in the comments was handled.
- Where readers can find the code and the codebook.
- Funding and competing interests.
```

## What each record adds

Every record is optional, but give at least one.

| Give | The text gives | The supplement adds |
|---|---|---|
| `run=`: what `code()` or `code_in_batches()` returned | the model, the units, the variables, the days, the server, the settings sent, the prompt's hash, the second asks and the missing codes | every setting, also those not sent, the whole hashes, the times, the missing codes of each variable, and the prompts |
| `ledger=`: its summary, `ledger.summary()` or `summarize()` | the calls, the tokens and the cost, and the calls these leave out | the same for each model, and how the calls ended |
| `reliability=`: a result, or a list of them | who was compared, and for each variable alpha with its interval, the level of measurement, the percent agreement and the units | kappa, and how often each coder gave each code |
| `prevalence=`: a result, or a list of them | the method, the units, the gold codes, the weight, what the intervals assume, and the codes whose intervals may be too narrow | every estimate with its interval, beside the gold-only and the model-only figures, the units left out and the strata |

Every note that a result carries, and the reason for every figure that is not defined, is in the
supplement in full, with the references of the methods used.

What is missing is said, not left out. For example:

| When | The text says |
|---|---|
| no ledger is given with the run | `The numbers of calls and tokens and the cost were not given.` |
| no run is given with the ledger | `The model's settings were not given.` |
| the ledger was summarized without prices | `No prices were given, so no cost is reported.` |
| a model coded, and no agreement is given | `No agreement with human coders is reported.` |
| one of the variables coded has no agreement figures | `No agreement is reported for "Severity".` |
| the agreement given is between people only | `None of these coders is recorded as the model.` |
| alpha is not defined for a variable | `Krippendorff's alpha between anna and ben is not defined for "Severity" (ordinal; 100% agreement; 4 comments); the reason is in the supplement.` |
| the answers came from `FakeBackend` | `A test backend gave scripted answers for 2 comments ..., so no model was used.` |

## How figures are printed

- **Decimals.** Alpha, kappa and λ have two, shares one, the percent agreement none and costs two.
- **Rounding.** A rounded figure never claims a bound it did not reach. An alpha of 0.997 is
  "above 0.99", not 1.00, and a share of 0.03% is "below 0.1%", not 0.0%.
- **Many variables.** Up to five variables get their figures in the text. With more, the text
  names the variables with the lowest and the highest alpha and points to the table. The sentence
  on intervals that may be too narrow names up to ten codes. With more, it gives their number, and
  the table marks each one with †.
- **Labels.** Variables and codes appear by their labels from the codebook, in quotation marks. The
  supplement's tables give the name or the code beside each label.

## What is refused

A record made with another codebook is refused, and the message names it. So is a ledger that also
holds the calls of another run, because their cost would be reported as this run's. The message
then shows how to summarize only the right lines, such as those with the run's prompts:

```python
hashes = {prompt.hash for prompt in run.prompts}
lines = [line for line in reliacode.read_ledger("ledger.jsonl") if line.prompt_hash in hashes]
ledger = reliacode.summarize(lines, prices)
```

For several runs, write a text for each.

## What to read before you publish

These things stay out of both the text and the supplement: the ids of the units, the coded texts,
the model's answers, the reasons for missing codes (they can quote an answer), the ids of requests
and batches, the paths of files, and the addresses of local and private servers.

These are printed as they are, so read them first:

- **The names of the coders and of the strata.** A coder's name can be a person's name. To print
  another one, change it in the file of codes and make the results again.
- **The codebook's words, and the prompts, which hold all of them.** An example in a codebook can
  quote a real comment. `methods_text(..., prompts=False)` leaves the prompts out, and the
  supplement then says so.
- **The gold rule and the extra request fields** (`gold_rule=` and `extra_body=`), word for word.
- **The address of a hosted service.** It can hold the name of an account. A private server with a
  name that looks public cannot be told from a hosted service, so its address is printed too.

## The LaTeX files

The text needs no package. The supplement needs `longtable` and `booktabs`, as its first line
says. This is a whole document around the two files:

```latex
\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{longtable}
\usepackage{booktabs}
\setlength{\emergencystretch}{3em}

\begin{document}

\section*{Method}
\input{methods}

\clearpage
\input{supplement}

\end{document}
```

- The two font lines, `fontenc` and `lmodern`, give straight quotation marks in the notes and the
  prompts. In your own document, keep the fonts you have.
- The straight apostrophes in the prompts need a LaTeX from 2020 or later. With an older one, add
  `\usepackage{textcomp}`.
- `\emergencystretch` lets the spaces of a line widen further. Without it, a line with an interval
  such as [0.90, 0.98], which never breaks, can run into the margin. Set it in your own document
  too.
- The supplement's tables are numbered S1, S2 and so on. They leave the numbers of your own tables
  as they are.
- `longtable` works in one column only. In a paper with two columns, put `\onecolumn` before the
  supplement, or make it a document of its own.
- pdfLaTeX has no letters for many scripts, such as Arabic or Chinese. For a codebook in one of
  them, compile with XeLaTeX or LuaLaTeX, and in place of the two font lines load `fontspec` and
  choose a font that has the script, for the text (`\setmainfont`) and for the prompts
  (`\setmonofont`).

## What reporting guidelines ask for

GUIDE-LLM is a checklist of 14 items for studies in the behavioral and social sciences that use
large language models (Feuerriegel et al., 2026). The table says, in our words, what each item asks
for, where `methods_text()` puts it, and what stays with you.

| Item | It asks for | In the text or the supplement | Yours to write |
|---|---|---|---|
| A.1 | what the model was used for | the text: the variables it coded, and for how many units | why a model, and any other step of the study that used one |
| A.2 | how much was automatic, and what people did | the text: which codes are the model's and which are the coders' | who looked at the model's answers, and when |
| B.1 | the model's name, provider, size, exact version, days of use and link | the text: the name asked for, the name the server gave, and the days | the provider, the size and the link |
| B.2 | how the model was reached, and whether in a chat or in separate calls | the text: the server or "a local server", the batches, and that each request held one unit | nothing more |
| B.3 | the settings, and how often the model was run | the text: the settings sent. The supplement: every setting, also those not sent | the number of runs, if there were several, and how a local model was compressed (its quantization) |
| B.4 | changes to the model or help it had, such as fine-tuning, search or tools | the text or the supplement: the extra request fields, if any were sent | any such change, or that there was none |
| B.5 | whether the model remembered earlier conversations | the text: each request held one unit | whether the service has a memory of its own |
| C.1 | the exact prompts | the supplement: every message as sent. The text: the prompt's hash | nothing more, unless you left the prompts out |
| C.2 | instructions for the whole system | the supplement: the system message | instructions that the service adds, if you know them |
| D.1 | how personal or sensitive data was handled | the text: which server got the units | consent, what was taken out of the units first, and what the service keeps |
| E.1 | how people checked the model's answers | the text and the supplement: the agreement, and the gold codes that correct the shares | who the coders were, how they were trained, how the units they coded were drawn, and how differences were settled |
| E.2 | what was done with the answers afterward | the text: the check of each answer, the second asks and the missing codes | any change to the codes after that, such as merging two of them |
| F.1 | the code and scripts | the text: the version of reliacode. The supplement: the whole hashes of the codebook and the prompts | where readers find your code and the codebook |
| G.1 | funding, support and other relationships | nothing | all of it |

For the agreement between coders, Lombard, Snyder-Duch and Bracken (2002) ask for nine things. The
list follows the version that the authors keep on their
[page on intercoder reliability](http://matthewlombard.com/reliability/):

| They ask for | In the text or the supplement | Yours to write |
|---|---|---|
| the size of the reliability sample, and how and why it was drawn that way | the text: its size | how, and why |
| how it relates to the full sample | the text: how many units the model coded | whether the sample is part of them |
| the number of coders, and whether the researchers are among them | the text: the coders compared | who they are |
| how much each coder coded | the units of each comparison | the rest |
| the index, and why it was chosen | the text: Krippendorff's alpha. The supplement: Cohen's kappa too | why |
| the level of each index for each variable | the text or the supplement: every variable by itself, never one figure for all | nothing more |
| the hours of training | nothing | all of it |
| how disagreements were settled | the text: how units with different gold codes were counted, or your `gold_rule=` | any discussion or third coder |
| where to find the coding instructions | the supplement: the prompts hold the codebook's definitions and rules | where the codebook is |

They also warn against reporting percent agreement alone. The text gives it beside alpha.

## References

- Feuerriegel, S., Barrie, C., Crockett, M. J., Globig, L. K., McLoughlin, K. L., Mirea, D.-M.,
  Spirling, A., Yang, D., Althoff, T., Antoniak, M., Argyle, L. P., Ashokkumar, A., Atari, M.,
  Bailey, H., Bauer, K., Bhatt, U., Chai, Y., Chakraborty, T., Chandra, Y., ... Horta Ribeiro, M.
  (2026). A reporting checklist for large language models in behavioural science. *Nature Human
  Behaviour, 10*(7), 1182-1186. https://doi.org/10.1038/s41562-026-02492-7
- Lombard, M., Snyder-Duch, J., & Bracken, C. C. (2002). Content analysis in mass communication:
  Assessment and reporting of intercoder reliability. *Human Communication Research, 28*(4),
  587-604. https://doi.org/10.1111/j.1468-2958.2002.tb00826.x (A correction appeared in 2003:
  *29*(3), 469-472, https://doi.org/10.1111/j.1468-2958.2003.tb00850.x)

The references of the methods that a text names are in its supplement, and in
[docs/reliability.md](reliability.md) and [docs/prevalence.md](prevalence.md).
