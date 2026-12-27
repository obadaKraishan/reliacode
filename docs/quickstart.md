# Quickstart

This page takes you from an empty folder to a methods text in about 15 minutes. You write a small
codebook, a language model on your own computer codes a dozen comments with it, and you measure
how far the model agrees with two people who coded the same comments.

Everything here is invented: the plan to close Main Street to cars on Saturdays, the comments on
it, the two coders, Maya and Ben, and the model's answers. **A real model will answer differently,
so your figures will differ from the ones shown.** A dozen comments are also far too few for a
study. They are enough to see how the steps fit together.

## 1. Install reliacode and a model

You need Python 3.10 or newer, and [Ollama](https://ollama.com), a free program that runs language
models on your own computer. In a terminal, make a folder and install reliacode from GitHub:

```bash
mkdir car-free-saturdays
cd car-free-saturdays
python3 -m venv .venv
source .venv/bin/activate
pip install "git+https://github.com/obadaKraishan/reliacode"
```

On Windows, type `cmd` first and press Enter, because PowerShell can refuse the line that turns on
the environment. Then write `python` instead of `python3`, and `.venv\Scripts\activate` instead of
the line that starts with `source`.

If your computer has no git, install the zip file instead:
`pip install https://github.com/obadaKraishan/reliacode/archive/refs/heads/main.zip`.

Start Ollama (open its app, or run `ollama serve` in a second terminal) and download a model of
about 2 GB:

```bash
ollama pull granite4:3b
```

## 2. Write the codebook

The codebook says what to code and how to decide. Save this one in the folder as `codebook.yaml`:

```yaml
name: car-free-saturdays
version: "1.0"
title: Reader comments on car-free Saturdays
unit_of_analysis: One reader comment.
variables:
  - name: stance
    label: Stance on the plan
    definition: What the writer thinks of closing Main Street to cars on Saturdays.
    decision_rules:
      - Code the writer's own view, not a view that the writer reports.
    categories:
      - code: support
        label: For the plan
        definition: The writer welcomes the plan or asks for more of it.
        examples:
          - Finally, a street where my kids can run around.
      - code: oppose
        label: Against the plan
        definition: The writer rejects the plan or names only harms.
        examples:
          - Nobody will come downtown to shop anymore.
      - code: unclear
        label: No clear stance
        definition: The writer takes no side, or gives both sides the same weight.
```

The model gets the same definitions, examples and decision rule that you would give to people.
[The codebook format](codebook-format.md) lists everything a codebook can hold.

## 3. Let the model code the comments

Save the comments as `comments.csv`:

```csv
id,text
c01,About time! I would walk downtown every Saturday.
c02,My bakery will lose its best day of the week.
c03,Does anyone know when the council votes on this?
c04,"Great idea, and please do Sundays too."
c05,So where are we supposed to park now?
c06,"Quieter, cleaner, safer. Yes."
c07,The buses are full already. This makes it worse.
c08,"My neighbor hates the plan, but I cannot wait."
c09,Another Saturday with the road closed? No thanks.
c10,It may help the cafes and hurt the hardware store.
c11,I have driven down Main Street for forty years and I want to keep doing it.
c12,The article does not say who pays for the barriers.
```

Now start `python` in the same terminal, or open a notebook in the folder. Keep it open to the
end, because each step uses what the step before it made.

In the terminal, paste one block at a time. After pasting a block, press Enter until `>>>` is back.

```python
import csv

import reliacode

codebook = reliacode.load_codebook("codebook.yaml")
with open("comments.csv", encoding="utf-8", newline="") as file:
    comments = {row["id"]: row["text"] for row in csv.DictReader(file)}

backend = reliacode.OpenAICompatibleBackend(
    "http://localhost:11434/v1", "granite4:3b", seed=1, timeout=300
)
ledger = reliacode.Ledger("ledger.jsonl")
run = reliacode.code(codebook, comments, backend=backend, ledger=ledger)

for row in run.table():
    print(row["unit"], row["stance"])
```

```text
c01 support
c02 oppose
c03 unclear
c04 support
c05 oppose
c06 support
c07 oppose
c08 oppose
c09 oppose
c10 oppose
c11 oppose
c12 unclear
```

`code()` asks the model about one comment at a time and checks each answer against the three codes.
Nothing leaves your computer. On a fast Mac, all twelve answers took about ten seconds, mostly to
load the model. An older computer needs longer. The run keeps how each code was obtained. The
ledger, in the file `ledger.jsonl`, keeps a line for every call, without the comment and without the
answer. If you run these lines again, the model is asked again and the ledger grows. A run that takes
hours should have [a state file](backends.md#long-runs-going-on-after-a-stop) too, so that the same
lines go on after a stop.

## 4. Compare the model with two people

Maya and Ben coded the same comments with the same codebook. Save their codes as `codes.csv`, with
one line per comment and coder:

```csv
unit,coder,variable,value
c01,maya,stance,support
c02,maya,stance,oppose
c03,maya,stance,unclear
c04,maya,stance,support
c05,maya,stance,oppose
c06,maya,stance,support
c07,maya,stance,oppose
c08,maya,stance,support
c09,maya,stance,oppose
c10,maya,stance,unclear
c11,maya,stance,oppose
c12,maya,stance,unclear
c01,ben,stance,support
c02,ben,stance,oppose
c03,ben,stance,unclear
c04,ben,stance,support
c05,ben,stance,unclear
c06,ben,stance,support
c07,ben,stance,oppose
c08,ben,stance,support
c09,ben,stance,oppose
c10,ben,stance,unclear
c11,ben,stance,oppose
c12,ben,stance,unclear
```

```python
codes = reliacode.read_codes(codebook, "codes.csv", run=run)  # the model is "model"
people = reliacode.variable_reliability(codebook, codes, "stance", coders=["ben", "maya"], seed=1)
with_model = reliacode.variable_reliability(
    codebook, codes, "stance", coders=["maya", "model"], seed=1
)

for result in (people, with_model):
    alpha = result.alpha
    low, high = alpha.interval.low, alpha.interval.high
    print(" and ".join(result.coders), f"alpha {alpha.value:.2f}, 95% CI [{low:.2f}, {high:.2f}]")
```

```text
ben and maya alpha 0.88, 95% CI [0.60, 1.00]
maya and model alpha 0.74, 95% CI [0.32, 1.00]
```

Krippendorff's alpha is 1 when the coders always agree, and 0 when they agree no more than chance
would have it. The two people set the standard for the model. The confidence intervals show why a
dozen comments are too few: the model's alpha could be anything from poor to perfect.
[Reliability](reliability.md) explains the figures.

## 5. Read where they differ

Alpha does not say what went wrong, so read the comments that Maya and the model coded differently:

```python
maya = {row["unit"]: row["value"] for row in codes.rows() if row["coder"] == "maya"}
for row in run.table():
    unit, answer = row["unit"], row["stance"]
    if answer != maya[unit]:
        print(f"{unit}: maya {maya[unit]}, model {answer}")
        print("    ", comments[unit])
```

```text
c08: maya support, model oppose
     My neighbor hates the plan, but I cannot wait.
c10: maya unclear, model oppose
     It may help the cafes and hurt the hardware store.
```

In c08 the model coded the neighbor's view, although the decision rule asks for the writer's own.
In c10 it saw the harm and passed over the gain. In a study you would now make the codebook
clearer and measure the agreement again on new comments. The old ones helped you to write it, so
they no longer show how well it works on other texts.

## 6. Print the methods text

The records now hold what a methods section has to report. `methods_text()` writes it:

```python
methods = reliacode.methods_text(
    codebook,
    units="comments",
    run=run,
    ledger=ledger.summary(),
    reliability=[people, with_model],
)
methods.save("methods.md", "supplement.md")
print(methods.text_markdown)
```

> The model `granite4:3b` coded 12 comments for the one variable of the codebook "Reader comments on
> car-free Saturdays" (version 1.0, sha256:2515b4cd4dae) on 24 December 2026 (UTC). Each request
> held one of the comments, asked for one variable and went to a local server, with temperature 0,
> seed 1 and a JSON Schema for the answer (prompt sha256:6da8b120fca2). Each answer was checked
> against the codebook's codes: every first answer could be used, and no code is missing. The
> coding took 12 calls with 3,113 input and 108 output tokens. No prices were given, so no cost is
> reported.
>
> Agreement between ben and maya was Krippendorff's alpha = 0.88 for "Stance on the plan" (nominal;
> 95% CI [0.60, 1.00]; 92% agreement; 12 comments). Agreement between maya and the model was
> Krippendorff's alpha = 0.74 for "Stance on the plan" (nominal; 95% CI [0.32, 1.00]; 83% agreement;
> 12 comments). The intervals are percentile bootstrap intervals over comments (2,000 resamples,
> seed 1). Computed with reliacode 0.1.0.

One part should be the same in your text: `sha256:2515b4cd4dae` is the fingerprint of the codebook.
If you see it too, you used exactly the codebook above.

The text is in `methods.md` now, and `supplement.md` has the tables, the full prompt and any notes
on the figures. Some things are in no record, so you write them yourself:

```python
for point in methods.still_to_write:
    print("-", point)
```

> - The model's provider, its size and where to find it, and any change made to it, such as
>   fine-tuning.
> - Where the comments come from, and how they were chosen.
> - How the comments for the agreement figures were chosen, and why that many.
> - Who ben and maya are, how they were trained, whether they worked independently of each other and
>   of the model, and how their differences were settled.
> - How personal data in the comments was handled.
> - Where readers can find the code and the codebook.
> - Funding and competing interests.

## Where to go next

- **How common is each code?** [Prevalence](prevalence.md) corrects the model's shares with a
  random sample that people coded. A dozen comments are too few for that, so this page leaves it
  out.
- **Your own codebook,** with ordered categories too: [The codebook format](codebook-format.md).
- **Another model, a hosted service, or all variables in one call:** [Backends](backends.md).
- **What a hosted service gets to see:** [Privacy](privacy.md).
- **Prices, and a budget that stops a run:** [The ledger](ledger.md).
- **More coders, missing codes, and Cohen's kappa:** [Reliability](reliability.md).
- **LaTeX and Word, and what the supplement holds:** [Methods text](methods.md).
