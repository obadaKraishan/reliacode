# Methods supplement

## Codebook, model and settings

**Table S1.** Codebook, model and settings

| Item | Value |
| :--- | :--- |
| Codebook | "Incivility in reader comments (example)" (`incivility`) |
| Version of the codebook | 0.1 |
| Hash of the codebook | `sha256:0a56109f1da29f0242fae1edf057785de91e1f0d2474227e977764aaa2b234dd` |
| Variables coded | 2 of 2: "Main form of incivility" (`incivility_form`) and "Severity" (`severity`) |
| Units | 2,000 comments |
| Requests | one for all the variables of a unit (recipe `per_unit`) |
| Rules across variables | none |
| Hash of the prompt | `sha256:800190f91c21642b3239b272c92d3e04d79ecf3561db9003482a435f7460a58d` |
| First answer | 2 December 2026, 09:00:00 UTC |
| Last answer | 4 December 2026, 03:17:30 UTC |
| Answers | 2,031 (2,000 to first asks, 31 to later asks) |
| Model asked for | `example-model` |
| Model named by the server | `example-model-2026-10` (2,031 answers) |
| Server | <https://api.example.org/v1/chat/completions> |
| Temperature | 0 |
| Seed | 7 |
| Limit on output tokens | 200 |
| JSON Schema for the answer | sent; it allows only the codes of the codebook |
| Effort | not sent |
| Thinking setting | not sent |
| Prompt cache | not sent |
| Extra request fields | not sent |
| API version | not sent |
| Computed with reliacode | 0.1.0 |
| Supplement written with reliacode | 0.1.0 |

## Missing codes

**Table S2.** Results for each variable, and how many of them have no usable code

| Variable | Results | Missing codes |
| :--- | ---: | ---: |
| "Main form of incivility" (`incivility_form`) | 2,000 | 0 |
| "Severity" (`severity`) | 2,000 | 3 |

## Agreement between coders

Alpha is Krippendorff's alpha (Hayes & Krippendorff, 2007; Krippendorff, 2011). Kappa is Cohen's kappa (Cohen, 1960), which compares two coders. The share of a code is taken over the comments that the coder and at least one other of the coders compared have coded.

**Table S3.** Agreement between anna and ben

| Variable | Level | Units | Percent agreement | Alpha | Kappa |
| :--- | :--- | ---: | ---: | :--- | :--- |
| "Main form of incivility" (`incivility_form`) | nominal | 200 | 97% | 0.94 [0.90, 0.98] | 0.94 [0.90, 0.98] |

The intervals in brackets are percentile bootstrap intervals over comments (95%, 2,000 resamples, seed 20261224).

**Table S4.** How often anna and ben gave each code of "Main form of incivility"

| Code | anna (%) | ben (%) |
| :--- | ---: | ---: |
| "None" (`none`) | 64.0 | 63.0 |
| "Name-calling" (`name_calling`) | 11.0 | 13.0 |
| "Aspersion" (`aspersion`) | 20.0 | 19.0 |
| "Accusation of lying" (`lying`) | 2.0 | 2.0 |
| "Vulgarity" (`vulgarity`) | 3.0 | 3.0 |
| "Pejorative for speech" (`pejorative_for_speech`) | 0.0 | 0.0 |

**Table S5.** Agreement between anna and the model

| Variable | Level | Units | Percent agreement | Alpha | Kappa |
| :--- | :--- | ---: | ---: | :--- | :--- |
| "Main form of incivility" (`incivility_form`) | nominal | 200 | 91% | 0.84 [0.76, 0.91] | 0.84 [0.76, 0.91] |

The intervals in brackets are percentile bootstrap intervals over comments (95%, 2,000 resamples, seed 20261224).

**Table S6.** How often anna and the model gave each code of "Main form of incivility"

| Code | anna (%) | the model (%) |
| :--- | ---: | ---: |
| "None" (`none`) | 64.0 | 59.0 |
| "Name-calling" (`name_calling`) | 11.0 | 11.0 |
| "Aspersion" (`aspersion`) | 20.0 | 25.0 |
| "Accusation of lying" (`lying`) | 2.0 | 2.0 |
| "Vulgarity" (`vulgarity`) | 3.0 | 3.0 |
| "Pejorative for speech" (`pejorative_for_speech`) | 0.0 | 0.0 |

## Prevalence

PPI is prediction-powered inference (PPI++; Angelopoulos, Bates et al., 2023; Angelopoulos, Duchi & Zrnic, 2023), which corrects the model's codes by the gold codes. Gold only is the estimate from the gold comments alone. Model only is the share in the model's codes, with the model's errors. The weight of the model's codes, λ, runs from 0 to 1. The effective number of gold units is how many gold comments alone would give an interval as narrow as that of PPI. In a stratified sample, each stratum counts by its share (Fisch et al., 2024).

**Table S7.** Estimated share of each code of "Main form of incivility"

| Code | PPI (%) | Gold only (%) | Model only (%) | λ | Effective gold units |
| :--- | :--- | :--- | ---: | ---: | ---: |
| "None" (`none`) | 63.8 [59.8, 67.8] | 63.5 [56.8, 70.2] | 59.4 | 0.76 | 555 |
| "Name-calling" (`name_calling`) | 12.1 [10.5, 13.7] | 12.0 [7.6, 16.4] | 11.1 | 0.90 | 1,492 |
| "Aspersion" (`aspersion`) | 19.5 [15.8, 23.2] | 19.5 [14.1, 24.9] | 25.0 | 0.64 | 432 |
| "Accusation of lying" (`lying`) † | 1.7 [1.1, 2.3] | 2.0 [0.1, 3.9] | 1.7 | 1.00 | 2,360 |
| "Vulgarity" (`vulgarity`) † | 2.8 [2.1, 3.5] | 3.0 [0.7, 5.3] | 2.8 | 0.98 | 2,236 |
| "Pejorative for speech" (`pejorative_for_speech`) † | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | not defined | not defined |

The intervals in brackets are 95% intervals, normal (central limit theorem). The weight λ was tuned for each code. The gold codes are those of anna and ben.

† Few gold comments have this code or lack it, so its intervals may cover less than 95%. The notes give the counts.

**Table S8.** Numbers of units behind the estimates in Table S7

| Variable | With a model code | Without a model code | Gold | Gold, coders differ | Left out of gold, no gold code | Left out of gold, no model code |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| "Main form of incivility" (`incivility_form`) | 2,000 | 0 | 200 | 6 | 0 | 0 |

**Table S9.** Strata behind the estimates in Table S7

| Stratum | With a model code | Gold | Share of the units (%) |
| :--- | ---: | ---: | ---: |
| forum | 1,000 | 100 | 50.0 |
| news | 1,000 | 100 | 50.0 |

## Calls, tokens and cost

**Table S10.** Calls, tokens and cost

| Item | `example-model` |
| :--- | ---: |
| Calls | 2,033 |
| Answer used | 1,997 |
| Answer not usable, asked again | 31 |
| Last answer not usable | 3 |
| No answer (failed calls) | 2 |
| Input tokens | 1,903,211 |
| Output tokens | 41,022 |
| Calls without token counts | 2 |
| Cost (USD) | 1.01 |
| Calls without a cost | 2 |

The tokens and the cost are summed over the calls that have them. The prices were read on 19 November 2026.

## Notes

These are the notes that reliacode keeps with its figures, word for word. The pages they name are in its documentation.

### Table S7: prevalence

- "Main form of incivility" (`incivility_form`): The model-only figure is the share of the units with a model code that the model gave each code. It has no interval, and it carries the model's errors, which the PPI figure corrects. The gold coders gave different codes to 6 units. Each counts as the share of the coders who gave each code.
- "Accusation of lying" (`lying`): The tuned weight was 1.07, above 1, so it is set to 1 (plain PPI). Only 4 of the 200 gold units have "lying" (fewer than 10), so the normal interval may be poor. The strata "forum" (50% of the population; 0 of 100 gold units) and "news" (50% of the population; 4 of 100 gold units) each hold a large share of the population, but few of their gold units have "lying" (fewer than 5 in each), so the interval may cover less than its nominal 95%. See "How well the interval covers" at <https://obadakraishan.github.io/reliacode/prevalence.html#how-well-the-interval-covers>.
- "Vulgarity" (`vulgarity`): Only 6 of the 200 gold units have "vulgarity" (fewer than 10), so the normal interval may be poor. The stratum "news" holds 50% of the population, but only 0 of its 100 gold units have "vulgarity" (fewer than 5), so the interval may cover less than its nominal 95%. See "How well the interval covers" at <https://obadakraishan.github.io/reliacode/prevalence.html#how-well-the-interval-covers>.
- "Pejorative for speech" (`pejorative_for_speech`): No tuned weight: the model gave "pejorative\_for\_speech" to every unit or to none within each stratum, so its codes say nothing about which units have it. The PPI figure is the classical one. Only 0 of the 200 gold units have "pejorative\_for\_speech" (fewer than 10), so the normal interval may be poor. The strata "forum" (50% of the population; 0 of 100 gold units) and "news" (50% of the population; 0 of 100 gold units) each hold a large share of the population, but few of their gold units have "pejorative\_for\_speech" (fewer than 5 in each), so the interval may cover less than its nominal 95%. See "How well the interval covers" at <https://obadakraishan.github.io/reliacode/prevalence.html#how-well-the-interval-covers>. The PPI interval has no width: its variance is 0, so it understates the uncertainty. The classical interval has no width: its variance is 0, so it understates the uncertainty. No effective number of gold units: the PPI variance is 0.

## Prompts

In these messages, `{text}` stands for the text to code, `{problems}` for what was wrong with the answer and `{names}` for the names of the variables.

### System message

```text
You are a careful coder in a quantitative content analysis. Code every variable below for the text you are given, following the codebook below exactly.

Codebook: Incivility in reader comments (example), version 0.1
About this codebook: The main form of incivility in a reader comment, and how severe the comment is. Adapted from Coe, Kenski and Rains (2014) to show the reliacode codebook format, including an ordinal variable; not a validated instrument.
Unit of analysis: One reader comment posted below a news article.
Language of the texts: en
General instructions: Code the comment as written, without guessing at sarcasm that the text does not signal. Disagreement, however strong, is not incivility on its own.

Variable: incivility_form (Main form of incivility)
Definition: The most prominent form of uncivil language in the comment.
Decision rules:
- If the comment uses more than one form, code the one that takes up most of the comment.
- If two forms are equally prominent, code the one that appears first.
- Quoting someone else's uncivil words in order to criticize them is not incivility.

Categories (choose exactly one):
- none (None): The comment contains no uncivil language.
  Example: "I disagree with the plan, but the author makes fair points about the costs."
- name_calling (Name-calling): Insulting or belittling words aimed at a person or a group of people.
  Example: "Only a clown would vote for this mayor."
- aspersion (Aspersion): Disparaging remarks about an idea, plan, policy or action, rather than about a person.
  Example: "This is the dumbest budget proposal I have ever read." (The insult is aimed at the proposal, not at its author.)
- lying (Accusation of lying): Saying or implying that a person, idea or report is dishonest or deliberately misleading.
  Example: "The senator is lying again about where the money went."
- vulgarity (Vulgarity): Swear words or crude language.
  Example: "Damn, nobody saw that coming."
- pejorative_for_speech (Pejorative for speech): Disparaging remarks about the way someone speaks or writes.
  Example: "Stop whining and read the actual report."

Variable: severity (Severity)
Definition: How strongly uncivil the comment is overall. This scale is added for illustration and is not part of Coe, Kenski and Rains (2014).
The categories are ordered: a higher level means more of what is measured.
Decision rules:
- Judge the comment as a whole, using its most uncivil sentence.
- If you are unsure between two levels, code the lower one.
- Code none here if and only if incivility_form is none.

Categories (choose exactly one):
- none (level 0, None): No uncivil language.
  Example: "I disagree with the plan, but the author makes fair points about the costs."
- mild (level 1, Mild): Incivility aimed at ideas, plans, reports or the way people speak, including saying a plan or report is dishonest, or crude language that is not aimed at anyone.
  Example: "This is the dumbest budget proposal I have ever read."
- strong (level 2, Strong): Incivility aimed at people: name-calling, saying a person is lying, or crude language directed at someone.
  Example: "Only a clown would vote for this mayor."

Answer with only a JSON object with one field for each variable, in this form:
{"incivility_form": "...", "severity": "..."}
The codes for incivility_form are: none, name_calling, aspersion, lying, vulgarity, pejorative_for_speech.
The codes for severity are: none, mild, strong.
Write nothing else.
```

### User message

```text
Text to code:

{text}
```

### Second ask, after an answer that could not be used

```text
That answer cannot be used as it is:
{problems}
Answer again with only a JSON object with one field for each variable ({names}), each holding one of that variable's codes. Write nothing else.
```

## References

- Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T. (2023). Prediction-powered inference. *Science, 382*(6671), 669-674. https://doi.org/10.1126/science.adi6000
- Angelopoulos, A. N., Duchi, J. C., & Zrnic, T. (2023). *PPI++: Efficient prediction-powered inference* (arXiv:2311.01453). arXiv. https://doi.org/10.48550/arXiv.2311.01453
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37-46. https://doi.org/10.1177/001316446002000104
- Fisch, A., Maynez, J., Hofer, R. A., Dhingra, B., Globerson, A., & Cohen, W. W. (2024). Stratified prediction-powered inference for effective hybrid evaluation of language models. In *Advances in Neural Information Processing Systems 37* (pp. 111489-111514). https://doi.org/10.52202/079017-3541
- Hayes, A. F., & Krippendorff, K. (2007). Answering the call for a standard reliability measure for coding data. *Communication Methods and Measures, 1*(1), 77-89. https://doi.org/10.1080/19312450709336664
- Krippendorff, K. (2011). *Computing Krippendorff's alpha-reliability*. Annenberg School for Communication, University of Pennsylvania. https://www.asc.upenn.edu/sites/default/files/2021-03/Computing%20Krippendorff%27s%20Alpha-Reliability.pdf
