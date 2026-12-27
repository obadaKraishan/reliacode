# Methods supplement

## Codebook, model and settings

**Table S1.** Codebook, model and settings

| Item | Value |
| :--- | :--- |
| Codebook | "Personal attacks and aggression in Wikipedia discussions" (`wikipedia-attacks`) |
| Version of the codebook | 1.0 |
| Hash of the codebook | `sha256:a049598d125a6292392b2267f2a57f49560568cfb4d383f7c6bb6135a906565a` |
| Variables coded | 2 of 2: "Personal attack" (`attack`) and "Aggression" (`aggression`) |
| Units | 5,999 comments |
| Requests | one for all the variables of a unit (recipe `per_unit`) |
| Rules across variables | none |
| Hash of the prompt | `sha256:ab5c4b3b1c8721f74233fc2b996180ba4eb2180c8be7ad9ad2a6c8dcd3a86f13` |
| First answer | 27 December 2026, 00:28:53 UTC |
| Last answer | 27 December 2026, 00:43:41 UTC |
| Answers | 5,999 (5,999 to first asks, 0 to later asks) |
| Model asked for | `granite4:3b` |
| Model named by the server | `granite4:3b` (5,999 answers) |
| Server | a local server |
| Temperature | 0 |
| Seed | 20261225 |
| Limit on output tokens | 100 |
| JSON Schema for the answer | sent; it allows only the codes of the codebook |
| Effort | not sent |
| Thinking setting | not sent |
| Prompt cache | not sent |
| Extra request fields | not sent |
| API version | not sent |
| Computed with reliacode | 0.1.0.dev0 |
| Supplement written with reliacode | 0.1.0.dev0 |

## Missing codes

**Table S2.** Results for each variable, and how many of them have no usable code

| Variable | Results | Missing codes |
| :--- | ---: | ---: |
| "Personal attack" (`attack`) | 5,999 | 0 |
| "Aggression" (`aggression`) | 5,999 | 0 |

## Agreement between coders

Alpha is Krippendorff's alpha (Hayes & Krippendorff, 2007; Krippendorff, 2011). Kappa is Cohen's kappa (Cohen, 1960), which compares two coders. The share of a code is taken over the comments that the coder and at least one other of the coders compared have coded.

**Table S3.** Agreement between the crowd and the model

| Variable | Level | Units | Percent agreement | Alpha | Kappa |
| :--- | :--- | ---: | ---: | :--- | :--- |
| "Personal attack" (`attack`) | nominal | 5,999 | 80% | 0.39 [0.36, 0.42] | 0.42 [0.39, 0.44] |
| "Aggression" (`aggression`) | ordinal | 5,999 | 52% | 0.13 [0.10, 0.15] | 0.13 [0.12, 0.14] |

The intervals in brackets are percentile bootstrap intervals over comments (95%, 2,000 resamples, seed 20261225).

**Table S4.** How often the crowd and the model gave each code

| Variable | Code | the crowd (%) | the model (%) |
| :--- | :--- | ---: | ---: |
| "Personal attack" (`attack`) | `attack` | 12.2 | 30.4 |
|  | `no_attack` | 87.8 | 69.6 |
| "Aggression" (`aggression`) | `none` | 86.7 | 49.1 |
|  | `slight` | 6.8 | 0.1 |
|  | `clear` | 4.1 | 35.8 |
|  | `very` | 2.4 | 15.1 |

## Prevalence

PPI is prediction-powered inference (PPI++; Angelopoulos, Bates et al., 2023; Angelopoulos, Duchi & Zrnic, 2023), which corrects the model's codes by the gold codes. Gold only is the estimate from the gold comments alone. Model only is the share in the model's codes, with the model's errors. The weight of the model's codes, λ, runs from 0 to 1. The effective number of gold units is how many gold comments alone would give an interval as narrow as that of PPI.

**Table S5.** Estimated share of each code

| Variable | Code | PPI (%) | Gold only (%) | Model only (%) | λ | Effective gold units |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| "Personal attack" (`attack`) | `attack` | 13.0 [10.0, 16.0] | 11.3 [7.7, 14.9] | 30.4 | 0.35 | 426 |
|  | `no_attack` | 87.0 [84.0, 90.0] | 88.7 [85.1, 92.3] | 69.6 | 0.35 | 426 |
| "Aggression" (`aggression`) | `none` | 87.7 [84.3, 91.1] | 88.3 [84.7, 92.0] | 49.1 | 0.22 | 342 |
|  | `slight` | 4.7 [2.3, 7.1] | 4.7 [2.3, 7.1] | 0.1 | 0.00 | 300 |
|  | `clear` | 4.0 [1.8, 6.2] | 4.0 [1.8, 6.2] | 35.8 | 0.00 | 300 |
|  | `very` † | 2.9 [1.1, 4.7] | 3.0 [1.1, 4.9] | 15.1 | 0.19 | 357 |

The intervals in brackets are 95% intervals, normal (central limit theorem). The weight λ was tuned for each code. The gold codes are those of the crowd. The rule for them was: "the middle code of all coders of a comment (at least eight), and the milder one when two are in the middle".

† Few gold comments have this code or lack it, so its intervals may cover less than 95%. The notes give the counts.

**Table S6.** Numbers of units behind the estimates in Table S5

| Variable | With a model code | Without a model code | Gold | Gold, coders differ | Left out of gold, no gold code | Left out of gold, no model code |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| "Personal attack" (`attack`) | 5,999 | 0 | 300 | 0 | 0 | 0 |
| "Aggression" (`aggression`) | 5,999 | 0 | 300 | 0 | 0 | 0 |

## Calls, tokens and cost

**Table S7.** Calls, tokens and cost

| Item | `granite4:3b` |
| :--- | ---: |
| Calls | 5,999 |
| Answer used | 5,999 |
| Answer not usable, asked again | 0 |
| Last answer not usable | 0 |
| No answer (failed calls) | 0 |
| Input tokens | 3,618,507 |
| Of these, read from a cache | 3,033,280 |
| Of these, written to a cache | not known |
| Output tokens | 95,547 |
| Calls without token counts | 0 |
| Cost (USD) | 0.00 |
| Calls without a cost | 0 |

The tokens and the cost are summed over the calls that have them. The prices were read on 25 December 2026.

## Notes

These are the notes that reliacode keeps with its figures, word for word. The pages they name are in its documentation.

### Table S3: agreement between the crowd and the model

- "Aggression" (`aggression`), kappa: This kappa is unweighted: it treats the categories as unordered, so a near miss counts as much as a far one. Alpha uses their order.

### Table S5: prevalence

- "Personal attack" (`attack`): The model-only figure is the share of the units with a model code that the model gave each code. It has no interval, and it carries the model's errors, which the PPI figure corrects.
- "Aggression" (`aggression`): The model-only figure is the share of the units with a model code that the model gave each code. It has no interval, and it carries the model's errors, which the PPI figure corrects.
- `slight` of "Aggression" (`aggression`): The tuned weight was -0.223, below 0, so it is set to 0: the model's codes for "slight" do not help here, and the PPI figure is the classical one.
- `clear` of "Aggression" (`aggression`): The tuned weight was -0.0255, below 0, so it is set to 0: the model's codes for "clear" do not help here, and the PPI figure is the classical one.
- `very` of "Aggression" (`aggression`): Only 9 of the 300 gold units have "very" (fewer than 10), so the normal interval may be poor.

## Prompts

In these messages, `{text}` stands for the text to code, `{problems}` for what was wrong with the answer and `{names}` for the names of the variables.

### System message

```text
You are a careful coder in a quantitative content analysis. Code every variable below for the text you are given, following the codebook below exactly.

Codebook: Personal attacks and aggression in Wikipedia discussions, version 1.0
About this codebook: Whether a comment contains a personal attack or harassment, and how aggressive it is.
Unit of analysis: One comment on a talk page of the English Wikipedia, where editors discuss an article or write to each other. Wiki markup was taken out of the text, and a quotation mark stands as a backtick.
Language of the texts: en
General instructions: Code the comment as it stands. The discussion around it is not shown, so do not guess what came before.

Variable: attack (Personal attack)
Definition: Whether the comment contains a personal attack or harassment of any kind: against the person it is written to, against somebody else, quoted or reported from elsewhere, or in another way.
Decision rules:
- A quoted or reported attack counts, whoever made it.

Categories (choose exactly one):
- attack: The comment contains a personal attack or harassment. One is enough, in any part of it.
  Example: "You clearly cannot read. Find another hobby." (Against the person the comment is written to.)
  Example: "That editor is a clown, and everybody on this page knows it." (Against somebody else.)
  Example: "He wrote `what a fool you are` on my page. Can somebody help?" (A reported attack counts.)
- no_attack: The comment contains no personal attack and no harassment.
  Example: "Thanks, that was quick. I added the page number."

Variable: aggression (Aggression)
Definition: How friendly or aggressive the comment is. Passive aggression counts.
The categories are ordered: a higher level means more of what is measured.

Categories (choose exactly one):
- none (level 0): The comment is neutral or friendly.
- slight (level 1): The comment is slightly aggressive.
- clear (level 2): The comment is clearly aggressive.
- very (level 3): The comment is very aggressive, the strongest step.

Answer with only a JSON object with one field for each variable, in this form:
{"attack": "...", "aggression": "..."}
The codes for attack are: attack, no_attack.
The codes for aggression are: none, slight, clear, very.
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
- Hayes, A. F., & Krippendorff, K. (2007). Answering the call for a standard reliability measure for coding data. *Communication Methods and Measures, 1*(1), 77-89. https://doi.org/10.1080/19312450709336664
- Krippendorff, K. (2011). *Computing Krippendorff's alpha-reliability*. Annenberg School for Communication, University of Pennsylvania. https://www.asc.upenn.edu/sites/default/files/2021-03/Computing%20Krippendorff%27s%20Alpha-Reliability.pdf
