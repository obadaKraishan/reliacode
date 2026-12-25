# Methods supplement

## Codebook, model and settings

**Table S1.** Codebook, model and settings

| Item | Value |
| :--- | :--- |
| Codebook | "Tone of economic news headlines" (`economic-news-tone`) |
| Version of the codebook | 1.0 |
| Hash of the codebook | `sha256:67b0a56853171487768c0d79daeb4e0e5b0a6722c5d180cdc4490806916eca44` |
| Variables coded | 1 of 1: "Tone about the economy" (`tone`) |
| Units | 6,322 headlines |
| Requests | one for each variable of a unit (recipe `per_variable`) |
| Rules across variables | none |
| Hash of the prompt | `sha256:f6dbb41726624782c7aedb3e74ae7b28faca5d5a7783d2684d1455dce00142b2` |
| First answer | 25 December 2026, 04:30:42 UTC |
| Last answer | 25 December 2026, 04:45:05 UTC |
| Answers | 6,322 (6,322 to first asks, 0 to later asks) |
| Model asked for | `granite4:3b` |
| Model named by the server | `granite4:3b` (6,322 answers) |
| Server | a local server |
| Temperature | 0 |
| Seed | 20261224 |
| Limit on output tokens | 50 |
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
| "Tone about the economy" (`tone`) | 6,322 | 0 |

## Agreement between coders

Alpha is Krippendorff's alpha (Hayes & Krippendorff, 2007; Krippendorff, 2011). Kappa is Cohen's kappa (Cohen, 1960), which compares two coders. The share of a code is taken over the headlines that the coder and at least one other of the coders compared have coded.

**Table S3.** Agreement between the agreed tone and the model

| Variable | Level | Units | Percent agreement | Alpha | Kappa |
| :--- | :--- | ---: | ---: | :--- | :--- |
| "Tone about the economy" (`tone`) | ordinal | 284 | 71% | 0.61 [0.52, 0.70] | 0.55 [0.47, 0.63] |

The intervals in brackets are percentile bootstrap intervals over headlines (95%, 2,000 resamples, seed 20261224).

**Table S4.** How often the agreed tone and the model gave each code of "Tone about the economy"

| Code | the agreed tone (%) | the model (%) |
| :--- | ---: | ---: |
| `negative` | 34.9 | 41.5 |
| `neutral` | 39.4 | 40.5 |
| `positive` | 25.7 | 18.0 |

## Prevalence

PPI is prediction-powered inference (PPI++; Angelopoulos, Bates et al., 2023; Angelopoulos, Duchi & Zrnic, 2023), which corrects the model's codes by the gold codes. Gold only is the estimate from the gold headlines alone. Model only is the share in the model's codes, with the model's errors. The weight of the model's codes, λ, runs from 0 to 1. The effective number of gold units is how many gold headlines alone would give an interval as narrow as that of PPI.

**Table S5.** Estimated share of each code of "Tone about the economy"

| Code | PPI (%) | Gold only (%) | Model only (%) | λ | Effective gold units |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `negative` | 30.3 [25.6, 34.9] | 29.3 [24.2, 34.5] | 41.1 | 0.38 | 366 |
| `neutral` | 47.0 [41.7, 52.4] | 48.7 [43.0, 54.3] | 39.3 | 0.32 | 334 |
| `positive` | 23.3 [19.4, 27.3] | 22.0 [17.3, 26.7] | 19.5 | 0.52 | 420 |

The intervals in brackets are 95% intervals, normal (central limit theorem). The weight λ was tuned for each code. The gold codes are those of the student.

**Table S6.** Numbers of units behind the estimates in Table S5

| Variable | With a model code | Without a model code | Gold | Gold, coders differ | Left out of gold, no gold code | Left out of gold, no model code |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| "Tone about the economy" (`tone`) | 6,038 | 0 | 300 | 0 | 0 | 0 |

## Calls, tokens and cost

**Table S7.** Calls, tokens and cost

| Item | `granite4:3b` |
| :--- | ---: |
| Calls | 6,322 |
| Answer used | 6,322 |
| Answer not usable, asked again | 0 |
| Last answer not usable | 0 |
| No answer (failed calls) | 0 |
| Input tokens | 4,456,643 |
| Of these, read from a cache | 4,330,805 |
| Of these, written to a cache | not known |
| Output tokens | 44,254 |
| Calls without token counts | 0 |
| Cost (USD) | 0.00 |
| Calls without a cost | 0 |

The tokens and the cost are summed over the calls that have them. The prices were read on 24 December 2026.

## Notes

These are the notes that reliacode keeps with its figures, word for word. The pages they name are in its documentation.

### Table S3: agreement between the agreed tone and the model

- "Tone about the economy" (`tone`), kappa: This kappa is unweighted: it treats the categories as unordered, so a near miss counts as much as a far one. Alpha uses their order.

### Table S5: prevalence

- "Tone about the economy" (`tone`): The model-only figure is the share of the units with a model code that the model gave each code. It has no interval, and it carries the model's errors, which the PPI figure corrects.

## Prompts

In these messages, `{text}` stands for the text to code, `{problem}` for what was wrong with the answer and `{codes}` for the codes of the variable.

### System message

```text
You are a careful coder in a quantitative content analysis. Code one variable for the text you are given, following the codebook below exactly.

Codebook: Tone of economic news headlines, version 1.0
About this codebook: Whether a headline says that the economy, or a part of it, is doing badly or well.
Unit of analysis: The headline of one news item from a Dutch newspaper or news website, without the item itself.
Language of the texts: nl
General instructions: Code only what the headline says. Leave out what you know about the event, the company or what happened later. Code the judgment in the headline, not your own opinion of the news.

Variable: tone (Tone about the economy)
Definition: Whether the headline says that things are going badly or well in the economy or in a part of it, such as jobs, prices, housing, trade or a single company.
The categories are ordered: a higher level means more of what is measured.
Decision rules:
- Code negative or positive only when the headline itself makes clear that things are going badly or well. Otherwise code neutral.
- A figure on its own is a fact, so it is neutral. It is not neutral when the headline says that things got better or worse, or that they are better or worse than feared or hoped for.
- When a headline holds both good and bad news, or when it is unclear which of the two it is, code neutral.
- Good or bad news about a company counts as good or bad news about the economy. Good or bad news about one person does not, so code it neutral.
- A new director, an award, a takeover or a change in a tax is neutral, unless the headline says that the economy or a company gains or suffers from it.
- When the headline is clearly bad or good news but may not be about the economy, code negative or positive all the same.

Categories (choose exactly one):
- negative (level -1): The headline says that the economy or a part of it is doing badly or getting worse. For example, the economy shrinks, more people are out of work, fewer homes are sold, or a company goes bankrupt or cuts jobs.
  Example: "Furniture chain closes forty stores"
  Example: "More families fall behind on the rent"
- neutral (level 0): The headline states a fact without saying whether it is good or bad, holds good and bad news together, or leaves open which of the two it is.
  Example: "Average house costs 240,000 euros" (The headline does not say whether that is high or low.)
  Example: "Exports pick up, but shops stay empty" (Good and bad news together.)
- positive (level 1): The headline says that the economy or a part of it is doing well or getting better. For example, the economy grows, more people find work, consumers gain confidence, or a company grows, makes a profit or expands.
  Example: "Shipyard hires two hundred welders"
  Example: "Fewer cafés close than feared" (Better than feared is good news.)

Answer with only a JSON object of the form {"code": "..."}, where the code is one of: negative, neutral, positive. Write nothing else.
```

### User message

```text
Text to code:

{text}
```

### Second ask, after an answer that could not be used

```text
That answer cannot be used: {problem} Answer again with only a JSON object of the form {"code": "..."}, where the code is one of: {codes}.
```

## References

- Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T. (2023). Prediction-powered inference. *Science, 382*(6671), 669-674. https://doi.org/10.1126/science.adi6000
- Angelopoulos, A. N., Duchi, J. C., & Zrnic, T. (2023). *PPI++: Efficient prediction-powered inference* (arXiv:2311.01453). arXiv. https://doi.org/10.48550/arXiv.2311.01453
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37-46. https://doi.org/10.1177/001316446002000104
- Hayes, A. F., & Krippendorff, K. (2007). Answering the call for a standard reliability measure for coding data. *Communication Methods and Measures, 1*(1), 77-89. https://doi.org/10.1080/19312450709336664
- Krippendorff, K. (2011). *Computing Krippendorff's alpha-reliability*. Annenberg School for Communication, University of Pennsylvania. https://www.asc.upenn.edu/sites/default/files/2021-03/Computing%20Krippendorff%27s%20Alpha-Reliability.pdf
