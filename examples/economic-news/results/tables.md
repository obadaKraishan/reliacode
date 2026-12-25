# The tables of the case study

Made by figures.py.

## The paper's figures, made again

| Who coded | Headlines | Agreement | In the paper | Alpha | In the paper |
| --- | --- | --- | --- | --- | --- |
| One crowd coder | 284 | 71.9% | 72% | 0.752 | 0.75 |
| Vote of three crowd coders | 284 | 76.9% | 77% | 0.807 | 0.81 |
| Vote of five crowd coders | 284 | 76.8% | 77% | 0.814 | 0.81 |
| One student | 280 | 81.8% | 82% | 0.816 | 0.82 |
| Vote of three students | 107 | 87.9% | 88% | 0.900 | 0.90 |

## Each coder against the agreed tone

| Who coded | Headlines | Agreement | Alpha | 95% interval |
| --- | --- | --- | --- | --- |
| One crowd coder, on average | 284 | 72% | 0.75 |  |
| One student, on average | 280 | 79% | 0.80 |  |
| granite4:3b | 284 | 71% | 0.61 | [0.52, 0.70] |
| Claude Haiku 5.5 | 284 | 76% | 0.76 | [0.70, 0.81] |

## The models' codes for each agreed tone

| Model | The agreed tone | Coded negative | Coded neutral | Coded positive |
| --- | --- | --- | --- | --- |
| granite4:3b | negative | 80 | 14 | 5 |
| granite4:3b | neutral | 29 | 79 | 4 |
| granite4:3b | positive | 9 | 22 | 42 |
| Claude Haiku 5.5 | negative | 64 | 34 | 1 |
| Claude Haiku 5.5 | neutral | 4 | 102 | 6 |
| Claude Haiku 5.5 | positive | 0 | 23 | 50 |

## The share of each tone, with granite4:3b

| Tone | The model alone | The 300 alone | Both, with PPI++ | All human codes |
| --- | --- | --- | --- | --- |
| negative | 41.1% | 29.3% [24.2%, 34.5%] | 30.3% [25.6%, 34.9%] | 32.7% |
| neutral | 39.3% | 48.7% [43.0%, 54.3%] | 47.0% [41.7%, 52.4%] | 44.3% |
| positive | 19.5% | 22.0% [17.3%, 26.7%] | 23.3% [19.4%, 27.3%] | 23.1% |

## The share of each tone, with Claude Haiku 5.5

| Tone | The model alone | The 300 alone | Both, with PPI++ | All human codes |
| --- | --- | --- | --- | --- |
| negative | 24.4% | 29.3% [24.2%, 34.5%] | 31.5% [26.9%, 36.1%] | 32.7% |
| neutral | 56.5% | 48.7% [43.0%, 54.3%] | 45.9% [40.7%, 51.1%] | 44.3% |
| positive | 19.1% | 22.0% [17.3%, 26.7%] | 23.6% [20.0%, 27.1%] | 23.1% |

## The intervals of 1,000 other samples of 300

| Tone | The 300 alone | With granite4:3b | With Claude Haiku 5.5 |
| --- | --- | --- | --- |
| negative | 95.1% hold it, 10.6 points wide | 94.8% hold it, 9.5 points wide | 95.3% hold it, 8.8 points wide |
| neutral | 96.2% hold it, 11.2 points wide | 95.9% hold it, 10.7 points wide | 95.8% hold it, 10.0 points wide |
| positive | 95.3% hold it, 9.5 points wide | 95.2% hold it, 8.2 points wide | 94.8% hold it, 7.1 points wide |

## Calls, tokens, cost and time

|  | granite4:3b | Claude Haiku 5.5 |
| --- | --- | --- |
| Headlines | 6,322 | 6,322 |
| Calls | 6,322 | 6,322 |
| Asked a second time | 0 | 0 |
| Without a code | 0 | 0 |
| Input tokens | 4,456,643 | 7,596,334 |
| of these, from the cache | 4,330,805 | 7,377,774 |
| Output tokens | 44,254 | 544,423 |
| Cost in US dollars | 0.00 | 0.18 |
| Minutes | 14 | 10 |
