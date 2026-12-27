# The tables of the case study

Made by figures.py.

## How far the coders agree

| Question | Alpha [95% interval] | Drawn at random | Around blocks |
| --- | --- | --- | --- |
| Attack, yes or no | 0.451 [0.447, 0.455] | 0.198 | 0.441 |
| Aggression, four levels in order | 0.469 [0.466, 0.474] | 0.206 | 0.472 |

## What the coders say in this collection

| In this collection | All comments | Drawn at random | Around blocks |
| --- | --- | --- | --- |
| `attack` | 11.7% | 0.9% | 16.9% |
| `none` | 87.2% | 98.8% | 81.7% |
| `slight` | 6.3% | 0.9% | 8.9% |
| `clear` | 4.1% | 0.2% | 6.0% |
| `very` | 2.3% | 0.1% | 3.4% |

## What a group of coders is worth

| Compared | Comments | Attack | Aggression |
| --- | --- | --- | --- |
| One coder against all the others | 115,864 | 89%, alpha 0.55 | 82%, alpha 0.56 |
| One coder against ten others | 23,071 | 92%, alpha 0.54 | 88%, alpha 0.55 |
| Three coders against ten others | 23,071 | 95%, alpha 0.69 | 92%, alpha 0.69 |
| Five coders against ten others | 23,071 | 96%, alpha 0.74 | 93%, alpha 0.74 |
| Five coders against five others | 79,342 | 93%, alpha 0.71 | 88%, alpha 0.72 |

## Who agrees with the crowd: attack

| Who coded | Agreement | Alpha [95% interval] |
| --- | --- | --- |
| One coder, against the others | 88.6% | 0.55 |
| Always `no_attack` | 87.8% | -0.07 |
| `granite4:3b` | 79.5% | 0.39 [0.36, 0.42] |
| `gpt-oss:20b` | 84.1% | 0.48 [0.46, 0.51] |
| The two models, against each other | 87.0% | 0.68 [0.66, 0.70] |

## Who agrees with the crowd: aggression

| Who coded | Agreement | Alpha [95% interval] | Without the order |
| --- | --- | --- | --- |
| One coder, against the others | 81.8% | 0.57 | 0.38 |
| Always `none` | 86.7% | -0.07 | -0.05 |
| `granite4:3b` | 51.7% | 0.13 [0.10, 0.15] | 0.02 |
| `gpt-oss:20b` | 63.4% | 0.34 [0.31, 0.36] | 0.16 |
| The two models, against each other | 62.6% | 0.70 [0.68, 0.71] | 0.40 |

## The crowd's code by that of granite4:3b: attack

| The crowd | `no_attack` | `attack` | No code |
| --- | --- | --- | --- |
| `no_attack` | 4,105 | 1,160 | 1 |
| `attack` | 68 | 666 | 0 |

## The crowd's code by that of gpt-oss:20b: attack

| The crowd | `no_attack` | `attack` | No code |
| --- | --- | --- | --- |
| `no_attack` | 4,386 | 879 | 1 |
| `attack` | 73 | 661 | 0 |

## The crowd's code by that of granite4:3b: aggression

| The crowd | `none` | `slight` | `clear` | `very` | No code |
| --- | --- | --- | --- | --- | --- |
| `none` | 2,926 | 4 | 1,894 | 376 | 1 |
| `slight` | 14 | 0 | 195 | 201 | 0 |
| `clear` | 2 | 0 | 48 | 198 | 0 |
| `very` | 2 | 0 | 9 | 130 | 0 |

## The crowd's code by that of gpt-oss:20b: aggression

| The crowd | `none` | `slight` | `clear` | `very` | No code |
| --- | --- | --- | --- | --- | --- |
| `none` | 3,551 | 979 | 383 | 287 | 1 |
| `slight` | 27 | 70 | 156 | 157 | 0 |
| `clear` | 5 | 6 | 50 | 187 | 0 |
| `very` | 3 | 0 | 8 | 130 | 0 |

## At least one coder marked an attack (not in the list of SETUP.md)

| At least one coder marked an attack | `granite4:3b` | `gpt-oss:20b` |
| --- | --- | --- |
| In the false alarms | 930 of 1,160 (80%) | 766 of 879 (87%) |
| Where the model and the vote say no attack | 1,390 of 4,105 (34%) | 1,554 of 4,386 (35%) |

## The share of attacks in this collection

| In this collection | The model alone | The 300 alone | With PPI++ | Every vote |
| --- | --- | --- | --- | --- |
| `granite4:3b` | 30.4% | 11.3% [7.7%, 14.9%] | 13.0% [10.0%, 16.0%] | 12.2% |
| `gpt-oss:20b` | 25.7% | 11.3% [7.7%, 14.9%] | 11.8% [8.7%, 14.9%] | 12.2% |

## The intervals of 1,000 other samples of 300

|  | Hold the share from every vote | Width in points |
| --- | --- | --- |
| The 300 alone | 96.9% | 7.4 |
| With `granite4:3b` | 95.1% | 6.5 |
| With `gpt-oss:20b` | 95.0% | 6.2 |

## An attack without aggression

| Who coded | Codes "attack" | With "none" beside it |
| --- | --- | --- |
| The single coders | 12,257 | 737 (6.0%) |
| The two standards | 734 | 19 (2.6%) |
| `granite4:3b` | 1,826 | 1 (0.1%) |
| `gpt-oss:20b` | 1,540 | 3 (0.2%) |

## Calls, tokens, cost, time and memory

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
