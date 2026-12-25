# Prevalence: how common each code is, with prediction-powered inference

A language model can code every text in a corpus, but it makes errors, and its errors are rarely
random: a model that sees aspersion where there is none makes aspersion look more common than it
is. People can code a random sample of the texts with few errors, but a sample leaves wide
intervals. Prediction-powered inference (PPI) combines the two. It takes the model's share of a
code over the whole corpus and corrects it by the model's errors as measured on the sample that
people coded. The result is an estimate with a confidence interval that is valid whatever the
model's errors are, and narrower than the people's sample alone would give.

reliacode estimates the prevalence of every code of a variable (the share of units with that
code) this way, using the power-tuned version of PPI, PPI++. Beside each PPI estimate it reports
the classical estimate from the gold sample alone, the model-only share, the weight the model's
codes got, and how many gold units the PPI estimate is worth.

The input is codes, never text: the model's codes for every unit (the population) and gold codes
for a sample of them. The gold units are part of the population. In practice they come from
`reliacode.read_codes(codebook, "gold_codes.csv", run=run)`, where `run` is what
`reliacode.code()` returned for every text, and the file holds the gold coders' codes for the
sample, as in [Reliability](reliability.md).

## An example

This example uses the codebook in
[`examples/codebooks/incivility.yaml`](../examples/codebooks/incivility.yaml) and its nominal
variable `incivility_form`. A model coded 2,000 invented comments, 1,000 from a forum and 1,000
from a news site. Two coders, anna and ben, coded 100 comments drawn at random from each site.
On the forum the model often sees aspersion where the coders see none. To keep the example
short, the codes are built from counts:

```python
import reliacode

codebook = reliacode.load_codebook("examples/codebooks/incivility.yaml")
rows, sites = [], {}


def add(site, count, model, anna=None, ben=None):
    """Add `count` invented comments from `site`, with the model's code and, for a gold
    comment, anna's and ben's codes and the code they agree on (empty where they differ)."""
    for _ in range(count):
        unit = f"c{len(sites) + 1}"
        sites[unit] = site
        coded = {"model": model}
        if anna is not None:
            coded |= {"anna": anna, "ben": ben, "agreed": anna if anna == ben else None}
        for coder, code in coded.items():
            rows.append(
                {"unit": unit, "coder": coder, "variable": "incivility_form", "value": code}
            )


# The 100 gold comments from each site: the model's code, anna's and ben's.
add("forum", 50, "none", "none", "none")
add("forum", 12, "aspersion", "none", "none")
add("forum", 18, "aspersion", "aspersion", "aspersion")
add("forum", 4, "aspersion", "aspersion", "name_calling")
add("forum", 10, "name_calling", "name_calling", "name_calling")
add("forum", 6, "vulgarity", "vulgarity", "vulgarity")
add("news", 64, "none", "none", "none")
add("news", 4, "none", "aspersion", "aspersion")
add("news", 14, "aspersion", "aspersion", "aspersion")
add("news", 2, "aspersion", "none", "aspersion")
add("news", 12, "name_calling", "name_calling", "name_calling")
add("news", 4, "lying", "lying", "lying")
# The other 900 comments from each site, coded by the model only.
add("forum", 460, "none")
add("forum", 300, "aspersion")
add("forum", 90, "name_calling")
add("forum", 50, "vulgarity")
add("news", 610, "none")
add("news", 150, "aspersion")
add("news", 110, "name_calling")
add("news", 30, "lying")

codes = reliacode.read_codes(codebook, rows)
```

Estimate the prevalence of each code, with both coders as the gold coders:

```python
result = reliacode.variable_prevalence(codebook, codes, "incivility_form", gold=["anna", "ben"])
for row in result.table():
    print(
        f"{row['code']:<21} PPI {row['ppi']:.3f} [{row['ppi_low']:.3f}, {row['ppi_high']:.3f}]"
        f"  gold only {row['classical']:.3f} [{row['classical_low']:.3f}, "
        f"{row['classical_high']:.3f}]  model only {row['model_only']:.3f}"
    )
```

```text
none                  PPI 0.638 [0.597, 0.679]  gold only 0.635 [0.568, 0.702]  model only 0.594
name_calling          PPI 0.121 [0.105, 0.137]  gold only 0.120 [0.076, 0.164]  model only 0.111
aspersion             PPI 0.195 [0.158, 0.232]  gold only 0.195 [0.141, 0.249]  model only 0.250
lying                 PPI 0.017 [0.011, 0.023]  gold only 0.020 [0.001, 0.039]  model only 0.017
vulgarity             PPI 0.028 [0.021, 0.035]  gold only 0.030 [0.006, 0.054]  model only 0.028
pejorative_for_speech PPI 0.000 [0.000, 0.000]  gold only 0.000 [0.000, 0.000]  model only 0.000
```

The model alone puts aspersion in 25.0% of the comments. The gold sample alone puts it at 19.5%,
with an interval 11 points wide. PPI gives 19.5% too, because the model gave aspersion to the
same share of the gold comments as of all comments, so its correction lands on the gold sample's
share. But PPI narrows the interval to about 7 points. The model's codes, biased as they are,
follow the gold labels closely, so much of the gold sample's chance variation shows in the
model's codes as well, and the model's codes on all 2,000 comments average it out.

```python
aspersion = result.category("aspersion")
print(
    f"lambda {aspersion.model_weight:.2f}, worth {aspersion.effective_gold_units:.0f} "
    f"gold units of {result.gold_units}"
)
```

```text
lambda 0.61, worth 414 gold units of 200
```

The other codes show the cases to watch for:

- **The weights differ by code.** Each code gets its own tuned weight. For `lying` the tuned
  value is above 1 and is set to 1 (plain PPI), and the category's `notes` say so.
- **Rare codes come with a warning.** Only 4 gold comments have `lying` and 6 have `vulgarity`.
  With fewer than 10 gold units that have a code, or that lack it, the normal interval may be
  poor, and the notes say that too (see "How well the interval covers" below).
- **An unused code has no weight.** Neither the model nor the coders used
  `pejorative_for_speech`. It gets no tuned weight (`model_weight` is `None`), because the
  model's codes say nothing about it. Its interval has no width, and the notes say it
  understates the uncertainty.

The six estimates need not add up to exactly 1. Each code is estimated on its own, with its own
weight. With one weight for all codes (`model_weight=1`, say) they add up to 1.

## A stratified sample

The gold comments were drawn within sites: 100 from each. That is a stratified sample. Give
each unit's stratum, and reliacode estimates within each stratum and combines the strata by
their shares of the population:

```python
by_site = reliacode.variable_prevalence(
    codebook, codes, "incivility_form", gold=["anna", "ben"], strata=sites
)
for stratum in by_site.strata:
    print(
        f"{stratum.name}: {stratum.population_units:,} comments, {stratum.gold_units} gold, "
        f"share {stratum.share:.2f}"
    )

aspersion = by_site.category("aspersion")
low, high = aspersion.ppi.low, aspersion.ppi.high
print(f"aspersion: PPI {aspersion.ppi.value:.3f} [{low:.3f}, {high:.3f}]")
```

```text
forum: 1,000 comments, 100 gold, share 0.50
news: 1,000 comments, 100 gold, share 0.50
aspersion: PPI 0.195 [0.158, 0.232]
```

Here the strata change little, because each site's share of the gold sample (half) equals its
share of the comments. They matter when the two differ. If the news site had 500 comments and
still 100 gold comments, leaving `strata` out would treat the 200 gold comments as a simple
random sample, and the news site's comments would count for more than their share. When the
gold sample was drawn within strata, always give `strata`.

- **The strata's shares are taken from the units with a model code.** Each stratum's share is its
  number of units with a model code over all such units. Every unit with a model code or a gold
  value needs a stratum. A unit without one is an error that names it.
- **Each stratum needs at least two gold units with a value for the variable**, or its variance
  cannot be estimated. Otherwise the estimate is `None`, with a reason that names the stratum.
- **A large stratum with few gold units that have a code gets a note**, since the interval may then
  cover less than 95% (see "How well the interval covers" below).
- **One weight serves all strata.** The tuned weight is the one that makes the combined interval
  narrowest (see the formulas below).

## Gold labels from one coder or several

With one gold coder, a unit's gold label for a code is 1 or 0. With several, it is the share of
them (among those with a value) who gave the code: two coders who differ give 0.5 to each of
their codes, and three who split two to one give 2/3 and 1/3. Where coders differ there are two
common choices, and the module takes either:

- **Both coders, as shares:** `gold=["anna", "ben"]`. Every sampled unit stays in the sample.
- **Agreed units only:** one gold coder whose value is empty where the coders differ, as the
  coder `"agreed"` in the example. The units where they differ leave the gold sample. They are
  counted, and the result notes that the interval assumes they are missing at random.

```python
for label, gold in (("shares", ["anna", "ben"]), ("agreed only", "agreed")):
    choice = reliacode.variable_prevalence(
        codebook, codes, "incivility_form", gold=gold, strata=sites
    )
    aspersion = choice.category("aspersion")
    low, high = aspersion.ppi.low, aspersion.ppi.high
    print(
        f"{label}: aspersion {aspersion.ppi.value:.3f} [{low:.3f}, {high:.3f}] from "
        f"{choice.gold_units} gold units ({choice.gold_missing_units} left out)"
    )
```

```text
shares: aspersion 0.195 [0.158, 0.232] from 200 gold units (0 left out)
agreed only: aspersion 0.200 [0.162, 0.237] from 194 gold units (6 left out)
```

The units where coders differ are seldom missing at random: they are the hard ones, so keeping
only agreed units drops a kind of unit, not a random handful. Comparing the two choices shows
how much that matters for each code. When the two estimates are close, as here, the choice
matters little. When they are far apart, report both, or look at the variables with fewer
differing units (`split_units` counts them).

The result cannot tell what a coder called `"agreed"` stands for. Say it in a line of your own
words with `gold_rule`, and the result keeps it for the methods section:

```python
agreed = reliacode.variable_prevalence(
    codebook,
    codes,
    "incivility_form",
    gold="agreed",
    strata=sites,
    gold_rule="agreed units only",
)
```

`agreed.gold_rule` is now `"agreed units only"`, and it is saved with the result.
`codebook_prevalence` takes `gold_rule` too, and keeps it with every variable. The text changes no
figure, and reliacode does not check it against the codes. It must be one line and not empty.
Without it, `gold_rule` is `None`.

## What each figure means

Each category's result (`result.category("aspersion")`) holds:

- **`ppi`**: the PPI estimate, with its `standard_error` and the interval from `low` to `high`.
- **`classical`**: the estimate from the gold sample alone, with the same design. It is PPI with
  the weight set to 0.
- **`model_only`**: the share of the units with a model code that the model gave this code. It
  has no interval, because its error is mostly bias: it carries the model's errors, which no
  number of units averages away. Read it only beside the PPI estimate, to see how far the model
  is off.
- **`model_weight`**: λ, the weight the model's codes got, from 0 to 1 (see the next section).
  **`tuned_weight`** is the tuned value before it was clipped to 0 to 1.
- **`effective_gold_units`**: how many gold units the classical estimate would need for an
  interval as narrow as the PPI one. It is n times the classical variance over the PPI variance.
- **`gold_with_code`** and **`gold_without_code`**: how many gold units have the code and how many
  lack it. A unit the coders split on counts as the share of them who gave it.
- **`notes`**: a list of warnings for this code.
- **`few_gold`**: what two of the notes say, for code that reads the result. It holds `"sample"` when
  fewer than 10 gold units have the code, or fewer than 10 lack it, and `"stratum"` when fewer than 5
  do in a large stratum (see "How well the interval covers" below). It is empty when neither holds,
  and `None` in a result saved before reliacode recorded it.

The variable's result counts what the figures rest on:

- `population_units` have a model code.
- `uncoded_units` have codes from the model or a gold coder, but no model code for this variable.
  They are left out, and the estimates are for the units the model coded.
- `gold_units` have a gold value and a model code.
- Of the other units the gold coders coded, `gold_missing_units` have no gold value for this
  variable and `gold_uncoded_units` have no model code. Both are left out, with a note that the
  interval assumes they are missing at random.
- `split_units` are gold units whose coders gave different codes.

The result also records `gold_rule` (your line on how the gold values were settled, or `None`),
`design` (`"simple"` or `"stratified"`), the `strata` with their counts and shares, `weighting`
(`"tuned"` or `"fixed"`), `confidence`, `method`, `interval`, the codebook's content hash and the
version of reliacode. `codebook_prevalence` does the same for every variable, and its `table()` has
one row per variable and code.

## How to read λ and the effective number of gold units

**λ (`model_weight`) says how much the model's codes help.** The PPI estimate is the gold
sample's share plus λ times the difference between the model's share in the population and the
model's share in the gold sample. With λ = 0 the model is ignored and the estimate is the
classical one. With λ = 1 it is plain PPI: the model's share in the population, corrected by the
model's average error on the gold sample. PPI++ tunes λ for each code so that the interval is as
narrow as it can be. λ is close to 1 when the model's codes track the gold labels closely, and
close to 0 when they do not. A tuned λ below 0 (a model whose codes run against the gold labels)
is set to 0, and one above 1 to 1, with a note. Give `model_weight=` to fix λ yourself, for
example `model_weight=1` to report plain PPI as in Angelopoulos, Bates and others (2023).

**The effective number of gold units says what the model's codes are worth.** In the example,
λ = 0.61 for aspersion, and the 200 gold comments with the model's codes give an interval as
narrow as about 414 gold comments would alone. A figure close to n means the model adds little.
In a small sample it can even fall a little below n, since λ itself is estimated from the gold
units.

## When PPI helps, and when it does not

- **It helps when the model's codes track the gold labels**, even if the model is biased. A model
  that over-codes a category, as the example's model does, still helps: PPI removes its bias and
  keeps the precision its codes add.
- **It does not help when the model's codes say little about the gold labels.** λ then tunes
  toward 0, and the PPI estimate becomes the classical one: it costs little, but gains nothing.
- **It cannot fix a gold sample that is not random.** If the gold units were chosen because they
  were easy, recent or interesting, neither the classical nor the PPI estimate is valid.
- **It cannot fix a model that saw the gold units.** If the prompt or the codebook was refined
  on these gold units, or they appear as examples in the prompt, the model's errors on them are
  smaller than elsewhere, and the correction is too small. Refine on other units, and keep the
  gold sample for estimation.

## What PPI assumes

- **The gold units are a random sample of the population**, or of each stratum in a stratified
  design. The population is every unit with a model code for the variable.
- **Gold values that are missing are missing at random** within their stratum: the units the gold
  coders left empty, the units whose coders differ when only agreed units are used, and gold units
  without a model code. The result counts each kind and notes the assumption.
- **The model's codes were made without the gold labels**, as above.
- **The interval is a normal (central limit theorem) one**, as in the PPI papers. It needs enough
  gold units that have the code and enough that lack it (see the next section).
- **The population is treated as a sample, too.** The variance includes the model's share
  in the population as a random quantity, with no finite-population correction. For a fixed
  corpus whose own share is the target, this makes the interval slightly wider than it needs to
  be, by terms of the order of 1 over the number of units in each stratum. With a few thousand
  units or more, the difference is negligible.

## How well the interval covers

The package's tests check the intervals by simulation. Each simulation invents a population
whose model is biased, differently in each stratum, draws 2,000 gold samples from it at random,
and counts how often the 95% intervals hold the population's true share:

| Design | Gold units per stratum | PPI | Classical | Effective gold units |
|---|---|---|---|---|
| a simple random sample of 5,000; the category at 25% | 200 | 95.2% | 95.5% | 313 |
| 3 strata of 4,000, 1,500 and 500; the category at 10%, 35% and 70% | 100 | 94.6% | 95.3% | 400 |
| the same 3 strata | 40 | 90.9% | 92.0% | 170 |
| 15 strata of 3,000 to 24,000; the category at 1% to 5% | 20 | 89.7% | 91.5% | 522 |

With enough gold units, the intervals cover close to 95%. They cover less in two cases:

- **A large stratum has few gold units with the code.** In the third design, the largest stratum
  holds two thirds of the units, the code is at 10% in it, and its 40 gold units hold about four
  units with the code. The whole sample holds about 47, so the note on fewer than 10 gold units
  with a code never appears.
- **The code is rare overall.** In the fourth design, about 9 of the 300 gold units have it, and
  the note appears for about 6 samples in 10.

The intervals then run narrow, and they miss mostly on the high side: in three misses in four
or more, the true share lies above the interval. The shortfall comes from the normal interval
itself, not from PPI, since the classical interval falls short as well. Treat such intervals as
rough. Where you can, code more units in the strata where the code is rare.

### The note on a large stratum

In a stratified design, a code gets a note when a stratum holds at least 10% of the population and
fewer than 5 of its gold units have the code. It gets one too when fewer than 5 of them lack the
code, as happens with a code near 100%. A unit the coders split on counts as the share of them who
gave the code. In the example above, no gold comment from the news site has `vulgarity`, so that
code's `notes` in `by_site` say:

`The stratum "news" holds 50% of the population, but only 0 of its 100 gold units have "vulgarity" (fewer than 5), so the interval may cover less than its nominal 95%. See "How well the interval covers" at https://obadakraishan.github.io/reliacode/prevalence.html#how-well-the-interval-covers.`

When several strata are short, one note names them all. A code that a stratum never uses gets the
note as well: the gold units alone cannot tell a code that is absent from one that is rare.

Both limits, 10% and 5, were set from simulations: the four designs above and three more, with
2,000 samples each. "3 x 40" stands for the 3 strata with 40 gold units each, and "15 x 20" for the
15 strata with 20 each:

| Design | PPI | Samples with the note | PPI with the note | PPI without it |
|---|---|---|---|---|
| simple, 200 | 95.2% | 0.0% | none | 95.2% |
| 3 x 20 | 88.2% | 97.5% | 88.6% | 76.5% |
| 3 x 40 | 90.9% | 65.8% | 89.4% | 93.7% |
| 3 x 100 | 94.6% | 2.2% | 20.0% | 96.3% |
| 3 x 200 | 94.5% | 0.0% | none | 94.5% |
| 15 x 20, 1% to 5% | 89.7% | 100.0% | 89.7% | none |
| 15 x 20, 5% to 60% | 94.0% | 8.4% | 94.1% | 93.9% |

The note comes with most samples of the three designs whose intervals cover too little, and with
few samples of the others. With a limit of 6 units instead of 5, it would come with more samples of
the 3 x 40 design (81.9%), but also with 21.4% of the samples in the last row, whose intervals cover
about as they should.

**The absence of the note is not a guarantee.** In the 3 x 20 design, the few samples without it do
no better. And with many small strata, none may hold 10% of the population, so the note cannot
appear: with 15 strata of equal size, 20 gold units in each and a code at 1% to 5%, the intervals
covered 91.5%. There, only the note on fewer than 10 gold units in the whole sample can warn you.

## The formulas

For one code of one variable, let f be the model's indicator (1 when the model gave the code, 0
when not) and y the gold label (1 or 0, or a share with several coders). In stratum h, there are
$N_h$ units with a model code and $n_h$ gold units, and the stratum's share is
$W_h = N_h / N$. The simple design is one stratum with $W = 1$. Write $\bar y_h$ and
$\bar f^{G}_h$ for the means over the stratum's gold units, and $\bar f^{P}_h$ for the mean of f
over all its units with a model code. Every variance and covariance divides by the number of
values minus one:

- $s^2_{f,h}$ is the variance of f over the stratum's units with a model code, the gold units
  included.
- $s_{yf,h}$ is the covariance of y and f over its gold units.
- $s^2_{y - \lambda f,h}$ is the variance of $y - \lambda f$ over its gold units.

The estimate and its variance for a weight λ are

$$\hat\theta(\lambda) = \sum_h W_h \left[\bar y_h + \lambda \left(\bar f^{P}_h - \bar f^{G}_h\right)\right]$$

$$\hat V(\lambda) = \sum_h W_h^2 \left[\frac{\lambda^2 s^2_{f,h}}{N_h} + \frac{s^2_{y - \lambda f,h}}{n_h}\right]$$

and the interval is $\hat\theta \pm z \sqrt{\hat V}$, with z the normal quantile for the
confidence level (1.96 for 95%), clipped to 0 to 1 with a note. An estimate outside 0 to 1 is
reported as computed, with a note. The classical estimate is the same with λ = 0:
$\sum_h W_h \bar y_h$, with variance $\sum_h W_h^2 s^2_{y,h} / n_h$. The model-only estimate is
$\sum_h W_h \bar f^{P}_h$, the model's share of all units with a model code. The effective number
of gold units is $n \hat V(0) / \hat V(\lambda)$.

**The tuned weight.** Expand $s^2_{y - \lambda f} = s^2_y - 2 \lambda s_{yf} + \lambda^2 s^2_f$,
and take the variance of f over the gold units to be the population's, $s^2_{f,h}$ (the gold units
are a random sample of it). The variance is then a quadratic in λ:

$$V(\lambda) = \sum_h W_h^2 \left[\frac{s^2_{y,h}}{n_h} - \frac{2 \lambda s_{yf,h}}{n_h} + \lambda^2 s^2_{f,h} \left(\frac{1}{n_h} + \frac{1}{N_h}\right)\right]$$

Setting its derivative to zero gives the weight that makes it smallest:

$$\lambda^* = \frac{\sum_h W_h^2 \, s_{yf,h} / n_h}{\sum_h W_h^2 \, s^2_{f,h} \left(1/n_h + 1/N_h\right)}$$

clipped to 0 to 1. With one stratum this is $s_{yf} / \left((1 + n/N) \, s^2_f\right)$, the tuned
weight of PPI++ for a mean (Angelopoulos, Duchi and Zrnic, 2023). Fisch and others (2024) tune
one weight per stratum. reliacode uses one weight for all strata, the minimum of their combined
variance over a single λ. The reported variance $\hat V(\lambda)$ uses the gold units' own
differences $y - \lambda f$, so λ* is its exact minimum only when the two variances of f agree,
and a close one otherwise.

**How reliacode compares with ppi_py.** The tests check these formulas against ppi_py 0.2.3, the
reference code of the PPI papers (MIT license), with a script in `tests/reference/` run once.
reliacode gives ppi_py's estimates and intervals to within 1e-9 when it computes as ppi_py does,
and it differs in two ways that the tests pin:

- **The divisor.** ppi_py divides its variances by the number of values (and its covariance for
  λ by n). reliacode divides by the number of values minus one, so its intervals are a little
  wider: by a factor between $\sqrt{N/(N-1)}$ and $\sqrt{n/(n-1)}$.
- **The variance of f in λ.** ppi_py takes it over the gold units and the unlabeled units pooled,
  since its two samples are separate. reliacode's population already holds the gold units, so it
  takes the variance over the population, and the gold units are not counted twice.

On the tests' data sets, the two tuned weights differ by at most 0.011.

## Figures that are not defined

A figure that cannot be computed is `None`, with the reason in `reason`, never 0 or 1:

| Case | What the result says |
|---|---|
| The model coded no unit | `No estimate: the model coded no unit for this variable.` |
| No gold unit with a value and a model code | `No estimate: no gold unit has both a gold value and a model code for this variable.` |
| One gold unit (simple design) | `No estimate: only 1 gold unit has both a gold value and a model code for this variable, and at least two are needed to estimate a variance.` |
| A stratum with fewer than two gold units | `No estimate: each stratum needs at least two gold units for this variable to estimate its variance, and the stratum "news" has 1. Code more of its units, or merge it with a neighboring stratum.` |

Others give a figure with a note in the category's `notes`:

- **The model gave the code to every unit or to none** (within each stratum). There is no tuned
  weight: `No tuned weight: the model gave "c" to every unit or to none, so its codes say nothing about which units have it. The PPI figure is the classical one.`
- **The PPI variance is 0** (every gold label and every model code the same). There is no
  effective number of gold units, and each interval with no width carries a note that it
  understates the uncertainty.

## Reporting prevalence in a methods section

Report each estimate with its interval, beside the classical and model-only figures. Name the
method (prediction-powered inference, PPI++, with a normal interval), the design and its strata,
the number of units with a model code and of gold units, λ and the effective number of gold
units. Say how differing coders were handled (shares or agreed units only, which `gold_rule` can
keep with the result) and how many units were left out, and give the model, the version of
reliacode and the codebook's content hash.

For example: "A model coded all 2,000 comments, and two coders coded 100 drawn at random from
each of the two sites. Aspersion was estimated by prediction-powered inference (PPI++;
Angelopoulos, Duchi & Zrnic, 2023), stratified by site, with the two coders' codes as shares:
19.5% of comments (95% CI [15.8, 23.2]; λ = 0.64, worth about 432 gold comments), against 25.0%
in the model's codes alone and 19.5% [14.1, 24.9] in the gold sample alone. Computed with
reliacode 0.1.0 and codebook sha256:0a56109f...". The figures in this sentence come from the
invented example above.

`reliacode.methods_text()` writes such sentences from the results, with a table of every estimate
for the supplement: see [Methods text](methods.md).

## References

- Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T. (2023).
  Prediction-powered inference. *Science, 382*(6671), 669-674.
  https://doi.org/10.1126/science.adi6000
- Angelopoulos, A. N., Duchi, J. C., & Zrnic, T. (2023). *PPI++: Efficient prediction-powered
  inference* (arXiv:2311.01453). arXiv. https://doi.org/10.48550/arXiv.2311.01453
- Fisch, A., Maynez, J., Hofer, R. A., Dhingra, B., Globerson, A., & Cohen, W. W. (2024).
  Stratified prediction-powered inference for effective hybrid evaluation of language models. In
  *Advances in Neural Information Processing Systems 37* (pp. 111489-111514).
  https://doi.org/10.52202/079017-3541
- ppi_py, the reference code of the PPI papers (MIT license), version 0.2.3:
  https://github.com/aangelopoulos/ppi_py
