"""Prevalence: how common each category is, from a model's codes corrected by gold codes.

A model codes every unit of a population, and gold coders (people, as a rule) code a random
sample of it. The model's share of a category is biased by its errors; the gold sample's share is
unbiased but uncertain. Prediction-powered inference (PPI) combines the two: it takes the model's
share over the population and corrects it by the model's errors measured on the gold sample.
PPI++ weights the model's part by lambda, tuned so that the interval is as narrow as it can be;
lambda = 0 gives the classical estimate from the gold sample alone and lambda = 1 plain PPI.

The gold sample is either a simple random sample of the population or a stratified one, drawn at
random within strata whose sizes are known. Every variance and covariance below divides by the
number of values minus one.

For one category of one variable, with f the model's indicator (1 when the model gave the
category) and y the gold label (the share of the gold coders who gave it), in each stratum h with
N_h units that have a model code, n_h of them gold units, and the share W_h = N_h / N:

    estimate(lambda) = sum_h W_h [mean_h(y) + lambda (population mean_h(f) - gold mean_h(f))]
    variance(lambda) = sum_h W_h^2 [lambda^2 Var_h(f) / N_h + Var_h(y - lambda f) / n_h]
    tuned lambda     = sum_h W_h^2 Cov_h(y, f) / n_h
                       / sum_h W_h^2 Var_h(f) (1 / n_h + 1 / N_h), clipped to 0 to 1

Var_h(f) is taken over the stratum's population (the gold units included); Cov_h(y, f) and
Var_h(y - lambda f) over its gold units. The simple design is one stratum with W = 1.

Beside the PPI figure: the classical estimate is the same with lambda = 0, sum_h W_h mean_h(y)
with variance sum_h W_h^2 Var_h(y) / n_h; the model-only estimate is the share of the population
the model gave the category, with no interval; and the effective number of gold units is
n times the classical variance over the PPI variance. Each interval is the estimate plus and
minus z times the square root of its variance, z the normal quantile for the confidence level,
clipped to 0 to 1.

:func:`variable_prevalence` gives these for every category of one variable, and
:func:`codebook_prevalence` for every variable. A figure that is not defined is ``None`` with a
reason, never 0 or 1.
"""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from statistics import NormalDist
from typing import Literal, NamedTuple

from reliacode.codebook import Codebook, Variable
from reliacode.errors import Problem, describe
from reliacode.reliability import (
    CONFIDENCE,
    MODEL_CODER,
    CodedValue,
    Codes,
    CodesError,
    _check_confidence,
    _check_inputs,
    _chosen_variables,
    _place,
    _Record,
    _unknown_code,
)

#: The method recorded with every result.
METHOD = "prediction-powered inference (PPI++)"
#: The kind of interval recorded with every result.
INTERVAL = "normal (central limit theorem)"
#: With fewer gold units than this that have a category, or that lack it, the normal interval
#: may be poor, and the result says so.
FEW = 10
#: In a stratified design, a stratum with at least LARGE_SHARE of the population and fewer than
#: FEW_IN_STRATUM gold units that have a category, or that lack it, gets a note of its own: the
#: whole sample can hold many such units while the stratum that weighs most holds a handful. Both
#: were set from the simulations in tests/test_prevalence_coverage.py, whose table is in
#: docs/prevalence.md ("How well the interval covers"). There the note comes with most samples of
#: the designs whose intervals cover too little, and with few samples of the others.
LARGE_SHARE = 0.10
FEW_IN_STRATUM = 5
#: Where that part of the guide is on the site. The note sends its reader there.
COVERAGE_GUIDE = (
    "https://obadakraishan.github.io/reliacode/prevalence.html#how-well-the-interval-covers"
)
#: How many units an error names before it only counts the rest.
_SHOWN_UNITS = 5


class _Stratum(NamedTuple):
    """One stratum's data for one category: its population and its gold units."""

    #: N_h: the units with a model code.
    population: int
    #: How many of them the model gave the category.
    model_count: int
    #: y over the gold units: the share of the gold coders who gave the category.
    labels: tuple[float, ...]
    #: f over the same gold units: 1 when the model gave the category, else 0.
    model: tuple[int, ...]


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _covariance(first: Sequence[float], second: Sequence[float], ddof: int = 1) -> float:
    """The sample covariance, sum (x - mean x)(y - mean y) / (m - ddof); with the same values
    twice, the sample variance."""
    mean_first, mean_second = _mean(first), _mean(second)
    products = ((x - mean_first) * (y - mean_second) for x, y in zip(first, second, strict=True))
    return math.fsum(products) / (len(first) - ddof)


def _population_variance(model_count: int, population: int, ddof: int = 1) -> float:
    """Var(f) over a population of 0s and 1s with ``model_count`` 1s among ``population``
    values: sum (f - p)^2 / (N - ddof) with p = k / N, and sum (f - p)^2 = k (N - k) / N."""
    return model_count * (population - model_count) / population / (population - ddof)


def _shares(strata: Sequence[_Stratum]) -> list[float]:
    """W_h = N_h / N."""
    total = sum(stratum.population for stratum in strata)
    return [stratum.population / total for stratum in strata]


def _ppi(strata: Sequence[_Stratum], weight: float, ddof: int = 1) -> tuple[float, float]:
    """The estimate and its variance for the weight lambda, as in the module's docstring.

    Var_h(y - lambda f) is computed on the gold units' differences themselves, so it is the
    variance ppi_py computes (with its divisor, when ``ddof`` is 0).
    """
    estimate = []
    variance = []
    for share, stratum in zip(_shares(strata), strata, strict=True):
        gold_mean = _mean(stratum.labels)
        model_gap = stratum.model_count / stratum.population - _mean(stratum.model)
        estimate.append(share * (gold_mean + weight * model_gap))
        rest = [y - weight * f for y, f in zip(stratum.labels, stratum.model, strict=True)]
        population_part = (
            weight**2
            * _population_variance(stratum.model_count, stratum.population, ddof)
            / stratum.population
        )
        gold_part = _covariance(rest, rest, ddof) / len(stratum.labels)
        variance.append(share**2 * (population_part + gold_part))
    return math.fsum(estimate), math.fsum(variance)


class _WeightTerms(NamedTuple):
    """What the tuned lambda takes from one stratum."""

    share: float
    gold: int
    population: int
    covariance: float
    model_variance: float


def _tuned_weight(strata: Sequence[_Stratum], ddof: int = 1) -> float | None:
    """The tuned lambda before clipping, or None when no unit's model code varies (every
    stratum's Var(f) is 0, so the denominator is 0)."""
    terms = [
        _WeightTerms(
            share,
            len(stratum.labels),
            stratum.population,
            _covariance(stratum.labels, stratum.model, ddof),
            _population_variance(stratum.model_count, stratum.population, ddof),
        )
        for share, stratum in zip(_shares(strata), strata, strict=True)
    ]
    return _weight_formula(terms)


def _weight_formula(terms: Sequence[_WeightTerms]) -> float | None:
    """sum W^2 Cov(y, f) / n  /  sum W^2 Var(f) (1/n + 1/N), or None when the denominator is
    0. With one stratum: Cov(y, f) / ((1 + n/N) Var(f))."""
    numerator = math.fsum(t.share**2 * t.covariance / t.gold for t in terms)
    denominator = math.fsum(
        t.share**2 * t.model_variance * (1 / t.gold + 1 / t.population) for t in terms
    )
    if denominator == 0:
        return None
    return numerator / denominator


class _Short(NamedTuple):
    """A stratum with a large share of the population and few gold units of one kind."""

    #: Its place among the strata.
    index: int
    share: float
    #: How many of its gold units are of that kind.
    count: float


def _short_strata(strata: Sequence[_Stratum]) -> tuple[list[_Short], list[_Short]]:
    """The large strata with few gold units that have the category, and those with few that lack
    it, the largest first. A label that several coders split counts as the fraction it is.

    One stratum is the simple design, where the count over the whole sample says it all."""
    having: list[_Short] = []
    lacking: list[_Short] = []
    if len(strata) < 2:
        return having, lacking
    for index, (share, stratum) in enumerate(zip(_shares(strata), strata, strict=True)):
        if share < LARGE_SHARE:
            continue
        with_code = math.fsum(stratum.labels)
        for short, count in ((having, with_code), (lacking, len(stratum.labels) - with_code)):
            if count < FEW_IN_STRATUM:
                short.append(_Short(index, share, count))
    for short in (having, lacking):
        short.sort(key=lambda item: -item.share)
    return having, lacking


# Results ---------------------------------------------------------------------------------------


class PrevalenceEstimate(_Record):
    """One estimate of a category's prevalence, as a share, with its interval.

    The interval is the estimate plus and minus the normal quantile for the confidence level times
    the standard error, clipped to 0 to 1 (the category's notes say when it was clipped).

    Attributes:
        value: the estimate, such as 0.36 for 36%, or ``None`` when it is not defined.
        standard_error: the standard error of the estimate.
        low: the lower end of the interval.
        high: the upper end of the interval.
        reason: why there is no estimate, or ``None`` when there is one.
    """

    value: float | None
    standard_error: float | None = None
    low: float | None = None
    high: float | None = None
    reason: str | None = None


class CategoryPrevalence(_Record):
    """How common one category is: the PPI estimate, and the classical and model-only figures
    beside it.

    Attributes:
        code: the category's code.
        ppi: the PPI++ estimate and its interval.
        classical: the estimate from the gold sample alone, with the same design and lambda 0.
        model_only: the share of the units with a model code that the model gave this code. It has
            no interval, and it carries the model's errors.
        model_weight: lambda, the weight that the model's codes got, from 0 to 1. ``None`` when
            none could be tuned.
        tuned_weight: the tuned weight before it was clipped to 0 to 1. ``None`` when the weight
            was given or none could be tuned.
        effective_gold_units: how many gold units the classical estimate would need for an interval
            as narrow as the PPI one: n times the classical variance over the PPI variance.
        gold_with_code: how many gold units have this code. A unit that the gold coders split on
            counts as the share of them who gave it.
        gold_without_code: how many gold units lack this code, counted in the same way.
        notes: what to know when you read these figures, as sentences.
        few_gold: where so few gold units have this code, or lack it, that its intervals may cover
            less than their level. ``"sample"`` stands for fewer than 10 in the whole gold sample,
            and ``"stratum"`` for fewer than 5 in a stratum with at least a tenth of the
            population. It is empty when neither holds, and ``None`` in a result saved before this
            field was added. The notes give the counts.
    """

    code: str
    ppi: PrevalenceEstimate
    classical: PrevalenceEstimate
    model_only: float | None
    model_weight: float | None
    tuned_weight: float | None = None
    effective_gold_units: float | None = None
    gold_with_code: float
    gold_without_code: float
    notes: tuple[str, ...] = ()
    few_gold: tuple[Literal["sample", "stratum"], ...] | None = None


class Stratum(_Record):
    """One stratum of a stratified design, for one variable.

    Attributes:
        name: the stratum's name, as given in ``strata``.
        population_units: how many of its units have a model code.
        gold_units: how many of its units have a gold value and a model code.
        share: its share of the population, which is every unit with a model code.
    """

    name: str
    population_units: int
    gold_units: int
    share: float


class VariablePrevalence(_Record):
    """How common each category of one variable is, in codebook order.

    The counts say what the figures rest on, and which units are left out.

    Attributes:
        variable: the variable's name.
        type: the level of measurement, ``"nominal"`` or ``"ordinal"``.
        model: the model's coder name.
        gold: the names of the gold coders.
        gold_rule: the text given to say how the gold values were settled, or ``None``.
        design: ``"simple"``, or ``"stratified"`` when strata were given.
        weighting: ``"tuned"``, or ``"fixed"`` when the model's weight was given.
        categories: one result per category.
        strata: the strata with their units and shares. Empty in the simple design.
        population_units: how many units have a model code for this variable.
        uncoded_units: how many units have codes from the model or a gold coder, but no model code
            for this variable. They are left out.
        gold_units: how many units have a gold value and a model code for this variable.
        gold_missing_units: how many other units the gold coders coded, but without a gold value
            for this variable. They are left out of the gold sample.
        gold_uncoded_units: how many units have a gold value, but no model code for this variable.
            They are left out of the gold sample.
        split_units: how many gold units got different codes from the gold coders.
        notes: what to know about the units behind the figures, as sentences.
        confidence: the confidence level of the intervals, as a share.
        method: how the estimates were made.
        interval: how the intervals were made.
        codebook_hash: the codebook's content hash.
        reliacode_version: the version of reliacode that computed the figures.
    """

    variable: str
    type: Literal["nominal", "ordinal"]
    model: str
    gold: tuple[str, ...]
    gold_rule: str | None = None
    design: Literal["simple", "stratified"]
    weighting: Literal["tuned", "fixed"]
    categories: tuple[CategoryPrevalence, ...]
    strata: tuple[Stratum, ...] = ()
    population_units: int
    uncoded_units: int
    gold_units: int
    gold_missing_units: int
    gold_uncoded_units: int
    split_units: int
    notes: tuple[str, ...] = ()
    confidence: float
    method: str = METHOD
    interval: str = INTERVAL
    codebook_hash: str
    reliacode_version: str

    def category(self, code: str) -> CategoryPrevalence:
        """The result for the category whose code is ``code``.

        Args:
            code: the category's code.

        Raises:
            KeyError: the variable has no category with this code. The message lists its codes.
        """
        for result in self.categories:
            if result.code == code:
                return result
        known = ", ".join(result.code for result in self.categories)
        raise KeyError(f'{self.variable} has no category "{code}". Its codes are: {known}.')

    def table(self) -> list[dict[str, object]]:
        """One row per category: the PPI, classical and model-only estimates with their
        intervals, lambda, the effective number of gold units, and the numbers of units.

        ``pandas.DataFrame(result.table())`` turns it into a data frame.
        """
        return [_row(self, category) for category in self.categories]


def _row(result: VariablePrevalence, category: CategoryPrevalence) -> dict[str, object]:
    return {
        "variable": result.variable,
        "code": category.code,
        "ppi": category.ppi.value,
        "ppi_low": category.ppi.low,
        "ppi_high": category.ppi.high,
        "classical": category.classical.value,
        "classical_low": category.classical.low,
        "classical_high": category.classical.high,
        "model_only": category.model_only,
        "model_weight": category.model_weight,
        "effective_gold_units": category.effective_gold_units,
        "gold_units": result.gold_units,
        "population_units": result.population_units,
    }


def variable_prevalence(
    codebook: Codebook,
    codes: Codes,
    variable: str,
    *,
    gold: str | Sequence[str],
    model: str = MODEL_CODER,
    strata: Mapping[str, str] | None = None,
    confidence: float = CONFIDENCE,
    model_weight: float | None = None,
    gold_rule: str | None = None,
) -> VariablePrevalence:
    """How common each category of ``variable`` is: the PPI++ estimate from the model's codes on
    the population and the gold codes on a sample of it, with the classical (gold only) and
    model-only figures beside it.

    The population is every unit with a model code for the variable, the gold units included. The
    gold units must be a random sample of it: a simple random sample, or, with ``strata``, a
    random sample within each stratum. A unit's gold label for a category is 1 or 0 with one
    gold coder; with several, it is the share of them (among those with a value) who gave it, so
    two coders who differ give 0.5. To use only the units on which the coders agree, give one
    coder whose value is empty where they differ.

    Args:
        codebook: the codebook the units were coded with.
        codes: the model's codes and the gold codes, from :func:`reliacode.read_codes`.
        variable: the name of the variable.
        gold: the gold coder, such as ``"anna"``, or the gold coders, such as
            ``["anna", "ben"]``.
        model: the model's coder name: ``"model"`` by default, as :func:`read_codes` names a
            run.
        strata: for a stratified sample, a mapping from each unit to its stratum, such as
            ``{"c1": "forum", "c2": "news"}``. Every unit with a model code or a gold value
            needs one. Each stratum's share of the population is its share of the units with a
            model code.
        confidence: the confidence level of the intervals, as a share: 0.95 by default.
        model_weight: lambda, the weight of the model's codes, from 0 to 1; by default it is
            tuned for each category, as in PPI++. 0 gives the classical estimate and 1 plain
            PPI.
        gold_rule: how the gold values were settled, in one line of your own words, such as
            ``"agreed units only"``. It is kept with the result, for the methods section, and
            changes no figure.

    Raises:
        CodesError: a value is not one of the variable's codes.
        KeyError: the codebook has no variable with that name.
        TypeError, ValueError: the other arguments are not as described, or a unit has no
            stratum.

    Example:
        A model coded 1,000 invented comments. Maya coded 100 of them, drawn at random, and found
        nine comments unclear that the model called "oppose". Each pair below holds the model's
        code and hers:

        >>> both = [("support", "support")] * 40 + [("oppose", "oppose")] * 36
        >>> both += [("oppose", "unclear")] * 9 + [("unclear", "unclear")] * 15
        >>> model_only = [("support",)] * 360 + [("oppose",)] * 405 + [("unclear",)] * 135
        >>> rows = [
        ...     {"unit": str(number), "coder": coder, "variable": "stance", "value": code}
        ...     for number, given in enumerate(both + model_only)
        ...     for coder, code in zip(["model", "maya"], given)
        ... ]
        >>> codes = reliacode.read_codes(codebook, rows)
        >>> result = reliacode.variable_prevalence(codebook, codes, "stance", gold="maya")
        >>> oppose = result.category("oppose")
        >>> round(oppose.model_only, 2), round(oppose.ppi.value, 2)
        (0.45, 0.36)
        >>> round(oppose.ppi.low, 2), round(oppose.ppi.high, 2)
        (0.3, 0.42)
    """
    _check_inputs(codebook, codes)
    settings = _settings(codes, gold, model, strata, confidence, model_weight, gold_rule)
    target = codebook.variable(variable)
    grouped = _grouped(codes, settings)
    _check_strata(settings, [grouped.values.get(target.name, [])])
    return _variable_result(codebook, target, grouped, settings)


class CodebookPrevalence(_Record):
    """How common each category of each variable of a codebook is.

    Attributes:
        codebook_name: the codebook's name.
        codebook_version: the codebook's own version, or ``None``.
        codebook_hash: the codebook's content hash.
        model: the model's coder name.
        gold: the names of the gold coders.
        design: ``"simple"``, or ``"stratified"`` when strata were given.
        weighting: ``"tuned"``, or ``"fixed"`` when the model's weight was given.
        variables: one result per variable.
        confidence: the confidence level of the intervals, as a share.
        method: how the estimates were made.
        interval: how the intervals were made.
        reliacode_version: the version of reliacode that computed the figures.
    """

    codebook_name: str
    codebook_version: str | None = None
    codebook_hash: str
    model: str
    gold: tuple[str, ...]
    design: Literal["simple", "stratified"]
    weighting: Literal["tuned", "fixed"]
    variables: tuple[VariablePrevalence, ...]
    confidence: float
    method: str = METHOD
    interval: str = INTERVAL
    reliacode_version: str

    def variable(self, name: str) -> VariablePrevalence:
        """The result for the variable called ``name``.

        Args:
            name: the variable's name.

        Raises:
            KeyError: there is no result for this variable. The message lists those there are.
        """
        for result in self.variables:
            if result.variable == name:
                return result
        known = ", ".join(result.variable for result in self.variables)
        raise KeyError(f'There is no result for "{name}". The variables are: {known}.')

    def table(self) -> list[dict[str, object]]:
        """One row per variable and category, as in :meth:`VariablePrevalence.table`.

        ``pandas.DataFrame(result.table())`` turns it into a data frame.
        """
        return [row for result in self.variables for row in result.table()]


def codebook_prevalence(
    codebook: Codebook,
    codes: Codes,
    *,
    gold: str | Sequence[str],
    variables: Sequence[str] | str | None = None,
    model: str = MODEL_CODER,
    strata: Mapping[str, str] | None = None,
    confidence: float = CONFIDENCE,
    model_weight: float | None = None,
    gold_rule: str | None = None,
) -> CodebookPrevalence:
    """How common each category of every variable of the codebook (or the ones named) is.

    Each variable's result is exactly what :func:`variable_prevalence` gives for it.

    Args:
        codebook: the codebook the units were coded with.
        codes: the model's codes and the gold codes, from :func:`reliacode.read_codes`.
        gold: the gold coder, or a list of the gold coders.
        variables: the name of one variable, or a list of names. All variables by default, in
            codebook order; a variable without codes gets a result that says so.
        model: the model's coder name: ``"model"`` by default.
        strata: for a stratified sample, a mapping from each unit to its stratum, as in
            :func:`variable_prevalence`.
        confidence: the confidence level of the intervals, as a share: 0.95 by default.
        model_weight: lambda, the weight of the model's codes, from 0 to 1. By default it is tuned
            for each category of each variable.
        gold_rule: how the gold values were settled, in one line of your own words. Each
            variable's result keeps it.

    Raises:
        CodesError: a value is not one of its variable's codes.
        KeyError: the codebook has no variable with a name given.
        TypeError, ValueError: the other arguments are not as described, or a unit has no
            stratum.

    Example:
        With the codes from the example of :func:`variable_prevalence`:

        >>> result = reliacode.codebook_prevalence(codebook, codes, gold="maya")
        >>> for row in result.table():
        ...     print(row["code"], round(row["model_only"], 2), round(row["ppi"], 2))
        support 0.4 0.4
        oppose 0.45 0.36
        unclear 0.15 0.24
    """
    from reliacode import __version__  # here, because the package imports this module

    _check_inputs(codebook, codes)
    settings = _settings(codes, gold, model, strata, confidence, model_weight, gold_rule)
    names = _chosen_variables(codebook, variables, "estimate")
    grouped = _grouped(codes, settings)
    _check_strata(settings, [grouped.values.get(name, []) for name in names])
    results = tuple(
        _variable_result(codebook, codebook.variable(name), grouped, settings) for name in names
    )
    return CodebookPrevalence(
        codebook_name=codebook.name,
        codebook_version=codebook.version,
        codebook_hash=codebook.content_hash(),
        model=settings.model,
        gold=settings.gold,
        design=_design(settings),
        weighting=_weighting(settings),
        variables=results,
        confidence=settings.confidence,
        reliacode_version=__version__,
    )


# Inputs ----------------------------------------------------------------------------------------


class _Settings(NamedTuple):
    model: str
    gold: tuple[str, ...]
    #: Each unit's stratum, or None in the simple design.
    strata: dict[str, str] | None
    confidence: float
    #: The weight given, or None to tune it.
    weight: float | None
    gold_rule: str | None


def _design(settings: _Settings) -> Literal["simple", "stratified"]:
    return "simple" if settings.strata is None else "stratified"


def _weighting(settings: _Settings) -> Literal["tuned", "fixed"]:
    return "tuned" if settings.weight is None else "fixed"


def _settings(
    codes: Codes,
    gold: object,
    model: object,
    strata: object,
    confidence: object,
    model_weight: object,
    gold_rule: object,
) -> _Settings:
    known = codes.coders
    listed = ", ".join(known)
    if not isinstance(model, str) or not model.strip():
        raise TypeError(
            f'model should be the name of the model\'s coder, such as "model", but it is '
            f"{describe(model)}."
        )
    if model not in known:
        raise ValueError(
            f'There are no codes from the coder "{model}", the model. The coders are: {listed}. '
            'Name the model\'s coder with model="...".'
        )
    if isinstance(gold, str):
        names = [gold]
    elif isinstance(gold, Sequence):
        names = list(gold)
    else:
        raise TypeError(
            'gold should be the gold coder, such as gold="anna", or a list of gold coders, such '
            f'as gold=["anna", "ben"], but it is {describe(gold)}.'
        )
    if not names:
        raise ValueError(
            'gold is empty. Name the gold coder, such as gold="anna", or the gold coders, such '
            'as gold=["anna", "ben"].'
        )
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"The gold coders' names should be text, but one is {describe(name)}.")
        if name not in known:
            raise ValueError(
                f'There are no codes from the gold coder "{name}". The coders are: {listed}.'
            )
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f'The gold coder "{repeated[0]}" is named more than once in gold.')
    if model in names:
        raise ValueError(
            f'The model\'s coder "{model}" is also named as a gold coder. The gold codes should '
            "come from other coders, usually people."
        )
    return _Settings(
        model=model,
        gold=tuple(sorted(names)),
        strata=_strata(strata),
        confidence=_check_confidence(confidence),
        weight=_check_weight(model_weight),
        gold_rule=_check_gold_rule(gold_rule),
    )


def _label(value: object) -> str | None:
    """A unit id or stratum name as text, or None when it is neither text nor a whole number."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _strata(strata: object) -> dict[str, str] | None:
    if strata is None:
        return None
    if not isinstance(strata, Mapping):
        raise TypeError(
            'strata should be a mapping from each unit to its stratum, such as {"c1": "forum", '
            f'"c2": "news"}}, but it is {describe(strata)}.'
        )
    result: dict[str, str] = {}
    for unit, stratum in strata.items():
        key = _label(unit)
        if key is None:
            raise TypeError(
                "The units in strata should be text or whole numbers, as in the codes, but one "
                f"is {describe(unit)}."
            )
        name = _label(stratum)
        if name is None:
            raise TypeError(
                f'The stratum of unit "{key}" should be text or a whole number, but it is '
                f"{describe(stratum)}."
            )
        if result.get(key, name) != name:
            raise ValueError(
                f'The unit "{key}" is given two strata, "{result[key]}" and "{name}". Give each '
                "unit one stratum."
            )
        result[key] = name
    if not result:
        raise ValueError(
            "strata is empty. Give each unit's stratum, or leave strata out for a simple random "
            "sample."
        )
    return result


def _check_weight(weight: object) -> float | None:
    if weight is None:
        return None
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not 0 <= weight <= 1  # also refuses NaN
    ):
        raise ValueError(
            "model_weight should be a number from 0 to 1 (0 gives the classical estimate and 1 "
            f"plain PPI), or None to tune it, but it is {weight!r}."
        )
    return float(weight)


def _check_gold_rule(rule: object) -> str | None:
    if rule is None:
        return None
    if not isinstance(rule, str):
        raise TypeError(
            "gold_rule should be text that says how the gold values were settled, such as "
            f'gold_rule="agreed units only", but it is {describe(rule)}.'
        )
    if not rule.strip():
        raise ValueError(
            "gold_rule is empty. Say how the gold values were settled, such as "
            'gold_rule="agreed units only", or leave it out.'
        )
    if rule.splitlines() != [rule]:  # also refuses a line break at the end
        raise ValueError("gold_rule has a line break. Write it on one line.")
    return rule


class _Grouped(NamedTuple):
    """The model's and the gold coders' values, grouped by variable, read once."""

    values: dict[str, list[CodedValue]]
    #: The units with any value, or missing value, from the model or a gold coder.
    seen: set[str]
    #: The units with any value, or missing value, from a gold coder: the gold sample.
    sampled: set[str]


def _grouped(codes: Codes, settings: _Settings) -> _Grouped:
    coders = {settings.model, *settings.gold}
    values: dict[str, list[CodedValue]] = {}
    seen: set[str] = set()
    sampled: set[str] = set()
    for item in codes.values:
        if item.coder not in coders:
            continue
        seen.add(item.unit)
        if item.coder != settings.model:
            sampled.add(item.unit)
        values.setdefault(item.variable, []).append(item)
    return _Grouped(values, seen, sampled)


def _check_strata(settings: _Settings, value_lists: Sequence[Sequence[CodedValue]]) -> None:
    if settings.strata is None:
        return
    needing = {item.unit for values in value_lists for item in values if item.value is not None}
    missing = sorted(needing - settings.strata.keys())
    if not missing:
        return
    shown = ", ".join(f'"{unit}"' for unit in missing[:_SHOWN_UNITS])
    if len(missing) > _SHOWN_UNITS:
        shown += f" and {len(missing) - _SHOWN_UNITS:,} more"
    raise ValueError(
        f"{_many(len(missing), 'unit has', 'units have')} no stratum: {shown}. In a stratified "
        "design every unit with a model code or a gold value needs one: add "
        f"{'it' if len(missing) == 1 else 'them'} to strata."
    )


def _many(count: int, singular: str, plural: str) -> str:
    return f"{count:,} {singular if count == 1 else plural}"


# One variable ----------------------------------------------------------------------------------

#: The note every variable with a model code carries.
MODEL_ONLY_NOTE = (
    "The model-only figure is the share of the units with a model code that the model gave each "
    "code. It has no interval, and it carries the model's errors, which the PPI figure corrects."
)


def _variable_result(
    codebook: Codebook, variable: Variable, grouped: _Grouped, settings: _Settings
) -> VariablePrevalence:
    from reliacode import __version__  # here, because the package imports this module

    model_codes: dict[str, str] = {}
    gold_codes: dict[str, list[str]] = {}
    problems = []
    allowed = set(variable.codes)
    for item in grouped.values.get(variable.name, ()):
        if item.value is None:
            continue
        if item.value not in allowed:
            message = _unknown_code(item.value, variable.name, variable.codes)
            problems.append(Problem(message, _place(item, "")))
        elif item.coder == settings.model:
            model_codes[item.unit] = item.value
        else:
            gold_codes.setdefault(item.unit, []).append(item.value)
    if problems:
        raise CodesError(problems)
    used = sorted(unit for unit in gold_codes if unit in model_codes)

    def group(unit: str) -> str:
        return "" if settings.strata is None else settings.strata[unit]

    population: dict[str, Counter[str]] = {}
    for unit, code in model_codes.items():
        population.setdefault(group(unit), Counter())[code] += 1
    gold_in: dict[str, list[tuple[list[str], str]]] = {}
    for unit in used:
        gold_in.setdefault(group(unit), []).append((gold_codes[unit], model_codes[unit]))
    data = _Data(variable, settings, population, gold_in, len(model_codes), len(used))
    counts = {
        "uncoded_units": len(grouped.seen - model_codes.keys()),
        "gold_missing_units": len(grouped.sampled - gold_codes.keys()),
        "gold_uncoded_units": len(gold_codes) - len(used),
        "split_units": sum(1 for unit in used if len(set(gold_codes[unit])) > 1),
    }
    reason = _undefined(data)
    return VariablePrevalence(
        variable=variable.name,
        type=variable.type,
        model=settings.model,
        gold=settings.gold,
        gold_rule=settings.gold_rule,
        design=_design(settings),
        weighting=_weighting(settings),
        categories=tuple(_category(data, code, reason) for code in variable.codes),
        strata=_strata_records(data),
        population_units=data.population_units,
        gold_units=data.gold_units,
        **counts,
        notes=_variable_notes(data, **counts),
        confidence=settings.confidence,
        codebook_hash=codebook.content_hash(),
        reliacode_version=__version__,
    )


class _Data(NamedTuple):
    """One variable's codes, ready to estimate from."""

    variable: Variable
    settings: _Settings
    #: For each stratum ("" in the simple design), how many units the model gave each code.
    population: dict[str, Counter[str]]
    #: For each stratum, its gold units: the gold codes given, and the model's code.
    gold: dict[str, list[tuple[list[str], str]]]
    population_units: int
    gold_units: int

    @property
    def names(self) -> list[str]:
        """The strata with units that have a model code, sorted."""
        return sorted(self.population)


def _strata_records(data: _Data) -> tuple[Stratum, ...]:
    if data.settings.strata is None:
        return ()
    return tuple(
        Stratum(
            name=name,
            population_units=sum(data.population[name].values()),
            gold_units=len(data.gold.get(name, [])),
            share=sum(data.population[name].values()) / data.population_units,
        )
        for name in data.names
    )


def _undefined(data: _Data) -> str | None:
    """Why no estimate can be made for this variable, or None when one can."""
    if not data.population_units:
        return "No estimate: the model coded no unit for this variable."
    if not data.gold_units:
        return "No estimate: no gold unit has both a gold value and a model code for this variable."
    if data.settings.strata is None:
        if data.gold_units < 2:
            return (
                "No estimate: only 1 gold unit has both a gold value and a model code for this "
                "variable, and at least two are needed to estimate a variance."
            )
        return None
    few = [(name, len(data.gold.get(name, []))) for name in data.names]
    few = [(name, count) for name, count in few if count < 2]
    if not few:
        return None
    listed = [f'"{name}" ({count})' for name, count in few[:_SHOWN_UNITS]]
    if len(few) > _SHOWN_UNITS:
        listed.append(f"{len(few) - _SHOWN_UNITS:,} more")
    if len(few) == 1:
        name, count = few[0]
        return (
            "No estimate: each stratum needs at least two gold units for this variable to "
            f'estimate its variance, and the stratum "{name}" has {count}. Code more of its '
            "units, or merge it with a neighboring stratum."
        )
    joined = ", ".join(listed[:-1]) + " and " + listed[-1]
    return (
        "No estimate: each stratum needs at least two gold units for this variable to estimate "
        f"its variance, and the strata {joined} have fewer. Code more of their units, or merge "
        "them with neighboring strata."
    )


def _category(data: _Data, code: str, reason: str | None) -> CategoryPrevalence:
    strata = [
        _Stratum(
            population=sum(data.population[name].values()),
            model_count=data.population[name][code],
            labels=tuple(given.count(code) / len(given) for given, _ in data.gold.get(name, [])),
            model=tuple(int(model == code) for _, model in data.gold.get(name, [])),
        )
        for name in data.names
    ]
    with_code = math.fsum(label for stratum in strata for label in stratum.labels)
    model_only = (
        math.fsum(stratum.model_count for stratum in strata) / data.population_units
        if data.population_units
        else None
    )
    fixed = data.settings.weight
    if reason is not None:
        missing = PrevalenceEstimate(value=None, reason=reason)
        return CategoryPrevalence(
            code=code,
            ppi=missing,
            classical=missing,
            model_only=model_only,
            model_weight=fixed,
            gold_with_code=with_code,
            gold_without_code=data.gold_units - with_code,
            few_gold=(),
        )
    notes: list[str] = []
    tuned = None
    weight = fixed
    if fixed is None:
        tuned = _tuned_weight(strata)
        weight = _clipped_weight(tuned, code, data, notes)
    few_gold: list[Literal["sample", "stratum"]] = []
    if few_notes := _few_notes(code, with_code, data.gold_units - with_code, data.gold_units):
        few_gold.append("sample")
    if stratum_notes := _stratum_notes(code, strata, data):
        few_gold.append("stratum")
    notes += [*few_notes, *stratum_notes]
    z = NormalDist().inv_cdf(1 - (1 - data.settings.confidence) / 2)
    value, variance = _ppi(strata, 0.0 if weight is None else weight)
    classical_value, classical_variance = _ppi(strata, 0.0)
    ppi = _estimate("PPI", value, variance, z, notes)
    classical = _estimate("classical", classical_value, classical_variance, z, notes)
    effective = None
    if variance > 0:
        effective = data.gold_units * classical_variance / variance
    else:
        notes.append("No effective number of gold units: the PPI variance is 0.")
    return CategoryPrevalence(
        code=code,
        ppi=ppi,
        classical=classical,
        model_only=model_only,
        model_weight=weight,
        tuned_weight=tuned,
        effective_gold_units=effective,
        gold_with_code=with_code,
        gold_without_code=data.gold_units - with_code,
        notes=tuple(notes),
        few_gold=tuple(few_gold),
    )


def _clipped_weight(tuned: float | None, code: str, data: _Data, notes: list[str]) -> float | None:
    if tuned is None:
        where = "" if data.settings.strata is None else " within each stratum"
        notes.append(
            f'No tuned weight: the model gave "{code}" to every unit or to none{where}, so its '
            "codes say nothing about which units have it. The PPI figure is the classical one."
        )
        return None
    if tuned < 0:
        notes.append(
            f"The tuned weight was {tuned:.3g}, below 0, so it is set to 0: the model's codes "
            f'for "{code}" do not help here, and the PPI figure is the classical one.'
        )
        return 0.0
    if tuned > 1:
        notes.append(f"The tuned weight was {tuned:.3g}, above 1, so it is set to 1 (plain PPI).")
        return 1.0
    return tuned


def _few_notes(code: str, with_code: float, without_code: float, gold_units: int) -> list[str]:
    notes = []
    for count, verb in ((with_code, "have"), (without_code, "lack")):
        if count < FEW:
            notes.append(
                f'Only {count:g} of the {gold_units:,} gold units {verb} "{code}" (fewer than '
                f"{FEW}), so the normal interval may be poor."
            )
    return notes


def _stratum_notes(code: str, strata: Sequence[_Stratum], data: _Data) -> list[str]:
    notes = []
    for short, verb in zip(_short_strata(strata), ("have", "lack"), strict=True):
        if not short:
            continue
        if len(short) == 1:
            index, share, count = short[0]
            found = (
                f'The stratum "{data.names[index]}" holds {share:.0%} of the population, but '
                f'only {count:g} of its {len(strata[index].labels):,} gold units {verb} "{code}" '
                f"(fewer than {FEW_IN_STRATUM})"
            )
        else:
            listed = [
                f'"{data.names[index]}" ({share:.0%} of the population; {count:g} of '
                f"{len(strata[index].labels):,} gold units)"
                for index, share, count in short
            ]
            found = (
                f"The strata {', '.join(listed[:-1])} and {listed[-1]} each hold a large share of "
                f'the population, but few of their gold units {verb} "{code}" (fewer than '
                f"{FEW_IN_STRATUM} in each)"
            )
        notes.append(
            f"{found}, so the interval may cover less than its nominal "
            f'{100 * data.settings.confidence:g}%. See "How well the interval covers" at '
            f"{COVERAGE_GUIDE}."
        )
    return notes


def _estimate(
    name: str, value: float, variance: float, z: float, notes: list[str]
) -> PrevalenceEstimate:
    error = math.sqrt(variance)
    low, high = value - z * error, value + z * error
    if not 0 <= value <= 1:
        side, bound = ("below", 0) if value < 0 else ("above", 1)
        notes.append(
            f"The {name} estimate, {value:.3g}, is {side} {bound}. It is reported as computed, "
            f"not set to {bound}."
        )
    if error == 0:
        notes.append(
            f"The {name} interval has no width: its variance is 0, so it understates the "
            "uncertainty."
        )
    shown_low, shown_high = min(1.0, max(0.0, low)), min(1.0, max(0.0, high))
    if (shown_low, shown_high) != (low, high):
        notes.append(
            f"The {name} interval ran from {low:.3g} to {high:.3g}. It is clipped to "
            f"{shown_low:.3g} to {shown_high:.3g}, since a share lies between 0 and 1."
        )
    return PrevalenceEstimate(value=value, standard_error=error, low=shown_low, high=shown_high)


def _variable_notes(
    data: _Data,
    *,
    uncoded_units: int,
    gold_missing_units: int,
    gold_uncoded_units: int,
    split_units: int,
) -> tuple[str, ...]:
    notes = []
    within = "" if data.settings.strata is None else " within their stratum"
    if data.population_units:
        notes.append(MODEL_ONLY_NOTE)
    if uncoded_units:
        coded = (
            f": the estimates are for the {data.population_units:,} units the model coded"
            if data.population_units
            else ""
        )
        notes.append(
            f"{_many(uncoded_units, 'unit has', 'units have')} no model code for this variable "
            f"and {'is' if uncoded_units == 1 else 'are'} left out{coded}."
        )
    if gold_missing_units:
        notes.append(
            f"{_many(gold_missing_units, 'unit', 'units')} the gold coders coded "
            f"{'has' if gold_missing_units == 1 else 'have'} no gold value for this variable and "
            f"{'is' if gold_missing_units == 1 else 'are'} left out of its gold sample. The "
            f"intervals assume that such units are missing at random{within}."
        )
    if gold_uncoded_units:
        notes.append(
            f"{_many(gold_uncoded_units, 'gold unit has', 'gold units have')} no model code for "
            f"this variable and {'is' if gold_uncoded_units == 1 else 'are'} left out of its "
            f"gold sample. The intervals assume that such units are missing at random{within}."
        )
    if split_units:
        notes.append(
            f"The gold coders gave different codes to {_many(split_units, 'unit', 'units')}. "
            "Each counts as the share of the coders who gave each code."
        )
    return tuple(notes)
