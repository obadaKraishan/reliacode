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
"""

import math
from collections.abc import Sequence
from typing import NamedTuple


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
