"""The statistical core of the prevalence module: the PPI++ estimate, its variance and the tuned
weight, checked against figures worked out by hand."""

import statistics
from fractions import Fraction

import pytest

from reliacode.prevalence import (
    _covariance,
    _population_variance,
    _ppi,
    _Stratum,
    _tuned_weight,
    _weight_formula,
    _WeightTerms,
)

# Two strata, worked out by hand below.
# Stratum A: 6 units with a model code, 3 of them given the category; gold units y = 1, 0, 1
# with model codes f = 1, 0, 0.
# Stratum B: 4 units, 1 given the category; gold units y = 0.5, 0 (two coders who differ, then
# none) with f = 1, 0.
A = _Stratum(population=6, model_count=3, labels=(1.0, 0.0, 1.0), model=(1, 0, 0))
B = _Stratum(population=4, model_count=1, labels=(0.5, 0.0), model=(1, 0))


def test_two_strata_worked_out_by_hand() -> None:
    w_a, w_b = Fraction(6, 10), Fraction(4, 10)
    # Stratum A: mean y 2/3, gold mean f 1/3, population mean f 1/2, so the gap is 1/6.
    # Var(f) over its population: 3 * 3 / 6 / 5 = 3/10.
    # Cov(y, f): deviations (1/3, -2/3, 1/3) and (2/3, -1/3, -1/3), products 2/9 + 2/9 - 1/9,
    # divided by 2: 1/6.
    # Stratum B: mean y 1/4, gold mean f 1/2, population mean f 1/4, so the gap is -1/4.
    # Var(f) = 1 * 3 / 4 / 3 = 1/4. Cov(y, f): deviations (1/4, -1/4) and (1/2, -1/2), sum
    # 1/4, divided by 1: 1/4.
    numerator = w_a**2 * Fraction(1, 6) / 3 + w_b**2 * Fraction(1, 4) / 2
    denominator = w_a**2 * Fraction(3, 10) * (Fraction(1, 3) + Fraction(1, 6)) + w_b**2 * Fraction(
        1, 4
    ) * (Fraction(1, 2) + Fraction(1, 4))
    weight = numerator / denominator
    assert weight == Fraction(10, 21)
    # Estimate: 0.6 (2/3 + 10/21 * 1/6) + 0.4 (1/4 - 10/21 * 1/4) = 0.6 * 47/63 + 0.4 * 11/84.
    estimate = w_a * (Fraction(2, 3) + weight * Fraction(1, 6)) + w_b * (
        Fraction(1, 4) - weight * Fraction(1, 4)
    )
    assert estimate == Fraction(1, 2)
    # Stratum A's differences y - lambda f are (11/21, 0, 1): mean 32/63, squared deviations
    # (1 + 1024 + 961) / 3969, divided by 2: 331/1323. Stratum B's are (1/42, 0): 1/3528.
    part_a = weight**2 * Fraction(3, 10) / 6 + Fraction(331, 1323) / 3
    part_b = weight**2 * Fraction(1, 4) / 4 + Fraction(1, 3528) / 2
    variance = w_a**2 * part_a + w_b**2 * part_b
    assert variance == Fraction(107, 2940)
    # The classical figure (lambda = 0): 0.6 * 2/3 + 0.4 * 1/4, with variance
    # 0.36 * (1/3) / 3 + 0.16 * (1/8) / 2.
    classical = w_a * Fraction(2, 3) + w_b * Fraction(1, 4)
    classical_variance = w_a**2 * Fraction(1, 3) / 3 + w_b**2 * Fraction(1, 8) / 2
    assert (classical, classical_variance) == (Fraction(1, 2), Fraction(1, 20))

    assert _tuned_weight([A, B]) == pytest.approx(float(weight), abs=1e-15)
    assert _ppi([A, B], float(weight)) == pytest.approx(
        (float(estimate), float(variance)), abs=1e-15
    )
    assert _ppi([A, B], 0.0) == pytest.approx((0.5, 0.05), abs=1e-15)


def test_one_stratum_is_the_simple_formula() -> None:
    labels = [1.0, 0.0, 1.0, 1.0, 0.5, 0.0, 0.0, 1.0]
    model = [1, 0, 1, 0, 1, 0, 1, 1]
    population, model_count = 40, 19
    stratum = _Stratum(population, model_count, tuple(labels), tuple(model))
    n, big_n = len(labels), population
    population_values = [1.0] * model_count + [0.0] * (population - model_count)
    var_f = statistics.variance(population_values)
    cov = statistics.covariance(labels, model)
    tuned = cov / ((1 + n / big_n) * var_f)
    assert _tuned_weight([stratum]) == pytest.approx(tuned, abs=1e-15)
    for weight in (0.0, 0.3, tuned, 1.0):
        rest = [y - weight * f for y, f in zip(labels, model, strict=True)]
        estimate = statistics.fmean(labels) + weight * (
            model_count / population - statistics.fmean(model)
        )
        variance = weight**2 * var_f / big_n + statistics.variance(rest) / n
        assert _ppi([stratum], weight) == pytest.approx((estimate, variance), abs=1e-15)


def test_the_tuned_weight_minimizes_the_variance_when_both_variances_of_f_agree() -> None:
    # Var(f) is 3 * 6 / 9 / 8 = 1/4 over the population and 1 * 3 / 4 / 3 = 1/4 over the gold
    # units, so the variance is the quadratic the tuned weight is derived from, and the weight
    # is its exact minimum.
    stratum = _Stratum(population=9, model_count=3, labels=(1.0, 1.0, 0.0, 0.0), model=(1, 0, 0, 0))
    assert _population_variance(3, 9) == _covariance(stratum.model, stratum.model) == 0.25
    best = _tuned_weight([stratum])
    assert best is not None and 0 < best < 1
    lowest = _ppi([stratum], best)[1]
    for step in (-0.1, -1e-4, 1e-4, 0.1):
        assert _ppi([stratum], best + step)[1] > lowest


def test_with_no_variation_in_the_model_codes_there_is_no_tuned_weight() -> None:
    every = _Stratum(population=5, model_count=5, labels=(1.0, 0.0), model=(1, 1))
    none = _Stratum(population=7, model_count=0, labels=(1.0, 0.0, 0.0), model=(0, 0, 0))
    assert _tuned_weight([every, none]) is None
    # Then the estimate and its variance are the same for any weight.
    assert _ppi([every, none], 0.7) == pytest.approx(_ppi([every, none], 0.0), abs=1e-15)


def test_the_weight_formula_with_one_stratum() -> None:
    terms = _WeightTerms(share=1.0, gold=20, population=180, covariance=0.12, model_variance=0.2)
    assert _weight_formula([terms]) == pytest.approx(0.12 / ((1 + 20 / 180) * 0.2), abs=1e-15)


def test_the_divisor_can_be_the_number_of_values() -> None:
    # ppi_py divides by m rather than m - 1; the core can too, for the reference tests.
    values = [0.0, 1.0, 1.0, 0.5]
    assert _covariance(values, values, ddof=0) == pytest.approx(statistics.pvariance(values))
    assert _population_variance(2, 8, ddof=0) == pytest.approx(
        statistics.pvariance([1, 1] + [0] * 6)
    )
