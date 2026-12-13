"""reliacode's PPI++ against ppi_py, the reference code of the PPI and PPI++ papers, on fixed
invented data (the simple design).

The values were computed once by ppi_py 0.2.3, by ``tests/reference/make_ppi_reference.py``, and
are kept in ``tests/fixtures/ppi_reference.json`` with the versions used. reliacode does not
depend on ppi_py.

reliacode computes as ppi_py does, with the gold units part of the population, except in two
ways, and the tests pin both:

- **The divisor.** ppi_py's interval divides each variance by the number of values (numpy's
  ``std``), and its tuned lambda divides the covariance by n. reliacode divides every variance
  and covariance by the number of values minus one. With the divisor set to ppi_py's, reliacode
  gives ppi_py's estimates and intervals to within 1e-9.
- **The variance of the model's codes in the tuned lambda.** ppi_py takes it over the gold units
  and the unlabeled units pooled, which are every unit with a prediction when the two are
  separate samples. reliacode's population already holds every unit with a model code, the gold
  units included, so reliacode takes it over the population: pooling would count the gold units
  twice. With ppi_py's choices, reliacode's formula gives ppi_py's lambda to within 1e-9.

Both clip the tuned lambda to 0 to 1 the same way.
"""

import json
import math
import statistics
from statistics import NormalDist

import pytest

from helpers import FIXTURES, one_variable
from reliacode import parse_codebook, read_codes, variable_prevalence
from reliacode.prevalence import _covariance, _ppi, _Stratum, _tuned_weight, _weight_formula
from reliacode.prevalence import _WeightTerms as Terms

REFERENCE = json.loads((FIXTURES / "ppi_reference.json").read_text(encoding="utf-8"))
SETS = REFERENCE["sets"]
NAMES = [data["name"] for data in SETS]
Z = NormalDist().inv_cdf(1 - (1 - REFERENCE["confidence"]) / 2)


def stratum(data: dict) -> _Stratum:
    model = [int(code) for code in data["model"]]
    labels = tuple(data["labels"])
    return _Stratum(len(model), sum(model), labels, tuple(model[: len(labels)]))


def interval(strata: list[_Stratum], weight: float, ddof: int) -> dict[str, float]:
    estimate, variance = _ppi(strata, weight, ddof)
    half = Z * math.sqrt(variance)
    return {"estimate": estimate, "low": estimate - half, "high": estimate + half}


def test_the_reference_file_says_how_it_was_made() -> None:
    assert REFERENCE["made_with"]["ppi-python"] == "0.2.3"
    assert set(REFERENCE["made_with"]) == {"python", "ppi-python", "numpy"}
    assert len(SETS) == 6
    assert any(0.5 in data["labels"] for data in SETS)
    assert any(data["tuned"]["lambda_unclipped"] < 0 for data in SETS)


@pytest.mark.parametrize("weight", ["0.0", "0.5", "1.0"])
@pytest.mark.parametrize("number", range(6), ids=NAMES)
def test_with_ppi_pys_divisor_a_given_weight_gives_ppi_pys_interval(
    number: int, weight: str
) -> None:
    data = SETS[number]
    ours = interval([stratum(data)], float(weight), ddof=0)
    assert ours == pytest.approx(data["given"][weight], abs=1e-9)


@pytest.mark.parametrize("number", range(6), ids=NAMES)
def test_with_ppi_pys_divisor_and_lambda_the_tuned_interval_is_ppi_pys(number: int) -> None:
    data = SETS[number]
    tuned = data["tuned"]
    ours = interval([stratum(data)], tuned["lambda"], ddof=0)
    assert ours == pytest.approx({key: tuned[key] for key in ("estimate", "low", "high")}, abs=1e-9)


@pytest.mark.parametrize("number", range(6), ids=NAMES)
def test_with_ppi_pys_choices_the_weight_formula_gives_ppi_pys_lambda(number: int) -> None:
    data = SETS[number]
    labels = data["labels"]
    model = [float(code) for code in data["model"]]
    gold_model = model[: len(labels)]
    terms = Terms(
        share=1.0,
        gold=len(labels),
        population=len(model),
        covariance=_covariance(labels, gold_model, ddof=0),
        model_variance=statistics.variance(gold_model + model),
    )
    unclipped = _weight_formula([terms])
    assert unclipped == pytest.approx(data["tuned"]["lambda_unclipped"], abs=1e-9)
    assert min(1.0, max(0.0, unclipped)) == pytest.approx(data["tuned"]["lambda"], abs=1e-9)


@pytest.mark.parametrize("number", range(6), ids=NAMES)
def test_reliacodes_own_weight_is_the_formula_with_its_divisor_and_population(
    number: int,
) -> None:
    data = SETS[number]
    labels = data["labels"]
    model = [float(code) for code in data["model"]]
    n, big_n = len(labels), len(model)
    by_hand = statistics.covariance(labels, model[:n]) / (
        (1 + n / big_n) * statistics.variance(model)
    )
    ours = _tuned_weight([stratum(data)])
    assert ours == pytest.approx(by_hand, abs=1e-12)
    # On these data sets the two lambdas differ by at most 0.011 (1.3%): the divisor moves the
    # covariance by n / (n - 1), and the two variances of the model's codes differ a little.
    assert abs(ours - data["tuned"]["lambda_unclipped"]) < 0.015


@pytest.mark.parametrize("number", range(6), ids=NAMES)
def test_reliacodes_interval_is_ppi_pys_widened_by_its_divisor(number: int) -> None:
    data = SETS[number]
    n, big_n = len(data["labels"]), len(data["model"])
    for weight in ("0.5", "1.0"):
        reference = data["given"][weight]
        ours = interval([stratum(data)], float(weight), ddof=1)
        assert ours["estimate"] == pytest.approx(reference["estimate"], abs=1e-12)
        # Each variance grows by N / (N - 1) or n / (n - 1), so the half-width grows by a
        # factor between their square roots.
        ratio = (ours["high"] - ours["low"]) / (reference["high"] - reference["low"])
        assert math.sqrt(big_n / (big_n - 1)) - 1e-12 <= ratio <= math.sqrt(n / (n - 1)) + 1e-12


@pytest.mark.parametrize("number", range(6), ids=NAMES)
def test_the_public_functions_give_what_the_core_gives_on_ppi_pys_data(number: int) -> None:
    data = SETS[number]
    codebook = parse_codebook(one_variable(["yes", "no"]))
    found = [
        {
            "unit": f"p{n}",
            "coder": "model",
            "variable": "v",
            "value": "yes" if code == "1" else "no",
        }
        for n, code in enumerate(data["model"])
    ]
    for n, label in enumerate(data["labels"]):
        # A label of 0.5 is two gold coders who differ; ben codes only those units.
        anna = "yes" if label > 0 else "no"
        found.append({"unit": f"p{n}", "coder": "anna", "variable": "v", "value": anna})
        if label == 0.5:
            found.append({"unit": f"p{n}", "coder": "ben", "variable": "v", "value": "no"})
    codes = read_codes(codebook, found)
    gold = ["anna", "ben"] if "ben" in codes.coders else ["anna"]
    tuned = variable_prevalence(codebook, codes, "v", gold=gold).category("yes")
    core = stratum(data)
    assert tuned.tuned_weight == pytest.approx(_tuned_weight([core]), abs=1e-12)
    weight = tuned.model_weight
    assert tuned.ppi.value == pytest.approx(_ppi([core], weight)[0], abs=1e-12)
    assert tuned.ppi.standard_error == pytest.approx(math.sqrt(_ppi([core], weight)[1]), abs=1e-12)
    given = variable_prevalence(codebook, codes, "v", gold=gold, model_weight=0.5)
    assert given.category("yes").ppi.value == pytest.approx(
        data["given"]["0.5"]["estimate"], abs=1e-9
    )
