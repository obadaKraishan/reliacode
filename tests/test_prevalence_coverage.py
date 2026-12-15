"""How often the PPI intervals cover the true prevalence when the model is biased, under the
simple and the stratified design.

Each simulation invents one fixed population (seeded): every unit's true code and the model's
code, with the model wrong more often in some strata than in others. It then draws many gold
samples from it at random (within strata, for the stratified design), computes the 95% PPI and
classical intervals from each, and counts how often they hold the population's true share. The
draws go through the same core functions as :func:`reliacode.variable_prevalence`, which the
other tests check against it, so that thousands of samples take a second or two. Draws use only
``random.Random(seed).random()``, whose sequence Python keeps the same across versions, so the
figures that ``docs/prevalence.md`` reports are the same on every supported version.

With enough gold units, the intervals cover about 95% of the time. With few gold units that have
the category in a stratum that holds much of the population, the normal interval runs narrow;
two simulations pin how much, and the docs say so.

The same simulations, with four more designs, show when the note on such a stratum comes
(``LARGE_SHARE`` and ``FEW_IN_STRATUM`` were chosen from them): with most samples of the designs
whose intervals run narrow, and with few samples of the others.
"""

import math
import random
from pathlib import Path
from statistics import NormalDist, fmean
from typing import NamedTuple

import pytest

from reliacode.prevalence import (
    FEW_IN_STRATUM,
    LARGE_SHARE,
    _ppi,
    _short_strata,
    _Stratum,
    _tuned_weight,
)

DRAWS = 2000
CONFIDENCE = 0.95
#: Coverage within this of 95% passes. With 2,000 draws, the coverage's standard error is
#: about 0.005, so this is about four standard errors.
TOLERANCE = 0.02
Z = NormalDist().inv_cdf(1 - (1 - CONFIDENCE) / 2)
DOC = (Path(__file__).parent.parent / "docs" / "prevalence.md").read_text(encoding="utf-8")


class Design(NamedTuple):
    """One stratum of an invented population: its size, the true share of the category, the
    chance the model gives the category to a unit that has it and to one that does not, and how
    many gold units each sample draws from it."""

    population: int
    prevalence: float
    sensitivity: float
    false_positives: float
    gold: int


def three_strata(gold: int) -> list[Design]:
    """Three strata of unequal size: the model over-codes the first, is good on the second, and
    misses many in the third."""
    return [
        Design(4000, 0.10, 0.85, 0.20, gold),
        Design(1500, 0.35, 0.90, 0.05, gold),
        Design(500, 0.70, 0.60, 0.05, gold),
    ]


def fifteen_strata(lowest: float, highest: float) -> list[Design]:
    """Fifteen strata of 3,000 to 24,000 units (1.5% to 12% of the population), 20 gold units
    each; the category's share rises with the stratum's size."""
    rise = highest - lowest
    return [Design(3000 + 1500 * h, lowest + rise * h / 14, 0.80, 0.03, 20) for h in range(15)]


#: The design as the docs name it, the strata, the seed.
SIMULATIONS = {
    "a simple random sample of 5,000; the category at 25%": (
        [Design(5000, 0.25, 0.80, 0.15, 200)],
        20261213,
    ),
    "3 strata of 4,000, 1,500 and 500; the category at 10%, 35% and 70%": (
        three_strata(100),
        20261214,
    ),
    "the same 3 strata": (three_strata(40), 20261215),
    "15 strata of 3,000 to 24,000; the category at 1% to 5%": (
        fifteen_strata(0.01, 0.05),
        20261216,
    ),
}
ENOUGH = list(SIMULATIONS)[:2]
FEW = list(SIMULATIONS)[2:]
#: More designs, for the note on a large stratum: the strata, the seed. In the last, no stratum is
#: large enough for the note.
MORE_SIMULATIONS = {
    "3 x 20": (three_strata(20), 20261217),
    "3 x 200": (three_strata(200), 20261218),
    "15 x 20, 5% to 60%": (fifteen_strata(0.05, 0.60), 20261219),
    "15 equal strata x 20, 1% to 5%": (
        [design._replace(population=12000) for design in fifteen_strata(0.01, 0.05)],
        20261220,
    ),
}


class Coverage(NamedTuple):
    truth: float
    model_only: float
    ppi: float
    classical: float
    ppi_width: float
    classical_width: float
    effective: float
    gold: int
    #: How many gold units a sample holds with the category, on average over its strata.
    expected_with_code: float
    #: PPI intervals that missed the true share, with the share above them and below them.
    above: int
    below: int
    #: Samples with fewer than 10 gold units that have the category.
    few: int
    #: Samples with the note on a large stratum that has few gold units of one kind, and how many
    #: PPI intervals held the true share among them, and among the other samples.
    noted: int
    covered_noted: int
    covered_other: int
    #: Samples that would have the note if it came with one gold unit more.
    noted_one_higher: int


def would_have_the_note(designs: list[Design], sample: list[_Stratum], limit: int) -> bool:
    """The note's rule written out a second time, with any limit."""
    total = sum(design.population for design in designs)
    return len(designs) > 1 and any(
        min(sum(stratum.labels), design.gold - sum(stratum.labels)) < limit
        for design, stratum in zip(designs, sample, strict=True)
        if design.population / total >= LARGE_SHARE
    )


def draw(rng: random.Random, population: int, count: int) -> list[int]:
    """``count`` different units of ``population``, drawn at random with ``random()`` only."""
    chosen: dict[int, None] = {}
    while len(chosen) < count:
        chosen[int(rng.random() * population)] = None
    return list(chosen)


def simulate(designs: list[Design], seed: int) -> Coverage:
    rng = random.Random(seed)
    strata = []
    for design in designs:
        truth = [int(rng.random() < design.prevalence) for _ in range(design.population)]
        model = [
            int(rng.random() < (design.sensitivity if label else design.false_positives))
            for label in truth
        ]
        strata.append((truth, model))
    total = sum(design.population for design in designs)
    gold = sum(design.gold for design in designs)
    truth_share = sum(sum(truth) for truth, _ in strata) / total
    covered = {"ppi": 0, "classical": 0}
    above = below = few = noted = covered_noted = noted_one_higher = 0
    widths: dict[str, list[float]] = {"ppi": [], "classical": []}
    effective = []
    for _ in range(DRAWS):
        sample = []
        for design, (truth, model) in zip(designs, strata, strict=True):
            drawn = draw(rng, design.population, design.gold)
            sample.append(
                _Stratum(
                    population=design.population,
                    model_count=sum(model),
                    labels=tuple(float(truth[unit]) for unit in drawn),
                    model=tuple(model[unit] for unit in drawn),
                )
            )
        few += sum(sum(stratum.labels) for stratum in sample) < 10
        tuned = _tuned_weight(sample)
        weight = 0.0 if tuned is None else min(1.0, max(0.0, tuned))
        figures = {"ppi": _ppi(sample, weight), "classical": _ppi(sample, 0.0)}
        for name, (value, variance) in figures.items():
            half = Z * math.sqrt(variance)
            covered[name] += value - half <= truth_share <= value + half
            widths[name].append(2 * half)
        value, variance = figures["ppi"]
        noted_one_higher += would_have_the_note(designs, sample, FEW_IN_STRATUM + 1)
        assert would_have_the_note(designs, sample, FEW_IN_STRATUM) == any(_short_strata(sample))
        if any(_short_strata(sample)):
            noted += 1
            half = Z * math.sqrt(variance)
            covered_noted += value - half <= truth_share <= value + half
        above += truth_share > value + Z * math.sqrt(variance)
        below += truth_share < value - Z * math.sqrt(variance)
        if figures["ppi"][1] > 0:
            effective.append(gold * figures["classical"][1] / figures["ppi"][1])
    return Coverage(
        truth=truth_share,
        model_only=sum(sum(model) for _, model in strata) / total,
        ppi=covered["ppi"] / DRAWS,
        classical=covered["classical"] / DRAWS,
        ppi_width=fmean(widths["ppi"]),
        classical_width=fmean(widths["classical"]),
        effective=fmean(effective),
        gold=gold,
        expected_with_code=sum(
            design.gold * sum(truth) / design.population
            for design, (truth, _) in zip(designs, strata, strict=True)
        ),
        above=above,
        below=below,
        few=few,
        noted=noted,
        covered_noted=covered_noted,
        covered_other=covered["ppi"] - covered_noted,
        noted_one_higher=noted_one_higher,
    )


RESULTS = {name: simulate(designs, seed) for name, (designs, seed) in SIMULATIONS.items()}
#: Every design by the docs' short name for it, in their table on the note.
NOTED = dict(
    zip(("simple, 200", "3 x 100", "3 x 40", "15 x 20, 1% to 5%"), RESULTS.values(), strict=True)
) | {name: simulate(designs, seed) for name, (designs, seed) in MORE_SIMULATIONS.items()}


@pytest.mark.parametrize("name", list(SIMULATIONS))
def test_the_model_is_biased(name: str) -> None:
    result = RESULTS[name]
    assert abs(result.model_only - result.truth) > 0.02
    assert abs(result.model_only - result.truth) > 0.2 * result.truth


@pytest.mark.parametrize("name", ENOUGH)
def test_with_enough_gold_units_the_95_percent_intervals_cover_about_95_percent(name: str) -> None:
    result = RESULTS[name]
    assert abs(result.ppi - CONFIDENCE) <= TOLERANCE
    assert abs(result.classical - CONFIDENCE) <= TOLERANCE


@pytest.mark.parametrize("name", FEW)
def test_with_few_gold_units_that_have_the_category_the_intervals_run_narrow(name: str) -> None:
    result = RESULTS[name]
    assert result.ppi < CONFIDENCE - TOLERANCE
    assert result.classical < CONFIDENCE
    assert result.ppi > 0.85
    # Most misses fall short on the high side: the true share lies above the interval.
    assert result.above >= 3 * result.below


@pytest.mark.parametrize("name", list(SIMULATIONS))
def test_the_ppi_intervals_are_narrower_than_the_classical_ones(name: str) -> None:
    result = RESULTS[name]
    assert result.ppi_width < result.classical_width
    assert result.effective > result.gold


@pytest.mark.parametrize("name", ["3 x 20", "3 x 40", "15 x 20, 1% to 5%"])
def test_the_stratum_note_comes_with_most_samples_where_the_intervals_run_narrow(name: str) -> None:
    result = NOTED[name]
    assert result.ppi < CONFIDENCE - TOLERANCE
    assert result.noted > 0.6 * DRAWS


@pytest.mark.parametrize("name", ["simple, 200", "3 x 100", "3 x 200", "15 x 20, 5% to 60%"])
def test_the_stratum_note_is_rare_where_the_intervals_cover_about_95_percent(name: str) -> None:
    result = NOTED[name]
    assert abs(result.ppi - CONFIDENCE) <= TOLERANCE
    assert result.noted < 0.1 * DRAWS


def test_within_a_design_the_note_marks_the_samples_whose_intervals_run_narrow() -> None:
    # A sample of the 3 x 40 design without the note covers about as it should.
    for name in ("3 x 40", "3 x 100"):
        result = NOTED[name]
        with_note = result.covered_noted / result.noted
        without = result.covered_other / (DRAWS - result.noted)
        assert with_note < 0.9 and abs(without - CONFIDENCE) <= TOLERANCE


def test_the_docs_report_these_figures() -> None:
    for name, result in RESULTS.items():
        designs, _ = SIMULATIONS[name]
        row = (
            f"| {name} | {designs[0].gold} | {100 * result.ppi:.1f}% | "
            f"{100 * result.classical:.1f}% | {result.effective:,.0f} |"
        )
        assert row in DOC, row
    third, fourth = (RESULTS[name] for name in FEW)
    assert round(third.expected_with_code) == 47 and third.few == 0
    assert "The whole sample holds about 47, so the note" in DOC
    assert round(fourth.expected_with_code) == 9 and round(10 * fourth.few / DRAWS) == 6
    assert (
        "about 9 of the 300 gold units have it, and\n  the note appears for about 6 samples" in DOC
    )


def test_the_docs_report_when_the_stratum_note_comes() -> None:
    def share(covered: int, samples: int) -> str:
        return f"{100 * covered / samples:.1f}%" if samples else "none"

    equal = NOTED["15 equal strata x 20, 1% to 5%"]
    rows = []
    for name, result in NOTED.items():
        if result is equal:
            continue
        row = (
            f"| {name} | {share(round(result.ppi * DRAWS), DRAWS)} | {share(result.noted, DRAWS)} "
            f"| {share(result.covered_noted, result.noted)} | "
            f"{share(result.covered_other, DRAWS - result.noted)} |"
        )
        assert row in DOC, row
        rows.append(row)
    assert len(rows) == 7
    text = " ".join(DOC.split())
    assert (
        f"at least {LARGE_SHARE:.0%} of the population and fewer than {FEW_IN_STRATUM} of" in text
    )
    higher = [
        share(NOTED[name].noted_one_higher, DRAWS) for name in ("3 x 40", "15 x 20, 5% to 60%")
    ]
    assert f"the 3 x 40 design ({higher[0]}), but also with {higher[1]} of the samples" in text
    assert equal.noted == 0
    assert f"the intervals covered {share(round(equal.ppi * DRAWS), DRAWS)}." in text
