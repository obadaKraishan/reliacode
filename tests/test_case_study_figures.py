"""The figures of the case study on economic news: those of the paper come out again, and the
committed ones follow from the committed codes."""

import math
import random

import pytest

from economic_news_case import figures


@pytest.fixture(scope="module")
def sets() -> dict[str, dict[str, dict[str, str]]]:
    return figures.human_codes()


def test_the_figures_of_the_paper_come_out_again(sets) -> None:
    """Percent agreement and alpha in Table 2 of van Atteveldt, van der Velden and Boukes (2021)."""
    found = figures.published(sets)
    assert {
        name: (round(row["agreement"], 2), round(row["alpha"], 2)) for name, row in found.items()
    } == figures.PAPER
    assert [row["headlines"] for row in found.values()] == [284, 284, 284, 280, 107]


def test_the_reliability_sample_comes_close_to_the_published_alpha(sets) -> None:
    """The paper reports .80 on 148 headlines. The public file has 154 with two coders or more."""
    found = figures.reliability_sample(sets)
    assert (found["headlines"], found["codes"]) == (154, 760)
    assert round(found["alpha"], 3) == 0.795
    assert found["low"] < figures.PAPER_RELIABILITY[0] < found["high"]


def test_a_vote_without_a_winner_is_neutral() -> None:
    coders = [{"1": "negative", "2": "positive"}, {"1": "neutral", "2": "positive"}]
    coders.append({"1": "positive", "2": "negative"})
    assert figures.vote(coders, 2) == {"1": "neutral", "2": "positive"}


def test_a_perfect_model_makes_the_300_count_as_all_headlines(sets) -> None:
    """PPI++ takes the 6,038 headlines for a sample too, so the interval does not shrink to
    nothing. It is as wide as one from all the codes together, 6,038 and 300."""
    archive = sets["archive"]["student"]
    found = figures.intervals(archive, archive, range(1, 11))
    for tone in figures.TONES:
        narrower = found[tone]["ppi_width"] / found[tone]["alone_width"]
        assert narrower == pytest.approx(math.sqrt(300 / 6338), rel=0.03)
        assert found[tone]["ppi_holds"] == 10


def test_a_model_that_guesses_is_no_better_than_the_300_alone(sets) -> None:
    archive, draw = sets["archive"]["student"], random.Random(7)
    guessed = {unit: draw.choice(figures.TONES) for unit in archive}
    found = figures.intervals(guessed, archive, range(1, 11))
    for tone in figures.TONES:
        assert found[tone]["ppi_width"] == pytest.approx(found[tone]["alone_width"], rel=0.02)


def test_a_changed_figure_is_named() -> None:
    old = {"a": {"b": 0.25, "c": 3}, "d": "x"}
    assert figures.differences({"a": {"b": 0.2500005, "c": 3}, "d": "x"}, old) == []
    assert figures.differences({"a": {"b": 0.26, "c": 3}, "d": "x"}, old) == [
        "a / b: 0.26, but 0.25 in results/"
    ]
