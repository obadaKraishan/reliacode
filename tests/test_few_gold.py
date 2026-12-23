"""``few_gold``: the record of the two notes on few gold units, which a methods text reads.

A check in ``conftest.py`` compares the field with the notes for every category that any test
estimates, so every design of the other tests is covered. Here each value is shown once."""

import pytest

from helpers import few_gold_in_notes, one_variable
from reliacode import VariablePrevalence, parse_codebook, prevalence, read_codes
from reliacode import variable_prevalence as estimate
from reliacode.prevalence import CategoryPrevalence

YES_NO = parse_codebook(one_variable(["yes", "no"]))
SIZES = {"forum": 400, "news": 150, "blog": 50}


def forty_each(
    with_yes: dict[str, int], *, strata: bool = True, gold_each: int = 40
) -> VariablePrevalence:
    """An invented sample: ``gold_each`` gold units from each site, ``with_yes`` of them "yes"."""
    rows = []
    sites = {}
    for site, size in SIZES.items():
        for n in range(size):
            unit = f"{site}{n}"
            sites[unit] = site
            rows.append({"unit": unit, "coder": "model", "value": "yes" if n % 3 == 0 else "no"})
            if n < gold_each:
                value = "yes" if n < with_yes[site] else "no"
                rows.append({"unit": unit, "coder": "anna", "value": value})
    codes = read_codes(YES_NO, [{"variable": "v", **row} for row in rows])
    return estimate(YES_NO, codes, "v", gold="anna", strata=sites if strata else None)


@pytest.mark.parametrize(
    ("with_yes", "strata", "expected"),
    [
        # 48 of the 120 gold units have "yes", and 14 of the 40 in the largest stratum.
        ({"forum": 14, "news": 14, "blog": 20}, True, ()),
        # 9 of them have it, in a simple design, which has no strata to look at.
        ({"forum": 5, "news": 4, "blog": 0}, False, ("sample",)),
        # 46 have it in all, but only 4 in the largest stratum.
        ({"forum": 4, "news": 14, "blog": 28}, True, ("stratum",)),
        # 6 have it in all, and only 4 in the largest stratum.
        ({"forum": 4, "news": 1, "blog": 1}, True, ("sample", "stratum")),
    ],
)
def test_few_gold_says_where_there_are_few(
    with_yes: dict[str, int], strata: bool, expected: tuple[str, ...]
) -> None:
    result = forty_each(with_yes, strata=strata)
    for category in result.categories:  # those with "yes" are the ones that lack "no"
        assert category.few_gold == expected
        assert few_gold_in_notes(category.notes) == expected


def test_an_undefined_estimate_has_no_interval_to_fall_short() -> None:
    result = forty_each({"forum": 1, "news": 0, "blog": 0}, gold_each=1)
    category = result.category("yes")
    assert category.ppi.value is None
    assert (category.notes, category.few_gold) == ((), ())


def test_a_result_saved_before_the_field_was_added_does_not_claim_there_are_none() -> None:
    category = forty_each({"forum": 4, "news": 1, "blog": 1}).category("yes")
    saved = category.model_dump(exclude={"few_gold"})
    assert CategoryPrevalence.model_validate(saved).few_gold is None
    again = CategoryPrevalence.model_validate_json(category.model_dump_json())
    assert again == category


def test_the_check_on_every_category_is_in_place() -> None:
    """The check of ``conftest.py`` wraps the function that makes each category."""
    assert prevalence._category.__module__ == "conftest"
