"""variable_prevalence and codebook_prevalence: the inputs they take, the counts and notes they
give, and the figures that are not defined."""

import math
import random
import re
from fractions import Fraction
from statistics import NormalDist

import pytest

from helpers import EXAMPLES, one_variable
from reliacode import (
    CodebookPrevalence,
    Codes,
    CodesError,
    VariablePrevalence,
    codebook_prevalence,
    load_codebook,
    parse_codebook,
    read_codes,
    variable_prevalence,
)
from reliacode.prevalence import COVERAGE_GUIDE, MODEL_ONLY_NOTE, PrevalenceEstimate
from reliacode.reliability import CodedValue

YES_NO = parse_codebook(one_variable(["yes", "no"]))


def rows(
    model: dict[str, str | None], gold: dict[str, dict[str, str | None]], variable: str = "v"
) -> list[dict[str, object]]:
    """Rows for read_codes: the model's code for each unit, and each gold coder's codes."""
    found = [
        {"unit": unit, "coder": "model", "variable": variable, "value": code}
        for unit, code in model.items()
    ]
    for coder, given in gold.items():
        found += [
            {"unit": unit, "coder": coder, "variable": variable, "value": code}
            for unit, code in given.items()
        ]
    return found


def yes_no(model: dict[str, str | None], gold: dict[str, dict[str, str | None]]) -> Codes:
    return read_codes(YES_NO, rows(model, gold))


def invented(seed: int, units: int = 300, gold: int = 60) -> tuple[Codes, dict[str, str]]:
    """A model's codes for every unit and one gold coder's on the first ``gold`` units, with
    three codes, and a stratum for each unit."""
    rng = random.Random(seed)
    codebook = parse_codebook(one_variable(["a", "b", "c"]))
    truth = [rng.choice("aab c") for _ in range(units)]
    truth = ["c" if code == " " else code for code in truth]
    model = {
        f"u{n}": code if rng.random() < 0.8 else rng.choice("abc") for n, code in enumerate(truth)
    }
    anna = {f"u{n}": truth[n] for n in range(gold)}
    strata = {f"u{n}": "only" for n in range(units)}
    return read_codes(codebook, rows(model, {"anna": anna})), strata


THREE = parse_codebook(one_variable(["a", "b", "c"]))


# The two-stratum case of tests/test_prevalence_core.py, through the API -------------------------

TWO_STRATA_MODEL = {
    **{"a1": "yes", "a2": "yes", "a3": "yes", "a4": "no", "a5": "no", "a6": "no"},
    **{"b1": "yes", "b2": "no", "b3": "no", "b4": "no"},
}
# Gold units a1 (y 1, f 1), a4 (y 0, f 0), a5 (y 1, f 0); b1 (y 0.5, f 1), b2 (y 0, f 0).
TWO_STRATA_GOLD = {
    "anna": {"a1": "yes", "a4": "no", "a5": "yes", "b1": "yes", "b2": "no"},
    "ben": {"a1": "yes", "a4": "no", "a5": "yes", "b1": "no", "b2": "no"},
}
TWO_STRATA = {unit: unit[0] for unit in TWO_STRATA_MODEL}


def test_two_strata_through_the_api_give_the_figures_worked_out_by_hand() -> None:
    codes = yes_no(TWO_STRATA_MODEL, TWO_STRATA_GOLD)
    result = variable_prevalence(YES_NO, codes, "v", gold=["anna", "ben"], strata=TWO_STRATA)
    yes = result.category("yes")
    z = NormalDist().inv_cdf(0.975)
    variance = Fraction(107, 2940)
    assert yes.model_weight == pytest.approx(10 / 21, abs=1e-12)
    assert yes.tuned_weight == pytest.approx(10 / 21, abs=1e-12)
    assert yes.ppi.value == pytest.approx(0.5, abs=1e-12)
    assert yes.ppi.standard_error == pytest.approx(math.sqrt(variance), abs=1e-12)
    assert yes.ppi.low == pytest.approx(0.5 - z * math.sqrt(variance), abs=1e-12)
    assert yes.classical.value == pytest.approx(0.5, abs=1e-12)
    assert yes.classical.standard_error == pytest.approx(math.sqrt(0.05), abs=1e-12)
    assert yes.effective_gold_units == pytest.approx(735 / 107, abs=1e-12)
    assert yes.model_only == pytest.approx(0.4, abs=1e-15)
    assert (yes.gold_with_code, yes.gold_without_code) == (2.5, 2.5)
    assert [(s.name, s.population_units, s.gold_units, s.share) for s in result.strata] == [
        ("a", 6, 3, 0.6),
        ("b", 4, 2, 0.4),
    ]
    assert (result.population_units, result.gold_units, result.split_units) == (10, 5, 1)
    assert (result.design, result.weighting) == ("stratified", "tuned")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_one_stratum_gives_the_simple_design_to_1e_12(seed: int) -> None:
    codes, strata = invented(seed)
    simple = variable_prevalence(THREE, codes, "v", gold="anna")
    one = variable_prevalence(THREE, codes, "v", gold="anna", strata=strata)
    assert (simple.design, one.design) == ("simple", "stratified")
    assert simple.strata == ()
    assert [(s.population_units, s.gold_units, s.share) for s in one.strata] == [(300, 60, 1.0)]
    for first, second in zip(simple.categories, one.categories, strict=True):
        for name in ("model_only", "model_weight", "tuned_weight", "effective_gold_units"):
            assert getattr(first, name) == pytest.approx(getattr(second, name), abs=1e-12)
        for figure in ("ppi", "classical"):
            for name in ("value", "standard_error", "low", "high"):
                assert getattr(getattr(first, figure), name) == pytest.approx(
                    getattr(getattr(second, figure), name), abs=1e-12
                )
        assert first.notes == second.notes


# Gold labels -----------------------------------------------------------------------------------


def test_one_gold_coder_gives_each_unit_a_label_of_0_or_1() -> None:
    model = {f"u{n}": "yes" if n % 2 else "no" for n in range(8)}
    anna = {"u0": "yes", "u1": "yes", "u2": "no", "u3": "yes"}
    result = variable_prevalence(YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna")
    yes = result.category("yes")
    assert (yes.gold_with_code, yes.gold_without_code) == (3, 1)
    assert yes.classical.value == pytest.approx(0.75)
    assert result.split_units == 0


def test_several_gold_coders_give_the_share_of_those_with_a_value() -> None:
    model = {f"g{n}": "yes" for n in range(1, 5)} | {"p1": "no", "p2": "no"}
    gold = {
        "anna": {"g1": "yes", "g2": "yes", "g3": "yes", "g4": "no"},
        "ben": {"g1": "yes", "g2": "no", "g3": "yes", "g4": None},
        "cara": {"g1": "yes", "g2": None, "g3": "no", "g4": None},
    }
    result = variable_prevalence(YES_NO, yes_no(model, gold), "v", gold=["cara", "anna", "ben"])
    yes = result.category("yes")
    # g1: 3 of 3; g2: 1 of the 2 with a value; g3: 2 of 3; g4: 0 of 1.
    assert yes.gold_with_code == pytest.approx(1 + 1 / 2 + 2 / 3 + 0)
    assert yes.classical.value == pytest.approx((1 + 1 / 2 + 2 / 3) / 4)
    assert result.gold == ("anna", "ben", "cara")
    assert result.split_units == 2
    assert any("different codes to 2 units" in note for note in result.notes)


def test_agreed_cells_only_leave_the_differing_units_out_with_a_note() -> None:
    model = {f"u{n}": "yes" if n < 3 else "no" for n in range(6)}
    agreed = {"u0": "yes", "u1": None, "u2": "yes", "u3": "no", "u4": None}
    result = variable_prevalence(YES_NO, yes_no(model, {"agreed": agreed}), "v", gold="agreed")
    assert (result.gold_units, result.gold_missing_units) == (3, 2)
    assert (
        "2 units the gold coders coded have no gold value for this variable and are left out of "
        "its gold sample. The intervals assume that such units are missing at random."
    ) in result.notes


def test_a_unit_the_gold_coders_coded_for_another_variable_only_is_missing_for_this_one() -> None:
    codebook = load_codebook(EXAMPLES / "incivility.yaml")
    model = rows({f"c{n}": "none" for n in range(4)}, {}, "incivility_form")
    model += rows({f"c{n}": "none" for n in range(4)}, {}, "severity")
    gold = rows({}, {"anna": {"c0": "none", "c1": "mild", "c2": "none"}}, "severity")
    gold += rows({}, {"anna": {"c0": "none", "c1": "aspersion", "c3": "none"}}, "incivility_form")
    result = variable_prevalence(
        codebook, read_codes(codebook, model + gold), "severity", gold="anna"
    )
    assert (result.gold_units, result.gold_missing_units) == (3, 1)


# Population and gold units -----------------------------------------------------------------------


def test_the_population_holds_the_gold_units_too() -> None:
    model = {"g1": "yes", "g2": "no", "g3": "yes", "p1": "no", "p2": "no"}
    anna = {"g1": "yes", "g2": "no", "g3": "no"}
    result = variable_prevalence(YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna")
    assert (result.population_units, result.gold_units) == (5, 3)
    assert result.category("yes").model_only == pytest.approx(2 / 5)


def test_units_without_a_model_code_are_counted_and_left_out() -> None:
    model = {f"u{n}": "yes" if n % 3 == 0 else "no" for n in range(30)}
    anna = {f"u{n}": "yes" if n % 4 == 0 else "no" for n in range(12)}
    plain = variable_prevalence(YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna")
    # The model left u30 to u32 uncoded (u30 a gold unit), and has no row at all for u33, a
    # gold unit.
    more_model = model | {"u30": None, "u31": None, "u32": None}
    more_gold = anna | {"u30": "yes", "u33": "no"}
    result = variable_prevalence(YES_NO, yes_no(more_model, {"anna": more_gold}), "v", gold="anna")
    assert (result.population_units, result.uncoded_units) == (30, 4)
    assert (result.gold_units, result.gold_uncoded_units, result.gold_missing_units) == (12, 2, 0)
    assert result.categories == plain.categories
    assert (
        "4 units have no model code for this variable and are left out: the estimates are for "
        "the 30 units the model coded."
    ) in result.notes
    assert (
        "2 gold units have no model code for this variable and are left out of its gold sample. "
        "The intervals assume that such units are missing at random."
    ) in result.notes


def test_the_model_only_note_comes_with_every_variable_the_model_coded() -> None:
    codes, _ = invented(4)
    result = variable_prevalence(THREE, codes, "v", gold="anna")
    assert result.notes[0] == MODEL_ONLY_NOTE
    assert "carries the model's errors" in MODEL_ONLY_NOTE


# Strata ------------------------------------------------------------------------------------------


def test_every_unit_needs_a_stratum_and_the_error_names_the_first_ones() -> None:
    codes, strata = invented(5)
    for n in (17, 3, 250, 40, 41, 42, 7):
        del strata[f"u{n}"]
    with pytest.raises(ValueError) as error:
        variable_prevalence(THREE, codes, "v", gold="anna", strata=strata)
    assert str(error.value) == (
        '7 units have no stratum: "u17", "u250", "u3", "u40", "u41" and 2 more. In a stratified '
        "design every unit with a model code or a gold value needs one: add them to strata."
    )
    del strata["u0"]
    strata.update({f"u{n}": "only" for n in (17, 3, 250, 40, 41, 42, 7)})
    with pytest.raises(ValueError, match=r'^1 unit has no stratum: "u0"\. .* add it to strata\.$'):
        codebook_prevalence(THREE, codes, gold="anna", strata=strata)


def test_units_and_strata_may_be_whole_numbers() -> None:
    model = {str(n): "yes" if n % 2 else "no" for n in range(8)}
    anna = {"0": "no", "1": "yes", "4": "no", "5": "no"}
    codes = yes_no(model, {"anna": anna})
    by_number = variable_prevalence(
        YES_NO, codes, "v", gold="anna", strata={n: n // 4 for n in range(8)}
    )
    by_text = variable_prevalence(
        YES_NO, codes, "v", gold="anna", strata={str(n): str(n // 4) for n in range(8)}
    )
    assert by_number == by_text
    assert [s.name for s in by_number.strata] == ["0", "1"]


def test_a_stratum_with_fewer_than_two_gold_units_leaves_the_estimates_undefined() -> None:
    model = {f"a{n}": "yes" if n % 2 else "no" for n in range(6)}
    model |= {f"b{n}": "no" for n in range(4)}
    anna = {"a0": "no", "a1": "yes", "a2": "yes", "b0": "no"}
    strata = {unit: unit[0] for unit in model}
    result = variable_prevalence(
        YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna", strata=strata
    )
    reason = (
        "No estimate: each stratum needs at least two gold units for this variable to estimate "
        'its variance, and the stratum "b" has 1. Code more of its units, or merge it with a '
        "neighboring stratum."
    )
    for category in result.categories:
        assert category.ppi == PrevalenceEstimate(value=None, reason=reason)
        assert category.classical == category.ppi
        assert category.model_weight is None and category.effective_gold_units is None
    assert result.category("yes").model_only == pytest.approx(3 / 10)


def test_several_strata_short_of_gold_units_are_all_named() -> None:
    model = {f"{s}{n}": "yes" if n % 2 else "no" for s in "abcdefgh" for n in range(4)}
    anna = {"a0": "no", "a1": "yes", "b0": "no", "c1": "yes"}
    strata = {unit: unit[0] for unit in model}
    result = variable_prevalence(
        YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna", strata=strata
    )
    assert result.category("yes").ppi.reason == (
        "No estimate: each stratum needs at least two gold units for this variable to estimate "
        'its variance, and the strata "b" (1), "c" (1), "d" (0), "e" (0), "f" (0) and 2 more '
        "have fewer. Code more of their units, or merge them with neighboring strata."
    )


def test_missing_gold_values_are_assumed_missing_at_random_within_their_stratum() -> None:
    model = {f"{s}{n}": "yes" if n % 2 else "no" for s in "ab" for n in range(5)}
    anna = {"a0": "no", "a1": "yes", "a2": None, "b0": "no", "b1": "no"}
    strata = {unit: unit[0] for unit in model}
    result = variable_prevalence(
        YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna", strata=strata
    )
    assert result.notes[-1].endswith("missing at random within their stratum.")


# Figures that are not defined, and the notes ------------------------------------------------


def test_with_no_model_codes_and_no_gold_units_there_is_no_estimate() -> None:
    codebook = load_codebook(EXAMPLES / "incivility.yaml")
    model = rows({"c1": "none", "c2": "mild"}, {}, "severity")
    gold = rows({}, {"anna": {"c1": "none"}}, "incivility_form")
    codes = read_codes(codebook, model + gold)
    result = codebook_prevalence(codebook, codes, gold="anna")
    form = result.variable("incivility_form")
    assert (
        form.category("none").ppi.reason
        == "No estimate: the model coded no unit for this variable."
    )
    assert form.category("none").model_only is None
    assert form.notes == (
        "2 units have no model code for this variable and are left out.",
        "1 gold unit has no model code for this variable and is left out of its gold sample. The "
        "intervals assume that such units are missing at random.",
    )
    severity = result.variable("severity")
    assert severity.category("mild").ppi.reason == (
        "No estimate: no gold unit has both a gold value and a model code for this variable."
    )
    assert severity.category("mild").model_only == 0.5


def test_one_gold_unit_is_not_enough_for_a_variance() -> None:
    result = variable_prevalence(
        YES_NO, yes_no({"u1": "yes", "u2": "no"}, {"anna": {"u1": "yes"}}), "v", gold="anna"
    )
    assert result.category("no").classical.reason == (
        "No estimate: only 1 gold unit has both a gold value and a model code for this variable, "
        "and at least two are needed to estimate a variance."
    )


def test_when_the_model_never_gives_a_code_there_is_no_tuned_weight() -> None:
    codes = read_codes(
        THREE,
        rows(
            {f"u{n}": "a" if n % 2 else "b" for n in range(20)},
            {"anna": {f"u{n}": "abc"[n % 3] for n in range(15)}},
        ),
    )
    result = variable_prevalence(THREE, codes, "v", gold="anna")
    c = result.category("c")
    assert c.model_weight is None and c.tuned_weight is None
    assert c.notes[0] == (
        'No tuned weight: the model gave "c" to every unit or to none, so its codes say nothing '
        "about which units have it. The PPI figure is the classical one."
    )
    assert c.ppi == c.classical
    assert c.effective_gold_units == pytest.approx(15)
    assert result.category("a").model_weight is not None
    strata = {f"u{n}": "xy"[n % 2] for n in range(20)}
    stratified = variable_prevalence(THREE, codes, "v", gold="anna", strata=strata)
    # Within each stratum, the model gives "a" to every unit or to none.
    assert "to none within each stratum" in stratified.category("a").notes[0]


def test_a_model_against_the_labels_gets_a_weight_of_0() -> None:
    model = {f"u{n}": "yes" if n % 2 else "no" for n in range(40)}
    anna = {f"u{n}": "no" if n % 2 else "yes" for n in range(20)}
    anna |= {"u0": "no", "u1": "yes"}
    yes = variable_prevalence(YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna").category(
        "yes"
    )
    assert yes.tuned_weight < 0 and yes.model_weight == 0.0
    assert yes.notes[0] == (
        f"The tuned weight was {yes.tuned_weight:.3g}, below 0, so it is set to 0: the model's "
        'codes for "yes" do not help here, and the PPI figure is the classical one.'
    )
    assert yes.ppi == yes.classical


def test_a_tuned_weight_above_1_is_set_to_1() -> None:
    # The model gives "yes" to 10 of 1,000 units, and to 5 of the 10 gold units, which agree.
    model = {f"u{n}": "yes" if n < 10 and n % 2 == 0 else "no" for n in range(1000)}
    model |= {"u991": "yes", "u993": "yes", "u995": "yes", "u997": "yes", "u999": "yes"}
    anna = {f"u{n}": model[f"u{n}"] for n in range(10)}
    yes = variable_prevalence(YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna").category(
        "yes"
    )
    assert yes.tuned_weight > 1 and yes.model_weight == 1.0
    assert (
        f"The tuned weight was {yes.tuned_weight:.3g}, above 1, so it is set to 1 (plain PPI)."
        in yes.notes
    )


def test_an_estimate_below_0_is_kept_and_its_interval_clipped() -> None:
    # No gold unit has "yes", but the model gave it to half of them and to a tenth of the
    # population, so plain PPI's correction goes below 0.
    model = {f"u{n}": "yes" if n < 6 or n in (12, 13, 14, 15) else "no" for n in range(100)}
    anna = {f"u{n}": "no" for n in range(12)}
    yes = variable_prevalence(
        YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna", model_weight=1
    ).category("yes")
    assert yes.ppi.value == pytest.approx(0.1 - 0.5)
    assert (yes.ppi.low, yes.ppi.high) == (0.0, 0.0)
    assert (
        f"The PPI estimate, {yes.ppi.value:.3g}, is below 0. It is reported as computed, not set "
        "to 0."
    ) in yes.notes
    assert any(note.startswith("The PPI interval ran from") for note in yes.notes)
    # Every gold label is 0, so the classical interval has no width.
    assert yes.classical == PrevalenceEstimate(value=0.0, standard_error=0.0, low=0.0, high=0.0)
    assert (
        "The classical interval has no width: its variance is 0, so it understates the uncertainty."
    ) in yes.notes


def test_with_no_variance_at_all_there_is_no_effective_number_of_gold_units() -> None:
    model = {f"u{n}": "no" for n in range(10)}
    anna = {f"u{n}": "no" for n in range(5)}
    no = variable_prevalence(YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna").category("no")
    assert no.effective_gold_units is None
    assert no.notes[-1] == "No effective number of gold units: the PPI variance is 0."


def test_few_gold_units_with_or_without_a_code_get_a_note() -> None:
    model = {f"u{n}": "yes" if n % 3 == 0 else "no" for n in range(200)}
    anna = {f"u{n}": "yes" if n < 9 else "no" for n in range(40)}
    anna |= {"u39": "no"}
    result = variable_prevalence(YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna")
    assert (
        'Only 9 of the 40 gold units have "yes" (fewer than 10), so the normal interval may be '
        "poor."
    ) in result.category("yes").notes
    assert (
        'Only 9 of the 40 gold units lack "no" (fewer than 10), so the normal interval may be poor.'
    ) in result.category("no").notes
    many = variable_prevalence(
        YES_NO,
        yes_no(model, {"anna": anna | {"u20": "yes"}}),
        "v",
        gold="anna",
    )
    assert not any("may be poor" in note for note in many.category("yes").notes)


def test_a_split_counts_as_half_toward_the_few_units_note() -> None:
    model = {f"u{n}": "yes" if n % 2 else "no" for n in range(60)}
    anna = {f"u{n}": "yes" if n < 10 else "no" for n in range(30)}
    ben = anna | {"u0": "no"}
    yes = variable_prevalence(
        YES_NO, yes_no(model, {"anna": anna, "ben": ben}), "v", gold=["anna", "ben"]
    ).category("yes")
    assert yes.gold_with_code == 9.5
    assert (
        'Only 9.5 of the 30 gold units have "yes" (fewer than 10), so the normal interval may be '
        "poor."
    ) in yes.notes


# The note on a large stratum with few gold units of one kind ----------------------------------


def three_by_40(
    with_yes: tuple[int, int, int], sizes: tuple[int, int, int] = (400, 150, 50)
) -> tuple[dict[str, str | None], dict[str, str | None], dict[str, str]]:
    """The model's codes, anna's codes and the strata of an invented stratified sample: 40 gold
    units from each of "forum", "news" and "blog", ``with_yes`` of them "yes"."""
    model: dict[str, str | None] = {}
    anna: dict[str, str | None] = {}
    strata = {}
    for name, size, count in zip(("forum", "news", "blog"), sizes, with_yes, strict=True):
        for n in range(size):
            unit = f"{name}{n}"
            strata[unit] = name
            model[unit] = "yes" if n % 3 == 0 else "no"
            if n < 40:
                anna[unit] = "yes" if n < count else "no"
    return model, anna, strata


def stratum_notes(result: VariablePrevalence, code: str) -> list[str]:
    return [note for note in result.category(code).notes if "nominal" in note]


def test_a_large_stratum_with_few_gold_units_that_have_the_code_gets_a_note() -> None:
    model, anna, strata = three_by_40((4, 14, 28))
    codes = yes_no(model, {"anna": anna})
    result = variable_prevalence(YES_NO, codes, "v", gold="anna", strata=strata)
    # 46 of the 120 gold units have "yes", so the note on the whole sample stays away.
    assert result.category("yes").gold_with_code == 46
    assert not any("may be poor" in note for note in result.category("yes").notes)
    assert stratum_notes(result, "yes") == [
        'The stratum "forum" holds 67% of the population, but only 4 of its 40 gold units have '
        '"yes" (fewer than 5), so the interval may cover less than its nominal 95%. See "How well '
        f'the interval covers" at {COVERAGE_GUIDE}.'
    ]
    # The same four units are the ones that lack "no", the code near 100%.
    assert stratum_notes(result, "no") == [
        'The stratum "forum" holds 67% of the population, but only 4 of its 40 gold units lack '
        '"no" (fewer than 5), so the interval may cover less than its nominal 95%. See "How well '
        f'the interval covers" at {COVERAGE_GUIDE}.'
    ]
    wider = variable_prevalence(YES_NO, codes, "v", gold="anna", strata=strata, confidence=0.975)
    assert "less than its nominal 97.5%." in stratum_notes(wider, "yes")[0]


def test_a_balanced_stratified_sample_gets_no_such_note() -> None:
    for with_yes in ((14, 14, 20), (5, 14, 28), (35, 14, 28)):
        model, anna, strata = three_by_40(with_yes)
        result = variable_prevalence(
            YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna", strata=strata
        )
        assert stratum_notes(result, "yes") == stratum_notes(result, "no") == []


def test_a_split_label_counts_as_a_fraction_toward_the_stratum_note() -> None:
    model, anna, strata = three_by_40((5, 14, 28))
    agreeing = yes_no(model, {"anna": anna, "ben": anna})
    result = variable_prevalence(YES_NO, agreeing, "v", gold=["anna", "ben"], strata=strata)
    assert stratum_notes(result, "yes") == []
    ben = anna | {"forum0": "no"}
    split = yes_no(model, {"anna": anna, "ben": ben})
    result = variable_prevalence(YES_NO, split, "v", gold=["anna", "ben"], strata=strata)
    (note,) = stratum_notes(result, "yes")
    assert 'only 4.5 of its 40 gold units have "yes" (fewer than 5)' in note


def test_only_a_stratum_with_a_tenth_of_the_population_or_more_gets_the_note() -> None:
    # "blog" has 2 gold units with "yes": a share of exactly 10%, then one just below it.
    for sizes, noted in (((400, 140, 60), True), ((400, 141, 60), False)):
        model, anna, strata = three_by_40((14, 14, 2), sizes)
        result = variable_prevalence(
            YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna", strata=strata
        )
        assert bool(stratum_notes(result, "yes")) is noted
        assert result.strata[0].name == "blog" and (result.strata[0].share >= 0.10) is noted


def test_several_such_strata_are_named_in_one_note_the_largest_first() -> None:
    model, anna, strata = three_by_40((3, 0, 1), (300, 200, 100))
    result = variable_prevalence(
        YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna", strata=strata
    )
    assert stratum_notes(result, "yes") == [
        'The strata "forum" (50% of the population; 3 of 40 gold units), "news" (33% of the '
        'population; 0 of 40 gold units) and "blog" (17% of the population; 1 of 40 gold units) '
        'each hold a large share of the population, but few of their gold units have "yes" (fewer '
        'than 5 in each), so the interval may cover less than its nominal 95%. See "How well the '
        f'interval covers" at {COVERAGE_GUIDE}.'
    ]


def test_a_simple_design_never_gets_the_stratum_note() -> None:
    model, anna, strata = three_by_40((1, 0, 1))
    codes = yes_no(model, {"anna": anna})
    simple = variable_prevalence(YES_NO, codes, "v", gold="anna")
    assert simple.category("yes").gold_with_code == 2
    assert stratum_notes(simple, "yes") == stratum_notes(simple, "no") == []
    # One stratum is the simple design, and the note on the whole sample says it all.
    one = variable_prevalence(YES_NO, codes, "v", gold="anna", strata=dict.fromkeys(strata, "all"))
    assert one.category("yes").notes == simple.category("yes").notes
    assert any("may be poor" in note for note in one.category("yes").notes)


# A weight given, and the confidence -------------------------------------------------------------


def test_a_weight_given_is_used_as_it_is() -> None:
    codes, _ = invented(6)
    tuned = variable_prevalence(THREE, codes, "v", gold="anna")
    zero = variable_prevalence(THREE, codes, "v", gold="anna", model_weight=0)
    plain = variable_prevalence(THREE, codes, "v", gold="anna", model_weight=1.0)
    assert (tuned.weighting, zero.weighting) == ("tuned", "fixed")
    for code in ("a", "b", "c"):
        assert zero.category(code).ppi == zero.category(code).classical
        assert zero.category(code).model_weight == 0.0
        assert plain.category(code).tuned_weight is None
        assert plain.category(code).classical == tuned.category(code).classical
        assert plain.category(code).effective_gold_units < tuned.category(code).effective_gold_units


def test_the_interval_is_the_normal_one_for_the_confidence_level() -> None:
    codes, _ = invented(7)
    for confidence in (0.8, 0.95, 0.99):
        result = variable_prevalence(THREE, codes, "v", gold="anna", confidence=confidence)
        z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
        a = result.category("a").ppi
        assert a.high - a.low == pytest.approx(2 * z * a.standard_error, abs=1e-12)
        assert result.confidence == confidence


# The codebook result -----------------------------------------------------------------------------


def test_codebook_prevalence_gives_each_variable_what_variable_prevalence_gives() -> None:
    codebook = load_codebook(EXAMPLES / "incivility.yaml")
    rng = random.Random(8)
    forms = codebook.variable("incivility_form").codes
    levels = codebook.variable("severity").codes
    found = []
    for variable, choices in (("incivility_form", forms), ("severity", levels)):
        model = {f"c{n}": rng.choice(choices) for n in range(120)}
        gold = {f"c{n}": rng.choice(choices) for n in range(40)}
        found += rows(model, {"anna": gold}, variable)
    codes = read_codes(codebook, found)
    strata = {f"c{n}": "early" if n < 60 else "late" for n in range(120)}
    result = codebook_prevalence(codebook, codes, gold="anna", strata=strata)
    assert isinstance(result, CodebookPrevalence)
    assert [v.variable for v in result.variables] == ["incivility_form", "severity"]
    for name in ("incivility_form", "severity"):
        alone = variable_prevalence(codebook, codes, name, gold="anna", strata=strata)
        assert result.variable(name) == alone
    assert result.variable("severity").type == "ordinal"
    assert [c.code for c in result.variable("severity").categories] == list(levels)
    table = result.table()
    assert len(table) == len(forms) + len(levels)
    assert list(table[0]) == [
        "variable",
        "code",
        "ppi",
        "ppi_low",
        "ppi_high",
        "classical",
        "classical_low",
        "classical_high",
        "model_only",
        "model_weight",
        "effective_gold_units",
        "gold_units",
        "population_units",
    ]
    assert table[0]["ppi"] == result.variables[0].categories[0].ppi.value
    only = codebook_prevalence(codebook, codes, gold="anna", variables="severity")
    assert [v.variable for v in only.variables] == ["severity"]
    assert (only.design, only.weighting, only.model, only.gold) == (
        "simple",
        "tuned",
        "model",
        ("anna",),
    )
    assert only.codebook_hash == codebook.content_hash()


def test_asking_for_a_variable_or_code_that_is_not_there_is_explained() -> None:
    codes, _ = invented(9)
    result = codebook_prevalence(THREE, codes, gold="anna")
    with pytest.raises(
        KeyError, match=re.escape('There is no result for "w". The variables are: v.')
    ):
        result.variable("w")
    with pytest.raises(KeyError, match=re.escape('v has no category "d". Its codes are: a, b, c.')):
        result.variable("v").category("d")
    with pytest.raises(KeyError):
        variable_prevalence(THREE, codes, "w", gold="anna")
    with pytest.raises(
        ValueError,
        match=re.escape(
            "variables is empty. Name at least one, or leave it out to estimate them all."
        ),
    ):
        codebook_prevalence(THREE, codes, gold="anna", variables=[])
    with pytest.raises(ValueError, match='The variable "v" is named more than once'):
        codebook_prevalence(THREE, codes, gold="anna", variables=["v", "v"])


def test_a_value_that_is_not_one_of_the_codes_is_refused() -> None:
    codes = Codes(
        values=(
            CodedValue(unit="u1", coder="model", variable="v", value="maybe"),
            CodedValue(unit="u1", coder="anna", variable="v", value="yes"),
        )
    )
    with pytest.raises(
        CodesError, match=re.escape('"maybe" is not one of the codes of v: yes, no.')
    ):
        variable_prevalence(YES_NO, codes, "v", gold="anna")


def test_the_result_records_what_the_methods_section_needs() -> None:
    codes, _ = invented(10)
    result = variable_prevalence(THREE, codes, "v", gold="anna")
    assert isinstance(result, VariablePrevalence)
    assert result.method == "prediction-powered inference (PPI++)"
    assert result.interval == "normal (central limit theorem)"
    assert result.codebook_hash == THREE.content_hash()
    assert result.reliacode_version
    assert len(result.table()) == 3


# The gold rule -----------------------------------------------------------------------------------


def test_the_gold_rule_is_kept_as_it_was_given_and_changes_no_figure() -> None:
    codes, strata = invented(13)
    rule = "agreed cells only; “unclear” left out"
    without = variable_prevalence(THREE, codes, "v", gold="anna", strata=strata)
    result = variable_prevalence(THREE, codes, "v", gold="anna", strata=strata, gold_rule=rule)
    assert without.gold_rule is None
    assert result.gold_rule == rule
    assert result.model_copy(update={"gold_rule": None}) == without
    assert result.table() == without.table()
    both = codebook_prevalence(THREE, codes, gold="anna", strata=strata, gold_rule=rule)
    assert both.variables == (result,)


def test_the_gold_rule_survives_saving_and_loading() -> None:
    codes, _ = invented(14)
    rule = "agreed cells only"
    result = variable_prevalence(THREE, codes, "v", gold="anna", gold_rule=rule)
    assert VariablePrevalence.model_validate_json(result.model_dump_json()) == result
    assert VariablePrevalence.model_validate(result.model_dump()).gold_rule == rule
    whole = codebook_prevalence(THREE, codes, gold="anna", gold_rule=rule)
    loaded = CodebookPrevalence.model_validate_json(whole.model_dump_json())
    assert loaded == whole and loaded.variable("v").gold_rule == rule
    # A result saved before the field existed still loads.
    saved = result.model_dump()
    del saved["gold_rule"]
    assert VariablePrevalence.model_validate(saved).gold_rule is None


# Arguments that are not as described ------------------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        (
            {"gold": "zoe"},
            ValueError,
            'There are no codes from the gold coder "zoe". The coders are: anna, model.',
        ),
        (
            {"gold": "anna", "model": "gpt"},
            ValueError,
            'There are no codes from the coder "gpt", the model.',
        ),
        ({"gold": "anna", "model": ""}, TypeError, "model should be the name of the model's coder"),
        (
            {"gold": ["anna", "model"]},
            ValueError,
            'The model\'s coder "model" is also named as a gold coder.',
        ),
        ({"gold": []}, ValueError, "gold is empty."),
        ({"gold": ["anna", "anna"]}, ValueError, 'The gold coder "anna" is named more than once'),
        ({"gold": 3}, TypeError, "gold should be the gold coder"),
        (
            {"gold": [3]},
            TypeError,
            "The gold coders' names should be text, but one is the number 3.",
        ),
        ({"gold": "anna", "confidence": 95}, ValueError, "For a 95% interval, write 0.95."),
        (
            {"gold": "anna", "model_weight": 1.5},
            ValueError,
            "model_weight should be a number from 0 to 1",
        ),
        ({"gold": "anna", "model_weight": -0.1}, ValueError, "model_weight should be a number"),
        ({"gold": "anna", "model_weight": True}, ValueError, "model_weight should be a number"),
        ({"gold": "anna", "model_weight": "0.5"}, ValueError, "model_weight should be a number"),
        ({"gold": "anna", "model_weight": float("nan")}, ValueError, "model_weight should be"),
        ({"gold": "anna", "strata": ["a"]}, TypeError, "strata should be a mapping from each unit"),
        (
            {"gold": "anna", "strata": {1.5: "a"}},
            TypeError,
            "The units in strata should be text or whole numbers",
        ),
        (
            {"gold": "anna", "strata": {"u1": None}},
            TypeError,
            'The stratum of unit "u1" should be text',
        ),
        (
            {"gold": "anna", "strata": {7: "a", "7": "b"}},
            ValueError,
            'The unit "7" is given two strata, "a" and "b".',
        ),
        ({"gold": "anna", "strata": {}}, ValueError, "strata is empty."),
        ({"gold": "anna", "gold_rule": ""}, ValueError, "gold_rule is empty."),
        ({"gold": "anna", "gold_rule": " \t"}, ValueError, "gold_rule is empty."),
        ({"gold": "anna", "gold_rule": "agreed\ncells"}, ValueError, "gold_rule has a line break."),
        ({"gold": "anna", "gold_rule": "agreed cells\n"}, ValueError, "Write it on one line."),
        ({"gold": "anna", "gold_rule": "agreed\r\ncells"}, ValueError, "Write it on one line."),
        (
            {"gold": "anna", "gold_rule": ["agreed"]},
            TypeError,
            "gold_rule should be text that says how the gold values were settled",
        ),
    ],
)
def test_arguments_that_are_not_as_described_are_explained(
    arguments: dict[str, object], error: type[Exception], message: str
) -> None:
    codes, _ = invented(11, units=20, gold=5)
    with pytest.raises(error) as raised:
        variable_prevalence(THREE, codes, "v", **arguments)
    assert message in str(raised.value)
    with pytest.raises(error):
        codebook_prevalence(THREE, codes, **arguments)


def test_the_codebook_and_codes_must_be_the_right_kinds() -> None:
    codes, _ = invented(12, units=10, gold=4)
    with pytest.raises(TypeError, match="codebook should be a codebook"):
        variable_prevalence("codebook.yaml", codes, "v", gold="anna")
    with pytest.raises(TypeError, match="codes should be the codes to compare"):
        codebook_prevalence(THREE, [], gold="anna")


def test_a_coder_who_is_neither_the_model_nor_gold_changes_nothing() -> None:
    model = {f"u{n}": "yes" if n % 3 == 0 else "no" for n in range(30)}
    anna = {f"u{n}": "yes" if n % 4 == 0 else "no" for n in range(12)}
    ben = {f"u{n}": "yes" for n in range(40)}
    plain = variable_prevalence(YES_NO, yes_no(model, {"anna": anna}), "v", gold="anna")
    other = variable_prevalence(YES_NO, yes_no(model, {"anna": anna, "ben": ben}), "v", gold="anna")
    assert other == plain
