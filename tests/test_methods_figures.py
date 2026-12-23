"""Every figure and every name in the methods text comes from a record.

Each case below changes one thing in the records of the invented study. The text must then change
in the places named, and nowhere else. The last test checks that no figure and no name in the text
is without a case.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date, timedelta
from functools import cache

import pytest

from methods_case import (
    FORM,
    PRICES,
    SEVERITY,
    Study,
    agree,
    priced,
    study,
    with_answers,
    with_settings,
    written,
)
from reliacode import (
    Codebook,
    LedgerEntry,
    PriceTable,
    VariableReliability,
    summarize,
)


@dataclass(frozen=True)
class Case:
    """A change to the study, and what it changes in the text: old words and new ones."""

    change: Callable[[Study], Study]
    places: tuple[tuple[str, str], ...]
    prices: PriceTable = PRICES


@cache
def the_text() -> str:
    return written(**study().inputs).text_markdown


def text_of(case: Case) -> str:
    of = case.change(study())
    inputs = of.inputs | {"ledger": summarize(of.entries, case.prices)}
    return written(of.codebook, **inputs).text_markdown


# Changes to the run and its ledger -------------------------------------------------------------


def same(of: Study) -> Study:
    return of


def lines(change: Callable[[int, LedgerEntry], dict[str, object]]) -> Callable[[Study], Study]:
    """The study with other ledger lines: ``change`` gets each line and its number."""

    def changed(of: Study) -> Study:
        new = (each.model_copy(update=change(n, each)) for n, each in enumerate(of.entries))
        return replace(of, entries=tuple(new))

    return changed


def settings(**values: object) -> Callable[[Study], Study]:
    return lambda of: replace(of, run=with_settings(of.run, **values))


def answered_later(which: int, **later: int) -> Callable[[Study], Study]:
    """The study with one of its answers given later, or earlier."""

    def changed(of: Study) -> Study:
        number = range(2031)[which]

        def moved(n: int, each: object) -> dict[str, object]:
            return {"created_at": each.created_at + timedelta(**later)} if n == number else {}

        return replace(of, run=with_answers(of.run, moved))

    return changed


def another_model(of: Study) -> Study:
    named = lines(lambda _, each: {"model_requested": "other-model"})(of)
    return replace(named, run=with_settings(of.run, model="other-model"))


def one_comment_less(of: Study) -> Study:
    """The study without its last comment, whose one answer had 937 input and 20 output tokens."""
    run = of.run.model_copy(update={"results": of.run.results[:-2]})
    return replace(of, run=run, entries=of.entries[:-1])


def one_variable_less(of: Study) -> Study:
    """The study as if the model had been asked for the form of incivility alone."""
    prompt = of.run.prompts[0].model_copy(update={"variables": (FORM,)})
    results = tuple(each for each in of.run.results if each.variable == FORM)
    run = of.run.model_copy(update={"prompts": (prompt,), "results": results})
    return replace(lines(lambda _, each: {"variable": FORM})(of), run=run)


def another_prompt(of: Study) -> Study:
    new = "sha256:" + "5" * 64
    run = of.run.model_copy(
        update={"prompts": (of.run.prompts[0].model_copy(update={"hash": new}),)}
    )
    return replace(lines(lambda _, each: {"prompt_hash": new})(of), run=run)


def one_second_ask_less(of: Study) -> Study:
    """The study as if the 41st comment's first answer had been a usable one."""
    results = tuple(
        each.model_copy(update={"responses": each.responses[1:]}) if each.unit == "c41" else each
        for each in of.run.results
    )
    first = next(n for n, each in enumerate(of.entries) if each.outcome == "asked_again")
    entries = (*of.entries[:first], *of.entries[first + 1 :])
    return replace(of, run=of.run.model_copy(update={"results": results}), entries=entries)


def one_code_less(of: Study) -> Study:
    first, *others = of.run.results
    gone = first.model_copy(update={"code": None, "missing_reason": "Not a usable code."})
    return replace(of, run=of.run.model_copy(update={"results": (gone, *others)}))


def one_more_failure(of: Study) -> Study:
    failed = next(each for each in of.entries if each.outcome == "failed")
    return replace(of, entries=(*of.entries, failed))


def one_more_variable(of: Study) -> Study:
    """The study with a codebook that has a third variable, for which nobody was asked."""
    third = of.codebook.variables[0].model_copy(update={"name": "third", "label": "Third"})
    return with_codebook(of, variables=[*of.codebook.model_dump()["variables"], third.model_dump()])


def with_codebook(of: Study, **changes: object) -> Study:
    """The study as if it had been made with another codebook from the start."""
    codebook = Codebook.model_validate(of.codebook.model_dump() | changes)
    found = {"codebook_hash": codebook.content_hash()}
    return replace(
        lines(lambda _, each: found)(of),
        codebook=codebook,
        run=of.run.model_copy(update=found),
        coders=of.coders.model_copy(update=found),
        model=of.model.model_copy(update=found),
        prevalence=of.prevalence.model_copy(update=found),
    )


CODING = {
    "the model asked for": Case(
        another_model,
        (("The model `example-model`,", "The model `other-model`,"),),
        prices=PRICES.model_copy(
            update={"prices": {"other-model": PRICES.prices["example-model"]}}
        ),
    ),
    "the name the server gave": Case(
        lambda of: replace(of, run=with_answers(of.run, lambda *_: {"model": "example-model-b"})),
        (("the server named `example-model-2026-10`", "the server named `example-model-b`"),),
    ),
    "the number of units": Case(
        one_comment_less,
        (
            ("coded 2,000 comments", "coded 1,999 comments"),
            ("of the 2,000 first answers", "of the 1,999 first answers"),
            ("of the 4,000 codes", "of the 3,998 codes"),
            ("took 2,033 calls", "took 2,032 calls"),
            ("with 1,903,211 input", "with 1,902,274 input"),
            ("41,022 output tokens", "41,002 output tokens"),
        ),
    ),
    "the variables asked for": Case(
        one_variable_less,
        (
            ("for the 2 variables of", "for 1 of the 2 variables of"),
            ("asked for all the variables", "asked for one variable"),
            ("and 3 of the 4,000 codes are missing", "and no code is missing"),
            (' No agreement is reported for "Severity".', ""),
        ),
    ),
    "the codebook": Case(
        lambda of: with_codebook(of, title="Invented title", version="7.8"),
        (
            (
                'the codebook "Incivility in reader comments (example)"',
                'the codebook "Invented title"',
            ),
            ("(version 0.1, sha256:0a56109f1da2)", "(version 7.8, sha256:{codebook})"),
        ),
    ),
    "the number of the codebook's variables": Case(
        one_more_variable,
        (
            ("the 2 variables of", "2 of the 3 variables of"),
            ("sha256:0a56109f1da2", "sha256:{codebook}"),
            ("asked for all the variables", "asked for all of these variables"),
        ),
    ),
    "the day of the first answer": Case(
        answered_later(0, days=-1), (("between 2 and 4 Dec", "between 1 and 4 Dec"),)
    ),
    "the day of the last answer": Case(
        answered_later(-1, days=35),
        (("between 2 and 4 December 2026", "between 2 December 2026 and 8 January 2027"),),
    ),
    "the server": Case(
        settings(endpoint="https://models.example.net/v2/chat"),
        (("went to api.example.org,", "went to models.example.net,"),),
    ),
    "the temperature": Case(settings(temperature=1.35), (("temperature 0,", "temperature 1.35,"),)),
    "the seed of the requests": Case(settings(seed=8), (("seed 7,", "seed 8,"),)),
    "the limit on output tokens": Case(
        settings(max_tokens=1500), (("at most 200 output", "at most 1,500 output"),)
    ),
    "the JSON Schema": Case(
        settings(structured_output=False),
        (
            (
                "seed 7, at most 200 output tokens and a JSON Schema for the answer",
                "seed 7 and at most 200 output tokens",
            ),
        ),
    ),
    "the prompt": Case(
        another_prompt, (("(prompt sha256:800190f91c21)", "(prompt sha256:555555555555)"),)
    ),
    "the second asks": Case(
        one_second_ask_less,
        (
            ("codes: 31 of the", "codes: 30 of the"),
            ("took 2,033 calls", "took 2,032 calls"),
            ("with 1,903,211 input", "with 1,902,273 input"),
            ("41,022 output tokens", "41,001 output tokens"),
        ),
    ),
    "the missing codes": Case(one_code_less, (("and 3 of the 4,000", "and 4 of the 4,000"),)),
    "the calls": Case(
        one_more_failure,
        (("took 2,033 calls", "took 2,034 calls"), ("out 2 failed calls", "out 3 failed calls")),
    ),
    "the input tokens": Case(
        lines(lambda n, each: {"prompt_tokens": each.prompt_tokens + 5} if n == 9 else {}),
        (("with 1,903,211 input", "with 1,903,216 input"),),
    ),
    "the output tokens": Case(
        lines(lambda n, each: {"completion_tokens": 27} if n == 9 else {}),
        (("41,022 output tokens", "41,028 output tokens"),),
    ),
    "the prices": Case(same, (("cost 1.01 USD", "cost 1.90 USD"),), prices=priced(1.0)),
    "the currency": Case(
        same,
        (("cost 1.01 USD", "cost 1.01 EUR"),),
        prices=PRICES.model_copy(update={"currency": "EUR"}),
    ),
    "the day of the prices": Case(
        same,
        (("read on 19 November 2026", "read on 8 March 2025"),),
        prices=PRICES.model_copy(update={"read_on": date(2025, 3, 8)}),
    ),
}

# Changes to the agreement results --------------------------------------------------------------

#: What the text says of anna and ben, and of anna and the model.
BEN = '= 0.94 for "Main form of incivility" (nominal; 95% CI [0.90, 0.98]; 97% agreement; '
MODEL = '= 0.84 for "Main form of incivility" (nominal; 95% CI [0.76, 0.91]; 91% agreement; '


def result(which: str, **changes: object) -> Callable[[Study], Study]:
    """The study with another agreement result: ``alpha`` and ``interval`` hold their fields."""

    def changed(of: Study) -> Study:
        record: VariableReliability = getattr(of, which)
        alpha = dict(changes.get("alpha", {}))
        if "interval" in changes:
            alpha["interval"] = record.alpha.interval.model_copy(update=changes["interval"])
        fields = {
            name: value for name, value in changes.items() if name not in ("alpha", "interval")
        }
        fields["alpha"] = record.alpha.model_copy(update=alpha)
        return replace(of, **{which: record.model_copy(update=fields)})

    return changed


def both(**changes: object) -> Callable[[Study], Study]:
    return lambda of: result("model", **changes)(result("coders", **changes)(of))


def agreement_cases(which: str, said: str) -> dict[str, Case]:
    """A case for each figure of one comparison."""

    def case(old: str, new: str, **changes: object) -> Case:
        assert said.count(old) == 1
        return Case(result(which, **changes), ((said, said.replace(old, new)),))

    alpha, low, high, percent = re.findall(r"-?\d\.\d\d|\d+(?=% agreement)", said)
    return {
        f"alpha of {which}": case(f"= {alpha}", f"= {MINUS}0.12", alpha={"value": -0.123}),
        f"the interval's low end of {which}": case(f"[{low}", "[0.13", interval={"low": 0.1349}),
        f"the interval's high end of {which}": case(
            f"{high}]", "above 0.99]", interval={"high": 0.9999}
        ),
        f"the confidence of {which}": case("95% CI", "80% CI", interval={"confidence": 0.8}),
        f"the percent agreement of {which}": case(
            f"{percent}% agr", "12% agr", alpha={"percent_agreement": 12.4}
        ),
        f"the level of {which}": case("nominal", "ordinal", type="ordinal"),
        f"the units of {which}": Case(
            result(which, alpha={"units": 1234}),
            ((f"{said}200 comments", f"{said}1,234 comments"),),
        ),
    }


MINUS = "-"
AGREEMENT = {
    **agreement_cases("coders", BEN),
    **agreement_cases("model", MODEL),
    "the coders compared": Case(
        result("coders", coders=("carl", "dora")),
        (("between anna and ben", "between carl and dora"),),
    ),
    "the coder compared with the model": Case(
        result("model", coders=("dora", "model")),
        (("between anna and the model", "between dora and the model"),),
    ),
    "the variable compared": Case(
        lambda of: replace(
            of,
            coders=agree(0.71, variable=SEVERITY),
            model=agree(0.61, variable=SEVERITY, coders=("anna", "model")),
        ),
        (
            (BEN, BEN.replace("0.94", "0.71").replace("Main form of incivility", "Severity")),
            (
                MODEL,
                # agree() keeps the interval and the percent agreement of anna and ben.
                BEN.replace("0.94", "0.61").replace("Main form of incivility", "Severity"),
            ),
            ('reported for "Severity"', 'reported for "Main form of incivility"'),
        ),
    ),
    "the resamples": Case(both(resamples=5000), (("(2,000 resamples", "(5,000 resamples"),)),
    "the seed of the bootstrap": Case(both(seed=42), (("seed 20261224)", "seed 42)"),)),
}

# Changes to the prevalence result --------------------------------------------------------------


def shares(**changes: object) -> Callable[[Study], Study]:
    return lambda of: replace(of, prevalence=of.prevalence.model_copy(update=changes))


def categories(change: Callable[[object], dict[str, object]], **changes: object) -> object:
    """The study with other estimates: ``change`` gets each code's record."""

    def changed(of: Study) -> Study:
        new = tuple(each.model_copy(update=change(each)) for each in of.prevalence.categories)
        return shares(categories=new, **changes)(of)

    return changed


def another_variable(of: Study) -> Study:
    """The study with the shares of the three levels of severity."""
    names = ("none", "mild", "strong")
    some = of.prevalence.categories[-3:]
    new = tuple(
        each.model_copy(update={"code": code}) for each, code in zip(some, names, strict=True)
    )
    return shares(variable=SEVERITY, categories=new)(of)


def three_strata(of: Study) -> Study:
    first, second = of.prevalence.strata
    halves = [
        second.model_copy(
            update={"name": name, "population_units": 500, "gold_units": 50, "share": 0.25}
        )
        for name in ("a", "b")
    ]
    return shares(strata=(first, *halves))(of)


STRATUM = " within each stratum. The 95%"
FEW = '"Accusation of lying", "Vulgarity" and "Pejorative for speech"'
PREVALENCE = {
    "the variable estimated": Case(
        another_variable,
        (
            ('each code of "Main form of incivility"', 'each code of "Severity"'),
            (FEW, '"None", "Mild" and "Strong"'),
        ),
    ),
    "the population": Case(
        shares(population_units=54321), (("among the 2,000 comments", "among the 54,321 comments"),)
    ),
    "the gold units": Case(
        shares(gold_units=151), (("gold codes of 200 comments", "gold codes of 151 comments"),)
    ),
    "the strata": Case(three_strata, (("from 2 strata", "from 3 strata"),)),
    "the design": Case(
        shares(design="simple", strata=()),
        (
            (" from 2 strata", ""),
            (STRATUM, ". The 95%"),
            (
                "because few gold comments have the code or lack it: fewer than 10 in the whole "
                "sample, or fewer than 5 in a stratum with at least 10% of the comments.",
                "because fewer than 10 gold comments have the code or fewer than 10 lack it.",
            ),
        ),
    ),
    "the gold coders": Case(
        shares(gold=("carl", "dora")), (("those of anna and ben;", "those of carl and dora;"),)
    ),
    "the gold rule": Case(
        shares(gold_rule="carl decides", split_units=0),
        (
            (
                "The gold codes are those of anna and ben; where they differ (6 comments), each "
                "code counts as the share of the coders who gave it.",
                'The rule for the gold codes was: "carl decides".',
            ),
        ),
    ),
    "the units on which the gold coders differ": Case(
        shares(split_units=17), (("differ (6 comments)", "differ (17 comments)"),)
    ),
    "the weight": Case(
        categories(lambda _: {"model_weight": 0.255}, weighting="fixed"),
        (("was tuned for each code", "was set to 0.26 for every code"),),
    ),
    "the confidence": Case(
        shares(confidence=0.9),
        (
            ("The 95% intervals are normal", "The 90% intervals are normal"),
            (f"The 95% intervals of {FEW}", f"The 90% intervals of {FEW}"),
            ("fall short of 95% coverage", "fall short of 90% coverage"),
        ),
    ),
    "the units without a code": Case(
        shares(uncoded_units=31, gold_uncoded_units=12, gold_missing_units=1450),
        (
            (
                "was tuned for each code.",
                "was tuned for each code. Left out are comments without a code from the model "
                "(31), among them gold comments (12). The gold sample also leaves out comments "
                "without a gold code (1,450).",
            ),
            (
                STRATUM,
                " within each stratum and that the gold comments left out are missing at random"
                + STRATUM,
            ),
        ),
    ),
    "a code with few gold units": Case(
        categories(lambda each: {"few_gold": () if each.code == "vulgarity" else each.few_gold}),
        ((FEW, '"Accusation of lying" and "Pejorative for speech"'),),
    ),
    "one more code with few gold units": Case(
        categories(
            lambda each: {"few_gold": ("stratum",) if each.code == "none" else each.few_gold}
        ),
        ((FEW, f'"None", {FEW}'),),
    ),
}


def another_version(of: Study) -> Study:
    new = {"reliacode_version": "0.3.7"}
    return replace(
        of,
        run=of.run.model_copy(update=new),
        coders=of.coders.model_copy(update=new),
        model=of.model.model_copy(update=new),
        prevalence=of.prevalence.model_copy(update=new),
    )


CASES = {
    **CODING,
    **AGREEMENT,
    **PREVALENCE,
    "the version of reliacode": Case(
        another_version, (("with reliacode 0.1.0.", "with reliacode 0.3.7."),)
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_a_change_in_a_record_changes_the_text_in_its_place_only(name: str) -> None:
    case = CASES[name]
    expected = the_text()
    for old, new in case.places:
        assert expected.count(old) == 1, old
        expected = expected.replace(old, new)
    codebook = case.change(study()).codebook.content_hash().removeprefix("sha256:")[:12]
    assert text_of(case) == expected.replace("{codebook}", codebook)


#: What comes from a record, as the text shows it: a name in quotation marks or as code, a hash,
#: a number, and the words that stand for a record's value.
FROM_A_RECORD = re.compile(
    r"""`[^`]+`|"[^"]+"|sha256:\w+|\d[\d,.]*\d|\d|December|November|anna|ben|USD|nominal"""
    r"""|tuned|within each stratum|a JSON Schema for the answer|api\.example\.org"""
)
#: The year of the method's paper, the number of the table, and the limits of the last sentence,
#: which are constants with a test of their own.
NOT_FROM_A_RECORD = (
    "Zrnic, 2023",
    "Table S7",
    "fewer than 10 in the whole sample, or fewer than 5 in a stratum with at least 10% of",
)


def same_start(one: str, other: str) -> int:
    """How many characters two texts have in common at their start."""
    pairs = enumerate(zip(one, other, strict=False))
    return next((n for n, (a, b) in pairs if a != b), min(len(one), len(other)))


def test_every_figure_and_every_name_in_the_text_has_a_case() -> None:
    text = the_text()
    tested = [False] * len(text)
    for case in CASES.values():
        for old, new in case.places:
            # The part of the old words that is not in the new ones.
            start = same_start(old, new)
            end = len(old) - same_start(old[start:][::-1], new[start:][::-1])
            # A change of a whole sentence says little about each figure in it.
            if end - start <= 80:
                at = text.index(old)
                tested[at + start : at + end] = [True] * (end - start)
    for words in NOT_FROM_A_RECORD:
        assert text.count(words) == 1, words
        at = text.index(words)
        tested[at : at + len(words)] = [True] * len(words)
    found = list(FROM_A_RECORD.finditer(text))
    assert len(found) > 60
    without = [
        text[max(0, each.start() - 30) : each.end() + 10]
        for each in found
        if not any(tested[each.start() : each.end()])
    ]
    assert not without
