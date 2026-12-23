"""The supplement of a methods text: its tables, the notes, the prompts and the references. Every
one is read in both formats, which must say the same words. The figures come from the invented
study in methods_case.py."""

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

import reliacode
from helpers import AGREEMENT, one_variable
from markup_tools import SPECIAL, ShownTable, tables_of_markdown, words_of_markdown
from methods_case import (
    CODEBOOK,
    FORM,
    NEWS,
    PRICES,
    SEVERITY,
    agree,
    answer,
    batch_run,
    coded,
    estimated,
    frames,
    ledger_with,
    many_variables,
    small,
    strata_of,
    study,
    with_answers,
    with_settings,
    written,
)
from reliacode import (
    Codebook,
    CodingRun,
    FakeBackend,
    RequestParameters,
    Rule,
    codebook_prevalence,
    codebook_reliability,
    parse_codebook,
    summarize,
)
from reliacode.methods import methods_text

DOCS = Path(__file__).parent.parent / "docs"
YES_NO = parse_codebook(one_variable(["yes", "no"]))
TWO = many_variables(2)


def supplement_of(codebook: Codebook = CODEBOOK, **inputs: object) -> str:
    """The supplement in Markdown."""
    return written(codebook, **inputs).supplement_markdown


def tables_of(codebook: Codebook = CODEBOOK, **inputs: object) -> list[ShownTable]:
    return list(tables_of_markdown(supplement_of(codebook, **inputs)).values())


def table_of(title: str, codebook: Codebook = CODEBOOK, **inputs: object) -> ShownTable:
    """The one table whose title starts with these words."""
    (found,) = [each for each in tables_of(codebook, **inputs) if each.title.startswith(title)]
    return found


def settings_of(codebook: Codebook = CODEBOOK, **inputs: object) -> dict[str, str]:
    """The items of the first table, with their values."""
    return dict(tables_of(codebook, **inputs)[0].rows)


def under(heading: str, source: str) -> str:
    """What stands under a heading, up to the next one. The heading may lack its last words."""
    found = re.search(rf"(?ms)^#+ {re.escape(heading)}[^\n]*\n(.*?)(?=^#+ |\Z)", source)
    assert found, heading
    return found[1].strip()


def items(source: str) -> list[str]:
    """The items of a list, as they are read."""
    return [" ".join(words_of_markdown(each)) for each in source.splitlines() if each[:2] == "- "]


# The parts -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["run"], ["Codebook, model and settings", "Missing codes", "Prompts"]),
        (["ledger"], ["Codebook, model and settings", "Calls, tokens and cost"]),
        (["reliability"], ["Codebook", "Agreement between coders", "References"]),
        (["prevalence"], ["Codebook, model and settings", "Prevalence", "Notes", "References"]),
        (
            ["run", "ledger", "reliability", "prevalence"],
            [
                *("Codebook, model and settings", "Missing codes", "Agreement between coders"),
                *("Prevalence", "Calls, tokens and cost", "Notes", "Prompts", "References"),
            ],
        ),
    ],
)
def test_each_part_is_there_when_its_record_is_given(names: list[str], expected: list[str]) -> None:
    source = supplement_of(**{name: study().inputs[name] for name in names})
    assert source.startswith("# Methods supplement\n")
    assert re.findall(r"(?m)^## (.*)$", source) == expected


def with_two_seeds(run: CodingRun) -> CodingRun:
    """The run as if every second request had been sent with another seed."""
    return with_answers(
        run, lambda n, each: {"parameters": each.parameters.model_copy(update={"seed": n % 2})}
    )


def test_the_tables_come_in_the_order_in_which_the_text_counts_them() -> None:
    of = study()
    made = written(
        run=with_two_seeds(of.run),
        ledger=of.ledger,
        reliability=[of.coders, agree(coders=(*"abcdef", "model"))],
        prevalence=[
            of.prevalence,
            of.prevalence.model_copy(update={"design": "simple", "strata": ()}),
        ],
    )
    starts = (
        *("Codebook", "Model and settings", "Results", "Agreement between", "How often"),
        *("Agreement among", "How often", "How often", "Estimated share", "Numbers of units"),
        *("Strata", "Estimated share", "Numbers of units", "Calls"),
    )
    found = tables_of_markdown(made.supplement_markdown)
    assert list(found) == [f"S{number}" for number in range(1, len(starts) + 1)]
    for table, start in zip(found.values(), starts, strict=True):
        assert table.title.startswith(start)
    assert "The seed differed between requests (Tables S1 and S2)." in made.text_markdown
    assert "Agreement among 7 coders, the model included (Table S6) was" in made.text_markdown
    assert "Tables S9 and S12 give each estimate beside" in made.text_markdown


def test_a_supplement_in_latex_names_its_packages_on_its_first_line() -> None:
    made = written(run=study().run)
    first, second = made.supplement_latex.split("\n")[:2]
    assert first == r"% This supplement needs \usepackage{longtable} and \usepackage{booktabs}."
    assert second == r"\section*{Methods supplement}"
    assert "%" not in made.text_latex.replace(r"\%", "")


# The codebook, the model and the settings


def test_the_settings_table() -> None:
    of = study()
    (table, *_) = tables_of(**of.inputs)
    assert table.title == "Codebook, model and settings"
    assert table.headings == ["Item", "Value"]
    assert table.rows == [
        ["Codebook", '"Incivility in reader comments (example)" (incivility)'],
        ["Version of the codebook", "0.1"],
        [
            "Hash of the codebook",
            "sha256:0a56109f1da29f0242fae1edf057785de91e1f0d2474227e977764aaa2b234dd",
        ],
        [
            "Variables coded",
            '2 of 2: "Main form of incivility" (incivility_form) and "Severity" (severity)',
        ],
        ["Units", "2,000 comments"],
        ["Requests", "one for all the variables of a unit (recipe per_unit)"],
        ["Rules across variables", "none"],
        [
            "Hash of the prompt",
            "sha256:800190f91c21642b3239b272c92d3e04d79ecf3561db9003482a435f7460a58d",
        ],
        ["First answer", "2 December 2026, 09:00:00 UTC"],
        ["Last answer", "4 December 2026, 03:17:30 UTC"],
        ["Answers", "2,031 (2,000 to first asks, 31 to later asks)"],
        ["Model asked for", "example-model"],
        ["Model named by the server", "example-model-2026-10 (2,031 answers)"],
        ["Server", "https://api.example.org/v1/chat/completions"],
        ["Temperature", "0"],
        ["Seed", "7"],
        ["Limit on output tokens", "200"],
        ["JSON Schema for the answer", "sent; it allows only the codes of the codebook"],
        ["Effort", "not sent"],
        ["Thinking setting", "not sent"],
        ["Prompt cache", "not sent"],
        ["Extra request fields", "not sent"],
        ["API version", "not sent"],
        ["Computed with reliacode", "0.1.0"],
        ["Supplement written with reliacode", reliacode.__version__],
    ]


#: For each setting of a request: another value, its row, and what the row then says.
OTHER_SETTINGS = {
    "endpoint": ("http://localhost:1/v1", "Server", "a local server"),
    "model": ("other-model", "Model asked for", "other-model"),
    "temperature": (0.7, "Temperature", "0.7"),
    "seed": (0, "Seed", "0"),
    "max_tokens": (4096, "Limit on output tokens", "4,096"),
    "structured_output": (False, "JSON Schema for the answer", "not sent"),
    "extra_body": ({"top_k": 5}, "Extra request fields", '{"top_k": 5}'),
    "api_version": ("2023-06-01", "API version", "2023-06-01"),
    "thinking": ({"type": "disabled"}, "Thinking setting", '{"type": "disabled"}'),
    "effort": ("low", "Effort", "low"),
    "cache": (
        *("5m", "Prompt cache"),
        "asked for, for the system message, with a time to live of 5m",
    ),
}


def test_every_setting_of_a_request_has_its_row() -> None:
    assert OTHER_SETTINGS.keys() == RequestParameters.model_fields.keys()
    run = small([answer("none")] * 2)
    before = settings_of(run=run)
    for name, (value, item, shown) in OTHER_SETTINGS.items():
        after = settings_of(run=with_settings(run, **{name: value}))
        assert after.keys() == before.keys()
        assert {each: after[each] for each in after if after[each] != before[each]} == {item: shown}


@pytest.mark.parametrize(
    ("endpoint", "shown"),
    [
        (
            "https://name:secret@api.example.org:8443/v1/chat?key=secret#secret",
            "https://api.example.org:8443/v1/chat",
        ),
        ("http://192.168.1.7:11434/v1", "a local server"),
        ("example-server", "a server whose endpoint is not a web address"),
    ],
)
def test_only_the_address_of_a_hosted_service_is_printed(endpoint: str, shown: str) -> None:
    run = with_settings(small([answer("none")] * 2), endpoint=endpoint)
    assert settings_of(run=run)["Server"] == shown


def test_the_names_the_server_gave_are_counted() -> None:
    names = ("a", "/home/x/models/b", None)
    run = with_answers(study().run, lambda n, _: {"model": names[min(n, 2)]})
    assert settings_of(run=run)["Model named by the server"] == (
        "a (1 answer), b (1 answer) and no name (2,029 answers)"
    )


def test_each_set_of_settings_has_its_table() -> None:
    of = study()
    first, second, *_ = tables_of(run=with_two_seeds(of.run), reliability=of.coders)
    assert first.title == "Codebook, model and settings (1 of 2)"
    assert second.title == "Model and settings (2 of 2)"
    whole = dict(first.rows)
    assert whole["Answers"] == "2,031 (2,000 to first asks, 31 to later asks)"
    assert (whole["Answers with the settings below"], whole["Seed"]) == ("1,016", "0")
    assert whole["Model named by the server"] == "example-model-2026-10 (1,016 answers)"
    assert second.rows[:3] == [
        ["Answers with the settings below", "1,015"],
        ["Model asked for", "example-model"],
        ["Model named by the server", "example-model-2026-10 (1,015 answers)"],
    ]
    other = dict(second.rows)
    assert other["Seed"] == "1"
    assert "Codebook" not in other and "Computed with reliacode" not in other


def test_one_request_for_each_variable_has_a_prompt_for_each() -> None:
    run = small(['{"code": "none"}'] * 4, recipe="per_variable")
    found = settings_of(run=run)
    assert found["Requests"] == "one for each variable of a unit (recipe per_variable)"
    form, severity = run.prompts
    assert found['Hash of the prompt for "Main form of incivility"'] == form.hash
    assert found['Hash of the prompt for "Severity"'] == severity.hash


def test_rules_across_variables_are_printed_with_their_variables() -> None:
    rules = [
        Rule(text="Both are none or neither is.", variables=[FORM, SEVERITY], check=lambda _: True),
        Rule(text="Strong is rare.", variables=[SEVERITY], check=lambda _: True),
    ]
    found = settings_of(run=small([answer("none")] * 2, rules=rules))
    assert found["Rules across variables"] == (
        '"Both are none or neither is." ("Main form of incivility" and "Severity") and '
        '"Strong is rare." ("Severity")'
    )


def test_a_test_backend_has_no_model_and_no_settings() -> None:
    run = small([], backend=FakeBackend([answer("none")] * 2))
    source = supplement_of(run=run)
    assert source.startswith(
        "# Methods supplement\n\nA test backend gave scripted answers, so no model was used.\n\n"
    )
    found = settings_of(run=run)
    assert found["Model"] == "none: a test backend gave scripted answers"
    assert not {"Model asked for", "Server", "Temperature"} & found.keys()
    # Among other answers, its table says so, and the document does not.
    some = with_answers(
        study().run,
        lambda n, each: {
            "parameters": each.parameters.model_copy(update={} if n else {"endpoint": "fake"})
        },
    )
    source = supplement_of(run=some)
    assert "so no model was used" not in source
    first, second, *_ = tables_of_markdown(source).values()
    assert dict(first.rows)["Model"] == "none: a test backend gave scripted answers"
    assert dict(second.rows)["Model asked for"] == "example-model"


def test_batches_and_the_requests_without_an_answer(tmp_path: Path) -> None:
    ends = {
        "a1-t1": {"type": "expired"},
        "a1-t2": {"type": "errored", "error": {"type": "error", "error": {"type": "x"}}},
        "a1-t3": {"type": "expired"},
    }
    made = batch_run(tmp_path, lambda custom_id, params: ends.get(custom_id, frames("", params)))
    found = settings_of(NEWS, run=made)
    assert found["Batches"] == "1, through the Message Batches API"
    assert found["Requests without a usable answer"] == "3: 2 expired and 1 failed with an error"
    assert found["Prompt cache"] == "not sent"
    alone = settings_of(NEWS, run=made.run)
    assert alone["Batches"] == "1, through the Message Batches API"
    assert "Requests without a usable answer" not in alone


def test_a_run_without_codes() -> None:
    found = settings_of(run=study().run.model_copy(update={"results": ()}))
    assert found["Units"] == "0 comments"
    assert found["Model and settings"] == "not known, since the run holds no codes"
    assert not {"First answer", "Answers", "Server"} & found.keys()


def test_what_a_ledger_says_of_the_model_and_that_the_settings_are_missing() -> None:
    of = study()
    (table, _) = tables_of(ledger=of.ledger)
    assert table.rows[4:] == [
        ["Model asked for", "example-model"],
        ["Settings", "not given"],
        [
            "Hash of a prompt",
            "sha256:800190f91c21642b3239b272c92d3e04d79ecf3561db9003482a435f7460a58d",
        ],
        ["First call", "2 December 2026, 09:00:00 UTC"],
        ["Last call", "4 December 2026, 03:18:45 UTC"],
        ["Supplement written with reliacode", reliacode.__version__],
    ]
    ledger = ledger_with(1, model_requested=None, model_returned=None)
    assert settings_of(ledger=ledger)["Model asked for"] == (
        "example-model and a model whose name was not recorded"
    )


def test_what_is_missing_beside_prevalence_or_agreement_alone() -> None:
    of = study()
    assert tables_of(prevalence=of.prevalence)[0].rows[3:] == [
        ["Variables coded", '1 of 2: "Main form of incivility" (incivility_form)'],
        ["Model and settings", "not given"],
        ["Computed with reliacode", "0.1.0"],
        ["Supplement written with reliacode", reliacode.__version__],
    ]
    table = tables_of(reliability=of.coders)[0]
    assert table.title == "Codebook"
    assert [item for item, _ in table.rows] == [
        *("Codebook", "Version of the codebook", "Hash of the codebook"),
        *("Computed with reliacode", "Supplement written with reliacode"),
    ]


def test_a_codebook_without_a_title_or_a_version() -> None:
    found = settings_of(YES_NO, run=small(['{"v": "yes"}'] * 2, YES_NO))
    assert (found["Codebook"], found["Version of the codebook"]) == ("one-variable", "not given")
    assert found["Variables coded"] == "1 of 1: v"


def test_records_of_several_versions_name_each() -> None:
    of = study()
    newer = of.coders.model_copy(update={"reliacode_version": "0.1.1"})
    found = settings_of(run=of.run, reliability=newer, prevalence=of.prevalence)
    assert found["Computed with reliacode"] == "0.1.0 (coding, prevalence) and 0.1.1 (agreement)"


# Missing codes ---------------------------------------------------------------------------------


def test_the_missing_codes_of_each_variable_are_counted() -> None:
    of = study()
    table = table_of("Results for each variable", run=of.run)
    assert table.headings == ["Variable", "Results", "Missing codes"]
    assert table.rows == [
        ['"Main form of incivility" (incivility_form)', "2,000", "0"],
        ['"Severity" (severity)', "2,000", "3"],
    ]
    fewer = of.run.model_copy(update={"results": of.run.results[:-1]})
    assert table_of("Results", run=fewer).rows[1] == ['"Severity" (severity)', "1,999", "3"]


# Agreement -------------------------------------------------------------------------------------


def test_the_agreement_tables() -> None:
    of = study()
    source = supplement_of(reliability=[of.coders, of.model])
    _, coders, their_shares, model, its_shares = tables_of_markdown(source).values()
    assert coders.title == "Agreement between anna and ben"
    assert coders.headings == [
        *("Variable", "Level", "Units", "Percent agreement", "Alpha", "Kappa"),
    ]
    form = '"Main form of incivility" (incivility_form)'
    assert coders.rows == [
        [form, "nominal", "200", "97%", "0.94 [0.90, 0.98]", "0.94 [0.90, 0.98]"]
    ]
    assert model.title == "Agreement between anna and the model"
    assert model.rows == [[form, "nominal", "200", "91%", "0.84 [0.76, 0.91]", "0.84 [0.76, 0.91]"]]
    assert their_shares.title == (
        'How often anna and ben gave each code of "Main form of incivility"'
    )
    assert their_shares.headings == ["Code", "anna (%)", "ben (%)"]
    assert their_shares.rows == [
        ['"None" (none)', "64.0", "63.0"],
        ['"Name-calling" (name_calling)', "11.0", "13.0"],
        ['"Aspersion" (aspersion)', "20.0", "19.0"],
        ['"Accusation of lying" (lying)', "2.0", "2.0"],
        ['"Vulgarity" (vulgarity)', "3.0", "3.0"],
        ['"Pejorative for speech" (pejorative_for_speech)', "0.0", "0.0"],
    ]
    assert its_shares.headings == ["Code", "anna (%)", "the model (%)"]
    assert its_shares.rows[0] == ['"None" (none)', "64.0", "59.0"]
    way = "(95%, 2,000 resamples, seed 20261224)."
    said = f"The intervals in brackets are percentile bootstrap intervals over comments {way}"
    assert source.count(said) == 2


def test_figures_of_agreement_that_are_missing_are_said_to_be_missing() -> None:
    codebook = parse_codebook(AGREEMENT)
    codes = coded(
        codebook,
        tone={"anna": ["neutral"] * 3, "ben": ["neutral"] * 3},
        severity={"anna": ["none", "mild", "mild"], "ben": ["none", "mild", "strong"]},
    )
    results = codebook_reliability(codebook, codes, seed=1, resamples=0)
    source = supplement_of(codebook, reliability=results)
    table = table_of("Agreement between", codebook, reliability=results)
    assert table.rows == [
        ["tone", "nominal", "3", "100%", "not defined", "not defined"],
        ["severity", "ordinal", "3", "67%", "0.78 (no interval)", "0.50 (no interval)"],
    ]
    assert "The intervals in brackets" not in source
    table = table_of("Agreement", reliability=agree(percent_agreement=None))
    assert table.rows[0][3] == "not defined"


def test_more_than_two_coders_have_no_kappa() -> None:
    codes = {"ben": ["yes", "no", None], "model": ["yes", "yes", None], "carl": [None, None, "no"]}
    codes = coded(YES_NO, v={"anna": ["yes", "no", None], **codes})
    result = codebook_reliability(YES_NO, codes, seed=1, resamples=100)
    source = supplement_of(YES_NO, reliability=result)
    _, table, shares = tables_of_markdown(source).values()
    assert table.title == "Agreement among anna, ben, carl and the model"
    assert table.headings == ["Variable", "Level", "Units", "Percent agreement", "Alpha"]
    assert "Kappa" not in source and "(Cohen, 1960)" not in source
    # The model comes last, and carl coded nothing that another coder has coded.
    assert shares.headings == ["Code", "anna (%)", "ben (%)", "carl (%)", "the model (%)"]
    assert shares.rows == [
        ["yes", "50.0", "50.0", "no codes", "100.0"],
        ["no", "50.0", "50.0", "no codes", "0.0"],
    ]


def test_the_shares_of_many_coders_take_several_tables() -> None:
    _, agreement, first, second = tables_of(reliability=agree(coders=(*"abcdefg", "model")))
    assert agreement.title == "Agreement among a, b, c, d, e, f, g and the model"
    assert first.title.startswith("How often a, b, c, d, e and f gave each code of")
    assert first.headings == ["Code", *(f"{name} (%)" for name in "abcdef")]
    assert second.title.startswith("How often g and the model gave each code of")
    assert second.headings == ["Code", "g (%)", "the model (%)"]


def test_several_variables_share_the_tables_of_their_coders() -> None:
    same = {"anna": ["a", "b", "a", "b"], "ben": ["a", "b", "b", "b"]}
    codes = coded(TWO, v0=same, v1=same)
    results = codebook_reliability(TWO, codes, seed=3, resamples=200)
    source = supplement_of(TWO, reliability=results)
    _, agreement, shares = tables_of_markdown(source).values()
    assert [row[0] for row in agreement.rows] == ['"V0" (v0)', '"V1" (v1)']
    assert shares.title == "How often anna and ben gave each code"
    assert shares.rows == [
        ['"V0" (v0)', "a", "50.0", "25.0"],
        ["", "b", "50.0", "75.0"],
        ['"V1" (v1)', "a", "50.0", "25.0"],
        ["", "b", "50.0", "75.0"],
    ]
    assert "over comments (95%, 200 resamples, seed 3)." in source
    # Intervals that were made in different ways are told apart.
    one, other = results.variables
    other = other.model_copy(update={"seed": 4, "resamples": 1000, "confidence": 0.9})
    assert (
        "The intervals in brackets are percentile bootstrap intervals over comments: 95%, 200 "
        'resamples, seed 3 for "V0"; 90%, 1,000 resamples, seed 4 for "V1".'
    ) in supplement_of(TWO, reliability=[one, other])


# Prevalence ------------------------------------------------------------------------------------


def test_the_prevalence_tables() -> None:
    source = supplement_of(prevalence=study().prevalence)
    _, estimates, units, strata = tables_of_markdown(source).values()
    assert estimates.title == 'Estimated share of each code of "Main form of incivility"'
    assert estimates.headings == [
        *("Code", "PPI (%)", "Gold only (%)", "Model only (%)", "\u03bb", "Effective gold units"),
    ]
    assert estimates.rows == [
        ['"None" (none)', "63.8 [59.8, 67.8]", "63.5 [56.8, 70.2]", "59.4", "0.76", "555"],
        [
            '"Name-calling" (name_calling)',
            *("12.1 [10.5, 13.7]", "12.0 [7.6, 16.4]", "11.1", "0.90", "1,492"),
        ],
        [
            '"Aspersion" (aspersion)',
            *("19.5 [15.8, 23.2]", "19.5 [14.1, 24.9]", "25.0", "0.64", "432"),
        ],
        [
            '"Accusation of lying" (lying) \u2020',
            *("1.7 [1.1, 2.3]", "2.0 [0.1, 3.9]", "1.7", "1.00", "2,360"),
        ],
        [
            '"Vulgarity" (vulgarity) \u2020',
            *("2.8 [2.1, 3.5]", "3.0 [0.7, 5.3]", "2.8", "0.98", "2,236"),
        ],
        [
            '"Pejorative for speech" (pejorative_for_speech) \u2020',
            *("0.0 [0.0, 0.0]", "0.0 [0.0, 0.0]", "0.0", "not defined", "not defined"),
        ],
    ]
    assert units.title == "Numbers of units behind the estimates in Table S2"
    assert units.headings == [
        *("Variable", "With a model code", "Without a model code", "Gold", "Gold, coders differ"),
        *("Left out of gold, no gold code", "Left out of gold, no model code"),
    ]
    assert units.rows == [
        ['"Main form of incivility" (incivility_form)', "2,000", "0", "200", "6", "0", "0"]
    ]
    assert strata.title == "Strata behind the estimates in Table S2"
    assert strata.headings == ["Stratum", "With a model code", "Gold", "Share of the units (%)"]
    assert strata.rows == [["forum", "1,000", "100", "50.0"], ["news", "1,000", "100", "50.0"]]
    assert (
        "The intervals in brackets are 95% intervals, normal (central limit theorem). The weight "
        "\u03bb was tuned for each code. The gold codes are those of anna and ben.\n\n\u2020 Few "
        "gold comments have this code or lack it, so its intervals may cover less than 95%. The "
        "notes give the counts.\n"
    ) in source
    assert (
        "In a stratified sample, each stratum counts by its share (Fisch et al., 2024)." in source
    )


def test_the_units_behind_each_figure() -> None:
    values = {
        "v0": {"model": {1: None, 50: None}, "anna": {5: None}, "ben": {5: None, 2: "a"}},
        "v1": {"ben": {1: "b", 3: "b"}},
    }
    result = estimated(TWO, gold=("anna", "ben"), values=values)
    assert table_of("Numbers of units", TWO, prevalence=result).rows == [
        ['"V0" (v0)', "58", "2", "28", "1", "1", "1"],
        ['"V1" (v1)', "60", "0", "30", "2", "0", "0"],
    ]


def test_the_estimates_of_several_variables() -> None:
    result = estimated(TWO, sample=12, strata=strata_of(60, 6), model_weight=0.5, confidence=0.9)
    source = supplement_of(TWO, prevalence=result)
    _, estimates, _, strata = tables_of_markdown(source).values()
    assert estimates.title == "Estimated share of each code"
    assert [row[:2] for row in estimates.rows] == [
        *(['"V0" (v0)', "a \u2020"], ["", "b \u2020"]),
        *(['"V1" (v1)', "a \u2020"], ["", "b \u2020"]),
    ]
    assert strata.headings[:2] == ["Variable", "Stratum"]
    assert strata.rows == [
        ['"V0" (v0)', "early", "6", "6", "10.0"],
        ["", "late", "54", "6", "90.0"],
        ['"V1" (v1)', "early", "6", "6", "10.0"],
        ["", "late", "54", "6", "90.0"],
    ]
    assert (
        "The intervals in brackets are 90% intervals, normal (central limit theorem). The weight "
        "\u03bb was set to 0.50 for every code."
    ) in source
    assert "so its intervals may cover less than 90%." in source


def test_an_effective_number_near_zero_is_not_rounded_onto_it() -> None:
    result = study().prevalence
    first = result.categories[0].model_copy(update={"effective_gold_units": 0.3})
    changed = result.model_copy(update={"categories": (first, *result.categories[1:])})
    assert table_of("Estimated share", prevalence=changed).rows[0][-1] == "below 1"


def test_a_simple_sample_needs_no_strata() -> None:
    source = supplement_of(YES_NO, prevalence=estimated(YES_NO))
    assert "Strata" not in source and "Fisch" not in source and "\u2020" not in source


def test_an_estimate_that_is_not_defined_keeps_the_models_share() -> None:
    result = estimated(YES_NO, values={"v": {"anna": dict.fromkeys(range(1, 31))}})
    source = supplement_of(YES_NO, prevalence=result)
    none = ["not defined"] * 2
    assert table_of("Estimated", YES_NO, prevalence=result).rows == [
        ["yes", *none, "50.0", *none],
        ["no", *none, "50.0", *none],
    ]
    assert items(under("Table S2: prevalence", source))[0].startswith(
        "v: No estimate: no gold unit has both a gold value and a model code for this variable."
    )


def test_the_gold_coders_their_rule_and_the_model() -> None:
    seven = tuple(f"p{number}" for number in range(7))
    source = supplement_of(YES_NO, prevalence=estimated(YES_NO, gold=seven, gold_rule="most votes"))
    assert (
        "The gold codes are those of p0, p1, p2, p3, p4, p5 and p6. The rule for them was: "
        '"most votes".'
    ) in source
    codes = coded(YES_NO, v={"gpt": ["yes", "no"] * 20, "anna": ["yes", "no"] * 10})
    result = codebook_prevalence(YES_NO, codes, gold="anna", model="gpt")
    pair = codebook_reliability(YES_NO, codes, coders=["anna", "gpt"], resamples=0)
    source = supplement_of(YES_NO, prevalence=result, reliability=pair)
    assert "The model's codes are those of gpt. The gold codes are those of anna." in source
    assert "Agreement between anna and gpt" in source


# Calls, tokens and cost ------------------------------------------------------------------------


def test_the_table_of_calls() -> None:
    of = study()
    source = supplement_of(ledger=of.ledger)
    _, table = tables_of_markdown(source).values()
    assert table.title == "Calls, tokens and cost"
    assert table.headings == ["Item", "example-model"]
    assert table.rows == [
        ["Calls", "2,033"],
        ["Answer used", "1,997"],
        ["Answer not usable, asked again", "31"],
        ["Last answer not usable", "3"],
        ["No answer (failed calls)", "2"],
        ["Input tokens", "1,903,211"],
        ["Output tokens", "41,022"],
        ["Calls without token counts", "2"],
        ["Cost (USD)", "1.01"],
        ["Calls without a cost", "2"],
    ]
    assert (
        "The tokens and the cost are summed over the calls that have them. The prices were read "
        "on 19 November 2026."
    ) in source


def test_the_calls_of_several_models() -> None:
    lines = [
        line.model_copy(update={"model_requested": "b"}) if number < 4 else line
        for number, line in enumerate(study().entries[:10])
    ]
    table = table_of("Calls", ledger=summarize(lines, PRICES))
    assert table.title == "Calls, tokens and cost by model"
    assert table.headings == ["Item", "b", "example-model", "All calls"]
    found = {item: figures for item, *figures in table.rows}
    assert found["Calls"] == ["4", "6", "10"]
    assert found["No answer (failed calls)"] == ["2", "0", "2"]
    assert found["Input tokens"] == ["1,876", "5,628", "7,504"]
    # There is no price for the model b.
    assert found["Cost (USD)"] == ["not known", "below 0.01", "below 0.01"]
    assert found["Calls without a cost"] == ["4", "0", "4"]


def test_the_calls_of_many_models_take_several_tables() -> None:
    lines = [
        line.model_copy(update={"model_requested": f"m{number % 7}"})
        for number, line in enumerate(study().entries[:21])
    ]
    _, first, second = tables_of(ledger=summarize(lines))
    assert first.headings == ["Item", "m0", "m1", "m2", "m3", "m4", "All calls"]
    assert second.headings == ["Item", "m5", "m6", "All calls"]
    assert first.rows[0] == ["Calls", "3", "3", "3", "3", "3", "21"]
    assert second.rows[0] == ["Calls", "3", "3", "21"]


def test_calls_without_prices_token_counts_or_a_model() -> None:
    of = study()
    source = supplement_of(ledger=summarize(of.entries))
    assert "Cost (" not in source and "Calls without a cost" not in source
    assert (
        "The tokens are summed over the calls whose server reported them. No prices were given, so "
        "no cost is reported."
    ) in source
    # The first two calls failed, before any server had named its model.
    failed = [line.model_copy(update={"model_requested": None}) for line in of.entries[:2]]
    table = table_of("Calls", ledger=summarize(failed, PRICES))
    assert table.headings == ["Item", "a model whose name was not recorded"]
    found = dict(table.rows)
    assert (found["Input tokens"], found["Cost (USD)"]) == ("not known", "not known")
    assert "The ledger holds no calls." in supplement_of(ledger=summarize([], PRICES))


def test_tokens_from_a_prompt_cache_have_their_rows() -> None:
    read = ledger_with(3, cache_read_tokens=500, cache_write_tokens=20)
    found = dict(table_of("Calls", ledger=read).rows)
    assert found["Of these, read from a cache"] == "1,500"
    assert found["Of these, written to a cache"] == "60"
    found = dict(table_of("Calls", ledger=ledger_with(1, cache_write_tokens=20)).rows)
    assert found["Of these, read from a cache"] == "not known"


# Notes -----------------------------------------------------------------------------------------


def notes_in(record: object, name: str = "") -> Iterator[str]:
    """Every note and every reason in a record, at any depth."""
    if isinstance(record, dict):
        for key, value in record.items():
            yield from notes_in(value, key)
    elif name in ("notes", "reason"):
        yield from [record] if isinstance(record, str) else record or ()
    elif isinstance(record, (list, tuple)):
        for each in record:
            yield from notes_in(each)


def results_with_notes() -> Iterator[tuple[Codebook, dict[str, object]]]:
    """Results of both kinds, with as many different notes and reasons as possible."""
    tone = parse_codebook(AGREEMENT)
    codes = coded(
        tone,
        tone={"anna": ["neutral"] * 4, "ben": ["neutral"] * 4},
        severity={"anna": ["none", "mild", "mild", "none"], "ben": ["none", "mild", "mild", None]},
    )
    yield tone, {"reliability": codebook_reliability(tone, codes, seed=1, resamples=50)}
    yield tone, {"reliability": codebook_reliability(tone, codes, seed=1, resamples=0)}
    one = coded(tone, tone={"anna": ["neutral"]}, severity={"anna": ["none"], "ben": [None]})
    yield tone, {"reliability": codebook_reliability(tone, one, resamples=0)}
    three = coded(tone, tone={name: ["neutral", "positive"] for name in ("anna", "ben", "model")})
    yield tone, {"reliability": codebook_reliability(tone, three, seed=1, resamples=50)}
    yield CODEBOOK, {"prevalence": study().prevalence}
    left = {"v0": {"model": {1: None}, "anna": {5: None}}, "v1": {"anna": dict.fromkeys(range(31))}}
    for strata in (None, strata_of(60, 15)):
        yield TWO, {"prevalence": estimated(TWO, values=left, strata=strata)}
    yield TWO, {"prevalence": estimated(TWO, sample=1)}


def test_every_note_and_every_reason_is_printed_in_full() -> None:
    seen: set[str] = set()
    for codebook, inputs in results_with_notes():
        ((_, result),) = inputs.items()
        source = supplement_of(codebook, **inputs)
        printed = " ".join(words_of_markdown(under("Notes", source.replace("\n### ", "\n"))))
        for note in notes_in(result.model_dump()):
            assert " ".join(note.split()) in printed
            seen.add(note)
    assert len(seen) > 25


def test_each_note_stands_under_its_variable_and_its_code() -> None:
    of = study()
    source = supplement_of(prevalence=of.prevalence)
    assert under("Notes", source) == (
        "These are the notes that reliacode keeps with its figures, word for word. The pages they "
        "name are in its documentation."
    )
    found = items(under("Table S2: prevalence", source))
    assert [each.partition(": ")[0] for each in found] == [
        '"Main form of incivility" (incivility_form)',
        '"Accusation of lying" (lying)',
        '"Vulgarity" (vulgarity)',
        '"Pejorative for speech" (pejorative_for_speech)',
    ]
    vulgarity = of.prevalence.category("vulgarity").notes
    assert found[2] == f'"Vulgarity" (vulgarity): {" ".join(vulgarity)}'
    # With several variables, a code comes with its own.
    source = supplement_of(TWO, prevalence=estimated(TWO, sample=12))
    assert [each.partition(": ")[0] for each in items(under("Table S2: prevalence", source))] == [
        *('"V0" (v0)', 'a of "V0" (v0)', 'b of "V0" (v0)'),
        *('"V1" (v1)', 'a of "V1" (v1)', 'b of "V1" (v1)'),
    ]


def test_the_notes_on_agreement_say_which_figure_they_are_about() -> None:
    codebook = parse_codebook(AGREEMENT)
    codes = coded(
        codebook,
        tone={"anna": ["neutral"] * 3, "ben": ["neutral"] * 3, "carl": ["neutral"] * 3},
        severity={"anna": ["none", "mild", "mild"], "ben": ["none", "mild", "strong"]},
    )
    pair = codebook_reliability(codebook, codes, coders=["anna", "ben"], resamples=0)
    source = supplement_of(codebook, reliability=pair)
    found = items(under("Table S2: agreement between anna and ben", source))
    assert [each.partition(": ")[0] for each in found] == [
        *("tone, alpha", "tone, kappa", "severity, alpha", "severity, kappa"),
    ]
    assert found[2] == "severity, alpha: No interval: resamples is 0."
    # A variable that only one of the coders has coded is in no table, and its reason is given.
    other = codebook_reliability(codebook, codes, coders=["anna", "carl"], resamples=0)
    found = items(
        under("Variables without agreement figures", supplement_of(codebook, reliability=other))
    )
    assert found[0].startswith("severity, anna and carl, alpha: No alpha: no unit has values from")


def test_without_notes_there_is_no_such_part() -> None:
    assert "## Notes" not in supplement_of(reliability=study().coders)


# Prompts ---------------------------------------------------------------------------------------


def listings(source: str) -> list[str]:
    return re.findall(r"(?ms)^```text\n(.*?)\n```$", source)


def test_the_prompt_is_printed_as_the_model_gets_it() -> None:
    of = study()
    (prompt,) = of.run.prompts
    system, user = (message["content"] for message in prompt.messages("{text}"))
    second = prompt.retry_template.format(problems="{problems}", names="{names}")
    source = supplement_of(run=of.run)
    assert listings(source) == [system, user, second]
    assert '{"incivility_form": "...", "severity": "..."}' in system
    assert re.findall(r"(?m)^### (.*)$", source) == [
        *("System message", "User message"),
        "Second ask, after an answer that could not be used",
    ]
    assert under("Prompts", source) == (
        "In these messages, `{text}` stands for the text to code, `{problems}` for what was wrong "
        "with the answer and `{names}` for the names of the variables."
    )


def test_a_message_that_several_prompts_share_is_printed_once() -> None:
    run = small(['{"code": "none"}'] * 4, recipe="per_variable")
    form, severity = run.prompts
    source = supplement_of(run=run)
    second = form.retry_template.format(problem="{problem}", codes="{codes}")
    assert '{"code": "..."}' in second
    user = form.messages("{text}")[1]["content"]
    assert listings(source) == [form.system, severity.system, user, second]
    assert re.findall(r"(?m)^### (.*)$", source)[:3] == [
        'System message for "Main form of incivility"',
        'System message for "Severity"',
        "User message",
    ]
    assert "`{problem}` for what was wrong with the answer and `{codes}` for the codes" in source


def test_a_template_without_known_names_needs_no_explanation() -> None:
    run = study().run
    plain = {"user_template": "Code it: {other}", "retry_template": "Again."}
    prompts = (run.prompts[0].model_copy(update=plain),)
    source = supplement_of(run=run.model_copy(update={"prompts": prompts}))
    assert under("Prompts", source) == ""
    assert listings(source)[1:] == ["Code it: {other}", "Again."]


def test_the_prompts_can_be_left_out_and_the_supplement_says_so() -> None:
    source = supplement_of(run=study().run, prompts=False)
    assert source.endswith(
        "## Prompts\n\nThe prompt is not printed here. Table S1 gives its hash.\n"
    )
    run = small(['{"code": "none"}'] * 4, recipe="per_variable")
    source = supplement_of(run=run, prompts=False)
    assert "The prompts are not printed here. Table S1 gives their hashes." in source
    assert not listings(source)
    # Without a run there is no prompt to print or to leave out.
    assert "## Prompts" not in supplement_of(ledger=study().ledger, prompts=False)
    for wrong in (None, 1, "no"):
        with pytest.raises(TypeError, match="prompts should be True"):
            methods_text(CODEBOOK, run=run, prompts=wrong)


# References ------------------------------------------------------------------------------------


def references_of(page: str) -> dict[str, str]:
    """The references of a page of the documentation, by their first words."""
    text = (DOCS / page).read_text(encoding="utf-8").split("\n## References\n")[1]
    found = [" ".join(each.split()) for each in re.split(r"(?m)^- ", text)[1:]]
    return {each.partition(" (")[0]: each for each in found}


#: How the supplement cites each reference.
CITED = {
    "Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T.": (
        "Angelopoulos, Bates et al., 2023"
    ),
    "Angelopoulos, A. N., Duchi, J. C., & Zrnic, T.": "Angelopoulos, Duchi & Zrnic, 2023",
    "Cohen, J.": "(Cohen, 1960)",
    "Fisch, A., Maynez, J., Hofer, R. A., Dhingra, B., Globerson, A., & Cohen, W. W.": (
        "(Fisch et al., 2024)"
    ),
    "Hayes, A. F., & Krippendorff, K.": "(Hayes & Krippendorff, 2007;",
    "Krippendorff, K.": "; Krippendorff, 2011)",
}


@pytest.mark.parametrize(
    ("codebook", "inputs", "expected"),
    [
        (CODEBOOK, lambda: study().inputs, [0, 1, 2, 3, 4, 5]),
        (CODEBOOK, lambda: {"reliability": study().coders}, [2, 4, 5]),
        (CODEBOOK, lambda: {"reliability": agree(coders=tuple("abc"))}, [4, 5]),
        (CODEBOOK, lambda: {"prevalence": study().prevalence}, [0, 1, 3]),
        (YES_NO, lambda: {"prevalence": estimated(YES_NO)}, [0, 1]),
        (CODEBOOK, lambda: {"run": study().run, "ledger": study().ledger}, []),
    ],
)
def test_the_references_are_those_of_the_methods_used(
    codebook: Codebook, inputs: object, expected: list[int]
) -> None:
    known = references_of("reliability.md") | references_of("prevalence.md")
    source = supplement_of(codebook, **{"units": "comments", **inputs()})
    names = [list(CITED)[place] for place in expected]
    body, _, listed = source.partition("## References\n\n")
    # Word for word as in the documentation, its italics included.
    assert listed.splitlines() == [f"- {known[name]}" for name in names]
    for name, citation in CITED.items():
        assert (citation in body) == (name in names)


# Signs of markup -------------------------------------------------------------------------------


def test_every_sign_of_markup_is_printed_as_it_is_wherever_it_comes_from() -> None:
    signs = [f"{start}{SPECIAL}" for start in ("[", "*", "")]
    first, second, third = signs
    lines = [f"name: {json.dumps(first)}", f"title: {json.dumps(second)}"]
    lines += [f"version: {json.dumps(third)}", "variables:", "  - name: v"]
    lines += [f"    label: {json.dumps(first)}", "    definition: Invented.", "    categories:"]
    for code, label in ((first, second), (second, None), ("*starred", "[off-topic]")):
        shown = "" if label is None else f", label: {json.dumps(label)}"
        lines.append(f"      - {{code: {json.dumps(code)}, definition: Invented.{shown}}}")
    codebook = parse_codebook("\n".join(lines))
    values = list(codebook.variables[0].codes) * 10
    matrix = {"model": values * 2, "[anna]": values, "*ben": values, SPECIAL.strip(): values}
    codes = coded(codebook, v=matrix)
    people = ["[anna]", "*ben", SPECIAL.strip()]
    strata = {str(n): ("[early]", "*late")[n % 2] for n in range(1, 61)}
    answers = [json.dumps({"v": code}) for code in values[:2]]
    run = with_settings(
        small(answers, codebook), model=SPECIAL, extra_body={SPECIAL: "*"}, effort=SPECIAL
    )
    made = written(
        codebook,
        units=second.replace("\n", " "),
        run=with_answers(run, lambda *_: {"model": f"{SPECIAL}2"}),
        reliability=codebook_reliability(codebook, codes, seed=1, resamples=20),
        prevalence=codebook_prevalence(
            codebook, codes, gold=people, gold_rule=first, strata=strata
        ),
    )
    for source in (made.text_markdown, made.supplement_markdown):
        words = " ".join(words_of_markdown(source))
        for sign in signs:
            assert " ".join(sign.split()) in words
    table = tables_of_markdown(made.supplement_markdown)["S4"]
    assert table.headings[1:] == [
        *("*ben (%)", "[anna] (%)", f"{' '.join(SPECIAL.split())} (%)", "the model (%)"),
    ]
    assert table.rows[2][0] == '"[off-topic]" (*starred)'
