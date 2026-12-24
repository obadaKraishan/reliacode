"""How a methods text prints numbers, dates, addresses and names, and how it counts a run."""

from datetime import date, datetime

import pytest

from helpers import AGREEMENT, response
from markup_tools import words_of_markdown
from methods_case import (
    CODEBOOK,
    FORM,
    PARAMETERS,
    SEVERITY,
    Server,
    answer,
    many_variables,
    study,
    with_answers,
    with_settings,
)
from reliacode import (
    BatchFailure,
    BatchRun,
    CodingRun,
    FakeBackend,
    Rule,
    code,
    codebook_reliability,
    parse_codebook,
    read_codes,
    variable_prevalence,
    variable_reliability,
)
from reliacode import _methods_facts as facts
from reliacode._markup import MINUS, Code, Given, Hash, Line, Paragraph, markdown

REPEATED = parse_codebook(
    """
    name: labels
    variables:
      - name: form
        label: Form
        definition: Invented.
        categories:
          - {code: a, label: Attack, definition: Invented.}
          - {code: b, label: Attack, definition: Invented.}
          - {code: c, definition: Invented.}
      - name: form_2
        label: Form
        definition: Invented.
        categories:
          - {code: a, label: Attack, definition: Invented.}
          - {code: b, label: Other, definition: Invented.}
      - name: tone
        definition: Invented.
        categories:
          - {code: a, definition: Invented.}
          - {code: b, definition: Invented.}
    """
)
NAMES = facts.Names(REPEATED, "comments")


def shown(line: Line) -> str:
    return " ".join(words_of_markdown(markdown([Paragraph(line)])))


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        (facts.coefficient(0.9449), "0.94"),
        (facts.coefficient(1.0), "1.00"),
        (facts.coefficient(0.997), "above 0.99"),
        (facts.coefficient(0.995), "0.99"),  # the float is a little below 0.995
        (facts.coefficient(1 - 1e-15), "1.00"),  # the last digits of a float
        (facts.coefficient(0.004), "0.00"),  # 0 is not a bound of alpha
        (facts.coefficient(-0.004), "0.00"),
        (facts.coefficient(-0.31), f"{MINUS}0.31"),
        (facts.coefficient(-0.998), f"below {MINUS}0.99"),
        (facts.coefficient(-1.0), f"{MINUS}1.00"),
        (facts.weight(0.0), "0.00"),
        (facts.weight(0.003), "below 0.01"),
        (facts.weight(0.997), "above 0.99"),
        (facts.weight(1.0), "1.00"),
        (facts.share(0.0003), "below 0.1"),
        (facts.share(0.195), "19.5"),
        (facts.share(0.9997), "above 99.9"),
        (facts.share(1.0), "100.0"),
        (facts.share(0.0), "0.0"),
        (facts.share(-0.0301), f"{MINUS}3.0"),
        (facts.share(-0.0003), "just below 0.0"),
        (facts.share(1.0003), "just above 100.0"),
        (facts.share(1 + 1e-15), "100.0"),
        (facts.agreement(96.6), "97%"),
        (facts.agreement(100.0), "100%"),
        (facts.agreement(99.7), "above 99%"),
        (facts.agreement(0.2), "below 1%"),
        (facts.agreement(0.0), "0%"),
        (facts.money(1.0131385), "1.01"),
        (facts.money(1234.5), "1,234.50"),
        (facts.money(0.004), "below 0.01"),
        (facts.money(0.0), "0.00"),
        (facts.exact(0.0), "0"),
        (facts.exact(0.7), "0.7"),
        (facts.exact(1), "1"),
        (facts.exact(0.12345678), "0.12345678"),
        (facts.level(0.95), "95%"),
        (facts.level(0.975), "97.5%"),
        (facts.level(0.57), "57%"),
        (facts.equals("0.94"), "= 0.94"),
        (facts.equals(f"{MINUS}0.31"), f"= {MINUS}0.31"),
        (facts.equals("above 0.99"), "above 0.99"),
    ],
)
def test_a_figure_is_rounded_and_never_onto_a_bound_it_did_not_reach(
    printed: str, expected: str
) -> None:
    assert printed == expected


def test_an_interval_stays_on_one_line() -> None:
    interval = study().coders.alpha.interval
    assert interval is not None
    assert facts.bootstrap(interval) == "[0.90,\u00a00.98]"
    assert facts.between("0.0", "below 0.1") == "[0.0,\u00a0below 0.1]"


def test_counts_take_the_singular_for_one() -> None:
    assert [facts.many(count, "call", "calls") for count in (0, 1, 2033)] == [
        "0 calls",
        "1 call",
        "2,033 calls",
    ]


def test_words_in_a_row() -> None:
    shown = [facts.words(["a", "b", "c"][:count]) for count in (1, 2, 3)]
    assert shown == ["a", "a and b", "a, b and c"]


def test_a_setting_is_written_as_json_with_its_own_letters() -> None:
    assert facts.as_json({"größe": [1, True, None]}) == '{"größe": [1, true, null]}'


def at(text: str) -> datetime:
    return datetime.fromisoformat(text)


@pytest.mark.parametrize(
    ("first", "last", "expected"),
    [
        ("2026-12-02T09:00+00:00", "2026-12-02T17:00+00:00", "on 2 December 2026"),
        ("2026-12-02T09:00+00:00", "2026-12-04T17:00+00:00", "between 2 and 4 December 2026"),
        (
            "2026-11-28T09:00+00:00",
            "2026-12-04T17:00+00:00",
            "between 28 November and 4 December 2026",
        ),
        (
            "2025-12-28T09:00+00:00",
            "2026-01-04T17:00+00:00",
            "between 28 December 2025 and 4 January 2026",
        ),
        # The days are those of UTC, whatever the time zone a record was given in.
        ("2026-12-01T23:30-02:00", "2026-12-03T01:00+02:00", "on 2 December 2026"),
    ],
)
def test_the_days_of_the_first_and_the_last_answer(first: str, last: str, expected: str) -> None:
    assert facts.days(at(first), at(last)) == expected


def test_dates_have_english_months() -> None:
    months = "January February March April May June July August September October November December"
    shown = [facts.day(date(2026, month, 1)).split()[1] for month in range(1, 13)]
    assert " ".join(shown) == months
    assert facts.instant(at("2026-12-02T09:04:05.678+02:00")) == "2 December 2026, 07:04:05 UTC"


@pytest.mark.parametrize(
    ("endpoint", "host", "url"),
    [
        ("https://api.example.org/v1/chat", "api.example.org", "https://api.example.org/v1/chat"),
        ("https://API.example.org:8443/v1", "api.example.org", "https://api.example.org:8443/v1"),
        (
            "https://me:pw@api.example.org/v1?key=x#y",
            "api.example.org",
            "https://api.example.org/v1",
        ),
        ("https://8.8.8.8/v1", "8.8.8.8", "https://8.8.8.8/v1"),
        ("https://[2606:4700::1111]/v1", "2606:4700::1111", "https://[2606:4700::1111]/v1"),
        ("https://[::ffff:8.8.8.8]/v1", "::ffff:8.8.8.8", "https://[::ffff:8.8.8.8]/v1"),
    ],
)
def test_a_public_address_is_printed_without_a_login_or_a_query(
    endpoint: str, host: str, url: str
) -> None:
    assert facts.address(endpoint) == facts.Address(web=True, host=host, url=url)


@pytest.mark.parametrize(
    "host",
    [
        *("localhost", "127.0.0.1", "[::1]", "0.0.0.0", "10.1.2.3", "192.168.1.5", "172.16.0.9"),
        *("169.254.7.7", "100.101.102.103", "[fe80::1]", "[fd00::1]", "[::ffff:192.168.1.5]"),
        *("127.1", "2130706433", "studio", "studio.local", "Studio.LAN", "gpu.internal", "a.corp"),
        *("box.home.arpa", "studio.tail1234.ts.net", "x.localhost", "studio.local."),
    ],
)
def test_a_local_or_private_address_is_not_printed(host: str) -> None:
    assert facts.address(f"http://{host}:8000/v1") == facts.Address(web=True)


@pytest.mark.parametrize(
    "endpoint",
    [
        *("mlx in this process", "/Users/anna/server.sock", "file:///Users/anna", "http://", ""),
        *("x://y.org", "http://a.org:port/v1", "http://[bad/v1"),
    ],
)
def test_an_endpoint_that_is_not_a_web_address_is_not_printed(endpoint: str) -> None:
    assert facts.address(endpoint) == facts.Address(web=False)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("example-model", "example-model"),
        ("example-org/example-model-7b", "example-org/example-model-7b"),
        ("accounts/example/models/example-7b", "accounts/example/models/example-7b"),
        ("hf.co/example/Example-GGUF:Q4_K_M", "hf.co/example/Example-GGUF:Q4_K_M"),
        ("/Users/anna/models/example-7b", "example-7b"),
        ("/Users/anna/models/example-7b/", "example-7b"),
        ("~/models/example.gguf", "example.gguf"),
        ("./example-7b", "example-7b"),
        ("../anna/example-7b", "example-7b"),
        ("C:\\Users\\anna\\example.gguf", "example.gguf"),
        ("C:/Users/anna/example.gguf", "example.gguf"),
        ("anna\\example-7b", "example-7b"),
        ("file:///Users/anna/example-7b", "example-7b"),
        ("anna/models/example.gguf", "example.gguf"),
    ],
)
def test_a_model_named_by_a_path_is_printed_by_its_last_part(name: str, expected: str) -> None:
    assert facts.model_name(name).text == expected


def test_labels_are_quoted_and_a_shared_one_comes_with_its_name() -> None:
    assert shown(NAMES.variable("form")) == '"Form" (form)'
    assert shown(NAMES.variable("tone")) == '"tone"'
    assert shown(NAMES.variable_in_full("tone")) == "tone"
    assert shown(NAMES.variable_in_full("form")) == '"Form" (form)'
    assert shown(NAMES.code("form", "a")) == '"Attack" (a)'
    assert shown(NAMES.code("form", "c")) == '"c"'
    assert shown(NAMES.code("form_2", "a")) == '"Attack"'
    assert shown(NAMES.code_in_full("form_2", "a")) == '"Attack" (a)'
    assert shown(NAMES.code_in_full("form", "c")) == "c"
    assert shown(NAMES.variables(["form_2", "tone"])) == '"Form" (form_2) and "tone"'
    assert NAMES.in_order(["tone", "form", "unknown"]) == ["form", "tone"]


def test_counts_of_units_need_only_the_plural_noun() -> None:
    assert shown(NAMES.count(2000)) == "2,000 comments"
    assert shown(NAMES.count(1)) == "1 of the comments"
    assert shown(NAMES.count(0)) == "0 comments"


def test_a_count_for_each_variable() -> None:
    assert shown(NAMES.each({"tone": 6})) == "6"
    assert shown(NAMES.each({"tone": 1200, "form": 1200})) == "1,200 for each variable"
    assert shown(NAMES.each({"form_2": 6, "tone": 0})) == '6 for "Form" (form_2) and 0 for "tone"'
    many = {f"v{n}": n for n in range(6)}
    assert shown(NAMES.each(many)) == "0 to 5, depending on the variable"
    five = facts.Names(many_variables(5), "comments").each({f"v{n}": n for n in range(5)})
    assert shown(five) == '0 for "V0", 1 for "V1", 2 for "V2", 3 for "V3" and 4 for "V4"'


def test_a_count_for_each_variable_that_says_what_is_counted() -> None:
    def named(counts: dict[str, int]) -> str:
        return shown(NAMES.each(counts, noun=True))

    assert named({"tone": 6}) == "6 comments"
    assert named({"tone": 1}) == "1 of the comments"
    assert named({"tone": 6, "form": 6}) == "6 comments for each variable"
    assert named({"tone": 6, "form_2": 2}) == '6 comments for "tone" and 2 for "Form" (form_2)'
    assert named({f"v{n}": n for n in range(6)}) == "0 to 5 comments, depending on the variable"


def test_coders_are_named_with_the_model_last() -> None:
    assert shown(NAMES.coders(["anna", "ben"])) == "anna and ben"
    assert shown(NAMES.coders(["anna", "model", "zoe"])) == "anna, zoe and the model"
    assert shown(NAMES.coders(["gpt", "zoe"], {"gpt", "model"})) == "zoe and gpt"


def test_versions_are_named_with_their_parts_when_they_differ() -> None:
    same = [("coding", "0.1.0"), ("agreement", "0.1.0")]
    assert shown(facts.versions(same)) == "0.1.0"
    three = [*same, ("agreement", "0.1.1"), ("prevalence", "0.1.1"), ("prevalence", "0.1.1")]
    assert (
        shown(facts.versions(three))
        == "0.1.0 (coding, agreement) and 0.1.1 (agreement, prevalence)"
    )


def test_a_count_at_the_start_of_a_sentence_is_never_a_figure() -> None:
    assert [facts.starting(count) for count in (1, 6, 9)] == ["One", "Six", "Nine"]
    assert [facts.starting(count) for count in (10, 2031)] == ["In all, 10", "In all, 2,031"]


def test_a_hash_is_shortened_to_12_digits() -> None:
    digest = "sha256:" + "0123456789abcdef" * 4
    assert facts.short_hash(digest) == Hash("sha256:0123456789ab")


def test_given_text_is_never_read_as_the_packages_own_words() -> None:
    assert NAMES.coders(["*anna*"]) == (Given("*anna*"),)


def test_the_names_a_server_gave_are_counted() -> None:
    answers = [response(model=name) for name in ("a", "b", "a")]
    answers += [answers[0].model_copy(update={"model": name}) for name in (None, "")]
    assert facts.served(answers) == {Code("a"): 2, Code("b"): 1, None: 2}
    # Two folders that hold the same model are one name in print.
    answers = [response(model=name) for name in ("/x/m-7b", "/y/m-7b")]
    assert facts.served(answers) == {Code("m-7b"): 2}


# A run -----------------------------------------------------------------------------------------


def test_one_answer_for_several_variables_is_counted_once() -> None:
    run = study().run
    coding = facts.Coding.of(run)
    assert run.recipe == "per_unit" and len(run.results) == 4000
    assert (len(coding.requests), len(coding.answers), coding.units) == (2000, 2031, 2000)
    assert (coding.asked_again, coding.most_asks) == (31, 2)
    assert coding.variables == (FORM, SEVERITY)
    assert coding.codes == {FORM: 2000, SEVERITY: 2000} and coding.missing == {SEVERITY: 3}
    assert (coding.scripted, coding.batch_ids, coding.rules) == (0, 0, {})
    assert coding.expected_calls == 2031


def two_requests_per_unit() -> CodingRun:
    """Two texts, and one request for each variable. The second text's tone is asked three times
    and stays without a code."""
    codebook = parse_codebook(AGREEMENT)
    given = ['{"code": "positive"}', '{"code": "none"}', *["?"] * 3, '{"code": "mild"}']
    return code(codebook, ["One.", "Two."], backend=Server(given), attempts=3)


def test_with_one_request_per_variable_each_result_has_its_own_answers() -> None:
    coding = facts.Coding.of(two_requests_per_unit())
    assert (len(coding.requests), len(coding.answers), coding.units) == (4, 6, 2)
    assert (coding.asked_again, coding.most_asks) == (1, 3)
    assert coding.variables == ("tone", "severity") and coding.missing == {"tone": 1}


def test_a_run_without_results_has_no_answers() -> None:
    coding = facts.Coding.of(study().run.model_copy(update={"results": ()}))
    assert (coding.requests, coding.answers, coding.units, coding.most_asks) == ((), (), 0, 0)
    assert coding.variables == (FORM, SEVERITY)
    assert coding.groups == () and coding.models == {}


def test_the_rules_across_variables_are_those_of_the_prompt() -> None:
    rule = Rule(
        text="Severity is none if and only if the form is none.",
        variables=(FORM, SEVERITY),
        check=lambda codes: (codes[FORM] == "none") == (codes[SEVERITY] == "none"),
    )
    server = Server([answer("none")])
    run = code(CODEBOOK, ["One."], backend=server, recipe="per_unit", rules=[rule])
    assert facts.Coding.of(run).rules == {rule.text: (FORM, SEVERITY)}


def test_answers_are_grouped_by_every_setting_and_by_the_model_asked_for() -> None:
    run = two_requests_per_unit()
    assert len(facts.Coding.of(run).groups) == 1
    other = PARAMETERS.model_copy(update={"seed": 8, "model": "other"})
    mixed = with_answers(run, lambda number, _: {"parameters": other} if number > 3 else {})
    groups = facts.Coding.of(mixed).groups
    assert [(group.parameters.seed, len(group.answers)) for group in groups] == [(7, 4), (8, 2)]
    models = facts.Coding.of(mixed).models
    assert {name: len(answers) for name, answers in models.items()} == {
        "example-model": 4,
        "other": 2,
    }


def test_a_test_backend_and_batches_are_recognized() -> None:
    fake = FakeBackend(lambda _: '{"code": "none"}')
    run = code(CODEBOOK, ["One.", "Two."], backend=fake)
    assert facts.Coding.of(run).scripted == 4
    batched = with_answers(study().run, lambda number, _: {"batch_id": f"b{number % 2}"})
    assert facts.Coding.of(batched).batch_ids == 2


def test_the_earlier_answers_of_failed_batch_requests_are_expected_in_the_ledger() -> None:
    failed = [
        BatchFailure(
            unit=unit,
            variable=f"{FORM}+{SEVERITY}",
            ask=ask,
            batch_id="b",
            custom_id="a",
            reason="expired",
        )
        for unit, ask in (("x", 1), ("y", 2))
    ]
    run = BatchRun(run=study().run, batches=(), failed=tuple(failed), submitted=0, state="s")
    coding = facts.Coding.of(run)
    assert coding.run is study().run and coding.batch is run
    assert coding.expected_calls == 2032


# Results in groups -----------------------------------------------------------------------------


def codes_of(*rows: tuple[str, str, str, str]):
    """Codes of the codebook of two variables, from units, coders, variables and values."""
    columns = ("unit", "coder", "variable", "value")
    found = [dict(zip(columns, row, strict=True)) for row in rows]
    return read_codes(parse_codebook(AGREEMENT), found)


def test_agreement_results_with_the_same_coders_make_one_comparison() -> None:
    codebook = parse_codebook(AGREEMENT)
    codes = codes_of(
        ("1", "anna", "tone", "positive"),
        ("1", "ben", "tone", "positive"),
        ("2", "anna", "tone", "neutral"),
        ("2", "ben", "tone", "negative"),
        ("1", "anna", "severity", "none"),
        ("1", "ben", "severity", "mild"),
        ("2", "carl", "severity", "mild"),
    )
    both = codebook_reliability(codebook, codes, coders=["anna", "ben"], resamples=0)
    all_three = variable_reliability(codebook, codes, "severity", resamples=0)
    again = variable_reliability(codebook, codes, "tone", coders=["ben", "anna"], resamples=0)
    found = facts.comparisons([*both.variables, all_three, again])
    assert [(each.coders, [r.variable for r in each.results]) for each in found] == [
        (("anna", "ben"), ["tone", "severity"]),
        (("anna", "ben", "carl"), ["severity"]),
        (("anna", "ben"), ["tone"]),
    ]


def test_prevalence_results_made_in_the_same_way_make_one_group() -> None:
    codebook = parse_codebook(AGREEMENT)
    rows = []
    for number in range(20):
        tone = "positive" if number % 2 else "negative"
        rows.append((str(number), "model", "tone", tone))
        rows.append((str(number), "model", "severity", "mild" if number % 3 else "none"))
        if number < 10:
            rows += [(str(number), who, "tone", tone) for who in ("anna", "ben")]
    codes = codes_of(*rows)

    def result(variable: str = "tone", **settings: object):
        chosen = {"gold": "anna"} | settings
        return variable_prevalence(codebook, codes, variable, **chosen)

    tuned, severity = result(), result("severity")
    others = [
        result(gold=["anna", "ben"]),
        result(gold_rule="anna decides"),
        result(model_weight=0),
        result(model_weight=1),
        result(confidence=0.9),
        result(strata={str(number): "a" for number in range(20)}),
    ]
    groups = facts.estimates([tuned, others[0], severity, *others[1:], tuned])
    assert [len(group.results) for group in groups] == [2, 1, 1, 1, 1, 1, 1, 1]
    first = groups[0]
    assert first.first is tuned and first.results == (tuned, severity)
    # No gold coder coded severity, so its shares are not defined.
    assert first.defined == (tuned,)
    assert first.few == (("tone", "positive"), ("tone", "neutral"), ("tone", "negative"))
    # Two weights make two groups, for different variables too.
    for one, other in ((None, 1), (0.5, 1)):
        pair = [result(model_weight=one), result("severity", model_weight=other)]
        assert len(facts.estimates(pair)) == 2


def records(**inputs: object) -> facts.Records:
    return facts.Records(facts.Names(CODEBOOK, "comments"), **inputs)


def whole_study() -> facts.Records:
    of = study()
    return records(
        coding=facts.Coding.of(of.run),
        ledger=of.ledger,
        comparisons=facts.comparisons([of.coders, of.model]),
        estimates=facts.estimates([of.prevalence]),
    )


def test_the_coded_variables_come_from_every_record_of_the_model() -> None:
    of = study()
    assert records().coded == []
    assert records(coding=facts.Coding.of(of.run)).coded == [FORM, SEVERITY]
    assert records(ledger=of.ledger).coded == [FORM, SEVERITY]
    assert records(estimates=facts.estimates([of.prevalence])).coded == [FORM]
    assert records(comparisons=facts.comparisons([of.coders])).coded == []


def test_the_names_that_stand_for_a_model() -> None:
    renamed = study().prevalence.model_copy(update={"model": "gpt"})
    assert records().models == {"model"}
    assert records(estimates=facts.estimates([renamed])).models == {"model", "gpt"}


def test_a_run_is_scripted_when_every_answer_is() -> None:
    run = study().run
    fake = with_settings(run, endpoint="fake")
    assert not records().scripted and not records(coding=facts.Coding.of(run)).scripted
    assert records(coding=facts.Coding.of(fake)).scripted
    single = fake.model_copy(update={"results": fake.results[:1]})
    assert records(coding=facts.Coding.of(single)).scripted
    empty = run.model_copy(update={"results": ()})
    assert not records(coding=facts.Coding.of(empty)).scripted
    one = with_answers(
        run,
        lambda number, each: (
            {}
            if number
            else {"parameters": each.parameters.model_copy(update={"endpoint": "fake"})}
        ),
    )
    assert facts.Coding.of(one).scripted == 1
    assert not records(coding=facts.Coding.of(one)).scripted


def test_the_tables_are_numbered_in_their_order() -> None:
    tables = facts.Tables(whole_study())
    places = [("settings", 0), ("missing", 0), ("agreement", 0), ("shares 0", 0)]
    places += [("agreement", 1), ("shares 1", 0), ("prevalence", 0), ("units", 0), ("strata", 0)]
    places += [("calls", 0)]
    assert len(tables) == 10
    assert [tables.title(*place) for place in places] == [f"Table S{n}" for n in range(1, 11)]
    assert tables.number("prevalence") == "Table\u00a0S7"
    assert tables.every("settings") == "Table\u00a0S1"
    assert tables.every("agreement") == "Tables\u00a0S3 and S5"


def test_each_group_of_settings_and_every_six_coders_have_a_table_of_their_own() -> None:
    of = study()
    mixed = with_answers(
        of.run,
        lambda number, each: {
            "parameters": each.parameters.model_copy(update={"seed": number % 3})
        },
    )
    seven = of.coders.model_copy(update={"coders": tuple("abcdefg")})
    tables = facts.Tables(
        records(coding=facts.Coding.of(mixed), comparisons=facts.comparisons([seven, of.coders]))
    )
    assert tables.every("settings") == "Tables\u00a0S1 to\u00a0S3"
    assert tables.every("shares 0") == "Tables\u00a0S6 and S7"
    assert [tables.title("agreement", n) for n in (0, 1)] == ["Table S5", "Table S8"]
    assert len(tables) == 9
    # Without a run there is still a table for the codebook.
    assert len(facts.Tables(records())) == 1
