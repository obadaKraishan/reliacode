"""The sentences of a methods text: what each one says, and when. Every text is read in both
formats, which must say the same words. The figures come from the invented study in
methods_case.py."""

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import reliacode
from helpers import AGREEMENT, EXAMPLES, FakeBatchAPI, FakeClock, matrix_rows, one_variable
from markup_tools import same_words
from methods_case import (
    CODEBOOK,
    FORM,
    PRICES,
    SEVERITY,
    START,
    Server,
    answer,
    study,
    with_answers,
    with_settings,
)
from reliacode import (
    AnthropicBackend,
    BatchRun,
    Codebook,
    CodebookPrevalence,
    Codes,
    CodingRun,
    FakeBackend,
    Ledger,
    LedgerEntry,
    LedgerSummary,
    ModelPrice,
    PriceTable,
    Response,
    Rule,
    VariableReliability,
    _methods_text,
    code,
    code_in_batches,
    codebook_prevalence,
    codebook_reliability,
    load_codebook,
    parse_codebook,
    prevalence,
    read_codes,
    read_ledger,
    summarize,
)
from reliacode._methods_facts import Coding
from reliacode.methods import methods_text
from reliacode.reliability import METHOD, Agreement, Interval

NEWS = load_codebook(EXAMPLES / "news_frames.yaml")
TITLE = '"Incivility in reader comments (example)" (version 0.1, sha256:0a56109f1da2)'


def text_of(codebook: Codebook = CODEBOOK, units: str = "comments", **inputs: object) -> str:
    """The text in Markdown, once the LaTeX is found to say the same words."""
    made = methods_text(codebook, units=units, **inputs)
    same_words(made.text_markdown, made.text_latex)
    return made.text_markdown.removesuffix("\n")


def study_run(**changes: object) -> CodingRun:
    return study().run.model_copy(update=changes)


def small(
    answers: list[str], codebook: Codebook = CODEBOOK, backend: object = None, **settings: object
) -> CodingRun:
    """A run of a few invented texts. Each answer that cannot be used is asked again."""
    settings.setdefault("texts", {"t1": "One.", "t2": "Two."})
    settings.setdefault("recipe", "per_unit")
    return code(codebook, backend=backend or Server(answers), **settings)


def many_variables(count: int) -> Codebook:
    """A codebook with the variables v0, v1 and so on, labeled "V0", "V1" and so on."""
    lines = ["name: many", "variables:"]
    for number in range(count):
        lines += [f"  - name: v{number}", f"    label: V{number}", "    definition: Invented."]
        lines += ["    categories:"]
        lines += [f"      - {{code: {code}, definition: Invented.}}" for code in ("a", "b")]
    return parse_codebook("\n".join(lines))


# The coding ------------------------------------------------------------------------------------


def test_the_coding_paragraph() -> None:
    of = study()
    assert text_of(run=of.run, ledger=of.ledger).startswith(
        "The model `example-model`, which the server named `example-model-2026-10`, coded 2,000 "
        f"comments for the 2 variables of the codebook {TITLE} between 2 and 4 December 2026 "
        "(UTC). Each request held one of the comments, asked for all the variables and went to "
        "api.example.org, with temperature 0, seed 7, at most 200 output tokens and a JSON Schema "
        "for the answer (prompt sha256:800190f91c21). Each answer was checked against the "
        "codebook's codes: 31 of the 2,000 first answers could not be used as they were and the "
        "model was asked once more, and 3 of the 4,000 codes are missing. The coding took 2,033 "
        "calls with 1,903,211 input and 41,022 output tokens, and cost 1.01 USD at the prices "
        "read on 19 November 2026. The tokens and the cost leave out 2 failed calls, which could "
        "not be counted."
    )


def test_without_a_ledger_the_calls_the_tokens_and_the_cost_are_said_to_be_missing() -> None:
    text = text_of(run=study().run)
    assert "The numbers of calls and tokens and the cost were not given." in text
    assert "The coding took" not in text


def served_as(*names: str | None) -> CodingRun:
    """The study's run, with these names from the server for its first answers, in turn, and the
    first of them for all the others."""
    return with_answers(
        study().run,
        lambda number, _: {"model": names[number] if number < len(names) else names[0]},
    )


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["example-model"], "The model `example-model` coded 2,000"),
        ([None], "The model `example-model`, whose name the server did not return, coded 2,000"),
        (
            ["a", "b", "b"],
            "The model `example-model`, which the server named `a` in 2,029 answers and `b` in 2, "
            "coded 2,000",
        ),
        (
            ["a", "b", None],
            "The model `example-model`, which the server named `a` in 2,029 answers and `b` in 1 "
            "and left unnamed in 1, coded 2,000",
        ),
        (
            ["a", None],
            "The model `example-model`, which the server named `a` in 2,030 answers and left "
            "unnamed in 1, coded 2,000",
        ),
        (
            ["a", "b", "c", "d", "e", "f"],
            "The model `example-model`, which the server gave 6 names (Table S1), coded 2,000",
        ),
        (["/Users/x/models/example-model"], "The model `example-model` coded 2,000"),
    ],
)
def test_the_names_the_server_gave_the_model(names: list[str | None], expected: str) -> None:
    assert text_of(run=served_as(*names)).startswith(expected)


def test_a_model_named_by_a_folder_is_printed_by_its_last_part() -> None:
    path = "/Users/x/models/example-7b"
    run = with_answers(with_settings(study().run, model=path), lambda *_: {"model": path})
    text = text_of(run=run)
    assert text.startswith("The model `example-7b` coded 2,000 comments")
    assert "Users" not in text


def test_several_models_in_one_run() -> None:
    def other(number: int, each: Response) -> dict[str, object]:
        if number:
            return {}
        return {"parameters": each.parameters.model_copy(update={"model": "b"}), "model": "b"}

    assert text_of(run=with_answers(study().run, other)).startswith(
        "The models `b` (1 answer) and `example-model` (2,030 answers, named "
        "`example-model-2026-10` by the server) coded 2,000 comments"
    )
    many = with_answers(
        study().run,
        lambda number, each: {
            "parameters": each.parameters.model_copy(update={"model": f"m{number % 6}"})
        },
    )
    assert text_of(run=many).startswith("6 models (Tables S1 to S6) coded 2,000 comments")


def test_the_variables_that_were_coded_and_the_codebook() -> None:
    one_of_two = small(['{"severity": "mild"}'] * 2, variables="severity")
    assert f"coded 2 comments for 1 of the 2 variables of the codebook {TITLE} on" in text_of(
        run=one_of_two
    )
    plain = parse_codebook(one_variable(["yes", "no"]))
    text = text_of(plain, run=small(['{"v": "yes"}'] * 2, plain))
    digest = plain.content_hash()[:19]
    assert (
        f'the one variable of the codebook "one-variable" (no version given, {digest}) on' in text
    )
    three = parse_codebook(
        AGREEMENT + "  - name: extra\n    definition: Invented.\n    categories:\n"
        "      - {code: a, definition: Invented.}\n      - {code: b, definition: Invented.}\n"
    )
    chosen = small(['{"tone": "neutral", "extra": "a"}'] * 2, three, variables=["tone", "extra"])
    text = text_of(three, run=chosen)
    assert "for 2 of the 3 variables of" in text
    assert "asked for all of these variables and went to" in text


def test_one_text_needs_only_the_plural_noun() -> None:
    text = text_of(run=small([answer("none")], texts=["One."]))
    assert "coded 1 of the comments for the 2 variables" in text
    assert "Each answer was checked against the codebook's codes: every first answer" in text


def test_units_are_called_units_when_no_noun_is_given() -> None:
    text = methods_text(CODEBOOK, run=study().run).text_markdown
    assert "coded 2,000 units for" in text and "held one of the units," in text


@pytest.mark.parametrize(
    ("last", "expected"),
    [
        (datetime(2026, 12, 2, 23, 59, 59, tzinfo=timezone.utc), "on 2 December 2026 (UTC)."),
        (
            datetime(2027, 1, 4, tzinfo=timezone.utc),
            "between 2 December 2026 and 4 January 2027 (UTC).",
        ),
    ],
)
def test_the_days_come_from_the_answers_own_times(last: datetime, expected: str) -> None:
    # A run's own times are those of the last call only, and the days are not taken from them.
    run = study_run(started_at=last + timedelta(days=90), finished_at=last + timedelta(days=91))
    run = with_answers(run, lambda number, _: {"created_at": last if number == 700 else START})
    assert expected in text_of(run=run)


def test_one_request_for_each_variable() -> None:
    answers = ['{"code": "none"}'] * 4
    run = small(answers, recipe="per_variable")
    hashes = [prompt.hash[:19] for prompt in run.prompts]
    assert (
        "Each request held one of the comments, asked for one variable and went to "
        "api.example.org, with temperature 0, seed 7, at most 200 output tokens and a JSON Schema "
        f'for the answer (prompts {hashes[0]} for "Main form of incivility" and {hashes[1]} for '
        '"Severity"). Each answer was checked against the codebook\'s codes: every first answer '
        "could be used, and no code is missing."
    ) in text_of(run=run)


def test_the_hashes_of_more_than_five_prompts_are_in_the_table() -> None:
    codebook = many_variables(6)
    run = small(['{"code": "a"}'] * 6, codebook, recipe="per_variable", texts=["One."])
    text = text_of(codebook, run=run)
    assert "a JSON Schema for the answer (the prompts' hashes are in Table S1)." in text
    assert "sha256:" not in text.replace(codebook.content_hash()[:19], "")


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("http://localhost:11434/v1/chat/completions", "went to a local server, with"),
        ("http://192.168.1.20:8000/v1/chat/completions", "went to a local server, with"),
        ("http://studio.local/v1", "went to a local server, with"),
        ("mlx in this process", "went to a server whose endpoint is not a web address, with"),
    ],
)
def test_a_local_or_private_address_is_not_printed(endpoint: str, expected: str) -> None:
    text = text_of(run=with_settings(study().run, endpoint=endpoint))
    assert expected in text
    assert endpoint not in text


def test_no_temperature_was_sent() -> None:
    text = text_of(run=with_settings(study().run, temperature=None))
    assert (
        "went to api.example.org, with seed 7, at most 200 output tokens and a JSON Schema for the "
        "answer (prompt sha256:800190f91c21); no temperature was sent."
    ) in text
    bare = with_settings(
        study().run, temperature=None, seed=None, max_tokens=None, structured_output=False
    )
    assert (
        "asked for all the variables and went to api.example.org (prompt sha256:800190f91c21); no "
        "temperature was sent."
    ) in text_of(run=bare)


def test_every_other_setting_is_named_with_its_value() -> None:
    run = with_settings(
        study().run,
        temperature=0.25,
        max_tokens=1,
        effort="low",
        thinking={"type": "disabled"},
        extra_body={"reasoning_effort": "low"},
        api_version="2023-06-01",
        cache="1h",
    )
    text = text_of(run=run)
    assert (
        "with temperature 0.25, seed 7, at most 1 output token, a JSON Schema for the answer, "
        'effort `low`, the thinking setting `{"type": "disabled"}`, the extra request field '
        '`{"reasoning_effort": "low"}` and API version 2023-06-01 (prompt'
    ) in text
    assert "cache" not in text


def test_a_long_setting_is_left_to_the_supplement() -> None:
    fields = {"options": {"a": "x" * 60}, "top_p": 0.9}
    text = text_of(run=with_settings(study().run, extra_body=fields))
    assert "and the extra request fields given in the supplement (prompt" in text
    assert "xxx" not in text


def test_settings_that_differ_between_requests_are_named_and_left_to_the_tables() -> None:
    def warmer(number: int, each: Response) -> dict[str, object]:
        changed = {"temperature": 0.5} if number > 1000 else {}
        return {"parameters": each.parameters.model_copy(update=changed)}

    text = text_of(run=with_answers(study().run, warmer))
    assert (
        "went to api.example.org, with seed 7, at most 200 output tokens and a JSON Schema for the "
        "answer (prompt sha256:800190f91c21). The temperature differed between requests (Tables "
        "S1 and S2)."
    ) in text
    assert "no temperature" not in text

    def elsewhere(number: int, each: Response) -> dict[str, object]:
        changed = {"endpoint": "http://localhost:1/v1", "seed": 8} if number % 3 == 0 else {}
        changed |= {"max_tokens": None} if number % 3 == 1 else {}
        return {"parameters": each.parameters.model_copy(update=changed)}

    text = text_of(run=with_answers(study().run, elsewhere))
    assert (
        "Each request held one of the comments and asked for all the variables, with temperature 0 "
        "and a JSON Schema for the answer (prompt sha256:800190f91c21). The server, the seed and "
        "the limit on output tokens differed between requests (Tables S1 to S3)."
    ) in text


@pytest.mark.parametrize(
    ("answers", "attempts", "expected"),
    [
        (
            [answer("none"), answer("lying")],
            2,
            "every first answer could be used, and no code is missing.",
        ),
        (
            ["?", answer("none"), answer("lying")],
            2,
            "1 of the 2 first answers could not be used as it was and the model was asked once "
            "more, and no code is missing.",
        ),
        (
            ["?", answer("none", "unclear"), answer("lying")],
            2,
            "1 of the 2 first answers could not be used as it was and the model was asked once "
            "more, and 1 of the 4 codes is missing.",
        ),
        (
            ["?", "?", "?", "?", answer("lying")],
            3,
            "2 of the 2 first answers could not be used as they were and the model was asked "
            "again, up to 2 times, and 2 of the 4 codes are missing.",
        ),
        (
            [answer("none", "unclear"), "?"],
            1,
            "3 of the 4 codes are missing, and no second answer was asked for.",
        ),
    ],
)
def test_second_asks_and_missing_codes(answers: list[str], attempts: int, expected: str) -> None:
    text = text_of(run=small(answers, attempts=attempts))
    assert f"Each answer was checked against the codebook's codes: {expected}" in text


def test_rules_across_variables_are_part_of_the_check() -> None:
    rules = [
        Rule(text=f"Rule {n}.", variables=(FORM, SEVERITY), check=lambda codes: True)
        for n in (1, 2)
    ]
    for count, shown in ((1, "1 rule"), (2, "2 rules")):
        text = text_of(run=small([answer("none")] * 2, rules=rules[:count]))
        assert f"checked against the codebook's codes and {shown} across variables: every" in text


def test_a_number_of_units_that_differs_by_variable_is_said() -> None:
    # As when a budget stops a run between two variables of a text.
    run = small(['{"code": "none"}'] * 4, recipe="per_variable")
    text = text_of(run=run.model_copy(update={"results": run.results[:3]}))
    assert (
        "coded 2 comments for the 2 variables" in text
        and 'The number of comments with a result differs by variable: 2 for "Main form of '
        'incivility" and 1 for "Severity".'
        in text
    )


# A test backend


def test_a_test_backend_is_said_to_be_no_model() -> None:
    backend = FakeBackend(["?", answer("none"), answer("lying")], tokens=(40, 6))
    run = with_answers(small([], backend=backend), lambda *_: {"created_at": START})
    lines = [entry(each) for each in Coding.of(run).answers]
    assert text_of(run=run, ledger=summarize(lines)).startswith(
        "A test backend gave scripted answers for 2 comments and the 2 variables of the codebook "
        f"{TITLE} on 2 December 2026 (UTC), so no model was used. Each request held one of the "
        "comments and asked for all the variables (prompt sha256:800190f91c21). Each answer was "
        "checked against the codebook's codes: 1 of the 2 first answers could not be used as it "
        "was and the test backend was asked once more, and no code is missing. The test took 3 "
        "calls with 120 input and 18 output tokens. No prices were given, so no cost is reported."
    )


def test_answers_from_a_test_backend_among_others_are_counted() -> None:
    def fake(number: int, each: Response) -> dict[str, object]:
        changed = {"endpoint": "fake"} if number < 2 else {}
        return {"parameters": each.parameters.model_copy(update=changed)}

    text = text_of(run=with_answers(study().run, fake))
    assert "(UTC). 2 of the 2,031 answers are scripted answers from a test backend, not a" in text
    assert "The server differed between requests (Tables S1 and S2)." in text


# Batches


def batch_run(folder: Path, answer_to: object, **settings: object) -> BatchRun:
    """A run of the news codebook through a mock of the Message Batches API."""
    api, clock = FakeBatchAPI(answer_to), FakeClock()
    backend = AnthropicBackend(
        "claude-test-model",
        api_key_env="RELIACODE_TEST_ANTHROPIC_KEY",
        transport=api.transport,
        sleep=clock.sleep,
        clock=clock,
    )
    return code_in_batches(
        NEWS,
        {"n1": "One.", "n2": "Two."},
        backend=backend,
        state=folder / "state.json",
        report=lambda _: None,
        **settings,
    )


@pytest.fixture
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RELIACODE_TEST_ANTHROPIC_KEY", "not-a-real-key")


def frames(custom_id: str, params: dict) -> str:
    """The second text's second variable needs a second ask."""
    frame = "Variable: dominant_frame" in str(params["system"])
    if custom_id == "a1-t4":
        return "?"
    return '{"code": "economic"}' if frame else '{"code": "government"}'


@pytest.mark.usefixtures("key")
def test_a_run_through_batches(tmp_path: Path) -> None:
    made = batch_run(tmp_path, frames)
    text = text_of(NEWS, units="articles", run=made)
    assert text.startswith("The model `claude-test-model` coded 2 articles for the 2 variables of")
    assert " on 25 November 2026 (UTC). " in text  # the day the batches ended
    assert (
        "The requests went as 2 batches through the Message Batches API; an answer's day is the "
        "day its batch ended. Each answer was checked"
    ) in text
    # The run alone holds the answers' batches, but not the requests that got no answer.
    text = text_of(NEWS, units="articles", run=made.run)
    assert (
        "The answers came from 2 batches of the Message Batches API; an answer's day is the day "
        "its batch ended, and requests that got no answer are not in the run given. Each answer"
    ) in text
    some = with_answers(made.run, lambda number, _: {} if number else {"batch_id": None})
    assert "4 of the 5 answers came from 2 batches of" in text_of(NEWS, run=some)


@pytest.mark.usefixtures("key")
def test_batch_requests_that_got_no_answer_are_counted_by_reason(tmp_path: Path) -> None:
    ends = {
        "a1-t1": {"type": "expired"},
        "a1-t2": {"type": "errored", "error": {"type": "error", "error": {"type": "x"}}},
        "a1-t3": {"type": "expired"},
    }
    made = batch_run(tmp_path, lambda custom_id, params: ends.get(custom_id, frames("", params)))
    assert len(made.failed) == 3 and len(made.run.results) == 1
    text = text_of(NEWS, units="articles", run=made)
    assert (
        "The requests went as 1 batch through the Message Batches API; an answer's day is the day "
        "its batch ended. 3 requests got no usable answer: 2 expired and 1 failed with an error. "
        "The codes they asked for are not counted here. Each answer was checked"
    ) in text
    one = made.model_copy(update={"failed": made.failed[:1]})
    assert (
        "1 request got no usable answer: 1 expired. The codes it asked for are not counted here."
    ) in text_of(NEWS, run=one)
    reasons = ("canceled", "missing", "unexpected_answer")
    others = [
        failure.model_copy(update={"reason": reason})
        for failure, reason in zip(made.failed, reasons, strict=True)
    ]
    assert (
        "3 requests got no usable answer: 1 was canceled, 1 got something other than a message and "
        "1 was not in the results."
    ) in text_of(NEWS, run=made.model_copy(update={"failed": tuple(others)}))


@pytest.mark.usefixtures("key")
def test_a_run_whose_every_request_failed(tmp_path: Path) -> None:
    made = batch_run(tmp_path, lambda *_: {"type": "canceled"})
    text = text_of(NEWS, run=made)
    assert text.startswith('The run holds no codes for the codebook "')
    assert (
        "), so its model and settings are not known. 4 requests got no usable answer: 4 were "
        "canceled. The codes they asked for are not counted here. The numbers of calls"
    ) in text


# Calls, tokens and cost


def entry(each: Response, **changes: object) -> LedgerEntry:
    """A ledger line for an answer to the study's prompt."""
    run = study().run
    line = LedgerEntry.from_response(
        each,
        outcome="answered",
        variable=f"{FORM}+{SEVERITY}",
        codebook_hash=run.codebook_hash,
        prompt_hash=run.prompts[0].hash,
        text="Invented.",
    )
    return line.model_copy(update=changes)


def ledger_with(count: int, **changes: object) -> LedgerSummary:
    """The study's ledger, with its first answered calls changed."""
    lines = list(study().entries)
    first = [number for number, line in enumerate(lines) if line.outcome != "failed"][:count]
    for number in first:
        lines[number] = lines[number].model_copy(update=changes)
    return summarize(lines, PRICES)


NO_TOKENS = {"prompt_tokens": None, "completion_tokens": None, "token_source": None}
TOOK = "The coding took 2,033 calls with 1,903,211 input and 41,022 output tokens"


def priced(input_per_million: float, output_per_million: float = 0.0) -> PriceTable:
    price = ModelPrice(input_per_million=input_per_million, output_per_million=output_per_million)
    return PRICES.model_copy(update={"prices": {"example-model": price}})


@pytest.mark.parametrize(
    ("prices", "expected"),
    [
        (None, f"{TOOK}. No prices were given, so no cost is reported. The tokens leave out 2"),
        (
            PRICES.model_copy(update={"prices": {"other": PRICES.prices["example-model"]}}),
            f"{TOOK}. None of the calls could be priced, so no cost is reported. The tokens leave "
            "out 2 failed calls, which could not be counted.",
        ),
        (priced(0.0), f"{TOOK}, and cost 0.00 USD at the prices read on 19 November 2026."),
        (priced(0.001), f"{TOOK}, and cost below 0.01 USD at the prices read on 19 November"),
        (priced(5001), f"{TOOK}, and cost 9,517.96 USD at the prices read on 19 November 2026."),
        (
            PRICES.model_copy(update={"currency": "EUR & co"}),
            rf"{TOOK}, and cost 1.01 EUR \& co at the prices read on 19 November 2026.",
        ),
    ],
)
def test_the_cost_at_different_prices(prices: PriceTable | None, expected: str) -> None:
    assert expected in text_of(run=study().run, ledger=summarize(study().entries, prices))


@pytest.mark.parametrize(
    ("ledger", "expected"),
    [
        (
            lambda: ledger_with(3, **NO_TOKENS),
            "The tokens and the cost leave out 5 calls that could not be counted, 2 of them "
            "failed.",
        ),
        (
            lambda: ledger_with(10, model_requested="other", model_returned="other"),
            "The tokens leave out 2 failed calls, which could not be counted, and the cost leaves "
            "out 12 calls, which could not be counted or priced.",
        ),
    ],
)
def test_the_calls_that_the_tokens_or_the_cost_leave_out(ledger: object, expected: str) -> None:
    # Without the run, whose model the changed lines do not name.
    assert expected in text_of(ledger=ledger())


def test_calls_are_left_out_for_other_reasons_than_failing() -> None:
    lines = [line for line in study().entries if line.outcome != "failed"]
    assert "leave out" not in text_of(run=study().run, ledger=summarize(lines, PRICES))
    bare = [line.model_copy(update=NO_TOKENS) for line in lines[:1]] + lines[1:]
    assert (
        "The tokens and the cost leave out 1 call whose tokens the server did not report."
    ) in text_of(run=study().run, ledger=summarize(bare, PRICES))
    other = [line.model_copy(update={"model_requested": "x"}) for line in lines[:4]] + lines[4:]
    assert "The cost leaves out 4 calls, which could not be priced." in text_of(
        ledger=summarize(other, PRICES)
    )


def test_calls_without_any_token_counts() -> None:
    lines = [line.model_copy(update=NO_TOKENS) for line in study().entries]
    expected = "None of them has token counts, so no tokens or cost are reported."
    text = text_of(run=study().run, ledger=summarize(lines, PRICES))
    assert f"The coding took 2,033 calls. {expected}\n" in text
    one = text_of(ledger=summarize(lines[-1:]))
    assert "The coding took 1 call. It has no token counts, so no tokens or cost are" in one


def test_a_ledger_that_covers_more_or_less_than_the_run_says_so() -> None:
    lines = study().entries
    more = summarize([*lines, *lines[-100:]], PRICES)
    assert (
        "The ledger holds 2,131 answered calls and the run 2,031 answers, so these figures also "
        "cover calls outside the run."
    ) in text_of(run=study().run, ledger=more)
    less = summarize(lines[:3], PRICES)
    text = text_of(run=study().run, ledger=less)
    assert "The coding took 3 calls with 938 input and 21 output tokens" in text
    assert (
        "The ledger holds 1 answered call and the run 2,031 answers, so these figures do not cover "
        "the whole run."
    ) in text


@pytest.mark.usefixtures("key")
def test_the_first_answers_of_failed_second_asks_belong_to_the_run(tmp_path: Path) -> None:
    def ends(custom_id: str, params: dict) -> object:
        return {"type": "expired"} if custom_id == "a2-t4" else frames(custom_id, params)

    ledger = Ledger(tmp_path / "ledger.jsonl")
    made = batch_run(tmp_path, ends, ledger=ledger)
    assert (len(made.run.results), [each.ask for each in made.failed]) == (3, [2])
    text = text_of(NEWS, run=made, ledger=ledger.summary())
    assert "The ledger holds" not in text
    less = summarize(ledger.entries()[1:])
    assert (
        "The ledger holds 3 answered calls and the run's requests got 4 answers, so these figures "
        "do not cover the whole run."
    ) in text_of(NEWS, run=made, ledger=less)


# A ledger without the run


def test_a_ledger_alone() -> None:
    assert text_of(ledger=study().ledger) == (
        "The calls went to `example-model`, which the server named `example-model-2026-10`, "
        "between 2 and 4 December 2026 (UTC), for the 2 variables of the codebook "
        f"{TITLE}. {TOOK}, and cost 1.01 USD at the prices read on 19 November 2026. The tokens "
        "and the cost leave out 2 failed calls, which could not be counted. The model's settings "
        "were not given.\n\nNo agreement with human coders is reported. Reported with reliacode "
        f"{reliacode.__version__}."
    )


def test_the_models_of_a_ledger() -> None:
    lines = [line for line in study().entries if line.outcome != "failed"][:10]

    def called(changes: dict[int, dict[str, object]]) -> str:
        changed = [line.model_copy(update=changes.get(n, {})) for n, line in enumerate(lines)]
        return text_of(ledger=summarize(changed))

    assert (
        "went to `example-model`, which the server named `example-model-2026-10` and `b`, on"
        in (called({3: {"model_returned": "b"}}))
    )
    unnamed = {n: {"model_returned": None} for n in range(10)}
    assert "went to `example-model`, whose name the server did not return, on" in called(unnamed)
    unknown = {n: {"model_returned": None, "model_requested": None} for n in range(10)}
    assert "went to a model whose name was not recorded on 2 December" in called(unknown)
    assert (
        "went to `example-model` (8 calls, named `example-model-2026-10` by the server) and `b` "
        "(2 calls) on 2 December"
    ) in called({n: {"model_requested": "b", "model_returned": "b"} for n in (8, 9)})
    six = {n: {"model_requested": f"m{n}"} for n in range(5)}
    assert "The calls went to 6 models (Table S2) on 2 December" in called(six)


def test_a_ledger_for_some_of_the_variables() -> None:
    lines = [line.model_copy(update={"variable": SEVERITY}) for line in study().entries]
    assert "(UTC), for 1 of the 2 variables of the codebook" in text_of(ledger=summarize(lines))


def test_an_empty_ledger() -> None:
    empty = summarize([])
    assert text_of(ledger=empty).startswith(
        f"The codes come from the codebook {TITLE}. The ledger holds no calls. The model's "
        "settings were not given.\n\nNo agreement with human coders is reported. Reported with"
    )
    assert "no code is missing. The ledger holds no calls." in text_of(
        run=small([answer("none")] * 2), ledger=empty
    )


def test_a_run_without_results() -> None:
    assert text_of(run=study_run(results=()), ledger=study().ledger).startswith(
        f"The run holds no codes for the codebook {TITLE}, so its model and settings are not "
        f"known. {TOOK}, and cost 1.01 USD"
    )


# The agreement ---------------------------------------------------------------------------------


def paragraph_of(number: int, codebook: Codebook = CODEBOOK, **inputs: object) -> str:
    """One paragraph of the text, without the closing sentence."""
    text = re.sub(r" (Computed|Reported) with reliacode .*\Z", "", text_of(codebook, **inputs))
    return text.split("\n\n")[number]


def agree(value: float | None = 0.5, **changes: object) -> VariableReliability:
    """The study's agreement of anna and ben, with another alpha and other fields."""
    fields = {name: changes.pop(name) for name in list(changes) if name in Agreement.model_fields}
    alpha = study().coders.alpha.model_copy(update={"value": value, **fields})
    return study().coders.model_copy(update={"alpha": alpha, **changes})


def coded(codebook: Codebook, **values: dict[str, list[str | None]]) -> Codes:
    """Codes of units 1, 2, 3 and so on: for each variable, each coder's values."""
    rows = [row for name, matrix in values.items() for row in matrix_rows(name, matrix)]
    return read_codes(codebook, rows)


def test_the_agreement_paragraph() -> None:
    of = study()
    inputs = {"run": of.run, "ledger": of.ledger, "reliability": [of.coders, of.model]}
    assert paragraph_of(1, **inputs) == (
        "Agreement between anna and ben was Krippendorff's alpha = 0.94 for \"Main form of "
        'incivility" (nominal; 95% CI [0.90, 0.98]; 97% agreement; 200 comments). Agreement '
        'between anna and the model was Krippendorff\'s alpha = 0.84 for "Main form of incivility" '
        "(nominal; 95% CI [0.76, 0.91]; 91% agreement; 200 comments). The intervals are percentile "
        "bootstrap intervals over comments (2,000 resamples, seed 20261224). No agreement is "
        'reported for "Severity".'
    )
    # The words that name the method are the ones every result records.
    assert METHOD == of.coders.method == "percentile bootstrap over units"


def test_without_agreement_figures_a_coding_says_so() -> None:
    none = "No agreement with human coders is reported."
    assert paragraph_of(1, run=study().run) == none
    assert paragraph_of(1, ledger=study().ledger) == none


def test_agreement_alone() -> None:
    of = study()
    assert text_of(reliability=of.coders) == (
        f"The codes come from the codebook {TITLE}.\n\nAgreement between anna and ben was "
        'Krippendorff\'s alpha = 0.94 for "Main form of incivility" (nominal; 95% CI [0.90, 0.98]; '
        "97% agreement; 200 comments). The interval is a percentile bootstrap interval over "
        "comments (2,000 resamples, seed 20261224). Computed with reliacode 0.1.0."
    )


def test_coders_are_named_and_the_model_comes_last() -> None:
    three = {"coders": ("anna", "ben", "model")}
    assert paragraph_of(1, reliability=agree(**three)).startswith(
        "Agreement among anna, ben and the model was Krippendorff's alpha = 0.50 for"
    )
    seven = {"coders": tuple("abcdefg")}
    assert paragraph_of(1, reliability=agree(**seven)).startswith(
        "Agreement among 7 coders (Table S2) was Krippendorff's alpha = 0.50 for"
    )
    seven = {"coders": (*"abcdef", "model")}
    assert paragraph_of(1, reliability=agree(**seven)).startswith(
        "Agreement among 7 coders, the model included (Table S2) was Krippendorff's alpha"
    )


def test_agreement_without_the_model_is_not_passed_off_as_a_check_of_it() -> None:
    of = study()
    none = "None of these coders is recorded as the model."
    assert none in paragraph_of(1, run=of.run, reliability=of.coders)
    assert none in paragraph_of(1, ledger=of.ledger, reliability=of.coders)
    assert none not in paragraph_of(1, run=of.run, reliability=[of.coders, of.model])
    assert none not in paragraph_of(1, reliability=of.coders)


def test_up_to_five_variables_get_their_figures() -> None:
    codebook = many_variables(5)
    shares = {"codebook_hash": codebook.content_hash()}
    results = [agree(number / 10, variable=f"v{number}", **shares) for number in range(5)]
    rest = "(nominal; 95% CI [0.90, 0.98]; 97% agreement; 200 comments)"
    assert paragraph_of(1, codebook, reliability=results).startswith(
        f'Agreement between anna and ben was Krippendorff\'s alpha = 0.00 for "V0" {rest}, 0.10 '
        f'for "V1" {rest}, 0.20 for "V2" {rest}, 0.30 for "V3" {rest} and 0.40 for "V4" {rest}. '
        "The intervals are percentile bootstrap intervals over comments"
    )


def test_more_variables_get_the_range_with_the_lowest_and_the_highest() -> None:
    codebook = many_variables(6)
    shares = {"codebook_hash": codebook.content_hash()}
    values = [0.5, 0.31, -0.2, 0.997, 0.6, 0.7]
    results = [agree(value, variable=f"v{n}", **shares) for n, value in enumerate(values)]
    rest = "(nominal; 95% CI [0.90, 0.98]; 97% agreement; 200 comments)"
    assert paragraph_of(1, codebook, reliability=results).startswith(
        f'Agreement between anna and ben was Krippendorff\'s alpha from -0.20 for "V2" {rest} to '
        f'above 0.99 for "V3" {rest}, over 6 variables (Table S2). The intervals are'
    )
    results = [agree(1.0, variable=f"v{number}", **shares) for number in range(6)]
    assert paragraph_of(1, codebook, reliability=results).startswith(
        "Agreement between anna and ben was Krippendorff's alpha = 1.00 for each of 6 variables "
        "(Table S2). The intervals are"
    )


def test_a_figure_near_its_bound_is_not_rounded_onto_it() -> None:
    result = agree(
        0.997,
        percent_agreement=99.8,
        interval=Interval(low=0.99, high=0.9999, confidence=0.9, defined_resamples=2000),
    )
    assert paragraph_of(1, reliability=result).startswith(
        "Agreement between anna and ben was Krippendorff's alpha above 0.99 for \"Main form of "
        'incivility" (nominal; 90% CI [0.99, above 0.99]; above 99% agreement; 200 comments).'
    )


def test_a_percent_agreement_that_is_not_known_is_never_a_number() -> None:
    # reliacode always records one with an alpha, but the field allows for none.
    assert '"Main form of incivility" (nominal; 95% CI [0.90, 0.98]; 200 comments).' in text_of(
        reliability=agree(0.5, percent_agreement=None)
    )


def test_agreement_without_an_interval() -> None:
    codebook = parse_codebook(AGREEMENT)
    values = {"anna": ["positive", "neutral", "negative"], "ben": ["positive", "neutral", None]}
    codes = coded(codebook, tone=values)
    result = codebook_reliability(codebook, codes, variables="tone", resamples=0)
    assert paragraph_of(1, codebook, reliability=result) == (
        'Agreement between anna and ben was Krippendorff\'s alpha = 1.00 for "tone" (nominal; no '
        "interval; 100% agreement; 2 comments)."
    )


def test_an_undefined_alpha_is_said_to_be_not_defined() -> None:
    codebook = parse_codebook(AGREEMENT)
    codes = coded(
        codebook,
        tone={"anna": ["neutral"] * 3, "ben": ["neutral"] * 3},
        severity={"anna": ["none", "mild", "mild"], "ben": ["none", "mild", "strong"]},
    )
    results = codebook_reliability(codebook, codes, seed=1, resamples=0)
    assert results.variable("tone").alpha.value is None
    assert paragraph_of(1, codebook, reliability=results) == (
        'Agreement between anna and ben was Krippendorff\'s alpha = 0.78 for "severity" (ordinal; '
        "no interval; 67% agreement; 3 comments). Krippendorff's alpha between anna and ben is not "
        'defined for "tone" (nominal; 100% agreement; 3 comments); the reason is in the supplement.'
    )
    many = many_variables(6)
    shares = {"codebook_hash": many.content_hash(), "interval": None}
    undefined = [agree(None, variable=f"v{number}", **shares) for number in range(6)]
    assert paragraph_of(1, many, reliability=undefined[:2]).endswith(
        'and "V1" (nominal; 97% agreement; 200 comments); the reasons are in the supplement.'
    )
    assert paragraph_of(1, many, reliability=undefined) == (
        "Krippendorff's alpha between anna and ben is not defined for 6 variables (Table S2); the "
        "reasons are in the supplement."
    )


def test_intervals_made_in_different_ways_are_left_to_the_supplement() -> None:
    results = [study().coders, study().model.model_copy(update={"seed": 5})]
    assert paragraph_of(1, reliability=results).endswith(
        "The intervals are percentile bootstrap intervals over comments; the supplement gives the "
        "resamples and the seed of each."
    )


def test_a_variable_with_nothing_to_compare_is_named_with_the_reason() -> None:
    codebook = parse_codebook(AGREEMENT)
    codes = coded(
        codebook,
        tone={"anna": ["neutral", None], "ben": [None, "neutral"], "carl": [None, None]},
        severity={"anna": ["none", "mild"]},
    )
    both = codebook_reliability(codebook, codes, resamples=0)
    assert paragraph_of(1, codebook, reliability=both) == (
        'No agreement among anna, ben and carl is reported for "tone": none of the comments has '
        'codes for it from two of them. No agreement is reported for "severity": none of the '
        "comments has codes for it from two coders."
    )
    pair = codebook_reliability(codebook, codes, coders=["anna", "ben"], resamples=0)
    assert paragraph_of(1, codebook, reliability=pair) == (
        'No agreement between anna and ben is reported for "tone" and "severity": none of the '
        "comments has codes for them from both."
    )


def test_each_coded_variable_without_figures_is_named() -> None:
    codebook = many_variables(7)
    backend = Server(["{" + ", ".join(f'"v{n}": "a"' for n in range(7)) + "}"] * 2)
    run = small([], codebook, backend=backend)
    shares = {"codebook_hash": codebook.content_hash(), "coders": ("anna", "model")}
    text = paragraph_of(1, codebook, run=run, reliability=agree(variable="v3", **shares))
    assert text.endswith('No agreement is reported for "V0", "V1", "V2", "V4", "V5" and "V6".')


def test_a_result_given_twice_is_reported_once() -> None:
    codebook = parse_codebook(AGREEMENT)
    codes = coded(codebook, tone={"anna": ["positive", "neutral"], "ben": ["positive", "neutral"]})
    every = codebook_reliability(codebook, codes, resamples=0)
    once = text_of(codebook, reliability=every)
    assert text_of(codebook, reliability=[every, every.variable("tone")]) == once
    assert text_of(codebook, reliability=(every, every)) == once


def test_records_of_several_versions_name_each() -> None:
    of = study()
    newer = of.coders.model_copy(update={"reliacode_version": "0.1.1"})
    assert text_of(run=of.run, reliability=[newer, of.model]).endswith(
        "Computed with reliacode 0.1.0 (coding, agreement) and 0.1.1 (agreement)."
    )


# The prevalence --------------------------------------------------------------------------------


def estimated(
    codebook: Codebook,
    *,
    gold: str | tuple[str, ...] = "anna",
    population: int = 60,
    sample: int = 30,
    values: dict[str, dict[str, dict[int, str | None]]] | None = None,
    **settings: object,
) -> CodebookPrevalence:
    """The prevalence of every code of a codebook. The model and the gold coders give the codes of
    each variable in turn, unit by unit. ``values`` replaces some: variable, coder, unit, code."""
    people = (gold,) if isinstance(gold, str) else gold
    matrices: dict[str, dict[str, list[str | None]]] = {}
    for variable in codebook.variables:
        codes = variable.codes
        matrix = {"model": [codes[n % len(codes)] for n in range(population)]}
        matrix |= {name: matrix["model"][:sample] for name in people}
        for coder, others in (values or {}).get(variable.name, {}).items():
            changed = list(matrix[coder])
            for unit, value in others.items():
                changed[unit - 1] = value
            matrix[coder] = changed
        matrices[variable.name] = matrix
    return codebook_prevalence(codebook, coded(codebook, **matrices), gold=list(people), **settings)


YES_NO = parse_codebook(one_variable(["yes", "no"]))
TWO = many_variables(2)


def shares(codebook: Codebook = YES_NO, **settings: object) -> str:
    """The paragraph on the prevalence, from prevalence results alone."""
    return paragraph_of(1, codebook, prevalence=estimated(codebook, **settings))


def test_the_prevalence_paragraph() -> None:
    of = study()
    assert text_of(prevalence=of.prevalence) == (
        f"The codes come from the codebook {TITLE}. The model and its settings were not given.\n\n"
        'The share of each code of "Main form of incivility" among the 2,000 comments the model '
        "coded was estimated by prediction-powered inference (PPI++; Angelopoulos, Duchi & Zrnic, "
        "2023), which corrects the model's codes by the gold codes of 200 comments from 2 strata. "
        "The gold codes are those of anna and ben; where they differ (6 comments), each code "
        "counts as the share of the coders who gave it. The weight of the model's codes, \u03bb, "
        "was tuned for each code. The 95% intervals are normal intervals, and they assume that the "
        "gold comments are a random sample of the comments within each stratum. The 95% intervals "
        'of "Accusation of lying", "Vulgarity" and "Pejorative for speech" may fall short of 95% '
        "coverage, because few gold comments have the code or lack it: fewer than 10 in the whole "
        "sample, or fewer than 5 in a stratum with at least 10% of the comments. Table S2 gives "
        "each estimate beside the figures from the gold comments alone and from the model's codes "
        "alone. Computed with reliacode 0.1.0."
    )
    # The words that name the method are the ones every result records.
    assert prevalence.METHOD == "prediction-powered inference (PPI++)"
    assert prevalence.INTERVAL == "normal (central limit theorem)"


def test_a_simple_random_sample() -> None:
    assert shares() == (
        'The share of each code of "v" among the 60 comments the model coded was estimated by '
        "prediction-powered inference (PPI++; Angelopoulos, Duchi & Zrnic, 2023), which corrects "
        "the model's codes by the gold codes of 30 comments. The gold codes are those of anna. The "
        "weight of the model's codes, \u03bb, was tuned for each code. The 95% intervals are "
        "normal intervals, and they assume that the gold comments are a random sample of the "
        "comments. "
        "Table S2 gives each estimate beside the figures from the gold comments alone and from the "
        "model's codes alone."
    )
    assert "The 90% intervals are normal intervals" in shares(confidence=0.9)


# Few gold units: the sentence whose wording is fixed

SIMPLE = (
    "may fall short of 95% coverage, because fewer than 10 gold comments have the code or fewer "
    "than 10 lack it."
)
STRATIFIED = (
    "may fall short of 95% coverage, because few gold comments have the code or lack it: fewer "
    "than 10 in the whole sample, or fewer than 5 in a stratum with at least 10% of the comments."
)


def strata_of(units: int, first: int) -> dict[str, str]:
    """The first units in one stratum, and the others in another."""
    return {str(n): "early" if n <= first else "late" for n in range(1, units + 1)}


def test_codes_with_few_gold_units_in_a_simple_sample() -> None:
    assert "fall short" not in shares()
    two = shares(sample=12)
    assert f'The 95% intervals of "yes" and "no" {SIMPLE} Table S2' in two
    three = parse_codebook(one_variable(["a", "b", "c"]))
    # Of 28 gold units, 10 have a, 9 have b and 9 have c.
    assert f'The 95% intervals of "b" and "c" {SIMPLE} Table S2' in shares(three, sample=28)
    # With one unit more, only c has fewer than 10.
    assert f'The 95% interval of "c" {SIMPLE} Table S2' in shares(three, sample=29)
    assert f'The 90% interval of "c" {SIMPLE.replace("95", "90")} Table S2' in shares(
        three, sample=29, confidence=0.9
    )


def test_codes_with_few_gold_units_in_a_stratified_sample() -> None:
    three = parse_codebook(one_variable(["a", "b", "c"]))

    def split_after(first: int) -> str:
        # 120 comments; the first 60 are gold comments, 20 for each code.
        return shares(three, population=120, sample=60, strata=strata_of(120, first))

    # The second stratum has 15 gold comments, 5 for each code, which is enough. With 14 or 13,
    # one or two codes have 4.
    assert "fall short" not in split_after(45)
    assert f'The 95% interval of "a" {STRATIFIED} Table S2' in split_after(46)
    assert f'The 95% intervals of "a" and "b" {STRATIFIED} Table S2' in split_after(47)
    # A first stratum of 12 comments holds 10% of them, with 4 gold comments for each code. One of
    # 11 comments holds less, and then its few gold comments are not named.
    assert f'The 95% intervals of "a", "b" and "c" {STRATIFIED} Table S2' in split_after(12)
    assert "fall short" not in split_after(11)


@pytest.mark.parametrize("count", [10, 11, 12])
@pytest.mark.parametrize("strata", [None, strata_of(60, 15)])
def test_up_to_ten_codes_are_named(count: int, strata: dict[str, str] | None) -> None:
    names = [f"k{number}" for number in range(count)]
    text = shares(parse_codebook(one_variable(names)), strata=strata)
    end = SIMPLE if strata is None else STRATIFIED
    if count == 10:
        listed = ", ".join(f'"{name}"' for name in names[:9])
        assert f'The 95% intervals of {listed} and "k9" {end} Table S2 gives' in text
    else:
        assert f"The 95% intervals of {count} codes (marked in Table S2) {end} Table S2" in text


def test_codes_of_several_variables_are_named_with_their_variable() -> None:
    text = shares(TWO, sample=12)
    assert f'intervals of "a" and "b" for "V0" and of "a" and "b" for "V1" {SIMPLE}' in text
    # Also when the variables come in results of their own.
    both = estimated(TWO, sample=12)
    more = both.variables[1].model_copy(update={"gold_rule": "anna decides"})
    text = paragraph_of(1, TWO, prevalence=[both.variables[0], more])
    assert f'The 95% intervals of "a" and "b" for "V0" {SIMPLE}' in text
    assert f'The 95% intervals of "a" and "b" for "V1" {SIMPLE}' in text


def test_the_limits_in_the_sentence_are_those_of_the_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = estimated(YES_NO, sample=12, strata=strata_of(60, 6))
    for name, value in (("FEW", 12), ("FEW_IN_STRATUM", 6), ("LARGE_SHARE", 0.2)):
        assert getattr(prevalence, name) == getattr(_methods_text, name)
        monkeypatch.setattr(_methods_text, name, value)
    assert (
        "fewer than 12 in the whole sample, or fewer than 6 in a stratum with at least 20% of the"
    ) in text_of(YES_NO, prevalence=result)


# The gold codes and the weight


def test_how_the_gold_codes_were_settled() -> None:
    differ = {"v": {"ben": {1: "yes", 2: "yes", 3: "no"}}}  # unit 1 has yes from both
    both = ("anna", "ben")
    assert (
        "The gold codes are those of anna and ben; none of these comments got different codes from "
        "them. The weight"
    ) in shares(gold=both)
    assert (
        "The gold codes are those of anna and ben; where they differ (2 comments), each code "
        "counts as the share of the coders who gave it. The weight"
    ) in shares(gold=both, values=differ)
    assert "where they differ (1 of the comments), each code" in shares(
        gold=both, values={"v": {"ben": {1: "no"}}}
    )
    rule = shares(gold_rule="agreed units only")
    assert '. The rule for the gold codes was: "agreed units only". The weight of' in rule
    assert "The gold codes are" not in rule
    assert (
        'was: "both". Where the gold coders differ (2 comments), each code counts as the share of '
        "the coders who gave it. The weight"
    ) in shares(gold=both, gold_rule="both", values=differ)
    seven = tuple(f"coder {number}" for number in range(7))
    assert "The gold codes are those of 7 coders (Table S2); none of" in shares(gold=seven)


@pytest.mark.parametrize(
    ("weight", "expected"),
    [
        (None, "was tuned for each code. The 95%"),
        (0.5, "was set to 0.50 for every code. The 95%"),
        (0.003, "was set to below 0.01 for every code. The 95%"),
        (1, "was set to 1 for every code (plain prediction-powered inference). The 95%"),
        (0, "was set to 0 for every code, so the estimates rest on the gold codes alone. The 95%"),
    ],
)
def test_the_weight_of_the_models_codes(weight: float | None, expected: str) -> None:
    assert f"The weight of the model's codes, \u03bb, {expected}" in shares(model_weight=weight)


# Units left out, and figures that are not defined


def test_the_units_left_out_and_what_their_absence_assumes() -> None:
    random = "they assume that the gold comments are a random sample of the comments"
    # Without a code from the model: units 40 and 41.
    text = shares(values={"v": {"model": {40: None, 41: None}}})
    assert "each code. Left out are comments without a code from the model (2). The 95%" in text
    assert f"{random}. Table S2" in text
    # Also a gold unit.
    text = shares(values={"v": {"model": {1: None, 40: None, 41: None}}})
    assert (
        "Left out are comments without a code from the model (3), among them gold comments (1). The"
    ) in text
    assert f"{random} and that the gold comments left out are missing at random. Table S2" in text
    # A gold unit without a gold code.
    text = shares(values={"v": {"anna": {5: None}}})
    assert "each code. The gold sample leaves out comments without a gold code (1). The 95%" in text
    assert f"{random} and that the gold comments left out are missing at random. Table S2" in text
    # Everything at once, within strata.
    text = shares(
        values={"v": {"model": {1: None, 40: None}, "anna": {5: None}}}, strata=strata_of(60, 15)
    )
    assert (
        "Left out are comments without a code from the model (2), among them gold comments (1). "
        "The gold sample also leaves out comments without a gold code (1). The 95%"
    ) in text
    assert (
        f"{random} within each stratum and that the gold comments left out are missing at random "
        "within each stratum. "
    ) in text


def test_an_estimate_that_is_not_defined_is_said_to_be_not_defined() -> None:
    none = {"anna": dict.fromkeys(range(1, 31))}
    assert shares(values={"v": none}) == (
        'The shares of the codes of "v" are not defined; the reason is in the supplement.'
    )
    text = shares(TWO, values={"v1": none})
    assert text.startswith('The share of each code of "V0" among the 60 comments')
    assert (
        ' are a random sample of the comments. The shares of the codes of "V1" are not defined; '
        "the reason is in the supplement. Table S2 gives each estimate beside"
    ) in text
    six = many_variables(6)
    text = shares(six, values={f"v{number}": none for number in range(6)})
    assert text == (
        "The shares of the codes of 6 variables are not defined; the reasons are in the supplement."
    )
    text = shares(six, values={f"v{number}": none for number in range(1, 4)})
    assert (
        'The shares of the codes of "V1", "V2" and "V3" are not defined; the reasons are in the'
    ) in text
    assert text.startswith('The share of each code of "V0", "V4" and "V5" among the 60 comments')


# Several variables and several results


def test_counts_that_differ_by_variable() -> None:
    both = ("anna", "ben")
    text = shares(
        TWO,
        gold=both,
        values={
            "v0": {"model": {50: None, 51: None}, "ben": {1: "b"}},
            "v1": {"anna": {5: None}, "ben": {5: None, 1: "b", 3: "b"}},
        },
    )
    assert text.startswith(
        'The share of each code of "V0" and "V1" among the comments the model coded (58 for "V0" '
        'and 60 for "V1") was estimated by'
    )
    assert 'by the gold codes of comments (30 for "V0" and 29 for "V1"). The gold' in text
    assert 'where they differ (1 of the comments for "V0" and 2 for "V1"), each code' in text
    assert 'without a code from the model (2 for "V0" and 0 for "V1"). The gold sample' in text
    assert 'also leaves out comments without a gold code (0 for "V0" and 1 for "V1"). The' in text
    same = shares(TWO, gold=both, values={name: {"ben": {1: "b"}} for name in ("v0", "v1")})
    assert "among the 60 comments the model coded was" in same
    assert "where they differ (1 of the comments for each variable), each code" in same


def test_counts_for_many_variables_are_given_as_a_range() -> None:
    values = {f"v{n}": {"model": dict.fromkeys(range(60, 60 - n, -1))} for n in range(6)}
    text = shares(many_variables(6), values=values)
    assert text.startswith(
        "The share of each code of 6 variables among the comments the model coded (55 to 60, "
        "depending on the variable) was estimated by"
    )
    assert "from the model (0 to 5, depending on the variable). The 95%" in text


def test_strata_that_differ_by_variable() -> None:
    # The model gave the second variable no code in the third stratum, which it then lacks.
    strata = {str(n): "abc"[(n - 1) // 10 % 3] for n in range(1, 61)}
    gone = dict.fromkeys(n for n in range(1, 61) if strata[str(n)] == "c")
    text = shares(TWO, strata=strata, values={"v1": {"model": gone}})
    assert (
        'by the gold codes of comments (30 for "V0" and 20 for "V1") from up to 3 strata.' in text
    )


def test_each_result_gets_its_sentences_and_none_is_said_twice() -> None:
    shared, agreed = (
        estimated(YES_NO, gold=gold, gold_rule=rule).variables[0]
        for gold, rule in ((("anna", "ben"), None), ("agreed", "agreed units only"))
    )
    text = paragraph_of(1, YES_NO, prevalence=[shared, agreed, shared])
    assert text.count("The share of each code of") == 1
    assert text.count("was tuned for each code.") == text.count("are normal intervals") == 1
    assert "The gold codes are those of anna and ben; none of these comments got" in text
    assert text.index("The rule for the gold codes was") > text.index("are normal intervals")
    assert text.endswith(
        "Tables S2 and S4 give each estimate beside the figures from the gold comments alone and "
        "from the model's codes alone."
    )
    given = estimated(YES_NO, model_weight=1).variables[0]
    three = paragraph_of(1, YES_NO, prevalence=[shared, agreed, given])
    assert "Tables S2, S4 and S6 give each estimate" in three


def test_the_model_can_have_another_name() -> None:
    codes = coded(YES_NO, v={"gpt": ["yes", "no"] * 20, "anna": ["yes", "no"] * 10})
    result = codebook_prevalence(YES_NO, codes, gold="anna", model="gpt")
    pair = codebook_reliability(YES_NO, codes, coders=["anna", "gpt"], resamples=0)
    run = small(['{"v": "yes"}'] * 2, YES_NO)
    text = text_of(YES_NO, run=run, reliability=pair, prevalence=result)
    assert "Agreement between anna and gpt was" in text
    assert "None of these coders is recorded as the model." not in text


def test_the_whole_text() -> None:
    of = study()
    whole = text_of(**of.inputs)
    parts = [
        text_of(run=of.run, ledger=of.ledger).split("\n\n")[0],
        paragraph_of(1, run=of.run, reliability=[of.coders, of.model]),
        paragraph_of(1, prevalence=of.prevalence).replace("Table S2", "Table S7"),
    ]
    assert whole == "\n\n".join(parts) + " Computed with reliacode 0.1.0."


def test_the_text_never_speaks_for_its_authors() -> None:
    assert not re.search(r"\b(we|I|our|us)\b", text_of(**study().inputs), re.IGNORECASE)


# What is refused -------------------------------------------------------------------------------

OTHER = parse_codebook(one_variable(["yes", "no"]))


def test_a_codebook_and_something_to_write_from_are_needed() -> None:
    with pytest.raises(TypeError, match="codebook should be a codebook loaded with"):
        methods_text("incivility.yaml", run=study().run)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"There is nothing to write from\. Give at least one of"):
        methods_text(CODEBOOK)


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (
            {"run": "coding-run.json"},
            "run should be what reliacode.code() or reliacode.code_in_batches() returned, but it "
            'is the text "coding-run.json".',
        ),
        ({"run": ["a", "b"]}, "but it is a list. For several runs, write a text for each."),
        ({"run": {"gpt": 1}}, "a block of fields. For several runs, write a text for each."),
        ({"ledger": "ledger.jsonl"}, 'but it is the text "ledger.jsonl". Write ledger=ledger.summ'),
        (
            {"ledger": Path("ledger.jsonl")},
            'ledger=ledger.summary(), or, for a ledger file, ledger=summarize(read_ledger("ledger.'
            'jsonl"), prices).',
        ),
        (
            {"reliability": 0.94},
            "reliability should be a result of reliacode.variable_reliability() or "
            "reliacode.codebook_reliability(), or a list of them, but it is the number 0.94.",
        ),
        ({"reliability": [None]}, "or a list of them, but one of them is empty."),
        (
            {"prevalence": "prevalence.json"},
            "prevalence should be a result of reliacode.variable_prevalence() or "
            "reliacode.codebook_prevalence(), or a list of them, but it is the text",
        ),
        ({"units": 3}, 'such as units="comments", but it is the number 3.'),
    ],
)
def test_an_input_of_the_wrong_type(inputs: dict[str, object], message: str) -> None:
    given = {"run": study().run} | inputs if "units" in inputs else inputs
    with pytest.raises(TypeError, match=re.escape(message)):
        methods_text(CODEBOOK, **given)


@pytest.mark.parametrize("units", ["", "  "])
def test_units_should_say_something(units: str) -> None:
    with pytest.raises(ValueError, match=r"units is empty\. Give the plural noun for what was"):
        methods_text(CODEBOOK, run=study().run, units=units)


@pytest.mark.parametrize("units", ["comments\n", "a\nb", "a\u2028b"])
def test_units_should_stand_on_one_line(units: str) -> None:
    with pytest.raises(ValueError, match=r"units has a line break\. Give the plural noun for"):
        methods_text(CODEBOOK, run=study().run, units=units)


def test_a_record_is_never_printed_in_a_message() -> None:
    of = study()
    wrongs = {"run": of.coders, "ledger": of.run, "reliability": of.run, "prevalence": of.model}
    for name, wrong in wrongs.items():
        with pytest.raises(TypeError) as caught:
            methods_text(CODEBOOK, **{name: wrong})
        assert f"an object of the type {type(wrong).__name__}" in str(caught.value)
        assert len(str(caught.value)) < 300


def test_a_ledger_instead_of_its_summary(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(TypeError, match=re.escape("Write ledger=ledger.summary().")):
        methods_text(CODEBOOK, ledger=ledger)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("name", "what"),
    [
        ("run", "The run"),
        (
            "reliability",
            'The agreement result for "incivility_form" (coders: "anna" and "ben")',
        ),
        ("prevalence", 'The prevalence result for "incivility_form"'),
    ],
)
def test_a_record_of_another_codebook_is_named(name: str, what: str) -> None:
    of = study()
    given = {"run": of.run, "reliability": [of.coders], "prevalence": of.prevalence}
    with pytest.raises(ValueError) as caught:
        methods_text(OTHER, **{name: given[name]})
    assert str(caught.value) == (
        f"{what} was made with another codebook ({CODEBOOK.content_hash()}) than the one given "
        f"({OTHER.content_hash()}). Give the codebook it was made with, or make it again with this "
        "one."
    )


def test_a_prevalence_result_from_before_the_field_is_refused() -> None:
    old = study().prevalence
    without = [each.model_copy(update={"few_gold": None}) for each in old.categories]
    with pytest.raises(ValueError, match="saved before reliacode recorded which codes have few"):
        methods_text(CODEBOOK, prevalence=old.model_copy(update={"categories": tuple(without)}))


def test_a_ledger_of_another_codebook_or_another_run() -> None:
    run = small(['{"v": "yes"}'] * 2, OTHER)
    with pytest.raises(ValueError, match="The ledger holds no calls for the codebook given"):
        methods_text(OTHER, run=run, ledger=study().ledger)
    with pytest.raises(ValueError, match="no calls with the run's prompts, so it is not the run's"):
        methods_text(
            CODEBOOK,
            run=small(['{"severity": "mild"}'] * 2, variables="severity"),
            ledger=study().ledger,
        )


@pytest.mark.usefixtures("key")
def test_a_ledger_with_other_calls_is_refused_and_the_message_shows_what_to_keep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The code in the message is run as it is shown, and gives a summary that is accepted."""
    monkeypatch.chdir(tmp_path)
    codebook = NEWS
    ledger = Ledger("ledger.jsonl", prices=PRICES)
    batch = batch_run(tmp_path, frames, ledger=ledger)
    right = ledger.summary()
    mine = list(ledger.entries())
    others = {
        "calls for another codebook than the one given (": {"codebook_hash": "sha256:" + "c" * 64},
        "calls with prompts that are not the run's": {"prompt_hash": "sha256:" + "d" * 64},
        "answered calls to a model that the run did not ask for": {"model_requested": "gpt"},
    }
    chosen = ({"run": batch}, {"run": batch.run}, {})
    for number, (words, changes) in enumerate(others.items()):
        other = mine[0].model_copy(update=changes)
        extra = (
            [other] if number else [other.model_copy(update={"prompt_hash": "sha256:" + "e" * 64})]
        )
        path = tmp_path / "ledger.jsonl"
        path.write_text(
            "".join(line.model_dump_json() + "\n" for line in [*extra, *mine]), encoding="utf-8"
        )
        for inputs in chosen:
            if not inputs and number:
                continue  # without a run, any prompt and any model of the codebook can be meant
            with pytest.raises(ValueError) as caught:
                methods_text(codebook, ledger=summarize(read_ledger(path), PRICES), **inputs)
            message = str(caught.value)
            assert message.startswith("The ledger also holds ") and words in message
            assert "so its tokens and cost are not this run's alone." in message
            shown = message.partition("\n\n")[2]
            names = {
                **{"read_ledger": read_ledger, "summarize": summarize, "prices": PRICES},
                **{"codebook": codebook, "run": inputs.get("run")},
            }
            exec(compile(shown, "message", "exec"), names)
            assert names["ledger"] == right
            text_of(codebook, ledger=names["ledger"], **inputs)


def test_failed_calls_to_another_model_are_part_of_the_run() -> None:
    lines = list(study().entries)
    assert lines[0].outcome == "failed"
    lines[0] = lines[0].model_copy(update={"model_requested": "exmaple-model"})
    assert "2 failed calls" in text_of(run=study().run, ledger=summarize(lines, PRICES))
