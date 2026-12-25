"""code() with a state file: every finished answer is kept, the same call goes on after a stop, and
the result is that of a run without a stop, apart from the times."""

import json
import logging
import os
import secrets
from pathlib import Path

import httpx
import pytest

import reliacode
from helpers import FIXTURES, NOON
from reliacode import (
    BackendError,
    Budget,
    BudgetError,
    CodingRun,
    FakeBackend,
    Ledger,
    Rule,
    methods_text,
)
from state_case import (
    CALLS,
    CODEBOOK,
    RECIPES,
    RULE,
    TEXTS,
    Stop,
    coded,
    local,
    model,
    no_server,
    server,
    stopping,
    timeless,
)


@pytest.fixture
def state(tmp_path: Path) -> Path:
    return tmp_path / "run-state.jsonl"


# Going on ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", RECIPES)
def test_a_run_goes_on_after_a_stop_at_any_call(recipe: str, state: Path) -> None:
    whole = FakeBackend(model)
    expected = coded(whole, recipe)
    assert len(whole.calls) == CALLS[recipe]
    for at in range(1, CALLS[recipe] + 1):
        state.unlink(missing_ok=True)
        first, second = stopping(at), FakeBackend(model)
        with pytest.raises(Stop):
            coded(first, recipe, state=state)
        run = coded(second, recipe, state=state)
        assert timeless(run) == timeless(expected)
        # Only the text that was open at the stop is asked again, from its first ask on.
        again = len(first.calls) + len(second.calls) - len(whole.calls)
        assert first.calls + second.calls[again:] == whole.calls
        assert second.calls == whole.calls[at - again :]
        assert len(second.calls[0]) == 2
        assert again in (1, 2)


@pytest.mark.parametrize("recipe", RECIPES)
def test_a_run_with_a_state_file_is_a_run_without_one(recipe: str, state: Path) -> None:
    one, other = FakeBackend(model), FakeBackend(model)
    assert timeless(coded(one, recipe, state=state)) == timeless(coded(other, recipe))
    assert one.calls == other.calls
    assert one.json_schemas == other.json_schemas


@pytest.mark.parametrize("recipe", RECIPES)
def test_a_finished_file_gives_the_run_back_without_a_call(recipe: str, state: Path) -> None:
    run = coded(local(), recipe, state=state)
    held = state.read_bytes()
    again = coded(local(transport=httpx.MockTransport(no_server)), recipe, state=state)
    assert state.read_bytes() == held
    # Everything is the first run's own, the latencies too. It ended with its last answer.
    last = run.results[-1].created_at
    assert again == run.model_copy(update={"finished_at": last})
    assert CodingRun.model_validate_json(again.model_dump_json()) == again


def test_a_run_that_went_on_started_when_it_first_started(state: Path) -> None:
    with pytest.raises(Stop):
        coded(stopping(5), state=state)
    first = json.loads(state.read_bytes().split(b"\n")[0])
    run = coded(FakeBackend(model), state=state)
    assert run.model_dump(mode="json")["started_at"] == first["started_at"]
    assert run.started_at < run.results[0].created_at < run.results[-1].created_at
    assert run.results[-1].created_at <= run.finished_at


def test_a_run_can_stop_more_than_once(state: Path) -> None:
    for _ in range(9):
        with pytest.raises(Stop):
            coded(stopping(3), state=state)
    assert timeless(coded(FakeBackend(model), state=state)) == timeless(coded(FakeBackend(model)))


def test_texts_in_a_list_go_on_by_their_positions(state: Path) -> None:
    texts = list(TEXTS.values())
    with pytest.raises(Stop):
        coded(stopping(12), texts=texts, state=state)
    run = coded(FakeBackend(model), texts=texts, state=state)
    assert timeless(run) == timeless(coded(FakeBackend(model), texts=texts))
    assert [row["unit"] for row in run.table()] == list(range(7))


def test_the_results_come_in_the_order_of_the_call(state: Path) -> None:
    """A mapping in another order is the same run: the order of the texts changes no answer."""
    with pytest.raises(Stop):
        coded(stopping(12), state=state)
    turned = dict(reversed(TEXTS.items()))
    run = coded(FakeBackend(model), texts=turned, state=state)
    assert timeless(run) == timeless(coded(FakeBackend(model), texts=turned))
    assert [row["unit"] for row in run.table()] == list(turned)


# The ledger --------------------------------------------------------------------------------------


def test_the_ledger_keeps_the_first_ask_of_a_text_that_was_open(
    state: Path, tmp_path: Path
) -> None:
    """The stop comes before call 4, the second ask for the text "1", which starts again."""
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(Stop):
        coded(stopping(4), state=state, ledger=Ledger(path))
    run = coded(FakeBackend(model), state=state, ledger=Ledger(path))
    entries = Ledger(path).entries()
    assert [(entry.ask, entry.outcome) for entry in entries[2:5]] == [
        (1, "asked_again"),
        (1, "asked_again"),
        (2, "answered"),
    ]
    assert len(entries) == CALLS["per_variable"] + 1
    assert sum(len(result.responses) for result in run.results) == CALLS["per_variable"]


def test_the_answers_in_the_file_are_not_recorded_again(state: Path, tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    coded(FakeBackend(model), state=state, ledger=ledger)
    coded(FakeBackend([]), state=state, ledger=ledger)
    assert ledger.calls == CALLS["per_variable"]


# The methods text --------------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", RECIPES)
def test_a_stop_changes_no_word_of_the_methods_text(
    recipe: str, state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Apart from the calls: after a stop between two asks, the ledger holds one call more than the
    run, and the text says so."""
    monkeypatch.setattr(reliacode.backends, "utc_now", lambda: NOON)  # the text names the day
    ledger = Ledger(tmp_path / "whole.jsonl")
    run = coded(FakeBackend(model), recipe, ledger=ledger)
    expected = methods_text(CODEBOOK, run=run)
    whole = methods_text(CODEBOOK, run=run, ledger=ledger.summary())
    calls = CALLS[recipe]
    took = f"The test took {calls} calls."
    assert took in whole.text_markdown
    first = 3 if recipe == "per_variable" else 2  # the first call for the text "1", which takes two
    for at in (first, first + 1):
        state.unlink(missing_ok=True)
        path = tmp_path / f"{at}.jsonl"
        with pytest.raises(Stop):
            coded(stopping(at), recipe, state=state, ledger=Ledger(path))
        ledger = Ledger(path)
        run = coded(FakeBackend(model), recipe, state=state, ledger=ledger)
        assert methods_text(CODEBOOK, run=run) == expected
        stopped = methods_text(CODEBOOK, run=run, ledger=ledger.summary())
        if at == first:
            assert stopped == whole
        else:
            assert stopped.text_markdown == whole.text_markdown.replace(
                took, f"The test took {calls + 1} calls."
            ).replace(
                "\n\nNo agreement",
                f" The ledger holds {calls + 1} answered calls and the run {calls} answers, so "
                "these figures also cover calls outside the run.\n\nNo agreement",
            )


# What an error says ------------------------------------------------------------------------------


def failing(at: int, error: Exception) -> FakeBackend:
    """The scripted coder, with an error in the place of answer number ``at``."""

    def answer(messages: list[dict[str, str]]) -> str:
        if len(backend.calls) == at:
            raise error
        return model(messages)

    backend = FakeBackend(answer)
    return backend


def down() -> BackendError:
    return BackendError("The server is down.", reason="no_server", endpoint="fake", status=503)


@pytest.mark.parametrize(
    ("recipe", "at", "words"),
    [
        ("per_variable", 1, None),
        ("per_variable", 2, None),  # one of the two variables of the first text is finished
        ("per_variable", 3, "1 of the 7 texts is finished, and its answers are"),
        ("per_variable", 6, "1 of the 7 texts is finished, and its answers are"),
        ("per_variable", 7, "2 of the 7 texts are finished, and their answers are"),
        ("per_unit", 1, None),
        ("per_unit", 11, "6 of the 7 texts are finished, and their answers are"),
    ],
)
def test_a_backend_error_says_how_to_go_on(
    recipe: str, at: int, words: str | None, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(state.parent)
    with pytest.raises(BackendError) as caught:
        coded(failing(at, down()), recipe, state=state.name)
    assert str(caught.value) == "The server is down.\n" + (
        f"{words} in run-state.jsonl. Once the problem is solved, make the same call again: it "
        "asks only for the rest."
        if words
        else "No text is finished yet. Once the problem is solved, make the same call again."
    )
    error = caught.value
    assert (error.reason, error.endpoint, error.status) == ("no_server", "fake", 503)
    assert timeless(coded(FakeBackend(model), recipe, state=state.name)) == timeless(
        coded(FakeBackend(model), recipe)
    )


def test_large_numbers_have_commas(state: Path) -> None:
    texts = [f"Invented comment number {number}." for number in range(1200)]
    with pytest.raises(BackendError, match=r"\n1,100 of the 1,200 texts are finished, and"):
        coded(failing(1101, down()), texts=texts, variables="tone", state=state)


def test_a_budget_error_says_so_too_and_still_brings_the_run(state: Path, tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(BudgetError) as without:
        coded(FakeBackend(model), ledger=Ledger(path, budget=Budget(call_limit=7)))
    path.unlink()
    with pytest.raises(BudgetError) as caught:
        coded(FakeBackend(model), ledger=Ledger(path, budget=Budget(call_limit=7)), state=state)
    assert str(caught.value) == (
        f"{without.value}\n2 of the 7 texts are finished, and their answers are in {state}. Once "
        "the problem is solved, make the same call again: it asks only for the rest."
    )
    assert (caught.value.limit, caught.value.allowed, caught.value.used) == ("calls", 7, 7)
    assert timeless(caught.value.run) == timeless(without.value.run)
    # With the same budget, the same call stops at once. The run in the error did not get longer.
    with pytest.raises(BudgetError) as again:
        coded(FakeBackend([]), ledger=Ledger(path, budget=Budget(call_limit=7)), state=state)
    stopped = again.value.run
    assert stopped.started_at == caught.value.run.started_at
    assert stopped.finished_at == stopped.results[-1].created_at
    run = coded(FakeBackend(model), ledger=Ledger(path), state=state)
    assert timeless(run) == timeless(coded(FakeBackend(model)))


def test_without_a_state_file_an_error_is_as_it_was() -> None:
    error = down()
    with pytest.raises(BackendError) as caught:
        coded(failing(7, error))
    assert caught.value is error
    assert error.args == ("The server is down.",)


# A last line that was cut off --------------------------------------------------------------------


@pytest.mark.parametrize("recipe", RECIPES)
def test_a_run_goes_on_from_a_file_cut_at_any_byte(
    recipe: str, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "fsync", lambda descriptor: None)  # some thousand files, for speed
    texts = {unit: TEXTS[unit] for unit in ("شارع", 1)}
    settings = {"texts": texts} if recipe == "per_unit" else {"texts": texts, "variables": "tone"}
    expected = timeless(coded(FakeBackend(model), recipe, state=state, **settings))
    held = state.read_bytes()
    first, second = (number + 1 for number, byte in enumerate(held[:-1]) if byte == ord("\n"))
    for cut in range(first, len(held) + 1):
        state.write_bytes(held[:cut])
        backend = FakeBackend(model)
        assert timeless(coded(backend, recipe, state=state, **settings)) == expected
        # A line without its line end is whole. The first text takes two calls, the other one.
        assert len(backend.calls) == (3 if cut < second - 1 else 1 if cut < len(held) - 1 else 0)
        assert state.read_bytes().count(b"\n") == held.count(b"\n")
        assert state.read_bytes().startswith(held[: first if cut < second - 1 else second])


def test_what_is_left_of_a_line_never_stays_in_the_file(state: Path) -> None:
    """Also when it is followed by empty lines, or by the zeros that some disks leave."""
    coded(FakeBackend(model), state=state)
    *whole, last = state.read_bytes().splitlines(keepends=True)
    for rest in (
        last[:-9],
        last[:-9] + b"\n",
        last[:40] + b"\n\n \n",
        b"\0" * 512,
        last[:9] + b"\0",
    ):
        state.write_bytes(b"".join(whole) + rest)
        backend = FakeBackend(model)
        coded(backend, state=state)
        assert len(backend.calls) == 1
        assert state.read_bytes().startswith(b"".join(whole) + b'{"unit":"c7","codes"')
        assert len(state.read_bytes().splitlines()) == len(whole) + 1


def test_empty_lines_are_passed_over(state: Path) -> None:
    coded(FakeBackend(model), state=state)
    state.write_bytes(state.read_bytes().replace(b"\n", b"\n\n  \r\n"))
    assert len(coded(FakeBackend([]), state=state).results) == 14


# Two programs on one file ------------------------------------------------------------------------

CHANGED = (
    "The state file run-state.jsonl has changed since this run last wrote to it. Another program "
    "may be using it, and only one can at a time. This run stopped and wrote nothing more to it. "
    "Let the other program finish, or stop it, and make the same call again."
)


def test_a_second_program_on_the_file_stops_the_first(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(state.parent)
    others = []

    def answer(messages: list[dict[str, str]]) -> str:
        if len(first.calls) == 5:  # another program makes the same call meanwhile
            others.append(coded(FakeBackend(model), state=state.name))
        return model(messages)

    first = FakeBackend(answer)
    with pytest.raises(RuntimeError) as caught:
        coded(first, state=state.name)
    assert str(caught.value) == CHANGED
    assert len(first.calls) == 6  # the open text takes two calls, and then its line is refused
    assert timeless(coded(FakeBackend([]), state=state.name)) == timeless(others[0])


def test_a_file_that_is_gone_stops_the_run(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(state.parent)

    def answer(messages: list[dict[str, str]]) -> str:
        if len(backend.calls) == 5:
            state.unlink()
        return model(messages)

    backend = FakeBackend(answer)
    with pytest.raises(RuntimeError) as caught:
        coded(backend, state=state.name)
    assert str(caught.value) == CHANGED
    assert not state.exists()


def test_a_line_that_another_program_ends_meanwhile_is_not_cut_off(state: Path) -> None:
    """The other program had written half of its line when this one read the file."""
    coded(FakeBackend(model), "per_unit", state=state)
    held = state.read_bytes()
    state.write_bytes(held[:-20])

    def check(codes: dict[str, str]) -> bool:
        state.write_bytes(held)
        return RULE.check(codes)

    slow = Rule(text=RULE.text, variables=RULE.variables, check=check)
    with pytest.raises(RuntimeError, match="Another program may be using it"):
        coded(FakeBackend([]), "per_unit", state=state, rules=[slow])
    assert state.read_bytes() == held


def test_a_run_that_goes_on_says_so_in_the_log(
    state: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(Stop):
        coded(stopping(6), state=state)  # the text 1 is finished, and the stance of "1"
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="reliacode._state"):
        coded(FakeBackend(model), state=state)
    assert [record.getMessage() for record in caplog.records if "state" in record.name] == [
        f"Going on with the state file {state}: 1 of the 7 texts are finished."
    ]


# What the file holds -----------------------------------------------------------------------------

#: A finished run of the first four texts, one call per text, as version 1 of the format has it.
VERSION_1 = FIXTURES / "code_state_v1.jsonl"
FIRST_FOUR = dict(list(TEXTS.items())[:4])


def test_the_file_is_written_as_version_1_of_the_format(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When this fails, a file from an earlier reliacode may no longer go on. A new field in an
    answer's record is fine if the next test passes. Anything else needs a new STATE_VERSION."""
    monkeypatch.setattr(reliacode, "__version__", "0.1.0")
    monkeypatch.setattr(reliacode.coding, "utc_now", lambda: NOON)
    monkeypatch.setattr(reliacode.backends, "utc_now", lambda: NOON)
    coded(FakeBackend(model, tokens=(40, 6)), "per_unit", texts=FIRST_FOUR, state=state)
    assert state.read_bytes() == VERSION_1.read_bytes()


def test_a_file_of_version_1_still_goes_on(state: Path) -> None:
    for lines in range(1, 6):
        held = VERSION_1.read_bytes().splitlines(keepends=True)[:lines]
        state.write_bytes(b"".join(held))
        backend = FakeBackend(model, tokens=(40, 6))
        run = coded(backend, "per_unit", texts=FIRST_FOUR, state=state)
        assert len(backend.calls) == {1: 6, 2: 5, 3: 3, 4: 2, 5: 0}[lines]
        assert run.started_at == NOON
        assert run.table() == [
            {"unit": 1, "stance": "support", "tone": "polite"},
            {"unit": "1", "stance": "oppose", "tone": "polite"},
            {"unit": "c3", "stance": "oppose", "tone": "rude"},
            {"unit": "c4", "stance": None, "tone": None},
        ]


@pytest.mark.parametrize("recipe", RECIPES)
def test_no_text_and_no_key_gets_into_the_file(
    recipe: str, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server refuses the third call and echoes the text and the key. A stop leaves no more of
    them in the file than a run without one."""
    key, mark = "test-" + secrets.token_urlsafe(24), secrets.token_hex(12)
    monkeypatch.setenv("RELIACODE_TEST_API_KEY", key)
    texts = {f"c{number}": f"A private comment, {mark}." for number in range(4)}
    asked = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        if len(asked) == 3:
            echo = f"Cannot read {request.read().decode()} with the key {key}"
            return httpx.Response(400, json={"error": {"message": echo}})
        return server(request)

    backend = local(api_key_env="RELIACODE_TEST_API_KEY", transport=httpx.MockTransport(answer))
    with pytest.raises(BackendError):
        coded(backend, recipe, texts=texts, state=state)
    held = state.read_bytes()
    coded(backend, recipe, texts=texts, state=state)
    assert key in asked[0].headers["authorization"] and mark.encode() in asked[0].read()
    for each in (held, state.read_bytes()):
        assert each.count(b"\n") > 1
        for secret in (key, mark, "private", "Cannot read", "RELIACODE_TEST_API_KEY"):
            assert secret.encode() not in each


def test_an_answer_that_quotes_a_text_is_kept_as_it_came(state: Path) -> None:
    """So the file needs as much care as the texts."""
    coded(FakeBackend(model), state=state)
    line = json.loads(state.read_bytes().splitlines()[7])
    assert (line["unit"], line["codes"]) == ("c4", {"stance": None})
    assert [answer["text"] for answer in line["responses"]] == [
        "Well: Text to code:\n\nThe writer mumbles."
    ] * 2


def test_half_an_emoji_goes_into_the_file_and_comes_back(state: Path) -> None:
    """JSON can hold one, and UTF-8 cannot, so its line has it as an escape."""
    texts = {"half \ud83d": "The lane is a gift to this street."}
    answer = '{"code": "support", "why": "\ud83d"}'
    run = coded(FakeBackend([answer]), texts=texts, variables="stance", state=state)
    assert rb"half \ud83d" in state.read_bytes()
    again = coded(FakeBackend([]), texts=texts, variables="stance", state=state)
    assert timeless(again) == timeless(run)
    assert again.results[0].answers == (answer,)
