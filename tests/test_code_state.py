"""code() with a state file: every finished answer is kept, the same call goes on after a stop, and
the result is that of a run without a stop, apart from the times.

Every codebook, text and answer here is invented.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from helpers import yaml_text
from reliacode import (
    CodingRun,
    FakeBackend,
    Ledger,
    Rule,
    code,
    parse_codebook,
)

CODEBOOK = parse_codebook(
    yaml_text(
        """
        name: street-comments
        version: "1.0"
        variables:
          - name: stance
            definition: What the comment says about the new bus lane.
            categories:
              - code: support
                definition: The comment is for the bus lane.
              - code: oppose
                definition: The comment is against the bus lane.
          - name: tone
            definition: How the comment speaks to other people.
            categories:
              - code: polite
                definition: The comment insults nobody.
              - code: rude
                definition: The comment insults somebody.
        """
    )
)
RULE = Rule(
    text="A comment for the bus lane is polite.",
    variables=["stance", "tone"],
    check=lambda codes: codes["stance"] != "support" or codes["tone"] == "polite",
)
#: The ids 1 and "1" are two texts, and the texts hold whatever could end a line too early.
TEXTS = {
    1: "The lane is a gift to this street.",
    "1": "The writer hesitates.\nThen the noise wins,\r\nin three lines.",
    "c3": "Only fools want this noise.",
    "c4": "The writer mumbles.",
    "شارع": "شارع أفضل للجميع. The writer hesitates 🚌",
    "c6": "One line\u2028and another, for some programs.",
    "c7": "You are fools, but thank you for the lane.",
}
RECIPES = ["per_variable", "per_unit"]
#: How many calls a run without a stop makes, second asks included.
CALLS = {"per_variable": 20, "per_unit": 11}


class Stop(BaseException):
    """A stop that no code expects, such as Ctrl+C."""


def model(messages: list[dict[str, str]]) -> str:
    """A scripted coder. The messages alone decide its answer. When the writer hesitates, only its
    second answer can be used, and when the writer mumbles, none can. Those answers quote the
    text, as the answers of a real model may."""
    text, ask = messages[1]["content"], len(messages) // 2
    if "mumbles" in text or ("hesitates" in text and ask == 1):
        return f"Well: {text}"
    codes = {
        "stance": "oppose" if "noise" in text else "support",
        "tone": "rude" if "fools" in text else "polite",
    }
    asked = [name for name in codes if f"Variable: {name}" in messages[0]["content"]]
    return json.dumps(codes if len(asked) == 2 else {"code": codes[asked[0]]})


def stopping(at: int) -> FakeBackend:
    """The scripted coder, stopped before it answers call number ``at``."""

    def answer(messages: list[dict[str, str]]) -> str:
        if len(backend.calls) == at:
            raise Stop
        return model(messages)

    backend = FakeBackend(answer)
    return backend


def coded(backend: Any, recipe: str = "per_variable", **settings: Any) -> CodingRun:
    rules = [RULE] if recipe == "per_unit" else None
    call = {"backend": backend, "recipe": recipe, "rules": rules} | settings
    return code(CODEBOOK, call.pop("texts", TEXTS), **call)


def timeless(run: CodingRun) -> dict[str, Any]:
    """A run without its times, the one thing that a stop may change."""
    data = run.model_dump()
    del data["started_at"], data["finished_at"]
    for result in data["results"]:
        for answer in result["responses"]:
            del answer["created_at"]
    return data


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
    run = coded(FakeBackend(model), recipe, state=state)
    held = state.read_bytes()
    backend = FakeBackend([])
    again = coded(backend, recipe, state=state)
    assert backend.calls == []
    assert state.read_bytes() == held
    # The times are the first run's own. It ended with its last answer.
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
