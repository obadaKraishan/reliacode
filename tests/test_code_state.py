"""code() with a state file: every finished answer is kept, the same call goes on after a stop, and
the result is that of a run without a stop, apart from the times.

Every codebook, text and answer here is invented.
"""

import json
import logging
import os
import secrets
from pathlib import Path
from typing import Any

import httpx
import pytest

import reliacode
from helpers import FIXTURES, NOON, FakeBatchAPI, completion, yaml_text
from reliacode import (
    AnthropicBackend,
    BackendError,
    Budget,
    BudgetError,
    CodingRun,
    FakeBackend,
    Ledger,
    OpenAICompatibleBackend,
    Rule,
    code,
    code_in_batches,
    parse_codebook,
)

CODEBOOK_TEXT = yaml_text(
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
CODEBOOK = parse_codebook(CODEBOOK_TEXT)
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
    return code(call.pop("codebook", CODEBOOK), call.pop("texts", TEXTS), **call)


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


# A file from another run -------------------------------------------------------------------------


def refused(state: Path, backend: Any = None, *args: Any, **settings: Any) -> str:
    """What the error says to a call that cannot use the file. Nothing is asked or written."""
    held = state.read_bytes()
    backend = FakeBackend([]) if backend is None else backend
    with pytest.raises(ValueError) as caught:
        coded(backend, *args, state=state, **settings)
    assert state.read_bytes() == held
    assert list(state.parent.glob("*.partial")) == []
    return str(caught.value).replace(str(state), state.name)


def differs(*lines: str) -> str:
    return (
        "The state file run-state.jsonl belongs to another run, so this call cannot go on with it. "
        "What differs:\n" + "".join(f"- {line}\n" for line in lines) + "Give this run a state file "
        "of its own, or make the call that the file was started with."
    )


def short(codebook: reliacode.Codebook) -> str:
    return codebook.content_hash()[: len("sha256:123456789abc")]


NEW_CODEBOOK = parse_codebook(CODEBOOK_TEXT.replace('"1.0"', '"1.1"'))
NO_VERSION = parse_codebook(CODEBOOK_TEXT.replace('version: "1.0"\n', ""))
OTHER_RULE = RULE.model_copy(update={"text": "A rude comment is against the bus lane."})
OTHER_WORDS = TEXTS | {"c7": "Other words for the same id."}


@pytest.mark.parametrize(
    ("changes", "line"),
    [
        (
            {"codebook": NEW_CODEBOOK},
            f'codebook: "street-comments" 1.0 ({short(CODEBOOK)}) in the file, '
            f'"street-comments" 1.1 ({short(NEW_CODEBOOK)}) in this call',
        ),
        (
            {"codebook": NO_VERSION},
            f'codebook: "street-comments" 1.0 ({short(CODEBOOK)}) in the file, '
            f'"street-comments" ({short(NO_VERSION)}) in this call',
        ),
        ({"texts": {1: TEXTS[1]}}, "texts: 7 in the file, 1 in this call"),
        ({"texts": list(TEXTS.values())}, "texts: as many as in the file, but with other ids"),
        (
            {"texts": OTHER_WORDS},
            "texts: the ids are the same, but the words of at least one text are not",
        ),
        ({"variables": "stance"}, 'variables: "stance", "tone" in the file, "stance" in this call'),
        (
            {"recipe": "per_unit", "rules": None},
            'recipe: "per_variable" in the file, "per_unit" in this call',
        ),
        ({"attempts": 3}, "attempts: 2 in the file, 3 in this call"),
        (
            {"backend": FakeBackend([], model="another-model")},
            'model: "fake-model" in the file, "another-model" in this call',
        ),
    ],
)
def test_a_file_from_another_run_is_refused(
    state: Path, changes: dict[str, Any], line: str
) -> None:
    coded(FakeBackend(model), state=state)
    assert refused(state, **changes) == differs(line)


def test_a_file_from_a_run_with_other_rules_is_refused(state: Path) -> None:
    coded(FakeBackend(model), "per_unit", state=state)
    words = "rules: their sentences or their variables are not the same"
    for rules in ([OTHER_RULE], [RULE, OTHER_RULE], None):
        assert refused(state, None, "per_unit", rules=rules) == differs(words)
    assert refused(state, attempts=1) == differs(
        'recipe: "per_unit" in the file, "per_variable" in this call',
        words,
        "attempts: 2 in the file, 1 in this call",
    )


def test_a_file_from_a_version_with_another_prompt_is_refused(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reliacode, "__version__", "0.1.0")
    coded(FakeBackend(model), state=state)
    monkeypatch.setattr(reliacode.coding, "PROMPT_VERSION", 2)
    assert refused(state) == differs(
        "prompt: the reliacode that started the file words it in another way than this one"
    )
    monkeypatch.setattr(reliacode, "__version__", "0.2.0")
    assert refused(state) == differs(
        "prompt: reliacode 0.1.0, which started the file, words it in another way than this "
        "version, 0.2.0"
    )
    # Another codebook has another prompt anyway, so nothing is said of the version.
    assert "prompt" not in refused(state, codebook=NEW_CODEBOOK)


def test_another_version_with_the_same_prompt_goes_on(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run names the version that started it, since most of its answers can be from then."""
    monkeypatch.setattr(reliacode, "__version__", "0.1.0")
    with pytest.raises(Stop):
        coded(stopping(5), state=state)
    monkeypatch.setattr(reliacode, "__version__", "0.2.0")
    assert coded(FakeBackend(model), state=state).reliacode_version == "0.1.0"


# The settings of a backend -----------------------------------------------------------------------


def server(request: httpx.Request) -> httpx.Response:
    """A stand-in for a model server, which answers as the scripted coder does."""
    return httpx.Response(200, json=completion(model(json.loads(request.read())["messages"])))


def local(
    base_url: str = "http://localhost:11434/v1", model: str = "granite4:3b", **settings: Any
) -> OpenAICompatibleBackend:
    settings = {"seed": 1, "transport": httpx.MockTransport(server)} | settings
    return OpenAICompatibleBackend(base_url, model, **settings)


def no_server(request: httpx.Request) -> httpx.Response:
    raise AssertionError("nothing should be asked")


@pytest.mark.parametrize(
    ("changes", "line"),
    [
        (
            {"base_url": "http://localhost:8000/v1"},
            'base_url: "http://localhost:11434/v1" in the file, "http://localhost:8000/v1" in this '
            "call",
        ),
        (
            {"model": "granite4:small-h"},
            'model: "granite4:3b" in the file, "granite4:small-h" in this call',
        ),
        ({"temperature": 0.7}, "temperature: 0.0 in the file, 0.7 in this call"),
        ({"temperature": None}, "temperature: 0.0 in the file, not set in this call"),
        ({"seed": None}, "seed: 1 in the file, not set in this call"),
        ({"max_tokens": 50}, "max_tokens: not set in the file, 50 in this call"),
        ({"structured_output": False}, "structured_output: True in the file, False in this call"),
        (
            {"extra_body": {"reasoning_effort": "low"}},
            'extra_body: not set in the file, {"reasoning_effort": "low"} in this call',
        ),
        (
            {"extra_body": {"template": "x" * 200}},
            "extra_body: not the same in the file and in this call",
        ),
    ],
)
def test_a_file_from_a_run_with_other_settings_is_refused(
    state: Path, changes: dict[str, Any], line: str
) -> None:
    coded(local(), state=state)
    assert refused(state, local(**changes, transport=httpx.MockTransport(no_server))) == (
        differs(line)
    )


def test_several_settings_are_named_at_once(state: Path) -> None:
    coded(local(), state=state)
    assert refused(state, local(model="granite4:small-h", temperature=0.7)) == differs(
        'model: "granite4:3b" in the file, "granite4:small-h" in this call',
        "temperature: 0.0 in the file, 0.7 in this call",
    )


def test_the_key_the_timeout_and_the_retries_do_not_count(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LAB_API_KEY", "a-made-up-key")
    coded(local(), state=state)
    other = local(
        api_key_env="LAB_API_KEY",
        timeout=5,
        max_retries=0,
        transport=httpx.MockTransport(no_server),
    )
    assert len(coded(other, state=state).results) == 14


def test_the_settings_of_the_anthropic_backend_count(state: Path) -> None:
    with pytest.raises(Stop):
        coded(stopping(1), state=state)
    ours = AnthropicBackend("claude-haiku-5-5", cache="1h", thinking={"type": "adaptive"})
    assert refused(state, ours) == differs(
        "backend: FakeBackend in the file, AnthropicBackend in this call",
        'model: "fake-model" in the file, "claude-haiku-5-5" in this call',
    )
    state.unlink()
    with pytest.raises(BackendError):  # there is no key, so nothing can be asked
        coded(ours, state=state)
    assert refused(state, AnthropicBackend("claude-haiku-5-5", effort="low")) == differs(
        'cache: "1h" in the file, not set in this call',
        'thinking: {"type": "adaptive"} in the file, not set in this call',
        'effort: not set in the file, "low" in this call',
    )


class Lab:
    """A backend of the user's own, with settings that can be compared and some that cannot."""

    def __init__(self, temperature: float = 0, seed: int | None = None, threads: int = 8) -> None:
        self.model = "lab-model"
        self.temperature = temperature
        self.seed = seed
        self.base_url = "http://lab.example/v1"
        self.endpoint = "http://lab.example/v1?key=a-made-up-key"
        self.extra_body = {"api_key": "a-made-up-key"}
        self.thinking = {"type": "adaptive"}
        self.effort = object()
        self.threads = threads

    @property
    def max_tokens(self) -> int:
        raise RuntimeError("The lab's server is switched off.")

    def complete(self, messages: Any, *, json_schema: Any = None) -> reliacode.Response:
        return FakeBackend(model).complete(messages, json_schema=json_schema)


def test_of_a_backend_of_your_own_the_known_plain_settings_count(state: Path) -> None:
    coded(Lab(), state=state)
    assert b"a-made-up-key" not in state.read_bytes()
    assert json.loads(state.read_bytes().split(b"\n")[0])["run"]["backend"] == {
        "class": "Lab",
        "base_url": "http://lab.example/v1",
        "model": "lab-model",
        "temperature": 0,
        "thinking": {"type": "adaptive"},
    }
    assert refused(state, Lab(temperature=0.5, seed=7)) == differs(
        "temperature: 0 in the file, 0.5 in this call",
        "seed: not set in the file, 7 in this call",
    )


def test_other_settings_of_a_backend_of_your_own_cannot_be_checked(state: Path) -> None:
    coded(Lab(), state=state)
    assert len(coded(Lab(temperature=0.0, threads=16), state=state).results) == 14


# A file that is not a state file, and the path ---------------------------------------------------


@pytest.mark.parametrize(
    "held",
    [
        b"unit,text\n1,The lane is a gift to this street.\n",
        b'{"unit": "c01", "codes": {"stance": "support"}}\n',
        b'{"reliacode_coding_state": 2, "from": "a later version"}\n',
        b'{"reliacode_coding_state": 1, "started_at": "2026-12-28T15:04:11"}\n',
        b'{"reliacode_coding_state": 1,\n',
        b"\n",
        b"\xff\xfe\x00",
    ],
)
def test_a_file_that_is_not_a_state_file_is_refused(state: Path, held: bytes) -> None:
    state.write_bytes(held)
    assert refused(state) == (
        "The file run-state.jsonl is not a state file that this version of code() can read. It was "
        "left as it is. Give the run another file name, or check the path."
    )


def test_the_two_kinds_of_state_file_refuse_each_other(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-made-up-key")
    api = FakeBatchAPI(lambda custom_id, params: '{"code": "support"}', polls=0)
    backend = AnthropicBackend("claude-haiku-5-5", transport=api.transport)
    texts = ["The lane is a gift to this street."]

    def batches() -> None:
        code_in_batches(
            CODEBOOK, texts, backend=backend, variables="stance", state=state, report=lambda _: None
        )

    batches()
    assert refused(state) == (
        "The file run-state.jsonl is a state file of code_in_batches(), and code() cannot go on "
        "with it. Give this run a file of its own."
    )
    state.unlink()
    for at in (1, 2, 5):  # a file with no finished text, with one, and with more
        with pytest.raises(Stop):
            coded(stopping(at), state=state)
        held, asked = state.read_bytes(), len(api.requests)
        with pytest.raises(ValueError) as caught:
            batches()
        assert str(caught.value).replace(str(state), state.name) == (
            "The file run-state.jsonl is a state file of code(), and code_in_batches() cannot go "
            "on with it. Give this run a file of its own."
        )
        assert (state.read_bytes(), len(api.requests)) == (held, asked)


def test_an_empty_file_is_a_new_one(state: Path) -> None:
    state.touch()
    coded(FakeBackend(model), state=state)
    assert len(state.read_bytes().splitlines()) == 1 + 14


def test_a_path_that_cannot_be_used_is_explained(tmp_path: Path) -> None:
    backend = FakeBackend([])
    for state in (7, "", " ", ["run-state.jsonl"]):
        with pytest.raises(TypeError) as wrong:
            coded(backend, state=state)
        assert str(wrong.value) == 'state should be a file name, such as "run-state.jsonl".'
    with pytest.raises(ValueError) as folder:
        coded(backend, state=tmp_path)
    assert str(folder.value) == (
        f"The state path {tmp_path} is a folder. Give a file name inside it."
    )
    with pytest.raises(FileNotFoundError) as missing:
        coded(backend, state=str(tmp_path / "results" / "run-state.jsonl"))
    assert str(missing.value) == (
        f"The folder for the state file does not exist: {tmp_path / 'results'}. Create it first."
    )


def test_the_state_file_cannot_be_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("run.jsonl", str(tmp_path / "run.jsonl"), Path("run.jsonl")):
        with pytest.raises(ValueError) as caught:
            coded(FakeBackend([]), state=name, ledger=Ledger("run.jsonl"))
        assert str(caught.value) == (
            f"state and ledger name the same file, {name}. Give each its own."
        )
    ledger = Ledger("run.jsonl")
    ledger.path.unlink()  # moved away since: the names still say it
    with pytest.raises(ValueError, match="the same file"):
        coded(FakeBackend([]), state="run.jsonl", ledger=ledger)


def test_other_arguments_are_checked_before_the_file_is_touched(state: Path) -> None:
    for wrong in ({"attempts": 0}, {"texts": []}, {"variables": []}):
        with pytest.raises(ValueError):
            coded(FakeBackend([]), state=state, **wrong)
    assert not state.exists()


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


# Lines that cannot be used -----------------------------------------------------------------------


def edited(state: Path, number: int, new: bytes | dict[str, Any]) -> None:
    """Change line ``number``, as an editor or another program would: the whole line, or some of
    its fields."""
    lines = state.read_bytes().splitlines(keepends=True)
    if isinstance(new, dict):
        new = json.dumps(json.loads(lines[number - 1]) | new).encode() + b"\n"
    lines[number - 1] = new
    state.write_bytes(b"".join(lines))


EDITED = "A stop can only cut off the last line, so something else has changed this file."


def unusable(
    *lines: str, more: int = 0, why: str = EDITED, way_out: str = "Put back a copy of it"
) -> str:
    count = len(lines) + more
    return (
        f"The state file run-state.jsonl cannot be used, because of {count} "
        f"{'line' if count == 1 else 'lines'}:\n"
        + "".join(f"- {line}\n" for line in lines)
        + (f"- and {more} more.\n" if more else "")
        + f"{why} Nothing was asked, and the file was left as it is. {way_out}, or delete the "
        "lines named here: their texts are then asked again."
    )


@pytest.mark.parametrize(
    ("new", "problem"),
    [
        (b'{"unit":"1","codes":{"sta\n', "is not complete JSON."),
        (b"\xff\xfe\n", "is not complete JSON."),
        (b"[]\n", "is not a line that code() writes."),
        (b'"stance"\n', "is not a line that code() writes."),
        ({"note": "mine"}, "is not a line that code() writes."),
        ({"unit": True}, "is not a line that code() writes."),
        ({"unit": 1.0}, "is not a line that code() writes."),
        ({"responses": []}, "is not a line that code() writes."),
        ({"responses": ["support"]}, "is not a line that code() writes."),
        ({"unit": "c99"}, "is for a text or a variable that is not in this run."),
        ({"codes": {}}, "is for a text or a variable that is not in this run."),
        ({"codes": {"topic": None}}, "is for a text or a variable that is not in this run."),
        ({"codes": {"stance": "support"}}, "has other codes than its answers give now."),
        ({"codes": {"stance": None}}, "has other codes than its answers give now."),
    ],
)
def test_a_line_that_cannot_be_used_is_refused_with_its_number(
    state: Path, new: bytes | dict[str, Any], problem: str
) -> None:
    """Line 4 is for the text "1" and its stance."""
    coded(FakeBackend(model), state=state)
    edited(state, 4, new)
    assert refused(state) == unusable(f"Line 4 {problem}")


def test_a_line_with_an_answer_too_few_or_too_many_is_refused(state: Path) -> None:
    coded(FakeBackend(model), state=state)
    held = state.read_bytes()
    first, second = json.loads(held.splitlines()[3])["responses"]
    for answers in ([first], [second, second], [first, second, second]):
        state.write_bytes(held)
        edited(state, 4, {"responses": answers})
        words = "Line 4 has other codes than its answers give now."
        assert refused(state) == unusable(words)


def test_a_field_that_looks_like_a_credential_is_refused_and_not_quoted(state: Path) -> None:
    coded(FakeBackend(model), state=state)
    (answer,) = json.loads(state.read_bytes().splitlines()[1])["responses"]
    answer["parameters"]["extra_body"] = {"api_key": "a-made-up-key"}
    edited(state, 2, {"responses": [answer]})
    assert refused(state) == unusable("Line 2 is not a line that code() writes.")


@pytest.mark.parametrize(
    ("recipe", "number", "words"),
    [
        ("per_variable", 2, 'repeats line 2 (text 1, variable "stance").'),
        ("per_variable", 7, 'repeats line 7 (the text "c3", variable "tone").'),
        ("per_unit", 2, "repeats line 2 (text 1)."),
        ("per_unit", 4, 'repeats line 4 (the text "c3").'),
    ],
)
def test_a_repeated_line_is_refused(state: Path, recipe: str, number: int, words: str) -> None:
    coded(FakeBackend(model), recipe, state=state)
    lines = state.read_bytes().splitlines(keepends=True)
    state.write_bytes(b"".join([*lines, lines[number - 1]]))
    assert refused(state, None, recipe) == unusable(f"Line {len(lines) + 1} {words}")


def test_many_lines_are_counted_and_ten_are_named(state: Path) -> None:
    coded(FakeBackend(model), state=state)
    for number in range(2, 15):
        edited(state, number, b"{\n")
    edited(state, 15, {"unit": "c99"})
    named = [f"Line {number} is not complete JSON." for number in range(2, 12)]
    assert refused(state) == unusable(*named, more=4)


def test_without_the_lines_named_their_texts_are_asked_again(state: Path) -> None:
    expected = coded(FakeBackend(model), state=state)
    for number in (3, 9):
        edited(state, number, b"{\n")
    assert "- Line 3 is not complete JSON.\n- Line 9 is not complete JSON.\n" in refused(state)
    edited(state, 9, b"")
    edited(state, 3, b"")
    backend = FakeBackend(model)
    assert timeless(coded(backend, state=state)) == timeless(expected)
    assert len(backend.calls) == 1 + 2  # the tone of text 1, and that of "c4", which asks twice


def test_a_rule_whose_check_has_changed_is_noticed(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file holds a rule's sentence, not its check. Another check gives other codes for "c3",
    which is against the lane and rude."""
    monkeypatch.setattr(reliacode, "__version__", "0.1.0")
    coded(FakeBackend(model), "per_unit", state=state)
    back = "Go back to what the file was started with"
    line = "Line 4 has other codes than its answers give now."
    stricter = Rule(text=RULE.text, variables=RULE.variables, check=lambda codes: False)
    lenient = Rule(text=RULE.text, variables=RULE.variables, check=lambda codes: True)
    polite = Rule(
        text=RULE.text, variables=RULE.variables, check=lambda codes: codes["tone"] == "polite"
    )
    assert refused(state, None, "per_unit", rules=[polite]) == unusable(
        line, why="The check of a rule may have changed.", way_out=back
    )
    # Without any usable answer, "c4" and "c7" have the same codes under the stricter check: none.
    assert "because of 5 lines" in refused(state, None, "per_unit", rules=[stricter])
    assert "- Line 8 has other codes" in refused(state, None, "per_unit", rules=[lenient])
    monkeypatch.setattr(reliacode, "__version__", "0.2.0")
    assert refused(state, None, "per_unit", rules=[polite]) == unusable(
        line,
        why="The check of a rule may have changed, or the version of reliacode (0.1.0 in the file, "
        "0.2.0 now).",
        way_out=back,
    )
    # Damage is named first, since a stop explains neither.
    edited(state, 3, b"{\n")
    assert refused(state, None, "per_unit", rules=[polite]) == unusable(
        "Line 3 is not complete JSON.",
        line,
        why=f"{EDITED} The check of a rule may have changed, or the version of reliacode (0.1.0 in "
        "the file, 0.2.0 now).",
    )


def test_a_version_that_reads_answers_in_another_way_is_noticed(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reliacode, "__version__", "0.1.0")
    coded(FakeBackend(model), state=state)
    monkeypatch.setattr(reliacode, "__version__", "0.2.0")
    edited(state, 4, {"codes": {"stance": "support"}})
    assert refused(state) == unusable(
        "Line 4 has other codes than its answers give now.",
        why="The version of reliacode has changed (0.1.0 in the file, 0.2.0 now).",
        way_out="Go back to what the file was started with",
    )


def test_a_check_that_fails_on_an_answer_in_the_file_is_explained(state: Path) -> None:
    coded(FakeBackend(model), "per_unit", state=state)
    broken = Rule(text=RULE.text, variables=RULE.variables, check=lambda codes: codes["topic"])
    assert "The check of rule 1" in refused(state, None, "per_unit", rules=[broken])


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
