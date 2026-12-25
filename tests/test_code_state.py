"""code() with a state file: every finished answer is kept, the same call goes on after a stop, and
the result is that of a run without a stop, apart from the times.

Every codebook, text and answer here is invented.
"""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import reliacode
from helpers import completion, yaml_text
from reliacode import (
    AnthropicBackend,
    CodingRun,
    FakeBackend,
    Ledger,
    OpenAICompatibleBackend,
    Rule,
    code,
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
    with pytest.raises(reliacode.BackendError):  # there is no key, so nothing can be asked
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
