"""What code() refuses about a state file, word for word: a file from another run, a file that is
not a state file, a path that cannot be used, and lines that cannot be used. Nothing is asked then,
and the file stays as it is."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import reliacode
from helpers import FakeBatchAPI
from reliacode import (
    AnthropicBackend,
    BackendError,
    FakeBackend,
    Ledger,
    Rule,
    code_in_batches,
    parse_codebook,
)
from state_case import (
    CODEBOOK,
    CODEBOOK_TEXT,
    RULE,
    TEXTS,
    Stop,
    coded,
    local,
    model,
    no_server,
    stopping,
    timeless,
)


@pytest.fixture
def state(tmp_path: Path) -> Path:
    return tmp_path / "run-state.jsonl"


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
