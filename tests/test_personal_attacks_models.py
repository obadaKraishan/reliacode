"""The script that asks the two local models of the case study on personal attacks. A stand-in for
Ollama answers here: no test calls a model, and every comment is invented.

The comments of the study must not leave the computer, and nobody should see one by accident. So
there is a test for each way in which one could get out: another address, a model that runs
elsewhere, a proxy, an error message, a saved answer and the hash in a ledger."""

import gzip
import hashlib
import json
import re
import textwrap
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

import reliacode
from personal_attacks_case import CASE, NEITHER, SECOND_OLLAMA, Ollama, ask_models, load
from reliacode.coding import build_unit_prompt

GRANITE, GPT_OSS = ask_models.MODELS
COMMENTS = {str(n): f"invented comment {n} " + "and more " * n for n in range(1, 9)}
COMMENTS = {number: text.strip() for number, text in COMMENTS.items()}
TRIAL = {"test 1": "invented trial 1", "test 2": "invented trial 2"}
ATTACK = '{"attack": "attack", "aggression": "clear"}'


@pytest.fixture(autouse=True)
def away_from_the_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ask_models, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(ask_models, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(ask_models, "texts", lambda: COMMENTS)
    monkeypatch.setattr(ask_models, "texts_for_a_test", lambda: TRIAL)


def run(model: str, server: Ollama, waits: list[float] | None = None) -> None:
    """The longest comments and then the run, without waiting after an error."""
    ask_models.longest(model, transport=Ollama().transport)
    pause = (lambda _: None) if waits is None else waits.append
    ask_models.run_all(model, transport=server.transport, sleep=pause)


def saved(model: str, name: str) -> str:
    return (ask_models.RUNS / ask_models.folder_of(model) / name).read_text(encoding="utf-8")


def hash_of(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode()).hexdigest()}"


def test_the_set_up_says_what_the_script_does() -> None:
    text = (CASE / "SETUP.md").read_text(encoding="utf-8")
    codebook = reliacode.load_codebook(ask_models.CODEBOOK)
    prompt = build_unit_prompt(codebook)
    assert f"`{codebook.content_hash()}`" in text
    assert f"`{prompt.hash}`" in text
    assert set(re.findall(r"20\d{6}", text)) == {str(load.SEED)}
    assert (load.ARCHIVE, load.SAMPLE, load.TEST) == (6000, 300, 20)
    assert "**6,000 comments**" in text
    assert "**300 of the 6,000**" in text
    assert "**20 other comments**" in text
    assert f"more than {ask_models.MOST_WITHOUT_A_CODE:.0%} of a model's" in text

    asked = {}
    for model in ask_models.MODELS:
        server = Ollama()
        ask_models.try_out(model, transport=server.transport)
        asked[model] = server.bodies[0]
        assert (asked[model]["temperature"], asked[model]["seed"]) == (0, load.SEED)
        assert asked[model]["response_format"]["json_schema"]["schema"] == prompt.json_schema
        assert asked[model]["messages"][0]["content"] == prompt.system
    assert asked[GRANITE]["max_tokens"] == 100
    assert asked[GPT_OSS]["max_tokens"] == 2000
    assert "reasoning_effort" not in asked[GRANITE]
    assert asked[GPT_OSS]["reasoning_effort"] == "low"
    for row in (
        "| Temperature | 0 | 0 |",
        "| Seed | 20261225 | 20261225 |",
        "| Reasoning | none | effort `low` |",
        "| Longest answer | 100 tokens | 2,000 tokens, the reasoning included |",
        "| Context | 16,384 tokens | 16,384 tokens |",
        "| Cost | nothing per token | nothing per token |",
    ):
        assert row in text


def test_the_set_up_and_the_script_start_the_same_server() -> None:
    assert f"```bash\n{SECOND_OLLAMA}```" in (CASE / "SETUP.md").read_text(encoding="utf-8")
    assert textwrap.indent(SECOND_OLLAMA, "    ") in ask_models.__doc__
    # The script asks just the address where that server listens.
    server = httpx.URL(ask_models.SERVER)
    assert server.host == "127.0.0.1"
    assert f"OLLAMA_HOST={server.host}:{server.port} " in SECOND_OLLAMA


# Nothing leaves the computer --------------------------------------------------------------------


@pytest.mark.parametrize(
    "server",
    [
        "https://api.example.org/v1",
        "http://192.168.1.20:11434/v1",
        "http://localhost.example.org:11434/v1",
        "http://localhost@example.org:11434/v1",
        "http://127.0.0.1.example.org/v1",
        "localhost:11434/v1",  # without http:// in front, this is no address
    ],
)
def test_an_address_outside_this_computer_is_refused(server: str) -> None:
    with pytest.raises(SystemExit, match="is not an address of this computer"):
        ask_models.backend(GRANITE, server)
    with pytest.raises(SystemExit, match="is not an address of this computer"):
        ask_models.only_here(server, GRANITE)


@pytest.mark.parametrize(
    "server", ["http://localhost:1234/v1", "http://127.0.0.1:11434/v1", "http://[::1]:11434/v1"]
)
def test_every_name_of_this_computer_is_taken(server: str) -> None:
    assert ask_models.backend(GPT_OSS, server).base_url == server


@pytest.mark.parametrize("model", ["gpt-oss:120b-cloud", "gpt-oss:20b-Cloud", "some-model:cloud"])
def test_a_model_on_the_servers_of_ollama_is_refused(model: str) -> None:
    with pytest.raises(SystemExit, match="runs on Ollama's servers"):
        ask_models.backend(model)
    with pytest.raises(SystemExit, match="not for my-own-model"):
        ask_models.backend("my-own-model")


@pytest.mark.parametrize("step", [ask_models.try_out, ask_models.longest])
def test_a_model_elsewhere_under_a_plain_name_is_refused(step: Callable[..., None]) -> None:
    server = Ollama(remote=True)
    with pytest.raises(SystemExit, match="runs on another computer"):
        step(GRANITE, transport=server.transport)
    assert server.bodies == []


def test_a_proxy_gets_no_comment(monkeypatch: pytest.MonkeyPatch) -> None:
    """httpx sends requests through a proxy that is set on the computer, also those to localhost.
    The proxy here does not exist, so such a request would fail."""
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    server = Ollama()
    monkeypatch.setattr(ask_models, "direct", lambda: server.transport)
    ask_models.try_out(GRANITE)
    assert server.asked == list(TRIAL.values())


# The steps --------------------------------------------------------------------------------------


def test_the_trial_gives_the_time_and_shows_that_the_effort_matters(
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = Ollama()
    ask_models.try_out(GRANITE, transport=server.transport)
    printed = capsys.readouterr().out
    assert "2 comments finished: 0 asked a second time, 0 without a code (0.00%).\n" in printed
    assert "minutes for the 8 comments of the run." in printed
    assert "effort" not in printed
    ask_models.try_out(GPT_OSS, transport=server.transport)
    printed = capsys.readouterr().out
    assert "low effort: 40. With the model's own default: 220." in printed
    assert server.asked == list(TRIAL.values()) * 3
    assert ["reasoning_effort" in body for body in server.bodies] == [False] * 2 + [True] * 2 + [
        False
    ] * 2


def test_the_estimate_leaves_out_the_loading_of_the_model(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ollama loads the model at the first call, which can take minutes. The run does it once."""

    def answer(comment: str) -> str:
        if comment == TRIAL["test 1"]:
            time.sleep(0.2)
        return NEITHER

    ask_models.try_out(GRANITE, transport=Ollama(answer).transport)
    assert capsys.readouterr().out.splitlines()[1].startswith("0.0")
    # A second test counts its own calls only, although the ledger has those of both.
    for _ in range(2):
        ask_models.try_out(GPT_OSS, transport=Ollama().transport)
        assert "low effort: 40. With the model's own default: 220." in capsys.readouterr().out


def test_the_longest_comments_are_sent_once_and_their_answers_dropped(
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = Ollama(lambda comment: f"no code, but the comment: {comment}")
    ask_models.longest(GRANITE, transport=server.transport)
    assert server.asked == [COMMENTS[number] for number in "87654"]
    assert capsys.readouterr().out == (
        "Each of the five got an answer. The longest prompt has 700 tokens, and Ollama gives the "
        "model 16,384.\n"
    )
    folder = ask_models.RUNS / "granite4-3b"
    assert [path.name for path in folder.iterdir()] == ["longest-ledger.jsonl"]
    assert "invented" not in saved(GRANITE, "longest-ledger.jsonl")


@pytest.mark.parametrize(("model", "enough"), [(GRANITE, 700 + 200), (GPT_OSS, 700 + 4000)])
def test_a_context_that_could_cut_a_comment_is_refused(model: str, enough: int) -> None:
    """The longest prompt of the stand-in has 700 tokens. A second ask holds two answers."""
    ask_models.longest(model, transport=Ollama(context=enough).transport)
    with pytest.raises(SystemExit, match="Ollama could cut a comment"):
        ask_models.longest(model, transport=Ollama(context=enough - 1).transport)


def test_a_run_goes_on_after_an_error_and_asks_nothing_twice(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match=r"First run: ask_models\.py test granite4:3b"):
        ask_models.run_all(GRANITE, transport=Ollama().transport)
    failures = ["3", "6"]

    def answer(comment: str) -> str | int:
        if failures and comment == COMMENTS[failures[0]]:
            failures.pop(0)
            return 400
        return NEITHER

    server, waits = Ollama(answer), []
    run(GRANITE, server, waits)
    assert waits == [60, 60]
    # Only the two comments at which it stopped were asked again.
    assert server.asked == [COMMENTS[number] for number in "1233456678"]
    done = reliacode.CodingRun.model_validate_json(saved(GRANITE, "run.json"))
    assert len(done.results) == 2 * len(COMMENTS)
    notes = [json.loads(line) for line in saved(GRANITE, "starts-and-stops.jsonl").splitlines()]
    assert [(each["what"], each["finished"]) for each in notes] == [
        ("start", 0),
        ("stop", 2),
        ("start", 2),
        ("stop", 5),
        ("start", 5),
        ("end", 8),
    ]
    assert {each["id"] for each in notes if each["what"] == "start"} == {"a" * 12}
    assert (notes[-1]["memory_gb"], notes[-1]["context"]) == (13.0, 16_384)
    printed = capsys.readouterr().out
    assert "Stopped after 2 comments: " in printed
    assert "8 comments finished: 0 asked a second time, 0 without a code (0.00%)." in printed
    # The server repeated the comment in its error, and nobody sees it.
    assert "invented" not in printed + saved(GRANITE, "starts-and-stops.jsonl")


def test_a_run_that_does_not_get_on_gives_up() -> None:
    waits: list[float] = []
    server = Ollama(lambda comment: 400 if comment == COMMENTS["4"] else NEITHER)
    with pytest.raises(SystemExit, match="The run gives up") as error:
        run(GRANITE, server, waits)
    # Three comments, then the fourth one: once more after progress, and three times without.
    assert server.asked == [COMMENTS[number] for number in "1234444"]
    assert waits == [60, 60, 60]
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ or error.value.__context__ is None


def test_the_status_reads_a_run_that_goes_on(capsys: pytest.CaptureFixture[str]) -> None:
    ask_models.status(GRANITE)
    assert capsys.readouterr().out == (
        "0 comments finished: 0 asked a second time, 0 without a code (0.00%).\n"
    )
    odd = Ollama(lambda comment: "?" if comment == COMMENTS["2"] else NEITHER)
    run(GRANITE, odd)
    capsys.readouterr()
    state = ask_models.RUNS / "granite4-3b" / "state.jsonl"
    lines = state.read_text(encoding="utf-8").split("\n")
    # The fourth comment is only half written.
    state.write_text("\n".join([*lines[:4], lines[4][:50]]), encoding="utf-8")
    ask_models.status(GRANITE)
    printed = capsys.readouterr().out
    assert "3 comments finished: 1 asked a second time, 1 without a code (33.33%)." in printed
    assert "minutes left for 5 comments." in printed


def test_an_unforeseen_error_does_not_show_its_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fails(model: str, server: str) -> None:
        raise KeyError("invented comment 7")

    monkeypatch.setattr(ask_models, "check_files", lambda: None)
    monkeypatch.setitem(ask_models.STEPS, "status", fails)
    monkeypatch.setattr("sys.argv", ["ask_models.py", "status", GRANITE])
    with pytest.raises(SystemExit) as error:
        ask_models.main()
    assert str(error.value).startswith("KeyError in test_personal_attacks_models.py, line ")
    assert "invented" not in str(error.value) + "".join(capsys.readouterr())
    # A run that goes on with other settings is refused, and there the message helps.
    monkeypatch.setitem(ask_models.SETTINGS, GRANITE, {"max_tokens": 100})
    run(GRANITE, Ollama())
    monkeypatch.setitem(ask_models.SETTINGS, GRANITE, {"max_tokens": 90})
    with pytest.raises(SystemExit, match="max_tokens"), ask_models.no_text_in_an_error():
        ask_models.run_all(GRANITE, transport=Ollama().transport)


# What gets into the repository ------------------------------------------------------------------


def test_an_answer_that_quotes_a_comment_is_not_kept(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def answer(comment: str) -> str:
        if comment == COMMENTS["3"]:
            return f"I will not code this: {comment}"
        # A comment in the place of a code. The reason for the missing code must not repeat it.
        if comment == COMMENTS["4"]:
            return json.dumps({"attack": comment, "aggression": "clear"})
        # Usable, since reliacode reads the two fields only. But the third one quotes the comment.
        if comment == COMMENTS["5"]:
            return json.dumps({"attack": "attack", "aggression": "clear", "why": comment})
        return ATTACK

    ask_models.try_out(GPT_OSS, transport=Ollama().transport)
    run(GPT_OSS, Ollama(answer))
    with pytest.raises(SystemExit, match=r"2 without a code \(25.00%\). That is more than the 2%"):
        ask_models.keep(GPT_OSS)
    monkeypatch.setattr(ask_models, "MOST_WITHOUT_A_CODE", 0.3)
    ask_models.keep(GPT_OSS)
    assert "Answers left out because they held more: 5." in capsys.readouterr().out
    assert "invented comment 4" in saved(GPT_OSS, "run.json")
    kept = ask_models.RESULTS / "gpt-oss-20b"
    files = {
        path.name: gzip.decompress(path.read_bytes()).decode()
        if path.suffix == ".gz"
        else path.read_text(encoding="utf-8")
        for path in kept.iterdir()
    }
    assert set(files) == {
        "run.json.gz",
        "ledger.jsonl.gz",
        "longest-ledger.jsonl.gz",
        "test-ledger.jsonl.gz",
        "test-default-ledger.jsonl.gz",
        "starts-and-stops.jsonl",
    }
    assert "invented" not in "".join(files.values())
    done = reliacode.CodingRun.model_validate_json(files["run.json.gz"])
    codes = {(each.unit, each.variable): each.code for each in done.results}
    assert codes["3", "attack"] is codes["4", "attack"] is None
    assert codes["4", "aggression"] == "clear"
    assert codes["5", "attack"] == "attack"
    reasons = {(each.unit, each.variable): each.missing_reason for each in done.results}
    assert reasons["3", "attack"].endswith("The answer is not a JSON object.")
    assert reasons["4", "attack"].endswith("is not one of its codes: attack, no_attack.")
    answers = {each.unit: each.answers for each in done.results}
    assert answers["3"] == (ask_models.LEFT_OUT,) * 2
    assert answers["5"] == (ask_models.LEFT_OUT,)
    assert answers["1"] == (ATTACK,)


def test_the_ledger_of_the_repository_has_no_hash_of_a_comment() -> None:
    ask_models.try_out(GRANITE, transport=Ollama().transport)
    run(GRANITE, Ollama())
    before = saved(GRANITE, "ledger.jsonl")
    assert hash_of(COMMENTS["1"]) in before
    ask_models.keep(GRANITE)
    everything = "".join(
        gzip.decompress(path.read_bytes()).decode()
        for path in (ask_models.RESULTS / "granite4-3b").glob("*.gz")
    )
    for text in (*COMMENTS.values(), *TRIAL.values()):
        assert hash_of(text) not in everything
    lines = ask_models.with_new_fingerprints(before)
    kept = [reliacode.LedgerEntry.model_validate_json(line) for line in lines.splitlines()]
    assert [each.text_hash for each in kept] == [hash_of(f"comment {n}") for n in COMMENTS]
    # Nothing else changed, so the summary is the same.
    old = [reliacode.LedgerEntry.model_validate_json(line) for line in before.splitlines()]
    assert reliacode.summarize(kept, ask_models.PRICES).total == (
        reliacode.summarize(old, ask_models.PRICES).total
    )


def test_two_comments_with_one_text_keep_one_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ask_models, "texts", lambda: {"1": "the same", "2": "the same", "3": "x"})
    lines = "".join(json.dumps({"text_hash": hash_of(t)}) + "\n" for t in ("the same", "x"))
    new = [
        json.loads(line)["text_hash"] for line in ask_models.with_new_fingerprints(lines).split()
    ]
    assert new == [hash_of("comment 1"), hash_of("comment 3")]


def test_the_costs_are_zero() -> None:
    run(GRANITE, Ollama())
    ledger = reliacode.Ledger(
        ask_models.RUNS / "granite4-3b/ledger.jsonl", prices=ask_models.PRICES
    )
    assert ledger.summary().total.cost == 0


def test_ollama_must_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    def nobody(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("nobody there", request=request)

    with pytest.raises(
        SystemExit, match=r"Ollama does not answer at http://127\.0\.0\.1:11435/api/"
    ):
        ask_models.try_out(GRANITE, transport=httpx.MockTransport(nobody))
    empty = httpx.MockTransport(lambda _: httpx.Response(200, json={"models": []}))
    with pytest.raises(SystemExit, match="ollama pull granite4:3b"):
        ask_models.try_out(GRANITE, transport=empty)
