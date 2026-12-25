"""The script that asks the models of the case study on economic news. Stand-ins for the two servers
answer here: no test calls a model, and every headline is invented."""

import gzip
import hashlib
import json
import re
from pathlib import Path

import httpx
import pytest

import reliacode
from economic_news_case import CASE, ask_models, load
from helpers import FakeBatchAPI, completion
from reliacode.coding import build_prompt

HEADLINES = {str(n): f"verzonnen kop {n}" for n in range(1, 8)}
TRIAL = {"91": "verzonnen proef 91", "92": "verzonnen proef 92"}
USAGE = {
    "input_tokens": 40,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 1100,
    "output_tokens": 80,
}


@pytest.fixture(autouse=True)
def away_from_the_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ask_models, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(ask_models, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(ask_models, "headlines", lambda: HEADLINES)
    monkeypatch.setattr(ask_models, "headlines_for_a_test", lambda: TRIAL)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-made-up-key")


class Ollama:
    """A stand-in for Ollama. It keeps the bodies of the requests."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.bodies: list[dict] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.read()))
        text = self.answers.pop(0) if self.answers else '{"code": "neutral"}'
        return httpx.Response(200, json=completion(text))


def haiku(*, unusable: str | None = None) -> FakeBatchAPI:
    def answer(custom_id: str, params: dict) -> str:
        text = params["messages"][0]["content"]
        return unusable if unusable and "verzonnen kop 3" in text else '{"code": "positive"}'

    return FakeBatchAPI(answer, polls=0, usage=USAGE)


def test_the_set_up_says_what_the_script_does() -> None:
    text = (CASE / "SETUP.md").read_text(encoding="utf-8")
    codebook = reliacode.load_codebook(ask_models.CODEBOOK)
    prompt = build_prompt(codebook, "tone")
    assert f"`{codebook.content_hash()}`" in text
    assert f"`{prompt.hash}`" in text
    assert set(re.findall(r"20\d{6}", text)) == {str(load.SEED)}

    ollama, api = Ollama(), haiku()
    ask_models.try_out(ask_models.GRANITE, ollama.transport)
    ask_models.try_out(ask_models.HAIKU, api.transport)
    granite, hosted = ollama.bodies[0], api.created()[0]["requests"][0]["params"]
    assert (granite["temperature"], granite["seed"], granite["max_tokens"]) == (0, load.SEED, 50)
    assert granite["response_format"]["json_schema"]["schema"] == prompt.json_schema
    assert (hosted["thinking"], hosted["max_tokens"]) == ({"type": "adaptive"}, 700)
    assert hosted["output_config"]["effort"] == "medium"
    assert hosted["output_config"]["format"]["schema"] == prompt.json_schema
    assert hosted["system"][0]["cache_control"]["ttl"] == "1h"
    assert not {"temperature", "seed"} & hosted.keys()
    for row in (
        "| Temperature | 0 | cannot be set for this model |",
        "| Seed | 20261224 | cannot be set for this model |",
        "| Thinking | none | adaptive, effort `medium` (the model's own default) |",
        "| Longest answer | 50 tokens | 700 tokens, the thinking included |",
        f"| Cost | nothing per token | at most {ask_models.COST_LIMIT:.2f} US dollars in all |",
    ):
        assert row in text


def test_granite_is_tried_out_and_then_asked_for_every_headline_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = Ollama()
    ask_models.try_out(ask_models.GRANITE, server.transport)
    assert capsys.readouterr().out == (
        "2 headlines: 0 asked a second time, 0 without a code (0.00%).\n"
        "The run of 7 headlines costs nothing.\n"
    )
    ask_models.run_all(ask_models.GRANITE, server.transport)
    asked = [body["messages"][-1]["content"].splitlines()[-1] for body in server.bodies]
    assert asked == [*TRIAL.values(), *HEADLINES.values()]
    assert {(body["model"], body["temperature"], body["seed"]) for body in server.bodies} == {
        ("granite4:3b", 0, 20261224)
    }
    ask_models.keep(ask_models.GRANITE)
    kept = ask_models.RESULTS / "granite4-3b"
    run = reliacode.CodingRun.model_validate_json(
        gzip.decompress((kept / "run.json.gz").read_bytes())
    )
    assert [result.unit for result in run.results] == list(HEADLINES)
    for name, texts in (("ledger", HEADLINES), ("test-ledger", TRIAL)):
        lines = gzip.decompress((kept / f"{name}.jsonl.gz").read_bytes()).splitlines()
        assert [json.loads(line)["text_hash"] for line in lines] == [
            f"sha256:{hashlib.sha256(headline.encode()).hexdigest()}" for headline in texts.values()
        ]


def test_haiku_is_tried_out_and_the_cost_of_the_run_is_estimated(
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = haiku()
    ask_models.try_out(ask_models.HAIKU, server.transport)
    printed = capsys.readouterr().out
    # Each call: (40 x 0.10 + 1,100 x 0.01 + 80 x 0.50) / 2 millionths of a dollar.
    assert "The 2 calls so far used 2,280 input tokens (2,200 of them from the cache)" in printed
    assert "and 160 output tokens, and cost 0.0001 USD." in printed
    assert "At the very most 0.00 USD" in printed
    price = (1140 * 0.20 + 700 * 0.50) / 2_000_000 * 6322
    ledger = reliacode.Ledger(
        ask_models.RUNS / "claude-haiku-5-5" / "ledger.jsonl", prices=ask_models.PRICES
    )
    assert f"about {0.0000275 * 6322:.2f} USD. At the very most {price:.2f} USD" in (
        ask_models.estimate(ask_models.HAIKU, ledger, 6322)
    )


def test_haiku_gets_every_headline_in_one_batch_under_the_limit() -> None:
    server = haiku()
    with pytest.raises(SystemExit, match="Run the test first"):
        ask_models.run_all(ask_models.HAIKU, server.transport)
    ask_models.try_out(ask_models.HAIKU, server.transport)
    ask_models.run_all(ask_models.HAIKU, server.transport)
    assert [len(body["requests"]) for body in server.created()] == [2, 7]
    done = reliacode.BatchRun.model_validate_json(
        (ask_models.RUNS / "claude-haiku-5-5" / "run.json").read_text(encoding="utf-8")
    )
    assert done.batches[0].worst_case_cost is not None


def test_a_batch_that_could_pass_the_limit_is_not_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    server = haiku()
    ask_models.try_out(ask_models.HAIKU, server.transport)
    monkeypatch.setattr(ask_models, "COST_LIMIT", 0.0005)
    with pytest.raises(reliacode.BudgetError, match="could pass the cost limit"):
        ask_models.run_all(ask_models.HAIKU, server.transport)
    assert len(server.created()) == 1


def test_an_answer_with_more_than_a_code_is_not_kept(capsys: pytest.CaptureFixture[str]) -> None:
    server = haiku(unusable="De kop is: verzonnen kop 3")
    ask_models.try_out(ask_models.HAIKU, server.transport)
    ask_models.run_all(ask_models.HAIKU, server.transport)
    assert (
        "7 headlines: 1 asked a second time, 1 without a code (14.29%)." in capsys.readouterr().out
    )
    ask_models.keep(ask_models.HAIKU)
    assert "held more than a code: 2." in capsys.readouterr().out
    kept = ask_models.RESULTS / "claude-haiku-5-5"
    files = {file.name: gzip.decompress(file.read_bytes()).decode() for file in kept.iterdir()}
    assert set(files) == {"run.json.gz", "ledger.jsonl.gz", "test-ledger.jsonl.gz"}
    assert [len(files[f"{name}.jsonl.gz"].splitlines()) for name in ("test-ledger", "ledger")] == [
        2,
        8,
    ]
    assert "verzonnen" not in "".join(files.values())
    done = reliacode.BatchRun.model_validate_json(files["run.json.gz"])
    assert done.state == "state.json"
    (missing,) = [result for result in done.run.results if result.code is None]
    assert (missing.unit, missing.missing_reason) == ("3", "no answer could be used")
    assert missing.answers == (ask_models.LEFT_OUT,) * 2
