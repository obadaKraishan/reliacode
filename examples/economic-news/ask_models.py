"""Asks the two models of the case study again, with the settings that SETUP.md fixes.

You need this script only for new answers. The figures of the study come from the committed ones:
see figures.py.

granite4:3b runs on your own computer and is free. It needs Ollama (https://ollama.com) and
`ollama pull granite4:3b`. Claude Haiku 5.5 is a hosted model and COSTS MONEY. It needs an API key
from Anthropic in the environment variable ANTHROPIC_API_KEY.

Run it from the folder of the repository, one step after the other:

    uv run python examples/economic-news/ask_models.py test granite4:3b
    uv run python examples/economic-news/ask_models.py run granite4:3b
    uv run python examples/economic-news/ask_models.py keep granite4:3b

test   asks for the 20 headlines that no figure uses, and says what the whole run will cost
run    asks for all 6,322 headlines, and stops before the study costs more than its limit
keep   puts the finished run into results/, after it has taken out every answer that is not a code

Until the last step, everything stays in examples/economic-news/data/, a folder that git ignores.
"""

import argparse
import gzip
import json
import re
from datetime import datetime
from pathlib import Path

import httpx

import reliacode
from load import DATA, HERE, SEED, fetch, headlines, headlines_for_a_test

CODEBOOK = HERE / "codebook.yaml"
RESULTS = HERE / "results"
RUNS = DATA / "runs"

GRANITE = "granite4:3b"
HAIKU = "claude-haiku-5-5"
MODELS = (GRANITE, HAIKU)

#: The prices per million tokens on https://platform.claude.com/docs/en/about-claude/pricing, read
#: on 24 December 2026. A model on your own computer costs nothing per token.
PRICES = reliacode.PriceTable(
    currency="USD",
    read_on="2026-12-24",
    prices={
        GRANITE: reliacode.ModelPrice(input_per_million=0, output_per_million=0),
        HAIKU: reliacode.ModelPrice(
            input_per_million=0.10,
            output_per_million=0.50,
            cache_write_5m_per_million=0.125,
            cache_write_1h_per_million=0.20,
            cache_read_per_million=0.01,
            batch_discount=0.5,
        ),
    },
)
#: The most that all calls to a model may cost, in US dollars.
COST_LIMIT = 2.00
#: The longest answer that Claude Haiku 5.5 may give, its thinking included, in tokens.
HAIKU_MAX_TOKENS = 700

#: An answer that holds a code and nothing else.
CODE_ONLY = re.compile(r'\s*\{\s*"code"\s*:\s*"(?:negative|neutral|positive)"\s*\}\s*')
LEFT_OUT = "(left out: not one of the three codes)"


def backend(model: str, transport: httpx.BaseTransport | None = None) -> reliacode.Backend:
    """The model with the settings of the study. ``transport`` is for the tests."""
    if model == GRANITE:
        return reliacode.OpenAICompatibleBackend(
            "http://localhost:11434/v1",
            GRANITE,
            temperature=0,
            seed=SEED,
            max_tokens=50,
            timeout=300,
            transport=transport,
        )
    return reliacode.AnthropicBackend(
        HAIKU,
        thinking={"type": "adaptive"},
        effort="medium",
        max_tokens=HAIKU_MAX_TOKENS,
        cache="1h",
        transport=transport,
    )


def ask(
    model: str,
    texts: dict[str, str],
    ledger: reliacode.Ledger,
    state: Path,
    transport: httpx.BaseTransport | None = None,
) -> reliacode.CodingRun | reliacode.BatchRun:
    """Granite gets one request after the other, Haiku gets them all as a batch. Run again with
    the same ``state`` after a stop, a batch goes on where it was."""
    codebook = reliacode.load_codebook(CODEBOOK)
    if model == GRANITE:
        return reliacode.code(codebook, texts, backend=backend(model, transport), ledger=ledger)
    return reliacode.code_in_batches(
        codebook, texts, backend=backend(model, transport), state=state, ledger=ledger
    )


def folder_of(model: str) -> str:
    return model.replace(":", "-")


def coding(done: reliacode.CodingRun | reliacode.BatchRun) -> reliacode.CodingRun:
    return done.run if isinstance(done, reliacode.BatchRun) else done


def outcome(done: reliacode.CodingRun | reliacode.BatchRun) -> str:
    results = coding(done).results
    missing = sum(result.code is None for result in results)
    again = sum(len(result.answers) > 1 for result in results)
    return (
        f"{len(results):,} headlines: {again:,} asked a second time, {missing:,} without a code "
        f"({missing / len(results):.2%})."
    )


def estimate(model: str, ledger: reliacode.Ledger, headlines: int) -> str:
    """What the run will cost: as much per headline as the calls so far, and at the very most."""
    if model == GRANITE:
        return f"The run of {headlines:,} headlines costs nothing."
    calls = ledger.summary().total
    price = PRICES.prices[HAIKU]
    longest = max(line.prompt_tokens or 0 for line in ledger.entries())
    most = (
        longest * price.cache_write_1h_per_million + HAIKU_MAX_TOKENS * price.output_per_million
    ) / 2_000_000  # a batch costs half
    return (
        f"The {calls.calls:,} calls so far used {calls.input_tokens:,} input tokens "
        f"({calls.cache_read_tokens or 0:,} of them from the cache) and {calls.output_tokens:,} "
        f"output tokens, and cost {calls.cost:.4f} USD.\n"
        f"The run of {headlines:,} headlines: about {calls.cost / calls.calls * headlines:.2f} "
        f"USD. At the very most {most * headlines:.2f} USD, if nothing came from the cache and "
        f"every answer were as long as it may be. The limit is {COST_LIMIT:.2f} USD."
    )


def try_out(model: str, transport: httpx.BaseTransport | None = None) -> None:
    folder = RUNS / folder_of(model)
    folder.mkdir(parents=True, exist_ok=True)
    ledger = reliacode.Ledger(folder / "ledger.jsonl", prices=PRICES)
    texts = headlines_for_a_test()
    print(outcome(ask(model, texts, ledger, folder / "test-state.json", transport)))
    print(estimate(model, ledger, len(headlines())))


def run_all(model: str, transport: httpx.BaseTransport | None = None) -> None:
    folder = RUNS / folder_of(model)
    if not (folder / "ledger.jsonl").exists():
        raise SystemExit(f"Run the test first: ask_models.py test {model}")
    ledger = reliacode.Ledger(
        folder / "ledger.jsonl", prices=PRICES, budget=reliacode.Budget(cost_limit=COST_LIMIT)
    )
    texts = headlines()
    print(estimate(model, ledger, len(texts)), flush=True)
    done = ask(model, texts, ledger, folder / "state.json", transport)
    (folder / "run.json").write_text(done.model_dump_json(), encoding="utf-8")
    print(outcome(done))


def keep(model: str) -> None:
    folder = RUNS / folder_of(model)
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    run = record.get("run", record)
    left_out = only_codes(run["results"])
    if "state" in record:
        record["state"] = "state.json"  # the name of the file, without this computer's folders
    lines = (folder / "ledger.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    started = moment(run["started_at"])
    test = [line for line in lines if moment(json.loads(line)["at"]) < started]
    there = RESULTS / folder_of(model)
    there.mkdir(parents=True, exist_ok=True)
    for name, text in (
        ("run.json", json.dumps(record, ensure_ascii=False, separators=(",", ":"))),
        ("ledger.jsonl", "".join(lines[len(test) :])),
        ("test-ledger.jsonl", "".join(test)),
    ):
        (there / f"{name}.gz").write_bytes(gzip.compress(text.encode(), mtime=0))
    print(f"In {there}. Answers left out because they held more than a code: {left_out:,}.")


def moment(text: str) -> datetime:
    """A time in a record. The "Z" at its end means UTC, which Python 3.10 cannot read."""
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def only_codes(results: list[dict]) -> int:
    """Take every answer that is not one of the three codes out of the results, since it could
    repeat a headline. Returns the number of such answers."""
    left_out = 0
    for result in results:
        for number, answer in enumerate(result["answers"]):
            if not CODE_ONLY.fullmatch(answer):
                result["answers"][number] = result["responses"][number]["text"] = LEFT_OUT
                left_out += 1
        if result["missing_reason"] is not None:
            result["missing_reason"] = "no answer could be used"
    return left_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the models of the case study again.")
    parser.add_argument("step", choices=("test", "run", "keep"))
    parser.add_argument("model", choices=MODELS)
    given = parser.parse_args()
    fetch()
    {"test": try_out, "run": run_all, "keep": keep}[given.step](given.model)


if __name__ == "__main__":
    main()
