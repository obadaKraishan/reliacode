"""The figures of the case study on economic news: those of the paper come out again, and the
committed ones follow from the committed codes. No headline is in the committed files."""

import gzip
import json
import math
import random
import re
from collections.abc import Iterator

import pytest

from economic_news_case import RECORD, ask_models, figures
from reliacode.coding import build_prompt


@pytest.fixture(scope="module")
def sets() -> dict[str, dict[str, dict[str, str]]]:
    return figures.human_codes()


def test_the_figures_of_the_paper_come_out_again(sets) -> None:
    """Percent agreement and alpha in Table 2 of van Atteveldt, van der Velden and Boukes (2021)."""
    found = figures.published(sets)
    assert {
        name: (round(row["agreement"], 2), round(row["alpha"], 2)) for name, row in found.items()
    } == figures.PAPER
    assert [row["headlines"] for row in found.values()] == [284, 284, 284, 280, 107]


def test_the_reliability_sample_comes_close_to_the_published_alpha(sets) -> None:
    """The paper reports .80 on 148 headlines. The public file has 154 with two coders or more."""
    found = figures.reliability_sample(sets)
    assert (found["headlines"], found["codes"]) == (154, 760)
    assert round(found["alpha"], 3) == 0.795
    assert found["low"] < figures.PAPER_RELIABILITY[0] < found["high"]


def test_a_vote_without_a_winner_is_neutral() -> None:
    coders = [{"1": "negative", "2": "positive"}, {"1": "neutral", "2": "positive"}]
    coders.append({"1": "positive", "2": "negative"})
    assert figures.vote(coders, 2) == {"1": "neutral", "2": "positive"}


def test_a_perfect_model_makes_the_300_count_as_all_headlines(sets) -> None:
    """PPI++ takes the 6,038 headlines for a sample too, so the interval does not shrink to
    nothing. It is as wide as one from all the codes together, 6,038 and 300."""
    archive = sets["archive"]["student"]
    found = figures.intervals(archive, archive, range(1, 11))
    for tone in figures.TONES:
        narrower = found[tone]["ppi_width"] / found[tone]["alone_width"]
        assert narrower == pytest.approx(math.sqrt(300 / 6338), rel=0.03)
        assert found[tone]["ppi_holds"] == 10


def test_a_model_that_guesses_is_no_better_than_the_300_alone(sets) -> None:
    archive, draw = sets["archive"]["student"], random.Random(7)
    guessed = {unit: draw.choice(figures.TONES) for unit in archive}
    found = figures.intervals(guessed, archive, range(1, 11))
    for tone in figures.TONES:
        assert found[tone]["ppi_width"] == pytest.approx(found[tone]["alone_width"], rel=0.02)


def test_a_changed_figure_is_named() -> None:
    old = {"a": {"b": 0.25, "c": 3}, "d": "x"}
    assert figures.differences({"a": {"b": 0.2500005, "c": 3}, "d": "x"}, old) == []
    assert figures.differences({"a": {"b": 0.26, "c": 3}, "d": "x"}, old) == [
        "a / b: 0.26, but 0.25 in results/"
    ]


def test_the_committed_figures_follow_from_the_committed_codes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of the 1,000 other samples of 300, the first 20 are drawn again here. figures.py draws them
    all, which takes longer."""
    monkeypatch.setattr(
        figures,
        "other_samples",
        lambda tones, archive: {"first_20": figures.intervals(tones, archive, range(1, 21))},
    )
    committed = json.loads(json.dumps(RECORD))
    for model in committed["models"].values():
        model["other_samples"] = {"first_20": model["other_samples"]["first_20"]}
    assert figures.differences(figures.all_figures(), committed) == []


def test_the_committed_tables_and_methods_texts_follow_from_the_figures() -> None:
    version = json.loads((figures.RESULTS / "figures.json").read_text(encoding="utf-8"))
    for name, made in figures.all_files(RECORD).items():
        there = (figures.RESULTS / name).read_text(encoding="utf-8")
        assert figures.without_version(made, figures.reliacode.__version__) == (
            figures.without_version(there, version["reliacode_version"])
        ), name


def test_each_model_coded_every_headline_once(sets) -> None:
    units = {*sets["agreed"]["authors"], *sets["archive"]["student"]}
    assert len(units) == 6322
    for model in figures.MODELS:
        run, ledger = figures.coding(figures.model_run(model)), figures.model_ledger(model)
        assert sorted(result.unit for result in run.results) == sorted(units)
        assert len(ledger) == sum(len(result.answers) for result in run.results)
        assert {line.model_requested for line in ledger} == {model}
        # What was asked is what the scripts would ask today.
        assert {result.prompt_hash for result in run.results} == {
            build_prompt(figures.BOOK, "tone").hash
        }


def strings(value: object, name: str = "") -> Iterator[tuple[str, str]]:
    """Every string in a record, with the name of its field."""
    if isinstance(value, dict):
        for key, each in value.items():
            yield from strings(each, key)
    elif isinstance(value, list):
        for each in value:
            yield from strings(each, name)
    elif isinstance(value, str):
        yield name, value


@pytest.mark.parametrize("model", figures.MODELS)
def test_no_headline_is_in_the_committed_records(model: str) -> None:
    """A headline is a text with spaces. The only such texts in the records are the prompt's, which
    comes from the codebook, and answers that hold a code and nothing else."""
    prompt = build_prompt(figures.BOOK, "tone")
    own = {prompt.system, prompt.user_template, prompt.retry_template, "no answer could be used"}
    there = figures.RESULTS / figures.folder_of(model)
    records = {path.name: gzip.decompress(path.read_bytes()) for path in there.glob("*.gz")}
    assert set(records) == {"run.json.gz", "ledger.jsonl.gz", "test-ledger.jsonl.gz"}
    for name, content in records.items():
        for field, text in strings([json.loads(line) for line in content.splitlines()]):
            if field in {"answers", "text"}:
                assert ask_models.CODE_ONLY.fullmatch(text) or text == ask_models.LEFT_OUT, name
            elif re.search(r"\s", text):
                assert text in own, (name, field)
            elif field == "unit":
                assert text.isdigit()


def test_the_other_committed_files_hold_ids_and_codes_only() -> None:
    for path in (figures.HUMAN_CODES, figures.RESULTS / "model_codes.csv"):
        head, *lines = path.read_text(encoding="utf-8").splitlines()
        assert head in ("set,id,coder,tone", "id,granite4:3b,claude-haiku-5-5")
        assert all(re.fullmatch(r"[a-z_0-9]*(,[a-z0-9]*)+", line) for line in lines)
