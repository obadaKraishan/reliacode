"""docs/case-studies/economic-news.md: its Python runs in order, its tables are the ones that
figures.py makes, and every figure in its text is one of the committed figures."""

import codeop
import contextlib
import csv
import io
import json
import re
import shutil
from collections import Counter

import httpx
import pytest
import yaml

import reliacode
from economic_news_case import CASE, RECORD, ask_models, figures, load
from helpers import FakeBatchAPI, completion

ROOT = CASE.parent.parent
DOC = (ROOT / "docs" / "case-studies" / "economic-news.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"```(\w+)\n(.*?)```", DOC, flags=re.DOTALL)
GRANITE, HAIKU = figures.MODELS


def flat(text: str) -> str:
    return " ".join(text.split())


def committed(model: str) -> reliacode.CodingRun:
    return figures.coding(figures.model_run(model))


def settings(run: reliacode.CodingRun) -> set[str]:
    return {
        each.parameters.model_dump_json() for result in run.results for each in result.responses
    }


class Servers:
    """Stand-ins for Ollama and for Anthropic. A headline is invented here and ends with its id, and
    each server gives the code that its model gave the real headline."""

    def __init__(self) -> None:
        self.codes = {model: figures.tones_of(committed(model)) for model in figures.MODELS}
        self.anthropic = FakeBatchAPI(
            lambda _, params: self.answer(HAIKU, params["messages"][-1]["content"]), polls=0
        )

    def answer(self, model: str, text: str) -> str:
        return json.dumps({"code": self.codes[model].get(text.split()[-1])})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "localhost":
            messages = json.loads(request.read())["messages"]
            answer = self.answer(GRANITE, messages[-1]["content"])
            return httpx.Response(200, json=completion(answer))
        return self.anthropic(request)


@pytest.fixture(scope="module")
def steps(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, object]]:
    """Run every Python block of the page in order, in a folder like the repository. For each
    block, Python's names after it, with what it ``printed`` and what the page has ``shown``."""
    folder = tmp_path_factory.mktemp("case-study")
    study = folder / "examples" / "economic-news"
    shutil.copytree(CASE, study, ignore=shutil.ignore_patterns("data", "__pycache__"))
    # The headlines of the first figures are enough: the page reads the saved run after this.
    sample = json.loads(load.SAMPLES.read_text(encoding="utf-8"))["sample_of_300"]
    units = [*figures.human_codes()["agreed"]["authors"], *sample]
    source = study / "data" / "data" / "intermediate" / "sentences_ml.csv"
    source.parent.mkdir(parents=True)
    with source.open("w", encoding="utf-8", newline="") as file:
        lines = [("id", "headline"), *((unit, f"verzonnen kop {unit}") for unit in units)]
        csv.writer(file).writerows(lines)

    client, servers = httpx.Client, Servers()
    names: dict[str, object] = {}
    done = []
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        patch.setenv("ANTHROPIC_API_KEY", "a-made-up-key")
        patch.setattr(
            httpx,
            "Client",
            lambda *, transport, timeout: client(
                transport=httpx.MockTransport(servers), timeout=timeout
            ),
        )
        for number, (language, body) in enumerate(BLOCKS):
            if language == "python":
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    exec(compile(body, "docs/case-studies/economic-news.md", "exec"), names)
                after = BLOCKS[number + 1] if number + 1 < len(BLOCKS) else ("", "")
                shown = after[1] if after[0] == "text" else None
                done.append(names | {"printed": output.getvalue(), "shown": shown})
    return done


def test_each_block_can_be_pasted_into_pythons_prompt() -> None:
    """The prompt of Python 3.12 and older reads line by line, and an indented part ends only with
    an empty line. A file with the same lines would run without it."""
    for language, body in BLOCKS:
        if language == "python":
            waiting: list[str] = []
            for line in [*body.splitlines(), ""]:
                waiting.append(line)
                if codeop.compile_command("\n".join(waiting)) is not None:
                    waiting = []
            assert waiting == []


def test_the_lines_that_cost_money_stand_alone() -> None:
    """A reader who only reads the saved run needs the prices, and never the lines that ask."""
    (paid,) = [body for _, body in BLOCKS if "reliacode.code_in_batches(" in body]
    assert "PriceTable" not in paid
    before = DOC[: DOC.index(paid)].rstrip().splitlines()
    assert any(line.startswith("**The next lines cost money,**") for line in before[-6:])


def test_the_page_asks_the_models_as_the_study_did(steps: list[dict[str, object]]) -> None:
    shown, whole = steps[-1]["prices"], ask_models.PRICES
    assert (shown.currency, shown.read_on) == (whole.currency, whole.read_on)
    # The study's table also has the price of a cache of five minutes, which no call used.
    unused = {"cache_write_5m_per_million": None}
    assert shown.prices == {HAIKU: whole.prices[HAIKU].model_copy(update=unused)}
    asked = {
        GRANITE: next(step["local"] for step in steps if "local" in step),
        HAIKU: next(step["batch"].run for step in steps if "batch" in step),
    }
    for model, run in asked.items():
        study = {result.unit: result for result in committed(model).results}
        assert len(run.results) == 584
        for result in run.results:
            assert result.code == study[result.unit].code
            assert result.prompt_hash == study[result.unit].prompt_hash
        assert settings(run) == settings(committed(model))


def test_each_block_prints_what_the_page_shows(steps: list[dict[str, object]]) -> None:
    shown = [step for step in steps if step["shown"] is not None]
    assert len(shown) == [language for language, _ in BLOCKS].count("text") >= 2
    for step in shown:
        assert step["printed"].endswith(step["shown"])


def test_the_methods_text_is_the_one_that_the_page_quotes(
    steps: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = (figures.RESULTS / "claude-haiku-5-5" / "methods.md").read_text(encoding="utf-8")
    quoted = re.sub(r"(?m)^> ?", "", "".join(re.findall(r"(?m)^>.*\n", DOC)))
    assert [flat(each) for each in quoted.strip().split("\n\n")] == [
        flat(each) for each in saved.strip().split("\n\n")
    ]
    written = steps[-1]["methods"].text_markdown
    version = json.loads((figures.RESULTS / "figures.json").read_text(encoding="utf-8"))
    assert figures.without_version(written, reliacode.__version__).strip() == (
        figures.without_version(saved, version["reliacode_version"]).strip()
    )


def test_the_tables_are_the_ones_that_figures_py_makes() -> None:
    made = figures.all_tables(RECORD)
    on_the_page = ["".join(table) for table in re.findall(r"((?:^\|.*\n)+)", DOC, re.MULTILINE)]
    assert sorted(on_the_page) == sorted(made.values())


def test_the_codebook_on_the_page_is_the_one_of_the_study() -> None:
    """The page shows one code of the codebook, with other line breaks."""
    (shown,) = [yaml.safe_load(body) for language, body in BLOCKS if language == "yaml"]
    whole = yaml.safe_load((CASE / "codebook.yaml").read_text(encoding="utf-8"))
    ((tone,), (code,)) = whole["variables"], shown
    assert code in tone["categories"]


def test_the_one_command_is_the_same_everywhere() -> None:
    command = "uv run python examples/economic-news/figures.py\n"
    commands = "".join(body for language, body in BLOCKS if language == "bash")
    assert command in commands
    assert command in (CASE / "README.md").read_text(encoding="utf-8")
    assert command in figures.__doc__


def narrower(model: str) -> str:
    """How much narrower the intervals of the other samples are than those of the 300 alone."""
    tones = RECORD["models"][model]["other_samples"]["tones"].values()
    cuts = [1 - tone["ppi_width"] / tone["alone_width"] for tone in tones]
    return f"{min(cuts):.0%} to {max(cuts):.0%}"


def same_texts() -> tuple[int, int]:
    """How many texts occur more than once, and how many headlines of the archive have the text of
    one with an agreed tone. The ledger has a hash of each text, so this needs no headline."""
    hashes = {line.response_id: line.text_hash for line in figures.model_ledger(HAIKU)}
    texts = {each.unit: hashes[each.responses[-1].response_id] for each in committed(HAIKU).results}
    agreed = {texts[unit] for unit in figures.human_codes()["agreed"]["authors"]}
    archive = [texts[unit] for unit in figures.human_codes()["archive"]["student"]]
    return sum(n > 1 for n in Counter(texts.values()).values()), sum(t in agreed for t in archive)


def test_every_figure_in_the_text_is_a_committed_one() -> None:
    """Each sentence with figures is written again from the committed ones. When these sentences are
    taken out of the text, no number is left but those in names, years and headings."""
    small, hosted = (RECORD["models"][model] for model in figures.MODELS)
    alphas = {
        name: f"{row['alpha']:.2f} [{row['low']:.2f}, {row['high']:.2f}]"
        for name, row in (
            ("small", small["against_the_agreed_tone"]),
            ("hosted", hosted["against_the_agreed_tone"]),
        )
    }
    crowd = f"{RECORD['published']['One crowd coder']['alpha']:.2f}"
    student = f"{RECORD['one_student_on_average']['alpha']:.2f}"
    neutral, negative = hosted["shares"]["neutral"], small["shares"]["negative"]
    too_high = [100 * (row["model_alone"] - row["all_human_codes"]) for row in (neutral, negative)]
    (value, headlines), sample = figures.PAPER_RELIABILITY, RECORD["reliability_sample"]
    wrong = {
        name: {pair: n for pair, n in pairs(model).items() if pair[0] != pair[1]}
        for name, model in (("small", small), ("hosted", hosted))
    }
    to_neutral = sum(n for (_, coded), n in wrong["hosted"].items() if coded == "neutral")
    opposite = {
        name: sum(n for pair, n in each.items() if "neutral" not in pair)
        for name, each in wrong.items()
    }
    assert opposite["hosted"] == 1
    archive = figures.human_codes()["archive"]["student"]
    repeated, shared = same_texts()
    said = [
        f"the tone of {hosted['calls']['headlines']:,} Dutch headlines",
        f"agreed on is {alphas['hosted'].replace(' ', ', with a 95% interval of ', 1)}.",
        f"One crowd coder reaches {crowd}, and one trained student {student}.",
        f"The small model, `granite4:3b`, reaches {alphas['small']}.",
        f"finds {neutral['model_alone']:.1%} neutral headlines, where the human codes say "
        f"{neutral['all_human_codes']:.1%}.",
        f"finds {negative['model_alone']:.1%} negative ones, where they say "
        f"{negative['all_human_codes']:.1%}.",
        f"with Claude Haiku 5.5, the intervals are {narrower(HAIKU)} narrower.",
        f"took {hosted['calls']['minutes']:.0f} minutes and {hosted['calls']['cost']:.2f} US "
        "dollars.",
        f"took {small['calls']['minutes']:.0f} minutes on a fast Mac",
        f"{repeated} texts occur more than once, and {shared} of the {len(archive):,} headlines "
        "have the same text as one of the 284.",
        f"an alpha of {value:.2f} for the students among each other, on {headlines} headlines.",
        f"has {sample['headlines']} headlines that two or more students coded, and their alpha is "
        f"{sample['alpha']:.3f} [{sample['low']:.3f}, {sample['high']:.3f}].",
        # The paper's own Table 2.
        "reached 0.50. The best dictionary reached 0.34.",
        f"it coded {wrong['small']['neutral', 'negative']} of the "
        f"{sum(small['table']['neutral'].values())} neutral headlines as negative.",
        f"differs from the agreed tone on {sum(wrong['hosted'].values())} headlines, and "
        f"{to_neutral} of these are negative or positive ones that it coded as neutral.",
        f"opposite tone once, and `granite4:3b` did so {opposite['small']} times.",
        f"neutral headlines {too_high[0]:.1f} points too high",
        f"negative ones {too_high[1]:.1f} points too high",
        f"with {hosted['other_samples']['samples']:,} other random samples of 300",
        f"narrower: by {narrower(HAIKU)} with Claude Haiku 5.5, and by {narrower(GRANITE)} with",
        f"reaches an alpha of about {student} with",
    ]
    text = re.sub(r"```.*?```|^[|>].*?$|^## References.*", "", DOC, flags=re.DOTALL | re.MULTILINE)
    text = flat(text)
    for sentence in said:
        assert sentence in text, sentence
        text = text.replace(sentence, "")
    sizes = {"284", f"{len(archive):,}", "300", "20"}
    assert (len(figures.human_codes()["agreed"]["authors"]), len(archive)) == (284, 6038)
    # Alpha runs from 0 to 1. The claims with 3 points and 95 of 100 samples have their own test.
    others = {"2015", "2021", "0", "1", "3", "95", "100"}
    names = r"`granite4:3b`|Claude Haiku 5\.5|M5 Max|## \d\.|\b[12]\. Do"
    left = re.findall(r"\d[\d.,]*\d|\d", re.sub(names, "", text))
    assert {*left} == sizes | others


def pairs(model: dict) -> dict[tuple[str, str], int]:
    """How many headlines have each agreed tone and each code of the model."""
    return {(tone, code): n for tone, row in model["table"].items() for code, n in row.items()}


def test_what_the_text_concludes_follows_from_the_figures() -> None:
    small, hosted = (RECORD["models"][model] for model in figures.MODELS)
    furthest_off = []
    for model in (small, hosted):
        for row in model["shares"].values():
            truth, corrected = row["all_human_codes"], row["ppi"]
            assert abs(corrected["share"] - truth) < 0.03
            assert corrected["low"] < truth < corrected["high"]
        for row in model["other_samples"]["tones"].values():
            assert {round(100 * row[f"{way}_holds"]) for way in ("alone", "ppi")} <= {95, 96}
        furthest_off.append(
            max(abs(r["model_alone"] - r["all_human_codes"]) for r in model["shares"].values())
        )
        assert (model["calls"]["asked_again"], model["calls"]["without_a_code"]) == (0, 0)
        assert model["calls"]["input_tokens_from_cache"] > 0.9 * model["calls"]["input_tokens"]
    # The better alpha did not bring better shares.
    alphas = [model["against_the_agreed_tone"]["alpha"] for model in (small, hosted)]
    assert alphas[0] < alphas[1] and furthest_off[0] < furthest_off[1]
    # Who does better than whom.
    crowd = RECORD["published"]["One crowd coder"]["alpha"]
    student = RECORD["one_student_on_average"]["alpha"]
    agreed = hosted["against_the_agreed_tone"]
    assert abs(agreed["alpha"] - crowd) < 0.01
    assert agreed["alpha"] < student < agreed["high"]
    assert small["against_the_agreed_tone"]["low"] > 0.50
    assert small["against_the_agreed_tone"]["high"] < crowd
    price = ask_models.PRICES.prices[HAIKU]
    assert price.cache_read_per_million == pytest.approx(price.input_per_million / 10)
    assert price.batch_discount == 0.5
