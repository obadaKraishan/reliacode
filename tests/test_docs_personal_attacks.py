"""docs/case-studies/personal-attacks.md: its Python runs in order and asks the model as the study
does, its tables are the ones that figures.py makes, and every figure in its text is one of the
committed figures. Every comment here is invented."""

import json
import re
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

import reliacode
from personal_attacks_case import (
    CASE,
    RECORD,
    SECOND_OLLAMA,
    Ollama,
    ask_models,
    figures,
    load,
)
from study_scripts import run_blocks

PAGE = "docs/case-studies/personal-attacks.md"
DOC = (CASE.parent.parent / PAGE).read_text(encoding="utf-8")
README = (CASE / "README.md").read_text(encoding="utf-8")
PRIVACY = (CASE.parent.parent / "docs" / "privacy.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"```(\w+)\n(.*?)```", DOC, flags=re.DOTALL)
COMMENTS = {str(number): f"invented comment {number}" for number in range(1, 5)}
GRANITE, GPT_OSS = ask_models.MODELS
#: The two figures that are not in the list of SETUP.md, as the page says.
ADDED = RECORD["added_when_the_answers_were_known"]


def flat(text: str) -> str:
    return " ".join(text.split())


def blocks(language: str) -> list[str]:
    return [body for name, body in BLOCKS if name == language]


@pytest.fixture(scope="module")
def page() -> Ollama:
    """The stand-in for the Ollama that the page's Python asks."""
    return Ollama()


@pytest.fixture(scope="module")
def steps(tmp_path_factory: pytest.TempPathFactory, page: Ollama) -> list[dict[str, object]]:
    """Every Python block of the page, run in order in a folder like the repository."""
    folder, client = tmp_path_factory.mktemp("case-study"), httpx.Client
    (folder / "examples").symlink_to(CASE.parent, target_is_directory=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        patch.setattr(sys, "path", [*sys.path])
        patch.setitem(sys.modules, "load", SimpleNamespace(texts=lambda: COMMENTS))
        patch.setattr(
            httpx,
            "Client",
            lambda *, transport, timeout: client(transport=page.transport, timeout=timeout),
        )
        return [step | {"folder": folder} for step in run_blocks(BLOCKS, PAGE)]


def test_the_page_asks_the_model_as_the_study_does(
    steps: list[dict[str, object]], page: Ollama, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = Ollama()
    monkeypatch.setattr(ask_models, "RUNS", tmp_path)
    ask_models.ask(GRANITE, COMMENTS, "ledger.jsonl", ask_models.SERVER, study.transport)
    assert page.bodies == study.bodies
    assert len(page.bodies) == len(COMMENTS)  # one request asks both questions
    (asked,) = [step for step in steps if "granite" in step and "runs" not in step]
    assert asked["granite"].base_url == ask_models.SERVER
    assert asked["prices"] == ask_models.PRICES
    # The files that the page names are there, and the ledger has a cost of 0.
    folder = steps[0]["folder"]
    assert (folder / "granite-state.jsonl").exists()
    saved = reliacode.Ledger(folder / "granite-ledger.jsonl", prices=asked["prices"])
    total = saved.summary().total
    assert (total.calls, total.cost) == (len(COMMENTS), 0)


def test_each_block_prints_what_the_page_shows(steps: list[dict[str, object]]) -> None:
    shown = [step for step in steps if step["shown"] is not None]
    assert len(shown) == len(blocks("text")) == 2
    for step in shown:
        assert step["printed"] == step["shown"]


def test_the_methods_text_is_the_one_that_the_page_quotes(steps: list[dict[str, object]]) -> None:
    saved = (figures.RESULTS / "gpt-oss-20b" / "methods.md").read_text(encoding="utf-8")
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


def test_the_one_command_is_the_same_everywhere() -> None:
    command = "uv run python examples/personal-attacks/figures.py\n"
    assert command in "".join(blocks("bash"))
    assert command in README
    assert command in figures.__doc__


def test_the_page_names_the_settings_of_the_other_model() -> None:
    settings = ask_models.SETTINGS[GPT_OSS]
    assert f"`extra_body={json.dumps(settings['extra_body'])}`" in DOC
    assert f"`max_tokens={settings['max_tokens']}`" in DOC


def test_every_text_starts_the_same_server() -> None:
    for text in (DOC, README):
        assert f"```bash\n{SECOND_OLLAMA}```" in text
    # Each setting has its reason on the page.
    names = re.findall(r"\b(OLLAMA_\w+)=", SECOND_OLLAMA)
    assert len(names) == 6
    assert all(f"(`{name}`)" in DOC for name in names)
    # OLLAMA_NOPRUNE can also leave texts on the disk, so what prevents that stands beside it.
    for text in (DOC, PRIVACY):
        (part,) = [each for each in re.split(r"\n(?=- |\n)", text) if "`OLLAMA_NOPRUNE" in each]
        assert "`OLLAMA_KV_CACHE_DISK_SIZE=0`" in part


def test_the_codebook_on_the_page_is_the_one_of_the_study() -> None:
    whole = yaml.safe_load((CASE / "codebook.yaml").read_text(encoding="utf-8"))
    (shown,) = [yaml.safe_load(body) for body in blocks("yaml")]
    aggression = whole["variables"][1]
    assert shown == aggression | {"definition": aggression["definition"].strip()}


def test_what_the_script_does_is_what_the_page_says() -> None:
    assert (ask_models.WAIT, ask_models.RESTARTS, ask_models.WITHOUT_PROGRESS) == (60, 10, 3)
    text = flat(DOC)
    assert "it waits for a minute and makes the same call again,** at most ten times" in text
    assert "when three starts in a row finish no comment" in text
    fetch = "uv run python examples/personal-attacks/load.py --fetch\n"
    assert fetch in "".join(blocks("bash"))
    assert fetch in README
    assert fetch in load.__doc__


def off_by(model: str) -> Counter[int]:
    """How many levels the model's aggression is above the crowd's, in how many comments."""
    off, table = Counter(), RECORD["models"][model]["aggression"]["table"]
    for (crowd, row), (given, code) in product(enumerate(load.LEVELS), repeat=2):
        off[given - crowd] += table[row][code]
    del off[0]
    return off


def one_step(off: Counter[int]) -> float:
    return (off[1] + off[-1]) / off.total()


def narrower(model: str) -> float:
    """How much narrower the intervals of the other samples are than those of the 300 alone."""
    average = RECORD["models"][model]["other_samples"]["average"]
    return 1 - average["ppi_width"] / average["alone_width"]


def test_every_figure_in_the_text_is_a_committed_one() -> None:
    """Each sentence with figures is written again from the committed ones. When these sentences are
    taken out of the text, no number is left but those in names, years and sizes."""
    small, large = (RECORD["models"][model] for model in (GRANITE, GPT_OSS))
    alpha, ordered = {}, {}
    for question, archive in RECORD["archive"].items():
        alpha[question] = {
            "small": f"{small[question]['against_the_crowd']['alpha']:.2f}",
            "large": f"{large[question]['against_the_crowd']['alpha']:.2f}",
            "coder": f"{archive['one_coder']['average']['alpha']:.2f}",
            "each other": f"{RECORD['model_against_model'][question]['alpha']:.2f}",
        }
    for name, model in (("small", small), ("large", large)):
        row = model["aggression"]["against_the_crowd"]
        ordered[name] = f"from {row['alpha_without_order']:.2f} to {row['alpha']:.2f}"
    attack, aggression = alpha["attack"], alpha["aggression"]
    share = {name: each["share_of_attacks"] for name, each in (("small", small), ("large", large))}
    crowd = share["small"]["every_vote"]
    alone = {name: each["model_alone"] for name, each in share.items()}
    cut = {"small": f"{narrower(GRANITE):.0%}", "large": f"{narrower(GPT_OSS):.0%}"}
    table = {"small": small["attack"]["table"], "large": large["attack"]["table"]}
    found = {name: each["attack"]["attack"] for name, each in table.items()}
    missed = {name: each["attack"]["no_attack"] for name, each in table.items()}
    alarms = {name: each["no_attack"]["attack"] for name, each in table.items()}
    mistakes = ADDED["mistakes_on_the_attack"]
    off = {"small": off_by(GRANITE), "large": off_by(GPT_OSS)}
    harsher = {
        name: sum(n for levels, n in each.items() if levels > 0) / each.total()
        for name, each in off.items()
    }
    calls = {"small": small["calls"], "large": large["calls"]}
    written = {name: each["output_tokens"] / each["calls"] for name, each in calls.items()}
    collection, given = RECORD["all_codes"], RECORD["standards"]
    comments = given["attack"]["comments"]
    others = RECORD["people"]["aggression"]["one_against_the_others"]["average"]
    coders = RECORD["attack_without_aggression"]["single_coders"]
    never = RECORD["archive"]["attack"]["always_the_mildest"]
    said = [
        f"`gpt-oss:20b` reaches an alpha of {attack['large']} with the crowd and `granite4:3b` "
        f"{attack['small']}, where a single coder has {attack['coder']}.",
        f"they are further off: {aggression['large']} and {aggression['small']}, where a single "
        f"coder has {aggression['coder']}.",
        f"`granite4:3b` counts {alone['small']:.1%} attacks in this collection and `gpt-oss:20b` "
        f"{alone['large']:.1%}, where the crowd counts {crowd:.1%}.",
        f"with each other is {attack['each other']} for the attacks and "
        f"{aggression['each other']} for the aggression, higher than with people.",
        f"the intervals are {cut['small']} and {cut['large']} narrower.",
        f"`granite4:3b` took {calls['small']['minutes']:.0f} minutes for the 6,000 comments, and "
        f"`gpt-oss:20b` took {calls['large']['minutes']:.0f}.",
        f"There are {comments['all']:,} comments. The authors drew {comments['random']:,} of them "
        f"at random. The other {comments['blocked']:,} were written by users",
        f"Over all {collection['attack']['codes']:,} codes of each question",
        f"For the attack, the paper reports {collection['attack']['alpha']:.2f}.",
        f"That decides {given['attack']['evenly_split']:,} comments for the attack and "
        f"{given['aggression']['evenly_split']:,} for the aggression.",
        f"alpha is {collection['aggression']['alpha']:.3f} with the order, and "
        f"{collection['aggression']['without_order']:.3f} when every difference counts the same.",
        f"One coder against all the others has {others['alpha']:.2f} with the order, and "
        f"{others['alpha_without_order']:.2f} without it.",
        f"With all seven points, alpha is {collection['aggression']['seven_points']:.3f}.",
        # What `ollama list` shows.
        "takes 2 GB on the disk",
        "takes 14 GB on the disk",
        f"**Its context has {calls['large']['context']:,} tokens**",
        f"`max_tokens={ask_models.SETTINGS[GPT_OSS]['max_tokens']}`",
        "set `OLLAMA_KV_CACHE_DISK_SIZE=0` too",
        f"`gpt-oss:20b` writes about {written['large']:.0f} tokens for a comment and `granite4:3b` "
        f"about {written['small']:.0f},",
        "with 64 GB of memory",
        f"(the average of {figures.DRAWS_FROM_THE_ARCHIVE} draws)",
        f"always says `no_attack` agrees with the crowd on {never['agreement']:.1%} of them",
        f"of the {mistakes[GPT_OSS]} comments that `gpt-oss:20b` codes against the vote on the "
        f"attack, `granite4:3b` has the same wrong code for {mistakes['shared']}.",
        f"this table, and the {mistakes['shared']} mistakes that both models share. Neither is in "
        "the list that was fixed before the first call.",
        f"`granite4:3b` finds {found['small']} of the {found['small'] + missed['small']} attacks. "
        f"But it also sees one in {alarms['small']:,} comments",
        f"`gpt-oss:20b` finds {found['large']} of the attacks, with {alarms['large']} false alarms",
        f"`granite4:3b` gives {alarms['small'] / missed['small']:.0f} false alarms, and "
        f"`gpt-oss:20b` gives {alarms['large'] / missed['large']:.0f}.",
        f"call an attack, {alarms['small'] / (alarms['small'] + found['small']):.0%} and "
        f"{alarms['large'] / (alarms['large'] + found['large']):.0%} have none by the vote.",
        "uses the level `slight` for only "
        f"{sum(row['slight'] for row in small['aggression']['table'].values())} comments",
        f"in {harsher['small']:.0%} of the comments (`granite4:3b`) and in {harsher['large']:.0%} "
        "(`gpt-oss:20b`).",
        f"{one_step(off['large']):.0%} of its differences are a single step, and only "
        f"{one_step(off['small']):.0%} of those of `granite4:3b`.",
        f"alpha rises {ordered['large']} for `gpt-oss:20b`, and only {ordered['small']} for",
        f"say `none` for {coders['not_aggressive'] / coders['attacks']:.1%} of the attacks",
        f"`granite4:3b` counts {alone['small'] / crowd:.1f} times as many as the crowd, and "
        f"`gpt-oss:20b` {alone['large'] / crowd:.1f} times.",
        f"with {figures.OTHER_SAMPLES:,} other random samples of 300",
        f"are {cut['small']} narrower with `granite4:3b`, and {cut['large']} narrower with",
        # The three files, and what figures.py needs: both measured.
        "downloads 136 MB from figshare",
        "with up to 2 GB of memory",
        # What alpha means, and the claims that the next test checks.
        "is 1 when coders always agree, and 0 when they agree no more often than chance",
        "with prices of 0 the ledger says so",
        "it is below 0 both times",
        "Both corrected shares are within 1 point of the crowd's",
        "both models come within 1 point,",
        "hold the share in at least 95 of 100 samples, as a 95% interval should.",
    ]
    text = re.sub(r"```.*?```|^[|>].*?$|^## References.*", "", DOC, flags=re.DOTALL | re.MULTILINE)
    text = flat(text)
    for sentence in said:
        assert sentence in text, sentence
        text = text.replace(sentence, "")
    sizes, years = {f"{load.ARCHIVE:,}", f"{load.SAMPLE}"}, {"2017", "2018"}
    names = r"`granite4:3b`|`gpt-oss:20b`|CC0|License 2\.0|M5 Max|\]\([^)]*\)|## \d\."
    left = re.findall(r"\d[\d.,]*\d|\d", re.sub(names, "", text))
    assert {*left} == sizes | years


def test_what_the_text_concludes_follows_from_the_figures() -> None:
    small, large = (RECORD["models"][model] for model in (GRANITE, GPT_OSS))
    behind = {}
    for question, archive in RECORD["archive"].items():
        coder, never = archive["one_coder"]["average"], archive["always_the_mildest"]
        rows = [model[question]["against_the_crowd"] for model in (small, large)]
        # No model codes as well as one coder, and the small one is further off.
        assert rows[0]["high"] < rows[1]["low"] < rows[1]["high"] < coder["alpha"]
        behind[question] = coder["alpha"] - rows[1]["alpha"]
        # Percent agreement misleads, and alpha does not.
        assert never["agreement"] > max(row["agreement"] for row in rows)
        assert never["alpha"] < 0
        # The models agree with each other far more than with the crowd.
        assert RECORD["model_against_model"][question]["alpha"] > rows[1]["alpha"] + 0.15
    assert behind["attack"] < 0.1 < 0.2 < behind["aggression"]
    # Always saying "none" beats the single coder in percent agreement.
    assert never["agreement"] > coder["agreement"]
    assert 0 < rows[0]["low"] < rows[0]["alpha"] < 0.15  # little better than chance
    mistakes = ADDED["mistakes_on_the_attack"]
    for name, model in ((GRANITE, small), (GPT_OSS, large)):
        assert mistakes["shared"] > mistakes[name] / 2
        # Most false alarms have a coder who marked an attack, more than twice as often as the
        # comments where the model and the vote say no attack. Of these, about a third have one.
        marked = ADDED["marked_by_a_coder"][name]
        often = {code: each["marked"] / each["comments"] for code, each in marked.items()}
        assert often["attack"] > max(0.5, 2 * often["no_attack"])
        assert often["no_attack"] == pytest.approx(1 / 3, abs=0.025)
        table = model["attack"]["table"]
        hits, alarms = table["attack"]["attack"], table["no_attack"]["attack"]
        assert round(hits / (hits + table["attack"]["no_attack"]), 1) == 0.9  # nine in ten
        assert alarms > hits
        both = model["attack_without_aggression"]
        assert both["not_aggressive"] / both["attacks"] < 0.005  # almost never
        # With the 300 human codes, and with them alone.
        share = model["share_of_attacks"]
        for way in (share["ppi"], share["the_300_alone"]):
            assert abs(way["share"] - share["every_vote"]) < 0.01
            assert way["low"] < share["every_vote"] < way["high"]
        average = model["other_samples"]["average"]
        assert min(average["alone_holds"], average["ppi_holds"]) >= 0.95
        calls = model["calls"]
        assert not any(calls[name] for name in ("asked_again", "without_a_code", "stops", "cost"))
    levels = small["aggression"]["table"]
    assert all(row["clear"] + row["very"] > row["slight"] for row in levels.values())
    assert all(any(row[level] for row in large["aggression"]["table"].values()) for level in levels)
    # The collection: at least eight coders for each comment, and two thirds around blocks.
    assert min(sum(counts) for _, counts, _ in figures.every_comment("attack")) == 8
    given = RECORD["standards"]["attack"]
    assert 0.66 < given["comments"]["blocked"] / given["comments"]["all"] < 0.68
    assert given["shares"]["random"]["attack"] < 0.1 * given["shares"]["all"]["attack"]
