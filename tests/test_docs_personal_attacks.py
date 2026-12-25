"""docs/case-studies/personal-attacks.md: its Python asks the model as the study does, and what it
says of the server, the codebook, the script and the collection is so. Every comment here is
invented."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

import reliacode
from personal_attacks_case import CASE, SECOND_OLLAMA, Ollama, ask_models, figures, load

DOC = (CASE.parent.parent / "docs" / "case-studies" / "personal-attacks.md").read_text(
    encoding="utf-8"
)
README = (CASE / "README.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"```(\w+)\n(.*?)```", DOC, flags=re.DOTALL)
COMMENTS = {str(number): f"invented comment {number}" for number in range(1, 5)}
GRANITE, GPT_OSS = ask_models.MODELS


def flat(text: str) -> str:
    return " ".join(text.split())


def blocks(language: str) -> list[str]:
    return [body for name, body in BLOCKS if name == language]


def test_the_page_asks_the_model_as_the_study_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, page, client = Ollama(), Ollama(), httpx.Client
    monkeypatch.setattr(ask_models, "RUNS", tmp_path / "runs")
    ask_models.ask(GRANITE, COMMENTS, "ledger.jsonl", ask_models.SERVER, study.transport)

    (tmp_path / "examples").symlink_to(CASE.parent, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [*sys.path])
    monkeypatch.setitem(sys.modules, "load", SimpleNamespace(texts=lambda: COMMENTS))
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *, transport, timeout: client(transport=page.transport, timeout=timeout),
    )
    names: dict[str, object] = {}
    for body in blocks("python"):
        exec(compile(body, "docs/case-studies/personal-attacks.md", "exec"), names)
    assert page.bodies == study.bodies
    assert len(page.bodies) == len(COMMENTS)  # one request asks both questions
    assert names["granite"].base_url == ask_models.SERVER
    assert names["prices"].prices == {GRANITE: ask_models.PRICES.prices[GRANITE]}
    # The files that the page names are there, and the ledger has a cost of 0.
    assert (tmp_path / "granite-state.jsonl").exists()
    total = reliacode.Ledger("granite-ledger.jsonl", prices=names["prices"]).summary().total
    assert (total.calls, total.cost) == (len(COMMENTS), 0)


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


def test_the_collection_is_as_large_as_the_page_says() -> None:
    given = figures.what_the_standards_give()
    comments = given["attack"]["comments"]
    codes = sum(sum(counts) * times for _, counts, times in figures.every_comment("attack"))
    text = flat(DOC)
    for sentence in (
        f"There are {comments['all']:,} comments. The authors drew {comments['random']:,} of them "
        f"at random. The other {comments['blocked']:,} were written by users",
        f"Over all {codes:,} codes of each question",
        f"That decides {given['attack']['evenly_split']:,} comments for the attack and "
        f"{given['aggression']['evenly_split']:,} for the aggression.",
    ):
        assert sentence in text
    assert 0.66 < comments["blocked"] / comments["all"] < 0.68  # two thirds
    assert min(sum(counts) for _, counts, _ in figures.every_comment("attack")) == 8
    assert f"{load.ARCHIVE:,} comments" in text
