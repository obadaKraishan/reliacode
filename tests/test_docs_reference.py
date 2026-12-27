"""The reference in docs/reference/ has every public name, describes every parameter and field, and
its examples run. Sphinx writes its entries from the docstrings, so these tests read the docstrings.
They need no Sphinx."""

import doctest
import inspect
import io
import json
import re
import runpy
import shutil
import typing
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

import reliacode
from helpers import FakeBatchAPI
from quickstart_case import Done, answers, do_the_quickstart
from reference_case import (
    CLASSES,
    DOCS,
    FUNCTIONS,
    MEMBERS,
    NAMES,
    START,
    THINGS,
    TOPICS,
    described,
    fields,
    parameters,
)

CONF = runpy.run_path(str(DOCS / "conf.py"))
SIDEBAR = (DOCS / "index.md").read_text(encoding="utf-8")


def test_the_pages_hold_every_public_name_once() -> None:
    names = [name for names in NAMES.values() for name in names]
    names += re.findall(r"\.\. autodata:: reliacode\.(\w+)", START)
    assert sorted(name for name in names if "." not in name) == sorted(reliacode.__all__)
    assert len(names) == len(set(names))


def own_classes(hint: object) -> Iterator[type]:
    """The classes of the package in a type, such as ``Prompt`` in ``dict[str, Prompt]``."""
    if inspect.isclass(hint) and hint.__module__.startswith("reliacode."):
        yield hint
    for part in typing.get_args(hint):
        yield from own_classes(part)


def test_a_record_inside_another_has_an_entry_too() -> None:
    """The Prompt in a CodingRun, for one. Its module's path says that it is no public name."""
    inside = {
        f"{cls.__module__}.{cls.__name__}"
        for thing in (CLASSES | FUNCTIONS | MEMBERS).values()
        for name, hint in typing.get_type_hints(thing).items()
        for cls in own_classes(hint)
        if not name.startswith("_") and cls.__name__ not in reliacode.__all__
    }
    assert inside == {f"reliacode.{name}" for name in THINGS if "." in name}


def test_the_start_page_and_the_sidebar_lead_to_every_entry() -> None:
    for topic, names in NAMES.items():
        title = TOPICS[topic].partition("\n")[0].removeprefix("# ")
        links = [
            f"[`{name}{'()' if name in FUNCTIONS else ''}`](#reliacode.{name})"
            for name in names
            if "." not in name
        ]
        assert f"- [{title}]({topic}.md): {', '.join(links)} " in START
    pages = re.findall(r"- \[([\w ]+)\]\((\w+)\.md\):", START)
    assert re.findall(r"^(.+) <reference/(\w+)>$", SIDEBAR, re.MULTILINE) == [
        ("Overview", "index"),
        *pages,
    ]


@pytest.mark.parametrize("name", CLASSES)
def test_every_field_of_a_record_is_described(name: str) -> None:
    cls = CLASSES[name]
    assert described(cls, "Attributes") == fields(cls)


@pytest.mark.parametrize("name", FUNCTIONS | MEMBERS)
def test_every_parameter_of_a_function_is_described(name: str) -> None:
    function = (FUNCTIONS | MEMBERS)[name]
    assert inspect.getdoc(function)
    assert described(function, "Args") == parameters(function)


@pytest.mark.parametrize("name", THINGS)
def test_a_signature_is_shown_where_it_adds_something(name: str) -> None:
    """A backend and a ledger are made with settings: their signature stands on the page, and
    each setting is described. The signature of a record or an error would repeat its fields."""
    thing = THINGS[name]
    kind = "class" if name in CLASSES else "function"
    written = str(inspect.signature(thing))
    signature, _ = CONF["_signature"](None, kind, name, thing, None, written, None)
    if not signature:
        assert not described(thing, "Args")
        return
    assert not fields(thing) if name in CLASSES else True
    assert described(thing, "Args") == parameters(thing)
    # A default that is a function stands there by its name, not as <function now at 0x1055>.
    assert not re.search(r"<(?!string>)", signature)


#: The one example that goes on from another one, and says so.
GOES_ON_FROM = {"codebook_prevalence": ("variable_prevalence",)}


@pytest.fixture(scope="module")
def quickstart(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Done]:
    folder = tmp_path_factory.mktemp("quickstart")
    with pytest.MonkeyPatch.context() as patch:
        return folder, do_the_quickstart(folder, patch)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_the_example_of_a_function_prints_what_it_shows(
    name: str, quickstart: tuple[Path, Done], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The examples go on from the quickstart. They get its files and the names that the start page
    lists, and no others."""
    folder, done = quickstart
    shutil.copytree(folder, tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)
    model = answers()

    def answer(custom_id: str, params: dict) -> str:
        comment = params["messages"][-1]["content"].removeprefix("Text to code:\n\n")
        return json.dumps({"code": model[comment]})

    api, client = FakeBatchAPI(answer, polls=0), httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda *, transport, **settings: client(transport=api.transport)
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-for-the-docs")
    listed = re.search(r"they use its files, and its ([^.]+)\.", START)
    names = {each: done.names[each] for each in ["reliacode", *re.findall(r"`(\w+)`", listed[1])]}
    for each in (*GOES_ON_FROM.get(name, ()), name):
        text = inspect.getdoc(FUNCTIONS[each])
        example = doctest.DocTestParser().get_doctest(text, names, each, None, None)
        assert example.examples
        report = io.StringIO()
        runner = doctest.DocTestRunner(verbose=False)
        failed, _ = runner.run(example, out=report.write, clear_globs=False)
        assert not failed, report.getvalue()
        names = example.globs
