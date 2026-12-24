"""The reference in docs/reference/ describes every parameter and field, and its examples run.
Sphinx writes its entries from the docstrings, so these tests read the docstrings. They need no
Sphinx."""

import dataclasses
import doctest
import importlib
import inspect
import io
import json
import re
import runpy
import shutil
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from helpers import FakeBatchAPI
from quickstart_case import Done, answers, do_the_quickstart

DOCS = Path(__file__).parent.parent / "docs"
CONF = runpy.run_path(str(DOCS / "conf.py"))
TOPICS = {
    path.stem: path.read_text(encoding="utf-8")
    for path in sorted((DOCS / "reference").glob("*.md"))
}
#: Every name on the reference's pages, in their order, with the kind of its entry.
NAMES = [
    (name, kind)
    for page in TOPICS.values()
    for kind, name in re.findall(r"^\.\. auto(\w+):: reliacode\.([\w.]+)$", page, re.MULTILINE)
]


def find(name: str) -> object:
    """What a name on the pages stands for, such as ``Codebook`` or ``coding.Prompt``."""
    module, _, last = f"reliacode.{name}".rpartition(".")
    return getattr(importlib.import_module(module), last)


THINGS = {name: find(name) for name, _ in NAMES}
CLASSES = {name: thing for name, thing in THINGS.items() if inspect.isclass(thing)}
FUNCTIONS = {name: thing for name, thing in THINGS.items() if inspect.isfunction(thing)}
#: The public methods and properties of the classes on the pages.
MEMBERS = {
    f"{name}.{key}": member.fget if isinstance(member, property) else getattr(cls, key)
    for name, cls in CLASSES.items()
    for key, member in vars(cls).items()
    if not key.startswith("_") and isinstance(member, (property, classmethod, type(find)))
}


def described(thing: object, section: str) -> list[str]:
    """The names with a description in a section of a docstring, such as ``Args:``."""
    found = re.search(rf"^{section}:\n((?:    .*\n|\n)+)", f"{inspect.getdoc(thing)}\n", re.M)
    return re.findall(r"^    \**(\w+)(?: \([^)]+\))?: \S", found[1], re.M) if found else []


def fields(cls: type) -> list[str]:
    """The names of a record's fields, or of what an error carries."""
    if dataclasses.is_dataclass(cls):
        return [field.name for field in dataclasses.fields(cls)]
    if issubclass(cls, BaseModel):
        return list(cls.model_fields)
    if issubclass(cls, Exception):
        return re.findall(r"self\.([a-z]\w*) = ", inspect.getsource(cls.__init__))
    return []


def parameters(thing: object) -> list[str]:
    names = inspect.signature(thing).parameters
    return [name for name in names if name not in ("self", "cls")]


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
    """The examples go on from the quickstart: they use its files and Python's names after it."""
    folder, done = quickstart
    shutil.copytree(folder, tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)
    model = answers()

    def answer(custom_id: str, params: dict) -> str:
        comment = params["messages"][-1]["content"].removeprefix("Text to code:\n\n")
        return json.dumps({"code": model[comment]})

    api, client = FakeBatchAPI(answer, polls=0), httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda *, transport, timeout: client(transport=api.transport)
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-for-the-docs")
    names = dict(done.names)
    for each in (*GOES_ON_FROM.get(name, ()), name):
        text = inspect.getdoc(FUNCTIONS[each])
        example = doctest.DocTestParser().get_doctest(text, names, each, None, None)
        assert example.examples
        report = io.StringIO()
        runner = doctest.DocTestRunner(verbose=False)
        failed, _ = runner.run(example, out=report.write, clear_globs=False)
        assert not failed, report.getvalue()
        names = example.globs
