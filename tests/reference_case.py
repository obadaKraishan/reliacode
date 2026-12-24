"""The names on the pages of docs/reference/, what each stands for and what its docstring says. The
tests of the docstrings and of the built site share it."""

import dataclasses
import importlib
import inspect
import re
from pathlib import Path

from pydantic import BaseModel

DOCS = Path(__file__).parent.parent / "docs"
#: The pages of the reference, by the name of their file.
TOPICS = {
    path.stem: path.read_text(encoding="utf-8")
    for path in sorted((DOCS / "reference").glob("*.md"))
}
START = " ".join(TOPICS.pop("index").split())
#: The names with an entry on each page, in their order.
NAMES = {
    topic: re.findall(r"^\.\. auto\w+:: reliacode\.([\w.]+)$", page, re.MULTILINE)
    for topic, page in TOPICS.items()
}


def find(name: str) -> object:
    """What a name on the pages stands for, such as ``Codebook`` or ``coding.Prompt``."""
    module, _, last = f"reliacode.{name}".rpartition(".")
    return getattr(importlib.import_module(module), last)


THINGS = {name: find(name) for names in NAMES.values() for name in names}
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
