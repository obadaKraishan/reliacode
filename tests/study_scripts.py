"""What the tests of the case studies share.

The scripts of a study are imported as they import each other when they are run. The studies give
their scripts the same names, so each study's modules are kept apart here: after the import, no name
stays behind for the next study to find.
"""

import contextlib
import importlib
import io
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType

STUDIES = Path(__file__).parent.parent / "examples"
NAMES = ("load", "ask_models", "figures")


def scripts(study: Path) -> dict[str, ModuleType]:
    """The scripts of the study in this folder, by their names."""
    before = {name: sys.modules.pop(name) for name in NAMES if name in sys.modules}
    sys.path.insert(0, str(study))
    try:
        there = [name for name in NAMES if (study / f"{name}.py").exists()]
        return {name: importlib.import_module(name) for name in there}
    finally:
        sys.path.remove(str(study))
        for name in NAMES:
            sys.modules.pop(name, None)
        sys.modules.update(before)


def run_blocks(blocks: Sequence[tuple[str, str]], page: str) -> list[dict[str, object]]:
    """Run every Python block of a page in order, each with the names of the blocks before it. For
    each block, Python's names after it, with what it ``printed`` and what the page has ``shown``:
    the block of text right after it."""
    names: dict[str, object] = {}
    done = []
    for number, (language, body) in enumerate(blocks):
        if language == "python":
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile(body, page, "exec"), names)
            after = blocks[number + 1] if number + 1 < len(blocks) else ("", "")
            shown = after[1] if after[0] == "text" else None
            done.append(names | {"printed": output.getvalue(), "shown": shown})
    return done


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
