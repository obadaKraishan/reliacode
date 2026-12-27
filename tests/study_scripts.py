"""What the tests of the case studies share.

The scripts of a study are imported as they import each other when they are run. The studies give
their scripts the same names, so each study's modules are kept apart here: after the import, no name
stays behind for the next study to find.
"""

import contextlib
import importlib
import io
import json
import shutil
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from types import ModuleType

import reliacode

STUDIES = Path(__file__).parent.parent / "examples"
NAMES = ("load", "ask_models", "figures")
#: The versions of reliacode that wrote the texts in results/ which the tests have compared.
WRITTEN_WITH: set[str] = set()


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


def note_version(figures: ModuleType) -> None:
    """Keep the version that wrote a study's texts, for the line at the end of a test run."""
    record = json.loads((figures.RESULTS / "figures.json").read_text(encoding="utf-8"))
    WRITTEN_WITH.add(record["reliacode_version"])


def other_versions() -> str | None:
    """What a test run says at its end when another version wrote the texts that were compared."""
    others = sorted(WRITTEN_WITH - {reliacode.__version__})
    if not others:
        return None
    return (
        f"reliacode {' and '.join(others)} wrote the texts in the studies' results/, and this is "
        f"{reliacode.__version__}. The tests compared them without the version."
    )


def copy_examples(folder: Path) -> Path:
    """Copy ``examples/`` into ``folder``, as a reader of a guide has it, without any ``data/``.

    A study's ``data/`` holds the texts that somebody has downloaded. A copy of them would stay in
    the folder for temporary files, where nobody looks for it.
    """
    ignore = shutil.ignore_patterns("data", "__pycache__")
    return Path(shutil.copytree(STUDIES, folder / "examples", ignore=ignore))


def takes_downloaded_texts(
    source: Path, ignore: Callable[[str, list[str]], Iterable[str]] | None
) -> bool:
    """Whether ``shutil.copytree`` would copy the ``data/`` in which a study's ``load.py`` puts the
    texts. The folder need not be there: on GitHub, nobody has downloaded any text."""
    source = source.resolve()
    for script in STUDIES.resolve().glob("*/load.py"):
        data = script.with_name("data")
        if source == data or data in source.parents:
            return True
        if source in data.parents:
            names = data.relative_to(source).parts
            folders = (source.joinpath(*names[:depth]) for depth in range(len(names)))
            if ignore is None or not any(
                name in ignore(str(folder), [name])
                for folder, name in zip(folders, names, strict=True)
            ):
                return True
    return False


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
