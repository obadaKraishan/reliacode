"""The whole methods text and the whole supplement of the invented study, in both formats, word
for word.

The files are in ``tests/fixtures/methods/``. When a change to the wording is meant, write them
again with ``tests/reference/make_methods_golden.py``, and read the difference before you commit
it."""

from pathlib import Path

import pytest

from helpers import FIXTURES
from markup_tools import same_words
from methods_case import golden

FOLDER = FIXTURES / "methods"
NAMES = ("methods.md", "methods.tex", "supplement.md", "supplement.tex")


@pytest.mark.parametrize("ending", ["md", "tex"])
def test_the_golden_files(ending: str, tmp_path: Path) -> None:
    golden().save(tmp_path / f"methods.{ending}", tmp_path / f"supplement.{ending}")
    for name in (f"methods.{ending}", f"supplement.{ending}"):
        written = (tmp_path / name).read_text(encoding="utf-8")
        assert written == (FOLDER / name).read_text(encoding="utf-8"), name


def test_the_golden_files_say_the_same_in_both_formats() -> None:
    assert sorted(path.name for path in FOLDER.iterdir()) == sorted(NAMES)
    for name, words in (("methods", 380), ("supplement", 1900)):
        shown = [(FOLDER / f"{name}.{end}").read_text(encoding="utf-8") for end in ("md", "tex")]
        assert len(same_words(*shown)) > words
