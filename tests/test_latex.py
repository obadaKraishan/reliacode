"""The paper of docs/methods.md compiles with pdfLaTeX around the study's text, around texts made of
signs of markup and around texts whose coders have long names, and no line of them runs into the
margin.

Few computers have LaTeX, so without it the papers are skipped. Where it has to be there, as in the
job "LaTeX" of the checks, the variable RELIACODE_NEEDS_LATEX turns the skip into a failure."""

import os
import re
import shutil
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest

from methods_case import golden, of_coders, of_signs
from reliacode import MethodsText

NEEDED = "RELIACODE_NEEDS_LATEX"
#: How many points a line may be too wide: less than 2 millimeters, which few readers would see.
MARGIN = 5.0
PAGE = Path(__file__).parent.parent / "docs" / "methods.md"
#: Two coders, whose columns have room for their names, and two groups of six, the most that one
#: table holds, whose names LaTeX has to break.
TWO = ("Alexandra", "Christopher")
SIX = tuple(f"annotator{number}" for number in range(1, 7))
OTHERS = (
    *("annotator-1", "annotator_2", "MOHAMMED", "Anne-Catherine", "Venkataraman"),
    "student.assistant",
)


def need_pdflatex() -> None:
    """Skip the test where pdfLaTeX is missing, or fail it where it has to be there."""
    if shutil.which("pdflatex") is None:
        if os.environ.get(NEEDED):
            pytest.fail(f"pdflatex is not on this computer, and {NEEDED} asks for it")
        pytest.skip("pdflatex is not on this computer")


def compiled(made: MethodsText, folder: Path) -> str:
    """Compile the page's paper around a text and its supplement, and give LaTeX's log."""
    (paper,) = re.findall(r"```latex\n(.*?)```", PAGE.read_text(encoding="utf-8"), re.DOTALL)
    (folder / "paper.tex").write_text(paper, encoding="utf-8")
    made.save(folder / "methods.tex", folder / "supplement.tex")
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"]
    # LaTeX breaks the lines of its log after 79 characters, unless it is told otherwise.
    environment = os.environ | {"max_print_line": "1000"}
    for _ in range(2):  # a long table has its final widths the second time
        done = subprocess.run(
            command, cwd=folder, env=environment, capture_output=True, timeout=300
        )
        assert done.returncode == 0, done.stdout.decode("utf-8", "replace")[-3000:]
    assert (folder / "paper.pdf").stat().st_size > 0
    return (folder / "paper.log").read_text(encoding="utf-8", errors="replace")


def too_wide(log: str) -> list[float]:
    """By how many points each line that is too wide runs into the margin, the widest first."""
    widths = re.findall(r"Overfull \\hbox \((\d+(?:\.\d+)?)pt too wide\)", log)
    return sorted(map(float, widths), reverse=True)


@pytest.mark.parametrize(
    "make",
    [
        *(golden, partial(of_signs, "comments"), of_signs),
        *(partial(of_coders, *names) for names in (TWO, SIX, OTHERS)),
    ],
    ids=["study", "signs", "units", "two", "six", "others"],
)
def test_the_paper_compiles(make: Callable[[], MethodsText], tmp_path: Path) -> None:
    need_pdflatex()
    widths = too_wide(compiled(make(), tmp_path))
    print("points too wide:", widths or "none")
    assert not [each for each in widths if each > MARGIN]


def test_the_lines_that_are_too_wide_are_read_from_the_log() -> None:
    log = (
        "Overfull \\hbox (4.75pt too wide) in paragraph at lines 3--9\n"
        "[]\\T1/lmr/m/n/10 The co-ders agreed\n"
        "Underfull \\hbox (badness 10000) in paragraph at lines 12--12\n"
        "Overfull \\hbox (53.02014pt too wide) in alignment at lines 20--41\n"
        "Overfull \\vbox (7.0pt too high) has occurred while \\output is active\n"
    )
    assert too_wide(log) == [53.02014, 4.75]
    assert too_wide("Output written on paper.pdf (3 pages, 91234 bytes).") == []


def test_a_missing_pdflatex_is_a_failure_only_where_it_is_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.delenv(NEEDED, raising=False)
    with pytest.raises(pytest.skip.Exception):
        need_pdflatex()
    monkeypatch.setenv(NEEDED, "1")
    with pytest.raises(pytest.fail.Exception, match="asks for it"):
        need_pdflatex()
