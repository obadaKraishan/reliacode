"""Every Python block in the README and in docs/ can be pasted into Python's own prompt. The prompt
of Python 3.12 and older reads line by line, and an indented part ends only with an empty line. A
file with the same lines would run without it."""

import codeop
import re
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
#: A block in a list is indented, and the site's copy button leaves that indent out.
BLOCK = re.compile(r"^( *)```python\n(.*?)^\1```$", flags=re.DOTALL | re.MULTILINE)
PAGES = {
    path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    if "_build" not in path.parts
}
BLOCKS = {
    f"{page}:{len(text[: block.start()].splitlines()) + 1}": textwrap.dedent(block[2])
    for page, text in PAGES.items()
    for block in BLOCK.finditer(text)
}


def left_waiting(block: str) -> list[str]:
    """The lines that the prompt still waits to finish when the whole block has been pasted. It
    refuses a line that does not belong to the part before it with a SyntaxError."""
    waiting: list[str] = []
    for line in [*block.splitlines(), ""]:
        waiting.append(line)
        if codeop.compile_command("\n".join(waiting)) is not None:
            waiting = []
    return waiting


@pytest.mark.parametrize("place", BLOCKS)
def test_a_block_can_be_pasted_into_pythons_prompt(place: str) -> None:
    assert left_waiting(BLOCKS[place]) == []


def test_no_block_is_left_out() -> None:
    assert len(BLOCKS) == sum(text.count("```python") for text in PAGES.values()) > 0


def test_a_missing_empty_line_is_noticed() -> None:
    lines = "for number in [1, 2]:\n    print(number)\nprint('done')\n"
    with pytest.raises(SyntaxError):
        left_waiting(lines)
    assert left_waiting(lines.replace("\nprint('done')", "\n\nprint('done')")) == []
