"""The quickstart works from its first file to its last list, and prints what the page shows."""

import json
import re
from pathlib import Path

import pytest

from quickstart_case import FILES, PAGE, PYTHON, Done, answers, do_the_quickstart

#: Each block of Python with what the page shows after it: a block of text, or a quoted text.
SHOWN = re.findall(
    r"```python\n(.*?)```\n\n(?:```text\n(.*?)```|((?:>[^\n]*\n)+))", PAGE, flags=re.DOTALL
)


@pytest.fixture(scope="module")
def done(tmp_path_factory: pytest.TempPathFactory) -> Done:
    with pytest.MonkeyPatch.context() as patch:
        return do_the_quickstart(tmp_path_factory.mktemp("quickstart"), patch)


def test_each_block_prints_what_the_page_shows(done: Done) -> None:
    assert [block for block, _, _ in SHOWN] == PYTHON  # the page shows every output
    for printed, (_, text, quoted) in zip(done.printed, SHOWN, strict=True):
        if text:
            assert printed == text
        else:
            assert printed.split() == re.sub(r"^> ?", "", quoted, flags=re.MULTILINE).split()


def test_the_page_names_every_file_that_its_python_reads() -> None:
    read = re.findall(r'(?:open|load_codebook)\("([^"]+)"|read_codes\(codebook, "([^"]+)"', PAGE)
    assert {first or second for first, second in read} == set(FILES)
    assert set(FILES) == {"codebook.yaml", "comments.csv", "codes.csv"}


def test_a_dozen_comments_go_to_the_model_that_the_page_downloads(done: Done) -> None:
    assert len(answers()) == len(done.requests) == 12
    (model,) = re.findall(r"ollama pull (\S+)", PAGE)
    for request in done.requests:
        assert request.url == "http://localhost:11434/v1/chat/completions"
        assert json.loads(request.content)["model"] == model


def test_the_fingerprint_on_the_page_is_the_codebooks(done: Done) -> None:
    (shown,) = re.findall(r"`(sha256:\w+)` is the fingerprint of the codebook", PAGE)
    assert done.names["codebook"].content_hash().startswith(shown)


def test_reliacode_is_installed_from_its_own_repository() -> None:
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    (home,) = re.findall(r'^Repository = "(.+)"$', pyproject, flags=re.MULTILINE)
    assert f'pip install "git+{home}"' in PAGE
    assert f"pip install {home}/archive/refs/heads/main.zip" in PAGE
