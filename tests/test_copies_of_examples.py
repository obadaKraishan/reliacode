"""No test copies the texts that somebody has downloaded for a case study. They are in the study's
``data/``, which git ignores, and a copy would stay in the folder for temporary files."""

import shutil
from pathlib import Path

import pytest

import study_scripts

OURS = {
    "codebooks/stance.yaml",
    "attacks/load.py",
    "attacks/results/figures.json",
    "news/load.py",
}
DOWNLOADED = {"attacks/data/comments.csv", "news/data/data/headlines.csv"}


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A made-up repository with two studies. Every text in it is invented."""
    folder = tmp_path / "repository"
    for name in OURS | DOWNLOADED:
        file = folder / "examples" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("invented\n", encoding="utf-8")
    monkeypatch.setattr(study_scripts, "STUDIES", folder / "examples")
    return folder


def files(folder: Path) -> set[str]:
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}


def test_a_copy_of_the_examples_leaves_the_downloaded_texts_out(
    repository: Path, tmp_path: Path
) -> None:
    assert files(repository / "examples") == OURS | DOWNLOADED
    copy = study_scripts.copy_examples(tmp_path / "reader")
    assert copy == tmp_path / "reader" / "examples"
    assert files(copy) == OURS


@pytest.mark.parametrize("fetched", [True, False], ids=["fetched", "nothing fetched"])
@pytest.mark.parametrize("source", ["", "examples", "examples/news", "examples/attacks"])
def test_a_copy_that_would_take_them_along_fails(
    source: str, fetched: bool, repository: Path, tmp_path: Path
) -> None:
    """Also where nobody has fetched any text, so that GitHub finds such a test."""
    if not fetched:
        for study in ("news", "attacks"):
            shutil.rmtree(repository / "examples" / study / "data")
    with pytest.raises(AssertionError, match="would take downloaded texts along"):
        shutil.copytree(repository / source, tmp_path / "copy")
    other = shutil.ignore_patterns("results", "__pycache__")
    with pytest.raises(AssertionError, match="would take downloaded texts along"):
        shutil.copytree(repository / source, tmp_path / "copy", ignore=other)
    assert not (tmp_path / "copy").exists()


def test_a_copy_of_the_downloaded_folder_itself_fails(repository: Path, tmp_path: Path) -> None:
    for source in ("news/data", "news/data/data"):
        with pytest.raises(AssertionError, match="would take downloaded texts along"):
            shutil.copytree(repository / "examples" / source, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_any_other_folder_is_copied_as_before(repository: Path, tmp_path: Path) -> None:
    shutil.copytree(repository / "examples" / "codebooks", tmp_path / "copy")
    assert files(tmp_path / "copy") == {"stance.yaml"}
