"""A methods text names the version of reliacode, so the committed texts of the two case studies
differ from those that a later version writes. ``figures.py`` and the tests compare them without the
version, and say so in one line."""

import json
import re
from types import ModuleType

import pytest

import economic_news_case
import personal_attacks_case
import reliacode
import study_scripts
from reliacode._markup import _markdown_line
from reliacode._methods_facts import versions

STUDIES = pytest.mark.parametrize(
    "study", [economic_news_case, personal_attacks_case], ids=["economic-news", "personal-attacks"]
)
#: No version that wrote the committed texts will ever be one of these.
LATER = pytest.mark.parametrize("version", ["98.0.0", "98.0.1", "99.0.0.dev0"])


def written_with(study: ModuleType) -> str:
    record = json.loads((study.figures.RESULTS / "figures.json").read_text(encoding="utf-8"))
    return record["reliacode_version"]


@pytest.fixture
def run_figures(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> object:
    """Run a study's ``figures.py`` with another version of reliacode, and give what it printed. The
    figures come from ``results/``, because working them out again takes a minute."""

    def run(study: ModuleType, version: str) -> str:
        monkeypatch.setattr(reliacode, "__version__", version)
        monkeypatch.setattr(study.figures, "all_figures", lambda: study.RECORD)
        monkeypatch.setattr("sys.argv", ["figures.py"])
        study.figures.main()
        return capsys.readouterr().out

    return run


@STUDIES
def test_the_committed_texts_name_the_version_that_wrote_them(study: ModuleType) -> None:
    texts = [*study.figures.RESULTS.glob("*/*.md")]
    assert len(texts) == 4
    named = rf"with reliacode(?: \|)? .*\b{re.escape(written_with(study))}(?: |\.$)"
    for text in texts:
        assert re.search(named, text.read_text(encoding="utf-8"), re.MULTILINE), text


@STUDIES
@LATER
def test_a_later_version_finds_every_figure_again(
    study: ModuleType, version: str, run_figures
) -> None:
    *_, line, last = run_figures(study, version).splitlines()
    assert line == (
        f"reliacode {written_with(study)} wrote the texts in results/, and this is {version}. They "
        "are compared without the version."
    )
    assert last == "Every figure is the same as the committed one in results/."


@STUDIES
def test_the_same_version_says_nothing_about_it(study: ModuleType, run_figures) -> None:
    assert "without the version" not in run_figures(study, written_with(study))


@STUDIES
def test_a_text_that_differs_in_anything_else_is_still_named(
    study: ModuleType, run_figures, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One digit in each text, on the line that names the versions or in the row before it."""
    make = study.figures.all_files

    def changed(figures: dict) -> dict[str, str]:
        files = make(figures)
        texts = {name for name in files if name.endswith(("methods.md", "supplement.md"))}
        assert len(texts) == 4
        for name in texts:
            before, found, after = files[name].partition("omputed with reliacode")
            assert found
            at = max(before.rfind(digit) for digit in "0123456789")
            digit = "1" if before[at] == "0" else "0"
            files[name] = before[:at] + digit + before[at + 1 :] + found + after
        return files

    monkeypatch.setattr(study.figures, "all_files", changed)
    with pytest.raises(SystemExit) as error:
        run_figures(study, "99.0.0")
    assert str(error.value).count("is not the same as in results/") == 4


@STUDIES
@pytest.mark.parametrize(
    "parts",
    [
        [("coding", "0.1.0")],
        [("coding", "0.1.0.dev0"), ("agreement", "0.1.0"), ("prevalence", "0.1.0")],
        [("coding", "0.1.0rc1"), ("agreement", "0.1.0.post2"), ("prevalence", "1.0+local.7")],
    ],
    ids=["one", "two", "three"],
)
def test_the_versions_go_as_reliacode_writes_them(
    study: ModuleType, parts: list[tuple[str, str]]
) -> None:
    said = _markdown_line(versions(parts))
    assert all(version in said for _, version in parts)
    without = study.figures.without_version
    assert without(f"Computed with reliacode {said}.\n") == "Computed with reliacode.\n"
    assert without(f"| Computed with reliacode | {said} |\n") == "| Computed with reliacode | |\n"
    row = "| Supplement written with reliacode |"
    assert without(f"{row} 0.1.0 |\n") == f"{row} |\n"


@STUDIES
@pytest.mark.parametrize(
    "text",
    [
        "The codebook has version 0.1.0.",
        "Computed with reliacode.",
        "Computed with numpy 0.1.0.",
        "Coded with reliacode by 3 people.",
    ],
)
def test_nothing_else_goes(study: ModuleType, text: str) -> None:
    assert study.figures.without_version(text) == text


def test_what_stands_beside_a_version_stays() -> None:
    without = economic_news_case.figures.without_version
    assert (
        without("Computed with reliacode 0.1.0 (on a Mac).")
        == "Computed with reliacode (on a Mac)."
    )
    assert without("Computed with reliacode 0.1.0, seed 1.") == "Computed with reliacode, seed 1."


def test_a_test_run_says_it_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study_scripts, "WRITTEN_WITH", set())
    assert study_scripts.other_versions() is None
    for study in (economic_news_case, personal_attacks_case):
        study_scripts.note_version(study.figures)
    committed = " and ".join(
        sorted({written_with(economic_news_case), written_with(personal_attacks_case)})
    )
    monkeypatch.setattr(reliacode, "__version__", "99.0.0")
    assert study_scripts.other_versions() == (
        f"reliacode {committed} wrote the texts in the studies' results/, and this is 99.0.0. The "
        "tests compared them without the version."
    )
