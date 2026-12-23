"""What methods_text() returns beside its two texts: the points that the author still has to
write, and the method that saves the files."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from methods_case import (
    CODEBOOK,
    PRICES,
    SEVERITY,
    agree,
    answer,
    entry,
    estimated,
    many_variables,
    small,
    strata_of,
    study,
    with_answers,
    written,
)
from reliacode import Codebook, FakeBackend, MethodsText, summarize

# What the author still has to write ------------------------------------------------------------

MODEL = (
    "The model's provider, its size and where to find it, and any change made to it, such as "
    "fine-tuning."
)
CHOSEN = "Where the comments come from, and how they were chosen."
COMPARED = "How the comments for the agreement figures were chosen, and why that many."
GOLD = "How the gold comments were drawn."
ALWAYS = [
    "How personal data in the comments was handled.",
    "Where readers can find the code and the codebook.",
    "Funding and competing interests.",
]


def points(codebook: Codebook = CODEBOOK, **inputs: object) -> list[str]:
    return list(written(codebook, **inputs).still_to_write)


def test_the_points_of_the_study() -> None:
    assert points(**study().inputs) == [
        MODEL,
        CHOSEN,
        COMPARED,
        f"{GOLD} The prevalence intervals assume a random sample within each stratum.",
        "Who anna and ben are, how they were trained, whether they worked independently of each "
        "other and of the model, and how their differences were settled.",
        *ALWAYS,
    ]


def test_each_input_brings_only_its_own_points() -> None:
    of = study()
    assert points(run=of.run) == [MODEL, CHOSEN, *ALWAYS]
    assert points(ledger=of.ledger) == [MODEL, CHOSEN, *ALWAYS]
    # The coders may all be people, so there may be no model to describe.
    assert points(reliability=of.coders) == [
        CHOSEN,
        COMPARED,
        "Who anna and ben are, how they were trained, whether they worked independently of each "
        "other, and how their differences were settled.",
        *ALWAYS,
    ]
    assert points(reliability=of.model) == [
        MODEL,
        CHOSEN,
        COMPARED,
        "Who anna is, how they were trained, and whether they worked independently of the model.",
        *ALWAYS,
    ]
    assert points(prevalence=estimated(CODEBOOK, sample=30)) == [
        MODEL,
        CHOSEN,
        f"{GOLD} The prevalence intervals assume a random sample.",
        "Who anna is, how they were trained, and whether they worked independently of the model.",
        *ALWAYS,
    ]


def test_a_run_by_a_test_backend_has_no_model_to_describe() -> None:
    scripted = small([], backend=FakeBackend([answer("none")] * 2))
    assert points(run=scripted) == [CHOSEN, *ALWAYS]
    assert points(run=scripted, reliability=study().model) == [
        CHOSEN,
        COMPARED,
        "Who anna is and how they were trained.",
        *ALWAYS,
    ]


def test_several_models_to_describe() -> None:
    models = (
        "The models' providers, their sizes and where to find them, and any changes made to them, "
        "such as fine-tuning."
    )
    first = study().run.results[0].responses[0]
    lines = [entry(first, model_requested=name) for name in ("one", "two")]
    assert points(ledger=summarize(lines, PRICES))[0] == models

    def two(number: int, each: object) -> dict[str, object]:
        name = "one" if number else "two"
        return {"parameters": each.parameters.model_copy(update={"model": name})}

    run = with_answers(small([answer("none")] * 2), two)
    assert points(run=run)[0] == models


def test_a_gold_sample_without_an_interval() -> None:
    codebook = many_variables(2)
    none = {"anna": dict.fromkeys(range(1, 31))}
    undefined = estimated(codebook, values={"v0": none, "v1": none})
    assert GOLD in points(codebook, prevalence=undefined)
    both = [
        estimated(codebook, values={"v1": none}).variables[0],
        estimated(codebook, strata=strata_of(60, 30)).variables[1],
    ]
    assert f"{GOLD} The prevalence intervals assume a random sample." in points(
        codebook, prevalence=both
    )


def test_the_coders_are_named_once_and_many_are_counted() -> None:
    names = ("anna", "ben", "carl", "dora", "emil", "fay")
    who = [agree(coders=names), agree(coders=("ben", "anna"), variable=SEVERITY)]
    shown = points(reliability=who)[2]
    assert shown.startswith("Who anna, ben, carl, dora, emil and fay are, how they were trained,")
    shown = points(reliability=agree(coders=(*names, "gus")))[2]
    assert shown.startswith("Who the 7 coders are, how they were trained,")


def test_the_points_are_plain_text() -> None:
    shown = written(units="tweets & *posts*", reliability=agree(coders=("a\nna_1", "<ben>")))
    assert shown.still_to_write[0].startswith("Where the tweets & *posts* come from")
    assert shown.still_to_write[2].startswith("Who a na_1 and <ben> are")


# Saving ----------------------------------------------------------------------------------------


def test_the_ending_of_a_files_name_picks_its_format(tmp_path: Path) -> None:
    made = written(**study().inputs)
    made.save(tmp_path / "methods.md", tmp_path / "supplement.md")
    made.save(str(tmp_path / "methods.tex"), str(tmp_path / "supplement.TeX"))
    found = {path.name: path.read_bytes().decode("utf-8") for path in tmp_path.iterdir()}
    assert found == {
        "methods.md": made.text_markdown,
        "supplement.md": made.supplement_markdown,
        "methods.tex": made.text_latex,
        "supplement.TeX": made.supplement_latex,
    }


def test_the_text_can_be_saved_alone_and_a_file_that_exists_is_replaced(tmp_path: Path) -> None:
    path = tmp_path / "methods.md"
    path.write_text("An older text, longer than the new one. " * 200, encoding="utf-8")
    made = written(reliability=study().coders)
    made.save(path)
    assert path.read_text(encoding="utf-8") == made.text_markdown
    assert [each.name for each in tmp_path.iterdir()] == ["methods.md"]


@pytest.mark.parametrize("name", ["methods.docx", "methods.txt", "methods", ".md"])
def test_another_ending_is_refused_before_anything_is_written(name: str, tmp_path: Path) -> None:
    made = written(reliability=study().coders)
    for files, what in (((tmp_path / name,), "text"), ((tmp_path / "a.md", name), "supplement")):
        with pytest.raises(ValueError, match=r"picks the format: \.md for Markdown or \.tex") as e:
            made.save(*files)
        assert str(e.value).startswith(f'{what} is "')
    assert not list(tmp_path.iterdir())


def test_the_texts_cannot_be_changed_or_given_other_fields() -> None:
    made = written(run=small([answer("none")] * 2))
    with pytest.raises(ValidationError, match="frozen"):
        made.text_markdown = "Another text."
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        MethodsText(**made.model_dump(), title="Another field.")


def test_the_text_and_the_supplement_need_two_files(tmp_path: Path) -> None:
    made = written(reliability=study().coders)
    (tmp_path / "in").mkdir()
    with pytest.raises(ValueError, match="Give each a file of its own"):
        made.save(tmp_path / "a.md", tmp_path / "in" / ".." / "a.md")
    assert not (tmp_path / "a.md").exists()


@pytest.mark.parametrize(("wrong", "shown"), [(None, "empty"), (3, "the number 3")])
def test_a_file_needs_a_name(wrong: object, shown: str) -> None:
    made = written(reliability=study().coders)
    with pytest.raises(TypeError) as error:
        made.save(wrong)
    assert str(error.value) == (
        f'text should be the name of a file, such as "text.md", but it is {shown}.'
    )
