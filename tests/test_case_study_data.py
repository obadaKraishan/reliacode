"""The data of the case study on economic news: the loader saves only the files the study used, and
the human codes and samples in the repository are what the loader makes of them. No test reads the
network, so the source's files are invented here."""

import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import httpx
import pytest

from economic_news_case import load

INVENTED = {
    "data/intermediate/gold.csv": "id,value\n1,-1\n2,0\n3,1\n",
    # Crowd coders also coded headline 4, which has no agreed tone.
    "data/intermediate/crowdcodings.csv": (
        "id,job,coder,trust,value\n1,7,1,0.9,-1\n1,7,2,0.8,0\n3,7,1,0.9,1\n4,7,1,0.9,1\n"
    ),
    "data/intermediate/manual_coding.csv": "id,coder,value\n2,12,0\n2,3,1\n",
    "data/intermediate/combined_predictions.csv": (
        "id,method,variable,value\n1,manual,manual1,-1\n2,manual,manual3,0\n3,ml,cnn,1\n"
    ),
    "data/intermediate/sentences_ml.csv": "id,headline,value,gold\n"
    + "".join(
        f"{n},invented {n},{n % 3 - 1},{'TRUE' if n < 4 else 'FALSE'}\n"
        for n in range(1, 400)
        if n != 4
    ),
    # 402 to 449 are free for the test: 400 repeats a headline that a model codes, and a student
    # coded 401 in the reliability sample.
    "data/intermediate/metadata.csv": "id,headline\n4,invented 4\n400,invented 7 \n"
    + "".join(f"{n},invented {n}\n" for n in [*range(1, 4), *range(5, 400), *range(401, 450)]),
    # 50 is television, 51 and 401 have one coder, and in 52 one code says "not about the economy".
    "data/raw/icr_data.csv": "ID;Codeur;Source;Toon_Kop\n50;1;1;0\n50;2;1;0\n51;1;0;4\n51;2;0; \n"
    "52;1;0;0\n52;2;0;2\n52;3;0;9\n401;1;0;4\n",
    "LICENSE": "invented\n",
}


class Source:
    """A stand-in for the place where the files are. It keeps the addresses it was asked for."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files
        self.asked: list[str] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(str(request.url))
        name = str(request.url).removeprefix(f"{load.SOURCE}/")
        return httpx.Response(200, content=self.files[name].encode())


@pytest.fixture
def invented(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder with the invented files, fetched by the loader."""
    hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in INVENTED.items()}
    monkeypatch.setattr(load, "FILES", hashes)
    load.fetch(tmp_path, Source(INVENTED).transport)
    return tmp_path


def test_every_file_comes_from_one_commit_and_has_a_checksum() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", load.COMMIT)
    assert load.SOURCE.endswith(f"/vanatteveldt/ecosent/{load.COMMIT}")
    assert all(re.fullmatch(r"[0-9a-f]{64}", checksum) for checksum in load.FILES.values())


def test_a_file_that_is_there_and_right_is_not_fetched_again(invented: Path) -> None:
    source = Source(INVENTED)
    load.fetch(invented, source.transport)
    assert source.asked == []
    (invented / "LICENSE").write_text("damaged", encoding="utf-8")
    load.fetch(invented, source.transport)
    assert source.asked == [f"{load.SOURCE}/LICENSE"]
    assert (invented / "LICENSE").read_text(encoding="utf-8") == INVENTED["LICENSE"]


def test_a_file_that_changed_at_its_source_is_refused_and_not_saved(
    invented: Path, tmp_path: Path
) -> None:
    changed = Source(INVENTED | {"LICENSE": "other words\n"})
    empty = tmp_path / "empty"
    with pytest.raises(ValueError, match=r"^LICENSE is not the file that this study used") as error:
        load.fetch(empty, changed.transport)
    assert hashlib.sha256(b"other words\n").hexdigest() in str(error.value)
    assert not (empty / "LICENSE").exists()


def test_the_human_codes_are_read_as_the_authors_read_them(invented: Path) -> None:
    codes = [tuple(row.values()) for row in load.human_codes(invented)]
    assert [code for code in codes if code[0] != "archive"] == [
        ("agreed", "1", "authors", "negative"),
        ("agreed", "2", "authors", "neutral"),
        ("agreed", "3", "authors", "positive"),
        ("crowd", "1", "1", "negative"),
        ("crowd", "1", "2", "neutral"),
        ("crowd", "3", "1", "positive"),
        ("students", "2", "3", "positive"),
        ("students", "2", "12", "neutral"),
        ("one_student", "1", "drawn", "negative"),
        ("three_students", "2", "vote", "neutral"),
        ("reliability", "52", "1", "negative"),
        ("reliability", "52", "2", "neutral"),
    ]
    archive = [code for code in codes if code[0] == "archive"]
    assert len(archive) == 395
    assert archive[0] == ("archive", "5", "student", "positive")


def test_the_test_headlines_are_ones_that_no_figure_uses(invented: Path) -> None:
    drawn = load.samples(invented)
    assert set(drawn["sample_of_300"]) <= {str(n) for n in range(5, 400)}
    assert set(drawn["test_of_20"]) <= {str(n) for n in range(402, 450)}
    texts = load.headlines_for_a_test(invented)
    assert list(texts) == drawn["test_of_20"]
    assert not set(texts.values()) & set(load.headlines(invented).values())


@pytest.fixture(scope="module")
def committed() -> list[dict[str, str]]:
    with load.HUMAN_CODES.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_the_repository_has_every_human_code_that_a_figure_uses(
    committed: list[dict[str, str]],
) -> None:
    assert Counter(row["set"] for row in committed) == {
        "agreed": 284,
        "crowd": 5 * 284,
        "students": 835,
        "one_student": 280,
        "three_students": 107,
        "reliability": 760,
        "archive": 6038,
    }
    tones = {
        name: Counter(row["tone"] for row in committed if row["set"] == name)
        for name in ("agreed", "archive")
    }
    assert tones["agreed"] == {"negative": 99, "neutral": 112, "positive": 73}
    assert tones["archive"] == {"negative": 1972, "neutral": 2673, "positive": 1393}


def test_the_samples_are_the_ones_the_seed_draws(committed: list[dict[str, str]]) -> None:
    samples = json.loads(load.SAMPLES.read_text(encoding="utf-8"))
    archive = [row["id"] for row in committed if row["set"] == "archive"]
    assert samples["seed"] == load.SEED
    assert samples["sample_of_300"] == random.Random(load.SEED).sample(archive, 300)
    assert len(set(samples["test_of_20"])) == 20
    assert not set(samples["test_of_20"]) & {row["id"] for row in committed}


def test_the_repository_has_codes_and_no_headline(committed: list[dict[str, str]]) -> None:
    for row in committed:
        assert re.fullmatch(r"\d+", row["id"])
        assert re.fullmatch(r"\d+|authors|student|drawn|vote", row["coder"])
        assert row["tone"] in load.TONES.values()
    assert re.fullmatch(r'[\d\s,:"{}\[\]]+', re.sub(r'"[a-z_0-9]+":', "", load.SAMPLES.read_text()))
