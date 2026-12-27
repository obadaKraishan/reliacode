"""The data of the case study on personal attacks: the loader warns before it downloads, saves only
the files the study used and shows no comment, and the repository holds counts and our own numbers
only. No test reads the network, so the source's files are invented here."""

import csv
import hashlib
import json
import random
import re
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from personal_attacks_case import load

COMMENTS = {
    # A line break and a tab, as the source writes them.
    101: ("NEWLINE_TOKENWho wrote this?NEWLINE_TOKENTAB_TOKENPlease sign. ", "random"),
    102: ("NEWLINE_TOKEN TAB_TOKEN", "blocked"),  # empty
    **{n: (f"invented comment {n}", "blocked") for n in range(103, 160)},
    160: ("invented comment 103", "random"),  # the same text twice
}
#: Who coded comment 101: the coder, whether they marked an attack, and the point they chose.
CODES = [(1, 1, -2), (2, 1, 0), (3, 0, 1), (4, 0, -3), (5, 1, -1)]


def tsv(*rows: object) -> str:
    return "".join("\t".join(str(cell) for cell in row) + "\n" for row in rows)


def invented_files() -> dict[str, str]:
    others = [(unit, coder, 0, 0) for unit in range(102, 161) for coder in (1, 7)]
    codes = [(101, *code) for code in CODES] + others
    return {
        load.ATTACK: tsv(
            ("rev_id", "worker_id", "quoting_attack", "attack"),
            *((unit, coder, "0.0", float(attack)) for unit, coder, attack, _ in codes),
        ),
        load.COMMENTS: tsv(
            ("rev_id", "comment", "year", "sample"),
            *((f"{unit}.0", text, 2012, sample) for unit, (text, sample) in COMMENTS.items()),
        ),
        load.AGGRESSION: tsv(
            ("rev_id", "worker_id", "aggression", "aggression_score"),
            *((unit, coder, float(point < 0), float(point)) for unit, coder, _, point in codes),
        ),
    }


class Source:
    """A stand-in for figshare. It keeps the addresses it was asked for."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = {number: files[name] for name, (number, _) in load.FILES.items()}
        self.asked: list[str] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(str(request.url))
        return httpx.Response(200, content=self.files[request.url.path.split("/")[-1]].encode())


@pytest.fixture
def invented(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder with the invented files, fetched by the loader, and smaller samples."""
    files = invented_files()
    hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()}
    numbers = {name: number for name, (number, _) in load.FILES.items()}
    monkeypatch.setattr(load, "FILES", {name: (numbers[name], hashes[name]) for name in hashes})
    for name, size in (("ARCHIVE", 40), ("SAMPLE", 12), ("TEST", 5)):
        monkeypatch.setattr(load, name, size)
    load.fetch(tmp_path, Source(files).transport)
    return tmp_path


def test_the_files_come_from_figshare_and_each_has_a_checksum() -> None:
    assert load.SOURCE == "https://ndownloader.figshare.com/files"
    for number, checksum in load.FILES.values():
        assert re.fullmatch(r"\d{7}", number)
        assert re.fullmatch(r"[0-9a-f]{64}", checksum)


def test_a_file_that_is_there_and_right_is_not_fetched_again(invented: Path) -> None:
    source = Source(invented_files())
    load.fetch(invented, source.transport)
    assert source.asked == []
    (invented / load.ATTACK).write_text("damaged", encoding="utf-8")
    load.fetch(invented, source.transport)
    assert source.asked == [f"{load.SOURCE}/7554637"]
    load.check_files(invented)


def test_a_file_that_changed_at_its_source_is_refused_and_not_saved(
    invented: Path, tmp_path: Path
) -> None:
    changed = Source(invented_files() | {load.ATTACK: "other words\n"})
    empty = tmp_path / "empty"
    with pytest.raises(ValueError, match=r"^attack_annotations.tsv is not the file that") as error:
        load.fetch(empty, changed.transport)
    assert hashlib.sha256(b"other words\n").hexdigest() in str(error.value)
    assert not empty.exists()
    with pytest.raises(SystemExit, match=r"Read the warning in examples/personal-attacks/README"):
        load.check_files(empty)


@pytest.fixture
def run_the_script(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> Callable[..., str]:
    """Runs load.py with these options and returns what it printed. Each download is a line."""
    monkeypatch.setattr(load, "fetch", lambda: print("DOWNLOAD"))
    monkeypatch.setattr(load, "check_files", lambda: None)
    monkeypatch.setattr(load, "tables", lambda: {tmp_path / "votes.csv": "a\n"})

    def run(*options: str) -> str:
        monkeypatch.setattr("sys.argv", ["load.py", *options])
        load.main()
        return capsys.readouterr().out

    return run


def test_nothing_is_downloaded_before_the_warning(
    run_the_script: Callable[..., str], tmp_path: Path
) -> None:
    assert run_the_script("--fetch", "--write").startswith(f"{load.WARNING}\nDOWNLOAD\n")
    assert "insults, slurs and threats" in load.WARNING
    assert (tmp_path / "votes.csv").read_text(encoding="utf-8") == "a\n"
    alone = run_the_script()
    assert "DOWNLOAD" not in alone
    assert "votes.csv: follows from these files." in alone
    (tmp_path / "votes.csv").write_text("b\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"^votes.csv does not follow from these files.$"):
        run_the_script()


def test_the_codes_of_a_comment_become_counts(invented: Path) -> None:
    first = load.comments(invented)[101]
    assert first.text == "Who wrote this?\n\tPlease sign."
    assert (first.sample, first.coders, first.attack) == ("random", 5, 3)
    # Of the three who marked an attack, only coder 2 gave no minus sign.
    assert first.attack_not_aggressive == 1
    assert first.points == {-2: 1, 0: 1, 1: 1, -3: 1, -1: 1}
    assert first.levels == (2, 1, 1, 1)
    assert "Who wrote this?" not in repr(first)


def test_the_samples_are_drawn_apart(invented: Path) -> None:
    every, drawn = load.comments(invented), load.draw(invented)
    assert drawn.archive == random.Random(load.SEED).sample(sorted(COMMENTS), 40)
    assert len(set(drawn.sample)) == 12
    assert set(drawn.sample) <= set(range(1, 41))
    texts = load.texts(invented)
    assert list(texts.values()) == [each for unit in drawn.archive if (each := every[unit].text)]
    # The empty comment keeps its number and is not sent to a model.
    assert 102 not in drawn.archive or str(drawn.archive.index(102) + 1) not in texts
    trial = load.texts_for_a_test(invented)
    assert list(trial) == [f"test {n}" for n in range(1, 6)]
    assert all(trial.values())
    assert not set(trial.values()) & set(texts.values())
    assert not set(drawn.test) & set(drawn.archive)


def test_the_tables_hold_counts_and_our_numbers(invented: Path) -> None:
    made = {path.name: text for path, text in load.tables(invented).items()}
    assert made["votes.csv"] == (
        "sample,coders,attack,comments\nblocked,2,0,58\nrandom,2,0,1\nrandom,5,3,1\n"
    )
    head, *lines = made["points.csv"].splitlines()
    assert head == (
        "sample,friendly_3,friendly_2,friendly_1,neutral,aggressive_1,aggressive_2,aggressive_3,"
        "comments"
    )
    assert lines == ["blocked,0,0,0,2,0,0,0,58", "random,0,0,0,2,0,0,0,1", "random,0,0,1,1,1,1,1,1"]
    lines = made["human_codes.csv"].splitlines()[1:]
    assert [line.split(",")[0] for line in lines] == [str(n) for n in range(1, 41)]
    if 101 in (archive := load.draw(invented).archive):
        assert lines[archive.index(101)].endswith(",5,3,1,2,1,1,1")
    # The same comments give the same fingerprint, and others give another one.
    samples = json.loads(made["samples.json"])
    assert samples["fingerprint_of_the_6000"] == load.fingerprint(archive)
    assert load.fingerprint(archive[1:]) != load.fingerprint(archive)


def table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_the_repository_has_every_code_as_a_count() -> None:
    votes, points = table(load.VOTES), table(load.POINTS)
    assert (len(votes), len(points)) == (515, 10_116)
    for rows, codes in (
        (votes, lambda row: int(row["coders"])),
        (points, lambda row: sum(int(row[name]) for name in load.SEVEN.values())),
    ):
        assert sum(int(row["comments"]) for row in rows) == 115_864
        assert sum(int(row["comments"]) * codes(row) for row in rows) == 1_365_217
    # The paper's Table 1 has the share of attacks by the vote: 0.9%, 16.9% and 11.7%.
    for kinds, share in ((["random"], 0.009), (["blocked"], 0.169), (["random", "blocked"], 0.117)):
        those = [row for row in votes if row["sample"] in kinds]
        attacks = sum(
            int(row["comments"]) for row in those if 2 * int(row["attack"]) > int(row["coders"])
        )
        assert round(attacks / sum(int(row["comments"]) for row in those), 3) == share


def test_the_repository_has_no_comment_and_no_id() -> None:
    """Counts, our numbers from 1 to 6,000, the two kinds of sample, and two hashes over lists."""
    for path, columns in (
        (load.VOTES, 4),
        (load.POINTS, 9),
        (load.HUMAN_CODES, 8),
    ):
        head, *lines = path.read_text(encoding="utf-8").splitlines()
        assert not re.search(r"rev|worker|user|year|comment\b", head)
        for line in lines:
            assert re.fullmatch(r"(?:random|blocked|\d+)(?:,\d+)+", line)
            assert line.count(",") == columns - 1
    people = table(load.HUMAN_CODES)
    assert [int(row["number"]) for row in people] == [*range(1, 6001)]
    for row in people:
        assert sum(int(row[level]) for level in load.LEVELS) == int(row["coders"])
        assert int(row["attack_not_aggressive"]) <= int(row["attack"]) <= int(row["coders"])
    samples = json.loads(load.SAMPLES.read_text(encoding="utf-8"))
    assert samples["seed"] == load.SEED
    assert len(set(samples["sample_of_300"])) == 300
    assert set(samples["sample_of_300"]) <= {*range(1, 6001)}
    hashes = [samples["fingerprint_of_the_6000"], samples["fingerprint_of_the_test_of_20"]]
    assert all(re.fullmatch(r"sha256:[0-9a-f]{64}", each) for each in hashes)
    assert len(samples) == 4
