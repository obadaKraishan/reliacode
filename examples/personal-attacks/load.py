"""Fetches the comments and the codes of their coders from the source, and draws the samples.

THE COMMENTS HOLD INSULTS, SLURS AND THREATS, and real people wrote them. This script shows none of
them, and no file of the repository holds one.

Run it from the folder of the repository:

    uv run python examples/personal-attacks/load.py --fetch

It downloads three files (136 MB) from figshare into examples/personal-attacks/data/, a folder that
git ignores. A file that is not the one the study used is refused. Then it checks that votes.csv,
points.csv, human_codes.csv and samples.json, which are in the repository, follow from these files.
Without --fetch it downloads nothing.

You need the comments only to ask the models again. The figures of the study come from the codes and
counts in the repository: see figures.py.
"""

import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import NamedTuple

import httpx

HERE = Path(__file__).parent
DATA = HERE / "data"
VOTES = HERE / "votes.csv"
POINTS = HERE / "points.csv"
HUMAN_CODES = HERE / "human_codes.csv"
SAMPLES = HERE / "samples.json"

WARNING = """\
These comments hold insults, slurs and threats. Real people wrote them, and some are about real
people. This script shows none of them. Open the files only if your work needs it, and delete the
folder data/ when you are done.
"""

#: figshare's address for downloads. The files are from two of its records: the attacks from
#: 10.6084/m9.figshare.4054689, version 6, the aggression from 10.6084/m9.figshare.4267550,
#: version 5. The comments in the two records are the same, so one file of them is enough.
SOURCE = "https://ndownloader.figshare.com/files"
ATTACK = "attack_annotations.tsv"
COMMENTS = "attack_annotated_comments.tsv"
AGGRESSION = "aggression_annotations.tsv"
#: Each file with its number at figshare and its SHA-256.
FILES = {
    ATTACK: ("7554637", "eb97decf252083d359273fe358d7b212614ead2119310c10601fd575fb91b5cf"),
    COMMENTS: ("7554634", "35348ef473842424f78bee54e83125064eddfbc250ebe49b4258a462a2509126"),
    AGGRESSION: ("7394506", "fe2629c30be695ae723704aa957bd34ae2331c83c4397015b9651e1e322f802d"),
}

#: The seed of the samples: the day the set-up was written.
SEED = 20261225
#: How many comments the models code, how many of these give the human codes for the prevalence, and
#: how many other comments test the set-up.
ARCHIVE, SAMPLE, TEST = 6000, 300, 20

#: The seven points that the coders chose from, as the source writes them, and the names of their
#: columns in points.csv.
SEVEN = {
    3: "friendly_3",
    2: "friendly_2",
    1: "friendly_1",
    0: "neutral",
    -1: "aggressive_1",
    -2: "aggressive_2",
    -3: "aggressive_3",
}
#: The four levels of the study: neutral or friendly, then one, two and three minus signs.
LEVELS = ("none", "slight", "clear", "very")


@dataclass
class Comment:
    """One comment, with the codes of its coders as counts."""

    sample: str  # how the authors came to it: "random", or "blocked" for around a block of a user
    text: str = field(repr=False)  # left out here, so that no message can show it
    attack: int = 0  # how many coders marked an attack
    attack_not_aggressive: int = 0  # how many of these gave no minus sign
    points: Counter[int] = field(default_factory=Counter)  # how many coders chose each point

    @property
    def coders(self) -> int:
        return self.points.total()

    @property
    def levels(self) -> tuple[int, int, int, int]:
        """How many coders chose each of the four ``LEVELS``."""
        minus = [self.points[-level] for level in (1, 2, 3)]
        return (self.coders - sum(minus), *minus)


class Draw(NamedTuple):
    """The random samples."""

    archive: list[int]  # the revision ids of the comments that the models code
    sample: list[int]  # our numbers of those that give the human codes for the prevalence
    test: list[int]  # the revision ids of the comments that test the set-up


# The files --------------------------------------------------------------------------------------


def fetch(folder: Path = DATA, transport: httpx.BaseTransport | None = None) -> None:
    """Download each file that is not in ``folder`` yet. ``transport`` is for the tests.

    Raises:
        ValueError: a file is not the one that the study used. It is not saved.
    """
    with httpx.Client(transport=transport, timeout=120, follow_redirects=True) as client:
        for name, (number, expected) in FILES.items():
            path = folder / name
            if path.exists() and sha256(path) == expected:
                continue
            answer = client.get(f"{SOURCE}/{number}")
            answer.raise_for_status()
            found = hashlib.sha256(answer.content).hexdigest()
            if found != expected:
                raise ValueError(
                    f"{name} is not the file that this study used, so it was not saved. Its "
                    f"SHA-256 is {found}, and it should be {expected}. Run the script again. If "
                    "that does not help, the file has changed at its source."
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(answer.content)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_files(folder: Path = DATA) -> None:
    """Stop with a hint when a file is missing or is not the one the study used."""
    for name, (_, expected) in FILES.items():
        if not (folder / name).exists() or sha256(folder / name) != expected:
            raise SystemExit(
                f"{name} is not on this computer, or it is not the file that this study used. "
                "Read the warning in examples/personal-attacks/README.md. Then run:\n\n"
                "    uv run python examples/personal-attacks/load.py --fetch"
            )


def rows(name: str, columns: Sequence[str], folder: Path) -> Iterator[list[str]]:
    """The columns named, row by row."""
    with (folder / name).open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, delimiter="\t", quoting=csv.QUOTE_NONE)
        head = next(reader)
        places = [head.index(column) for column in columns]
        for row in reader:
            yield [row[place] for place in places]


def cleaned(comment: str) -> str:
    """The text of a comment. The source writes a word for each line break and each tab."""
    return comment.replace("NEWLINE_TOKEN", "\n").replace("TAB_TOKEN", "\t").strip()


@cache
def comments(folder: Path = DATA) -> dict[int, Comment]:
    """Every comment by its revision id, in the order of the ids."""
    found = {
        int(float(unit)): Comment(sample, cleaned(text))
        for unit, text, sample in rows(COMMENTS, ("rev_id", "comment", "sample"), folder)
    }
    marked = set()  # who marked an attack in which comment
    for unit, coder, attack in rows(ATTACK, ("rev_id", "worker_id", "attack"), folder):
        if float(attack) == 1:
            found[int(unit)].attack += 1
            marked.add((unit, coder))
    for unit, coder, score in rows(AGGRESSION, ("rev_id", "worker_id", "aggression_score"), folder):
        point = int(float(score))
        found[int(unit)].points[point] += 1
        found[int(unit)].attack_not_aggressive += point >= 0 and (unit, coder) in marked
    return dict(sorted(found.items()))


# The samples ------------------------------------------------------------------------------------


@cache
def draw(folder: Path = DATA) -> Draw:
    """The samples, drawn one after the other with one seed.

    The comments of the archive get our own numbers, from 1 on in the order of the draw. So a
    number says nothing about a comment, not even when it was written. Repeated and empty comments
    stay in, as in the source. The comments for the test are others, with other texts.
    """
    every, lot = comments(folder), random.Random(SEED)
    archive = lot.sample(list(every), ARCHIVE)
    sample = lot.sample(range(1, ARCHIVE + 1), SAMPLE)
    inside = {every[unit].text for unit in archive} | {""}
    others = [unit for unit in every.keys() - set(archive) if every[unit].text not in inside]
    return Draw(archive, sample, lot.sample(sorted(others), TEST))


def texts(folder: Path = DATA) -> dict[str, str]:
    """The texts that the models code, by our numbers. An empty comment cannot be coded, so it is
    not among them."""
    every = comments(folder)
    numbered = {str(n): every[unit].text for n, unit in enumerate(draw(folder).archive, 1)}
    return {number: text for number, text in numbered.items() if text}


def texts_for_a_test(folder: Path = DATA) -> dict[str, str]:
    """The texts that test the set-up. They have no part in any figure."""
    every = comments(folder)
    return {f"test {n}": every[unit].text for n, unit in enumerate(draw(folder).test, 1)}


# The files in the repository --------------------------------------------------------------------


def as_csv(head: Sequence[str], body: Iterable[Sequence[object]]) -> str:
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows([head, *body])
    return text.getvalue()


def fingerprint(units: Sequence[int]) -> str:
    """One hash over a whole list of revision ids. It shows whether two people drew the same
    comments, and it does not say which."""
    return f"sha256:{hashlib.sha256(' '.join(map(str, units)).encode()).hexdigest()}"


def tables(folder: Path = DATA) -> dict[Path, str]:
    """The files of the repository that follow from the source: counts, codes and our numbers."""
    every, drawn = comments(folder), draw(folder)
    votes = Counter((each.sample, each.coders, each.attack) for each in every.values())
    points = Counter(
        (each.sample, *(each.points[point] for point in SEVEN)) for each in every.values()
    )
    archive = [every[unit] for unit in drawn.archive]
    samples = {
        "seed": SEED,
        "fingerprint_of_the_6000": fingerprint(drawn.archive),
        "sample_of_300": drawn.sample,
        "fingerprint_of_the_test_of_20": fingerprint(drawn.test),
    }
    return {
        VOTES: as_csv(
            ["sample", "coders", "attack", "comments"],
            [(*row, times) for row, times in sorted(votes.items())],
        ),
        POINTS: as_csv(
            ["sample", *SEVEN.values(), "comments"],
            [(*row, times) for row, times in sorted(points.items())],
        ),
        HUMAN_CODES: as_csv(
            ["number", "coders", "attack", "attack_not_aggressive", *LEVELS],
            [
                (n, each.coders, each.attack, each.attack_not_aggressive, *each.levels)
                for n, each in enumerate(archive, 1)
            ],
        ),
        SAMPLES: json.dumps(samples, indent=1) + "\n",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch the data of the case study and check them.")
    parser.add_argument("--fetch", action="store_true", help="download the comments (136 MB)")
    parser.add_argument("--write", action="store_true", help="write the tables of counts again")
    given = parser.parse_args()
    if given.fetch:
        print(WARNING, flush=True)
        fetch()
    check_files()
    print(f"The {len(FILES)} files are in {DATA}, and each is the one the study used.")
    for path, text in tables().items():
        if given.write:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"{path.name}: written.")
        elif path.read_text(encoding="utf-8") == text:
            print(f"{path.name}: follows from these files.")
        else:
            raise SystemExit(f"{path.name} does not follow from these files.")


if __name__ == "__main__":
    main()
