"""Fetches the data of the case study from their source, checks every file and draws the samples.

Run it from the folder of the repository:

    uv run python examples/economic-news/load.py

It downloads eight files of https://github.com/vanatteveldt/ecosent (MIT License), all from one
fixed commit, into examples/economic-news/data/, a folder that git ignores. A file that is not the
one the study used is refused. Then it checks that human_codes.csv and samples.json, which are in
the repository, follow from these files.

The headlines stay in data/. No file of the repository holds one.
"""

import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path

import httpx

HERE = Path(__file__).parent
DATA = HERE / "data"
HUMAN_CODES = HERE / "human_codes.csv"
SAMPLES = HERE / "samples.json"

COMMIT = "9c4c6120af2ef4a08494c27a4d9e077b98402b51"
SOURCE = f"https://raw.githubusercontent.com/vanatteveldt/ecosent/{COMMIT}"
#: Each file with its SHA-256.
FILES = {
    # The tone the authors agreed on, for 284 headlines.
    "data/intermediate/gold.csv": (
        "c0bcba21d6caf9cac6b3d88fbb6b6f19fa62dfe4130026e33c83ba6a50a6aa92"
    ),
    # The codes of five crowd coders for 300 headlines, the 284 among them.
    "data/intermediate/crowdcodings.csv": (
        "4b69c8de2f25a5d02194b0d41436b5ce1232dca27abc4e6bde118fe9d7684920"
    ),
    # The codes of the student coders for the same headlines.
    "data/intermediate/manual_coding.csv": (
        "ee65c3bdf495f1d6f16b69a8de2ec7fdc8eadcf7f4094b15e57144a214f0ce1a"
    ),
    # The codes behind the paper's Table 2, with the student drawn for each headline.
    "data/intermediate/combined_predictions.csv": (
        "313b4b4219f7e48f02c6c0f90f3e48fecdb65556121aabcfa6ecfb57087e787f"
    ),
    # The 284 headlines and 6,038 more, each with one tone.
    "data/intermediate/sentences_ml.csv": (
        "70b77d07ff0296ff3b513561df92ac97745ab61d9f08ffa49a5b52c26a7fbdf2"
    ),
    # Every headline of the authors' content analysis, also those outside the study.
    "data/intermediate/metadata.csv": (
        "d09956f57abe0a095c7341318e7230606009c69d95813c68d6c74dd38365af35"
    ),
    # The students' reliability sample.
    "data/raw/icr_data.csv": "da1b4b1bf41aef23c6eb168c78f90bf82dde0316f4acc08956077b5a8bf56cba",
    "LICENSE": "95b215526821d910da388ecabb0840ee87fcfcd95804bea1cead9466496915d0",
}

#: The seed of both samples: the day the set-up was written.
SEED = 20261224

TONES = {"-1": "negative", "0": "neutral", "1": "positive"}
#: The reliability sample has five steps from bad to good. The authors joined the middle three.
#: Its codes 9 and 10 mean that a headline is not about the economy.
FIVE_STEPS = {"0": "negative", "1": "neutral", "2": "neutral", "3": "neutral", "4": "positive"}


def fetch(folder: Path = DATA, transport: httpx.BaseTransport | None = None) -> None:
    """Download each file that is not in ``folder`` yet. ``transport`` is for the tests.

    Raises:
        ValueError: a file is not the one that the study used. It is not saved.
    """
    with httpx.Client(transport=transport, timeout=60, follow_redirects=True) as client:
        for name, expected in FILES.items():
            path = folder / name
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
                continue
            answer = client.get(f"{SOURCE}/{name}")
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


def rows(name: str, folder: Path = DATA, delimiter: str = ",") -> list[dict[str, str]]:
    """The rows of one of the files."""
    with (folder / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter=delimiter))


def headlines(folder: Path = DATA) -> dict[str, str]:
    """The 6,322 headlines that the models code, by id: the 284 and the 6,038."""
    coded = rows("data/intermediate/sentences_ml.csv", folder)
    return {row["id"]: row["headline"] for row in sorted(coded, key=lambda row: int(row["id"]))}


def headlines_for_a_test(folder: Path = DATA) -> dict[str, str]:
    """The 20 headlines that test the set-up. They have no part in any figure."""
    texts = {row["id"]: row["headline"] for row in rows("data/intermediate/metadata.csv", folder)}
    return {unit: texts[unit] for unit in samples(folder)["test_of_20"]}


def samples(folder: Path = DATA) -> dict:
    """The two random samples: 300 of the 6,038 headlines, whose human codes the prevalence uses,
    and 20 for a test. The 20 come from the headlines that have no human code in these files, and
    none of them has the same text as one of the 6,322."""
    coded = headlines(folder)
    agreed = {row["id"] for row in rows("data/intermediate/gold.csv", folder)}
    crowd = {row["id"] for row in rows("data/intermediate/crowdcodings.csv", folder)}
    students = {row["ID"] for row in rows("data/raw/icr_data.csv", folder, delimiter=";")}
    has_a_code = coded.keys() | crowd | students
    texts = {text.strip() for text in coded.values()}
    others = [
        row["id"]
        for row in rows("data/intermediate/metadata.csv", folder)
        if row["id"] not in has_a_code and row["headline"].strip() not in texts
    ]
    archive = [unit for unit in coded if unit not in agreed]
    return {
        "seed": SEED,
        "sample_of_300": random.Random(SEED).sample(archive, 300),
        "test_of_20": random.Random(SEED).sample(sorted(others, key=int), 20),
    }


def human_codes(folder: Path = DATA) -> list[dict[str, str]]:
    """Every human code that a figure uses, with the name of its set:

    - ``agreed``: the tone the authors agreed on, for 284 headlines
    - ``crowd``: the codes of five crowd coders for these headlines
    - ``students``: the codes of the student coders for 280 of them
    - ``one_student``: the code of the one student whom the paper drew for each headline
    - ``three_students``: the vote of three students, for 107 headlines
    - ``reliability``: the students' reliability sample
    - ``archive``: one student's code for each of the other 6,038 headlines
    """
    agreed = {row["id"]: row["value"] for row in rows("data/intermediate/gold.csv", folder)}
    found = [("agreed", unit, "authors", TONES[value]) for unit, value in agreed.items()]
    for name, file in (("crowd", "crowdcodings"), ("students", "manual_coding")):
        for row in rows(f"data/intermediate/{file}.csv", folder):
            if row["id"] in agreed:
                found.append((name, row["id"], row["coder"], TONES[row["value"]]))
    paper = {"manual1": ("one_student", "drawn"), "manual3": ("three_students", "vote")}
    for row in rows("data/intermediate/combined_predictions.csv", folder):
        if row["variable"] in paper:
            name, coder = paper[row["variable"]]
            found.append((name, row["id"], coder, TONES[row["value"]]))
    found += reliability_sample(folder)
    found += [
        ("archive", row["id"], "student", TONES[row["value"]])
        for row in rows("data/intermediate/sentences_ml.csv", folder)
        if row["id"] not in agreed
    ]
    order = list(dict.fromkeys(name for name, *_ in found))
    found.sort(key=lambda code: (order.index(code[0]), int(code[1]), code[2].zfill(4)))
    return [dict(zip(("set", "id", "coder", "tone"), code, strict=True)) for code in found]


def reliability_sample(folder: Path = DATA) -> list[tuple[str, str, str, str]]:
    """The students' codes for the headlines that two or more of them coded. Television news
    (source 1) is left out, as in the authors' own script."""
    by_unit: dict[str, list[tuple[str, str, str, str]]] = {}
    for row in rows("data/raw/icr_data.csv", folder, delimiter=";"):
        if row["Source"] != "1" and row["Toon_Kop"] in FIVE_STEPS:
            code = ("reliability", row["ID"], row["Codeur"], FIVE_STEPS[row["Toon_Kop"]])
            by_unit.setdefault(row["ID"], []).append(code)
    return [code for codes in by_unit.values() if len(codes) >= 2 for code in codes]


def as_csv(codes: list[dict[str, str]]) -> str:
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(codes[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(codes)
    return text.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch the data of the case study and check them.")
    parser.add_argument(
        "--write", action="store_true", help="write human_codes.csv and samples.json again"
    )
    write = parser.parse_args().write
    fetch()
    print(f"The {len(FILES)} files are in {DATA}, and each is the one the study used.")
    made = {HUMAN_CODES: as_csv(human_codes()), SAMPLES: json.dumps(samples(), indent=1) + "\n"}
    for path, text in made.items():
        if write:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"{path.name}: written.")
        elif path.read_text(encoding="utf-8") == text:
            print(f"{path.name}: follows from these files.")
        else:
            raise SystemExit(f"{path.name} does not follow from these files.")


if __name__ == "__main__":
    main()
