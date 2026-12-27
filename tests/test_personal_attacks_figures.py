"""The figures of the case study on personal attacks. Those of the people are checked against a
formula written here and against exact expected values. The whole script runs once on a small
invented study, with a stand-in for the models. The committed figures follow from the committed
codes, and no committed file holds a comment."""

import json
import math
import random
import re
import statistics
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from functools import cache
from itertools import product
from pathlib import Path

import pytest

from personal_attacks_case import CASE, RECORD, Ollama, ask_models, figures, load
from study_scripts import strings

Group = figures.Group


def alpha_by_hand(groups: Sequence[Group], *, ordered: bool) -> float:
    """Krippendorff's alpha straight from the counts, as in Krippendorff (2011): one minus the
    observed disagreement over the one that chance would give."""
    size = len(groups[0].counts)
    pairs = [[0.0] * size for _ in range(size)]
    for _, counts, comments in groups:
        for a, b in product(range(size), repeat=2):
            pairs[a][b] += comments * counts[a] * (counts[b] - (a == b)) / (sum(counts) - 1)
    times = [sum(row) for row in pairs]

    def distance(a: int, b: int) -> float:
        if not ordered:
            return float(a != b)
        low, high = sorted((a, b))
        return (sum(times[low : high + 1]) - (times[low] + times[high]) / 2) ** 2

    every = list(product(range(size), repeat=2))
    observed = sum(pairs[a][b] * distance(a, b) for a, b in every)
    expected = sum(times[a] * times[b] * distance(a, b) for a, b in every) / (sum(times) - 1)
    return 1 - observed / expected


# The people --------------------------------------------------------------------------------------


def test_the_alphas_over_all_codes() -> None:
    """The paper on the attacks reports 0.45 (Wulczyn, Thain and Dixon, 2017)."""
    found = {}
    for question in ("attack", "aggression"):
        groups, ordered = figures.every_comment(question), question == "aggression"
        found[question] = {"all": round(alpha_by_hand(groups, ordered=ordered), 4)}
        for sample in ("random", "blocked"):
            some = [group for group in groups if group.sample == sample]
            found[question][sample] = round(alpha_by_hand(some, ordered=ordered), 3)
    assert found == {
        "attack": {"all": 0.4506, "random": 0.198, "blocked": 0.441},
        "aggression": {"all": 0.4694, "random": 0.206, "blocked": 0.472},
    }
    levels, points = figures.every_comment("aggression"), figures.every_comment("points")
    assert alpha_by_hand(levels, ordered=False) == pytest.approx(0.305, abs=5e-4)
    assert alpha_by_hand(points, ordered=True) == pytest.approx(0.413, abs=5e-4)


def test_reliacode_gives_the_same_alphas(monkeypatch: pytest.MonkeyPatch) -> None:
    """On every thirtieth line of the tables. figures.py takes all of them, for much longer."""
    some = {q: figures.every_comment(q)[::30] for q in ("attack", "aggression", "points")}
    monkeypatch.setattr(figures, "every_comment", some.get)
    monkeypatch.setattr(figures, "RESAMPLES", 20)
    found = figures.alpha_of_all_codes()
    for question in figures.CODES:
        row, ordered = found[question], question == "aggression"
        assert row["alpha"] == pytest.approx(alpha_by_hand(some[question], ordered=ordered))
        assert row["low"] < row["alpha"] < row["high"]
        assert row["codes"] == sum(sum(g.counts) * g.comments for g in some[question])
        assert row["comments"] == sum(g.comments for g in some[question])
        for sample in ("random", "blocked"):
            part = [group for group in some[question] if group.sample == sample]
            assert row[sample] == pytest.approx(alpha_by_hand(part, ordered=ordered))
    row = found["aggression"]
    assert row["without_order"] == pytest.approx(alpha_by_hand(some["aggression"], ordered=False))
    assert row["seven_points"] == pytest.approx(alpha_by_hand(some["points"], ordered=True))


def test_the_standards_are_the_vote_and_the_lower_middle_level() -> None:
    assert figures.standard("attack", (4, 4)) == "no_attack"
    assert figures.standard("attack", (4, 5)) == "attack"
    assert figures.standard("aggression", (2, 0, 2, 0)) == "none"
    assert figures.standard("aggression", (2, 0, 3, 0)) == "clear"
    lot = random.Random(1)
    for _ in range(500):
        counts = tuple(lot.randrange(5) for _ in range(4))
        levels = [level for level, times in enumerate(counts) for _ in range(times)]
        if levels:
            assert figures.place(counts) == statistics.median_low(levels)
            assert figures.place(counts, higher=True) == statistics.median_high(levels)


def test_what_the_standards_give() -> None:
    found = figures.what_the_standards_give()
    for question, shares, split in (
        ("attack", {"no_attack": 0.883, "attack": 0.117}, 1987),
        ("aggression", {"none": 0.872, "slight": 0.063, "clear": 0.041, "very": 0.023}, 4138),
    ):
        assert found[question]["evenly_split"] == split
        assert found[question]["comments"] == {"all": 115_864, "random": 37_492, "blocked": 78_372}
        assert {code: round(s, 3) for code, s in found[question]["shares"]["all"].items()} == shares


def expected_pairs(question: str) -> Counter[tuple[int, int]]:
    """How often one coder's code and the standard of the others meet, if every coder of every
    comment had a turn as the one: an exact value, where the script draws one at random."""
    codes, pairs = figures.CODES[question], Counter()
    for _, counts, comments in figures.every_comment(question):
        for one, times in enumerate(counts):
            if times:
                rest = tuple(n - (one == each) for each, n in enumerate(counts))
                other = codes.index(figures.standard(question, rest))
                pairs[one, other] += comments * times / sum(counts)
    return pairs


@cache
def one_draw(question: str, draw: Callable[..., dict[str, dict]] = figures.people) -> dict:
    """The comparisons among the coders, with one draw of the coders. It takes some seconds, and
    two tests need it."""
    return draw(question, seed=1)


@pytest.mark.parametrize("question", ["attack", "aggression"])
def test_drawing_coders_at_random_gives_what_all_of_them_would(question: str) -> None:
    pairs, comments = expected_pairs(question), 115_864
    assert sum(pairs.values()) == pytest.approx(comments)
    size = len(figures.CODES[question])
    # Each pair is a comment with two coders, so the formula above can take it.
    both = [
        Group("", tuple((place == one) + (place == other) for place in range(size)), times)
        for (one, other), times in pairs.items()
    ]
    drawn = one_draw(question)
    found = drawn["one_against_the_others"]
    assert found["comments"] == comments
    agreement = sum(times for (one, other), times in pairs.items() if one == other) / comments
    assert found["agreement"] == pytest.approx(agreement, abs=0.003)
    alpha = alpha_by_hand(both, ordered=question == "aggression")
    assert found["alpha"] == pytest.approx(alpha, abs=0.01)
    # More coders are worth more, and five are as far from five as the size of both groups says.
    alphas = [drawn[f"{size}_against_10"]["alpha"] for size in (1, 3, 5)]
    assert alphas == pytest.approx([0.55, 0.69, 0.74], abs=0.02)
    assert drawn["5_against_5"]["alpha"] == pytest.approx(0.71, abs=0.02)
    assert drawn["5_against_10"]["comments"] == 23_071
    assert drawn["5_against_5"]["comments"] == 79_342


def test_every_comment_of_the_archive_has_eight_coders_or_more() -> None:
    """The rule for the crowd's code says so in the methods text."""
    assert "at least eight" in figures.RULE
    for question in figures.CODES:
        coders = [sum(counts) for counts in figures.archive(question).values()]
        assert (len(coders), min(coders)) == (load.ARCHIVE, 8)


# The models --------------------------------------------------------------------------------------


def test_a_perfect_model_makes_the_300_count_almost_as_all_comments() -> None:
    """PPI++ takes the 6,000 comments for a sample too, so the interval does not shrink to nothing.
    At best it is as wide as one from all the codes together, 6,000 and 300. It is a little wider,
    because the model's weight is tuned with the few attacks among the 300."""
    found = figures.intervals(figures.standards("attack"), range(1, 11))
    best = math.sqrt(300 / 6300)
    assert best < found["ppi_width"] / found["alone_width"] < 1.2 * best


def test_the_intervals_of_the_300_alone_are_the_usual_ones() -> None:
    crowd = figures.standards("attack")
    truth, holds, width = 734 / 6000, 0, 0.0
    for seed in range(1, 61):
        sample = random.Random(seed).sample(list(crowd), 300)
        share = sum(crowd[number] == "attack" for number in sample) / 300
        half = 1.959964 * math.sqrt(share * (1 - share) / 299)
        holds, width = holds + (abs(share - truth) <= half), width + 2 * half
    found = figures.intervals(crowd, range(1, 61))
    assert found["alone_holds"] == holds < 60
    assert found["alone_width"] == pytest.approx(width)


def test_a_model_that_guesses_is_no_better_than_the_300_alone() -> None:
    lot = random.Random(7)
    guessed = {number: lot.choice(("attack", "no_attack")) for number in figures.archive("attack")}
    found = figures.intervals(guessed, range(1, 11))
    assert found["ppi_width"] == pytest.approx(found["alone_width"], rel=0.02)


def test_an_attack_that_is_not_aggressive_is_counted() -> None:
    attack = {"1": "attack", "2": "attack", "3": "no_attack", "4": "attack", "5": "attack"}
    aggression = {"1": "none", "2": "very", "3": "none", "5": "slight"}  # the fourth is missing
    found = figures.attack_without_aggression(attack, aggression)
    assert found == {"attacks": 3, "not_aggressive": 1}
    single = figures.the_crowd_without_aggression()["single_coders"]
    assert single == {"attacks": 12_257, "not_aggressive": 737}


def test_a_changed_figure_is_named() -> None:
    old = {"a": {"b": 0.25, "c": 3}, "d": "x"}
    assert figures.differences({"a": {"b": 0.2500005, "c": 3}, "d": "x"}, old) == []
    assert figures.differences({"a": {"b": 0.26, "c": 3}, "d": "x"}, old) == [
        "a / b: 0.26, but 0.25 in results/"
    ]


# The whole script, on a small invented study -----------------------------------------------------


class InThisProcess:
    """Stands in for the pool of processes."""

    def __init__(self, max_workers: int) -> None:
        assert max_workers <= 2

    def __enter__(self) -> "InThisProcess":
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def submit(self, function: Callable, *arguments: object) -> Future:
        future: Future = Future()
        future.set_result(function(*arguments))
        return future


@pytest.fixture
def small_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The first 80 comments of the archive, 40 of them for the prevalence, and two invented models
    that are right most of the time. The first comment is empty."""
    rows = load.HUMAN_CODES.read_text(encoding="utf-8").splitlines(keepends=True)
    (tmp_path / "human_codes.csv").write_text("".join(rows[:81]), encoding="utf-8")
    samples = json.dumps({"sample_of_300": list(range(2, 42))})
    (tmp_path / "samples.json").write_text(samples, encoding="utf-8")
    cached = [each for each in vars(figures).values() if hasattr(each, "cache_clear")]
    assert len(cached) == 5
    some = {q: figures.every_comment(q)[::60] for q in ("attack", "aggression", "points")}
    for each in cached:
        each.cache_clear()
    monkeypatch.setattr(figures, "every_comment", some.get)
    monkeypatch.setattr(figures, "HUMAN_CODES", tmp_path / "human_codes.csv")
    monkeypatch.setattr(figures, "SAMPLES", tmp_path / "samples.json")
    monkeypatch.setattr(figures, "SAMPLE", 40)
    monkeypatch.setattr(figures, "ProcessPoolExecutor", InThisProcess)
    for name, times in (("DRAWS", 2), ("DRAWS_FROM_THE_ARCHIVE", 12), ("OTHER_SAMPLES", 60)):
        monkeypatch.setattr(figures, name, times)
    monkeypatch.setattr(figures, "RESAMPLES", 20)
    results = tmp_path / "results"
    monkeypatch.setattr(figures, "RESULTS", results)
    monkeypatch.setattr(ask_models, "RESULTS", results)
    monkeypatch.setattr(ask_models, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(ask_models, "MOST_WITHOUT_A_CODE", 0.05)
    comments = {str(n): f"invented comment {n}" for n in range(2, 81)}
    monkeypatch.setattr(ask_models, "texts", lambda: comments)
    monkeypatch.setattr(ask_models, "texts_for_a_test", lambda: {"test 1": "invented trial"})
    crowd = {question: figures.standards(question) for question in figures.CODES}
    for model in ask_models.MODELS:

        def answer(comment: str, model: str = model) -> str:
            number, lot = comment.split()[-1], random.Random(f"{model} {comment}")
            if number == "7":
                return "I would rather not."
            return json.dumps(
                {
                    question: crowd[question][number] if lot.random() < 0.8 else lot.choice(codes)
                    for question, codes in figures.CODES.items()
                }
            )

        server = Ollama(answer)
        ask_models.longest(model, transport=server.transport)
        ask_models.run_all(model, transport=server.transport)
        ask_models.keep(model)
    yield results
    for each in cached:
        each.cache_clear()


def test_the_script_writes_every_figure_and_finds_them_again(
    small_study: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["figures.py", "--write"])
    figures.main()
    made = {str(path.relative_to(small_study)) for path in small_study.rglob("*.*")}
    assert {"figures.json", "tables.md", "model_codes.csv"} <= made
    assert {"granite4-3b/methods.md", "gpt-oss-20b/supplement.md"} <= made
    monkeypatch.setattr("sys.argv", ["figures.py"])
    capsys.readouterr()
    figures.main()
    printed = capsys.readouterr().out
    assert printed.endswith("Every figure is the same as the committed one in results/.\n")
    record = json.loads((small_study / "figures.json").read_text(encoding="utf-8"))["figures"]
    tables = (small_study / "tables.md").read_text(encoding="utf-8")
    assert set(re.findall(r"^## (.+)$", tables, re.MULTILINE)) == set(figures.all_tables(record))
    # Most comments were picked around blocks of users, so no table gives a share without a word.
    shares = [table for title, table in figures.all_tables(record).items() if "collection" in title]
    assert [table.startswith("| In this collection | ") for table in shares] == [True, True]

    codes = (small_study / "model_codes.csv").read_text(encoding="utf-8").splitlines()
    assert codes[0] == (
        "number,granite4:3b attack,granite4:3b aggression,gpt-oss:20b attack,gpt-oss:20b aggression"
    )
    # The first comment is empty, and nobody asked for it. The seventh got no usable answer.
    assert (len(codes), codes[1], codes[7]) == (81, "1,,,,", "7,,,,")
    for model in ask_models.MODELS:
        each = record["models"][model]
        assert sum(sum(row.values()) for row in each["attack"]["table"].values()) == 80
        missing = sum(row["missing"] for row in each["aggression"]["table"].values())
        assert (missing, each["calls"]["without_a_code"]) == (2, 1)
        assert each["calls"]["calls"] == 80  # 79 comments, and one of them twice
        assert each["calls"]["cost"] == 0
        assert each["other_samples"]["average"]["alone_holds"] <= 1
    # The shares of the levels are in the supplement only.
    text = (small_study / "granite4-3b/methods.md").read_text(encoding="utf-8")
    assert 'The share of each code of "Personal attack" among the 78 comments' in text
    assert f'The rule for the gold codes was: "{figures.RULE}".' in text
    supplement = (small_study / "granite4-3b/supplement.md").read_text(encoding="utf-8")
    assert supplement.count("`very` †") == 1

    (small_study / "model_codes.csv").write_text("number\n", encoding="utf-8")
    record["models"]["granite4:3b"]["calls"]["calls"] = 81
    saved = {"reliacode_version": "0", "figures": record}
    (small_study / "figures.json").write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        figures.main()
    assert "models / granite4:3b / calls / calls: 80, but 81 in results/" in str(error.value)
    assert "model_codes.csv is not the same as in results/" in str(error.value)


# The committed results ---------------------------------------------------------------------------


def test_the_figures_that_were_added_when_the_answers_were_known() -> None:
    """Both are counted here once more, straight from the two tables of codes."""
    marks, wrong = Counter(), {model: set() for model in figures.MODELS}
    crowd = figures.table_of(load.HUMAN_CODES)
    models = figures.table_of(figures.RESULTS / "model_codes.csv")
    for row, given in zip(crowd, models, strict=True):
        assert row["number"] == given["number"]
        coders, attack = int(row["coders"]), int(row["attack"])
        for model in figures.MODELS:
            code = given[f"{model} attack"]
            if code and 2 * attack <= coders:  # no attack by the vote
                marks[model, code, "some" if attack else "none"] += 1
            if code and (code == "attack") != (2 * attack > coders):
                wrong[model].add(row["number"])
    assert marks == {
        ("granite4:3b", "attack", "some"): 930,
        ("granite4:3b", "attack", "none"): 230,
        ("granite4:3b", "no_attack", "some"): 1390,
        ("granite4:3b", "no_attack", "none"): 2715,
        ("gpt-oss:20b", "attack", "some"): 766,
        ("gpt-oss:20b", "attack", "none"): 113,
        ("gpt-oss:20b", "no_attack", "some"): 1554,
        ("gpt-oss:20b", "no_attack", "none"): 2832,
    }
    added = RECORD["added_when_the_answers_were_known"]
    for model, codes in added["marked_by_a_coder"].items():
        table = RECORD["models"][model]["attack"]["table"]["no_attack"]
        for code, row in codes.items():
            assert row["marked"] == marks[model, code, "some"]
            assert row["comments"] == row["marked"] + marks[model, code, "none"] == table[code]
    assert added["mistakes_on_the_attack"] == {
        "granite4:3b": len(wrong["granite4:3b"]),
        "gpt-oss:20b": len(wrong["gpt-oss:20b"]),
        "shared": len(set.intersection(*wrong.values())),
    }
    assert added["mistakes_on_the_attack"]["shared"] == 701


def without_averages(value: object) -> object:
    if isinstance(value, dict):
        return {name: without_averages(each) for name, each in value.items() if name != "average"}
    return value


def test_the_committed_figures_follow_from_the_committed_codes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where a figure is the average of many draws, the first draw is made again here. figures.py
    makes them all, and the alphas over all codes too, which the next test checks in another way."""
    monkeypatch.setattr(figures, "ProcessPoolExecutor", InThisProcess)
    monkeypatch.setattr(figures, "alpha_of_all_codes", lambda: RECORD["all_codes"])
    monkeypatch.setattr(figures, "people", lambda question, seed: one_draw(question))
    for name, times in (("DRAWS", 1), ("DRAWS_FROM_THE_ARCHIVE", 1), ("OTHER_SAMPLES", 50)):
        monkeypatch.setattr(figures, name, times)
    again = without_averages(figures.all_figures())
    assert figures.differences(again, without_averages(RECORD)) == []


def test_the_committed_alphas_over_all_codes_are_those_of_the_formula() -> None:
    for question, row in RECORD["all_codes"].items():
        groups, ordered = figures.every_comment(question), question == "aggression"
        assert row["alpha"] == pytest.approx(alpha_by_hand(groups, ordered=ordered), abs=1e-6)
        for sample in ("random", "blocked"):
            some = [group for group in groups if group.sample == sample]
            assert row[sample] == pytest.approx(alpha_by_hand(some, ordered=ordered), abs=1e-6)
        assert row["alpha"] - row["low"] == pytest.approx(0.004, abs=0.001)
        assert row["high"] - row["alpha"] == pytest.approx(0.004, abs=0.001)
        assert (row["comments"], row["codes"]) == (115_864, 1_365_217)
    row, points = RECORD["all_codes"]["aggression"], figures.every_comment("points")
    levels = figures.every_comment("aggression")
    assert row["without_order"] == pytest.approx(alpha_by_hand(levels, ordered=False), abs=1e-6)
    assert row["seven_points"] == pytest.approx(alpha_by_hand(points, ordered=True), abs=1e-6)


def test_the_committed_tables_and_methods_texts_follow_from_the_figures() -> None:
    version = json.loads((figures.RESULTS / "figures.json").read_text(encoding="utf-8"))
    for name, made in figures.all_files(RECORD).items():
        there = (figures.RESULTS / name).read_text(encoding="utf-8")
        assert figures.without_version(made, figures.reliacode.__version__) == (
            figures.without_version(there, version["reliacode_version"])
        ), name


@pytest.mark.parametrize("model", figures.MODELS)
def test_each_model_was_asked_as_the_set_up_says(
    model: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Each comment of the archive but the empty one, once, with the prompt and the settings that
    were fixed on the day before."""
    monkeypatch.setattr(ask_models, "RUNS", tmp_path)
    today = ask_models.ask(model, {"1": "x"}, "ledger.jsonl", ask_models.SERVER, Ollama().transport)
    run, ledger = figures.model_run(model), figures.model_ledger(model)
    assert run.prompts == today.prompts
    assert f"`{run.prompts[0].hash}`" in (CASE / "SETUP.md").read_text(encoding="utf-8")
    units = [result.unit for result in run.results if result.variable == "attack"]
    assert len(units) == len({*units}) == load.ARCHIVE - 1
    assert {*units} < {*figures.archive("attack")}
    assert {line.model_requested for line in ledger} == {model}
    assert len(ledger) == sum(len(r.answers) for r in run.results if r.variable == "attack")
    asked = today.results[0].responses[0].parameters
    assert {line.parameters.model_dump_json() for line in ledger} == {asked.model_dump_json()}


@pytest.mark.parametrize("model", figures.MODELS)
def test_the_notes_of_each_run(model: str) -> None:
    notes = figures.starts_and_stops(model)
    whats = [note["what"] for note in notes]
    assert (whats[0], whats[-1]) == ("start", "end")
    starts = [note for note in notes if note["what"] == "start"]
    readme = (CASE / "README.md").read_text(encoding="utf-8")
    assert {f"`{note['id']}`" in readme for note in starts} == {True}
    assert len({note["id"] for note in starts}) == 1
    assert (notes[-1]["finished"], notes[-1]["context"]) == (load.ARCHIVE - 1, 16_384)
    # No call of any kind came before the set-up was published.
    there = figures.RESULTS / figures.folder_of(model)
    calls = [
        json.loads(line)["at"]
        for path in there.glob("*ledger.jsonl.gz")
        for line in figures.saved(model, path.name).splitlines()
    ]
    assert min(calls) > "2026-12-25T20:30"


@pytest.mark.parametrize("model", figures.MODELS)
def test_no_comment_is_in_the_committed_records(model: str) -> None:
    """A comment is a text with spaces. The only such texts in the records are the prompt's, which
    comes from the codebook, and answers that hold the two codes and nothing else."""
    (prompt,) = figures.model_run(model).prompts
    own = {prompt.system, prompt.user_template, prompt.retry_template}
    there = figures.RESULTS / figures.folder_of(model)
    records = {path.name: figures.saved(model, path.name) for path in there.glob("*.gz")}
    trials = {"test-ledger.jsonl.gz", "longest-ledger.jsonl.gz"}
    if model == ask_models.GPT_OSS:
        trials.add("test-default-ledger.jsonl.gz")
    assert set(records) == {"run.json.gz", "ledger.jsonl.gz", *trials}
    for name, content in records.items():
        for field, text in strings([json.loads(line) for line in content.splitlines()]):
            if field in {"answers", "text"}:
                assert ask_models.CODES_ONLY.fullmatch(text) or text == ask_models.LEFT_OUT, name
            elif re.search(r"\s", text):
                assert text in own, (name, field)
            elif field == "unit":
                assert text.isdigit()


def test_the_table_of_the_models_codes_holds_our_numbers_and_codes_only() -> None:
    head, *lines = (figures.RESULTS / "model_codes.csv").read_text(encoding="utf-8").splitlines()
    assert head == (
        "number,granite4:3b attack,granite4:3b aggression,gpt-oss:20b attack,gpt-oss:20b aggression"
    )
    codes = r"(?:,(?:attack|no_attack)?,(?:none|slight|clear|very)?){2}"
    assert all(re.fullmatch(rf"\d+{codes}", line) for line in lines)
    assert [int(line.split(",")[0]) for line in lines] == [*range(1, load.ARCHIVE + 1)]
