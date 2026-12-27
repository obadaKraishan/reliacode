"""Recomputes every figure of the case study from the codes and the counts in this folder.

Run it from the folder of the repository:

    uv run python examples/personal-attacks/figures.py

It takes less than a minute on a new computer and a few minutes on an old one. It asks no model,
needs no comment and reads nothing from the internet. It prints the tables of the case study and
compares every figure with the committed ones in results/.

After new answers from the models (see ask_models.py), `--write` saves the figures, the tables and
the methods texts again.
"""

import argparse
import csv
import gzip
import io
import json
import os
import random
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import accumulate, chain, count, islice, product
from pathlib import Path
from statistics import mean, median_low
from typing import NamedTuple

import reliacode
from ask_models import CODEBOOK, GRANITE, MODELS, PRICES, RESULTS, folder_of, seconds
from load import HUMAN_CODES, LEVELS, POINTS, SAMPLE, SAMPLES, SEED, SEVEN, VOTES

BOOK = reliacode.load_codebook(CODEBOOK)
#: The codes of the two questions, each from the mildest one on.
CODES: dict[str, tuple[str, ...]] = {"attack": ("no_attack", "attack"), "aggression": LEVELS}
#: The name of the human standards in the methods text. The model's codes are called "model".
CROWD = "the crowd"
#: How a comment gets its code from the crowd, in the words of the methods text.
RULE = (
    "the middle code of all coders of a comment (at least eight), and the milder one when two are "
    "in the middle"
)

#: How often single coders are drawn: from all comments, and from the 6,000 of the archive.
DRAWS, DRAWS_FROM_THE_ARCHIVE = 5, 50
#: The resamples for the intervals over all codes, and how many other samples of 300 are drawn.
RESAMPLES, OTHER_SAMPLES = 1000, 1000

Counts = tuple[int, ...]
"""How many coders gave one comment each code, in the order of ``CODES``."""


def scale(codes: Iterable[str], kind: str) -> reliacode.Codebook:
    """A codebook with other codes for the aggression, or without their order. It is only for
    computing: no model saw it."""
    categories = [
        {"code": code, "definition": code} | ({"level": n} if kind == "ordinal" else {})
        for n, code in enumerate(codes)
    ]
    aggression = {"name": "aggression", "definition": "x", "type": kind, "categories": categories}
    return reliacode.Codebook.model_validate({"name": "scale", "variables": [aggression]})


WITHOUT_ORDER = scale(LEVELS, "nominal")
SEVEN_POINTS = scale(SEVEN.values(), "ordinal")


# The human codes ---------------------------------------------------------------------------------


class Group(NamedTuple):
    """Comments whose coders gave the same codes."""

    sample: str  # how the authors came to them: "random", or "blocked" for around a block
    counts: Counts
    comments: int


def table_of(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@cache
def every_comment(question: str) -> list[Group]:
    """All 115,864 comments. ``question`` can also be "points", for the seven points."""
    groups = []
    for row in table_of(VOTES if question == "attack" else POINTS):
        if question == "attack":
            attack = int(row["attack"])
            counts = (int(row["coders"]) - attack, attack)
        else:
            counts = tuple(int(row[point]) for point in SEVEN.values())
            if question == "aggression":  # the friendly points and the neutral one are one level
                counts = (sum(counts[:4]), *counts[4:])
        groups.append(Group(row["sample"], counts, int(row["comments"])))
    return groups


@cache
def archive(question: str) -> dict[str, Counts]:
    """The 6,000 comments that the models coded, by our number."""
    counts = {}
    for row in table_of(HUMAN_CODES):
        coders, attack = int(row["coders"]), int(row["attack"])
        levels = tuple(int(row[level]) for level in LEVELS)
        counts[row["number"]] = (coders - attack, attack) if question == "attack" else levels
    return counts


def place(counts: Counts, *, higher: bool = False) -> int:
    """The place of the code in the middle: the lower one when two are in the middle, or, with
    ``higher``, the other one."""
    middle = (sum(counts) - (not higher)) // 2
    return bisect_right(list(accumulate(counts)), middle)


def standard(question: str, counts: Counts) -> str:
    """The standard of a group of coders: the code in the middle, and the milder one when two are
    in the middle. For the attack this is the vote, since more than half must have marked one."""
    return CODES[question][place(counts)]


def standards(question: str) -> dict[str, str]:
    """The standard for each comment of the archive."""
    return {number: standard(question, counts) for number, counts in archive(question).items()}


# How far people agree ----------------------------------------------------------------------------


def as_rows(coder: str, question: str, codes: Mapping[str, str]) -> Iterator[dict[str, str]]:
    for unit, code in codes.items():
        yield {"unit": unit, "coder": coder, "variable": question, "value": code}


def single_codes(question: str, names: Sequence[str]) -> Iterator[dict[str, str]]:
    """Each single code of the 115,864 comments.

    The tables do not say who gave a code, and alpha does not ask. So a comment's first code goes
    to a coder "random 1" or "blocked 1", the next one to "random 2" or "blocked 2", and so on.
    """
    variable = "attack" if question == "attack" else "aggression"
    units = count(1)
    for sample, counts, comments in every_comment(question):
        codes = [name for name, times in zip(names, counts, strict=True) for _ in range(times)]
        coders = [f"{sample} {n}" for n in range(1, len(codes) + 1)]
        for unit in islice(units, comments):
            for coder, code in zip(coders, codes, strict=True):
                yield {"unit": str(unit), "coder": coder, "variable": variable, "value": code}


def alpha_of_all_codes() -> dict[str, dict]:
    """Alpha over all codes of each question, one after the other, since each needs much memory."""
    found = {}
    for question, names in CODES.items():
        codes = reliacode.read_codes(BOOK, single_codes(question, names))
        coders = {value.coder for value in codes.values}
        whole = reliacode.variable_reliability(
            BOOK, codes, question, resamples=RESAMPLES, seed=SEED
        ).alpha
        found[question] = {
            "comments": whole.units,
            "codes": len(codes.values),
            "alpha": whole.value,
            "low": whole.interval.low,
            "high": whole.interval.high,
        }
        for sample in ("random", "blocked"):
            some = sorted(coder for coder in coders if coder.startswith(sample))
            found[question][sample] = alpha(BOOK, codes, question, some)
        if question == "aggression":
            found[question]["without_order"] = alpha(WITHOUT_ORDER, codes, question)
        del codes
    points = reliacode.read_codes(SEVEN_POINTS, single_codes("points", list(SEVEN.values())))
    found["aggression"]["seven_points"] = alpha(SEVEN_POINTS, points, "aggression")
    return found


def alpha(
    book: reliacode.Codebook,
    codes: reliacode.Codes,
    question: str,
    coders: Sequence[str] | None = None,
) -> float | None:
    """Alpha without an interval."""
    result = reliacode.variable_reliability(book, codes, question, coders=coders, resamples=0)
    return result.alpha.value


def compared(
    question: str, coders: Mapping[str, Mapping[str, str]], others: Mapping[str, str]
) -> dict[str, dict[str, float]]:
    """Percent agreement (as a share) and alpha of each coder's codes against the ``others``."""
    rows = chain.from_iterable(as_rows(name, question, codes) for name, codes in coders.items())
    codes = reliacode.read_codes(BOOK, chain(rows, as_rows("others", question, others)))
    found = {}
    for name in coders:
        both = [name, "others"]
        result = reliacode.variable_reliability(BOOK, codes, question, coders=both, resamples=0)
        found[name] = {
            "comments": result.alpha.units,
            "agreement": result.alpha.percent_agreement / 100,
            "alpha": result.alpha.value,
        }
        if question == "aggression":
            found[name]["alpha_without_order"] = alpha(WITHOUT_ORDER, codes, question, both)
    return found


def one_against_the_others(question: str, comments: Sequence[Counts], seed: int) -> dict:
    """One coder of each comment, drawn at random, against the standard of all its others."""
    lot, one, others = random.Random(seed), {}, {}
    for n, counts in enumerate(comments):
        (drawn,) = lot.sample(range(len(counts)), 1, counts=counts)
        rest = tuple(times - (each == drawn) for each, times in enumerate(counts))
        one[str(n)], others[str(n)] = CODES[question][drawn], standard(question, rest)
    return compared(question, {"one": one}, others)["one"]


def groups_against_others(
    question: str, comments: Sequence[Counts], sizes: Sequence[int], others: int, seed: int
) -> dict[str, dict]:
    """The standards of small groups of coders against that of ``others`` more, all drawn at
    random. A smaller group is a part of the next one."""
    lot, codes, large = random.Random(seed), CODES[question], {}
    small: dict[str, dict[str, str]] = {f"{size}_against_{others}": {} for size in sizes}
    for n, counts in enumerate(comments):
        drawn = lot.sample(range(len(counts)), max(sizes) + others, counts=counts)
        for size, group in zip(sizes, small.values(), strict=True):
            group[str(n)] = codes[median_low(drawn[:size])]
        large[str(n)] = codes[median_low(drawn[max(sizes) :])]
    return compared(question, small, large)


def with_coders(question: str, least: int) -> list[Counts]:
    """The counts of every comment that has so many coders, one by one."""
    return [
        counts
        for _, counts, comments in every_comment(question)
        if sum(counts) >= least
        for _ in range(comments)
    ]


def people(question: str, seed: int) -> dict[str, dict]:
    """The comparisons among the coders of all comments, with one draw of the coders."""
    return {
        "one_against_the_others": one_against_the_others(question, with_coders(question, 1), seed),
        **groups_against_others(question, with_coders(question, 15), (1, 3, 5), 10, seed),
        **groups_against_others(question, with_coders(question, 10), (5,), 5, seed),
    }


def one_coder_of_the_archive(question: str, seeds: Sequence[int]) -> list[dict[str, float]]:
    """One coder against the others on the 6,000, for each seed."""
    comments = list(archive(question).values())
    return [one_against_the_others(question, comments, seed) for seed in seeds]


def averages(draws: Sequence[dict[str, float]]) -> dict[str, dict]:
    """The average of several draws. The first one stands beside it, for a quick check."""
    average = {name: mean(draw[name] for draw in draws) for name in draws[0] if name != "comments"}
    return {"comments": draws[0]["comments"], "first": draws[0], "average": average}


def what_the_standards_give() -> dict[str, dict]:
    """The share of each code among all comments and by kind of sample, and how many comments are
    evenly split, so that the milder code decides."""
    found = {}
    for question, codes in CODES.items():
        times: dict[str, Counter[str]] = {
            "all": Counter(),
            "random": Counter(),
            "blocked": Counter(),
        }
        split = 0
        for sample, counts, comments in every_comment(question):
            code = standard(question, counts)
            times["all"][code] += comments
            times[sample][code] += comments
            split += comments * (place(counts) != place(counts, higher=True))
        found[question] = {
            "comments": {name: each.total() for name, each in times.items()},
            "shares": {
                name: {code: each[code] / each.total() for code in codes}
                for name, each in times.items()
            },
            "evenly_split": split,
        }
    return found


# The models --------------------------------------------------------------------------------------


def saved(model: str, name: str) -> str:
    return gzip.decompress((RESULTS / folder_of(model) / name).read_bytes()).decode("utf-8")


@cache
def model_run(model: str) -> reliacode.CodingRun:
    """What code() returned. It is read from its file once."""
    return reliacode.CodingRun.model_validate_json(saved(model, "run.json.gz"))


@cache
def model_ledger(model: str) -> list[reliacode.LedgerEntry]:
    """The ledger of the run, without the calls for the test and for the longest comments."""
    lines = saved(model, "ledger.jsonl.gz").splitlines()
    return [reliacode.LedgerEntry.model_validate_json(line) for line in lines]


def starts_and_stops(model: str) -> list[dict]:
    text = (RESULTS / folder_of(model) / "starts-and-stops.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def codes_of(model: str, question: str) -> dict[str, str]:
    """The model's codes, without the comments whose code is missing."""
    return {
        str(result.unit): result.code
        for result in model_run(model).results
        if result.variable == question and result.code is not None
    }


@cache
def against_the_crowd(model: str, question: str) -> reliacode.VariableReliability:
    """The model against the standard of all coders, on the 6,000."""
    rows = as_rows(CROWD, question, standards(question))
    codes = reliacode.read_codes(BOOK, rows, run=model_run(model))
    return reliacode.variable_reliability(BOOK, codes, question, coders=[CROWD, "model"], seed=SEED)


def model_against_model(question: str) -> dict[str, float]:
    runs = {model: model_run(model) for model in MODELS}
    codes = reliacode.read_codes(BOOK, run=runs)
    result = reliacode.variable_reliability(BOOK, codes, question, seed=SEED)
    return with_its_interval(result) | without_the_order(question, codes)


def with_its_interval(result: reliacode.VariableReliability) -> dict[str, float]:
    found = result.alpha
    return {
        "comments": found.units,
        "agreement": found.percent_agreement / 100,
        "alpha": found.value,
        "low": found.interval.low,
        "high": found.interval.high,
    }


def without_the_order(question: str, codes: reliacode.Codes) -> dict[str, float | None]:
    if question == "attack":  # it has no order
        return {}
    return {"alpha_without_order": alpha(WITHOUT_ORDER, codes, question)}


def confusion(model: str, question: str) -> dict[str, dict[str, int]]:
    """For each standard, how often the model gave each code, or none."""
    given, crowd = codes_of(model, question), standards(question)
    pairs = Counter((crowd[number], given.get(number, "missing")) for number in crowd)
    codes = CODES[question]
    return {each: {code: pairs[each, code] for code in (*codes, "missing")} for each in codes}


def against_the_vote(model: str) -> dict[str, str]:
    """The model's codes for the attack that are not those of the vote, by our number."""
    vote = standards("attack")
    return {n: code for n, code in codes_of(model, "attack").items() if code != vote[n]}


def mistakes_on_the_attack() -> dict[str, int]:
    """How many comments each model codes against the vote, and how many of these both do."""
    first, second = (against_the_vote(model) for model in MODELS)
    sizes = map(len, (first, second, first.items() & second.items()))
    return dict(zip((*MODELS, "shared"), sizes, strict=True))


def marked_by_a_coder(model: str) -> dict[str, dict[str, int]]:
    """The comments without an attack by the vote, by the model's code: how many there are, and in
    how many of them at least one coder marked an attack."""
    given, vote, coders = codes_of(model, "attack"), standards("attack"), archive("attack")
    found = {}
    for code in CODES["attack"]:
        marks = [coders[n][1] for n in given if (given[n], vote[n]) == (code, "no_attack")]
        found[code] = {"comments": len(marks), "marked": sum(each > 0 for each in marks)}
    return found


def model_prevalence(
    model: str, question: str, sample: Iterable[int]
) -> reliacode.VariablePrevalence:
    """The shares in the archive, from the model's codes and a sample's human codes."""
    crowd = standards(question)
    rows = as_rows(CROWD, question, {str(number): crowd[str(number)] for number in sample})
    codes = reliacode.read_codes(BOOK, rows, run=model_run(model))
    return reliacode.variable_prevalence(BOOK, codes, question, gold=CROWD, gold_rule=RULE)


def the_300() -> list[int]:
    return json.loads(SAMPLES.read_text(encoding="utf-8"))["sample_of_300"]


def estimate(value: reliacode.prevalence.PrevalenceEstimate) -> dict[str, float]:
    return {"share": value.value, "low": value.low, "high": value.high}


def share_of_attacks(model: str) -> dict[str, object]:
    """The four figures for the share of attacks."""
    found = model_prevalence(model, "attack", the_300()).category("attack")
    return {
        "every_vote": share(standards("attack").values(), "attack"),
        "the_300_alone": estimate(found.classical),
        "model_alone": found.model_only,
        "ppi": estimate(found.ppi),
        "weight": found.model_weight,
        "worth_human_codes": found.effective_gold_units,
    }


def share(codes: Iterable[str], code: str) -> float:
    return mean(each == code for each in codes)


def intervals(given: dict[str, str], seeds: Sequence[int]) -> dict[str, float]:
    """For the sample of 300 that each seed draws: how many intervals hold the share from every
    vote, and how wide the intervals are in all. ``given`` has the model's codes."""
    crowd = standards("attack")
    truth, units = share(crowd.values(), "attack"), list(crowd)
    rows = list(as_rows("model", "attack", given))
    for seed in seeds:  # each sample is a coder of its own, so that the model's codes are read once
        sample = random.Random(seed).sample(units, SAMPLE)
        rows += as_rows(f"sample {seed}", "attack", {unit: crowd[unit] for unit in sample})
    codes = reliacode.read_codes(BOOK, rows)
    found = {"alone_holds": 0, "alone_width": 0.0, "ppi_holds": 0, "ppi_width": 0.0}
    for seed in seeds:
        result = reliacode.variable_prevalence(BOOK, codes, "attack", gold=f"sample {seed}")
        each = result.category("attack")
        for name, value in (("alone", each.classical), ("ppi", each.ppi)):
            found[f"{name}_holds"] += value.low <= truth <= value.high
            found[f"{name}_width"] += value.high - value.low
    return found


def attack_without_aggression(attack: Mapping[str, str], aggression: Mapping[str, str]) -> dict:
    """How many comments have the code "attack", and how many of these have "none" too."""
    attacks = [unit for unit, code in attack.items() if code == "attack" and unit in aggression]
    return {
        "attacks": len(attacks),
        "not_aggressive": sum(aggression[unit] == "none" for unit in attacks),
    }


def the_crowd_without_aggression() -> dict[str, dict]:
    """The same in the codes of the single coders, and in the standards."""
    rows = table_of(HUMAN_CODES)
    return {
        "single_coders": {
            "attacks": sum(int(row["attack"]) for row in rows),
            "not_aggressive": sum(int(row["attack_not_aggressive"]) for row in rows),
        },
        "standards": attack_without_aggression(standards("attack"), standards("aggression")),
    }


def calls(model: str) -> dict[str, float]:
    """What the run took, from its ledger and from the script's notes."""
    ledger, notes = model_ledger(model), starts_and_stops(model)
    total, run = reliacode.summarize(ledger, PRICES).total, model_run(model)
    units = {result.unit: len(result.answers) for result in run.results}
    return {
        "comments": len(units),
        "calls": total.calls,
        "asked_again": sum(answers > 1 for answers in units.values()),
        "without_a_code": len({each.unit for each in run.results if each.code is None}),
        "input_tokens": total.input_tokens,
        "output_tokens": total.output_tokens,
        "cost": total.cost,
        "minutes": seconds(ledger) / 60,
        "stops": sum(note["what"] == "stop" for note in notes),
        "memory_gb": notes[-1]["memory_gb"],
        "context": notes[-1]["context"],
    }


def methods(model: str, questions: Sequence[str]) -> reliacode.MethodsText:
    """The methods text and its supplement, as reliacode writes them. ``questions`` are those
    whose shares are in it."""
    return reliacode.methods_text(
        BOOK,
        run=model_run(model),
        ledger=reliacode.summarize(model_ledger(model), PRICES),
        reliability=[against_the_crowd(model, question) for question in CODES],
        prevalence=[model_prevalence(model, question, the_300()) for question in questions],
        units="comments",
    )


# All figures -------------------------------------------------------------------------------------


def all_figures() -> dict:
    """Every figure. Two processes share the slow ones, and no more, so that they stay below 2 GB
    of memory together: the two alphas over all codes take most of it."""

    def each_part(function: Callable, *before: object, seeds: int, at_once: int) -> list:
        parts = [range(1 + n, 1 + min(n + at_once, seeds)) for n in range(0, seeds, at_once)]
        return [pool.submit(function, *before, part) for part in parts]

    with ProcessPoolExecutor(max_workers=min(2, os.cpu_count() or 1)) as pool:
        all_codes = pool.submit(alpha_of_all_codes)
        among = {
            question: [pool.submit(people, question, seed) for seed in range(1, DRAWS + 1)]
            for question in CODES
        }
        singles = {
            question: each_part(
                one_coder_of_the_archive, question, seeds=DRAWS_FROM_THE_ARCHIVE, at_once=10
            )
            for question in CODES
        }
        samples = {
            model: each_part(intervals, codes_of(model, "attack"), seeds=OTHER_SAMPLES, at_once=50)
            for model in MODELS
        }
        figures = {
            "standards": what_the_standards_give(),
            "models": {model: figures_of(model) for model in MODELS},
            "model_against_model": {question: model_against_model(question) for question in CODES},
            "attack_without_aggression": the_crowd_without_aggression(),
            # Neither of these two is in the list of SETUP.md.
            "added_when_the_answers_were_known": {
                "mistakes_on_the_attack": mistakes_on_the_attack(),
                "marked_by_a_coder": {model: marked_by_a_coder(model) for model in MODELS},
            },
        }
        for question in CODES:
            draws = [each.result() for each in among[question]]
            figures.setdefault("people", {})[question] = {
                name: averages([draw[name] for draw in draws]) for name in draws[0]
            }
            crowd = standards(question)
            mildest = dict.fromkeys(crowd, CODES[question][0])
            figures.setdefault("archive", {})[question] = {
                "standards": dict(Counter(crowd.values())),
                "one_coder": averages(
                    [each for part in singles[question] for each in part.result()]
                ),
                "always_the_mildest": compared(question, {"it": mildest}, crowd)["it"],
            }
        for model in MODELS:
            found = [part.result() for part in samples[model]]
            sums = {name: sum(part[name] for part in found) for name in found[0]}
            figures["models"][model]["other_samples"] = {
                "first": found[0],
                "average": {name: value / OTHER_SAMPLES for name, value in sums.items()},
            }
        figures["all_codes"] = all_codes.result()
    return rounded(figures)


def figures_of(model: str) -> dict:
    found = {}
    for question in CODES:
        rows = as_rows(CROWD, question, standards(question))
        codes = reliacode.read_codes(BOOK, rows, run=model_run(model))
        found[question] = {
            "against_the_crowd": with_its_interval(against_the_crowd(model, question))
            | without_the_order(question, codes),
            "table": confusion(model, question),
        }
    return {
        **found,
        "share_of_attacks": share_of_attacks(model),
        "attack_without_aggression": attack_without_aggression(
            codes_of(model, "attack"), codes_of(model, "aggression")
        ),
        "calls": calls(model),
    }


def rounded(value):
    """The figures with six decimals, so that they are the same on every computer."""
    if isinstance(value, dict):
        return {name: rounded(each) for name, each in value.items()}
    return round(value, 6) if isinstance(value, float) else value


# The tables --------------------------------------------------------------------------------------


def table(head: Sequence[str], body: Iterable[Sequence[str]]) -> str:
    lines = [head, ["---"] * len(head), *body]
    return "".join(f"| {' | '.join(line)} |\n" for line in lines)


def with_interval(value: Mapping[str, float], name: str, form: str) -> str:
    return f"{value[name]:{form}} [{value['low']:{form}}, {value['high']:{form}}]"


#: Who is compared with whom in the figures of the people, and how the tables say it.
GROUPS = {
    "one_against_the_others": "One coder against all the others",
    "1_against_10": "One coder against ten others",
    "3_against_10": "Three coders against ten others",
    "5_against_10": "Five coders against ten others",
    "5_against_5": "Five coders against five others",
}


def all_tables(figures: dict) -> dict[str, str]:
    """The tables of the case study, in Markdown, by their titles."""
    models, crowd = figures["models"], figures["all_codes"]
    given = {question: figures["standards"][question]["shares"] for question in CODES}
    tables = {
        "How far the coders agree": table(
            ["Question", "Alpha [95% interval]", "Drawn at random", "Around blocks"],
            [
                [
                    name,
                    with_interval(crowd[question], "alpha", ".3f"),
                    f"{crowd[question]['random']:.3f}",
                    f"{crowd[question]['blocked']:.3f}",
                ]
                for name, question in (
                    ("Attack, yes or no", "attack"),
                    ("Aggression, four levels in order", "aggression"),
                )
            ],
        ),
        "What the coders say in this collection": table(
            ["In this collection", "All comments", "Drawn at random", "Around blocks"],
            [
                [f"`{code}`", *(f"{given[question][kind][code]:.1%}" for kind in given[question])]
                for question, code in (("attack", "attack"), *(("aggression", c) for c in LEVELS))
            ],
        ),
        "What a group of coders is worth": table(
            ["Compared", "Comments", "Attack", "Aggression"],
            [
                [
                    name,
                    f"{figures['people']['attack'][group]['comments']:,}",
                    *(
                        in_short(figures["people"][question][group]["average"])
                        for question in CODES
                    ),
                ]
                for group, name in GROUPS.items()
            ],
        ),
    }
    for question in CODES:
        tables[f"Who agrees with the crowd: {question}"] = who_agrees(figures, question)
    for (question, codes), model in product(CODES.items(), MODELS):
        tables[f"The crowd's code by that of {model}: {question}"] = table(
            ["The crowd", *(f"`{code}`" for code in codes), "No code"],
            [
                [f"`{code}`", *(f"{times:,}" for times in row.values())]
                for code, row in models[model][question]["table"].items()
            ],
        )
    marked = figures["added_when_the_answers_were_known"]["marked_by_a_coder"]
    tables["At least one coder marked an attack (not in the list of SETUP.md)"] = table(
        ["At least one coder marked an attack", *(f"`{model}`" for model in MODELS)],
        [
            [name, *(marked_of(marked[model][code]) for model in MODELS)]
            for name, code in (
                ("In the false alarms", "attack"),
                ("Where the model and the vote say no attack", "no_attack"),
            )
        ],
    )
    tables["The share of attacks in this collection"] = table(
        ["In this collection", "The model alone", "The 300 alone", "With PPI++", "Every vote"],
        [
            [
                f"`{model}`",
                f"{each['model_alone']:.1%}",
                with_interval(each["the_300_alone"], "share", ".1%"),
                with_interval(each["ppi"], "share", ".1%"),
                f"{each['every_vote']:.1%}",
            ]
            for model, each in ((model, models[model]["share_of_attacks"]) for model in MODELS)
        ],
    )
    others = {model: models[model]["other_samples"]["average"] for model in MODELS}
    tables[f"The intervals of {OTHER_SAMPLES:,} other samples of 300"] = table(
        ["", "Hold the share from every vote", "Width in points"],
        [
            ["The 300 alone", *holds(others[GRANITE], "alone")],
            *([f"With `{model}`", *holds(others[model], "ppi")] for model in MODELS),
        ],
    )
    both = figures["attack_without_aggression"]
    tables["An attack without aggression"] = table(
        ["Who coded", 'Codes "attack"', 'With "none" beside it'],
        [
            [name, f"{row['attacks']:,}", f"{row['not_aggressive']:,} ({share_of(row):.1%})"]
            for name, row in (
                ("The single coders", both["single_coders"]),
                ("The two standards", both["standards"]),
                *((f"`{model}`", models[model]["attack_without_aggression"]) for model in MODELS),
            )
        ],
    )
    used = [models[model]["calls"] for model in MODELS]
    tables["Calls, tokens, cost, time and memory"] = table(
        ["", *(f"`{model}`" for model in MODELS)],
        [
            ["Comments", *(f"{each['comments']:,}" for each in used)],
            ["Calls", *(f"{each['calls']:,}" for each in used)],
            ["Asked a second time", *(f"{each['asked_again']:,}" for each in used)],
            ["Without a code", *(f"{each['without_a_code']:,}" for each in used)],
            ["Input tokens", *(f"{each['input_tokens']:,}" for each in used)],
            ["Output tokens", *(f"{each['output_tokens']:,}" for each in used)],
            ["Cost in US dollars", *(f"{each['cost']:.2f}" for each in used)],
            ["Minutes", *(f"{each['minutes']:.0f}" for each in used)],
            ["Memory in GB", *(f"{each['memory_gb']:.0f}" for each in used)],
        ],
    )
    return tables


def in_short(value: Mapping[str, float]) -> str:
    return f"{value['agreement']:.0%}, alpha {value['alpha']:.2f}"


def who_agrees(figures: dict, question: str) -> str:
    """One coder, a coder who never sees anything, and the models against the standard, and the
    models against each other."""
    archive = figures["archive"][question]
    rows = {
        "One coder, against the others": archive["one_coder"]["average"],
        f"Always `{CODES[question][0]}`": archive["always_the_mildest"],
        **{
            f"`{model}`": figures["models"][model][question]["against_the_crowd"]
            for model in MODELS
        },
        "The two models, against each other": figures["model_against_model"][question],
    }
    order = question == "aggression"
    return table(
        ["Who coded", "Agreement", "Alpha [95% interval]", *["Without the order"] * order],
        [
            [
                name,
                f"{row['agreement']:.1%}",
                with_interval(row, "alpha", ".2f") if "low" in row else f"{row['alpha']:.2f}",
                *[f"{row['alpha_without_order']:.2f}" for _ in range(order)],
            ]
            for name, row in rows.items()
        ],
    )


def holds(row: Mapping[str, float], name: str) -> list[str]:
    return [f"{row[f'{name}_holds']:.1%}", f"{100 * row[f'{name}_width']:.1f}"]


def share_of(row: Mapping[str, int]) -> float:
    return row["not_aggressive"] / max(row["attacks"], 1)


def marked_of(row: Mapping[str, int]) -> str:
    share = row["marked"] / max(row["comments"], 1)
    return f"{row['marked']:,} of {row['comments']:,} ({share:.0%})"


# The files in results/ ---------------------------------------------------------------------------


def all_files(figures: dict) -> dict[str, str]:
    """Every file that this script makes, by its name in results/. The shares of the levels are in
    the supplement only."""
    files = {
        "tables.md": "# The tables of the case study\n\nMade by figures.py.\n"
        + "".join(f"\n## {title}\n\n{text}" for title, text in all_tables(figures).items()),
        "model_codes.csv": codes_as_csv(),
    }
    for model in MODELS:
        files[f"{folder_of(model)}/methods.md"] = methods(model, ["attack"]).text_markdown
        files[f"{folder_of(model)}/supplement.md"] = methods(model, list(CODES)).supplement_markdown
    return files


def codes_as_csv() -> str:
    """One row for each comment, by our number, with the codes of both models. A missing code is
    empty."""
    columns = {f"{model} {q}": codes_of(model, q) for model in MODELS for q in CODES}
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["number", *columns])
    for number in archive("attack"):
        writer.writerow([number, *(codes.get(number, "") for codes in columns.values())])
    return text.getvalue()


def differences(new: object, old: object, name: str = "") -> list[str]:
    """Every figure that is not the committed one. The sixth decimal may differ by one."""
    if isinstance(new, dict) and isinstance(old, dict) and new.keys() == old.keys():
        return [line for key in new for line in differences(new[key], old[key], f"{name} / {key}")]
    numbers = all(isinstance(each, (int, float)) for each in (new, old))
    if new == old or (numbers and abs(new - old) < 2e-6):
        return []
    return [f"{name.removeprefix(' / ')}: {new}, but {old} in results/"]


#: A version of reliacode. If there are several, each has its part of the work after it.
PART = "(?:coding|agreement|prevalence)"
VERSION = rf"\d(?:[\w.+!-]*\w)?(?: \({PART}(?:, {PART})*\))?"
#: Where a text names them: "with reliacode 0.1.0 (coding) and 0.1.1 (agreement, prevalence)". In a
#: table, they are in the next cell.
VERSIONS = re.compile(rf"(with reliacode(?: \|)?) {VERSION}(?:(?:, | and ){VERSION})*")


def without_version(text: str) -> str:
    """The text without the versions of reliacode behind it, the only thing that may change."""
    return VERSIONS.sub(r"\1", text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute the figures of the case study.")
    parser.add_argument("--write", action="store_true", help="save them in results/")
    write = parser.parse_args().write
    figures = all_figures()
    for title, text in all_tables(figures).items():
        print(f"{title}\n\n{text}")
    files = all_files(figures)
    saved_figures = RESULTS / "figures.json"
    if write:
        record = {"reliacode_version": reliacode.__version__, "figures": figures}
        files["figures.json"] = json.dumps(record, indent=1) + "\n"
        for name, text in files.items():
            (RESULTS / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"Written to {RESULTS}.")
        return
    record = json.loads(saved_figures.read_text(encoding="utf-8"))
    if record["reliacode_version"] != reliacode.__version__:
        print(
            f"reliacode {record['reliacode_version']} wrote the texts in results/, and this is "
            f"{reliacode.__version__}. They are compared without the version."
        )
    wrong = differences(figures, record["figures"])
    for name, text in files.items():
        there = (RESULTS / name).read_text(encoding="utf-8")
        same = without_version(text) == without_version(there)
        wrong += [] if same else [f"{name} is not the same as in results/"]
    if wrong:
        raise SystemExit("Not every figure is the committed one:\n" + "\n".join(wrong))
    print("Every figure is the same as the committed one in results/.")


if __name__ == "__main__":
    main()
