"""Recomputes every figure of the case study from the codes in this folder.

Run it from the folder of the repository:

    uv run python examples/economic-news/figures.py

It takes about a minute, asks no model and reads nothing from the internet. It prints the
tables of the case study and compares every figure with the committed ones in results/.

After new answers from the models (see ask_models.py), `--write` saves the figures, the tables and
the methods texts again.
"""

import argparse
import csv
import gzip
import io
import itertools
import json
import os
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from statistics import mean

import reliacode
from ask_models import CODEBOOK, GRANITE, HAIKU, MODELS, PRICES, RESULTS, coding, folder_of
from load import HUMAN_CODES, SAMPLES, SEED

BOOK = reliacode.load_codebook(CODEBOOK)
TONES = BOOK.variable("tone").codes
NAMES = {GRANITE: "granite4:3b", HAIKU: "Claude Haiku 5.5"}
#: The names of the two human standards in the methods text.
AGREED, STUDENT = "the agreed tone", "the student"
#: How many students are drawn, and how many other samples of 300.
DRAWS = 1000

#: Percent agreement (as a share) and alpha in the paper's Table 2.
PAPER = {
    "One crowd coder": (0.72, 0.75),
    "Vote of three crowd coders": (0.77, 0.81),
    "Vote of five crowd coders": (0.77, 0.81),
    "One student": (0.82, 0.82),
    "Vote of three students": (0.88, 0.90),
}
#: The alpha that the paper reports for its reliability sample, and the headlines in that sample.
PAPER_RELIABILITY = (0.80, 148)

Tones = dict[str, str]
"""The tone of each headline, by the headline's id."""


# The records -------------------------------------------------------------------------------------


def human_codes() -> dict[str, dict[str, Tones]]:
    """The human codes: for each set of human_codes.csv, the tones that each coder gave."""
    sets: dict[str, dict[str, Tones]] = {}
    with HUMAN_CODES.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            by_coder = sets.setdefault(row["set"], {})
            by_coder.setdefault(row["coder"], {})[row["id"]] = row["tone"]
    return sets


@cache
def model_run(model: str) -> reliacode.CodingRun | reliacode.BatchRun:
    """What code() or code_in_batches() returned. It is read from its file once."""
    text = gzip.decompress((RESULTS / folder_of(model) / "run.json.gz").read_bytes())
    kind = reliacode.CodingRun if model == GRANITE else reliacode.BatchRun
    return kind.model_validate_json(text)


def model_ledger(model: str) -> list[reliacode.LedgerEntry]:
    """The ledger of the run, without the calls for the 20 test headlines."""
    text = gzip.decompress((RESULTS / folder_of(model) / "ledger.jsonl.gz").read_bytes())
    return [reliacode.LedgerEntry.model_validate_json(line) for line in text.splitlines()]


def tones_of(run: reliacode.CodingRun) -> Tones:
    """The model's codes, without the headlines whose code is missing."""
    return {str(result.unit): result.code for result in run.results if result.code is not None}


def as_rows(coder: str, tones: Tones) -> list[dict[str, str]]:
    return [
        {"unit": unit, "coder": coder, "variable": "tone", "value": tone}
        for unit, tone in tones.items()
    ]


# People against the agreed tone ------------------------------------------------------------------


def vote(tones: Sequence[Tones], needed: int) -> Tones:
    """The tone that at least ``needed`` of the coders gave each headline. When there is none, the
    headline is neutral, as in the paper."""
    result = {}
    for unit in tones[0]:
        tone, times = Counter(each[unit] for each in tones).most_common(1)[0]
        result[unit] = tone if times >= needed else "neutral"
    return result


def agreement(agreed: Tones, tones: Tones) -> tuple[float, float]:
    """Percent agreement (as a share) and ordinal alpha, on the headlines that both have."""
    there = {unit: agreed[unit] for unit in tones}
    codes = reliacode.read_codes(BOOK, as_rows("agreed", there) + as_rows("other", tones))
    alpha = reliacode.variable_reliability(BOOK, codes, "tone", resamples=0).alpha
    return alpha.percent_agreement / 100, alpha.value


def published(sets: dict[str, dict[str, Tones]]) -> dict[str, dict]:
    """The five human rows of the paper's Table 2. A row with several tries is their average: the
    five crowd coders, and the ten ways to choose three of them."""
    agreed, crowd = sets["agreed"]["authors"], list(sets["crowd"].values())
    tries = {
        "One crowd coder": crowd,
        "Vote of three crowd coders": [
            vote(three, 2) for three in itertools.combinations(crowd, 3)
        ],
        "Vote of five crowd coders": [vote(crowd, 3)],
        "One student": [sets["one_student"]["drawn"]],
        "Vote of three students": [sets["three_students"]["vote"]],
    }
    table = {}
    for name, each in tries.items():
        found = [agreement(agreed, tones) for tones in each]
        table[name] = {
            "headlines": len(each[0]),
            "agreement": mean(share for share, _ in found),
            "alpha": mean(alpha for _, alpha in found),
        }
    return table


def reliability_sample(sets: dict[str, dict[str, Tones]]) -> dict[str, float]:
    """The alpha of the students among each other."""
    rows = [row for coder, tones in sets["reliability"].items() for row in as_rows(coder, tones)]
    codes = reliacode.read_codes(BOOK, rows)
    alpha = reliacode.variable_reliability(BOOK, codes, "tone", seed=SEED).alpha
    return {
        "headlines": len({row["unit"] for row in rows}),
        "codes": len(rows),
        "alpha": alpha.value,
        "low": alpha.interval.low,
        "high": alpha.interval.high,
    }


def one_student_on_average(sets: dict[str, dict[str, Tones]]) -> dict[str, float]:
    """The published "one student" is one random draw per headline. This is the average of many."""
    agreed, by_unit = sets["agreed"]["authors"], {}
    for tones in sets["students"].values():
        for unit, tone in tones.items():
            by_unit.setdefault(unit, []).append(tone)
    draw = random.Random(SEED)
    found = [
        agreement(agreed, {unit: draw.choice(tones) for unit, tones in by_unit.items()})
        for _ in range(DRAWS)
    ]
    return {
        "draws": DRAWS,
        "headlines": len(by_unit),
        "agreement": mean(share for share, _ in found),
        "alpha": mean(alpha for _, alpha in found),
        "lowest_alpha": min(alpha for _, alpha in found),
        "highest_alpha": max(alpha for _, alpha in found),
    }


# The models --------------------------------------------------------------------------------------


def model_reliability(
    run: reliacode.CodingRun, sets: dict[str, dict[str, Tones]]
) -> reliacode.VariableReliability:
    """The model against the agreed tone, on the 284 headlines."""
    codes = reliacode.read_codes(BOOK, as_rows(AGREED, sets["agreed"]["authors"]), run=run)
    return reliacode.variable_reliability(BOOK, codes, "tone", coders=[AGREED, "model"], seed=SEED)


def model_prevalence(
    tones: Tones, archive: Tones, sample: Iterable[str]
) -> reliacode.VariablePrevalence:
    """The shares among the 6,038 headlines, from the model's codes and a sample's human codes."""
    model = {unit: tone for unit, tone in tones.items() if unit in archive}
    rows = as_rows("model", model) + as_rows(STUDENT, {unit: archive[unit] for unit in sample})
    codes = reliacode.read_codes(BOOK, rows)
    return reliacode.variable_prevalence(BOOK, codes, "tone", gold=STUDENT)


def estimate(value: reliacode.prevalence.PrevalenceEstimate) -> dict[str, float]:
    return {"share": value.value, "low": value.low, "high": value.high}


def shares(result: reliacode.VariablePrevalence, archive: Tones) -> dict[str, dict]:
    """The four figures for each tone."""
    return {
        each.code: {
            "all_human_codes": share_of(archive, each.code),
            "the_300_alone": estimate(each.classical),
            "model_alone": each.model_only,
            "ppi": estimate(each.ppi),
            "weight": each.model_weight,
            "worth_human_codes": each.effective_gold_units,
        }
        for each in result.categories
    }


def share_of(tones: Tones, tone: str) -> float:
    return sum(each == tone for each in tones.values()) / len(tones)


def intervals(tones: Tones, archive: Tones, seeds: Sequence[int]) -> dict[str, dict[str, float]]:
    """For the sample of 300 that each seed draws: how many intervals hold the share from all
    6,038 human codes, and how wide the intervals are in all."""
    units = sorted(archive, key=int)
    found = {
        tone: {"alone_holds": 0, "alone_width": 0.0, "ppi_holds": 0, "ppi_width": 0.0}
        for tone in TONES
    }
    for seed in seeds:
        result = model_prevalence(tones, archive, random.Random(seed).sample(units, 300))
        for each in result.categories:
            truth, sums = share_of(archive, each.code), found[each.code]
            for name, value in (("alone", each.classical), ("ppi", each.ppi)):
                sums[f"{name}_holds"] += value.low <= truth <= value.high
                sums[f"{name}_width"] += value.high - value.low
    return found


def other_samples(tones: Tones, archive: Tones) -> dict[str, dict]:
    """The intervals of ``DRAWS`` other samples of 300, drawn with the seeds 1, 2, 3 and so on."""
    parts = [range(first, first + 20) for first in range(1, DRAWS + 1, 20)]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        found = list(pool.map(intervals, *zip(*((tones, archive, p) for p in parts), strict=True)))
    result = {}
    for tone in TONES:
        sums = {name: sum(part[tone][name] for part in found) for name in found[0][tone]}
        result[tone] = {name: value / DRAWS for name, value in sums.items()}
    return {"samples": DRAWS, "tones": result, "first_20": found[0]}


def calls(model: str) -> dict[str, float]:
    """What the run took, from its ledger."""
    run, total = coding(model_run(model)), reliacode.summarize(model_ledger(model), PRICES).total
    return {
        "headlines": len(run.results),
        "calls": total.calls,
        "asked_again": sum(len(result.answers) > 1 for result in run.results),
        "without_a_code": sum(result.code is None for result in run.results),
        "input_tokens": total.input_tokens,
        "input_tokens_from_cache": total.cache_read_tokens or 0,
        "output_tokens": total.output_tokens,
        "cost": total.cost,
        "minutes": (run.finished_at - run.started_at).total_seconds() / 60,
    }


def methods(model: str, sets: dict[str, dict[str, Tones]], sample: list[str]):
    """The methods text and its supplement, as reliacode writes them."""
    run = model_run(model)
    return reliacode.methods_text(
        BOOK,
        run=run,
        ledger=reliacode.summarize(model_ledger(model), PRICES),
        reliability=model_reliability(coding(run), sets),
        prevalence=model_prevalence(tones_of(coding(run)), sets["archive"]["student"], sample),
        units="headlines",
    )


# All figures -------------------------------------------------------------------------------------


def all_figures() -> dict:
    sets = human_codes()
    agreed, archive = sets["agreed"]["authors"], sets["archive"]["student"]
    sample = json.loads(SAMPLES.read_text(encoding="utf-8"))["sample_of_300"]
    figures = {
        "published": published(sets),
        "reliability_sample": reliability_sample(sets),
        "one_student_on_average": one_student_on_average(sets),
        "models": {},
    }
    for model in MODELS:
        run = coding(model_run(model))
        tones = tones_of(run)
        alpha = model_reliability(run, sets).alpha
        figures["models"][model] = {
            "against_the_agreed_tone": {
                "headlines": sum(unit in tones for unit in agreed),
                "agreement": alpha.percent_agreement / 100,
                "alpha": alpha.value,
                "low": alpha.interval.low,
                "high": alpha.interval.high,
            },
            "table": {
                tone: {
                    code: sum(tones.get(unit) == code for unit in agreed if agreed[unit] == tone)
                    for code in TONES
                }
                for tone in TONES
            },
            "shares": shares(model_prevalence(tones, archive, sample), archive),
            "other_samples": other_samples(tones, archive),
            "calls": calls(model),
        }
    return rounded(figures)


def rounded(value):
    """The figures with six decimals, so that they are the same on every computer."""
    if isinstance(value, dict):
        return {name: rounded(each) for name, each in value.items()}
    return round(value, 6) if isinstance(value, float) else value


def table(head: Sequence[str], body: Iterable[Sequence[str]]) -> str:
    lines = [head, ["---"] * len(head), *body]
    return "".join(f"| {' | '.join(line)} |\n" for line in lines)


def with_interval(value: dict[str, float]) -> str:
    return f"{value['share']:.1%} [{value['low']:.1%}, {value['high']:.1%}]"


def all_tables(figures: dict) -> dict[str, str]:
    """The tables of the case study, in Markdown, by their titles."""
    models = figures["models"]
    tables = {
        "The paper's figures, made again": table(
            ["Who coded", "Headlines", "Agreement (in the paper)", "Alpha (in the paper)"],
            [
                (
                    name,
                    f"{row['headlines']}",
                    f"{row['agreement']:.1%} ({PAPER[name][0]:.0%})",
                    f"{row['alpha']:.3f} ({PAPER[name][1]:.2f})",
                )
                for name, row in figures["published"].items()
            ],
        )
    }
    coders = {
        "One crowd coder, on average": figures["published"]["One crowd coder"],
        "One student, on average": figures["one_student_on_average"],
        **{NAMES[model]: models[model]["against_the_agreed_tone"] for model in MODELS},
    }
    tables["Each coder against the agreed tone"] = table(
        ["Who coded", "Headlines", "Agreement", "Alpha [95% interval]"],
        [
            (
                name,
                f"{row['headlines']}",
                f"{row['agreement']:.0%}",
                f"{row['alpha']:.2f}"
                + (f" [{row['low']:.2f}, {row['high']:.2f}]" if "low" in row else ""),
            )
            for name, row in coders.items()
        ],
    )
    tables["The models' codes for each agreed tone"] = table(
        ["Model", "Agreed tone", *(f"Coded {code}" for code in TONES)],
        [
            (NAMES[model], tone, *(f"{models[model]['table'][tone][code]}" for code in TONES))
            for model in MODELS
            for tone in TONES
        ],
    )
    for model in MODELS:
        tables[f"The share of each tone, with {NAMES[model]}"] = table(
            ["Tone", "The model alone", "The 300 alone", "Both, with PPI++", "All human codes"],
            [
                (
                    tone,
                    f"{row['model_alone']:.1%}",
                    with_interval(row["the_300_alone"]),
                    with_interval(row["ppi"]),
                    f"{row['all_human_codes']:.1%}",
                )
                for tone, row in models[model]["shares"].items()
            ],
        )
    tables[f"The intervals of {DRAWS:,} other samples of 300"] = table(
        ["Tone", "The 300 alone", *(f"With {NAMES[model]}" for model in MODELS)],
        [
            (
                tone,
                holds(models[GRANITE]["other_samples"]["tones"][tone], "alone"),
                *(holds(models[model]["other_samples"]["tones"][tone], "ppi") for model in MODELS),
            )
            for tone in TONES
        ],
    )
    used = [models[model]["calls"] for model in MODELS]
    tables["Calls, tokens, cost and time"] = table(
        ["", *(NAMES[model] for model in MODELS)],
        [
            ["Headlines", *(f"{each['headlines']:,}" for each in used)],
            ["Calls", *(f"{each['calls']:,}" for each in used)],
            ["Asked a second time", *(f"{each['asked_again']:,}" for each in used)],
            ["Without a code", *(f"{each['without_a_code']:,}" for each in used)],
            ["Input tokens", *(f"{each['input_tokens']:,}" for each in used)],
            [
                "of these, from the cache",
                *(f"{each['input_tokens_from_cache']:,}" for each in used),
            ],
            ["Output tokens", *(f"{each['output_tokens']:,}" for each in used)],
            ["Cost in US dollars", *(f"{each['cost']:.2f}" for each in used)],
            ["Minutes", *(f"{each['minutes']:.0f}" for each in used)],
        ],
    )
    return tables


def holds(row: dict[str, float], name: str) -> str:
    """How many intervals hold the share, and in brackets how wide they are."""
    return f"{row[f'{name}_holds']:.1%} ({100 * row[f'{name}_width']:.1f} points)"


# The files in results/ ---------------------------------------------------------------------------


def all_files(figures: dict) -> dict[str, str]:
    """Every file that this script makes, by its name in results/."""
    sets = human_codes()
    sample = json.loads(SAMPLES.read_text(encoding="utf-8"))["sample_of_300"]
    files = {
        "tables.md": "# The tables of the case study\n\nMade by figures.py.\n"
        + "".join(f"\n## {title}\n\n{text}" for title, text in all_tables(figures).items()),
        "model_codes.csv": codes_as_csv(),
    }
    for model in MODELS:
        text = methods(model, sets, sample)
        files[f"{folder_of(model)}/methods.md"] = text.text_markdown
        files[f"{folder_of(model)}/supplement.md"] = text.supplement_markdown
    return files


def codes_as_csv() -> str:
    """One row per headline, with the code of each model. A missing code is empty."""
    tones = {model: tones_of(coding(model_run(model))) for model in MODELS}
    units = [str(result.unit) for result in coding(model_run(MODELS[0])).results]
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["id", *MODELS])
    writer.writerows([unit, *(tones[model].get(unit, "") for model in MODELS)] for unit in units)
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
    saved = RESULTS / "figures.json"
    if write:
        record = {"reliacode_version": reliacode.__version__, "figures": figures}
        files["figures.json"] = json.dumps(record, indent=1) + "\n"
        for name, text in files.items():
            (RESULTS / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"Written to {RESULTS}.")
        return
    record = json.loads(saved.read_text(encoding="utf-8"))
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
