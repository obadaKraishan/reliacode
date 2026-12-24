"""An invented study to write methods texts from, and helpers that change its records.

A model coded 2,000 comments from two sites, and anna and ben coded 200 of them. The codes are those
of the example in docs/prevalence.md. Every record is made by the package's own functions, with
fixed times, token counts, prices and seeds, so the texts are the same on every run.
"""

import json
import re
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import cache
from pathlib import Path

import pytest

import reliacode
from helpers import EXAMPLES, FakeBatchAPI, FakeClock, matrix_rows
from markup_tools import SPECIAL, same_words
from reliacode import (
    AnthropicBackend,
    BackendError,
    BatchRun,
    Codebook,
    CodebookPrevalence,
    Codes,
    CodingRun,
    Ledger,
    LedgerEntry,
    LedgerSummary,
    ModelPrice,
    PriceTable,
    RequestParameters,
    Response,
    VariablePrevalence,
    VariableReliability,
    code_in_batches,
    codebook_prevalence,
    codebook_reliability,
    coding,
    load_codebook,
    parse_codebook,
    read_codes,
    summarize,
    variable_prevalence,
    variable_reliability,
)
from reliacode.methods import MethodsText, methods_text
from reliacode.reliability import Agreement

FORM, SEVERITY = "incivility_form", "severity"
CODEBOOK = load_codebook(EXAMPLES / "incivility.yaml")
#: The codebook of the runs through batches.
NEWS = load_codebook(EXAMPLES / "news_frames.yaml")
SEED = 20261224
#: When the model's first answer came.
START = datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc)

#: The gold comments: how many from each site got which code from the model, anna and ben.
GOLD = (
    ("forum", 50, "none", "none", "none"),
    ("forum", 12, "aspersion", "none", "none"),
    ("forum", 18, "aspersion", "aspersion", "aspersion"),
    ("forum", 4, "aspersion", "aspersion", "name_calling"),
    ("forum", 10, "name_calling", "name_calling", "name_calling"),
    ("forum", 6, "vulgarity", "vulgarity", "vulgarity"),
    ("news", 64, "none", "none", "none"),
    ("news", 4, "none", "aspersion", "aspersion"),
    ("news", 14, "aspersion", "aspersion", "aspersion"),
    ("news", 2, "aspersion", "none", "aspersion"),
    ("news", 12, "name_calling", "name_calling", "name_calling"),
    ("news", 4, "lying", "lying", "lying"),
)
#: The other comments, coded by the model only.
REST = (
    ("forum", 460, "none"),
    ("forum", 300, "aspersion"),
    ("forum", 90, "name_calling"),
    ("forum", 50, "vulgarity"),
    ("news", 610, "none"),
    ("news", 150, "aspersion"),
    ("news", 110, "name_calling"),
    ("news", 30, "lying"),
)
SEVERITY_OF = {
    "none": "none",
    "aspersion": "mild",
    "vulgarity": "mild",
    "name_calling": "strong",
    "lying": "strong",
}

PARAMETERS = RequestParameters(
    endpoint="https://api.example.org/v1/chat/completions",
    model="example-model",
    temperature=0.0,
    seed=7,
    max_tokens=200,
    structured_output=True,
)
PRICES = PriceTable(
    currency="USD",
    read_on=date(2026, 11, 19),
    prices={"example-model": ModelPrice(input_per_million=0.50, output_per_million=1.50)},
)


class Server:
    """A backend that answers from a script, with the records a hosted server would leave. Each
    answer comes ``step`` after the one before it. ``fields`` replace a record's fields."""

    def __init__(
        self,
        answers: Sequence[str | Exception],
        *,
        parameters: RequestParameters = PARAMETERS,
        served: str | None = "example-model-2026-10",
        step: timedelta = timedelta(seconds=75),
        **fields: object,
    ) -> None:
        self.answers: Iterator[str | Exception] = iter(answers)
        self.parameters = parameters
        self.model = parameters.model
        self.served = served
        self.step = step
        self.fields = fields
        self.now = START
        self.given = 0

    def clock(self) -> datetime:
        return self.now

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        json_schema: Mapping[str, object] | None = None,
    ) -> Response:
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        number, self.given = self.given, self.given + 1
        at, self.now = self.now, self.now + self.step
        values: dict[str, object] = {
            "text": answer,
            "model": self.served,
            "parameters": self.parameters,
            # 1,903,211 input and 41,022 output tokens over the study's 2,031 answers.
            "prompt_tokens": 938 if number < 164 else 937,
            "completion_tokens": 21 if number < 402 else 20,
            "finish_reason": "stop",
            "latency_seconds": 0.5,
            "created_at": at,
        }
        return Response.model_validate(values | self.fields)


def answer(form: str, severity: str | None = None) -> str:
    """The model's answer for one comment."""
    return json.dumps({FORM: form, SEVERITY: severity or SEVERITY_OF[form]})


@dataclass(frozen=True)
class Study:
    """The records of the study."""

    codebook: Codebook
    run: CodingRun
    entries: tuple[LedgerEntry, ...]
    codes: Codes
    #: Each comment's site.
    sites: dict[str, str]
    #: The agreement of anna and ben, and of anna and the model.
    coders: VariableReliability
    model: VariableReliability
    prevalence: VariablePrevalence

    @property
    def ledger(self) -> LedgerSummary:
        return summarize(self.entries, PRICES)

    @property
    def inputs(self) -> dict[str, object]:
        """What the whole methods text is written from."""
        return {
            "run": self.run,
            "ledger": self.ledger,
            "reliability": [self.coders, self.model],
            "prevalence": self.prevalence,
            "units": "comments",
        }


@cache
def study() -> Study:
    """The study's records, made once. The records are immutable, so the tests can share them."""
    form: dict[str, str] = {}
    sites: dict[str, str] = {}
    gold = []
    for site, count, model, *people in (*GOLD, *REST):
        for _ in range(count):
            unit = f"c{len(sites) + 1}"
            form[unit], sites[unit] = model, site
            for coder, value in zip(("anna", "ben"), people, strict=False):
                gold.append({"unit": unit, "coder": coder, "variable": FORM, "value": value})
    # The first two starts found no server. Then 31 first answers could not be used, and for the
    # last three of these comments the second answer gives a severity that is not in the codebook.
    down = BackendError("The server is not running.", reason="no_server")
    again = [f"c{number}" for number in range(41, 2001, 64)]
    answers: list[str | Exception] = [down, down]
    for unit, code in form.items():
        if unit in again:
            answers.append("Probably uncivil.")
        answers.append(answer(code, "unclear" if unit in again[-3:] else None))
    server = Server(answers)
    texts = {unit: f"Invented comment {unit} from the {site}." for unit, site in sites.items()}
    with pytest.MonkeyPatch.context() as patch, tempfile.TemporaryDirectory() as folder:
        patch.setattr(reliacode, "__version__", "0.1.0")
        patch.setattr(coding, "utc_now", server.clock)
        ledger = Ledger(Path(folder) / "ledger.jsonl", clock=server.clock)
        for _ in range(2):
            with suppress(BackendError):
                reliacode.code(CODEBOOK, texts, backend=server, recipe="per_unit", ledger=ledger)
        run = reliacode.code(CODEBOOK, texts, backend=server, recipe="per_unit", ledger=ledger)
        entries = ledger.entries()
        codes = read_codes(CODEBOOK, gold, run=run)
        coders, model = (
            variable_reliability(CODEBOOK, codes, FORM, coders=pair, seed=SEED)
            for pair in (["anna", "ben"], ["anna", "model"])
        )
        prevalence = variable_prevalence(CODEBOOK, codes, FORM, gold=["anna", "ben"], strata=sites)
    return Study(CODEBOOK, run, entries, codes, sites, coders, model, prevalence)


def with_answers(
    run: CodingRun, change: Callable[[int, Response], Mapping[str, object]]
) -> CodingRun:
    """The run with its answers changed: ``change`` gets each answer with its number, and gives the
    fields to replace. An answer that stands under several variables stays the same for all."""
    changed: dict[int, Response] = {}

    def new(each: Response) -> Response:
        if id(each) not in changed:
            changed[id(each)] = each.model_copy(update=dict(change(len(changed), each)))
        return changed[id(each)]

    results = tuple(
        result.model_copy(update={"responses": tuple(new(each) for each in result.responses)})
        for result in run.results
    )
    return run.model_copy(update={"results": results})


def with_settings(run: CodingRun, **settings: object) -> CodingRun:
    """The run as if every request had been sent with these settings."""
    return with_answers(
        run, lambda _, each: {"parameters": each.parameters.model_copy(update=settings)}
    )


# What is written, and small records to write from --------------------------------------------


def written(
    codebook: Codebook = CODEBOOK, units: str = "comments", **inputs: object
) -> MethodsText:
    """What methods_text() writes, once both formats are found to say the same words, the tables
    to be numbered in order, the text to point to tables that exist, and no sentence of the text
    or of the supplement's paragraphs to start with a figure."""
    made = methods_text(codebook, units=units, **inputs)
    same_words(made.text_markdown, made.text_latex)
    same_words(made.supplement_markdown, made.supplement_latex)
    titles = re.findall(r"^\*\*Table S(\d+)\.\*\*", made.supplement_markdown, re.MULTILINE)
    assert titles == [str(number) for number in range(1, len(titles) + 1)]
    pointers = re.findall(r"\bTables? (S\d+(?:(?:, | and | to )S\d+)*)", made.text_markdown)
    assert {*re.findall(r"\d+", " ".join(pointers))} <= {*titles}
    outside = re.sub(r"(?ms)^(`{3,})text$.*?^\1$", "", made.supplement_markdown)
    prose = re.findall(r"(?m)^(?![|#-]|\*\*Table).+", f"{made.text_markdown}\n{outside}")
    figures_first = re.findall(r"(?m)(?:^|\. )(\d.*)", "\n".join(prose))
    assert not figures_first, f"a sentence starts with a figure: {figures_first}"
    return made


def golden() -> MethodsText:
    """The study's text and supplement, as one fixed version of reliacode writes them: what
    tests/fixtures/methods/ holds."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reliacode, "__version__", "0.1.0")
        return written(**study().inputs)


#: The signs of markup, once after a "[" and once after a "*", which LaTeX could take for a part of
#: the command before them, and once as they are.
SIGNS = tuple(f"{start}{SPECIAL}" for start in ("[", "*", ""))


def of_signs(units: str = SIGNS[1]) -> MethodsText:
    """A text and a supplement in which almost every word from outside the package is made of signs
    of markup: the codebook's, the names of coders and strata, the settings, the gold rule, and
    also ``units``."""
    first, second, third = SIGNS
    lines = [f"name: {json.dumps(first)}", f"title: {json.dumps(second)}"]
    lines += [f"version: {json.dumps(third)}", "variables:", "  - name: v"]
    lines += [f"    label: {json.dumps(first)}", "    definition: Invented.", "    categories:"]
    for code, label in ((first, second), (second, None), ("*starred", "[off-topic]")):
        shown = "" if label is None else f", label: {json.dumps(label)}"
        lines.append(f"      - {{code: {json.dumps(code)}, definition: Invented.{shown}}}")
    codebook = parse_codebook("\n".join(lines))
    values = list(codebook.variables[0].codes) * 10
    people = ["[anna]", "*ben", SPECIAL.strip()]
    codes = coded(codebook, v={"model": values * 2} | dict.fromkeys(people, values))
    run = with_settings(
        small([json.dumps({"v": code}) for code in values[:2]], codebook),
        model=SPECIAL,
        extra_body={SPECIAL: "*"},
        effort=SPECIAL,
    )
    pair = variable_reliability(codebook, codes, "v", coders=people[:2], seed=1, resamples=20)
    strata = {str(n): ("[early]", "*late")[n % 2] for n in range(1, 61)}
    return written(
        codebook,
        units=units,
        run=with_answers(run, lambda *_: {"model": f"{SPECIAL}2"}),
        reliability=[codebook_reliability(codebook, codes, seed=1, resamples=20), pair],
        prevalence=codebook_prevalence(
            codebook, codes, gold=people, gold_rule=first, strata=strata
        ),
    )


def of_coders(*names: str) -> MethodsText:
    """A text and a supplement on both variables of the study's codebook: how far these coders
    agree, which is always, and how common each code is, with their codes as the gold."""
    values = {
        variable.name: [variable.codes[n % len(variable.codes)] for n in range(60)]
        for variable in CODEBOOK.variables
    }
    codes = coded(
        CODEBOOK,
        **{
            variable: {"model": given} | dict.fromkeys(names, given[:30])
            for variable, given in values.items()
        },
    )
    return written(
        reliability=codebook_reliability(CODEBOOK, codes, coders=names, seed=1, resamples=20),
        prevalence=codebook_prevalence(CODEBOOK, codes, gold=names),
    )


def small(
    answers: list[str], codebook: Codebook = CODEBOOK, backend: object = None, **settings: object
) -> CodingRun:
    """A run of a few invented texts. Each answer that cannot be used is asked again."""
    settings.setdefault("texts", {"t1": "One.", "t2": "Two."})
    settings.setdefault("recipe", "per_unit")
    return reliacode.code(codebook, backend=backend or Server(answers), **settings)


def many_variables(count: int) -> Codebook:
    """A codebook with the variables v0, v1 and so on, labeled "V0", "V1" and so on."""
    lines = ["name: many", "variables:"]
    for number in range(count):
        lines += [f"  - name: v{number}", f"    label: V{number}", "    definition: Invented."]
        lines += ["    categories:"]
        lines += [f"      - {{code: {code}, definition: Invented.}}" for code in ("a", "b")]
    return parse_codebook("\n".join(lines))


def batch_run(
    folder: Path,
    answer_to: object,
    texts: Mapping[str, str] | None = None,
    prefix: str = "msgbatch_test",
    **settings: object,
) -> BatchRun:
    """A run of the news codebook through a mock of the Message Batches API. ``prefix`` starts the
    batches' ids."""
    api, clock = FakeBatchAPI(answer_to, prefix=prefix), FakeClock()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RELIACODE_TEST_ANTHROPIC_KEY", "not-a-real-key")
        backend = AnthropicBackend(
            "claude-test-model",
            api_key_env="RELIACODE_TEST_ANTHROPIC_KEY",
            transport=api.transport,
            sleep=clock.sleep,
            clock=clock,
        )
        return code_in_batches(
            NEWS,
            texts or {"n1": "One.", "n2": "Two."},
            backend=backend,
            state=folder / "state.json",
            report=lambda _: None,
            **settings,
        )


def frames(custom_id: str, params: dict) -> str:
    """The second text's second variable needs a second ask."""
    frame = "Variable: dominant_frame" in str(params["system"])
    if custom_id == "a1-t4":
        return "?"
    return '{"code": "economic"}' if frame else '{"code": "government"}'


def entry(each: Response, **changes: object) -> LedgerEntry:
    """A ledger line for an answer to the study's prompt."""
    run = study().run
    line = LedgerEntry.from_response(
        each,
        outcome="answered",
        variable=f"{FORM}+{SEVERITY}",
        codebook_hash=run.codebook_hash,
        prompt_hash=run.prompts[0].hash,
        text="Invented.",
    )
    return line.model_copy(update=changes)


def ledger_with(count: int, **changes: object) -> LedgerSummary:
    """The study's ledger, with its first answered calls changed."""
    lines = list(study().entries)
    first = [number for number, line in enumerate(lines) if line.outcome != "failed"][:count]
    for number in first:
        lines[number] = lines[number].model_copy(update=changes)
    return summarize(lines, PRICES)


def priced(input_per_million: float, output_per_million: float = 0.0) -> PriceTable:
    price = ModelPrice(input_per_million=input_per_million, output_per_million=output_per_million)
    return PRICES.model_copy(update={"prices": {"example-model": price}})


def agree(
    value: float | None = 0.5, codebook: Codebook = CODEBOOK, **changes: object
) -> VariableReliability:
    """The study's agreement of anna and ben, with another alpha and other fields. With other
    coders or another variable, every coder gives the first code of the variable each time."""
    record = study().coders
    fields = {name: changes.pop(name) for name in list(changes) if name in Agreement.model_fields}
    if changes.keys() & {"coders", "variable"}:
        first, *others = codebook.variable(changes.get("variable", record.variable)).codes
        coders = changes.get("coders", record.coders)
        given = {first: 1.0} | dict.fromkeys(others, 0.0)
        fields = {"coder_shares": dict.fromkeys(coders, given)} | fields
        changes = {"kappa": record.kappa if len(coders) == 2 else None} | changes
    alpha = record.alpha.model_copy(update={"value": value, **fields})
    changes["codebook_hash"] = codebook.content_hash()
    return record.model_copy(update={"alpha": alpha, **changes})


def coded(codebook: Codebook, **values: dict[str, list[str | None]]) -> Codes:
    """Codes of units 1, 2, 3 and so on: for each variable, each coder's values."""
    rows = [row for name, matrix in values.items() for row in matrix_rows(name, matrix)]
    return read_codes(codebook, rows)


def estimated(
    codebook: Codebook,
    *,
    gold: str | tuple[str, ...] = "anna",
    population: int = 60,
    sample: int = 30,
    values: dict[str, dict[str, dict[int, str | None]]] | None = None,
    **settings: object,
) -> CodebookPrevalence:
    """The prevalence of every code of a codebook. The model and the gold coders give the codes of
    each variable in turn, unit by unit. ``values`` replaces some: variable, coder, unit, code."""
    people = (gold,) if isinstance(gold, str) else gold
    matrices: dict[str, dict[str, list[str | None]]] = {}
    for variable in codebook.variables:
        codes = variable.codes
        matrix = {"model": [codes[n % len(codes)] for n in range(population)]}
        matrix |= {name: matrix["model"][:sample] for name in people}
        for coder, others in (values or {}).get(variable.name, {}).items():
            changed = list(matrix[coder])
            for unit, value in others.items():
                changed[unit - 1] = value
            matrix[coder] = changed
        matrices[variable.name] = matrix
    return codebook_prevalence(codebook, coded(codebook, **matrices), gold=list(people), **settings)


def strata_of(units: int, first: int) -> dict[str, str]:
    """The first units in one stratum, and the others in another."""
    return {str(n): "early" if n <= first else "late" for n in range(1, units + 1)}
