"""An invented study to write methods texts from, and helpers that change its records.

A model coded 2,000 comments from two sites, and anna and ben coded 200 of them. The codes are those
of the example in docs/prevalence.md. Every record is made by the package's own functions, with
fixed times, token counts, prices and seeds, so the texts are the same on every run.
"""

import json
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import cache
from pathlib import Path

import pytest

import reliacode
from helpers import EXAMPLES
from reliacode import (
    BackendError,
    Codebook,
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
    coding,
    load_codebook,
    read_codes,
    summarize,
    variable_prevalence,
    variable_reliability,
)

FORM, SEVERITY = "incivility_form", "severity"
CODEBOOK = load_codebook(EXAMPLES / "incivility.yaml")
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
