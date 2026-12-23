"""Every field of the records reaches the methods text or its supplement, or is on a list here
that says why it does not.

A field that a later version adds to a record fails this test until someone decides whether a
reader should see it."""

import re
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from typing import Any

import pytest
from pydantic import BaseModel

from methods_case import (
    CODEBOOK,
    NEWS,
    SEVERITY,
    answer,
    batch_run,
    frames,
    small,
    study,
)
from reliacode.methods import methods_text

CALLS = "the ledger's figures are printed"
GIVEN = "the codebook given has it, and the same hash"
IN_THE_HASH = "the prompt's hash covers it"
PRICES_DAY = "the day the prices were read is printed"
PRIVATE = "it is private"
TIMES = "the times of the answers are printed"
WORDS = "the text says it in its own words, which a test holds against the constant"

#: The fields that neither the text nor the supplement prints, and why.
LEFT_OUT = {
    "Agreement.coder_counts": "the shares are printed",
    "Agreement.coefficient": "the table's heading names it",
    "Agreement.pairable_values": "the units are printed",
    "Interval.defined_resamples": "a note gives it when some resamples have no value",
    "VariableReliability.method": WORDS,
    "CategoryPrevalence.gold_with_code": "a note gives it when it is low",
    "CategoryPrevalence.gold_without_code": "a note gives it when it is low",
    "CategoryPrevalence.tuned_weight": "a note gives it when another weight was used",
    "PrevalenceEstimate.standard_error": "the interval is printed",
    "VariablePrevalence.method": WORDS,
    "VariablePrevalence.type": "each code has its share, whatever the level of measurement",
    "ModelPrice.batch_discount": PRICES_DAY,
    "ModelPrice.cache_read_per_million": PRICES_DAY,
    "ModelPrice.cache_write_1h_per_million": PRICES_DAY,
    "ModelPrice.cache_write_5m_per_million": PRICES_DAY,
    "ModelPrice.input_per_million": PRICES_DAY,
    "ModelPrice.long_prompt_above": PRICES_DAY,
    "ModelPrice.long_prompt_price": PRICES_DAY,
    "ModelPrice.output_per_million": PRICES_DAY,
    "Totals.attempts": "the calls are printed, not the tries behind them",
    "Totals.calls_per_text": "it follows from the calls",
    "Totals.cost_per_text": "it follows from the cost",
    "Totals.input_tokens_per_text": "it follows from the tokens",
    "Totals.latency_seconds": "it says nothing about the codes",
    "Totals.output_tokens_per_text": "it follows from the tokens",
    "Totals.texts": "the run's units are printed",
    "BatchFailure.ask": "with a ledger, it tells which of its calls are the run's",
    "BatchFailure.batch_id": PRIVATE,
    "BatchFailure.custom_id": PRIVATE,
    "BatchFailure.error_type": "the reason is printed",
    "BatchFailure.unit": PRIVATE,
    "BatchFailure.variable": "the requests are counted by reason",
    "BatchInfo.ask": "the batches are counted",
    "BatchInfo.batch_id": PRIVATE,
    "BatchInfo.canceled": "the requests that failed are counted by reason",
    "BatchInfo.created_at": TIMES,
    "BatchInfo.ended_at": TIMES,
    "BatchInfo.errored": "the requests that failed are counted by reason",
    "BatchInfo.expired": "the requests that failed are counted by reason",
    "BatchInfo.requests": "the answers are counted",
    "BatchInfo.submitted_at": TIMES,
    "BatchInfo.succeeded": "the answers are counted",
    "BatchInfo.worst_case_cost": "the ledger's cost is what it did cost",
    "BatchInfo.worst_case_tokens": CALLS,
    "BatchRun.state": PRIVATE,
    "BatchRun.submitted": "it is about the last start of the run, not about the run",
    "CodingResult.answers": PRIVATE,
    "CodingResult.codebook_hash": "the run's is printed",
    "CodingResult.missing_reason": PRIVATE,
    "CodingResult.prompt_hash": "the run's prompts have it",
    "CodingRun.codebook_name": GIVEN,
    "CodingRun.codebook_version": GIVEN,
    "CodingRun.finished_at": TIMES,
    "CodingRun.started_at": TIMES,
    "Prompt.json_schema": IN_THE_HASH,
    "Response.attempts": "the answers are printed, not the tries behind them",
    "Response.cache_read_tokens": CALLS,
    "Response.cache_write_1h_tokens": CALLS,
    "Response.cache_write_tokens": CALLS,
    "Response.completion_tokens": CALLS,
    "Response.custom_id": PRIVATE,
    "Response.finish_reason": "an answer that was cut short is checked like any other",
    "Response.latency_seconds": "it says nothing about the codes",
    "Response.prompt_tokens": CALLS,
    "Response.reasoning_tokens": CALLS,
    "Response.request_id": PRIVATE,
    "Response.response_id": PRIVATE,
    "Response.system_fingerprint": "the name that the server gave the model is printed",
    "Response.text": PRIVATE,
    "Response.total_tokens": CALLS,
    "UnitPrompt.json_schema": IN_THE_HASH,
    "UnitPrompt.recipe": "the run's is printed",
    "UnitPrompt.recipe_version": IN_THE_HASH,
}

#: How to get to a value in a record: the names, keys and positions on the way.
Way = tuple[str | int, ...]


def leaves(value: Any, owner: str = "", path: Way = ()) -> Iterator[tuple[str, Way, Any]]:
    """Every value in a record, with the record and the field that hold it, and the way there."""
    if isinstance(value, BaseModel):
        for name in type(value).model_fields:
            field = f"{type(value).__name__}.{name}"
            yield from leaves(getattr(value, name), field, (*path, name))
    elif isinstance(value, dict) and value and owner != "RequestParameters.extra_body":
        for key, each in value.items():
            yield from leaves(each, owner, (*path, key))
    elif isinstance(value, tuple) and any(isinstance(each, BaseModel) for each in value):
        for position, each in enumerate(value):
            yield from leaves(each, owner, (*path, position))
    else:
        yield owner, path, value


def changed(record: Any, path: Way, value: Any) -> Any:
    """The record with another value at the end of the way."""
    if not path:
        return value
    first, *rest = path
    if isinstance(record, BaseModel):
        new = changed(getattr(record, first), tuple(rest), value)
        return record.model_copy(update={first: new})
    new = changed(record[first], tuple(rest), value)
    if isinstance(record, tuple):
        return (*record[:first], new, *record[first + 1 :])
    return record | {first: new}


#: Other values for the fields whose type does not say what else they could hold.
OTHERS: dict[str, Any] = {
    "Agreement.value": None,
    "BatchFailure.reason": "canceled",
    "CodingResult.code": None,
    "CategoryPrevalence.code": "none",
    "CategoryPrevalence.effective_gold_units": 5.0,
    "CategoryPrevalence.few_gold": ("stratum",),
    "CategoryPrevalence.model_weight": 0.123,
    "CategoryPrevalence.notes": ("Invented.",),
    "RequestParameters.extra_body": {"top_k": 1},
    "RequestParameters.max_tokens": 9,
    "RequestParameters.seed": 9,
    "RequestParameters.temperature": 0.9,
    "RequestParameters.thinking": {"type": "disabled"},
    "Totals.cache_read_tokens": 9,
    "Totals.cache_write_tokens": 9,
    "UnitPrompt.rules": {"An invented rule.": (SEVERITY,)},
    "VariablePrevalence.variable": SEVERITY,
    "VariableReliability.variable": SEVERITY,
}


def other(field: str, value: Any) -> Any:
    if field in OTHERS:
        return OTHERS[field]
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value * 3 + 0.123 if isinstance(value, float) else value + 1000
    if isinstance(value, (date, datetime)):
        return value + timedelta(days=400)
    return (*value, "invented") if isinstance(value, tuple) else "invented"


def printed(record: Any, codebook: Any, **inputs: Any) -> dict[str, bool]:
    """For each field of a record, whether another value in it changes the text or the
    supplement. A value that does not fit the other records or the codebook, and is refused,
    counts too."""
    name = next(name for name, each in inputs.items() if each is record)
    before = methods_text(codebook, **inputs)
    found: dict[str, bool] = {}
    for field, path, value in leaves(record):
        if found.get(field):
            continue
        new = changed(record, path, other(field, value))
        try:
            found[field] = methods_text(codebook, **inputs | {name: new}) != before
        except (KeyError, ValueError):
            found[field] = True
    return found


@pytest.fixture(scope="module")
def fields(tmp_path_factory: pytest.TempPathFactory) -> dict[str, bool]:
    of = study()
    ends = {"a1-t1": {"type": "expired"}}
    batches = batch_run(
        tmp_path_factory.mktemp("batches"),
        lambda custom_id, params: ends.get(custom_id, frames(custom_id, params)),
    )
    run = small(["Unclear.", answer("none"), answer("none")])
    ledger = of.ledger
    found: dict[str, bool] = {}
    for some in (
        printed(of.coders, CODEBOOK, reliability=of.coders),
        printed(of.prevalence, CODEBOOK, prevalence=of.prevalence),
        printed(ledger, CODEBOOK, ledger=ledger),
        printed(run, CODEBOOK, run=run),
        printed(batches, NEWS, run=batches),
    ):
        for field, reached in some.items():
            found[field] = found.get(field, False) or reached
    return found


def test_every_field_is_printed_or_left_out_for_a_reason(fields: dict[str, bool]) -> None:
    assert {field for field, reached in fields.items() if not reached} == {*LEFT_OUT}


def test_the_reasons_name_fields_that_exist(fields: dict[str, bool]) -> None:
    assert {*LEFT_OUT} <= {*fields}
    assert len(fields) > 120
    assert all(re.fullmatch(r"[a-z].*[a-z]", reason) for reason in LEFT_OUT.values())
