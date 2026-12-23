"""A methods text from the records: what was coded, and how.

:func:`methods_text` reads what the other modules recorded and writes it as a short text.
It computes nothing: every figure is a record's own, rounded for print. It claims nothing that no
record holds, and it says what is missing.
"""

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict

from reliacode._markup import latex, markdown
from reliacode._methods_facts import (
    Coding,
    Names,
    Records,
    Tables,
    as_json,
    words,
)
from reliacode._methods_text import paragraphs
from reliacode.batches import BatchRun
from reliacode.codebook import Codebook
from reliacode.coding import CodingRun
from reliacode.errors import describe
from reliacode.ledger import UNKNOWN_MODEL, Ledger, LedgerSummary


class MethodsText(BaseModel):
    """What :func:`methods_text` wrote, in Markdown and in LaTeX. Both say the same words.

    Attributes:
        text_markdown, text_latex: the methods text.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    text_markdown: str
    text_latex: str


def methods_text(
    codebook: Codebook,
    *,
    run: CodingRun | BatchRun | None = None,
    ledger: LedgerSummary | None = None,
    units: str = "units",
) -> MethodsText:
    """Write a methods text from reliacode's records.

    Args:
        codebook: the codebook that every record was made with.
        run: what :func:`reliacode.code` or :func:`reliacode.code_in_batches` returned.
        ledger: the summary of the run's ledger, as in ``ledger=ledger.summary()``.
        units: the plural noun for what was coded, such as ``"comments"``.

    Raises:
        TypeError: an argument is not as described.
        ValueError: nothing was given to write from, or a record does not belong with the others:
            it was made with another codebook, or the ledger also holds the calls of another run.
    """
    from reliacode import __version__  # here, because the package imports this module

    if not isinstance(codebook, Codebook):
        raise TypeError(
            'codebook should be a codebook loaded with reliacode.load_codebook("file.yaml").'
        )
    if run is None and ledger is None:
        raise ValueError(
            "There is nothing to write from. Give at least one of run= and ledger=, such as "
            "methods_text(codebook, run=run, ledger=ledger.summary())."
        )
    _check_run(codebook, run)
    _check_ledger(codebook, ledger, run)
    records = Records(
        names=Names(codebook, _checked_units(units)),
        coding=None if run is None else Coding.of(run),
        ledger=ledger,
        version=__version__,
    )
    text = paragraphs(records, Tables(records))
    return MethodsText(text_markdown=markdown(text), text_latex=latex(text))


# What is refused -------------------------------------------------------------------------------


def _kind(value: object) -> str:
    """What was given instead, for a message. A record is named by its type alone, because its
    own description would print what it holds, such as a model's answers."""
    if value is None or isinstance(value, (bool, int, float, str, list, tuple, Mapping)):
        return describe(value)
    return f"an object of the type {type(value).__name__}"


def _checked_units(units: object) -> str:
    example = 'the plural noun for what was coded, such as units="comments"'
    if not isinstance(units, str):
        raise TypeError(f"units should be {example}, but it is {_kind(units)}.")
    if not units.strip():
        raise ValueError(f"units is empty. Give {example}, or leave it out.")
    if units.splitlines() != [units]:
        raise ValueError(f"units has a line break. Give {example}.")
    return units.strip()


def _check_codebook(codebook: Codebook, found: str, what: str) -> None:
    expected = codebook.content_hash()
    if found != expected:
        raise ValueError(
            f"{what} was made with another codebook ({found}) than the one given ({expected}). "
            "Give the codebook it was made with, or make it again with this one."
        )


def _check_run(codebook: Codebook, run: object) -> None:
    if run is None:
        return
    if not isinstance(run, (CodingRun, BatchRun)):
        more = isinstance(run, (list, tuple, Mapping))
        several = " For several runs, write a text for each." if more else ""
        raise TypeError(
            "run should be what reliacode.code() or reliacode.code_in_batches() returned, but it "
            f"is {_kind(run)}.{several}"
        )
    coded = run.run if isinstance(run, BatchRun) else run
    _check_codebook(codebook, coded.codebook_hash, "The run")


def _check_ledger(codebook: Codebook, ledger: object, run: CodingRun | BatchRun | None) -> None:
    """Refuse a ledger that holds other calls than the run's: its tokens and its cost would be
    reported as this run's."""
    if ledger is None:
        return
    if isinstance(ledger, Ledger):
        raise TypeError(
            "ledger should be the ledger's summary, not the ledger itself. Write "
            "ledger=ledger.summary()."
        )
    if not isinstance(ledger, LedgerSummary):
        raise TypeError(
            f"ledger should be the summary of a ledger, but it is {_kind(ledger)}. Write "
            'ledger=ledger.summary(), or, for a ledger file, ledger=summarize(read_ledger("'
            'ledger.jsonl"), prices).'
        )
    expected = codebook.content_hash()
    if ledger.codebook_hashes and expected not in ledger.codebook_hashes:
        raise ValueError(
            f"The ledger holds no calls for the codebook given ({expected}). Its calls are for "
            f"another codebook ({words(ledger.codebook_hashes)}). Give the run's own ledger."
        )
    others: list[str] = []
    keep: list[str] = []
    if len(ledger.codebook_hashes) > 1:
        others.append(f"calls for another codebook than the one given ({expected})")
        keep.append("line.codebook_hash == codebook.content_hash()")
    if run is not None:
        name = "run.run" if isinstance(run, BatchRun) else "run"
        coding = Coding.of(run)
        hashes = {prompt.hash for prompt in coding.run.prompts}
        if ledger.prompt_hashes and not hashes & {*ledger.prompt_hashes}:
            raise ValueError(
                "The ledger holds no calls with the run's prompts, so it is not the run's ledger. "
                "Give the ledger that was passed to code() or code_in_batches() as ledger=."
            )
        if not hashes >= {*ledger.prompt_hashes}:
            others.append("calls with prompts that are not the run's")
            keep.append(f"line.prompt_hash in {{prompt.hash for prompt in {name}.prompts}}")
        models = {
            answer.parameters.model or answer.model or UNKNOWN_MODEL for answer in coding.answers
        }
        answered = {name for name, each in ledger.by_model.items() if each.calls > each.failed}
        if models and not models >= answered:
            others.append("answered calls to a model that the run did not ask for")
            listed = ", ".join(as_json(model) for model in sorted(models))
            keep.append(f"line.model in {{{listed}}}")
    if not others:
        return
    conditions = "\n    and ".join(keep)
    raise ValueError(
        f"The ledger also holds {words(others)}, so its tokens and cost are not this run's alone. "
        "Summarize only the right lines, with the prices you use:\n\n"
        "lines = [\n"
        "    line\n"
        '    for line in read_ledger("ledger.jsonl")\n'
        f"    if {conditions}\n"
        "]\n"
        "ledger = summarize(lines, prices)"
    )
