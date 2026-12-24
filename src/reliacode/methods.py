"""A methods text from the records: what was coded and how, how far the coders agree, and how the
prevalence of each code was estimated.

:func:`methods_text` reads what the other modules recorded and writes up to three short paragraphs,
and a supplement with the tables, the notes and the prompts behind them. It computes nothing:
every figure is a record's own, rounded for print. It claims nothing that no record holds, and it
says what is missing.
"""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from reliacode._markup import latex, markdown
from reliacode._methods_facts import (
    Coding,
    Names,
    Records,
    Tables,
    as_json,
    comparisons,
    estimates,
    words,
)
from reliacode._methods_supplement import supplement
from reliacode._methods_text import paragraphs, still_to_write
from reliacode.batches import BatchRun
from reliacode.codebook import Codebook
from reliacode.coding import CodingRun
from reliacode.errors import describe
from reliacode.ledger import UNKNOWN_MODEL, Ledger, LedgerSummary
from reliacode.prevalence import CodebookPrevalence, VariablePrevalence
from reliacode.reliability import CodebookReliability, VariableReliability, _and

#: The results that can be given alone or in a list.
_Reliability = CodebookReliability | VariableReliability
_Prevalence = CodebookPrevalence | VariablePrevalence

#: The first line of a supplement in LaTeX.
_PACKAGES = r"This supplement needs \usepackage{longtable} and \usepackage{booktabs}."
#: The format of a file, by the end of its name.
_FORMATS = {".md": "markdown", ".tex": "latex"}


class MethodsText(BaseModel):
    """What :func:`methods_text` wrote, in Markdown and in LaTeX. Both say the same words.

    Attributes:
        text_markdown: the methods text in Markdown, up to three paragraphs.
        text_latex: the same text in LaTeX. It needs no package.
        supplement_markdown: the supplement in Markdown. It holds the settings, the missing codes,
            the agreement, the prevalence and the calls in tables, then every note behind the
            figures, the prompts and the references.
        supplement_latex: the same supplement in LaTeX. It needs the packages longtable and
            booktabs, as its first line says.
        still_to_write: what a reader needs and no record holds, such as how the units were
            chosen. These points are for the author, so they are not in the text.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    text_markdown: str
    text_latex: str
    supplement_markdown: str
    supplement_latex: str
    still_to_write: tuple[str, ...]

    def save(
        self, text: str | os.PathLike[str], supplement: str | os.PathLike[str] | None = None
    ) -> None:
        """Write the text to a file and, if a file is named for it, the supplement to another.

        The end of a file's name picks its format: ``.md`` for Markdown, ``.tex`` for LaTeX. A
        file that exists is replaced, so make your own changes in a copy.

        Args:
            text: the file for the text, such as ``"methods.md"``.
            supplement: the file for the supplement, such as ``"supplement.md"``. By default, the
                supplement is not written.

        Raises:
            TypeError: a file's name is not text or a path.
            ValueError: a file's name ends in something else, or both have the same name.
        """
        files = {"text": _checked_file(text, "text")}
        if supplement is not None:
            files["supplement"] = _checked_file(supplement, "supplement")
            if files["text"].resolve() == files["supplement"].resolve():
                raise ValueError(
                    f'text and supplement are both "{supplement}". Give each a file of its own.'
                )
        for what, path in files.items():
            written = getattr(self, f"{what}_{_FORMATS[path.suffix.lower()]}")
            path.write_text(written, encoding="utf-8", newline="\n")


def methods_text(
    codebook: Codebook,
    *,
    run: CodingRun | BatchRun | None = None,
    ledger: LedgerSummary | None = None,
    reliability: _Reliability | Sequence[_Reliability] | None = None,
    prevalence: _Prevalence | Sequence[_Prevalence] | None = None,
    units: str = "units",
    prompts: bool = True,
) -> MethodsText:
    """Write a methods text and its supplement from reliacode's records.

    Args:
        codebook: the codebook that every record was made with.
        run: what :func:`reliacode.code` or :func:`reliacode.code_in_batches` returned.
        ledger: the summary of the run's ledger, as in ``ledger=ledger.summary()``.
        reliability: a result of :func:`reliacode.variable_reliability` or
            :func:`reliacode.codebook_reliability`, or a list of them, such as the coders with
            each other and the model with a coder.
        prevalence: a result of :func:`reliacode.variable_prevalence` or
            :func:`reliacode.codebook_prevalence`, or a list of them.
        units: the plural noun for what was coded, such as ``"comments"``.
        prompts: ``False`` leaves the prompts out of the supplement, which then says so.

    Raises:
        TypeError: an argument is not as described.
        ValueError: nothing was given to write from, a list of results is empty, or a record does
            not belong with the others: it was made with another codebook, or the ledger also holds
            the calls of another run.

    Example:
        >>> methods = reliacode.methods_text(
        ...     codebook, units="comments", run=run, ledger=ledger.summary(), reliability=people
        ... )
        >>> print(methods.text_markdown[:41], "...")
        The model `granite4:3b` coded 12 comments ...
        >>> methods.save("methods.tex", "supplement.tex")
        >>> print(methods.still_to_write[-1])
        Funding and competing interests.
    """
    from reliacode import __version__  # here, because the package imports this module

    if not isinstance(codebook, Codebook):
        raise TypeError(
            'codebook should be a codebook loaded with reliacode.load_codebook("file.yaml").'
        )
    if run is None and ledger is None and reliability is None and prevalence is None:
        raise ValueError(
            "There is nothing to write from. Give at least one of run=, ledger=, reliability= and "
            "prevalence=, such as methods_text(codebook, run=run, ledger=ledger.summary())."
        )
    if not isinstance(prompts, bool):
        raise TypeError(
            "prompts should be True, to print the prompts in the supplement, or False, but it is "
            f"{_kind(prompts)}."
        )
    _check_run(codebook, run)
    _check_ledger(codebook, ledger, run)
    agreement = _agreement_results(codebook, reliability)
    shares = _prevalence_results(codebook, prevalence)
    records = Records(
        names=Names(codebook, _checked_units(units)),
        coding=None if run is None else Coding.of(run),
        ledger=ledger,
        comparisons=comparisons(each for each in agreement if each.alpha.units),
        uncompared=tuple(each for each in agreement if not each.alpha.units),
        estimates=estimates(shares),
        version=__version__,
    )
    tables = Tables(records)
    text = paragraphs(records, tables)
    more = supplement(records, tables, prompts=prompts)
    return MethodsText(
        text_markdown=markdown(text),
        text_latex=latex(text),
        supplement_markdown=markdown(more),
        supplement_latex=latex(more, comments=[_PACKAGES]),
        still_to_write=still_to_write(records),
    )


# What is refused -------------------------------------------------------------------------------


def _kind(value: object) -> str:
    """What was given instead, for a message. A record is named by its type alone, because its
    own description would print what it holds, such as a model's answers."""
    if value is None or isinstance(value, (bool, int, float, str, list, tuple, Mapping)):
        return describe(value)
    return f"an object of the type {type(value).__name__}"


def _checked_file(given: object, what: str) -> Path:
    if not isinstance(given, (str, os.PathLike)):
        raise TypeError(
            f'{what} should be the name of a file, such as "{what}.md", but it is {_kind(given)}.'
        )
    path = Path(given)
    if path.suffix.lower() not in _FORMATS:
        raise ValueError(
            f'{what} is "{given}", but the end of the file\'s name picks the format: .md for '
            "Markdown or .tex for LaTeX."
        )
    return path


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


def _agreement_results(codebook: Codebook, given: object) -> list[VariableReliability]:
    found: list[VariableReliability] = []
    for each in _listed("reliability", given):
        if isinstance(each, CodebookReliability):
            results = each.variables
        elif isinstance(each, VariableReliability):
            results = (each,)
        else:
            raise _not_a_result("reliability", each, given)
        for result in results:
            coders = f" (coders: {_and(result.coders)})" if result.coders else ""
            what = f'The agreement result for "{result.variable}"{coders}'
            _check_codebook(codebook, result.codebook_hash, what)
            if result not in found:
                found.append(result)
    return found


def _prevalence_results(codebook: Codebook, given: object) -> list[VariablePrevalence]:
    found: list[VariablePrevalence] = []
    for each in _listed("prevalence", given):
        if isinstance(each, CodebookPrevalence):
            results = each.variables
        elif isinstance(each, VariablePrevalence):
            results = (each,)
        else:
            raise _not_a_result("prevalence", each, given)
        for result in results:
            what = f'The prevalence result for "{result.variable}"'
            _check_codebook(codebook, result.codebook_hash, what)
            if any(category.few_gold is None for category in result.categories):
                raise ValueError(
                    f"{what} was saved before reliacode recorded which codes have few gold units, "
                    "so the text could not name the codes whose intervals may be too narrow. Make "
                    "the result again with reliacode.variable_prevalence() or "
                    "reliacode.codebook_prevalence()."
                )
            if result not in found:
                found.append(result)
    return found


def _listed(name: str, given: object) -> list[object]:
    """One result, or a list of them, as a list. An empty list is refused: whoever gave it had
    results in mind, and the text would say that there are none."""
    if given is None:
        return []
    if not isinstance(given, (list, tuple)):
        return [given]
    if not given:
        raise ValueError(
            f"{name} is an empty list. Give a result of reliacode.variable_{name}() or "
            f"reliacode.codebook_{name}(), or leave it out."
        )
    return list(given)


def _not_a_result(name: str, wrong: object, given: object) -> TypeError:
    one = "it is" if wrong is given else "one of them is"
    return TypeError(
        f"{name} should be a result of reliacode.variable_{name}() or "
        f"reliacode.codebook_{name}(), or a list of them, but {one} {_kind(wrong)}."
    )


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
