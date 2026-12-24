"""The supplement of a methods text: its tables, the notes behind the figures, the prompts and the
references.

Each part is there only when its record was given. The tables come in the order that
:class:`~reliacode._methods_facts.Tables` numbers them in, so the text can point to them.
"""

from collections.abc import Callable, Iterable, Sequence, Sized
from string import Formatter
from typing import Any, NamedTuple

from reliacode._markup import (
    DAGGER,
    LAMBDA,
    Block,
    Bullets,
    Code,
    Column,
    Given,
    Heading,
    Line,
    Link,
    Listing,
    Paragraph,
    Quoted,
    Table,
    Title,
    hundredths_for,
    joined,
    line,
)
from reliacode._methods_facts import (
    MOST_CODERS,
    MOST_MODELS,
    TEST_ENDPOINT,
    Coding,
    Comparison,
    Estimates,
    Names,
    Records,
    Settings,
    Tables,
    address,
    agreement,
    as_json,
    asked_for,
    between,
    bootstrap,
    coefficient,
    day,
    exact,
    failures,
    instant,
    level,
    listed,
    many,
    model_last,
    model_name,
    money,
    number,
    served,
    share,
    versions,
    weight,
)
from reliacode.backends import RequestParameters
from reliacode.coding import Prompt, UnitPrompt
from reliacode.ledger import UNKNOWN_MODEL, LedgerSummary, Totals
from reliacode.prevalence import PrevalenceEstimate, VariablePrevalence
from reliacode.reliability import MODEL_CODER, Agreement, VariableReliability

#: A row of a table: its cells.
_Row = tuple[Line, ...]
#: The least width of a coder's column, in hundredths of the line. All the coders of a table take
#: no more of the line than MOST_CODERS columns of this width.
_CODER = 11


def supplement(records: Records, tables: Tables, *, prompts: bool = True) -> list[Block]:
    """The supplement. Without ``prompts``, it says that they are not printed."""
    start: list[Block] = [Heading(("Methods supplement",), 1)]
    if records.scripted:
        start.append(Paragraph(("A test backend gave scripted answers, so no model was used.",)))
    return [
        *start,
        *_settings(records, tables),
        *_missing(records, tables),
        *_agreement(records, tables),
        *_prevalence(records, tables),
        *_calls(records, tables),
        *_notes(records, tables),
        *_prompts(records, tables, printed=prompts),
        *_references(records),
    ]


# The codebook, the model and the settings ------------------------------------------------------


def _settings(records: Records, tables: Tables) -> list[Block]:
    """What was coded, with which model and settings: one table for each set of settings, the
    first of them with what all requests share."""
    coding = records.coding
    rows = _codebook(records)
    groups: Sequence[Settings] = ()
    if coding is None:
        rows += _without_a_run(records)
    else:
        rows += _run(records.names, coding)
        groups = coding.groups
        if not groups:
            rows.append((("Model and settings",), ("not known, since the run holds no codes",)))
    title = "Codebook"
    if coding is not None or records.ledger is not None or records.estimates:
        title += ", model and settings"
    blocks: list[Block] = [Heading((title,))]
    for position in range(max(1, len(groups))):
        if position:
            title, rows = "Model and settings", []
        if len(groups) > 1:
            title += f" ({position + 1:,} of {len(groups):,})"
            rows.append((("Answers with the settings below",), _count(groups[position].answers)))
        if groups:
            rows += _sent(groups[position])
        if not position:
            rows += _versions(records)
        columns = (Column(("Item",), 0.32), Column(("Value",), 0.68))
        blocks.append(Table(tables.title("settings", position), (title,), columns, tuple(rows)))
    return blocks


def _count(things: Sized) -> Line:
    return (f"{len(things):,}",)


def _codebook(records: Records) -> list[_Row]:
    names, codebook = records.names, records.names.codebook
    title: Line = (Code(codebook.name),)
    if codebook.title is not None:
        title = (Quoted(codebook.title), " (", *title, ")")
    version: Line = ("not given",)
    if codebook.version is not None:
        version = (Given(codebook.version),)
    rows: list[_Row] = [
        (("Codebook",), title),
        (("Version of the codebook",), version),
        (("Hash of the codebook",), (Code(codebook.content_hash()),)),
    ]
    if coded := records.coded:
        every = f"{len(coded):,} of {len(codebook.variables):,}: "
        rows.append((("Variables coded",), (every, *listed(map(names.variable_in_full, coded)))))
    return rows


def _run(names: Names, coding: Coding) -> list[_Row]:
    """What all requests of the run share, and what came of them."""
    recipe = "one for each variable of a unit"
    if coding.run.recipe == "per_unit":
        recipe = "one for all the variables of a unit"
    rules = [
        (Quoted(rule), " (", *names.variables(variables), ")")
        for rule, variables in coding.rules.items()
    ]
    rows: list[_Row] = [
        (("Units",), names.count(coding.units)),
        (("Requests",), (f"{recipe} (recipe ", Code(coding.run.recipe), ")")),
        (("Rules across variables",), listed(rules) or ("none",)),
    ]
    for prompt in coding.run.prompts:
        which: Line = ()
        if len(coding.run.prompts) > 1:
            which = (" for ", *names.variables(asked_for(prompt)))
        rows.append((("Hash of the prompt", *which), (Code(prompt.hash),)))
    if times := [answer.created_at for answer in coding.answers]:
        first, every = len(coding.requests), len(times)
        asks = f"{every:,} ({first:,} to first asks, {every - first:,} to later asks)"
        rows += [
            (("First answer",), (instant(min(times)),)),
            (("Last answer",), (instant(max(times)),)),
            (("Answers",), (asks,)),
        ]
    if coding.batch is not None or coding.batch_ids:
        batches = coding.batch_ids if coding.batch is None else len(coding.batch.batches)
        rows.append((("Batches",), (f"{batches:,}, through the Message Batches API",)))
    if coding.unanswered:
        reasons = (f"{sum(coding.unanswered.values()):,}: ", *failures(coding.unanswered))
        rows.append((("Requests without a usable answer",), reasons))
    return rows


def _without_a_run(records: Records) -> list[_Row]:
    """What a ledger says of the model and the prompts, and that the settings are missing."""
    ledger = records.ledger
    if ledger is None:
        return [(("Model and settings",), ("not given",))] if records.estimates else []
    rows: list[_Row] = []
    if ledger.by_model:
        rows.append((("Model asked for",), listed(map(_model, ledger.by_model))))
    rows.append((("Settings",), ("not given",)))
    rows += [(("Hash of a prompt",), (Code(each),)) for each in ledger.prompt_hashes]
    if ledger.first_at is not None and ledger.last_at is not None:
        rows.append((("First call",), (instant(ledger.first_at),)))
        rows.append((("Last call",), (instant(ledger.last_at),)))
    return rows


def _model(name: str) -> Line:
    return (
        ("a model whose name was not recorded",) if name == UNKNOWN_MODEL else (model_name(name),)
    )


def _versions(records: Records) -> list[_Row]:
    rows: list[_Row] = []
    if computed := records.computed_with:
        rows.append((("Computed with reliacode",), versions(computed)))
    rows.append((("Supplement written with reliacode",), (Given(records.version),)))
    return rows


class _Setting(NamedTuple):
    """A setting of the requests, as the table gives it. Every field of
    :class:`~reliacode.RequestParameters` but the model and the server has one."""

    name: str
    value: Callable[[RequestParameters], Any]
    shown: Callable[[Any], Line]


_SETTINGS = (
    _Setting("Temperature", lambda p: p.temperature, lambda v: (exact(v),)),
    _Setting("Seed", lambda p: p.seed, lambda v: (str(v),)),
    _Setting("Limit on output tokens", lambda p: p.max_tokens, lambda v: (f"{v:,}",)),
    _Setting(
        "JSON Schema for the answer",
        lambda p: p.structured_output or None,
        lambda _: ("sent; it allows only the codes of the codebook",),
    ),
    _Setting("Effort", lambda p: p.effort, lambda v: (Code(v),)),
    _Setting("Thinking setting", lambda p: p.thinking, lambda v: (Code(as_json(v)),)),
    _Setting(
        "Prompt cache",
        lambda p: p.cache,
        lambda v: ("asked for, for the system message, with a time to live of ", Code(v)),
    ),
    _Setting("Extra request fields", lambda p: p.extra_body or None, lambda v: (Code(as_json(v)),)),
    _Setting("API version", lambda p: p.api_version, lambda v: (Given(v),)),
)


def _sent(group: Settings) -> list[_Row]:
    """The model, the server and every setting, with the ones that were not sent."""
    used = group.parameters
    if used.endpoint == TEST_ENDPOINT:
        return [(("Model",), ("none: a test backend gave scripted answers",))]
    names = [
        ("no name" if name is None else name, f" ({many(count, 'answer', 'answers')})")
        for name, count in served(group.answers).items()
    ]
    found = address(used.endpoint)
    server: Line = ("a local server",)
    if not found.web:
        server = ("a server whose endpoint is not a web address",)
    elif found.url is not None:
        server = (Given(found.url),)
    rows: list[_Row] = [
        (("Model asked for",), (model_name(used.model),)),
        (("Model named by the server",), listed(names)),
        (("Server",), server),
    ]
    for setting in _SETTINGS:
        value = setting.value(used)
        shown = ("not sent",) if value is None else setting.shown(value)
        rows.append(((setting.name,), shown))
    return rows


# Missing codes ---------------------------------------------------------------------------------


def _missing(records: Records, tables: Tables) -> list[Block]:
    coding = records.coding
    if coding is None:
        return []
    columns = (
        Column(("Variable",), 0.60),
        Column(("Results",), 0.20, right=True),
        Column(("Missing codes",), 0.20, right=True),
    )
    rows = [
        (
            records.names.variable_in_full(name),
            (f"{coding.codes[name]:,}",),
            (f"{coding.missing[name]:,}",),
        )
        for name in coding.variables
    ]
    title = ("Results for each variable, and how many of them have no usable code",)
    return [
        Heading(("Missing codes",)),
        Table(tables.title("missing"), title, columns, tuple(rows)),
    ]


# Agreement -------------------------------------------------------------------------------------


def _agreement(records: Records, tables: Tables) -> list[Block]:
    if not records.comparisons:
        return []
    sentences: list[Line] = [
        ("Alpha is Krippendorff's alpha (Hayes & Krippendorff, 2007; Krippendorff, 2011).",)
    ]
    if any(len(each.coders) == 2 for each in records.comparisons):
        sentences.append(("Kappa is Cohen's kappa (Cohen, 1960), which compares two coders.",))
    shares = "The share of a code is taken over the "
    others = " that the coder and at least one other of the coders compared have coded."
    sentences.append((shares, records.names.noun, others))
    blocks: list[Block] = [Heading(("Agreement between coders",)), Paragraph(joined(sentences))]
    for position, comparison in enumerate(records.comparisons):
        blocks += _compared(records, tables, position, comparison)
        blocks += _shares(records, tables, position, comparison)
    return blocks


def _who(records: Records, comparison: Comparison) -> Line:
    """Every coder compared, by name: "between anna and ben"."""
    start = "between " if len(comparison.coders) == 2 else "among "
    return (start, *records.names.coders(comparison.coders, records.models))


def _compared(
    records: Records, tables: Tables, position: int, comparison: Comparison
) -> list[Block]:
    """The coefficients of one comparison, a row for each variable, and how the intervals were
    made."""
    names = records.names
    kappa = len(comparison.coders) == 2
    widths = (0.24, 0.12, 0.10, 0.14, 0.20, 0.20) if kappa else (0.36, 0.14, 0.12, 0.16, 0.22)
    headings = ("Variable", "Level", "Units", "Percent agreement", "Alpha", "Kappa")
    columns = [
        Column((heading,), width, right=heading in ("Units", "Percent agreement"))
        for heading, width in zip(headings, widths, strict=False)
    ]
    rows: list[_Row] = []
    for result in comparison.results:
        alpha = result.alpha
        percent = "not defined"
        if alpha.percent_agreement is not None:
            percent = agreement(alpha.percent_agreement)
        row = (
            names.variable_in_full(result.variable),
            (result.type,),
            (f"{alpha.units:,}",),
            (percent,),
            _coefficient(alpha),
        )
        rows.append(row if result.kappa is None else (*row, _coefficient(result.kappa)))
    title = ("Agreement ", *_who(records, comparison))
    table = Table(tables.title("agreement", position), title, tuple(columns), tuple(rows))
    return [table, *_bootstrap(names, comparison.results)]


def _coefficient(figure: Agreement) -> Line:
    if figure.value is None:
        return ("not defined",)
    spread = "(no interval)" if figure.interval is None else bootstrap(figure.interval)
    return (f"{coefficient(figure.value)} {spread}",)


def _bootstrap(names: Names, results: Sequence[VariableReliability]) -> list[Block]:
    """The level of the intervals, the resamples and the seed: once when they are the same for
    all variables, and else for each."""
    ways: dict[str, list[str]] = {}
    for result in results:
        figures = [result.alpha] if result.kappa is None else [result.alpha, result.kappa]
        if any(figure.interval is not None for figure in figures):
            way = f"{level(result.confidence)}, {result.resamples:,} resamples, seed {result.seed}"
            ways.setdefault(way, []).append(result.variable)
    if not ways:
        return []
    start = ("The intervals in brackets are percentile bootstrap intervals over ", names.noun)
    if len(ways) == 1:
        return [Paragraph((*start, f" ({next(iter(ways))})."))]
    each = [(f"{way} for ", *names.variables(chosen)) for way, chosen in ways.items()]
    return [Paragraph((*start, ": ", *joined(each, "; "), "."))]


def _shares(records: Records, tables: Tables, position: int, comparison: Comparison) -> list[Block]:
    """How often each coder gave each code, with so many coders to a table."""
    names, results = records.names, comparison.results
    coders = model_last(comparison.coders, records.models)
    blocks: list[Block] = []
    for part, first in enumerate(range(0, len(coders), MOST_CODERS)):
        some = coders[first : first + MOST_CODERS]
        shown = [names.coders([coder], records.models) for coder in some]
        columns = _by_code(results, _coder_columns(shown))
        rows: list[_Row] = []
        for result in results:
            shares = result.alpha.coder_shares
            for start, code in _codes(names, result.variable, several=len(results) > 1):
                cells = [
                    (share(shares[coder][code]) if coder in shares else "no codes",)
                    for coder in some
                ]
                rows.append((*start, *cells))
        title = ("How often ", *listed(shown), " gave each code", *_of_one(names, results))
        number = tables.title(f"shares {position}", part)
        blocks.append(Table(number, title, columns, tuple(rows)))
    return blocks


def _coder_columns(shown: Sequence[Line]) -> list[Column]:
    """A column for each coder, wide enough for the longest part of the name that cannot break.
    Where the columns would take too much of the line together, the widest give way."""
    widths = [max(_CODER, hundredths_for(coder)) for coder in shown]
    while sum(widths) > _CODER * MOST_CODERS:
        widths[widths.index(max(widths))] -= 1
    return [
        Column((*coder, " (%)"), width / 100, right=True)
        for coder, width in zip(shown, widths, strict=True)
    ]


#: A result for one variable, of either kind.
_Result = VariableReliability | VariablePrevalence


def _of_one(names: Names, results: Sequence[_Result]) -> Line:
    """The variable, for the title of a table that is about one."""
    return (" of ", *names.variable(results[0].variable)) if len(results) == 1 else ()


def _by_code(results: Sequence[_Result], columns: Sequence[Column]) -> tuple[Column, ...]:
    """The columns of a table with a row for each code: the variable when there are several, the
    code, and then the figures. The first ones take the room that the figures leave."""
    left = 1 - sum(column.share for column in columns)
    if len(results) == 1:
        return (Column(("Code",), left), *columns)
    return (Column(("Variable",), 0.48 * left), Column(("Code",), 0.52 * left), *columns)


def _codes(names: Names, variable: str, *, several: bool) -> list[tuple[_Row, str]]:
    """The first cells of each code's row, and the code. The variable stands beside its first
    code."""
    found = []
    for place, code in enumerate(names.codebook.variable(variable).codes):
        which = () if place else names.variable_in_full(variable)
        shown = names.code_in_full(variable, code)
        found.append(((which, shown) if several else (shown,), code))
    return found


# Prevalence ------------------------------------------------------------------------------------


def _prevalence(records: Records, tables: Tables) -> list[Block]:
    if not records.estimates:
        return []
    noun = records.names.noun
    sentences: list[Line] = [
        (
            "PPI is prediction-powered inference (PPI++; Angelopoulos, Bates et al., 2023; "
            "Angelopoulos, Duchi & Zrnic, 2023), which corrects the model's codes by the gold "
            "codes.",
        ),
        ("Gold only is the estimate from the gold ", noun, " alone."),
        ("Model only is the share in the model's codes, with the model's errors.",),
        (f"The weight of the model's codes, {LAMBDA}, runs from 0 to 1.",),
        (
            *(
                "The effective number of gold units is how many gold ",
                noun,
                " alone would give an ",
            ),
            "interval as narrow as that of PPI.",
        ),
    ]
    if any(group.first.design == "stratified" for group in records.estimates):
        sentences.append(
            ("In a stratified sample, each stratum counts by its share (Fisch et al., 2024).",)
        )
    blocks: list[Block] = [Heading(("Prevalence",)), Paragraph(joined(sentences))]
    for position, group in enumerate(records.estimates):
        blocks += _estimates(records, tables, position, group)
        blocks.append(_units(records.names, tables, position, group))
        if group.first.design == "stratified":
            blocks.append(_strata(records.names, tables, position, group))
    return blocks


def _estimates(records: Records, tables: Tables, position: int, group: Estimates) -> list[Block]:
    """The estimates of one group, a row for each code, and what they rest on."""
    names, results = records.names, group.results
    several = len(results) > 1
    wide, narrow = (0.15, 0.10) if several else (0.18, 0.11)
    columns = (
        Column(("PPI (%)",), wide),
        Column(("Gold only (%)",), wide),
        Column(("Model only (%)",), narrow, right=True),
        Column((LAMBDA,), 0.11, right=True),
        Column(("Effective gold units",), 0.13, right=True),
    )
    rows: list[_Row] = []
    for result in results:
        by_code = {category.code: category for category in result.categories}
        for start, code in _codes(names, result.variable, several=several):
            found = by_code[code]
            if found.few_gold:
                start = (*start[:-1], (*start[-1], f" {DAGGER}"))
            effective = found.effective_gold_units
            cells = (
                _estimate(found.ppi),
                _estimate(found.classical),
                _or_not(found.model_only, share),
                _or_not(found.model_weight, weight),
                _or_not(effective, lambda value: number(value, 0, 0)),
            )
            rows.append((*start, *cells))
    title = ("Estimated share of each code", *_of_one(names, results))
    table = Table(
        tables.title("prevalence", position), title, _by_code(results, columns), tuple(rows)
    )
    blocks: list[Block] = [table, Paragraph(joined(_basis(names, group)))]
    if group.few:
        start = (f"{DAGGER} Few gold ", names.noun, " have this code or lack it, so its intervals")
        percent = level(group.first.confidence)
        end = f" may cover less than {percent}. The notes give the counts."
        blocks.append(Paragraph((*start, end)))
    return blocks


def _estimate(figure: PrevalenceEstimate) -> Line:
    if figure.value is None or figure.low is None or figure.high is None:
        return ("not defined",)
    return (f"{share(figure.value)} {between(share(figure.low), share(figure.high))}",)


def _or_not(value: float | None, shown: Callable[[float], str]) -> Line:
    return ("not defined",) if value is None else (shown(value),)


def _basis(names: Names, group: Estimates) -> list[Line]:
    """The kind of the intervals, the weight and the gold codes."""
    first = group.first
    given = first.categories[0].model_weight
    tuned = "was tuned for each code"
    if first.weighting == "fixed" and given is not None:
        tuned = f"was set to {weight(given)} for every code"
    sentences: list[Line] = [
        (f"The intervals in brackets are {level(first.confidence)} intervals, {first.interval}.",),
        (f"The weight {LAMBDA} {tuned}.",),
    ]
    if first.model != MODEL_CODER:
        sentences.append(("The model's codes are those of ", Given(first.model), "."))
    sentences.append(("The gold codes are those of ", *names.coders(first.gold), "."))
    if first.gold_rule is not None:
        sentences.append(("The rule for them was: ", Quoted(first.gold_rule), "."))
    return sentences


def _units(names: Names, tables: Tables, position: int, group: Estimates) -> Table:
    """The numbers of units that each variable's estimates rest on, and of those left out."""
    counts: tuple[tuple[str, Callable[[VariablePrevalence], int]], ...] = (
        ("With a model code", lambda each: each.population_units),
        ("Without a model code", lambda each: each.uncoded_units),
        ("Gold", lambda each: each.gold_units),
        ("Gold, coders differ", lambda each: each.split_units),
        ("Left out of gold, no gold code", lambda each: each.gold_missing_units),
        ("Left out of gold, no model code", lambda each: each.gold_uncoded_units),
    )
    columns = [Column((heading,), 0.12, right=True) for heading, _ in counts]
    rows = [
        (
            names.variable_in_full(result.variable),
            *((f"{count(result):,}",) for _, count in counts),
        )
        for result in group.results
    ]
    title = f"Numbers of units behind the estimates in {tables.number('prevalence', position)}"
    first = Column(("Variable",), 0.28)
    return Table(tables.title("units", position), (title,), (first, *columns), tuple(rows))


def _strata(names: Names, tables: Tables, position: int, group: Estimates) -> Table:
    """The strata of each variable's estimates."""
    results = group.results
    several = len(results) > 1
    columns = [
        Column((heading,), 0.16, right=True)
        for heading in ("With a model code", "Gold", "Share of the units (%)")
    ]
    first = (Column(("Stratum",), 0.52),)
    if several:
        first = (Column(("Variable",), 0.27), Column(("Stratum",), 0.25))
    rows: list[_Row] = []
    for result in results:
        for place, stratum in enumerate(result.strata):
            which = () if place else names.variable_in_full(result.variable)
            cells = (
                (Given(stratum.name),),
                (f"{stratum.population_units:,}",),
                (f"{stratum.gold_units:,}",),
                (share(stratum.share),),
            )
            rows.append((which, *cells) if several else cells)
    title = f"Strata behind the estimates in {tables.number('prevalence', position)}"
    return Table(tables.title("strata", position), (title,), (*first, *columns), tuple(rows))


# Calls, tokens and cost ------------------------------------------------------------------------


def _calls(records: Records, tables: Tables) -> list[Block]:
    """The calls by model, with so many models to a table, and all of them together."""
    ledger = records.ledger
    if ledger is None:
        return []
    blocks: list[Block] = [Heading(("Calls, tokens and cost",))]
    models = list(ledger.by_model.items())
    if not models:
        return [*blocks, Paragraph(("The ledger holds no calls.",))]
    for part, first in enumerate(range(0, len(models), MOST_MODELS)):
        groups = [(_model(name), totals) for name, totals in models[first : first + MOST_MODELS]]
        if len(models) > 1:
            groups.append((("All calls",), ledger.total))
        width = 0.20 if len(groups) <= 3 else 0.12
        columns = [Column(heading, width, right=True) for heading, _ in groups]
        rows = [(item, *(shown(totals) for _, totals in groups)) for item, shown in _items(ledger)]
        title = "Calls, tokens and cost"
        if len(models) > 1:
            title += " by model"
        item = Column(("Item",), 1 - width * len(groups))
        blocks.append(Table(tables.title("calls", part), (title,), (item, *columns), tuple(rows)))
    sums = "The tokens are summed over the calls whose server reported them. No prices were given, "
    sums += "so no cost is reported."
    if ledger.prices is not None:
        sums = "The tokens and the cost are summed over the calls that have them. The prices were "
        sums += f"read on {day(ledger.prices.read_on)}."
    return [*blocks, Paragraph((sums,))]


def _items(ledger: LedgerSummary) -> list[tuple[Line, Callable[[Totals], Line]]]:
    """The rows of the table of calls: the item, and how it is read from a group's totals."""

    def count(value: Callable[[Totals], int | None]) -> Callable[[Totals], Line]:
        def shown(totals: Totals) -> Line:
            found = value(totals)
            return ("not known",) if found is None else (f"{found:,}",)

        return shown

    rows: list[tuple[Line, Callable[[Totals], Line]]] = [
        (("Calls",), count(lambda each: each.calls)),
        (("Answer used",), count(lambda each: each.answered)),
        (("Answer not usable, asked again",), count(lambda each: each.asked_again)),
        (("Last answer not usable",), count(lambda each: each.missing)),
        (("No answer (failed calls)",), count(lambda each: each.failed)),
        (("Input tokens",), count(lambda each: each.input_tokens)),
    ]
    if ledger.total.cache_read_tokens is not None or ledger.total.cache_write_tokens is not None:
        rows += [
            (("Of these, read from a cache",), count(lambda each: each.cache_read_tokens)),
            (("Of these, written to a cache",), count(lambda each: each.cache_write_tokens)),
        ]
    rows += [
        (("Output tokens",), count(lambda each: each.output_tokens)),
        (("Calls without token counts",), count(lambda each: each.calls_without_tokens)),
    ]
    if ledger.prices is not None:
        currency = Given(ledger.prices.currency)
        rows += [
            (
                ("Cost (", currency, ")"),
                lambda each: ("not known",) if each.cost is None else (money(each.cost),),
            ),
            (("Calls without a cost",), count(lambda each: each.calls_without_cost)),
        ]
    return rows


# Notes -----------------------------------------------------------------------------------------


def _notes(records: Records, tables: Tables) -> list[Block]:
    """Every note and every reason for a figure that is not defined, in the records' own words."""
    names = records.names
    blocks: list[Block] = []

    def add(heading: Line, items: Iterable[Line]) -> None:
        if found := tuple(items):
            blocks.extend([Heading(heading, 3), Bullets(found)])

    for position, comparison in enumerate(records.comparisons):
        heading = (tables.title("agreement", position), ": agreement ", *_who(records, comparison))
        add(heading, (note for each in comparison.results for note in _on_agreement(names, each)))
    without: list[Line] = []
    for result in records.uncompared:
        coders = records.names.coders(result.coders, records.models)
        without += _on_agreement(names, result, (", ", *coders) if coders else ())
    add(("Variables without agreement figures",), without)
    for position, group in enumerate(records.estimates):
        heading = (tables.title("prevalence", position), ": prevalence")
        add(heading, _on_prevalence(names, group.results))
    if not blocks:
        return []
    start = "These are the notes that reliacode keeps with its figures, word for word. The pages "
    end = "they name are in its documentation."
    return [Heading(("Notes",)), Paragraph((f"{start}{end}",)), *blocks]


def _note(about: Line, notes: Iterable[str | None]) -> list[Line]:
    """The notes on one thing, as one item of a list."""
    found = " ".join(note for note in notes if note)
    return [(*about, ": ", Given(found))] if found else []


def _on_agreement(names: Names, result: VariableReliability, who: Line = ()) -> list[Line]:
    about = (*names.variable_in_full(result.variable), *who)
    found = _note(about, result.notes)
    for name, figure in (("alpha", result.alpha), ("kappa", result.kappa)):
        if figure is not None:
            found += _note((*about, f", {name}"), (figure.reason, *figure.notes))
    return found


def _on_prevalence(names: Names, results: Sequence[VariablePrevalence]) -> list[Line]:
    found: list[Line] = []
    for result in results:
        variable = names.variable_in_full(result.variable)
        # The codes of a variable without estimates all have the same reason.
        reasons = dict.fromkeys(
            figure.reason
            for category in result.categories
            for figure in (category.ppi, category.classical)
        )
        found += _note(variable, (*reasons, *result.notes))
        for category in result.categories:
            code = names.code_in_full(result.variable, category.code)
            about = line(code, " of ", variable) if len(results) > 1 else code
            found += _note(about, category.notes)
    return found


# Prompts ---------------------------------------------------------------------------------------

#: What the names in braces stand for in reliacode's templates.
_PLACEHOLDERS = {
    "text": "the text to code",
    "problem": "what was wrong with the answer",
    "problems": "what was wrong with the answer",
    "codes": "the codes of the variable",
    "names": "the names of the variables",
}


def _prompts(records: Records, tables: Tables, *, printed: bool) -> list[Block]:
    """The messages in full, as the model gets them. A message that is the same for several
    prompts is printed once."""
    coding = records.coding
    if coding is None:
        return []
    start = Heading(("Prompts",))
    if not printed:
        table = tables.number("settings")
        where = f"The prompts are not printed here. {table} gives their hashes."
        if len(coding.run.prompts) == 1:
            where = f"The prompt is not printed here. {table} gives its hash."
        return [start, Paragraph((where,))]
    messages: tuple[tuple[str, Callable[[Prompt | UnitPrompt], str]], ...] = (
        ("System message", lambda prompt: prompt.system),
        ("User message", lambda prompt: _filled(prompt.user_template)),
        ("Second ask, after an answer that could not be used", _second_ask),
    )
    blocks: list[Block] = []
    for title, message in messages:
        texts: dict[str, list[str]] = {}
        for prompt in coding.run.prompts:
            texts.setdefault(message(prompt), []).extend(asked_for(prompt))
        for text, variables in texts.items():
            which = (" for ", *records.names.variables(variables)) if len(texts) > 1 else ()
            blocks += [Heading((title, *which), 3), Listing(text)]
    return [start, *_explained(coding.run.prompts), *blocks]


def _second_ask(prompt: Prompt | UnitPrompt) -> str:
    return _filled(prompt.retry_template)


def _filled(template: str) -> str:
    """A template as it reaches the model: a doubled brace is one brace. What is filled in for
    each text stays a name in braces."""
    return "".join(
        literal + ("" if name is None else f"{{{name}}}")
        for literal, name, _, _ in Formatter().parse(template)
    )


def _explained(prompts: Sequence[Prompt | UnitPrompt]) -> list[Block]:
    """What the names in braces stand for."""
    found: dict[str, None] = {}
    for prompt in prompts:
        for template in (prompt.user_template, prompt.retry_template):
            found |= {name: None for _, name, _, _ in Formatter().parse(template) if name}
    shown: list[Line] = []
    for name in found:
        if name in _PLACEHOLDERS:
            stands = "for" if shown else "stands for"
            shown.append((Code(f"{{{name}}}"), f" {stands} {_PLACEHOLDERS[name]}"))
    return [Paragraph(("In these messages, ", *listed(shown), "."))] if shown else []


# References ------------------------------------------------------------------------------------

#: The references as the pages of the documentation give them, word for word.
_PPI = (
    (
        "Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T. (2023). "
        "Prediction-powered inference. ",
        Title("Science, 382"),
        "(6671), 669-674. ",
        Link("https://doi.org/10.1126/science.adi6000"),
    ),
    (
        "Angelopoulos, A. N., Duchi, J. C., & Zrnic, T. (2023). ",
        Title("PPI++: Efficient prediction-powered inference"),
        " (arXiv:2311.01453). arXiv. ",
        Link("https://doi.org/10.48550/arXiv.2311.01453"),
    ),
)
_KAPPA = (
    "Cohen, J. (1960). A coefficient of agreement for nominal scales. ",
    Title("Educational and Psychological Measurement, 20"),
    "(1), 37-46. ",
    Link("https://doi.org/10.1177/001316446002000104"),
)
_STRATIFIED = (
    "Fisch, A., Maynez, J., Hofer, R. A., Dhingra, B., Globerson, A., & Cohen, W. W. (2024). "
    "Stratified prediction-powered inference for effective hybrid evaluation of language models. "
    "In ",
    Title("Advances in Neural Information Processing Systems 37"),
    " (pp. 111489-111514). ",
    Link("https://doi.org/10.52202/079017-3541"),
)
_ALPHA = (
    (
        "Hayes, A. F., & Krippendorff, K. (2007). Answering the call for a standard reliability "
        "measure for coding data. ",
        Title("Communication Methods and Measures, 1"),
        "(1), 77-89. ",
        Link("https://doi.org/10.1080/19312450709336664"),
    ),
    (
        "Krippendorff, K. (2011). ",
        Title("Computing Krippendorff's alpha-reliability"),
        ". Annenberg School for Communication, University of Pennsylvania. ",
        Link(
            "https://www.asc.upenn.edu/sites/default/files/2021-03/"
            "Computing%20Krippendorff%27s%20Alpha-Reliability.pdf"
        ),
    ),
)


def _references(records: Records) -> list[Block]:
    """The references of the methods used, in alphabetical order."""
    found: list[Line] = []
    if records.estimates:
        found += _PPI
    if any(len(each.coders) == 2 for each in records.comparisons):
        found.append(_KAPPA)
    if any(group.first.design == "stratified" for group in records.estimates):
        found.append(_STRATIFIED)
    if records.comparisons:
        found += _ALPHA
    return [Heading(("References",)), Bullets(tuple(found), ragged=True)] if found else []
