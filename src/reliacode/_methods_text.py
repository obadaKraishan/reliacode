"""The sentences of a methods text: up to three paragraphs, on the coding, the agreement and the
prevalence. And, apart from them, the points that the author still has to write.

Each sentence is built from what the records hold. What they do not hold is never said (that
coders worked independently, or that a sample was random), and what is missing is stated.
"""

from collections.abc import Callable, Collection, Sequence
from typing import Any, NamedTuple

from reliacode._markup import (
    LAMBDA,
    Code,
    Given,
    Line,
    Paragraph,
    Quoted,
    joined,
    line,
    one_line,
)
from reliacode._methods_facts import (
    MOST_CODERS,
    MOST_VARIABLES,
    TEST_ENDPOINT,
    Coding,
    Comparison,
    Estimates,
    Names,
    Records,
    Tables,
    address,
    agreement,
    as_json,
    asked_for,
    bootstrap,
    called_for,
    coefficient,
    comparisons,
    day,
    days,
    equals,
    exact,
    failures,
    level,
    listed,
    many,
    model_name,
    money,
    served,
    short_hash,
    starting,
    versions,
    weight,
    words,
)
from reliacode.backends import RequestParameters, Response
from reliacode.ledger import UNKNOWN_MODEL, LedgerSummary, Totals
from reliacode.prevalence import FEW, FEW_IN_STRATUM, LARGE_SHARE, VariablePrevalence
from reliacode.reliability import MODEL_CODER, VariableReliability

#: How many codes the sentence on low coverage names. Above it, the sentence gives their number,
#: and the table marks each one.
MOST_CODES = 10
#: A setting written as JSON stands in the text up to this length, and else in the supplement.
_LONGEST_SETTING = 80


def paragraphs(records: Records, tables: Tables) -> list[Paragraph]:
    """The text, with the version of reliacode at its end."""
    parts = [
        _coding(records, tables),
        _agreement(records, tables),
        _prevalence(records, tables),
    ]
    written = [sentences for sentences in parts if sentences]
    written[-1].append(_closing(records))
    return [Paragraph(joined(sentences)) for sentences in written]


def _closing(records: Records) -> Line:
    if computed := records.computed_with:
        return ("Computed with reliacode ", *versions(computed), ".")
    # A ledger's summary does not say which version recorded the calls.
    return ("Reported with reliacode ", Given(records.version), ".")


# Coding ----------------------------------------------------------------------------------------


def _coding(records: Records, tables: Tables) -> list[Line]:
    if records.coding is not None:
        sentences = _run(records, records.coding, tables)
        if records.ledger is None:
            sentences.append(("The numbers of calls and tokens and the cost were not given.",))
        else:
            sentences += _use(records, records.ledger)
        return sentences
    if records.ledger is not None:
        return [
            _calls(records, records.ledger, tables),
            *_use(records, records.ledger),
            ("The model's settings were not given.",),
        ]
    codes: Line = ("The codes come from ", *_codebook(records.names), ".")
    if records.estimates:
        return [codes, ("The model and its settings were not given.",)]
    return [codes]


def _codebook(names: Names) -> Line:
    codebook = names.codebook
    version: Line = ("no version given",)
    if codebook.version is not None:
        version = ("version ", Given(codebook.version))
    title = Quoted(codebook.title or codebook.name)
    return ("the codebook ", title, " (", *version, ", ", short_hash(codebook.content_hash()), ")")


def _of_the_codebook(names: Names, variables: Sequence[str]) -> Line:
    """How many of the codebook's variables were coded: "the 2 variables of the codebook ..."."""
    chosen, every = len(variables), len(names.codebook.variables)
    if chosen < every:
        which = f"{chosen:,} of the {every:,} variables of "
    else:
        which = "the one variable of " if every == 1 else f"the {every:,} variables of "
    return (which, *_codebook(names))


def _run(records: Records, coding: Coding, tables: Tables) -> list[Line]:
    """What was coded, by which model, how it was asked, and what came of the answers."""
    names = records.names
    if not coding.run.results:
        nothing = ("The run holds no codes for ", *_codebook(names))
        return [
            (*nothing, ", so its model and settings are not known."),
            *_unanswered(coding),
        ]
    done = names.count(coding.units)
    times = [answer.created_at for answer in coding.answers]
    when = f" {days(min(times), max(times))} (UTC)"
    what = _of_the_codebook(names, coding.variables)
    sentences: list[Line] = []
    if records.scripted:
        start = ("A test backend gave scripted answers for ", *done, " and ", *what, when)
        sentences.append((*start, ", so no model was used."))
    else:
        sentences.append((*_models(coding, tables), " coded ", *done, " for ", *what, when, "."))
        if coding.scripted:
            some = f"{starting(coding.scripted)} of the {len(coding.answers):,} answers"
            kind = "is a scripted answer" if coding.scripted == 1 else "are scripted answers"
            sentences.append((f"{some} {kind} from a test backend, not a model's.",))
    if len({coding.codes[name] for name in coding.variables}) > 1:
        counts = {name: coding.codes[name] for name in coding.variables}
        start = ("The number of ", names.noun, " with a result differs by variable: ")
        sentences.append((*start, *names.each(counts), "."))
    return [
        *sentences,
        *_requests(records, coding, tables),
        *_batches(coding),
        *_unanswered(coding),
        _checked(records, coding),
    ]


def _models(coding: Coding, tables: Tables) -> Line:
    """The model as asked for and as the server named it, as the subject of a sentence."""
    if len(coding.models) == 1:
        ((asked, answers),) = coding.models.items()
        return ("The model ", *_named(asked, answers, tables))
    if len(coding.models) > MOST_VARIABLES:
        return (f"{starting(len(coding.models))} models ({tables.every('settings')})",)
    shown = []
    for asked, answers in coding.models.items():
        others = [name for name in served(answers) if name not in (model_name(asked), None)]
        named: Line = ()
        if others:
            named = (", named ", *listed((name,) for name in others), " by the server")
        shown.append(
            (model_name(asked), f" ({many(len(answers), 'answer', 'answers')}", *named, ")")
        )
    return ("The models ", *listed(shown))


def _named(asked: str, answers: Sequence[Response], tables: Tables) -> Line:
    model = model_name(asked)
    names = served(answers)
    if set(names) == {model}:
        return (model,)
    if set(names) == {None}:
        return (model, ", whose name the server did not return,")
    unnamed = names.pop(None, 0)
    if len(names) > MOST_VARIABLES:
        return (
            model,
            f", which the server gave {len(names):,} names ({tables.every('settings')}),",
        )
    if len(names) == 1 and not unnamed:
        return (model, ", which the server named ", *names, ",")
    shown = []
    for name, count in names.items():
        answered = f"{count:,}" if shown else many(count, "answer", "answers")
        shown.append((name, f" in {answered}"))
    left = f" and left unnamed in {unnamed:,}" if unnamed else ""
    return line(model, ", which the server named ", listed(shown), left, ",")


# The settings of the requests


class _Setting(NamedTuple):
    """A setting that the text gives when it was sent."""

    #: Its name, for a setting that differs between requests.
    name: str
    #: Its value, or ``None`` when it was not sent.
    value: Callable[[RequestParameters], Any]
    #: How a sentence gives the value.
    shown: Callable[[Any], Line]


def _as_code(name: str, value: object) -> Line:
    """A setting whose value is JSON, or where to find it when it is long."""
    shown = as_json(value)
    if len(shown) > _LONGEST_SETTING:
        return (f"{name} given in the supplement",)
    return (f"{name} ", Code(shown))


def _extra(fields: dict[str, Any]) -> Line:
    return _as_code(f"the extra request {'field' if len(fields) == 1 else 'fields'}", fields)


_SETTINGS = (
    _Setting("the temperature", lambda p: p.temperature, lambda v: (f"temperature {exact(v)}",)),
    _Setting("the seed", lambda p: p.seed, lambda v: (f"seed {v}",)),
    _Setting(
        "the limit on output tokens",
        lambda p: p.max_tokens,
        lambda v: (f"at most {many(v, 'output token', 'output tokens')}",),
    ),
    _Setting(
        "the JSON Schema",
        lambda p: p.structured_output or None,
        lambda _: ("a JSON Schema for the answer",),
    ),
    _Setting("the effort", lambda p: p.effort, lambda v: ("effort ", Code(v))),
    _Setting(
        "the thinking setting",
        lambda p: p.thinking,
        lambda v: _as_code("the thinking setting", v),
    ),
    _Setting("the extra request fields", lambda p: p.extra_body or None, _extra),
    _Setting("the API version", lambda p: p.api_version, lambda v: ("API version ", Given(v))),
)


def _where(endpoint: str) -> Line:
    """Where a request went: a hosted service by its name, and any other server by its kind."""
    if endpoint == TEST_ENDPOINT:
        return ("a test backend",)
    found = address(endpoint)
    if not found.web:
        return ("a server whose endpoint is not a web address",)
    return ("a local server",) if found.host is None else (Given(found.host),)


def _requests(records: Records, coding: Coding, tables: Tables) -> list[Line]:
    """What each request held, where it went and with which settings."""
    names = records.names
    asked = "asked for one variable"
    if any(len(asked_for(prompt)) > 1 for prompt in coding.run.prompts):
        every = len(coding.variables) == len(names.codebook.variables)
        asked = f"asked for all {'the' if every else 'of these'} variables"
    start: Line = ("Each request held one of the ", names.noun)
    prompts = _prompts(names, coding, tables)
    if records.scripted:
        return [(*start, f" and {asked}", *prompts, ".")]
    used = [group.parameters for group in coding.groups]
    differing: list[str] = []
    places = {_where(parameters.endpoint) for parameters in used}
    if len(places) == 1:
        sentence = (*start, f", {asked} and went to ", *places.pop())
    else:
        differing.append("the server")
        sentence = (*start, f" and {asked}")
    sent: list[Line] = []
    for setting in _SETTINGS:
        values = [setting.value(parameters) for parameters in used]
        if any(value != values[0] for value in values):
            differing.append(setting.name)
        elif values[0] is not None:
            sent.append(setting.shown(values[0]))
    if sent:
        sentence += (", with ", *listed(sent))
    sentence += prompts
    if all(parameters.temperature is None for parameters in used):
        sentence += ("; no temperature was sent",)
    sentences = [(*sentence, ".")]
    if differing:
        which = words(differing)
        where = f"differed between requests ({tables.every('settings')})."
        sentences.append((f"{which[0].upper()}{which[1:]} {where}",))
    return sentences


def _prompts(names: Names, coding: Coding, tables: Tables) -> Line:
    """The hashes of the prompts, in brackets."""
    prompts = coding.run.prompts
    if len(prompts) == 1:
        return (" (prompt ", short_hash(prompts[0].hash), ")")
    if len(prompts) > MOST_VARIABLES:
        return (f" (the prompts' hashes are in {tables.number('settings')})",)
    hashes = [
        (short_hash(prompt.hash), " for ", *names.variables(asked_for(prompt)))
        for prompt in prompts
    ]
    return (" (prompts ", *listed(hashes), ")")


# Batches, second asks and missing codes


def _batches(coding: Coding) -> list[Line]:
    api = "the Message Batches API"
    ended = "an answer's day is the day its batch ended"
    if coding.batch is not None and coding.batch.batches:
        count = many(len(coding.batch.batches), "batch", "batches")
        return [(f"The requests went as {count} through {api}; {ended}.",)]
    if not coding.batch_ids:
        return []
    batched = sum(1 for answer in coding.answers if answer.batch_id is not None)
    every = len(coding.answers)
    which = "The answers" if batched == every else f"{starting(batched)} of the {every:,} answers"
    count = many(coding.batch_ids, "batch", "batches")
    left = "requests that got no answer are not in the run given"
    return [(f"{which} came from {count} of {api}; {ended}, and {left}.",)]


def _unanswered(coding: Coding) -> list[Line]:
    if not coding.unanswered:
        return []
    every = sum(coding.unanswered.values())
    start = f"{starting(every)} {'request' if every == 1 else 'requests'} got no usable answer: "
    asked = "The codes it asked for are" if every == 1 else "The codes they asked for are"
    return [(start, *failures(coding.unanswered), f". {asked} not counted here.")]


def _checked(records: Records, coding: Coding) -> Line:
    """The check of each answer, the second asks and the missing codes."""
    rules = len(coding.rules)
    against = f" and {many(rules, 'rule', 'rules')} across variables" if rules else ""
    start = f"Each answer was checked against the codebook's codes{against}: "
    again, first = coding.asked_again, len(coding.requests)
    gone, every = sum(coding.missing.values()), len(coding.run.results)
    missing = f"{gone:,} of the {every:,} codes {'is' if gone == 1 else 'are'} missing"
    if again:
        as_given = "as it was" if again == 1 else "as they were"
        who = "the test backend" if records.scripted else "the model"
        more = coding.most_asks - 1
        times = "once more" if more == 1 else f"again, up to {more:,} times"
        return (
            f"{start}{again:,} of the {first:,} first answers could not be used {as_given} and "
            f"{who} was asked {times}, and {missing if gone else 'no code is missing'}.",
        )
    if gone:
        return (f"{start}{missing}, and no second answer was asked for.",)
    return (f"{start}every first answer could be used, and no code is missing.",)


# Calls, tokens and cost


def _calls(records: Records, ledger: LedgerSummary, tables: Tables) -> Line:
    """Where the calls of a ledger went, when no run is given to say it."""
    names = records.names
    if ledger.first_at is None or ledger.last_at is None:
        return ("The codes come from ", *_codebook(names), ".")
    models: Line = (f"{len(ledger.by_model):,} models ({tables.every('calls')})",)
    if len(ledger.by_model) <= MOST_VARIABLES:
        models = listed(_called(name, ledger) for name in ledger.by_model)
    when = f" {days(ledger.first_at, ledger.last_at)} (UTC), for "
    asked = _of_the_codebook(names, names.in_order(called_for(ledger)))
    return ("The calls went to ", *models, when, *asked, ".")


def _called(name: str, ledger: LedgerSummary) -> Line:
    """One model of a ledger: as asked for, as served, and its calls when there are others."""
    totals = ledger.by_model[name]
    model: Line = (model_name(name),)
    if name == UNKNOWN_MODEL:
        model = ("a model whose name was not recorded",)
    given = [(each,) for each in dict.fromkeys(map(model_name, ledger.served_as.get(name, ())))]
    others = [each for each in given if each != model]
    if len(ledger.by_model) > 1:
        named = (", named ", *listed(others), " by the server") if others else ()
        return (*model, f" ({many(totals.calls, 'call', 'calls')}", *named, ")")
    if others:
        return (*model, ", which the server named ", *listed(others), ",")
    if not given and name != UNKNOWN_MODEL and totals.calls > totals.failed:
        return (*model, ", whose name the server did not return,")
    return model


def _use(records: Records, ledger: LedgerSummary) -> list[Line]:
    """The calls, the tokens and the cost, and the calls that these leave out."""
    total = ledger.total
    if not total.calls:
        return [("The ledger holds no calls.",)]
    took = f"The {'test' if records.scripted else 'coding'} took "
    calls = many(total.calls, "call", "calls")
    if total.input_tokens is None or total.output_tokens is None:
        none = "It has no" if total.calls == 1 else "None of them has"
        none = f"{none} token counts, so no tokens or cost are reported."
        return [(f"{took}{calls}.",), (none,), *_difference(records, total)]
    tokens = many(total.output_tokens, "output token", "output tokens")
    counted = f"{took}{calls} with {total.input_tokens:,} input and {tokens}"
    sentences: list[Line]
    if ledger.prices is None:
        sentences = [(f"{counted}.",), ("No prices were given, so no cost is reported.",)]
    elif total.cost is None:
        none = "None of the calls could be priced, so no cost is reported."
        sentences = [(f"{counted}.",), (none,)]
    else:
        currency, read_on = Given(ledger.prices.currency), day(ledger.prices.read_on)
        cost = (f", and cost {money(total.cost)} ", currency, f" at the prices read on {read_on}.")
        sentences = [(counted, *cost)]
    left = _left_out(total, priced=total.cost is not None)
    return [*sentences, *left, *_difference(records, total)]


def _left_out(total: Totals, *, priced: bool) -> list[Line]:
    """The calls that the tokens, or the cost, leave out."""
    uncounted, failed = total.calls_without_tokens, total.failed
    unpriced = total.calls_without_cost if priced else uncounted
    if failed == uncounted:
        which = f"{many(failed, 'failed call', 'failed calls')}, which could not be counted"
    elif failed:
        which = f"{uncounted:,} calls that could not be counted, {failed:,} of them failed"
    else:
        which = f"{many(uncounted, 'call', 'calls')} whose tokens the server did not report"
    if unpriced == uncounted:
        what = "The tokens and the cost leave out" if priced else "The tokens leave out"
        return [(f"{what} {which}.",)] if uncounted else []
    cost = f"cost leaves out {many(unpriced, 'call', 'calls')}, which could not be"
    if not uncounted:
        return [(f"The {cost} priced.",)]
    return [(f"The tokens leave out {which}, and the {cost} counted or priced.",)]


def _difference(records: Records, total: Totals) -> list[Line]:
    """Whether the ledger's figures are for this run alone and for all of it."""
    if records.coding is None:
        return []
    held, expected = total.calls - total.failed, records.coding.expected_calls
    if held == expected:
        return []
    # An answer whose second ask failed in a batch is in the ledger, but not in the run.
    whole = expected == len(records.coding.answers)
    of_run = "the run" if whole else "the run's requests got"
    but = "also cover calls outside the run" if held > expected else "do not cover the whole run"
    return [
        (
            f"The ledger holds {many(held, 'answered call', 'answered calls')} and {of_run} "
            f"{many(expected, 'answer', 'answers')}, so these figures {but}.",
        )
    ]


# Agreement -------------------------------------------------------------------------------------


def _agreement(records: Records, tables: Tables) -> list[Line]:
    """How far the coders agree on each variable, and which variables have no figures."""
    names = records.names
    with_model = records.coding is not None or records.ledger is not None
    if not records.comparisons and not records.uncompared:
        return [("No agreement with human coders is reported.",)] if with_model else []
    sentences: list[Line] = []
    for position, comparison in enumerate(records.comparisons):
        sentences += _comparison(records, comparison, tables.number("agreement", position))
    results = [result for comparison in records.comparisons for result in comparison.results]
    sentences += _bootstrap(names, [each for each in results if each.alpha.interval is not None])
    coders = {coder for comparison in records.comparisons for coder in comparison.coders}
    if with_model and coders and not records.models & coders:
        sentences.append(("None of these coders is recorded as the model.",))
    sentences += [_nothing_to_compare(records, each) for each in comparisons(records.uncompared)]
    given = {result.variable for result in (*results, *records.uncompared)}
    if without := [name for name in records.coded if name not in given]:
        sentences.append(("No agreement is reported for ", *names.variables(without), "."))
    return sentences


def _who(records: Records, coders: Sequence[str], table: str = "") -> Line:
    """The coders compared, such as "between anna and ben", or their number when they are many."""
    if len(coders) > MOST_CODERS:
        model = ", the model included" if records.models & {*coders} else ""
        return (f"among {len(coders):,} coders{model}{table and f' ({table})'}",)
    between = "between " if len(coders) == 2 else "among "
    return (between, *records.names.coders(coders, records.models))


def _comparison(records: Records, comparison: Comparison, table: str) -> list[Line]:
    """The agreement of one set of coders: a figure for each variable, or the range."""
    names = records.names
    who = _who(records, comparison.coders, table)
    defined: list[tuple[float, VariableReliability]] = []
    undefined: list[VariableReliability] = []
    for result in comparison.results:
        if result.alpha.value is None:
            undefined.append(result)
        else:
            defined.append((result.alpha.value, result))
    sentences: list[Line] = []
    if defined:
        figures = _figures(names, defined, table)
        sentences.append(("Agreement ", *who, " was Krippendorff's alpha ", *figures, "."))
    if undefined:
        which: Line = (f"{len(undefined):,} variables ({table})",)
        if len(undefined) <= MOST_VARIABLES:
            which = listed(_about(names, each) for each in undefined)
        reason = "; the reason is" if len(undefined) == 1 else "; the reasons are"
        start = ("Krippendorff's alpha ", *who, " is not defined for ")
        sentences.append((*start, *which, reason, " in the supplement."))
    return sentences


def _figures(
    names: Names, defined: Sequence[tuple[float, VariableReliability]], table: str
) -> Line:
    """Alpha for each variable, or, when they are many, for the lowest and the highest."""
    if len(defined) <= MOST_VARIABLES:
        (value, result), *others = defined
        shown = [(f"{equals(coefficient(value))} for ", *_about(names, result))]
        shown += [(f"{coefficient(each)} for ", *_about(names, other)) for each, other in others]
        return listed(shown)
    low, lowest = min(defined, key=lambda each: each[0])
    high, highest = max(defined, key=lambda each: each[0])
    if low == high:
        return (f"{equals(coefficient(low))} for each of {len(defined):,} variables ({table})",)
    return (
        *(f"from {coefficient(low)} for ", *_about(names, lowest)),
        *(f" to {coefficient(high)} for ", *_about(names, highest)),
        f", over {len(defined):,} variables ({table})",
    )


def _about(names: Names, result: VariableReliability) -> Line:
    """The variable, with what its alpha is read against: the level of measurement, the interval,
    the percent agreement and the units."""
    alpha = result.alpha
    parts: list[Line] = [(result.type,)]
    if alpha.interval is not None:
        shown = f"{level(alpha.interval.confidence)} CI {bootstrap(alpha.interval)}"
        parts.append((shown,))
    elif alpha.value is not None:
        parts.append(("no interval",))
    if alpha.percent_agreement is not None:
        parts.append((f"{agreement(alpha.percent_agreement)} agreement",))
    parts.append(names.count(alpha.units))
    return (*names.variable(result.variable), " (", *joined(parts, "; "), ")")


def _bootstrap(names: Names, results: Sequence[VariableReliability]) -> list[Line]:
    """How the intervals were made."""
    if not results:
        return []
    kind = "The intervals are percentile bootstrap intervals over "
    if len(results) == 1:
        kind = "The interval is a percentile bootstrap interval over "
    ways = {(result.resamples, result.seed) for result in results}
    if len(ways) > 1:
        return [(kind, names.noun, "; the supplement gives the resamples and the seed of each.")]
    ((resamples, seed),) = ways
    return [(kind, names.noun, f" ({resamples:,} resamples, seed {seed}).")]


def _nothing_to_compare(records: Records, comparison: Comparison) -> Line:
    """The variables for which no unit has codes from two of the coders."""
    names, coders = records.names, comparison.coders
    who = (*_who(records, coders), " ") if len(coders) > 1 else ()
    whose = {0: "two coders", 1: "two coders", 2: "both"}.get(len(coders), "two of them")
    which = names.variables(each.variable for each in comparison.results)
    them = "it" if len(comparison.results) == 1 else "them"
    none = (": none of the ", names.noun, f" has codes for {them} from {whose}.")
    return ("No agreement ", *who, "is reported for ", *which, *none)


# Prevalence ------------------------------------------------------------------------------------


def _prevalence(records: Records, tables: Tables) -> list[Line]:
    """How the shares were estimated, for each group of results made in the same way. A sentence
    that an earlier group already has is not written again."""
    names = records.names
    several = len({each.variable for group in records.estimates for each in group.results}) > 1
    sentences: list[Line] = []
    shown: list[int] = []
    for position, group in enumerate(records.estimates):
        table = tables.number("prevalence", position)
        written: list[Line] = []
        if group.defined:
            shown.append(position)
            written = [
                _estimated(records, group.defined),
                *_gold(records, group.defined, table),
                _weight(group),
                *_units_left_out(names, group.defined),
                _assumptions(names, group),
                *_low_coverage(names, group, table, several=several),
            ]
        if undefined := [each for each in group.results if each not in group.defined]:
            reason = "the reason is" if len(undefined) == 1 else "the reasons are"
            start = ("The shares of the codes of ", *_variables(names, undefined))
            written.append((*start, f" are not defined; {reason} in the supplement."))
        sentences += [sentence for sentence in written if sentence not in sentences]
    if shown:
        gives = "gives" if len(shown) == 1 else "give"
        start = f"{tables.numbers('prevalence', shown)} {gives} each estimate beside the figures "
        end = " alone and from the model's codes alone."
        sentences.append((f"{start}from the gold ", names.noun, end))
    return sentences


def _variables(names: Names, results: Sequence[VariablePrevalence]) -> Line:
    """The variables of the results, or their number when they are many."""
    if len(results) > MOST_VARIABLES:
        return (f"{len(results):,} variables",)
    return names.variables(each.variable for each in results)


def _counts(
    results: Sequence[VariablePrevalence], count: Callable[[VariablePrevalence], int]
) -> dict[str, int]:
    return {result.variable: count(result) for result in results}


def _among(records: Records, results: Sequence[VariablePrevalence]) -> Line:
    """The units that the shares are for: "the 60 comments the model coded". Where the run has
    codes for more of them, both numbers: "58 of the 60 comments the model coded"."""
    names, coding = records.names, records.coding

    def coded(each: VariablePrevalence) -> int:
        # The codes of the run are those of the coder "model". Another name can stand for another
        # model, whose run is not the one given.
        ours = coding is not None and each.model == MODEL_CODER
        return max(each.population_units, coding.coded[each.variable] if ours else 0)

    some, every = _counts(results, lambda each: each.population_units), _counts(results, coded)
    if some == every:
        if len(set(some.values())) == 1:
            return ("the ", *names.count(results[0].population_units), " the model coded")
        return ("the ", names.noun, " the model coded (", *names.each(some), ")")
    if len(set(some.values())) == len(set(every.values())) == 1:
        both = f"{_span(some.values())} of the {_span(every.values())} "
        return (both, names.noun, " the model coded")
    if len(some) > MOST_VARIABLES:
        both = f"{_span(some.values())} of the {_span(every.values())}"
        return (names.noun, f" the model coded ({both}, depending on the variable)")
    parts = [
        ("all " if count == every[name] else f"{count:,} of the ", f"{every[name]:,} for ")
        for name, count in some.items()
    ]
    each = listed((*part, *names.variable(name)) for part, name in zip(parts, some, strict=True))
    return (names.noun, " the model coded (", *each, ")")


def _span(counts: Collection[int]) -> str:
    """The least and the greatest of the counts, "55 to 60", or the one that they all are."""
    low, high = min(counts), max(counts)
    return f"{low:,}" if low == high else f"{low:,} to {high:,}"


def _estimated(records: Records, results: Sequence[VariablePrevalence]) -> Line:
    """What was estimated, among which units, how, and from which gold units."""
    names = records.names
    gold = _counts(results, lambda each: each.gold_units)
    corrected = names.count(results[0].gold_units)
    if len(set(gold.values())) > 1:
        corrected = (names.noun, " (", *names.each(gold), ")")
    strata = {len(result.strata) for result in results}
    where = ""
    if results[0].design == "stratified":
        most = many(max(strata), "stratum", "strata")
        where = f" from {most}" if len(strata) == 1 else f" from up to {most}"
    return (
        *("The share of each code of ", *_variables(names, results), " among "),
        *_among(records, results),
        " was estimated by prediction-powered inference (PPI++; Angelopoulos, Duchi & Zrnic, ",
        "2023), which corrects the model's codes by the gold codes of ",
        *(*corrected, f"{where}."),
    )


def _gold(records: Records, results: Sequence[VariablePrevalence], table: str) -> list[Line]:
    """How the gold codes were settled: the rule given, or the gold coders, and what became of the
    units on which they differ."""
    names, first = records.names, results[0]
    split = _counts(results, lambda each: each.split_units)
    differ: Line = ()
    if any(split.values()):
        shared = "), each code counts as the share of the coders who gave it."
        differ = (" differ (", *names.each(split, noun=True), shared)
    if first.gold_rule is not None:
        rule: Line = ("The rule for the gold codes was: ", Quoted(first.gold_rule), ".")
        return [rule, ("Where the gold coders", *differ)] if differ else [rule]
    coders: Line = (f"{len(first.gold):,} coders ({table})",)
    if len(first.gold) <= MOST_CODERS:
        coders = names.coders(first.gold, records.models)
    start = ("The gold codes are those of ", *coders)
    if len(first.gold) == 1:
        return [(*start, ".")]
    if differ:
        return [(*start, "; where they", *differ)]
    return [(*start, "; none of these ", names.noun, " got different codes from them.")]


def _weight(group: Estimates) -> Line:
    start = f"The weight of the model's codes, {LAMBDA}, was"
    given = group.first.categories[0].model_weight
    if group.first.weighting == "tuned" or given is None:
        return (f"{start} tuned for each code.",)
    if given == 1:
        return (f"{start} set to 1 for every code (plain prediction-powered inference).",)
    if given == 0:
        return (f"{start} set to 0 for every code, so the estimates rest on the gold codes alone.",)
    return (f"{start} set to {weight(given)} for every code.",)


def _units_left_out(names: Names, results: Sequence[VariablePrevalence]) -> list[Line]:
    uncoded = _counts(results, lambda each: each.uncoded_units)
    gold = _counts(results, lambda each: each.gold_uncoded_units)
    missing = _counts(results, lambda each: each.gold_missing_units)
    sentences: list[Line] = []
    if any(uncoded.values()):
        among: Line = ()
        if any(gold.values()):
            among = (", among them gold ", names.noun, " (", *names.each(gold), ")")
        start = ("Left out are ", names.noun, " without a code from the model (")
        sentences.append((*start, *names.each(uncoded), ")", *among, "."))
    if any(missing.values()):
        leaves = "also leaves out " if sentences else "leaves out "
        start = (f"The gold sample {leaves}", names.noun, " without a gold code (")
        sentences.append((*start, *names.each(missing), ")."))
    return sentences


def _assumptions(names: Names, group: Estimates) -> Line:
    """The kind of the intervals, and what they assume. The text never says that it holds."""
    first = group.first
    within = " within each stratum" if first.design == "stratified" else ""
    left: Line = ()
    if any(each.gold_missing_units or each.gold_uncoded_units for each in group.defined):
        left = (" and that the gold ", names.noun, f" left out are missing at random{within}")
    start = f"The {level(first.confidence)} intervals are normal intervals, and they assume that "
    sample = (names.noun, " are a random sample of the ", names.noun, within)
    return line(f"{start}the gold ", sample, left, ".")


def _low_coverage(names: Names, group: Estimates, table: str, *, several: bool) -> list[Line]:
    """The sentence on the codes whose intervals may cover too little. Its wording is fixed."""
    if not group.few:
        return []
    which: Line = (f"of {len(group.few):,} codes (marked in {table})",)
    if len(group.few) <= MOST_CODES:
        by_variable: dict[str, list[Line]] = {}
        for variable, code in group.few:
            by_variable.setdefault(variable, []).append(names.code(variable, code))
        which = listed(
            ("of ", *listed(codes), *((" for ", *names.variable(name)) if several else ()))
            for name, codes in by_variable.items()
        )
    kind = "interval" if len(group.few) == 1 else "intervals"
    percent = level(group.first.confidence)
    start = (f"The {percent} {kind} ", *which, f" may fall short of {percent} coverage, because ")
    if group.first.design == "simple":
        having = f" have the code or fewer than {FEW} lack it."
        return [(*start, f"fewer than {FEW} gold ", names.noun, having)]
    having = f" have the code or lack it: fewer than {FEW} in the whole sample, or fewer than "
    stratum = f"{FEW_IN_STRATUM} in a stratum with at least {LARGE_SHARE:.0%} of the "
    return [(*start, "few gold ", names.noun, f"{having}{stratum}", names.noun, ".")]


# What the author still has to write ------------------------------------------------------------


def still_to_write(records: Records) -> tuple[str, ...]:
    """What a reader needs and no record holds: only the points that fit the inputs."""
    units = one_line(records.names.units)
    compared = [coder for comparison in records.comparisons for coder in comparison.coders]
    gold = [coder for group in records.estimates for coder in group.first.gold]
    people = [each for each in dict.fromkeys((*compared, *gold)) if each not in records.models]
    coded = records.coding or records.ledger or records.estimates or records.models & {*compared}
    with_model = bool(coded) and not records.scripted
    points = []
    if with_model:
        points.append(_model_to_describe(records))
    points.append(f"Where the {units} come from, and how they were chosen.")
    if records.comparisons:
        points.append(f"How the {units} for the agreement figures were chosen, and why that many.")
    if records.estimates:
        points.append(_gold_sample_to_describe(records, units))
    if people:
        points.append(_coders_to_describe(people, with_model=with_model))
    return (
        *points,
        f"How personal data in the {units} was handled.",
        "Where readers can find the code and the codebook.",
        "Funding and competing interests.",
    )


def _model_to_describe(records: Records) -> str:
    asked = records.coding.models if records.coding is not None else {}
    called = records.ledger.by_model if records.ledger is not None else {}
    if max(len(asked), len(called)) > 1:
        whose, change = "The models' providers, their sizes", "changes made to them"
        where = "where to find them"
    else:
        whose, change = "The model's provider, its size", "change made to it"
        where = "where to find it"
    return f"{whose} and {where}, and any {change}, such as fine-tuning."


def _gold_sample_to_describe(records: Records, units: str) -> str:
    drawn = f"How the gold {units} were drawn"
    with_intervals = [group for group in records.estimates if group.defined]
    if not with_intervals:
        return f"{drawn}."
    stratified = all(group.first.design == "stratified" for group in with_intervals)
    within = " within each stratum" if stratified else ""
    return f"{drawn}. The prevalence intervals assume a random sample{within}."


def _coders_to_describe(people: Sequence[str], *, with_model: bool) -> str:
    who = words(one_line(name) for name in people)
    if len(people) > MOST_CODERS:
        who = f"the {len(people):,} coders"
    points = [f"Who {who} {'is' if len(people) == 1 else 'are'}", "how they were trained"]
    others = ["of each other"] if len(people) > 1 else []
    others += ["of the model"] if with_model else []
    if others:
        points.append(f"whether they worked independently {words(others)}")
    if len(people) > 1:
        points.append("how their differences were settled")
    if len(points) == 2:
        return f"{words(points)}."
    return f"{', '.join(points[:-1])}, and {points[-1]}."
