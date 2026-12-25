"""What the records behind a methods text hold, and how it is printed: numbers, dates, addresses,
names, and the counts of a run.

Nothing here computes a figure. A figure is the record's own, rounded for print, and only counts
are taken from a run: its units, its second asks and its missing codes. The text
(:mod:`reliacode._methods_text`) and the supplement (:mod:`reliacode._methods_supplement`) both
read the records through this module, so they cannot say two different things.
"""

import ipaddress
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import cached_property
from urllib.parse import urlsplit

from reliacode._markup import MINUS, TIE, Code, Given, Hash, Line, Piece, Quoted, line
from reliacode.backends import _LOCAL_HOSTS, RequestParameters, Response
from reliacode.batches import BatchRun
from reliacode.codebook import Codebook
from reliacode.coding import CodingRun, Prompt, UnitPrompt
from reliacode.ledger import LedgerSummary
from reliacode.prevalence import VariablePrevalence
from reliacode.reliability import MODEL_CODER, Interval, VariableReliability

#: How many variables get their figures in the text, and how many other things it lists one by
#: one. Above it, the text gives the range or the number, and points to a table.
MOST_VARIABLES = 5
#: How many coders the text names, and how many columns a table of their shares has. The shares of
#: more coders than this go to another table.
MOST_CODERS = 6
#: How many models a table of calls has columns for, beside the one for all of them.
MOST_MODELS = 5
#: The endpoint a :class:`~reliacode.FakeBackend` records.
TEST_ENDPOINT = "fake"

# Numbers ---------------------------------------------------------------------------------------


def number(value: float, decimals: int, low: float | None = None, high: float | None = None) -> str:
    """The figure with so many decimals and thousands separators.

    ``low`` and ``high`` are the bounds of the figure's scale. Rounding never moves a figure onto
    a bound it did not reach: 0.997 is "above 0.99", not 1.00, and 0.03 is "below 0.1", not 0.0.
    An estimate just outside the scale is "just below 0.0" or "just above 100.0".
    """
    step = 10.0**-decimals
    rounded = round(value, decimals)
    for bound, inside, word in ((low, step, "below"), (high, -step, "above")):
        # A sum of shares can miss a bound by the last digits of a float, and has reached it.
        if bound is None or rounded != bound or math.isclose(value, bound, abs_tol=1e-9):
            continue
        beyond = value < bound if word == "below" else value > bound
        if beyond:
            return f"just {word} {_plain(bound, decimals)}"
        return f"{word} {_plain(bound + inside, decimals)}"
    return _plain(value, decimals)


def _plain(value: float, decimals: int) -> str:
    text = f"{abs(value):,.{decimals}f}"
    return f"{MINUS}{text}" if value < 0 and text.strip("0.,") else text


def coefficient(value: float) -> str:
    """Alpha or kappa, with two decimals."""
    return number(value, 2, -1, 1)


def weight(value: float) -> str:
    """Lambda, with two decimals."""
    return number(value, 2, 0, 1)


def share(value: float) -> str:
    """A share from 0 to 1 as a percentage with one decimal, without the sign."""
    return number(100 * value, 1, 0, 100)


def agreement(percent: float) -> str:
    """The percent agreement, which its record holds as 0 to 100, with no decimals."""
    return f"{number(percent, 0, 0, 100)}%"


def money(value: float) -> str:
    """A cost, with two decimals and without its currency."""
    return number(value, 2, 0)


def exact(value: float) -> str:
    """A setting's number as it was sent: "0", "0.7" or "0.1234567"."""
    short = f"{value:g}"
    return short if float(short) == value else repr(value)


def level(confidence: float) -> str:
    """A confidence level, such as "95%" or "97.5%"."""
    return f"{100 * confidence:g}%"


def between(low: str, high: str) -> str:
    """An interval in brackets, which stay on one line."""
    return f"[{low},{TIE}{high}]"


def bootstrap(interval: Interval) -> str:
    """The interval of alpha or kappa."""
    return between(coefficient(interval.low), coefficient(interval.high))


def equals(figure: str) -> str:
    """The figure after its name: "= 0.94", or "above 0.99"."""
    return f"= {figure}" if figure[0].isdigit() or figure[0] == MINUS else figure


# Dates -----------------------------------------------------------------------------------------

#: Written out here, because strftime follows the computer's language.
_MONTHS = (
    *("January", "February", "March", "April", "May", "June", "July", "August", "September"),
    *("October", "November", "December"),
)


def day(moment: date) -> str:
    return f"{moment.day} {_MONTHS[moment.month - 1]} {moment.year}"


def days(first: datetime, last: datetime) -> str:
    """The days from the first moment to the last: "on 2 December 2026", or "between 2 and 4
    December 2026"."""
    start, end = _utc(first), _utc(last)
    if start.date() == end.date():
        return f"on {day(end)}"
    if start.year != end.year:
        return f"between {day(start)} and {day(end)}"
    if start.month != end.month:
        return f"between {start.day} {_MONTHS[start.month - 1]} and {day(end)}"
    return f"between {start.day} and {day(end)}"


def instant(moment: datetime) -> str:
    moment = _utc(moment)
    return f"{day(moment)}, {moment.hour:02}:{moment.minute:02}:{moment.second:02} UTC"


def _utc(moment: datetime) -> datetime:
    return moment.astimezone(timezone.utc)


# Addresses and models --------------------------------------------------------------------------

#: The ends of names that only a home, an office or a private network resolves.
_PRIVATE_ENDS = (
    *(".localhost", ".localdomain", ".local", ".lan", ".home", ".home.arpa", ".corp"),
    *(".internal", ".intranet", ".private", ".ts.net"),
)


@dataclass(frozen=True)
class Address:
    """Where requests went: the server's name, and its address without a query, a login or a
    fragment. Both are ``None`` for a local or private server, whose address is not printed, and
    for an endpoint that is not a web address (``web`` is then ``False``)."""

    web: bool
    host: str | None = None
    url: str | None = None


def address(endpoint: str) -> Address:
    try:
        parts = urlsplit(endpoint.strip())
        host, port = parts.hostname, parts.port
    except ValueError:
        return Address(web=False)
    if parts.scheme not in ("http", "https") or not host:
        return Address(web=False)
    if _private(host):
        return Address(web=True)
    name = f"[{host}]" if ":" in host else host
    where = name if port is None else f"{name}:{port}"
    return Address(web=True, host=host, url=f"{parts.scheme}://{where}{parts.path}")


def _private(host: str) -> bool:
    """True for this computer, for an address that is not public, and for a name that only a
    private network knows. A private server with a public-looking name cannot be told apart."""
    host = host.rstrip(".")
    if host in _LOCAL_HOSTS or host.endswith(_PRIVATE_ENDS) or not re.search(r"[.:]", host):
        return True
    try:
        found = ipaddress.ip_address(host)
    except ValueError:
        # No public name ends in a number, so this is an address written in another way.
        return host.rpartition(".")[2].isdigit()
    return not (getattr(found, "ipv4_mapped", None) or found).is_global


#: A model named by a file or a folder: a path from the root, the home folder or a drive, a path
#: relative to the current folder, or the file of a model's weights.
_PATH = re.compile(
    r"(file:|[/~\\]|\.{1,2}[/\\]|[A-Za-z]:[/\\]).*|.*\\.*|.*/.*\.(gguf|ggml|bin|safetensors|pth?)",
    re.IGNORECASE | re.DOTALL,
)


def model_name(name: str) -> Code:
    """A model's name. When the name is a path, only its last part: a path can hold a person's
    name, and says nothing to a reader."""
    if _PATH.fullmatch(name):
        name = re.split(r"[/\\]", name.rstrip("/\\"))[-1] or name.strip("/\\")
    return Code(name)


# Lists of things -------------------------------------------------------------------------------


def listed(items: Iterable[Line]) -> Line:
    """The items in a row: "a", "a and b", or "a, b and c"."""
    items = list(items)
    pieces: list[Piece] = []
    for position, item in enumerate(items):
        if position:
            pieces.append(" and " if position == len(items) - 1 else ", ")
        pieces += item
    return tuple(pieces)


def words(items: Iterable[str]) -> str:
    """The same for the package's own words: "a, b and c"."""
    return "".join(str(piece) for piece in listed((item,) for item in items))


def many(count: int, singular: str, plural: str) -> str:
    return f"{count:,} {singular if count == 1 else plural}"


_FIRST_WORDS = ("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")


def starting(count: int) -> str:
    """A count at the start of a sentence, which is never a figure: "Six", or "In all, 12"."""
    return _FIRST_WORDS[count - 1] if count <= len(_FIRST_WORDS) else f"In all, {count:,}"


def as_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


@dataclass(frozen=True)
class Names:
    """The names that the text and the tables use for units, variables, codes and coders."""

    codebook: Codebook
    #: The plural noun for what was coded, such as "comments".
    units: str

    @property
    def noun(self) -> Given:
        return Given(self.units)

    def count(self, count: int) -> Line:
        """So many units: "200 comments", or "1 of the comments", since the noun is a plural."""
        return (f"{count:,} of the " if count == 1 else f"{count:,} ", self.noun)

    @cached_property
    def _repeated(self) -> set[str]:
        labels = Counter(variable.label for variable in self.codebook.variables if variable.label)
        return {label for label, times in labels.items() if times > 1}

    def variable(self, name: str) -> Line:
        """A variable's label in quotation marks, or its name when it has none. A label that two
        variables share comes with the name."""
        label = self.codebook.variable(name).label
        if label is None:
            return (Quoted(name),)
        return (
            (Quoted(label), " (", Code(name), ")") if label in self._repeated else (Quoted(label),)
        )

    def variable_in_full(self, name: str) -> Line:
        label = self.codebook.variable(name).label
        return (Code(name),) if label is None else (Quoted(label), " (", Code(name), ")")

    def code(self, variable: str, code: str) -> Line:
        """A code's label in quotation marks, or the code itself when it has none. A label that
        two codes of the variable share comes with the code."""
        labels = {each.code: each.label for each in self.codebook.variable(variable).categories}
        label = labels[code]
        if label is None:
            return (Quoted(code),)
        shared = list(labels.values()).count(label) > 1
        return (Quoted(label), " (", Code(code), ")") if shared else (Quoted(label),)

    def code_in_full(self, variable: str, code: str) -> Line:
        labels = {each.code: each.label for each in self.codebook.variable(variable).categories}
        label = labels[code]
        return (Code(code),) if label is None else (Quoted(label), " (", Code(code), ")")

    def variables(self, names: Iterable[str]) -> Line:
        return listed(self.variable(name) for name in names)

    def in_order(self, names: Iterable[str]) -> list[str]:
        """The variables in codebook order, each once."""
        chosen = set(names)
        return [each.name for each in self.codebook.variables if each.name in chosen]

    def coders(self, names: Iterable[str], models: Iterable[str] = (MODEL_CODER,)) -> Line:
        """The coders' names, the model last: "anna, ben and the model"."""
        return listed(
            ("the model",) if name == MODEL_CODER else (Given(name),)
            for name in model_last(names, models)
        )

    def each(self, counts: Mapping[str, int], *, noun: bool = False) -> Line:
        """A count for each variable: "6" for one variable, "6 for each variable" when they are
        equal, "6 for "Form" and 2 for "Severity"", or the range when there are many. With
        ``noun``, the first number says what is counted: "6 comments for "Form" and 2 for ..."."""

        def named(count: int) -> Line:
            return self.count(count) if noun else (f"{count:,}",)

        found = list(counts.values())
        if len(set(found)) == 1:
            return line(named(found[0]), " for each variable" if len(found) > 1 else "")
        if len(found) > MOST_VARIABLES:
            return (f"{min(found):,} to ", *named(max(found)), ", depending on the variable")
        return listed(
            (*((f"{count:,}",) if number else named(count)), " for ", *self.variable(name))
            for number, (name, count) in enumerate(counts.items())
        )


def model_last(coders: Iterable[str], models: Iterable[str]) -> list[str]:
    """The coders in their own order, those that stand for a model after the people."""
    models = set(models)
    return sorted(coders, key=lambda name: name in models)


def short_hash(digest: str) -> Hash:
    """A hash as a sentence gives it: its first 12 digits. The supplement gives all 64."""
    name, _, digits = digest.rpartition(":")
    return Hash(f"{name}:{digits[:12]}")


# A run -----------------------------------------------------------------------------------------


def asked_for(prompt: Prompt | UnitPrompt) -> tuple[str, ...]:
    """The variables that a prompt asks for."""
    return prompt.variables if isinstance(prompt, UnitPrompt) else (prompt.variable,)


@dataclass(frozen=True)
class Coding:
    """What a run holds, with every answer counted once.

    With one request per unit, the same answers sit under the result of each variable, so
    counting them result by result would count them several times.
    """

    run: CodingRun
    #: The batches behind the run, when it is a :class:`~reliacode.BatchRun`.
    batch: BatchRun | None = None

    @classmethod
    def of(cls, run: CodingRun | BatchRun) -> "Coding":
        return cls(run.run, run) if isinstance(run, BatchRun) else cls(run)

    @cached_property
    def requests(self) -> tuple[tuple[Response, ...], ...]:
        """For each request, its answers: the first, and those to the asks that followed."""
        if self.run.recipe == "per_unit":
            return tuple({each.unit: each.responses for each in self.run.results}.values())
        return tuple(each.responses for each in self.run.results)

    @cached_property
    def answers(self) -> tuple[Response, ...]:
        return tuple(answer for answers in self.requests for answer in answers)

    @cached_property
    def variables(self) -> tuple[str, ...]:
        """The variables asked for, in the order of the prompts."""
        names = (name for prompt in self.run.prompts for name in asked_for(prompt))
        return tuple(dict.fromkeys(names))

    @cached_property
    def units(self) -> int:
        return len({each.unit for each in self.run.results})

    @cached_property
    def codes(self) -> Counter[str]:
        """For each variable, how many units have a result for it, missing codes included."""
        return Counter(each.variable for each in self.run.results)

    @cached_property
    def missing(self) -> Counter[str]:
        """For each variable, how many units have no usable code."""
        return Counter(each.variable for each in self.run.missing())

    @cached_property
    def coded(self) -> Counter[str]:
        """For each variable, how many units have a usable code."""
        return self.codes - self.missing

    @cached_property
    def asked_again(self) -> int:
        """The requests whose first answer could not be used, so that the model was asked again."""
        return sum(1 for answers in self.requests if len(answers) > 1)

    @cached_property
    def most_asks(self) -> int:
        return max((len(answers) for answers in self.requests), default=0)

    @cached_property
    def rules(self) -> dict[str, tuple[str, ...]]:
        """The rules across variables, each sentence with the variables it names."""
        rules: dict[str, tuple[str, ...]] = {}
        for prompt in self.run.prompts:
            if isinstance(prompt, UnitPrompt):
                rules |= prompt.rules
        return rules

    @cached_property
    def scripted(self) -> int:
        """The answers that a test backend gave."""
        return sum(1 for each in self.answers if each.parameters.endpoint == TEST_ENDPOINT)

    @cached_property
    def batch_ids(self) -> int:
        """The batches the answers came from, by the answers' own records."""
        return len({each.batch_id for each in self.answers if each.batch_id is not None})

    @cached_property
    def groups(self) -> tuple["Settings", ...]:
        """The answers by the settings of their requests, in the order they first appear."""
        found: dict[str, list[Response]] = {}
        for each in self.answers:
            found.setdefault(each.parameters.model_dump_json(), []).append(each)
        return tuple(Settings(group[0].parameters, tuple(group)) for group in found.values())

    @cached_property
    def models(self) -> dict[str, tuple[Response, ...]]:
        """The answers by the model asked for."""
        found: dict[str, list[Response]] = {}
        for each in self.answers:
            found.setdefault(each.parameters.model, []).append(each)
        return {name: tuple(answers) for name, answers in found.items()}

    @cached_property
    def unanswered(self) -> dict[str, int]:
        """The batch requests that got no usable answer, by reason, in the order of
        :data:`FAILURES`."""
        failed = self.batch.failed if self.batch is not None else ()
        reasons = Counter(failure.reason for failure in failed)
        return {reason: reasons[reason] for reason in FAILURES if reasons[reason]}

    @property
    def expected_calls(self) -> int:
        """The answered calls that a ledger of this run holds: its answers, and the earlier
        answers to requests whose later ask failed in a batch, which are not in the run."""
        failed = self.batch.failed if self.batch is not None else ()
        return len(self.answers) + sum(failure.ask - 1 for failure in failed)


@dataclass(frozen=True)
class Settings:
    """One set of request settings, and the answers to the requests that used it."""

    parameters: RequestParameters
    answers: tuple[Response, ...]


def served(answers: Iterable[Response]) -> dict[Code | None, int]:
    """The names the server gave the model, as they are printed, each with its number of answers.
    An answer whose server returned no name counts under ``None``."""
    names: dict[Code | None, int] = {}
    for name, count in Counter(each.model or None for each in answers).items():
        shown = None if name is None else model_name(name)
        names[shown] = names.get(shown, 0) + count
    return names


#: Why a batch's request got no usable answer, for one request and for several.
FAILURES = {
    "expired": ("expired", "expired"),
    "errored": ("failed with an error", "failed with an error"),
    "canceled": ("was canceled", "were canceled"),
    "unexpected_answer": ("got something other than a message",) * 2,
    "missing": ("was not in the results", "were not in the results"),
}


def failures(reasons: Mapping[str, int]) -> Line:
    """The requests without a usable answer by reason: "2 expired and 1 was canceled"."""
    return listed(
        (f"{count:,} {FAILURES[reason][0 if count == 1 else 1]}",)
        for reason, count in reasons.items()
    )


def called_for(ledger: LedgerSummary) -> set[str]:
    """The variables that a ledger's calls asked for. One call can ask for several."""
    return {name for key in ledger.by_variable for name in key.split("+")}


# Results in groups -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    """The agreement results for one set of coders, one for each variable."""

    coders: tuple[str, ...]
    results: tuple[VariableReliability, ...]


def comparisons(results: Iterable[VariableReliability]) -> tuple[Comparison, ...]:
    """The results by their coders, in the order they first appear. A variable that comes again
    for the same coders, as after a second round, starts a comparison of its own."""
    groups: list[tuple[tuple[str, ...], list[VariableReliability]]] = []
    for result in results:
        same = [group for coders, group in groups if coders == result.coders]
        if same and all(each.variable != result.variable for each in same[-1]):
            same[-1].append(result)
        else:
            groups.append((result.coders, [result]))
    return tuple(Comparison(coders, tuple(group)) for coders, group in groups)


@dataclass(frozen=True)
class Estimates:
    """The prevalence results that were made in the same way, one for each variable."""

    results: tuple[VariablePrevalence, ...]

    @property
    def first(self) -> VariablePrevalence:
        return self.results[0]

    @cached_property
    def defined(self) -> tuple[VariablePrevalence, ...]:
        """The results with estimates. One variable's estimates are all defined or none is."""
        return tuple(each for each in self.results if each.categories[0].ppi.value is not None)

    @cached_property
    def few(self) -> tuple[tuple[str, str], ...]:
        """The codes with few gold units that have them or lack them, each with its variable."""
        return tuple(
            (result.variable, category.code)
            for result in self.results
            for category in result.categories
            if category.few_gold
        )


def estimates(results: Iterable[VariablePrevalence]) -> tuple[Estimates, ...]:
    """The results by the way they were made: the model, the gold coders and their rule, the
    design, the weight and the confidence. A variable that comes again starts a group of its
    own."""
    groups: list[tuple[tuple[object, ...], list[VariablePrevalence]]] = []
    for result in results:
        weight_given = None
        if result.weighting == "fixed":
            weight_given = result.categories[0].model_weight
        way = (
            *(result.model, result.gold, result.gold_rule, result.design, weight_given),
            *(result.confidence, result.method, result.interval),
        )
        same = [group for key, group in groups if key == way]
        if same and all(each.variable != result.variable for each in same[-1]):
            same[-1].append(result)
        else:
            groups.append((way, [result]))
    return tuple(Estimates(tuple(group)) for _, group in groups)


def versions(parts: Sequence[tuple[str, str]]) -> Line:
    """The versions of reliacode behind the records: one, or each with its parts, such as
    "0.1.0 (coding) and 0.1.1 (agreement, prevalence)"."""
    by_version: dict[str, dict[str, None]] = {}
    for part, version in parts:
        by_version.setdefault(version, {})[part] = None
    if len(by_version) == 1:
        return (Given(parts[0][1]),)
    return listed(
        (Given(version), f" ({', '.join(names)})") for version, names in by_version.items()
    )


# Everything together ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Records:
    """What a methods text is written from, once every input is checked."""

    names: Names
    coding: Coding | None = None
    ledger: LedgerSummary | None = None
    comparisons: tuple[Comparison, ...] = ()
    #: The agreement results without figures, since no unit has codes from two coders.
    uncompared: tuple[VariableReliability, ...] = ()
    estimates: tuple[Estimates, ...] = ()
    #: The version of reliacode that writes the text.
    version: str = ""

    @cached_property
    def coded(self) -> list[str]:
        """The variables that a model coded, by the run, the ledger and the prevalence results."""
        names = set(self.coding.variables) if self.coding is not None else set()
        if self.ledger is not None:
            names |= called_for(self.ledger)
        for group in self.estimates:
            names |= {result.variable for result in group.results if result.population_units}
        return self.names.in_order(names)

    @cached_property
    def models(self) -> set[str]:
        """The coder names that stand for a model."""
        return {
            MODEL_CODER,
            *(result.model for group in self.estimates for result in group.results),
        }

    @cached_property
    def computed_with(self) -> list[tuple[str, str]]:
        """The version of reliacode behind each record, with the part of the text it is for."""
        parts = []
        if self.coding is not None:
            parts.append(("coding", self.coding.run.reliacode_version))
        compared = [each for comparison in self.comparisons for each in comparison.results]
        parts += [("agreement", each.reliacode_version) for each in (*compared, *self.uncompared)]
        shares = [each for group in self.estimates for each in group.results]
        parts += [("prevalence", each.reliacode_version) for each in shares]
        return parts

    @property
    def scripted(self) -> bool:
        """True when every answer of the run came from a test backend."""
        coding = self.coding
        return coding is not None and 0 < coding.scripted == len(coding.answers)


class Tables:
    """The numbers of the supplement's tables: "Table S1" and so on.

    Which tables there are, and in which order, follows from the records alone, so the text can
    point to a table before the supplement is written."""

    def __init__(self, records: Records) -> None:
        keys: list[tuple[str, int]] = []
        coding = records.coding
        keys += [("settings", n) for n in range(max(1, len(coding.groups) if coding else 1))]
        if coding is not None:
            keys.append(("missing", 0))
        for position, comparison in enumerate(records.comparisons):
            keys.append(("agreement", position))
            parts = math.ceil(len(comparison.coders) / MOST_CODERS)
            keys += [(f"shares {position}", part) for part in range(parts)]
        for position, group in enumerate(records.estimates):
            keys += [("prevalence", position), ("units", position)]
            if group.first.design == "stratified":
                keys.append(("strata", position))
        if records.ledger is not None:
            parts = math.ceil(len(records.ledger.by_model) / MOST_MODELS)
            keys += [("calls", part) for part in range(parts)]
        self._numbers = {key: number for number, key in enumerate(keys, 1)}

    def __len__(self) -> int:
        return len(self._numbers)

    def title(self, kind: str, position: int = 0) -> str:
        """The table's number as its title gives it."""
        return f"Table S{self._numbers[kind, position]}"

    def number(self, kind: str, position: int = 0) -> str:
        """The table's number as a sentence gives it, on one line."""
        return f"Table{TIE}S{self._numbers[kind, position]}"

    def every(self, kind: str) -> str:
        """The numbers of all the tables of one kind, which follow each other: "Table S1",
        "Tables S1 and S2" or "Tables S1 to S4"."""
        return self.numbers(kind, [place for each, place in self._numbers if each == kind])

    def numbers(self, kind: str, positions: Sequence[int]) -> str:
        """The numbers of some tables of one kind, as :meth:`number` gives one of them."""
        numbers = [self._numbers[kind, position] for position in positions]
        if len(numbers) == 1:
            return f"Table{TIE}S{numbers[0]}"
        if len(numbers) > 2 and numbers[-1] - numbers[0] == len(numbers) - 1:
            return f"Tables{TIE}S{numbers[0]} to{TIE}S{numbers[-1]}"
        return f"Tables{TIE}{words([f'S{number}' for number in numbers])}"
