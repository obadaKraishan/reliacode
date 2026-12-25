"""State files, with which a run goes on after a stop, and the one of :func:`reliacode.code`.

That file is text, with one JSON object per line. The first line describes the run, in a form that
a person can read. Every other line is one finished text and variable, or one finished text with
one call per text: its codes, and the full record of every answer. A line is on the disk before
the next text is asked.

The file never holds a text or a key. It holds the model's answers as they came, and an answer can
quote a text.

When a run goes on, the answers in the file go through the same check as fresh answers, so the
results are those of a run without a stop.
"""

import hashlib
import json
import logging
import os
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
)

from reliacode.anthropic_backend import AnthropicBackend
from reliacode.backends import (
    CredentialFieldError,
    OpenAICompatibleBackend,
    Response,
    _check_base_url,
    _refuse_credential_fields,
)

if TYPE_CHECKING:  # coding.py imports this module
    from reliacode.codebook import Codebook
    from reliacode.coding import CodingResult, CodingRun, _Plan, _UnitTask, _VariableTask

logger = logging.getLogger(__name__)

#: Version of the format of code()'s state file.
STATE_VERSION = 1
#: The settings looked for on a backend that is not one of reliacode's own.
_SETTINGS = (
    "base_url",
    "endpoint",
    "model",
    "temperature",
    "seed",
    "max_tokens",
    "structured_output",
    "extra_body",
    "api_version",
    "thinking",
    "effort",
    "cache",
)
#: What the first bytes of a state file hold, for each function that writes one.
_MARKS = {"code()": b'"reliacode_coding_state"', "code_in_batches()": b'"reliacode_batch_state"'}
#: The longest value, in characters, that a message on another run quotes.
_QUOTED = 200
#: How many lines a message on unusable lines names before it only counts the rest.
_LISTED = 10


def state_path(state: object, example: str) -> Path:
    """The path of a state file, checked before anything is asked. ``example`` is a file name for
    the message about a ``state`` that is not one."""
    if (isinstance(state, str) and state.strip()) or isinstance(state, os.PathLike):
        path = Path(state)
    else:
        raise TypeError(f'state should be a file name, such as "{example}".')
    if path.is_dir():
        raise ValueError(f"The state path {path} is a folder. Give a file name inside it.")
    if not path.parent.is_dir():
        raise FileNotFoundError(
            f"The folder for the state file does not exist: {path.parent}. Create it first."
        )
    return path


def beginning_of(path: Path, function: str) -> bytes:
    """The first bytes of a file, which say what it is, or none when there is no file yet. The state
    files of code() and code_in_batches() hold different things, so ``function``, one of the two,
    refuses a file of the other."""
    if not path.exists():
        return b""
    with path.open("rb") as file:
        beginning = file.read(200)
    for owner, mark in _MARKS.items():
        if owner != function and mark in beginning:
            raise ValueError(
                f"The file {path} is a state file of {owner}, and {function} cannot go on with "
                "it. Give this run a file of its own."
            )
    return beginning


# What the lines hold ------------------------------------------------------------------------------


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _SavedCodebook(_Record):
    name: str
    version: str | None
    hash: str


class _SavedTexts(_Record):
    """How many texts there are, with one hash for all the ids and one for the ids and words."""

    number: int
    ids: str
    words: str


class _SavedRule(_Record):
    text: str
    variables: tuple[str, ...]


class _SavedRun(_Record):
    """Everything that decides what is asked, and how an answer becomes a code."""

    codebook: _SavedCodebook
    texts: _SavedTexts
    variables: tuple[str, ...]
    recipe: str
    rules: tuple[_SavedRule, ...]
    attempts: int
    prompts: tuple[str, ...]
    backend: dict[str, Any]


class _FirstLine(_Record):
    reliacode_coding_state: Literal[1]
    started_at: AwareDatetime
    reliacode_version: str
    run: _SavedRun

    @field_validator("started_at")
    @classmethod
    def _in_utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)


class _FinishedLine(_Record):
    """One finished task: a text and a variable, or a text with one call for all its variables."""

    unit: StrictStr | StrictInt  # 1 and "1" are two ids
    codes: dict[str, str | None]
    responses: tuple[Response, ...] = Field(min_length=1)


def _first_line(
    plan: "_Plan", codebook: "Codebook", backend: object, started: datetime
) -> _FirstLine:
    from reliacode import __version__  # here, because the package imports this module

    return _FirstLine(
        reliacode_coding_state=STATE_VERSION,
        started_at=started,
        reliacode_version=__version__,
        run=_SavedRun(
            codebook=_SavedCodebook(
                name=codebook.name, version=codebook.version, hash=plan.codebook_hash
            ),
            texts=_SavedTexts(
                number=len(plan.units),
                ids=_one_hash(unit for unit, _ in plan.units),
                words=_one_hash([unit, text] for unit, text in plan.units),
            ),
            variables=tuple(plan.names),
            recipe=plan.recipe,
            rules=tuple(_SavedRule(text=r.text, variables=r.variables) for r in plan.rules),
            attempts=plan.attempts,
            prompts=tuple(prompt.hash for prompt in plan.prompts.values()),
            backend=_settings_of(backend),
        ),
    )


def _one_hash(items: Iterable[object]) -> str:
    """One hash for all the items. Their order does not count: it changes no answer."""
    each = sorted(hashlib.sha256(json.dumps(item).encode("ascii")).digest() for item in items)
    return "sha256:" + hashlib.sha256(b"".join(each)).hexdigest()


def _settings_of(backend: object) -> dict[str, Any]:
    """The backend's class, and its settings that can change an answer. Of a backend that is not
    one of reliacode's own, the settings with a known name are taken as far as it has them."""
    settings: dict[str, Any] = {"class": type(backend).__name__}
    if isinstance(backend, (OpenAICompatibleBackend, AnthropicBackend)):
        return settings | backend._settings()
    for name in _SETTINGS:
        try:
            value = _plain(name, getattr(backend, name, None))
        except Exception:  # not a plain value, or a property that fails
            continue
        if value is not None:
            settings[name] = value
    return settings


def _plain(name: str, value: object) -> Any:
    """A setting as JSON holds it, or ``None``. An address with a login or a query, or a field that
    looks like a credential, raises an error, so that no key can get into the file."""
    if name in ("base_url", "endpoint"):
        _check_base_url(value)
    elif name in ("extra_body", "thinking") and isinstance(value, Mapping):
        _refuse_credential_fields(value, ValueError)
        value = dict(value)
    elif not isinstance(value, (str, int, float)):
        return None
    return json.loads(json.dumps(value, allow_nan=False))


def _as_line(record: _Record) -> bytes:
    data = record.model_dump(mode="json")
    try:
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return text.encode("utf-8") + b"\n"
    except UnicodeEncodeError:  # half of an emoji, which UTF-8 cannot hold and an escape can
        return json.dumps(data, separators=(",", ":")).encode("ascii") + b"\n"


# What differs between two runs --------------------------------------------------------------------


def _differences(saved: _FirstLine, now: _FirstLine) -> list[str]:
    """What this call would do otherwise than the run in the file, in words, or nothing."""
    theirs, ours = saved.run, now.run
    lines = []
    if theirs.codebook.hash != ours.codebook.hash:
        lines.append(_both("codebook", _named(theirs.codebook), _named(ours.codebook)))
    if theirs.texts.number != ours.texts.number:
        lines.append(_both("texts", f"{theirs.texts.number:,}", f"{ours.texts.number:,}"))
    elif theirs.texts.ids != ours.texts.ids:
        lines.append("texts: as many as in the file, but with other ids")
    elif theirs.texts.words != ours.texts.words:
        lines.append("texts: the ids are the same, but the words of at least one text are not")
    if theirs.variables != ours.variables:
        names = [", ".join(f'"{name}"' for name in run.variables) for run in (theirs, ours)]
        lines.append(_both("variables", *names))
    if theirs.recipe != ours.recipe:
        lines.append(_both("recipe", f'"{theirs.recipe}"', f'"{ours.recipe}"'))
    if theirs.rules != ours.rules:
        lines.append("rules: their sentences or their variables are not the same")
    if theirs.attempts != ours.attempts:
        lines.append(_both("attempts", str(theirs.attempts), str(ours.attempts)))
    lines += _other_settings(theirs.backend, ours.backend)
    if theirs.prompts != ours.prompts and _same_questions(theirs, ours):
        lines.append(_other_words(saved.reliacode_version, now.reliacode_version))
    return lines


def _same_questions(theirs: _SavedRun, ours: _SavedRun) -> bool:
    """Whether everything that a prompt is made from is the same."""
    return (theirs.codebook.hash, theirs.variables, theirs.recipe, theirs.rules) == (
        ours.codebook.hash,
        ours.variables,
        ours.recipe,
        ours.rules,
    )


def _other_words(theirs: str, ours: str) -> str:
    if theirs == ours:
        return "prompt: the reliacode that started the file words it in another way than this one"
    return (
        f"prompt: reliacode {theirs}, which started the file, words it in another way than this "
        f"version, {ours}"
    )


def _other_settings(theirs: dict[str, Any], ours: dict[str, Any]) -> list[str]:
    """The backend's class, and each setting that differs. Of two classes, only the settings that
    both have say anything."""
    lines = []
    names = [name for name in theirs | ours if name != "class"]
    if theirs.get("class") != ours.get("class"):
        lines.append(_both("backend", str(theirs.get("class")), str(ours.get("class"))))
        names = [name for name in names if name in theirs and name in ours]
    for name in names:
        # An empty mapping sends nothing, as None does.
        before, after = (
            each.get(name) if each.get(name) != {} else None for each in (theirs, ours)
        )
        if before != after:
            lines.append(_both(name, _shown(before), _shown(after)))
    return lines


def _both(name: str, theirs: str, ours: str) -> str:
    if max(len(theirs), len(ours)) > _QUOTED:
        return f"{name}: not the same in the file and in this call"
    return f"{name}: {theirs} in the file, {ours} in this call"


def _named(codebook: _SavedCodebook) -> str:
    version = f" {codebook.version}" if codebook.version else ""
    return f'"{codebook.name}"{version} ({codebook.hash[: len("sha256:") + 12]})'


def _shown(value: object) -> str:
    """A setting in the words of a message."""
    if value is None:
        return "not set"
    if isinstance(value, (bool, int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


# The file -----------------------------------------------------------------------------------------

#: What was asked: a text's id with a variable, or with all of them joined by "+".
_Key = tuple[str | int, str]
#: The number of a line that cannot be used, with what is wrong with it.
_Problem = tuple[int, str]


class StateFile:
    """The state file of one call of :func:`reliacode.code`.

    Attributes:
        path: the file, as the call named it.
        started_at: when the run first started, in UTC.
    """

    def __init__(self, path: Path, first: _FirstLine, plan: "_Plan", size: int) -> None:
        self.path = path
        self.started_at = first.started_at
        self._version = first.reliacode_version
        self._plan = plan
        self._size = size  # the file's, after this call last read or wrote it
        self._finished: dict[_Key, list[CodingResult]] = {}
        self._added = False

    @classmethod
    def open(
        cls,
        state: object,
        plan: "_Plan",
        codebook: "Codebook",
        backend: object,
        started: datetime,
    ) -> "StateFile":
        """Read the file that a stopped run left, or start the file of a new run."""
        path = state_path(state, "run-state.jsonl")
        if plan.ledger is not None and _same_file(path, plan.ledger.path):
            raise ValueError(f"state and ledger name the same file, {path}. Give each its own.")
        first = _first_line(plan, codebook, backend, started)
        beginning = beginning_of(path, "code()")
        if not beginning:
            line = _as_line(first)
            _write_whole(path, line)
            return cls(path, first, plan, len(line))
        if _MARKS["code()"] not in beginning:
            raise _not_a_state_file(path)
        held = path.read_bytes()
        try:
            saved = _FirstLine.model_validate(json.loads(held.split(b"\n", 1)[0]))
        except ValueError:
            raise _not_a_state_file(path) from None
        differences = _differences(saved, first)
        if differences:
            raise ValueError(
                f"The state file {path} belongs to another run, so this call cannot go on with "
                "it. What differs:\n"
                + "".join(f"- {line}\n" for line in differences)
                + "Give this run a state file of its own, or make the call that the file was "
                "started with."
            )
        opened = cls(path, saved, plan, len(held))
        opened._read(held, codebook)
        return opened

    def _read(self, held: bytes, codebook: "Codebook") -> None:
        """Take over the finished lines, or refuse the file for the lines that cannot be used. Only
        when nothing speaks against the file is a last line mended."""
        lines, damaged, end = _finished_lines(held)
        other_codes: list[_Problem] = []
        for task in self._plan.tasks(codebook):
            key = (task.unit, task.work.label)
            if key in lines:
                number, line = lines.pop(key)
                results = _results_again(task, line)
                if results is None:
                    other_codes.append((number, "has other codes than its answers give now."))
                else:
                    self._finished[key] = results
        for number, _ in lines.values():
            damaged.append((number, "is for a text or a variable that is not in this run."))
        if damaged or other_codes:
            raise self._unusable(damaged, other_codes)
        line_end = b"" if held.endswith(b"\n", 0, end) else b"\n"
        if end < len(held) or line_end:
            self._mend(end, line_end)
        logger.info(
            "Going on with the state file %s: %d of the %d texts are finished.",
            self.path,
            self._texts_finished(),
            len(self._plan.units),
        )

    def _unusable(self, damaged: list[_Problem], other_codes: list[_Problem]) -> ValueError:
        problems = sorted(damaged + other_codes)
        count = len(problems)
        named = [f"- Line {number} {words}\n" for number, words in problems[:_LISTED]]
        if count > _LISTED:
            named.append(f"- and {count - _LISTED:,} more.\n")
        why = [self._changed_since()] if other_codes else []
        way_out = "Go back to what the file was started with"
        if damaged or why == [""]:
            why.insert(
                0, "A stop can only cut off the last line, so something else has changed this file."
            )
            way_out = "Put back a copy of it"
        return ValueError(
            f"The state file {self.path} cannot be used, because of {count:,} "
            f"{'line' if count == 1 else 'lines'}:\n{''.join(named)}"
            f"{' '.join(filter(None, why))} Nothing was asked, and the file was left as it is. "
            f"{way_out}, or delete the lines named here: their texts are then asked again."
        )

    def _changed_since(self) -> str:
        """What outside the file can make its answers give other codes, or nothing."""
        from reliacode import __version__  # here, because the package imports this module

        versions = f"({self._version} in the file, {__version__} now)"
        if __version__ == self._version:
            return "The check of a rule may have changed." if self._plan.rules else ""
        if self._plan.rules:
            return f"The check of a rule may have changed, or the version of reliacode {versions}."
        return f"The version of reliacode has changed {versions}."

    def _mend(self, end: int, line_end: bytes) -> None:
        """Take away what a stop left of the last line, or add the line end that it did not get."""
        self._check_unchanged()
        with self.path.open("r+b") as file:
            file.truncate(end)
            file.seek(end)
            file.write(line_end)
            file.flush()
            os.fsync(file.fileno())
        self._size = end + len(line_end)

    def _check_unchanged(self) -> None:
        """Never write after another program: both would ask for the same texts."""
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            size = None
        if size != self._size:
            raise RuntimeError(
                f"The state file {self.path} has changed since this run last wrote to it. Another "
                "program may be using it, and only one can at a time. This run stopped and wrote "
                "nothing more to it. Let the other program finish, or stop it, and make the same "
                "call again."
            )

    def _texts_finished(self) -> int:
        """How many texts have an answer for every variable."""
        plan = self._plan
        labels = ["+".join(plan.names)] if plan.recipe == "per_unit" else plan.names
        return sum(
            all((unit, label) in self._finished for label in labels) for unit, _ in plan.units
        )

    def results_of(self, task: "_VariableTask | _UnitTask") -> "list[CodingResult] | None":
        """The task's results, if its answers are in the file."""
        return self._finished.get((task.unit, task.work.label))

    def add(self, task: "_VariableTask | _UnitTask", results: "list[CodingResult]") -> None:
        """Add a finished task as one line, and wait until it is on the disk."""
        codes = {result.variable: result.code for result in results}
        line = _as_line(_FinishedLine(unit=task.unit, codes=codes, responses=task.responses))
        self._check_unchanged()
        with self.path.open("ab") as file:
            file.write(line)
            file.flush()
            os.fsync(file.fileno())
        self._size += len(line)
        self._finished[task.unit, task.work.label] = results
        self._added = True

    def explain(self, error: Exception) -> None:
        """Say in the error that stopped the run how far it came, and how to go on."""
        done, every = self._texts_finished(), len(self._plan.units)
        words = "No text is finished yet. Once the problem is solved, make the same call again."
        if done:
            are, their = ("is", "its") if done == 1 else ("are", "their")
            words = (
                f"{done:,} of the {every:,} texts {are} finished, and {their} answers are in "
                f"{self.path}. Once the problem is solved, make the same call again: it asks only "
                "for the rest."
            )
        error.args = (f"{error}\n{words}", *error.args[1:])

    def dated(self, run: "CodingRun") -> "CodingRun":
        """The run, with the version that started it. When this call added nothing, the run ended
        with its last answer, and not now."""
        changes: dict[str, Any] = {"reliacode_version": self._version}
        if not self._added:
            times = [answer.created_at for result in run.results for answer in result.responses]
            changes["finished_at"] = max([self.started_at, *times])
        return run.model_copy(update=changes)


def _finished_lines(
    held: bytes,
) -> tuple[dict[_Key, tuple[int, _FinishedLine]], list[_Problem], int]:
    """The finished lines by text and variable, each with its number, then the lines that cannot be
    read, and where the file ends without a last line that a stop cut off."""
    kept: dict[_Key, tuple[int, _FinishedLine]] = {}
    damaged: list[_Problem] = []
    end = len(held)
    lines = held.split(b"\n")  # nothing else ends a line: an answer can hold a U+2028
    filled = [number for number, raw in enumerate(lines, 1) if raw.strip()]
    for number in filled[1:]:
        try:
            data = json.loads(lines[number - 1])
        except ValueError:
            if number == filled[-1]:
                end = sum(len(raw) + 1 for raw in lines[: number - 1])
            else:
                damaged.append((number, "is not complete JSON."))
            continue
        try:
            line = _FinishedLine.model_validate(data)
        except (ValueError, CredentialFieldError):
            damaged.append((number, "is not a line that code() writes."))
            continue
        earlier = kept.setdefault((line.unit, "+".join(line.codes)), (number, line))[0]
        if earlier != number:
            damaged.append((number, f"repeats line {earlier} ({_task_name(line)})."))
    return kept, damaged, end


def _results_again(
    task: "_VariableTask | _UnitTask", line: _FinishedLine
) -> "list[CodingResult] | None":
    """The task's results from the answers in the file, which go through the check that a fresh
    answer goes through. ``None`` when that gives other codes than the line has."""
    for response in line.responses:
        if task.done:
            return None
        task.take(response, record=False)
    if not task.done:
        return None
    results = task.results()
    return results if {result.variable: result.code for result in results} == line.codes else None


def _task_name(line: _FinishedLine) -> str:
    text = f'the text "{line.unit}"' if isinstance(line.unit, str) else f"text {line.unit}"
    return f'{text}, variable "{next(iter(line.codes))}"' if len(line.codes) == 1 else text


def _same_file(one: Path, other: Path) -> bool:
    try:
        return os.path.samefile(one, other)
    except OSError:  # one of them is not there yet
        return one.resolve() == other.resolve()


def _not_a_state_file(path: Path) -> ValueError:
    return ValueError(
        f"The file {path} is not a state file that this version of code() can read. It was left "
        "as it is. Give the run another file name, or check the path."
    )


def _write_whole(path: Path, content: bytes) -> None:
    """Write a file in full, by way of a file beside it, so that it is never half written."""
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)
