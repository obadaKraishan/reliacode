"""What reliacode writes survives a loss of power: the lines of a ledger and both kinds of state
file wait until the drive has them, before the next request goes out.

No test cuts the power. A stand-in for the drive keeps only what was waited for, and that is what a
loss of power would leave."""

import errno
import itertools
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import reliacode
from helpers import FIXTURES, NOON, FakeBatchAPI, FakeClock
from reliacode import (
    AnthropicBackend,
    BackendError,
    BatchRun,
    FakeBackend,
    Ledger,
    _disk,
    code_in_batches,
)
from state_case import CALLS, CODEBOOK, RECIPES, RULE, TEXTS, coded, model

#: This system's own calls, which conftest.py turns off for the tests.
FCNTL, FSYNC = _disk.fcntl, os.fsync
OPEN = os.open
WINDOWS = sys.platform == "win32"


class Drive:
    """A stand-in for a drive. It has each file as it was at the last wait for that file, and the
    names in the folder as they were at the last wait for the folder. On Windows, no program can
    open a folder, and a wait for a file takes the file's name along."""

    def __init__(self, folder: Path, as_on_windows: bool) -> None:
        self.folder = folder
        self.as_on_windows = as_on_windows
        self.waits: list[str] = []
        self._data: dict[int, bytes] = {}
        self._names: dict[str, int] = {}

    def wait(self, handle: int) -> None:
        number = os.fstat(handle).st_ino
        files = {path.stat().st_ino: path for path in self.folder.iterdir()}
        if number in files:
            name = files[number].name
            self._data[number] = files[number].read_bytes()
            self.waits.append(name)
            if self.as_on_windows:  # the name that it had before is gone
                self._names = {old: of for old, of in self._names.items() if of != number}
                self._names[name] = number
        else:
            assert number == self.folder.stat().st_ino
            self._names = {path.name: number for number, path in files.items()}
            self._data = {number: self._data[number] for number in files if number in self._data}
            self.waits.append("the folder")

    def left(self) -> dict[str, bytes]:
        """What a loss of power would leave now. A file that nobody waited for is empty."""
        return {name: self._data.get(number, b"") for name, number in self._names.items()}

    def has_everything(self) -> bool:
        return self.left() == {path.name: path.read_bytes() for path in self.folder.iterdir()}

    def name_of(self, file: str) -> str:
        """What is waited for so that the drive has the name of a file."""
        return file if self.as_on_windows else "the folder"


def opens_no_folder(path: object, *settings: object, **more: object) -> int:
    if os.path.isdir(path):  # type: ignore[arg-type]
        raise PermissionError(errno.EACCES, "Permission denied")
    return OPEN(path, *settings, **more)  # type: ignore[arg-type]


@pytest.fixture(params=["as on a Mac and Linux", "as on Windows"])
def drive_under(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Callable[[Path], Drive]:
    """Puts a stand-in for the drive under a folder. Every system tries the way of Windows too."""
    as_on_windows = request.param == "as on Windows"
    if WINDOWS and not as_on_windows:
        pytest.skip("Windows does not let a program open a folder")

    def put(folder: Path) -> Drive:
        stand_in = Drive(folder, as_on_windows)
        monkeypatch.setattr(_disk, "wait_for_drive", stand_in.wait)
        if as_on_windows:
            monkeypatch.setattr(os, "open", opens_no_folder)
        return stand_in

    return put


@pytest.fixture
def drive(tmp_path: Path, drive_under: Callable[[Path], Drive]) -> Drive:
    return drive_under(tmp_path)


# The state file of code() ------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", RECIPES)
def test_at_every_request_the_drive_has_the_finished_texts(
    recipe: str, tmp_path: Path, drive: Drive
) -> None:
    def answer(messages: list[dict[str, str]]) -> str:
        assert drive.has_everything()
        return model(messages)

    state = tmp_path / "run-state.jsonl"
    backend = FakeBackend(answer)
    coded(backend, recipe, state=state)
    assert len(backend.calls) == CALLS[recipe]
    assert drive.has_everything()
    finished = state.read_bytes().count(b"\n") - 1
    assert drive.waits == [
        "run-state.jsonl.partial",  # the first line, before the file gets its name
        drive.name_of("run-state.jsonl"),
        *["run-state.jsonl"] * finished,
    ]


def test_a_mended_last_line_waits_too(tmp_path: Path, drive: Drive) -> None:
    state = tmp_path / "run-state.jsonl"
    coded(FakeBackend(model), state=state)
    state.write_bytes(state.read_bytes()[:-9])

    def answer(messages: list[dict[str, str]]) -> str:
        assert drive.has_everything()
        return model(messages)

    coded(FakeBackend(answer), state=state)
    assert drive.has_everything()


# The ledger --------------------------------------------------------------------------------------


def test_each_line_of_the_ledger_waits(tmp_path: Path, drive: Drive) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    named = [drive.name_of("ledger.jsonl")]
    assert drive.waits == named
    assert drive.has_everything()

    def answer(messages: list[dict[str, str]]) -> str:
        assert drive.has_everything()
        return model(messages)

    coded(FakeBackend(answer), ledger=ledger)
    assert drive.has_everything()
    assert drive.waits == [*named, *["ledger.jsonl"] * CALLS["per_variable"]]
    again = Ledger(tmp_path / "ledger.jsonl")
    assert again.calls == CALLS["per_variable"]
    assert len(drive.waits) == 1 + CALLS["per_variable"]  # opening it again writes nothing


def test_a_line_reaches_the_ledger_before_its_text_is_finished(
    tmp_path: Path, drive: Drive
) -> None:
    """After a loss of power, the ledger never has fewer calls than the state file has answers."""
    ledger, state = Ledger(tmp_path / "ledger.jsonl"), tmp_path / "run-state.jsonl"
    coded(FakeBackend(model), "per_unit", ledger=ledger, state=state)
    named = [drive.name_of("ledger.jsonl"), state.name + ".partial", drive.name_of(state.name)]
    one, two = ["ledger.jsonl", "run-state.jsonl"], ["ledger.jsonl"] * 2 + ["run-state.jsonl"]
    lines = [*one, *two, *one, *two, *two, *one, *two]  # two calls for some of the texts
    assert drive.waits == [*named, *lines]


# Batches -----------------------------------------------------------------------------------------


class LossOfPower(BaseException):
    """The computer goes off. No code expects it, and nothing is written after it."""


def batches(
    api: FakeBatchAPI,
    folder: Path,
    at_request: Callable[[httpx.Request], object] = lambda request: None,
    texts: dict[int | str, str] = TEXTS,
    **settings: object,
) -> BatchRun:
    """A run in batches. ``at_request`` sees every request before the API does."""

    def answer(request: httpx.Request) -> httpx.Response:
        at_request(request)
        return api(request)

    backend = AnthropicBackend(
        "claude-test-model",
        api_key_env="KEY",
        transport=httpx.MockTransport(answer),
        sleep=FakeClock().sleep,
    )
    return code_in_batches(
        CODEBOOK,
        texts,
        backend=backend,
        recipe="per_unit",
        rules=[RULE],
        state=folder / "state.json",
        report=lambda line: None,
        **settings,
    )


def batch_answer(custom_id: str, params: dict) -> str:
    """The scripted coder, as an answer to a request in a batch."""
    system = [{"role": "system", "content": params["system"][0]["text"]}]
    return model(system + params["messages"])


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeBatchAPI:
    monkeypatch.setenv("KEY", "an-invented-key")
    return FakeBatchAPI(batch_answer, polls=0)


def test_the_drive_knows_which_requests_go_out_before_they_do(
    api: FakeBatchAPI, tmp_path: Path, drive: Drive
) -> None:
    def look(request: httpx.Request) -> None:
        assert drive.has_everything()
        if request.method == "POST":
            sending = [one["custom_id"] for one in json.loads(request.read())["requests"]]
            known = json.loads(drive.left()["state.json"])["unconfirmed"]
            assert known["custom_ids"] == sending

    batches(api, tmp_path, look, ledger=Ledger(tmp_path / "ledger.jsonl"))
    assert drive.has_everything()
    assert [len(body["requests"]) for body in api.created()] == [7, 4]


def test_the_lines_of_a_batch_wait_once_together(
    api: FakeBatchAPI, tmp_path: Path, drive: Drive
) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    batches(api, tmp_path, ledger=ledger)
    assert ledger.calls == 11
    saved = ["state.json.partial", drive.name_of("state.json")]
    sent = saved * 2  # before a batch goes out, and when its id has come back
    read = ["ledger.jsonl", *saved]  # the ledger first: then the state file calls them recorded
    named = drive.name_of("ledger.jsonl")
    assert drive.waits == [named, *saved, *sent, *read, *sent, *read]


def test_the_lines_read_before_an_error_wait_too(
    api: FakeBatchAPI, tmp_path: Path, drive: Drive
) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    record = ledger.record

    def failing(entry: object) -> None:
        if ledger.calls == 3:
            raise LossOfPower
        record(entry)  # type: ignore[arg-type]

    ledger.record = failing  # type: ignore[method-assign]
    with pytest.raises(LossOfPower):
        batches(api, tmp_path, ledger=ledger)
    assert (tmp_path / "ledger.jsonl").read_bytes().count(b"\n") == 3
    assert drive.has_everything()


#: A run without a stop makes six requests: twice a batch, a look whether it ended, its results.
@pytest.mark.parametrize("got_there", [False, True], ids=["before it goes out", "after it arrived"])
@pytest.mark.parametrize("at", range(1, 7))
def test_after_a_loss_of_power_nothing_is_sent_and_paid_twice(
    at: int,
    got_there: bool,
    api: FakeBatchAPI,
    tmp_path: Path,
    drive_under: Callable[[Path], Drive],
) -> None:
    (whole := tmp_path / "whole").mkdir()
    expected = batches(FakeBatchAPI(batch_answer, polls=0), whole).run.table()
    (folder := tmp_path / "computer").mkdir()
    drive = drive_under(folder)
    count = itertools.count(1)

    def cut(request: httpx.Request) -> None:
        if next(count) == at:
            if got_there:
                api(request)
            raise LossOfPower

    with pytest.raises(LossOfPower):
        batches(api, folder, cut, ledger=Ledger(folder / "ledger.jsonl"))
    left = drive.left()
    for path in folder.iterdir():
        path.unlink()
    for name, content in left.items():
        (folder / name).write_bytes(content)

    ledger = Ledger(folder / "ledger.jsonl")
    found: dict[str, object] = {}
    if at in (1, 4):  # a batch was going out: only the Console can tell whether it arrived
        with pytest.raises(BackendError) as lost:
            batches(api, folder, ledger=ledger)
        assert lost.value.reason == "batch_unconfirmed"
        found = {"adopt_batch": list(api.batches)[-1]} if got_there else {}
        found = found or {"resubmit_unconfirmed": True}
    run = batches(api, folder, ledger=ledger, **found)
    assert run.run.table() == expected
    sent = [one["custom_id"] for body in api.created() for one in body["requests"]]
    assert len(sent) == len(set(sent)) == 11
    assert sorted(line.custom_id for line in ledger.entries()) == sorted(sent)


# What is written ---------------------------------------------------------------------------------


@pytest.fixture
def real_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_disk, "fcntl", FCNTL)
    monkeypatch.setattr(os, "fsync", FSYNC)


@pytest.mark.usefixtures("real_calls")
def test_the_waits_change_no_byte_of_the_files(
    api: FakeBatchAPI, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The version before the waits wrote the two fixtures, with the same calls. A test in
    test_code_state.py does the same for the state file of code(). The state file of batches has the
    line ends of the system that writes it, and the fixture comes from a Mac."""
    for module in (reliacode.backends, reliacode.coding, reliacode.batches):
        monkeypatch.setattr(module, "utc_now", lambda: NOON)
    texts = dict(list(TEXTS.items())[:4])
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: NOON)
    coded(FakeBackend(model, tokens=(40, 6)), "per_unit", texts=texts, ledger=ledger)
    batches(api, tmp_path, texts=texts, ledger=ledger)
    for name, before in (
        ("ledger.jsonl", "ledger_v3.jsonl"),
        ("state.json", "batch_state_v1.json"),
    ):
        expected = (FIXTURES / before).read_bytes()
        if name == "state.json":
            expected = expected.replace(b"\n", os.linesep.encode())
        assert (tmp_path / name).read_bytes() == expected


# How to wait -------------------------------------------------------------------------------------

FULL_SYNC = 51


def said(number: int | None) -> None:
    if number is not None:
        raise OSError(number, os.strerror(number))


def waits(
    monkeypatch: pytest.MonkeyPatch, mac_says: object = None, fsync_says: int | None = None
) -> list[str]:
    """The calls that ``wait_for_drive`` makes for the handle 7, on a stand-in for a system.
    ``mac_says`` is how a Mac's drive answers, or the name of another system."""
    made: list[str] = []

    def full_sync(handle: int, request: int) -> None:
        assert (handle, request) == (7, FULL_SYNC)
        made.append("F_FULLFSYNC")
        said(mac_says)  # type: ignore[arg-type]

    def fsync(handle: int) -> None:
        assert handle == 7
        made.append("fsync")
        said(fsync_says)

    systems = {"linux": SimpleNamespace(fcntl=full_sync), "windows": None}
    mac = SimpleNamespace(fcntl=full_sync, F_FULLFSYNC=FULL_SYNC)
    with monkeypatch.context() as patch:
        patch.setattr(_disk, "fcntl", systems.get(mac_says, mac))  # type: ignore[call-overload]
        patch.setattr(os, "fsync", fsync)
        try:
            _disk.wait_for_drive(7)
        except OSError as error:
            made.append(errno.errorcode[error.errno])
    return made


def test_a_mac_asks_the_drive_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    assert waits(monkeypatch) == ["F_FULLFSYNC"]


@pytest.mark.parametrize("answer", [errno.ENOTSUP, errno.ENOTTY, errno.EINVAL, errno.ENODEV])
def test_a_drive_that_does_not_know_the_request_gets_the_usual_one(
    answer: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert waits(monkeypatch, answer) == ["F_FULLFSYNC", "fsync"]


@pytest.mark.parametrize("system", ["linux", "windows"])
def test_other_systems_use_fsync(system: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert waits(monkeypatch, system) == ["fsync"]


@pytest.mark.parametrize("failure", [errno.EIO, errno.ENOSPC, errno.EDQUOT])
def test_a_drive_that_could_not_write_is_never_passed_over(
    failure: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = errno.errorcode[failure]
    assert waits(monkeypatch, failure) == ["F_FULLFSYNC", name]
    assert waits(monkeypatch, errno.ENOTSUP, failure) == ["F_FULLFSYNC", "fsync", name]
    assert waits(monkeypatch, "linux", failure) == ["fsync", name]


def test_what_no_system_can_wait_for_does_not_stop_a_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Such as /dev/null on Linux, or a folder on some network drives."""
    assert waits(monkeypatch, "linux", errno.EINVAL) == ["fsync"]
    assert waits(monkeypatch, errno.ENOTSUP, errno.ENOTSUP) == ["F_FULLFSYNC", "fsync"]


def test_a_folder_that_cannot_be_opened_does_not_stop_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither does a file that another program keeps for itself, which Windows allows."""

    def refused(path: object, flags: int) -> int:
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(os, "open", refused)
    _disk.wait_for_name(tmp_path / "run-state.json")


@pytest.mark.usefixtures("real_calls")
def test_the_real_calls_of_this_system_work(tmp_path: Path) -> None:
    path = tmp_path / "run-state.json"
    for content in (b"the first\n", b"the second, which takes its place\n"):
        _disk.write_whole(path, content)
        assert path.read_bytes() == content
        assert list(tmp_path.iterdir()) == [path]
    if sys.platform == "darwin":
        assert FCNTL.F_FULLFSYNC == FULL_SYNC
