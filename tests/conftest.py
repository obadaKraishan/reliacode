import os
import shutil
import socket
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import study_scripts
from helpers import MINIMAL, NetworkBlockedError, few_gold_in_notes
from reliacode import _disk, prevalence


def _blocked(*args: object, **kwargs: object) -> None:
    raise NetworkBlockedError("Tests must not use the network. Answer with a mock transport.")


def pytest_terminal_summary(terminalreporter: "pytest.TerminalReporter") -> None:
    """One line at the end when the texts of the case studies come from another version."""
    line = study_scripts.other_versions()
    if line is not None:
        terminalreporter.write_line(line)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test runs with sockets blocked, so no test can reach a real server. Only the tests in
    test_proxy.py open the way again, to two servers of their own on this computer."""
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)


@pytest.fixture(autouse=True)
def _no_waiting_for_the_drive(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wait takes a Mac some milliseconds, and the tests write thousands of lines. What waits for
    the drive, and when, is in test_loss_of_power.py, which also tries the real calls."""
    monkeypatch.setattr(_disk, "fcntl", None)
    monkeypatch.setattr(os, "fsync", lambda handle: None)


@pytest.fixture(scope="session", autouse=True)
def _no_copy_of_downloaded_texts() -> Iterator[None]:
    """A test that copies the ``data/`` of a case study leaves the downloaded texts in the folder
    for temporary files. It fails here instead, also where nobody has downloaded any."""
    copytree = shutil.copytree

    def checked(
        src: str | os.PathLike[str],
        dst: str | os.PathLike[str],
        symlinks: bool = False,
        ignore: Callable[[str, list[str]], set[str]] | None = None,
        *args: object,
        **settings: object,
    ) -> str | os.PathLike[str]:
        assert not study_scripts.takes_downloaded_texts(Path(src), ignore), (
            f"A copy of {os.fspath(src)} would take downloaded texts along. Copy the examples "
            "with copy_examples() of tests/study_scripts.py, which leaves every data/ out."
        )
        return copytree(src, dst, symlinks, ignore, *args, **settings)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(shutil, "copytree", checked)
        yield


@pytest.fixture(scope="session", autouse=True)
def _few_gold_agrees_with_the_notes() -> Iterator[None]:
    """Every category that any test estimates is checked here: ``few_gold`` says where there are
    few gold units exactly when the notes do. A methods text reads the field, not the notes."""
    make = prevalence._category

    def checked(*args: object, **kwargs: object) -> prevalence.CategoryPrevalence:
        category = make(*args, **kwargs)
        assert category.few_gold == few_gold_in_notes(category.notes)
        return category

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prevalence, "_category", checked)
        yield


@pytest.fixture
def minimal_yaml() -> str:
    return MINIMAL
