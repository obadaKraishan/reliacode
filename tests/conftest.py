import os
import socket
from collections.abc import Iterator

import pytest

from helpers import MINIMAL, NetworkBlockedError, few_gold_in_notes
from reliacode import _disk, prevalence


def _blocked(*args: object, **kwargs: object) -> None:
    raise NetworkBlockedError("Tests must not use the network. Answer with a mock transport.")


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
