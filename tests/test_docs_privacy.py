"""What docs/privacy.md says of the requests and the files, checked on those of the quickstart. The
tests of the ledger, the state files and the methods text go through the harder cases."""

import re
import socket
from pathlib import Path

import httpx
import pytest

import reliacode
from quickstart_case import do_the_quickstart

GUIDE = (Path(__file__).parent.parent / "docs" / "privacy.md").read_text(encoding="utf-8")
#: The files that the quickstart leaves behind, besides the ones that the reader wrote.
KEPT = ("ledger.jsonl", "methods.md", "supplement.md")


def test_what_leaves_the_computer_and_what_the_files_keep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = do_the_quickstart(tmp_path, monkeypatch)
    comments, backend = done.names["comments"], done.names["backend"]
    sent = [request.content.decode() for request in done.requests]
    # The quickstart only names the state file, so the same run is made once more with one.
    state = tmp_path / "run-state.jsonl"
    reliacode.code(done.names["codebook"], comments, backend=backend, state=state)
    with_ids = [done.names["run"].model_dump_json(), state.read_text(encoding="utf-8")]
    files = {name: (tmp_path / name).read_text(encoding="utf-8") for name in KEPT}
    assert {request.url.host for request in done.requests} == {"localhost"}
    for (unit, text), request in zip(comments.items(), sent, strict=True):
        its_id = re.compile(rf"\b{unit}\b")
        assert text in request and "closing Main Street to cars" in request
        assert not its_id.search(request)
        assert all(its_id.search(kept) and text not in kept for kept in with_ids)
        for name, kept in files.items():
            assert text not in kept and not its_id.search(kept), (unit, name)
    assert "maya" in files["methods.md"] and "maya" in files["supplement.md"]
    assert '"text_length":' in files["ledger.jsonl"]


def test_a_proxy_gets_no_text_that_is_meant_for_this_computer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """reliacode avoids it by itself. Another program does so with the setting that the guide gives.
    Nothing is sent here: whoever wants to open a connection is refused, and the address is written
    down."""
    ((name, value),) = re.findall(r"`(NO_PROXY)=(\S+)`", GUIDE)
    for each in (name, name.lower(), "http_proxy"):
        monkeypatch.delenv(each, raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example.org:3128")
    this_computer = [("localhost", 11434), ("127.0.0.1", 11434)]
    asked = []

    def refuse(address: tuple[str, int], *args: object, **settings: object) -> None:
        asked.append(address)
        raise ConnectionRefusedError

    def another_program() -> list[tuple[str, int]]:
        asked.clear()
        for host, port in this_computer:
            with pytest.raises(httpx.ConnectError):
                httpx.post(f"http://{host}:{port}/api/chat", json={"prompt": "An invented text."})
        return [*asked]

    monkeypatch.setattr(socket, "create_connection", refuse)
    codebook = reliacode.load_codebook("examples/codebooks/incivility.yaml")
    for host, port in this_computer:
        backend = reliacode.OpenAICompatibleBackend(f"http://{host}:{port}/v1", "granite4:3b")
        with pytest.raises(reliacode.BackendError) as error:
            reliacode.code(codebook, ["An invented text."], backend=backend)
        assert error.value.reason == "no_server"
    assert {*asked} == {*this_computer}
    assert another_program() == [("proxy.example.org", 3128)] * 2
    monkeypatch.setenv(name, value)
    assert another_program() == this_computer
