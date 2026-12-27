"""A request to this computer never goes through a proxy. A request to any other address still does.

Two servers on this computer take part. One answers as a model would, and the other plays the proxy.
Both keep what they were asked. Nothing leaves the computer: only these two servers can be reached,
and only a name of this computer can be looked up."""

import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingTCPServer

import certifi
import httpx
import pytest

import reliacode
from helpers import NetworkBlockedError, anthropic_message, completion

#: The real function, kept before the tests block it.
CONNECT = socket.socket.connect
TEXT = "An invented text."
#: Both backends that take an address, with the path that each one asks.
PATHS = {
    reliacode.OpenAICompatibleBackend: "/v1/chat/completions",
    reliacode.AnthropicBackend: "/v1/messages",
}
THIS_COMPUTER = [
    "localhost",
    "127.0.0.1",
    "127.0.0.2",
    "127.1",
    "0.0.0.0",
    "[::1]",
    "study.localhost",
    "LOCALHOST",
    "localhost.",
]
#: The first two are ordinary servers, and the others only look like this computer.
ELSEWHERE = [
    "models.example.org",
    "192.168.1.20",
    "localhost.example.org",
    "notlocalhost",
    "127.0.0.1.example.org",
]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"])).decode()
        self.server.asked.append((self.path, TEXT in body))
        message = anthropic_message if self.path.endswith("/messages") else completion
        answer = json.dumps(message(self.server.answer)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *args: object) -> None:
        """Nothing goes to the screen."""


class LocalServer(ThreadingTCPServer):
    """A server on this computer. ``asked`` has the path of each request, and whether it held the
    text. A proxy gets the whole address as the path."""

    daemon_threads = True

    def __init__(self, answer: str) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.answer = answer
        self.asked: list[tuple[str, bool]] = []
        self.port = self.server_address[1]
        threading.Thread(target=self.serve_forever, args=(0.01,), daemon=True).start()

    def __exit__(self, *args: object) -> None:
        self.shutdown()
        super().__exit__(*args)


@pytest.fixture
def servers(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[LocalServer, LocalServer]]:
    """The model's server and the proxy. No proxy is set yet, and ``NO_PROXY`` is not set either."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setenv("TEST_KEY", "not-a-real-key")
    with LocalServer("from the model") as model, LocalServer("from the proxy") as proxy:

        def look_up(host: str, port: int, *args: object, **settings: object) -> list[tuple]:
            if host not in {name.strip("[]") for name in THIS_COMPUTER}:
                raise NetworkBlockedError(f"{host} is not a name of this computer.")
            return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", port))]

        def connect(self: socket.socket, address: tuple[str, int]) -> None:
            if address not in [model.server_address, proxy.server_address]:
                raise NetworkBlockedError(f"{address} is not one of the two servers.")
            CONNECT(self, address)

        monkeypatch.setattr(socket, "getaddrinfo", look_up)
        monkeypatch.setattr(socket.socket, "connect", connect)
        yield model, proxy


def ask(kind: type, address: str) -> str:
    """Ask the model at an address about the text, and say where the answer came from."""
    settings = {"base_url": address, "model": "tiny-model", "max_retries": 0}
    if kind is reliacode.AnthropicBackend:
        settings["api_key_env"] = "TEST_KEY"
    else:
        settings["base_url"] += "/v1"
    return kind(**settings).complete([{"role": "user", "content": TEXT}]).text


@pytest.mark.parametrize("kind", PATHS)
@pytest.mark.parametrize("setting", ["HTTP_PROXY", "ALL_PROXY"])
@pytest.mark.parametrize("host", THIS_COMPUTER)
def test_a_request_to_this_computer_never_goes_through_a_proxy(
    host: str,
    setting: str,
    kind: type,
    servers: tuple[LocalServer, LocalServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, proxy = servers
    monkeypatch.setenv(setting, f"http://127.0.0.1:{proxy.port}")
    assert ask(kind, f"http://{host}:{model.port}") == "from the model"
    assert model.asked == [(PATHS[kind], True)]
    assert proxy.asked == []


@pytest.mark.parametrize("kind", PATHS)
@pytest.mark.parametrize("setting", ["HTTP_PROXY", "ALL_PROXY"])
@pytest.mark.parametrize("host", ELSEWHERE)
def test_a_request_to_any_other_address_still_goes_through_the_proxy(
    host: str,
    setting: str,
    kind: type,
    servers: tuple[LocalServer, LocalServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, proxy = servers
    monkeypatch.setenv(setting, f"http://127.0.0.1:{proxy.port}")
    assert ask(kind, f"http://{host}:{model.port}") == "from the proxy"
    assert proxy.asked == [(f"http://{host}:{model.port}{PATHS[kind]}", True)]
    assert model.asked == []


@pytest.mark.parametrize("host", ["localhost", "models.example.org"])
def test_a_certificate_of_its_own_counts_for_a_server_on_this_computer_too(
    host: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """httpx leaves out ``SSL_CERT_FILE`` together with the proxy, but here only the proxy should
    go. The file has one certificate, and the list that httpx uses without it has many."""
    many, end = Path(certifi.where()).read_text(encoding="utf-8"), "-----END CERTIFICATE-----\n"
    (tmp_path / "one.pem").write_text(many[: many.index(end)] + end, encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "one.pem"))
    make, made = httpx.create_ssl_context, []
    for module in (httpx, httpx._transports.default):
        monkeypatch.setattr(
            module, "create_ssl_context", lambda *a, **k: made.append(make(*a, **k)) or made[-1]
        )
    reliacode.OpenAICompatibleBackend(f"https://{host}:8443/v1", "tiny-model")
    assert {len(context.get_ca_certs()) for context in made} == {1}
