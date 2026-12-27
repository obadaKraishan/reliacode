"""A request to this computer never goes through a proxy. A request to any other address still does.
When the proxy refuses it, the user learns that no server got it. When the proxy could not reach the
server, the request is tried again.

Two servers on this computer take part. One answers as a model would, and the other plays the proxy.
Both keep what they were asked. Nothing leaves the computer: only these two servers can be reached,
and only a name of this computer can be looked up."""

import json
import socket
import threading
import traceback
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingTCPServer

import certifi
import httpx
import pytest

import reliacode
from helpers import (
    MINIMAL,
    FakeClock,
    FakeServer,
    NetworkBlockedError,
    anthropic_message,
    completion,
)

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
        if self.server.refusal is not None and len(self.server.asked) > self.server.lets_through:
            return self.refuse()
        message = anthropic_message if self.path.endswith("/messages") else completion
        answer = json.dumps(message(self.server.answer)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def do_CONNECT(self) -> None:
        """For an https address, a proxy is first asked for a way to the server."""
        self.server.asked.append((self.path, False))
        self.refuse()

    def refuse(self) -> None:
        self.send_response(*self.server.refusal)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args: object) -> None:
        """Nothing goes to the screen."""


class LocalServer(ThreadingTCPServer):
    """A server on this computer. ``asked`` has the path of each request, and whether it held the
    text. A proxy gets the whole address as the path. With a ``refusal``, a status and the words
    after it, it refuses every request after the first ones that it ``lets_through``."""

    daemon_threads = True

    def __init__(self, answer: str) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.answer = answer
        self.refusal: tuple[int, str] | None = None
        self.lets_through = 0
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


def ask(kind: type, address: str, **more: object) -> str:
    """Ask the model at an address about the text, and say where the answer came from."""
    settings = {"base_url": address, "model": "tiny-model", "max_retries": 0} | more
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


# A proxy that refuses ---------------------------------------------------------------------------

PASSWORD = "a-made-up-password"
#: What the user reads, and then what they read when the proxy asks who they are.
REFUSED = (
    "The request to {base_url} did not reach the model's server. This computer sends its requests "
    "through a proxy, and the proxy refused to pass this one on ({answer}). Your key and the model "
    "are not the cause. Ask the people who run your network, such as your university's IT help "
    "desk, to let requests to models.example.org through."
)
WANTS_A_LOGIN = (
    "The request to {base_url} did not reach the model's server. This computer sends its requests "
    "through a proxy, and the proxy refused to pass this one on ({answer}): it wants a user name "
    "and a password, or it did not accept the ones it got. Your key and the model are not the "
    "cause. Ask the people who run your network, such as your university's IT help desk, how to "
    "sign in to the proxy."
)
BASE_URL = {
    reliacode.OpenAICompatibleBackend: "://models.example.org/v1",
    reliacode.AnthropicBackend: "://models.example.org",
}


def stopped(
    kind: type, scheme: str, reason: str = "proxy_refused", **more: object
) -> reliacode.BackendError:
    """Ask the model, and give the error. Its reason says that no server got the request."""
    with pytest.raises(reliacode.BackendError) as caught:
        ask(kind, f"{scheme}://models.example.org", **{"max_retries": 3} | more)
    error = caught.value
    assert (error.reason, error.status) == (reason, None)
    assert error.endpoint == f"{scheme}://models.example.org{PATHS[kind]}"
    return error


@pytest.mark.parametrize("kind", PATHS)
@pytest.mark.parametrize(
    ("status", "answer", "words"),
    [
        (403, "403 Forbidden", REFUSED),
        (407, "407 Proxy Authentication Required", WANTS_A_LOGIN),
        (429, "429 Too Many Requests", REFUSED),
        (499, "499", REFUSED),
    ],
)
def test_a_proxy_that_refuses_is_named_without_its_address(
    status: int,
    answer: str,
    words: str,
    kind: type,
    servers: tuple[LocalServer, LocalServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The address can hold a password. The proxy can say anything, so its own words stay out."""
    model, proxy = servers
    address = f"127.0.0.1:{proxy.port}"
    proxy.refusal = (status, f"{address} refuses someone:{PASSWORD}")
    monkeypatch.setenv("HTTPS_PROXY", f"http://someone:{PASSWORD}@{address}")
    error = stopped(kind, "https")
    assert str(error) == words.format(base_url=f"https{BASE_URL[kind]}", answer=answer)
    shown = "".join(traceback.format_exception(error)) + repr(error) + repr(vars(error))
    assert PASSWORD not in shown and address not in shown
    assert proxy.asked == [("models.example.org:443", False)]  # asked once, and without the text
    assert model.asked == []


@pytest.mark.parametrize("kind", PATHS)
def test_a_proxy_that_wants_a_password_is_known_at_an_http_address_too(
    kind: type, servers: tuple[LocalServer, LocalServer], monkeypatch: pytest.MonkeyPatch
) -> None:
    """There, a refusal comes as if the server had sent it. But no model's server sends 407."""
    _, proxy = servers
    proxy.refusal = (407, "Sign in first")
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy.port}")
    assert str(stopped(kind, "http")) == WANTS_A_LOGIN.format(
        base_url=f"http{BASE_URL[kind]}", answer="407 Proxy Authentication Required"
    )
    assert len(proxy.asked) == 1


@pytest.mark.parametrize("kind", PATHS)
@pytest.mark.parametrize(
    ("said", "words"),
    [
        ("Proxy Server could not connect: Connection refused.", REFUSED),
        ("Invalid username/password", WANTS_A_LOGIN),
        ("Requested GSSAPI from proxy server, but got USERNAME/PASSWORD.", WANTS_A_LOGIN),
    ],
)
def test_a_refusal_without_a_status_is_given_as_httpx_words_it(
    said: str, words: str, kind: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SOCKS proxy sends no words of its own."""

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ProxyError(said)

    monkeypatch.setenv("TEST_KEY", "not-a-real-key")
    assert str(stopped(kind, "https", transport=httpx.MockTransport(refuse))) == words.format(
        base_url=f"https{BASE_URL[kind]}", answer=said.removesuffix(".")
    )


def test_a_run_goes_on_when_the_proxy_lets_it_through_again(
    servers: tuple[LocalServer, LocalServer], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The proxy refuses the third request, and the state file keeps the first two answers."""
    _, proxy = servers
    proxy.answer, proxy.refusal, proxy.lets_through = '{"code": "positive"}', (407, "Again"), 2
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy.port}")
    ledger = reliacode.Ledger(tmp_path / "ledger.jsonl")

    def run() -> reliacode.CodingRun:
        return reliacode.code(
            reliacode.parse_codebook(MINIMAL),
            {name: f"Invented text {name}." for name in ("t1", "t2", "t3")},
            backend=reliacode.OpenAICompatibleBackend("http://models.example.org/v1", "tiny-model"),
            ledger=ledger,
            state=tmp_path / "run-state.jsonl",
        )

    with pytest.raises(reliacode.BackendError) as caught:
        run()
    assert caught.value.reason == "proxy_refused"
    assert "2 of the 3 texts are finished" in str(caught.value)
    last = ledger.entries()[-1]
    assert (last.outcome, last.error_reason, last.http_status) == ("failed", "proxy_refused", None)

    proxy.refusal = None
    assert [result.code for result in run().results] == ["positive"] * 3
    assert len(proxy.asked) == 4  # the third text is the only one that was sent again


# A proxy that could not reach the server ---------------------------------------------------------

COULD_NOT_REACH = (
    "The request to {base_url} did not reach the model's server. This computer sends its requests "
    "through a proxy, and the proxy could not reach the server ({answer}){often}. Your key and the "
    "model are not the cause. This is usually temporary: try again later. If it goes on, check the "
    "address in base_url."
)


@pytest.mark.parametrize("kind", PATHS)
@pytest.mark.parametrize(
    ("status", "answer"),
    [
        (500, "500 Internal Server Error"),
        (502, "502 Bad Gateway"),
        (503, "503 Service Unavailable"),
        (504, "504 Gateway Timeout"),
        (599, "599"),
    ],
)
def test_a_proxy_that_could_not_reach_the_server_is_asked_again(
    status: int,
    answer: str,
    kind: type,
    servers: tuple[LocalServer, LocalServer],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """As often as ``max_retries`` says, like a server with the same status. As in a refusal, the
    proxy's address and its own words stay out, also out of the log."""
    model, proxy = servers
    address, clock = f"127.0.0.1:{proxy.port}", FakeClock(step=0)
    proxy.refusal = (status, f"{address} does not know someone:{PASSWORD}")
    monkeypatch.setenv("HTTPS_PROXY", f"http://someone:{PASSWORD}@{address}")
    error = stopped(kind, "https", "proxy_error", sleep=clock.sleep, clock=clock)
    assert clock.sleeps == [1.0, 2.0, 4.0]
    assert proxy.asked == [("models.example.org:443", False)] * 4
    assert model.asked == []
    assert str(error) == COULD_NOT_REACH.format(
        base_url=f"https{BASE_URL[kind]}",
        answer=answer,
        often=", 4 times in a row over 7 seconds",
    )
    tries = [message for message in caplog.messages if "trying again" in message]
    assert len(tries) == 3
    assert all(f"could not be reached by the proxy ({answer});" in message for message in tries)
    shown = "".join(traceback.format_exception(error)) + repr(vars(error)) + caplog.text
    assert PASSWORD not in shown and address not in shown


@pytest.mark.parametrize("kind", PATHS)
def test_the_next_try_gets_the_answer(kind: type, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_KEY", "not-a-real-key")
    message = anthropic_message if kind is reliacode.AnthropicBackend else completion
    busy, clock = httpx.ProxyError("503 Service Unavailable"), FakeClock()
    server = FakeServer(busy, httpx.Response(200, json=message("from the model")))
    settings = {"transport": server.transport, "sleep": clock.sleep, "max_retries": 1}
    assert ask(kind, "https://models.example.org", **settings) == "from the model"
    assert len(server.requests) == 2
    assert clock.sleeps == [1.0]


@pytest.mark.parametrize("kind", PATHS)
def test_without_another_try_the_error_does_not_count_the_tries(
    kind: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_KEY", "not-a-real-key")
    server = FakeServer(httpx.ProxyError("504 Gateway Timeout"))
    error = stopped(kind, "https", "proxy_error", max_retries=0, transport=server.transport)
    assert str(error) == COULD_NOT_REACH.format(
        base_url=f"https{BASE_URL[kind]}", answer="504 Gateway Timeout", often=""
    )
    assert len(server.requests) == 1
