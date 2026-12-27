"""docs/quickstart.md, typed into this system's own terminal: its lines put the built package into a
fresh environment, and its Python runs there, with a stand-in for Ollama on this computer.

The other tests run the source as it lies in the repository. They would not notice a file that is
missing in the package, nor a line of the page that this system does not know. The lines get the
packages that reliacode needs from the internet, so these tests run only where RELIACODE_DIST names
the folder with the built package, as in three jobs of the checks: "Windows", "macOS", and "Newest
versions" for Linux."""

import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingTCPServer
from typing import NamedTuple

import pytest

from quickstart_case import FILES, PAGE, PYTHON, SHOWN, reply, unquoted

if "RELIACODE_DIST" not in os.environ:
    pytest.skip("RELIACODE_DIST names no folder with a built package", allow_module_level=True)
(WHEEL,) = Path(os.environ["RELIACODE_DIST"]).resolve().glob("*.whl")
VERSION = WHEEL.name.split("-")[1]
#: The page's lines for the terminal, up to the one that installs reliacode.
(LINES,) = re.findall(r"```bash\n(mkdir .*?)```", PAGE, flags=re.DOTALL)
TERMINAL = "zsh" if sys.platform == "darwin" else "bash"
if sys.platform == "win32":  # what the page says for Windows, below its lines
    words = " ".join(PAGE.split())
    (TERMINAL,) = re.findall(r"On Windows, type `(\w+)` first", words)
    ((new, old),) = re.findall(r"Then write `(\S+)` instead of `(\S+)`", words)
    LINES = re.sub(rf"^{old}\b", new, LINES, flags=re.MULTILINE)
    ((new, old),) = re.findall(r"`(\S+)` instead of the line that starts with `(\S+)`", words)
    LINES = re.sub(rf"^{old} .*", lambda line: new, LINES, flags=re.MULTILINE)
MAKE_FOLDER, OPEN_FOLDER, MAKE_ENVIRONMENT, ACTIVATE, INSTALL = LINES.splitlines()
#: Ends the terminal when the environment is not turned on. There, pip would change another Python
#: of this computer.
STOP = '[ -n "$VIRTUAL_ENV" ] || exit 1'
if sys.platform == "win32":
    STOP = "if not defined VIRTUAL_ENV exit 1"
#: The address where Ollama answers. A real one may be running on this computer.
OLLAMA = "http://localhost:11434/v1"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # as Ollama does, it keeps a connection for the next request

    def do_POST(self) -> None:
        self.server.asked.append(self.path)
        answer = json.dumps(reply(self.rfile.read(int(self.headers["Content-Length"])))).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *args: object) -> None:
        """Nothing goes to the screen."""


class Server(ThreadingTCPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.asked: list[str] = []


def typed(lines: list[str], folder: Path) -> None:
    """Type lines into a new terminal that is open in a folder. What it shows goes into the log."""
    ours = {"VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"}  # a reader's terminal has none of them
    settings = {name: value for name, value in os.environ.items() if name not in ours}
    shown = subprocess.run(
        [TERMINAL],
        input="\n".join(lines) + "\n",
        cwd=folder,
        env=settings | {"PIP_REQUIRE_VIRTUALENV": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    print(*(f"{TERMINAL}> {line}" for line in lines), shown.stdout, sep="\n")
    assert shown.returncode == 0


class Done(NamedTuple):
    folder: Path
    printed: str
    asked: list[str]


@pytest.fixture(scope="module")
def done(tmp_path_factory: pytest.TempPathFactory) -> Done:
    """The whole page. The wheel stands in the place of the address that the page installs from."""
    start = tmp_path_factory.mktemp("reader")
    assert INSTALL.startswith("pip install ")
    install = f'pip install "{WHEEL}"'
    typed([MAKE_FOLDER, OPEN_FOLDER, MAKE_ENVIRONMENT, ACTIVATE, STOP, install], start)
    (folder,) = start.iterdir()
    for name, text in FILES.items():
        (folder / name).write_text(text, encoding="utf-8")
    program = "\n".join(PYTHON)
    assert OLLAMA in program
    with Server() as server:
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        here = OLLAMA.replace("11434", str(server.server_address[1]))
        (folder / "program.py").write_text(program.replace(OLLAMA, here), encoding="utf-8")
        where = "import reliacode; print(reliacode.__file__)"
        run = ["python program.py > printed.txt", f'python -c "{where}" > where.txt']
        typed([OPEN_FOLDER, ACTIVATE, STOP, *run], start)
        server.shutdown()
    return Done(folder, (folder / "printed.txt").read_text(encoding="utf-8"), server.asked)


def test_the_program_prints_what_the_page_shows(done: Done) -> None:
    """All but the day, and the version, which is the one of the built package."""
    page = "".join(text or unquoted(quoted) for _, text, quoted in SHOWN)
    page = page.replace("reliacode 0.1.0.", f"reliacode {VERSION}.")
    day = re.compile(r"on \d{1,2} [A-Z][a-z]+ \d{4} \(UTC\)")
    assert len(day.findall(" ".join(page.split()))) == 1
    shown, printed = (day.sub("on a day", " ".join(text.split())) for text in (page, done.printed))
    assert printed == shown


def test_reliacode_comes_from_the_new_environment(done: Done) -> None:
    where = Path((done.folder / "where.txt").read_text(encoding="utf-8").strip()).resolve()
    assert (done.folder / ".venv").resolve() in where.parents


def test_the_program_asks_about_a_dozen_comments_and_saves_its_text(done: Done) -> None:
    assert done.asked == ["/v1/chat/completions"] * 12
    assert "Computed with reliacode" in (done.folder / "methods.md").read_text(encoding="utf-8")
    assert (done.folder / "supplement.md").is_file()
