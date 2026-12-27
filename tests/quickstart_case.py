"""docs/quickstart.md, done as a reader would do it: its files saved in a folder and its Python run
in order. A stand-in for the server gives the answers that the page shows. The examples of the
reference start from the same files and names."""

import contextlib
import csv
import io
import json
import re
from pathlib import Path
from typing import NamedTuple

import httpx
import pytest

import reliacode
from helpers import TickingClock, completion
from reliacode import backends, coding

PAGE = (Path(__file__).parent.parent / "docs" / "quickstart.md").read_text(encoding="utf-8")
PYTHON = re.findall(r"```python\n(.*?)```", PAGE, flags=re.DOTALL)
#: Each block of Python with what the page shows after it: a block of text, or a quoted text.
SHOWN = re.findall(
    r"```python\n(.*?)```\n\n(?:```text\n(.*?)```|((?:>[^\n]*\n)+))", PAGE, flags=re.DOTALL
)
#: The files a reader saves, by the name that the page gives before each.
FILES = dict(
    re.findall(r"`([\w-]+\.\w+)`[^`]*:\n\n```(?:yaml|csv)\n(.*?)```", PAGE, flags=re.DOTALL)
)


class Done(NamedTuple):
    names: dict[str, object]
    """Python's names after the last step, such as ``codebook`` and ``run``."""
    printed: list[str]
    """What each block of Python printed."""
    requests: list[httpx.Request]


def answers() -> dict[str, str]:
    """The model's answer to each comment, as the page shows it."""
    (shown,) = re.findall(r"```text\n(c01 .*?)```", PAGE, flags=re.DOTALL)
    codes = dict(line.split() for line in shown.splitlines())
    comments = csv.DictReader(io.StringIO(FILES["comments.csv"]))
    return {row["text"]: codes[row["id"]] for row in comments}


def unquoted(text: str) -> str:
    """A quoted text of the page, without the marks at its lines."""
    return re.sub(r"^> ?", "", text, flags=re.MULTILINE)


def reply(request: bytes) -> dict[str, object]:
    """What the server answers to a request: the code that the page shows for its comment."""
    messages = json.loads(request)["messages"]
    comment = messages[-1]["content"].removeprefix("Text to code:\n\n")
    # A token for every four characters is a usual rule of thumb.
    usage = {"prompt_tokens": sum(len(m["content"]) for m in messages) // 4}
    usage["completion_tokens"] = 9
    text = json.dumps({"code": answers()[comment]})
    return completion(text, model="granite4:3b", usage=usage)


def do_the_quickstart(folder: Path, patch: pytest.MonkeyPatch) -> Done:
    """Follow the page in ``folder``, on the day the page shows and with reliacode 0.1.0."""
    for name, text in FILES.items():
        (folder / name).write_text(text, encoding="utf-8")
    requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=reply(request.content))

    client = httpx.Client
    patch.setattr(
        httpx,
        "Client",
        lambda *, transport, **settings: client(transport=httpx.MockTransport(answer), **settings),
    )
    clock = TickingClock(TickingClock().now.replace(month=12, day=24))
    patch.setattr(backends, "utc_now", clock)
    patch.setattr(coding, "utc_now", clock)
    patch.setattr(reliacode, "__version__", "0.1.0")
    patch.chdir(folder)
    names: dict[str, object] = {}
    printed = []
    for block in PYTHON:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(block, "docs/quickstart.md", "exec"), names)
        printed.append(output.getvalue())
    return Done(names, printed, requests)
