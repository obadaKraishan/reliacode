"""The case of the tests of code()'s state file: a codebook, a rule and texts, with a scripted
coder. Everything here is invented.

This file is also a program, which codes the texts and kills itself at a given moment. See
test_code_state_killed.py.
"""

import itertools
import json
import os
import signal
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from helpers import completion, yaml_text
from reliacode import (
    CodingRun,
    FakeBackend,
    Ledger,
    OpenAICompatibleBackend,
    Rule,
    code,
    parse_codebook,
)
from reliacode._state import StateFile

CODEBOOK_TEXT = yaml_text(
    """
    name: street-comments
    version: "1.0"
    variables:
      - name: stance
        definition: What the comment says about the new bus lane.
        categories:
          - code: support
            definition: The comment is for the bus lane.
          - code: oppose
            definition: The comment is against the bus lane.
      - name: tone
        definition: How the comment speaks to other people.
        categories:
          - code: polite
            definition: The comment insults nobody.
          - code: rude
            definition: The comment insults somebody.
    """
)
CODEBOOK = parse_codebook(CODEBOOK_TEXT)
RULE = Rule(
    text="A comment for the bus lane is polite.",
    variables=["stance", "tone"],
    check=lambda codes: codes["stance"] != "support" or codes["tone"] == "polite",
)
#: The ids 1 and "1" are two texts, and the texts hold whatever could end a line too early.
TEXTS = {
    1: "The lane is a gift to this street.",
    "1": "The writer hesitates.\nThen the noise wins,\r\nin three lines.",
    "c3": "Only fools want this noise.",
    "c4": "The writer mumbles.",
    "شارع": "شارع أفضل للجميع. The writer hesitates 🚌",
    "c6": "One line\u2028and another, for some programs.",
    "c7": "You are fools, but thank you for the lane.",
}
RECIPES = ["per_variable", "per_unit"]
#: How many calls a run without a stop makes, second asks included.
CALLS = {"per_variable": 20, "per_unit": 11}


class Stop(BaseException):
    """A stop that no code expects, such as Ctrl+C."""


def model(messages: list[dict[str, str]]) -> str:
    """A scripted coder. The messages alone decide its answer. When the writer hesitates, only its
    second answer can be used, and when the writer mumbles, none can. Those answers quote the
    text, as the answers of a real model may."""
    text, ask = messages[1]["content"], len(messages) // 2
    if "mumbles" in text or ("hesitates" in text and ask == 1):
        return f"Well: {text}"
    codes = {
        "stance": "oppose" if "noise" in text else "support",
        "tone": "rude" if "fools" in text else "polite",
    }
    asked = [name for name in codes if f"Variable: {name}" in messages[0]["content"]]
    return json.dumps(codes if len(asked) == 2 else {"code": codes[asked[0]]})


def stopping(at: int) -> FakeBackend:
    """The scripted coder, stopped before it answers call number ``at``."""

    def answer(messages: list[dict[str, str]]) -> str:
        if len(backend.calls) == at:
            raise Stop
        return model(messages)

    backend = FakeBackend(answer)
    return backend


def coded(backend: Any, recipe: str = "per_variable", **settings: Any) -> CodingRun:
    rules = [RULE] if recipe == "per_unit" else None
    call = {"backend": backend, "recipe": recipe, "rules": rules} | settings
    return code(call.pop("codebook", CODEBOOK), call.pop("texts", TEXTS), **call)


def timeless(run: CodingRun) -> dict[str, Any]:
    """A run without its times, the one thing that a stop may change."""
    data = run.model_dump()
    del data["started_at"], data["finished_at"]
    for result in data["results"]:
        for answer in result["responses"]:
            del answer["created_at"], answer["latency_seconds"]
    return data


def server(request: httpx.Request) -> httpx.Response:
    """A stand-in for a model server, which answers as the scripted coder does."""
    return httpx.Response(200, json=completion(model(json.loads(request.read())["messages"])))


def local(
    base_url: str = "http://localhost:11434/v1", model: str = "granite4:3b", **settings: Any
) -> OpenAICompatibleBackend:
    settings = {"seed": 1, "transport": httpx.MockTransport(server)} | settings
    return OpenAICompatibleBackend(base_url, model, **settings)


def no_server(request: httpx.Request) -> httpx.Response:
    raise AssertionError("nothing should be asked")


# The program that is killed ----------------------------------------------------------------------

#: Ends a program at once. Windows has no name for it, and there it becomes the exit code.
KILL = getattr(signal, "SIGKILL", 9)


def dying(function: Callable[..., Any], at: int, *, after: bool = False) -> Callable[..., Any]:
    """``function``, but call number ``at`` kills this process, and no line of Python runs after.
    With ``after``, that call does its work first."""
    calls = itertools.count(1)

    def called(*args: Any, **settings: Any) -> Any:
        last = next(calls) == at
        if last and not after:
            os.kill(os.getpid(), KILL)
        result = function(*args, **settings)
        if last:
            os.kill(os.getpid(), KILL)
        return result

    return called


def logging_server(log: Path, dies_at: int = 0) -> httpx.MockTransport:
    """The stand-in for a model server. A file keeps every request, also one with no answer."""
    answer = dying(server, dies_at)

    def logged(request: httpx.Request) -> httpx.Response:
        with log.open("ab") as file:
            file.write(request.read() + b"\n")
        return answer(request)

    return httpx.MockTransport(logged)


def coded_and_killed(recipe: str, moment: str, folder: Path) -> None:
    """Code the texts with a state file and a ledger, and be killed at a moment of the text "1". It
    is the third thing asked, or the second with one call per text, and it takes two calls."""
    turn = 3 if recipe == "per_variable" else 2
    asks = {"in the first ask": turn, "in the second ask": turn + 1}
    settings: dict[str, Any] = {}
    if moment == "before the file is there":
        os.replace = dying(os.replace, 1)
    elif moment == "in the check of the rule":  # its first answer never gets there
        check = dying(RULE.check, turn)
        settings["rules"] = [Rule(text=RULE.text, variables=RULE.variables, check=check)]
    elif moment == "before its line":
        StateFile.add = dying(StateFile.add, turn)  # type: ignore[method-assign]
    elif moment == "after its line":
        StateFile.add = dying(StateFile.add, turn, after=True)  # type: ignore[method-assign]
    coded(
        local(transport=logging_server(folder / "requests.jsonl", asks.get(moment, 0))),
        recipe,
        state=folder / "run-state.jsonl",
        ledger=Ledger(folder / "ledger.jsonl"),
        **settings,
    )


if __name__ == "__main__":
    coded_and_killed(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
