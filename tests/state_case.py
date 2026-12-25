"""The case of the tests of code()'s state file: a codebook, a rule and texts, with a scripted
coder. Everything here is invented."""

import json
from typing import Any

import httpx

from helpers import completion, yaml_text
from reliacode import (
    CodingRun,
    FakeBackend,
    OpenAICompatibleBackend,
    Rule,
    code,
    parse_codebook,
)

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
