"""The scripts of examples/personal-attacks with the study's committed figures, and a stand-in for
Ollama to try the scripts with.

The real comments hold insults, slurs and threats. Every comment in the tests is invented and mild.
"""

import json
from collections.abc import Callable

import httpx

from helpers import completion
from study_scripts import STUDIES, scripts

CASE = STUDIES / "personal-attacks"
SCRIPTS = scripts(CASE)
load, ask_models, figures = SCRIPTS["load"], SCRIPTS["ask_models"], SCRIPTS["figures"]

#: The committed figures.
RECORD = json.loads((ask_models.RESULTS / "figures.json").read_text(encoding="utf-8"))["figures"]

NEITHER = '{"attack": "no_attack", "aggression": "none"}'

#: How the second Ollama of the study is started. Every page that says it says the same.
SECOND_OLLAMA = """\
export OLLAMA_HOST=127.0.0.1:11435 OLLAMA_CONTEXT_LENGTH=16384
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1
ollama serve
"""


class Ollama:
    """A stand-in for Ollama. ``answer`` gives the answer to a comment, or an HTTP error status.
    ``remote`` gives both models a host elsewhere, whatever their names."""

    def __init__(
        self,
        answer: Callable[[str], str | int] = lambda comment: NEITHER,
        *,
        context: int = 16_384,
        remote: bool = False,
    ) -> None:
        self.answer, self.context, self.remote = answer, context, remote
        self.bodies: list[dict] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    @property
    def asked(self) -> list[str]:
        """The comments that were sent, in their order. A second ask has the comment again."""
        return [body["messages"][1]["content"].split("\n\n", 1)[1] for body in self.bodies]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.0.1"})
        if request.url.path == "/api/tags":
            elsewhere = {"remote_host": "https://example.org"} if self.remote else {}
            models = [
                {"name": name, "digest": f"{digest}" * 64, **elsewhere}
                for name, digest in zip(ask_models.MODELS, "ab", strict=True)
            ]
            return httpx.Response(200, json={"models": models})
        if request.url.path == "/api/ps":
            models = [
                {"name": name, "size": 12_960_000_000, "context_length": self.context}
                for name in ask_models.MODELS
            ]
            return httpx.Response(200, json={"models": models})
        self.bodies.append(json.loads(request.read()))
        answer = self.answer(self.asked[-1])
        if isinstance(answer, int):
            # A server can repeat what it was sent in its error.
            return httpx.Response(answer, text=f"I cannot read this: {self.asked[-1]}")
        # A model that reasons writes more by itself than with low effort.
        more = 0 if "reasoning_effort" in self.bodies[-1] else 90
        usage = {"prompt_tokens": 700, "completion_tokens": 20 + more, "total_tokens": 720 + more}
        return httpx.Response(200, json=completion(answer, usage=usage))
