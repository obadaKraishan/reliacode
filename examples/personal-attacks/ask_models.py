"""Asks the two local models of the case study again, with the settings that SETUP.md fixes.

You need this script only for new answers. The figures of the study come from the committed ones:
see figures.py.

Both models are free and run on your own computer with Ollama (https://ollama.com). The first one
takes 2 GB on your disk, the second one 14 GB:

    ollama pull granite4:3b
    ollama pull gpt-oss:20b

No comment leaves your computer: the script refuses an address that is not this computer, and a
model that Ollama runs on its own servers. No step shows a comment or an answer.

Get the comments with load.py first, and read its warning. Then start a second Ollama for the study
in a terminal window of its own, and leave that window open:

    export OLLAMA_HOST=127.0.0.1:11435 OLLAMA_CONTEXT_LENGTH=16384
    export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
    export OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1
    ollama serve

It listens on your computer only, on a port of its own, so it does not disturb an Ollama that runs
already. Its context holds the longest comment. It has one model in memory, answers one request at a
time, and does not use Ollama's models on the internet. The last setting is there because Ollama
otherwise deletes files at its start that belong to no model, such as an unfinished download.

Then run the steps from the folder of the repository, for one model after the other:

    uv run python examples/personal-attacks/ask_models.py test granite4:3b
    uv run python examples/personal-attacks/ask_models.py longest granite4:3b
    uv run python examples/personal-attacks/ask_models.py run granite4:3b
    uv run python examples/personal-attacks/ask_models.py keep granite4:3b

test      asks for the 20 comments that no figure uses, and says how long the whole run will take
longest   sends the five longest comments, to see that the server takes them, and drops the answers
run       asks for all 5,999 comments. After a stop, the same line goes on where the run was
status    says how far the run is. It asks nothing, so use it while the run goes on
keep      puts the finished run into results/, after it has taken out every answer that is not
          just the two codes

Until the last step, everything stays in examples/personal-attacks/data/, which git ignores.
"""

import argparse
import gzip
import json
import re
import time
import traceback
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import httpx

import reliacode
from load import DATA, HERE, SEED, check_files, texts, texts_for_a_test

CODEBOOK = HERE / "codebook.yaml"
RESULTS = HERE / "results"
RUNS = DATA / "runs"

#: The address of the second Ollama, and the names that mean this computer.
SERVER = "http://127.0.0.1:11435/v1"
THIS_COMPUTER = ("localhost", "127.0.0.1", "::1")

GRANITE = "granite4:3b"
GPT_OSS = "gpt-oss:20b"
MODELS = (GRANITE, GPT_OSS)
#: What differs between the two models. The rest is the same for both: see backend().
SETTINGS: dict[str, dict] = {
    GRANITE: {"max_tokens": 100},
    # The longest answer has the reasoning in it, which this model cannot leave out.
    GPT_OSS: {"max_tokens": 2000, "extra_body": {"reasoning_effort": "low"}},
}
#: A model on your own computer costs nothing per token.
PRICES = reliacode.PriceTable(
    currency="USD",
    read_on="2026-12-25",
    prices={
        model: reliacode.ModelPrice(input_per_million=0, output_per_million=0) for model in MODELS
    },
)

#: The study stops when more than this share of the comments has no code after the second ask.
MOST_WITHOUT_A_CODE = 0.02
#: When the server gives an error, the run waits for this many seconds and goes on by itself, at
#: most this many times. It gives up earlier when so many starts in a row finished no comment.
WAIT, RESTARTS, WITHOUT_PROGRESS = 60, 10, 3

#: An answer that holds the two codes and nothing else.
CODES_ONLY = re.compile(
    r'\s*\{\s*"attack"\s*:\s*"(?:attack|no_attack)"\s*,'
    r'\s*"aggression"\s*:\s*"(?:none|slight|clear|very)"\s*\}\s*'
)
LEFT_OUT = "(left out: more than the two codes)"

Transport = httpx.BaseTransport | None
"""What carries the requests. The tests give a stand-in, and otherwise it is ``None``."""


# Only on this computer --------------------------------------------------------------------------


def only_here(server: str, model: str) -> None:
    """Stop when the comments would leave this computer."""
    if httpx.URL(server).host not in THIS_COMPUTER:
        raise SystemExit(
            f"{server} is not an address of this computer, and the comments must not leave it. "
            f"Use one such as {SERVER}."
        )
    if model.lower().endswith(("-cloud", ":cloud")):
        raise SystemExit(
            f"{model} runs on Ollama's servers, and the comments must not leave this computer. "
            "Use a model that you have downloaded."
        )


def backend(
    model: str, server: str = SERVER, transport: Transport = None, *, default_effort: bool = False
) -> reliacode.OpenAICompatibleBackend:
    """The model with the settings of the study. With ``default_effort``, a model that reasons does
    it as much as it does by itself."""
    only_here(server, model)
    if model not in SETTINGS:
        raise SystemExit(f"This study has settings for {' and '.join(MODELS)}, not for {model}.")
    settings = dict(SETTINGS[model])
    if default_effort:
        settings.pop("extra_body", None)
    return reliacode.OpenAICompatibleBackend(
        server,
        model,
        temperature=0,
        seed=SEED,
        timeout=600,
        transport=transport or direct(),
        **settings,
    )


def direct() -> httpx.HTTPTransport:
    """The way straight to the server. Without it, a proxy that is set on this computer would get
    the requests first, even those to localhost."""
    return httpx.HTTPTransport()


def ollama(what: str, server: str, transport: Transport) -> dict:
    """What Ollama says about itself: its "version", its models ("tags") or the loaded ones
    ("ps")."""
    address = httpx.URL(server).copy_with(path=f"/api/{what}")
    try:
        with httpx.Client(transport=transport or direct(), timeout=30) as client:
            answer = client.get(address)
        answer.raise_for_status()
        return answer.json()
    except (httpx.HTTPError, ValueError):
        raise SystemExit(
            f"Ollama does not answer at {address}. Start it as ask_models.py says at its top."
        ) from None


def model_id(model: str, server: str, transport: Transport) -> str:
    """The id of the model, as ``ollama list`` shows it. A model that was updated under the same
    name has another one.

    A model on another computer can have any name here, so Ollama is asked about that too.
    """
    for each in ollama("tags", server, transport)["models"]:
        if each["name"] == model:
            if each.get("remote_host") or each.get("remote_model"):
                raise SystemExit(
                    f"{model} runs on another computer, and the comments must not leave this one."
                )
            return each["digest"].removeprefix("sha256:")[:12]
    raise SystemExit(f"Ollama does not have this model yet. Get it with: ollama pull {model}")


def loaded(model: str, server: str, transport: Transport) -> dict[str, float]:
    """The memory that the model takes, in GB, and the longest text it can read, in tokens."""
    for each in ollama("ps", server, transport)["models"]:
        if each["name"] == model:
            context = each.get("context_length", 0)
            return {"memory_gb": round(each["size"] / 1e9, 1), "context": context}
    return {}


# The steps --------------------------------------------------------------------------------------


def folder_of(model: str) -> str:
    return model.replace(":", "-")


def ask(
    model: str,
    comments: Mapping[str, str],
    ledger: str,
    server: str,
    transport: Transport,
    *,
    state: Path | None = None,
    attempts: int = 2,
    default_effort: bool = False,
) -> reliacode.CodingRun:
    """One request for each comment, with both questions."""
    folder = RUNS / folder_of(model)
    folder.mkdir(parents=True, exist_ok=True)
    return reliacode.code(
        reliacode.load_codebook(CODEBOOK),
        comments,
        backend=backend(model, server, transport, default_effort=default_effort),
        recipe="per_unit",
        attempts=attempts,
        ledger=reliacode.Ledger(folder / ledger, prices=PRICES),
        state=state,
    )


class Progress(NamedTuple):
    """How many comments are finished, asked a second time, and without one of the two codes."""

    finished: int
    asked_again: int
    without_a_code: int

    def __str__(self) -> str:
        share = self.without_a_code / max(self.finished, 1)
        return (
            f"{self.finished:,} comments finished: {self.asked_again:,} asked a second time, "
            f"{self.without_a_code:,} without a code ({share:.2%})."
        )


def progress_of(run: reliacode.CodingRun) -> Progress:
    return Progress(
        len({result.unit for result in run.results}),
        len({result.unit for result in run.results if len(result.answers) > 1}),
        len({result.unit for result in run.results if result.code is None}),
    )


def progress_so_far(state: Path) -> Progress:
    """The same from the state file of a run, also while the run goes on."""
    if not state.exists():
        return Progress(0, 0, 0)
    # The first line describes the run. The last one is empty, or it is just being written.
    done = [json.loads(line) for line in state.read_text(encoding="utf-8").split("\n")[1:-1]]
    return Progress(
        len(done),
        sum(len(each["responses"]) > 1 for each in done),
        sum(None in each["codes"].values() for each in done),
    )


def calls_in(model: str, ledger: str) -> list[reliacode.LedgerEntry]:
    path = RUNS / folder_of(model) / ledger
    return reliacode.Ledger(path, prices=PRICES).entries() if path.exists() else []


def seconds(calls: list[reliacode.LedgerEntry]) -> float:
    """The time of the calls. The pauses between them do not count."""
    return sum(call.latency_seconds or 0 for call in calls)


def note(model: str, what: str, /, **facts: object) -> None:
    """Write down a start or a stop, with the time."""
    line = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "what": what, **facts}
    with (RUNS / folder_of(model) / "starts-and-stops.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


def try_out(model: str, server: str = SERVER, transport: Transport = None) -> None:
    model_id(model, server, transport)
    trial = texts_for_a_test()
    earlier = len(calls_in(model, "test-ledger.jsonl"))
    print(progress_of(ask(model, trial, "test-ledger.jsonl", server, transport)))
    calls = calls_in(model, "test-ledger.jsonl")[earlier:]
    # The first call also waits until the model is in memory. In the run, only one call does that.
    each = seconds(calls[1:]) / (len(trial) - 1)
    number = len(texts())
    print(
        f"{each:.2f} seconds for each comment, so about {each * number / 60:.0f} minutes for the "
        f"{number:,} comments of the run."
    )
    if "extra_body" in SETTINGS[model]:
        earlier = len(calls_in(model, "test-default-ledger.jsonl"))
        ask(model, trial, "test-default-ledger.jsonl", server, transport, default_effort=True)
        usual = calls_in(model, "test-default-ledger.jsonl")[earlier:]
        print(
            f"Output tokens with low effort: {output_tokens(calls):,}. With the model's own "
            f"default: {output_tokens(usual):,}."
        )


def output_tokens(calls: list[reliacode.LedgerEntry]) -> int:
    return sum(call.completion_tokens or 0 for call in calls)


def longest(model: str, server: str = SERVER, transport: Transport = None) -> None:
    """A comment that the server refuses would stop every start of the run at the same place."""
    model_id(model, server, transport)
    five = dict(sorted(texts().items(), key=lambda item: len(item[1]), reverse=True)[:5])
    ask(model, five, "longest-ledger.jsonl", server, transport, attempts=1)  # no answer is kept
    calls = calls_in(model, "longest-ledger.jsonl")
    longest_prompt = max(call.prompt_tokens or 0 for call in calls)
    context = loaded(model, server, transport).get("context", 0)
    print(
        f"Each of the five got an answer. The longest prompt has {longest_prompt:,} tokens, and "
        f"Ollama gives the model {context:,}."
    )
    # Ollama can cut a prompt that is too long without a word. It then fills the whole context.
    # A second ask holds the first answer too.
    if longest_prompt + 2 * SETTINGS[model]["max_tokens"] > context:
        raise SystemExit(
            "That is too little: Ollama could cut a comment. Start it with a longer context, as "
            "ask_models.py says at its top."
        )


def run_all(
    model: str,
    server: str = SERVER,
    transport: Transport = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    if not calls_in(model, "longest-ledger.jsonl"):
        raise SystemExit(
            f"First run: ask_models.py test {model}, then ask_models.py longest {model}"
        )
    folder, comments = RUNS / folder_of(model), texts()
    state = folder / "state.jsonl"
    stuck = 0
    for restart in range(RESTARTS + 1):
        before = progress_so_far(state).finished
        note(
            model,
            "start",
            finished=before,
            model=model,
            id=model_id(model, server, transport),
            ollama=ollama("version", server, transport)["version"],
        )
        try:
            run = ask(model, comments, "ledger.jsonl", server, transport, state=state)
            break
        except reliacode.BackendError as error:
            # Only the kind of the error: its message can quote an answer, and that a comment.
            now = progress_so_far(state).finished
            note(model, "stop", finished=now, reason=error.reason, status=error.status)
            print(
                f"Stopped after {now:,} comments: {error.reason}, status {error.status}.",
                flush=True,
            )
            stuck = 0 if now > before else stuck + 1
        if restart == RESTARTS or stuck == WITHOUT_PROGRESS:
            raise SystemExit("The run gives up. See what is wrong, then start it again.")
        sleep(WAIT)
    (folder / "run.json").write_text(run.model_dump_json(), encoding="utf-8")
    time_used = seconds(calls_in(model, "ledger.jsonl"))
    memory = loaded(model, server, transport)
    note(model, "end", finished=len(comments), seconds=round(time_used), **memory)
    print(f"{progress_of(run)} The calls took {time_used / 60:.1f} minutes. {memory}")


def status(model: str, server: str = SERVER, transport: Transport = None) -> None:
    done = progress_so_far(RUNS / folder_of(model) / "state.jsonl")
    print(done)
    if done.finished:
        left = len(texts()) - done.finished
        each = seconds(calls_in(model, "ledger.jsonl")) / done.finished
        print(f"About {left * each / 60:.0f} minutes left for {left:,} comments.")


# The finished run, for the repository -----------------------------------------------------------


def keep(model: str, server: str = SERVER, transport: Transport = None) -> None:
    folder, there = RUNS / folder_of(model), RESULTS / folder_of(model)
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    done = progress_of(reliacode.CodingRun.model_validate(record))
    if done.without_a_code > MOST_WITHOUT_A_CODE * done.finished:
        raise SystemExit(f"{done} That is more than the {MOST_WITHOUT_A_CODE:.0%} of the set-up.")
    left_out = only_codes(record["results"])
    files = {"run.json": json.dumps(record, ensure_ascii=False, separators=(",", ":"))}
    for path in sorted(folder.glob("*ledger.jsonl")):
        files[path.name] = with_new_fingerprints(path.read_text(encoding="utf-8"))
    there.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (there / f"{name}.gz").write_bytes(gzip.compress(text.encode(), mtime=0))
    notes = (folder / "starts-and-stops.jsonl").read_text(encoding="utf-8")
    (there / "starts-and-stops.jsonl").write_text(notes, encoding="utf-8", newline="\n")
    print(f"{done} In {there}. Answers left out because they held more: {left_out:,}.")


def only_codes(results: list[dict]) -> int:
    """Take every answer that is not just the two codes out of the results, since it could repeat a
    comment. Returns the number of such answers. The reason for a missing code stays: with one
    request per comment, it names the variable and its codes, and quotes nothing."""
    left_out = set()
    for result in results:
        for number, answer in enumerate(result["answers"]):
            if not CODES_ONLY.fullmatch(answer):
                result["answers"][number] = result["responses"][number]["text"] = LEFT_OUT
                left_out.add((result["unit"], number))
    return len(left_out)


def with_new_fingerprints(ledger: str) -> str:
    """The lines of a ledger with a hash of our number in the place of the comment's own hash.

    The comments are public. With the hash of a comment, anybody could look up what the models said
    about it, and so about the person who wrote it.
    """
    numbered = {**texts_for_a_test(), **texts()}
    # Two comments with the same text keep one hash, as in the ledger.
    new = {hash_of(text): hash_of(f"comment {n}") for n, text in reversed(numbered.items())}
    lines = [json.loads(line) for line in ledger.splitlines()]
    return "".join(
        json.dumps(line | {"text_hash": new[line["text_hash"]]}, separators=(",", ":")) + "\n"
        for line in lines
    )


def hash_of(text: str) -> str:
    return reliacode.ledger.hash_text(text)


# ------------------------------------------------------------------------------------------------


@contextmanager
def no_text_in_an_error() -> Iterator[None]:
    """Show the type and the place of an unforeseen error only, because its message can quote an
    answer. A plain ValueError comes from reliacode's own checks, which never quote a text."""
    try:
        yield
    except Exception as error:
        if type(error) is ValueError:
            raise SystemExit(str(error)) from None
        place = traceback.extract_tb(error.__traceback__)[-1]
        raise SystemExit(
            f"{type(error).__name__} in {Path(place.filename).name}, line {place.lineno}. The "
            "message is not shown, because it could quote a comment."
        ) from None


STEPS = {"test": try_out, "longest": longest, "run": run_all, "status": status, "keep": keep}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the models of the case study again.")
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("model", help=" or ".join(MODELS))
    parser.add_argument("--server", default=SERVER, help=f"Ollama's address ({SERVER})")
    given = parser.parse_args()
    only_here(given.server, given.model)
    check_files()
    with no_text_in_an_error():
        STEPS[given.step](given.model, given.server)


if __name__ == "__main__":
    main()
