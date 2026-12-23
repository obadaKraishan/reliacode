"""Private things stay out of the methods text and its supplement.

A run holds the ids of the units, the model's answers and the reasons that quote them, the ids of
requests and batches, and the paths and addresses of the computers it used. These tests put
random secrets in all of these places and look for them in everything that methods_text() gives.
Every secret is made when the test runs.
"""

import json
import secrets
from pathlib import Path

import pytest

import reliacode
from methods_case import (
    CODEBOOK,
    FORM,
    NEWS,
    PARAMETERS,
    PRICES,
    Server,
    batch_run,
    frames,
    study,
    with_answers,
    with_settings,
    written,
)
from reliacode import (
    CodingRun,
    Ledger,
    MethodsText,
    codebook_prevalence,
    codebook_reliability,
    methods_text,
    read_codes,
    summarize,
)


class Secrets(dict[str, str]):
    """Random words, one for each name asked for."""

    def __missing__(self, name: str) -> str:
        self[name] = secrets.token_hex(12)
        return self[name]

    def found_in(self, shown: str) -> list[str]:
        """The names of the secrets that a text shows. LaTeX may break a long word anywhere and
        escapes signs, so its own marks are taken out first."""
        plain = shown.replace(r"\allowbreak{}", "").replace("\\", "")
        return [name for name, secret in self.items() if secret in shown or secret in plain]


@pytest.fixture
def secret() -> Secrets:
    return Secrets()


def everything(made: MethodsText, folder: Path) -> str:
    """All that methods_text() gives, and the files that save() writes."""
    folder.mkdir()
    for ending in ("md", "tex"):
        made.save(folder / f"methods.{ending}", folder / f"supplement.{ending}")
    files = [path.read_text(encoding="utf-8") for path in sorted(folder.iterdir())]
    assert len(files) == 4
    return "\n".join([*files, *made.still_to_write, repr(made), str(made)])


def private_run(secret: Secrets, folder: Path) -> tuple[CodingRun, dict[str, object]]:
    """A run of twelve texts on a private server, and everything that was made from it."""
    units = [secret[f"unit {number}"] for number in range(12)]
    texts = {unit: f"A comment that names {secret[f'text of {unit}']}." for unit in units}
    parameters = PARAMETERS.model_copy(
        update={
            "endpoint": f"http://{secret['server']}.local:8123/{secret['route']}/v1/chat",
            "model": f"/Users/{secret['person']}/{secret['folder']}/llama.gguf",
        }
    )
    # The first text's first answer cannot be used, and neither can the two of the second text,
    # so its reason quotes the last one.
    answers = [f"The text says {secret['answer']}.", '{"code": "none"}']
    answers += [json.dumps({"code": secret[name]}) for name in ("code", "another code")]
    answers += [json.dumps({"code": code}) for code in ("none", "aspersion", "lying", "none")] * 3
    server = Server(
        answers,
        parameters=parameters,
        served=f"./{secret['folder of the server']}/llama.gguf",
        response_id=secret["response id"],
        request_id=secret["request id"],
        system_fingerprint=secret["fingerprint"],
    )
    ledger = Ledger(folder / f"{secret['ledger file']}.jsonl", clock=server.clock)
    run = reliacode.code(CODEBOOK, texts, backend=server, variables=[FORM], ledger=ledger)
    assert secret["another code"] in run.missing()[0].missing_reason
    people = [
        {"unit": unit, "coder": coder, "variable": FORM, "value": "none"}
        for unit in units
        for coder in ("anna", "ben")
    ]
    people[0]["value"] = "lying"
    codes = read_codes(CODEBOOK, people, run=run)
    sites = {unit: "early" if number < 6 else "late" for number, unit in enumerate(units)}
    return run, {
        "ledger": ledger.summary(),
        "reliability": [
            codebook_reliability(CODEBOOK, codes, seed=1, resamples=50, variables=[FORM]),
            codebook_reliability(CODEBOOK, codes, seed=1, resamples=50, coders=["anna", "model"]),
        ],
        "prevalence": codebook_prevalence(
            CODEBOOK, codes, gold=["anna", "ben"], strata=sites, variables=[FORM]
        ),
    }


def test_nothing_private_of_a_run_is_written(secret: Secrets, tmp_path: Path) -> None:
    run, others = private_run(secret, tmp_path)
    assert len(secret) == 36  # twelve ids, twelve texts and twelve others
    shown = everything(written(run=run, **others), tmp_path / "saved")
    assert "The model `llama.gguf` coded 12 comments" in shown
    assert "went to a local server" in shown
    assert not secret.found_in(shown)


def test_nothing_private_of_a_run_through_batches_is_written(
    secret: Secrets, tmp_path: Path
) -> None:
    texts = {secret[f"unit {number}"]: f"On {secret[f'text {number}']}." for number in range(3)}
    ends = {"a1-t1": {"type": "expired"}, "a1-t4": secret["answer"], "a2-t4": secret["another"]}
    (tmp_path / secret["folder"]).mkdir()
    batches = batch_run(
        tmp_path / secret["folder"],
        lambda custom_id, params: ends.get(custom_id, frames("", params)),
        texts=texts,
        prefix=secret["batch id"],
    )
    assert batches.failed and secret["folder"] in batches.state
    assert all(secret["batch id"] in each.batch_id for each in batches.batches)
    ids = {"custom_id": secret["custom id"], "request_id": secret["request id"]}
    failed = tuple(each.model_copy(update=ids) for each in batches.failed)
    run = with_answers(batches.run, lambda *_: ids | {"response_id": secret["response id"]})
    changed = batches.model_copy(update={"run": run, "failed": failed})
    # The run alone, as an author may give it, still has the ids of its batches.
    for given in (changed, run):
        shown = everything(written(NEWS, run=given), tmp_path / f"saved {type(given).__name__}")
        assert "batch" in shown
        assert not secret.found_in(shown)


def test_a_hosted_address_is_printed_without_a_login_a_query_or_a_fragment(
    secret: Secrets, tmp_path: Path
) -> None:
    login = f"{secret['user']}:{secret['password']}"
    after = f"?key={secret['key']}#{secret['fragment']}"
    run = with_settings(study().run, endpoint=f"https://{login}@api.example.org/v1/chat{after}")
    shown = everything(written(run=run), tmp_path / "saved")
    assert "<https://api.example.org/v1/chat>" in shown
    assert not secret.found_in(shown)


def test_a_message_quotes_nothing_private(secret: Secrets, tmp_path: Path) -> None:
    run, others = private_run(secret, tmp_path)
    another = summarize(study().entries, PRICES)
    for wrong in (
        {"run": [run]},
        {"run": others["ledger"]},
        {"ledger": run},
        {"reliability": run},
        {"prevalence": [others["prevalence"], run]},
        {"units": run},
        {"run": run, "ledger": another.model_copy(update={"prompt_hashes": ("sha256:0",)})},
    ):
        with pytest.raises((TypeError, ValueError)) as error:
            methods_text(CODEBOOK, **{"run": run} | wrong)
        assert not secret.found_in(str(error.value))
    with pytest.raises(ValueError, match="The run was made with another codebook") as error:
        methods_text(NEWS, run=run)
    assert not secret.found_in(str(error.value))


def test_what_is_printed_as_it_is(secret: Secrets, tmp_path: Path) -> None:
    """The author reads these before publishing, as docs/methods.md says. That they are found
    here also shows that the search in the other tests would find a secret."""
    of = study()
    rows = [
        {"unit": number, "coder": coder, "variable": FORM, "value": code}
        for number, code in enumerate(["none", "lying", "none", "aspersion"] * 6)
        for coder in (secret["coder"], secret["second coder"], "model")
    ]
    codes = read_codes(CODEBOOK, rows)
    strata = {number: secret[f"stratum {number % 2}"] for number in range(24)}
    prevalence = codebook_prevalence(
        CODEBOOK,
        codes,
        gold=[secret["coder"], secret["second coder"]],
        strata=strata,
        variables=[FORM],
        gold_rule=f"settled by {secret['rule']}",
    )
    made = written(
        run=with_settings(of.run, extra_body={"user": secret["extra field"]}),
        reliability=codebook_reliability(CODEBOOK, codes, seed=1, resamples=50, variables=[FORM]),
        prevalence=prevalence,
    )
    assert len(secret) == 6
    for ending in ("markdown", "latex"):
        shown = getattr(made, f"text_{ending}") + getattr(made, f"supplement_{ending}")
        assert sorted(secret.found_in(shown)) == sorted(secret)
