"""What docs/privacy.md says of the requests and the files, checked on those of the quickstart. The
tests of the ledger, the state files and the methods text go through the harder cases."""

import re
from pathlib import Path

import pytest

import reliacode
from quickstart_case import do_the_quickstart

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
