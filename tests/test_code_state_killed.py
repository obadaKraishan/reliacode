"""A program that codes with a state file is killed with SIGKILL, which leaves it no time for
anything, and the same call goes on. The program is tests/state_case.py."""

import signal
import subprocess
import sys
from pathlib import Path

import pytest

import state_case
from reliacode import Ledger
from state_case import CALLS, RECIPES, coded, local, logging_server, timeless

#: For each moment, how many calls for the text "1" are made again, and how many of them the ledger
#: had already. A call has its line in the ledger as soon as its answer is checked.
MOMENTS = {
    "before the file is there": (0, 0),
    "in the first ask": (1, 0),
    "in the second ask": (2, 1),
    "in the check of the rule": (2, 1),
    "before its line": (2, 2),
    "after its line": (0, 0),
}
#: Rules need one call per text.
KILLS = [
    (recipe, moment)
    for recipe in RECIPES
    for moment in MOMENTS
    if recipe == "per_unit" or moment != "in the check of the rule"
]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGKILL")
@pytest.mark.parametrize(("recipe", "moment"), KILLS)
def test_a_killed_run_goes_on(recipe: str, moment: str, tmp_path: Path) -> None:
    program = [sys.executable, state_case.__file__, recipe, moment, str(tmp_path)]
    killed = subprocess.run(program, capture_output=True, timeout=60, check=False)
    assert killed.returncode == -signal.SIGKILL, killed.stderr.decode()

    log, state, ledger = (
        tmp_path / name for name in ("requests.jsonl", "run-state.jsonl", "ledger.jsonl")
    )
    assert state.exists() == (moment != "before the file is there")
    before = log.read_bytes().splitlines() if log.exists() else []
    backend = local(transport=logging_server(log))
    run = coded(backend, recipe, state=state, ledger=Ledger(ledger))
    after = log.read_bytes().splitlines()[len(before) :]

    log.unlink()
    assert timeless(run) == timeless(coded(backend, recipe))
    whole = log.read_bytes().splitlines()
    assert len(whole) == CALLS[recipe]
    again, recorded = MOMENTS[moment]
    assert before + after[again:] == whole
    assert after[:again] == before[len(before) - again :]
    assert len(Ledger(ledger).entries()) == CALLS[recipe] + recorded
