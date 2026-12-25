import re
from pathlib import Path

import reliacode

WORKFLOWS = Path(__file__).parent.parent / ".github" / "workflows"


def test_version_is_a_development_version() -> None:
    assert reliacode.__version__.startswith("0.1.0")


def test_every_action_is_pinned_to_a_commit() -> None:
    """A tag can be moved to other code, a commit cannot. The version stands in a comment."""
    lines = [
        line.partition("uses: ")[2]
        for file in sorted(WORKFLOWS.glob("*.yml"))
        for line in file.read_text(encoding="utf-8").splitlines()
        if "uses:" in line
    ]
    assert lines
    for line in lines:
        assert re.fullmatch(r"[\w-]+/[\w-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", line), line
