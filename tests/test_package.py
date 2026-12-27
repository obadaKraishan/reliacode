import re
import subprocess
import sys
from pathlib import Path

import yaml

import reliacode

ROOT = Path(__file__).parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"


def test_the_version_is_the_one_in_pyproject_toml() -> None:
    """After a change of the version, "uv sync" installs the package again with the new one."""
    settings = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.findall(r'^version = "(.+)"$', settings, re.MULTILINE) == [reliacode.__version__]


def test_the_import_prints_nothing() -> None:
    """Pydantic before 2.10 warns about each field whose name begins with ``model_``, unless the
    record allows such names. Whoever uses reliacode could do nothing about it."""
    done = subprocess.run(
        [sys.executable, "-c", "import reliacode"], capture_output=True, text=True, timeout=60
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


def test_github_tries_every_python_that_the_package_names() -> None:
    """The lowest versions of what reliacode needs belong to the oldest Python, and the newest ones
    to the newest."""
    settings = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    named = re.findall(r'"Programming Language :: Python :: (3\.\d+)"', settings)
    assert f'requires-python = ">={named[0]}"' in settings
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    assert jobs["test"]["strategy"]["matrix"]["python-version"] == named
    ends = jobs["versions"]["strategy"]["matrix"]["include"]
    assert [each["python-version"] for each in ends] == [named[0], named[-1]]
    guide = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert f"supports Python {named[0]} to {named[-1]}." in guide


def test_github_tries_every_system_before_the_package_names_them_all() -> None:
    settings = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"Operating System :: OS Independent"' in settings
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    systems = [each["system"] for each in jobs["systems"]["strategy"]["matrix"]["include"]]
    assert (jobs["test"]["runs-on"], sorted(systems)) == ("ubuntu-latest", ["Windows", "macOS"])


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
