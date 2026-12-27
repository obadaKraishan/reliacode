"""The workflow that puts a release on PyPI. GitHub runs it only when a release is published, so its
steps are tried here before that day: on made-up packages, good and bad, and on the built ones where
RELIACODE_DIST names their folder, as in the job "Newest versions" of the checks."""

import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml

import reliacode

TEXT = (Path(__file__).parent.parent / ".github" / "workflows" / "publish.yml").read_text(
    encoding="utf-8"
)
FILE = yaml.safe_load(TEXT)
BUILD, PUBLISH = FILE["jobs"]["build"], FILE["jobs"]["publish"]
#: What the build job types into the terminal, by the name of the step.
STEPS = {step["name"]: step["run"] for step in BUILD["steps"] if "run" in step}
_, TAG, DATA, INSTALL = STEPS

on_linux = pytest.mark.skipif(
    sys.platform == "win32", reason="The workflow runs on Linux, and Windows has other commands"
)


def test_only_a_published_release_starts_it() -> None:
    started_by = FILE[True]  # to YAML, the word "on" is true
    assert started_by == {"release": {"types": ["published"]}}


def test_it_keeps_no_secret_and_only_the_upload_may_ask_for_a_token() -> None:
    assert "secrets." not in TEXT
    assert FILE["permissions"] == {"contents": "read"}
    assert "permissions" not in BUILD
    assert PUBLISH["permissions"] == {"id-token": "write"}


def test_the_upload_waits_for_the_maintainer_and_takes_only_what_was_tried() -> None:
    assert PUBLISH["environment"]["name"] == "pypi"
    assert PUBLISH["needs"] == "build"
    assert BUILD["steps"][-1]["with"]["path"] == "dist/"
    used = [step["uses"].partition("@")[0] for step in PUBLISH["steps"]]
    assert used == ["actions/download-artifact", "pypa/gh-action-pypi-publish"]


def made_up(folder: Path, in_source: str = "", in_wheel: str = "") -> None:
    """The two packages of an invented version 0.1.0, each with one more file if it has a name."""
    (dist := folder / "dist").mkdir()
    with tarfile.open(dist / "reliacode-0.1.0.tar.gz", "w:gz") as source:
        for name in filter(None, ["reliacode-0.1.0/README.md", in_source]):
            source.addfile(tarfile.TarInfo(name))
    with zipfile.ZipFile(dist / "reliacode-0.1.0-py3-none-any.whl", "w") as wheel:
        for name in filter(None, ["reliacode/__init__.py", in_wheel]):
            wheel.writestr(name, "")


def passes(step: str, folder: Path, tag: str = "v0.1.0") -> bool:
    """Whether a step is content. It runs as GitHub runs it on Linux."""
    done = subprocess.run(
        ["bash", "-e", "-c", STEPS[step]],
        cwd=folder,
        env=os.environ | {"TAG": tag},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
    )
    print(done.stdout)
    return done.returncode == 0


@on_linux
def test_the_tag_must_name_the_version_of_both_packages(tmp_path: Path) -> None:
    made_up(tmp_path)
    assert passes(TAG, tmp_path)
    assert not passes(TAG, tmp_path, "v0.1.1")
    wheel = tmp_path / "dist" / "reliacode-0.1.0-py3-none-any.whl"
    wheel.rename(wheel.with_name("reliacode-0.1.1-py3-none-any.whl"))
    assert not passes(TAG, tmp_path)


@on_linux
def test_nothing_else_may_lie_beside_the_two_packages(tmp_path: Path) -> None:
    made_up(tmp_path)
    (tmp_path / "dist" / "reliacode-0.0.9.tar.gz").touch()
    assert not passes(TAG, tmp_path)


@on_linux
@pytest.mark.parametrize(
    ("in_source", "in_wheel", "content"),
    [
        ("", "", True),
        ("reliacode-0.1.0/tests/test_data.py", "reliacode/data.py", True),
        ("reliacode-0.1.0/examples/economic-news/data/texts.csv", "", False),
        ("", "reliacode/data/texts.csv", False),
        ("", "data/texts.csv", False),
    ],
)
def test_a_package_that_holds_a_data_folder_is_refused(
    in_source: str, in_wheel: str, content: bool, tmp_path: Path
) -> None:
    made_up(tmp_path, in_source, in_wheel)
    assert passes(DATA, tmp_path) == content


@on_linux
def test_a_package_that_cannot_be_read_is_refused(tmp_path: Path) -> None:
    made_up(tmp_path)
    (tmp_path / "dist" / "reliacode-0.1.0.tar.gz").write_bytes(b"not a package")
    assert not passes(DATA, tmp_path)


@on_linux
@pytest.mark.skipif(
    "RELIACODE_DIST" not in os.environ, reason="RELIACODE_DIST names no folder with built packages"
)
def test_the_built_packages_pass_every_step(tmp_path: Path) -> None:
    """The last step gets the packages that reliacode needs from the internet."""
    for name in ("right", "wrong"):
        shutil.copytree(os.environ["RELIACODE_DIST"], tmp_path / name / "dist")
    tag = f"v{reliacode.__version__}"
    assert all(passes(step, tmp_path / "right", tag) for step in (TAG, DATA, INSTALL))
    assert not passes(INSTALL, tmp_path / "wrong", "v9.9.9")
