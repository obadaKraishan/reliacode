"""What the documentation site adds to the pages in docs/, as far as it can be checked without
Sphinx: docs/conf.py and where the links lead. The built site has its own test."""

import re
import runpy
from pathlib import Path

import pytest

from reliacode.prevalence import COVERAGE_GUIDE

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "docs"
CONF = runpy.run_path(str(DOCS / "conf.py"))
MAIN = "https://github.com/obadaKraishan/reliacode"
PAGES = {
    path.relative_to(DOCS).with_suffix("").as_posix(): path.read_text(encoding="utf-8")
    for path in sorted(DOCS.rglob("*.md"))
    if "_build" not in path.parts
}
LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")


def on_site(page: str) -> str:
    return CONF["links_to_github"](page, PAGES[page])


@pytest.mark.parametrize(
    ("page", "link", "there"),
    [
        ("codebook-format", "../examples/codebooks/", f"{MAIN}/tree/main/examples/codebooks"),
        ("methods", "../tests/fixtures/a.md", f"{MAIN}/blob/main/tests/fixtures/a.md"),
        ("reference/ledger", "../../CHANGELOG.md", f"{MAIN}/blob/main/CHANGELOG.md"),
        ("reference/ledger", "../ledger.md", "../ledger.md"),
        ("methods", "ledger.md#prices", "ledger.md#prices"),
        ("methods", "https://pandoc.org", "https://pandoc.org"),
    ],
)
def test_only_a_link_out_of_the_docs_leads_to_github(page: str, link: str, there: str) -> None:
    assert CONF["links_to_github"](page, f"See [this]({link}).") == f"See [this]({there})."


@pytest.mark.parametrize("page", PAGES)
def test_every_link_to_a_file_leads_somewhere(page: str) -> None:
    """On GitHub, a link leads to a file or folder of the repository. On the site, it leads to a
    page of the docs or to the same file on GitHub."""
    for text, link in LINK.findall(PAGES[page]):
        path, _, _ = link.partition("#")
        if path and "://" not in path:
            assert ((DOCS / page).parent / path).exists(), (page, text, link)
    for _, link in LINK.findall(on_site(page)):
        path, _, _ = link.partition("#")
        if path.startswith(f"{MAIN}/blob/main/"):
            assert (ROOT / path.removeprefix(f"{MAIN}/blob/main/")).is_file(), link
        elif path.startswith(f"{MAIN}/tree/main/"):
            assert (ROOT / path.removeprefix(f"{MAIN}/tree/main/")).is_dir(), link
        elif path and "://" not in path:
            assert DOCS in ((DOCS / page).parent / path).resolve().parents, link


@pytest.mark.parametrize("page", PAGES)
def test_a_link_to_a_page_has_the_pages_name(page: str) -> None:
    """A visitor of the site sees no files, so a page is not called docs/ledger.md there."""
    for text, link in LINK.findall(on_site(page)):
        if "://" not in link:
            assert ".md" not in text, (page, text, link)


def test_the_sidebar_leads_to_every_page_and_to_files_that_exist() -> None:
    there = re.findall(r"^[\w ]+ <(\S+)>$", PAGES["index"], re.MULTILINE)
    pages = ["index" if link == "self" else link for link in there if "://" not in link]
    assert sorted(pages) == sorted(PAGES)
    for link in there:
        if link.startswith(f"{MAIN}/blob/"):
            assert (ROOT / link.removeprefix(f"{MAIN}/blob/main/")).is_file(), link


def test_the_citation_names_the_last_release() -> None:
    """The CHANGELOG has the releases. A version that is still being written is not one of them, so
    the page need not change with every version. Before the first release, it says there is none."""
    changes = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    released = re.findall(r"^## \[(\d[^\]]*)\]", changes, re.MULTILINE)
    page = PAGES["citing"]
    assert ("There is no release yet" in page) == (not released)
    if released:
        assert f"(Version {released[0]})" in page
        assert f"  version = {{{released[0]}}}," in page


@pytest.mark.parametrize("file", ["README.md", "CONTRIBUTING.md", "CHANGELOG.md", "pyproject.toml"])
def test_a_link_to_the_site_leads_to_one_of_its_pages(file: str) -> None:
    text = (ROOT / file).read_text(encoding="utf-8")
    pages = re.findall(rf"{re.escape(CONF['html_baseurl'])}([\w/.-]*)", text)
    assert pages
    for page in pages:
        assert (page.removesuffix(".html") or "index") in PAGES, page


def test_the_readme_has_full_addresses_only() -> None:
    """PyPI shows the README on a page of its own. A link to a file beside it would lead nowhere."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(\s*<?([^)\s>]+)", text)  # also the address of an image
    links += re.findall(r"^\s*\[[^\]]+\]:\s*<?([^\s>]+)", text, re.MULTILINE)
    links += re.findall(r"""(?:href|src)=["']([^"']*)""", text)
    assert links
    for link in links:
        assert link.startswith("https://"), link
        if link.startswith(f"{MAIN}/blob/main/"):
            assert (ROOT / link.removeprefix(f"{MAIN}/blob/main/")).is_file(), link


def test_the_address_in_a_note_leads_to_the_part_of_the_guide_it_names() -> None:
    """The note on a large stratum sends its reader to a heading, by its name and its address."""
    page, _, place = COVERAGE_GUIDE.removeprefix(CONF["html_baseurl"]).partition("#")
    headings = re.findall(r"^##+ (.+)$", PAGES[page.removesuffix(".html")], re.MULTILINE)
    there = [heading for heading in headings if heading.lower().replace(" ", "-") == place]
    assert there == ["How well the interval covers"]


def test_contributing_builds_the_site_as_the_checks_do() -> None:
    command = "sphinx-build -n -W --keep-going -b html docs docs/_build/html\n"
    for file in ("CONTRIBUTING.md", ".github/workflows/docs.yml"):
        assert command in (ROOT / file).read_text(encoding="utf-8")
