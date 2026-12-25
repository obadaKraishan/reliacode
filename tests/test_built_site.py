"""The documentation site as Sphinx built it: no page loads anything from another host, every link
within the site leads somewhere, and the reference prints each field and parameter once, with its
type and a description.

Sphinx needs a newer Python than the package does, so these tests run only where RELIACODE_SITE
names the folder of a built site, as in the job "Site" of the checks."""

import html
import os
import posixpath
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from reference_case import CLASSES, FUNCTIONS, MEMBERS, NAMES, described, fields, parameters
from reliacode.prevalence import COVERAGE_GUIDE

if "RELIACODE_SITE" not in os.environ:
    pytest.skip("RELIACODE_SITE names no built site", allow_module_level=True)
SITE = Path(os.environ["RELIACODE_SITE"])
#: The attributes that make a browser load something.
LOADING = {"src", "srcset", "href", "data", "poster", "action", "formaction", "background"}
#: What a <link> can be that only names another page.
NAMED = {"canonical", "next", "prev", "search", "index"}


class Page(HTMLParser):
    """What a page loads, where its links lead and which places in it a link can lead to."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.loads: list[str] = []
        self.links: list[str] = []
        self.places: set[str] = set()
        self.html = (SITE / name).read_text(encoding="utf-8")
        self.feed(self.html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        given = {name.rpartition(":")[2]: value or "" for name, value in attrs}
        assert given.get("http-equiv") != "refresh", "this page sends its readers away"
        self.places.add(given.get("id", ""))
        if tag == "a" or given.get("rel") in NAMED:
            self.links.append(given.get("href", ""))
        else:
            self.loads += [value for name, value in given.items() if name in LOADING]


@pytest.fixture(scope="module")
def pages() -> dict[str, Page]:
    names = [path.relative_to(SITE).as_posix() for path in sorted(SITE.rglob("*.html"))]
    assert {"index.html", "quickstart.html", "reference/index.html", "search.html"} <= {*names}
    return {name: Page(name) for name in names}


def is_outside(address: str) -> bool:
    return "//" in address and not address.startswith("data:")


def test_the_site_loads_nothing_from_another_host(pages: dict[str, Page]) -> None:
    """No font, script, picture or counter. A style's data: address holds what it shows."""
    styles = {path.name: path.read_text(encoding="utf-8") for path in SITE.rglob("*.css")}
    assert "furo.css" in styles
    loaded = [(name, load) for name, page in pages.items() for load in page.loads]
    for name, text in [*styles.items(), *((name, page.html) for name, page in pages.items())]:
        loaded += [(name, address) for address in re.findall(r"url\([\"']?([^)\"']+)", text)]
        loaded += [(name, address) for address in re.findall(r"@import\s+([^;]+);", text)]
    assert len(loaded) > 100
    assert [each for each in loaded if is_outside(each[1])] == []


def test_no_script_names_another_host_or_sets_a_cookie(pages: dict[str, Page]) -> None:
    scripts = {path.name: path.read_text(encoding="utf-8") for path in SITE.rglob("*.js")}
    assert "furo.js" in scripts
    for name, page in pages.items():
        scripts[name] = "\n".join(re.findall(r"<script[^>]*>(.*?)</script>", page.html, re.DOTALL))
    for name, script in scripts.items():
        code = re.sub(r"/\*.*?\*/|^\s*//.*?$", "", script, flags=re.DOTALL | re.MULTILINE)
        addresses = re.findall(r"(?:https?:|wss?:|[\"'`])//[\w.-]+", code)
        # The name of SVG looks like an address, but nothing is loaded from it.
        assert {*addresses} <= {"http://www.w3.org"}, name
        assert "cookie" not in code, name


def test_every_link_within_the_site_leads_somewhere(pages: dict[str, Page]) -> None:
    for name, page in pages.items():
        for link in page.links:
            if re.match(r"\w+:", link):
                continue
            path, _, place = link.partition("#")
            beside = posixpath.join(posixpath.dirname(name), path)
            there = posixpath.normpath(beside) if path else name
            assert there in pages, (name, link)
            assert not place or html.unescape(place) in pages[there].places, (name, link)


def test_the_address_in_a_note_leads_to_a_place_on_the_site(pages: dict[str, Page]) -> None:
    page, _, place = COVERAGE_GUIDE.rpartition("/")[2].partition("#")
    assert place in pages[page].places


def entry(pages: dict[str, Page], name: str) -> str:
    """One entry of the reference, from its name to the next one."""
    place = f'id="reliacode.{name}"'
    (text,) = [page.html.partition(place)[2] for page in pages.values() if place in page.html]
    return text.partition('<dt class="sig')[0]


def words(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text))


@pytest.mark.parametrize("name", CLASSES | FUNCTIONS | MEMBERS)
def test_each_field_and_parameter_stands_there_once_with_its_type(
    name: str, pages: dict[str, Page]
) -> None:
    thing = (CLASSES | FUNCTIONS | MEMBERS)[name]
    expected = fields(thing) or described(thing, "Args") if name in CLASSES else parameters(thing)
    # An error that a function raises has no type, so it is not among these.
    row = r"<p><strong>(\w+)</strong> \(((?:(?!</p>).)+?)\) \u2013 ((?:(?!</p>).)+)</p>"
    shown = re.findall(row, entry(pages, name), re.DOTALL)
    assert [each for each, _, _ in shown] == expected
    headings = re.findall(r'<dt class="field-\w+">(.*?)</dt>', entry(pages, name))
    assert headings or not expected
    assert len(headings) == len({*headings}), headings
    for each, kind, text in shown:
        assert re.fullmatch(r"[\w\[\], .|'-]+", words(kind)), (each, words(kind))
        assert len(words(text)) > 5, (each, words(text))


def test_the_reference_prints_nothing_private(pages: dict[str, Page]) -> None:
    for topic in NAMES:
        text = words(pages[f"reference/{topic}.html"].html.partition("<article")[2])
        assert "Annotated[" not in text and "Variables:" not in text
        assert re.findall(r"(?<![\w-])_[A-Za-z]\w*", text) == [], topic


def test_the_formulas_are_written_into_the_page(pages: dict[str, Page]) -> None:
    text = pages["prevalence.html"].html
    assert text.count("<math") > 5
    assert "$" not in words(text.partition("<article")[2]) and "\\frac" not in text
