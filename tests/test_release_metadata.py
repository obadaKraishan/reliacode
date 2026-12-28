"""A release has its version, its author, its day and its DOI in several files. They agree, and what
is still open is open in all of them."""

import json
import re
from pathlib import Path

import yaml

import reliacode

ROOT = Path(__file__).parent.parent
CHANGES, CITING, README = (
    (ROOT / file).read_text(encoding="utf-8")
    for file in ("CHANGELOG.md", "docs/citing.md", "README.md")
)
CITATION = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
ZENODO = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
TITLE = CITATION["title"]
#: APA writes a title like a sentence, and BibTeX keeps capital letters only inside braces.
IN_APA = TITLE.replace("Content Analysis", "content analysis")
IN_BIBTEX = TITLE.replace("LLM", "{LLM}")
#: The newest release in the CHANGELOG, with its day, or "Unreleased" before that day.
VERSION, DAY = re.findall(r"^## \[(\d[^\]]*)\] - (.+)$", CHANGES, re.MULTILINE)[0]


def test_every_file_names_the_version_of_the_last_release() -> None:
    assert CITATION["version"] == ZENODO["version"] == VERSION
    if ".dev" not in reliacode.__version__:
        assert reliacode.__version__ == VERSION


def test_zenodo_gets_what_the_citation_says() -> None:
    (author,) = CITATION["authors"]
    name = f"{author['family-names']}, {author['given-names']}"
    assert ZENODO["creators"] == [{"name": name, "affiliation": author["affiliation"]}]
    assert ZENODO["title"] == TITLE
    assert ZENODO["keywords"] == CITATION["keywords"]
    # Zenodo writes the name of a license in small letters.
    assert ZENODO["license"] == CITATION["license"].lower()
    assert f"  author = {{{name}}},\n  title = {{{IN_BIBTEX}}}," in CITING


def test_every_entry_has_the_whole_title() -> None:
    assert TITLE.startswith("reliacode: ")
    # The release and a development version.
    assert CITING.count(f"). *{IN_APA}*\n> (Version ") == CITING.count("[Computer software]") == 2
    assert CITING.count(IN_BIBTEX) == CITING.count("@software{reliacode,") == 1


def test_the_day_is_open_everywhere_or_the_same_everywhere() -> None:
    if DAY == "Unreleased":
        assert "date-released" not in CITATION
    else:
        assert re.fullmatch(r"\d{4}-\d\d-\d\d", DAY)
        assert CITATION["date-released"] == DAY
        assert f"({DAY[:4]}). *{IN_APA}*\n> (Version {VERSION})" in CITING
        assert f"  year = {{{DAY[:4]}}},\n  version = {{{VERSION}}}," in CITING


def test_the_doi_is_open_everywhere_or_the_same_everywhere() -> None:
    """Zenodo gives one DOI to all versions together and one to each version. The page on citing
    names the version's own, because only that one leads to the same code."""
    dois = {entry["description"]: entry["value"] for entry in CITATION.get("identifiers", [])}
    everything = CITATION.get("doi")
    assert everything == dois.get("Concept DOI: all versions of reliacode")
    assert set(re.findall(r"10\.5281/zenodo\.\d+", README)) == ({everything} - {None})
    own = dois.get(f"Version DOI: reliacode {VERSION}")
    assert ("**DOI: open.**" in CITING) == (own is None)
    entry = f"(Version {VERSION}) [Computer software].\n> "
    if own is None:
        assert f"{entry}https://github.com/obadaKraishan/reliacode\n" in CITING
    else:
        assert len(set(dois.values())) == len(dois)
        assert all(re.fullmatch(r"10\.5281/zenodo\.\d+", doi) for doi in dois.values())
        assert f"{entry}https://doi.org/{own}\n" in CITING
        assert f"  doi = {{{own}}},\n  url = {{https://doi.org/{own}}},\n" in CITING
        assert f"https://doi.org/{everything}" in CITING
