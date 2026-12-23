"""The examples in docs/methods.md and the README run, and the page shows what they print. The
sentences and limits that the page names are the real ones, and its LaTeX document compiles."""

import contextlib
import csv
import io
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import reliacode
from helpers import EXAMPLES, FIXTURES
from methods_case import (
    CODEBOOK,
    PRICES,
    SEVERITY,
    SEVERITY_OF,
    Study,
    agree,
    answer,
    coded,
    golden,
    small,
    study,
    with_settings,
    written,
)
from reliacode import (
    FakeBackend,
    Ledger,
    _methods_facts,
    _methods_text,
    codebook_reliability,
    read_codes,
    summarize,
)

DOCS = Path(__file__).parent.parent / "docs"
DOC = (DOCS / "methods.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"```(\w+)\n(.*?)```", DOC, flags=re.DOTALL)
GOLDEN = FIXTURES / "methods"


def flat(text: str) -> str:
    return " ".join(text.split())


def write_files(of: Study, folder: Path) -> None:
    """The files that the page's example starts from."""
    (folder / "examples" / "codebooks").mkdir(parents=True)
    shutil.copy(EXAMPLES / "incivility.yaml", folder / "examples" / "codebooks")
    saved = of.run.model_dump_json(indent=2)
    (folder / "coding-run.json").write_text(saved, encoding="utf-8")
    lines = "".join(f"{each.model_dump_json()}\n" for each in of.entries)
    (folder / "ledger.jsonl").write_text(lines, encoding="utf-8")
    people = [row for row in of.codes.rows() if row["coder"] != "model"]
    sites = [{"unit": unit, "site": site} for unit, site in of.sites.items()]
    for name, rows in (("human_codes.csv", people), ("sites.csv", sites)):
        with (folder / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


@pytest.fixture(scope="module")
def page(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Run every Python block of the page in order, in a folder with the study's files, as
    reliacode 0.1.0 would, and keep what each printed."""
    folder = tmp_path_factory.mktemp("methods")
    write_files(study(), folder)
    namespace: dict[str, object] = {}
    printed = []
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        patch.setattr(reliacode, "__version__", "0.1.0")
        for language, body in BLOCKS:
            if language == "python":
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    exec(compile(body, "docs/methods.md", "exec"), namespace)
                printed.append(output.getvalue())
    return namespace | {"printed": [each for each in printed if each], "folder": folder}


def test_the_example_prints_the_text_on_the_page(page: dict[str, object]) -> None:
    text, _ = page["printed"]
    shown = re.sub(r"(?m)^> ?", "", "".join(re.findall(r"(?m)^>.*\n", DOC)))
    assert [flat(each) for each in shown.split("\n\n")] == text.strip().split("\n\n")
    assert text.strip() == (GOLDEN / "methods.md").read_text(encoding="utf-8").strip()


def test_the_example_prints_the_points_on_the_page(page: dict[str, object]) -> None:
    assert page["printed"][1] == dict(BLOCKS)["text"]


def test_the_files_saved_on_the_page_are_the_golden_files(page: dict[str, object]) -> None:
    for path in sorted(GOLDEN.iterdir()):
        saved = page["folder"] / path.name
        assert saved.read_text(encoding="utf-8") == path.read_text(encoding="utf-8")


def test_the_right_lines_of_a_ledger(page: dict[str, object]) -> None:
    assert len(page["lines"]) == 2033
    assert page["ledger"] == study().ledger


def test_the_example_in_the_readme_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    readme = (DOCS.parent / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL)
    (block,) = [each for each in blocks if "methods_text(" in each]
    of = study()
    write_files(of, tmp_path)
    people = [row for row in of.codes.rows() if row["coder"] != "model"]
    people += [row | {"variable": SEVERITY, "value": SEVERITY_OF[row["value"]]} for row in people]
    names = {
        "reliacode": reliacode,
        "codebook": CODEBOOK,
        "run": of.run,
        "ledger": Ledger(tmp_path / "ledger.jsonl", prices=PRICES),
        "codes": read_codes(CODEBOOK, people, run=of.run),
    }
    monkeypatch.chdir(tmp_path)
    exec(compile(block, "README.md", "exec"), names)
    methods = names["methods"]
    assert (tmp_path / "methods.md").read_text(encoding="utf-8") == methods.text_markdown
    assert (tmp_path / "supplement.md").read_text(encoding="utf-8") == methods.supplement_markdown
    for said in ("cost 1.01 USD", "among anna, ben and the model", "prediction-powered inference"):
        assert said in methods.text_markdown
    assert "how they were trained" in " ".join(methods.still_to_write)


def test_what_is_missing_is_said_in_the_words_on_the_page() -> None:
    of = study()
    people = {"anna": ["none"] * 4, "ben": ["none"] * 4}
    undefined = codebook_reliability(
        CODEBOOK, coded(CODEBOOK, severity=people), seed=1, resamples=50, variables=[SEVERITY]
    )
    cases = {
        "no ledger is given with the run": {"run": of.run},
        "no run is given with the ledger": {"ledger": of.ledger},
        "the ledger was summarized without prices": {"ledger": summarize(of.entries, None)},
        "a model coded, and no agreement is given": {"run": of.run},
        "one of the variables coded has no agreement figures": of.inputs,
        "the agreement given is between people only": {"run": of.run, "reliability": of.coders},
        "alpha is not defined for a variable": {"reliability": undefined},
        "the answers came from `FakeBackend`": {
            "run": small([], backend=FakeBackend([answer("none")] * 2))
        },
    }
    rows = dict(re.findall(r"(?m)^\| ([^|]+) \| `([^|]+)` \|$", DOC))
    assert rows.keys() == cases.keys()
    for when, sentence in rows.items():
        text = written(**{"units": "comments"} | cases[when]).text_markdown
        start, _, end = sentence.partition(" ..., ")
        assert start in text and end in text, when


def test_the_rounding_and_the_limits_on_the_page_are_the_real_ones() -> None:
    assert 'An alpha of 0.997 is\n  "above 0.99"' in DOC
    assert "alpha above 0.99 for" in written(reliability=agree(0.997)).text_markdown
    assert 'a share of 0.03% is "below 0.1%"' in DOC
    assert _methods_facts.share(0.0003) == "below 0.1"
    assert "Up to five variables get their figures" in DOC and _methods_facts.MOST_VARIABLES == 5
    assert "names up to ten codes" in DOC and _methods_text.MOST_CODES == 10


def test_the_supplement_says_when_the_prompts_are_left_out() -> None:
    assert "supplement then says so" in flat(DOC)
    made = written(run=study().run, prompts=False)
    assert "The prompt is not printed here." in made.supplement_markdown


def test_a_hosted_address_is_printed_and_a_local_one_is_not() -> None:
    hosted = with_settings(study().run, endpoint="https://api.example.org/an-account/v1")
    assert "https://api.example.org/an-account/v1" in written(run=hosted).supplement_markdown
    local = with_settings(study().run, endpoint="http://192.168.7.7/an-account/v1")
    assert "an-account" not in written(run=local).supplement_markdown


def test_every_item_of_the_checklist_has_a_row() -> None:
    items = re.findall(r"(?m)^\| ([A-G]\.\d) \| (?:[^|]+ \| ){2}[^|]+ \|$", DOC)
    assert items == [
        *("A.1", "A.2", "B.1", "B.2", "B.3", "B.4", "B.5"),
        *("C.1", "C.2", "D.1", "E.1", "E.2", "F.1", "G.1"),
    ]


def test_the_links_to_files_lead_somewhere() -> None:
    links = [each for each in re.findall(r"\]\(([^)]+)\)", DOC) if "://" not in each]
    assert len(links) >= 5
    assert all((DOCS / each).is_file() for each in links)


def test_the_latex_document_loads_what_the_supplement_needs() -> None:
    document = dict(BLOCKS)["latex"]
    needs = re.findall(r"\\usepackage\{(\w+)\}", golden().supplement_latex.splitlines()[0])
    assert needs == ["longtable", "booktabs"]
    assert all(rf"\usepackage{{{name}}}" in document for name in needs)
    assert re.findall(r"\\input\{(\w+)\}", document) == ["methods", "supplement"]


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex is not on this computer")
def test_the_latex_document_compiles(tmp_path: Path) -> None:
    golden().save(tmp_path / "methods.tex", tmp_path / "supplement.tex")
    (tmp_path / "paper.tex").write_text(dict(BLOCKS)["latex"], encoding="utf-8")
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, timeout=300)
    assert done.returncode == 0, done.stdout.decode("utf-8", "replace")[-3000:]
    assert (tmp_path / "paper.pdf").stat().st_size > 0
