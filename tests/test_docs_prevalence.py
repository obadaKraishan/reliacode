"""The example in docs/prevalence.md runs and prints what the page says it prints, and the figures
and messages in its text are the ones the code gives."""

import contextlib
import io
import json
import math
import re
import shutil
from pathlib import Path

import pytest

from helpers import EXAMPLES, FIXTURES, one_variable
from reliacode import parse_codebook, read_codes, variable_prevalence

DOC = (Path(__file__).parent.parent / "docs" / "prevalence.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"```(\w+)\n(.*?)```", DOC, flags=re.DOTALL)
YES_NO = parse_codebook(one_variable(["yes", "no"]))


def flat(text: str) -> str:
    return " ".join(text.split())


@pytest.fixture(scope="module")
def page(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Run every Python block of the page in order, in a folder with the example codebook, and
    keep what each printed."""
    folder = tmp_path_factory.mktemp("prevalence")
    (folder / "examples" / "codebooks").mkdir(parents=True)
    shutil.copy(EXAMPLES / "incivility.yaml", folder / "examples" / "codebooks")
    namespace: dict[str, object] = {}
    printed = []
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        for number, (language, body) in enumerate(BLOCKS):
            if language != "python":
                continue
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile(body, "docs/prevalence.md", "exec"), namespace)
            following = BLOCKS[number + 1] if number + 1 < len(BLOCKS) else ("", "")
            printed.append((output.getvalue(), following))
    namespace["printed"] = printed
    return namespace


def test_each_example_prints_what_the_page_shows(page: dict[str, object]) -> None:
    checked = 0
    for output, (language, shown) in page["printed"]:
        if output:
            assert language == "text"
            assert output == shown
            checked += 1
    assert checked == 4


def test_the_figures_in_the_text_are_right(page: dict[str, object]) -> None:
    result = page["result"]
    aspersion = result.category("aspersion")
    assert round(100 * aspersion.model_only, 1) == 25.0
    assert round(100 * aspersion.classical.value, 1) == round(100 * aspersion.ppi.value, 1) == 19.5
    assert round(100 * (aspersion.classical.high - aspersion.classical.low)) == 11
    assert round(100 * (aspersion.ppi.high - aspersion.ppi.low)) == 7
    assert "The model alone puts aspersion in 25.0% of the comments." in DOC
    assert "with an interval 11 points wide" in DOC and "to about 7 points" in DOC
    assert f"λ = {aspersion.model_weight:.2f} for aspersion" in DOC
    assert f"about {aspersion.effective_gold_units:.0f} gold comments" in DOC
    lying = result.category("lying")
    assert lying.tuned_weight > 1 and lying.model_weight == 1
    assert (lying.gold_with_code, result.category("vulgarity").gold_with_code) == (4, 6)
    assert "Only 4 gold comments have `lying` and 6 have `vulgarity`" in DOC
    unused = result.category("pejorative_for_speech")
    assert unused.model_weight is None and unused.ppi.standard_error == 0
    assert any("understates the uncertainty" in note for note in unused.notes)


def test_the_estimates_add_up_to_1_only_with_one_weight(page: dict[str, object]) -> None:
    result = page["result"]
    assert sum(c.ppi.value for c in result.categories) != pytest.approx(1, abs=1e-12)
    fixed = variable_prevalence(
        page["codebook"], page["codes"], "incivility_form", gold=["anna", "ben"], model_weight=1
    )
    assert sum(c.ppi.value for c in fixed.categories) == pytest.approx(1, abs=1e-12)


def test_the_methods_sentence_uses_the_examples_figures(page: dict[str, object]) -> None:
    aspersion = page["by_site"].category("aspersion")
    sentence = flat(DOC)
    ppi, classical = aspersion.ppi, aspersion.classical
    assert (
        f"{100 * ppi.value:.1f}% of comments (95% CI [{100 * ppi.low:.1f}, {100 * ppi.high:.1f}]; "
        f"λ = {aspersion.model_weight:.2f}, worth about {aspersion.effective_gold_units:.0f} gold "
        "comments)"
    ) in sentence
    assert f"{100 * aspersion.model_only:.1f}% in the model's codes alone" in sentence
    assert (
        f"{100 * classical.value:.1f}% [{100 * classical.low:.1f}, {100 * classical.high:.1f}] "
        "in the gold sample alone"
    ) in sentence


def test_agreed_units_only_leave_out_the_units_where_the_coders_differ(
    page: dict[str, object],
) -> None:
    agreed = page["choice"]
    assert (agreed.gold_units, agreed.gold_missing_units) == (194, 6)
    assert agreed.notes[-1].endswith("missing at random within their stratum.")
    assert page["result"].split_units == 6


def test_the_note_on_a_large_stratum_is_the_real_one(page: dict[str, object]) -> None:
    by_site = page["by_site"]
    notes = [note for note in by_site.category("vulgarity").notes if "nominal" in note]
    assert len(notes) == 1
    assert f"`{notes[0]}`" in DOC
    assert not any("nominal" in note for note in by_site.category("aspersion").notes)


def test_the_gold_rule_is_kept_with_the_result(page: dict[str, object]) -> None:
    assert page["agreed"].gold_rule == "agreed units only"
    assert page["choice"].gold_rule is None
    assert page["agreed"].categories == page["choice"].categories
    assert '`agreed.gold_rule` is now `"agreed units only"`' in DOC


def yes_no(model: dict[str, str | None], gold: dict[str, str | None]):
    found = [{"unit": u, "coder": "model", "variable": "v", "value": c} for u, c in model.items()]
    found += [{"unit": u, "coder": "anna", "variable": "v", "value": c} for u, c in gold.items()]
    return read_codes(YES_NO, found)


def test_the_messages_on_the_page_are_the_real_ones() -> None:
    reasons = [
        variable_prevalence(YES_NO, yes_no(model, gold), "v", gold="anna").categories[0].ppi.reason
        for model, gold in (
            ({"u1": None}, {"u1": "yes"}),
            ({"u1": "yes"}, {"u1": None}),
            ({"u1": "yes", "u2": "no"}, {"u1": "yes"}),
        )
    ]
    model = {f"f{n}": "yes" if n % 2 else "no" for n in range(6)} | {
        f"n{n}": "no" for n in range(4)
    }
    strata = {unit: "forum" if unit[0] == "f" else "news" for unit in model}
    stratified = variable_prevalence(
        YES_NO,
        yes_no(model, {"f0": "no", "f1": "yes", "n0": "no"}),
        "v",
        gold="anna",
        strata=strata,
    )
    reasons.append(stratified.categories[0].ppi.reason)
    three = parse_codebook(one_variable(["a", "b", "c"]))
    found = [
        {"unit": f"u{n}", "coder": "model", "variable": "v", "value": "ab"[n % 2]}
        for n in range(10)
    ]
    found += [
        {"unit": f"u{n}", "coder": "anna", "variable": "v", "value": "abc"[n % 3]}
        for n in range(10)
    ]
    no_weight = variable_prevalence(three, read_codes(three, found), "v", gold="anna")
    reasons.append(no_weight.category("c").notes[0])
    for reason in reasons:
        assert f"`{reason}`" in DOC, reason


def test_the_comparison_with_ppi_py_is_right() -> None:
    from reliacode.prevalence import _Stratum, _tuned_weight

    reference = json.loads((FIXTURES / "ppi_reference.json").read_text(encoding="utf-8"))
    differences = []
    for data in reference["sets"]:
        model = [int(code) for code in data["model"]]
        labels = tuple(data["labels"])
        ours = _tuned_weight(
            [_Stratum(len(model), sum(model), labels, tuple(model[: len(labels)]))]
        )
        differences.append(abs(ours - data["tuned"]["lambda_unclipped"]))
    assert f"{max(differences):.3f}" == "0.011"
    assert "the two tuned weights differ by at most 0.011" in DOC
    assert reference["made_with"]["ppi-python"] in DOC


def test_the_normal_quantile_on_the_page_is_right() -> None:
    from statistics import NormalDist

    assert f"{NormalDist().inv_cdf(0.975):.2f}" == "1.96"
    assert "(1.96 for 95%)" in DOC
    assert math.isclose(NormalDist().inv_cdf(0.975), 1.959963984540054)
