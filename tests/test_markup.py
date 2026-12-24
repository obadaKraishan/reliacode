"""The two writers behind a methods text: what each escapes, and the same words from both."""

import re

import pytest

from markup_tools import SPECIAL, markdown_cells, same_words, words_of_latex, words_of_markdown
from reliacode._markup import (
    DAGGER,
    LAMBDA,
    MINUS,
    TIE,
    Block,
    Bullets,
    Code,
    Column,
    Given,
    Hash,
    Heading,
    Line,
    Link,
    Listing,
    Paragraph,
    Piece,
    Quoted,
    Table,
    Title,
    hundredths_for,
    joined,
    latex,
    line,
    markdown,
)


def both(*blocks: Block) -> tuple[str, str]:
    """The blocks in Markdown and in LaTeX, once both are found to say the same words."""
    written = markdown(blocks), latex(blocks)
    same_words(*written)
    return written


def paragraph(*pieces: Piece) -> tuple[str, str]:
    in_markdown, in_latex = both(Paragraph(pieces))
    return in_markdown.removesuffix("\n"), in_latex.removesuffix("\n")


def table(*rows: tuple[Line, ...]) -> Table:
    share = 1 / len(rows[0])
    columns = tuple(Column((f"Column {n}",), share) for n in range(1, len(rows[0]) + 1))
    return Table("Table S1", ("Title",), columns, rows)


@pytest.mark.parametrize(
    ("sign", "in_markdown", "in_latex"),
    [
        ("\\", "\\\\", r"\textbackslash{}"),
        ("{", "{", r"\{"),
        ("}", "}", r"\}"),
        ("$", r"\$", r"\$"),
        ("&", r"\&", r"\&"),
        ("#", r"\#", r"\#"),
        ("%", "%", r"\%"),
        ("_", r"\_", r"\_"),
        ("^", r"\^", r"\textasciicircum{}"),
        ("~", r"\~", r"\textasciitilde{}"),
        ("<", r"\<", r"\textless{}"),
        (">", r"\>", r"\textgreater{}"),
        ("|", r"\|", r"\textbar{}"),
        ("`", r"\`", r"\textasciigrave{}"),
        ('"', '"', r"\symbol{34}"),
        ("*", r"\*", "*"),
        ("[", r"\[", "["),
        ("]", r"\]", "]"),
        ("@", r"\@", "@"),
        ("--", "--", "-{}-"),
        ("---", "---", "-{}-{}-"),
        ("''", "''", "'{}'"),
        (",,", ",,", ",{},"),
    ],
)
def test_each_special_sign_is_escaped(sign: str, in_markdown: str, in_latex: str) -> None:
    assert paragraph("a ", Given(f"x{sign}y"), " b") == (
        f"a x{in_markdown}y b",
        f"a x{in_latex}y b",
    )
    assert paragraph("a ", Quoted(f"x{sign}y")) == (f'a "x{in_markdown}y"', f"a ``x{in_latex}y''")


def test_a_text_made_of_every_special_sign_reads_the_same_everywhere() -> None:
    seen = " ".join(SPECIAL.split())
    for piece in (Given(SPECIAL), Quoted(SPECIAL), Code(SPECIAL)):
        for block in (
            Paragraph((piece,)),
            Heading((piece,), 1),
            Bullets(((piece,), ("And ", piece))),
            table((("one",), (piece,)), ((piece,), ())),
        ):
            assert seen in " ".join(same_words(markdown([block]), latex([block])))
    assert " ".join(same_words(markdown([Listing(SPECIAL)]), latex([Listing(SPECIAL)]))) == seen


def test_quotation_marks_in_latex_are_not_joined_by_an_apostrophe() -> None:
    assert paragraph(Quoted("the voters'")) == ('"the voters\'"', "``the voters'{}''")
    assert paragraph(Quoted("'tis")) == ('"\'tis"', "``'tis''")


def test_a_line_break_or_a_control_character_becomes_a_space() -> None:
    for text in (
        "two\nlines",
        "two \r\n\t lines",
        "two\u2028lines",
        "two\x07lines",
        "\ntwo lines ",
    ):
        for piece, shown in ((Given(text), "two lines"), (Quoted(text), '"two lines"')):
            assert paragraph("a ", piece)[0] == f"a {shown}"
        assert paragraph("a ", Code(text))[0] == "a `two lines`"


def test_other_scripts_pass_unchanged() -> None:
    for text in ("سخرية", "皮肉　と", "Attaque\u00a0: é ß ł", "Ирония", "λ †"):
        assert paragraph("a ", Given(text)) == (f"a {text}", f"a {text}")


def test_a_text_that_looks_like_a_list_does_not_start_one() -> None:
    for text, shown in (
        ("1. first", r"1\. first"),
        ("12) twelfth", r"12\) twelfth"),
        ("- item", r"\- item"),
        ("+", r"\+"),
        ("---", r"\---"),
        ("-1.5 points", "-1.5 points"),
        ("3.5 points", "3.5 points"),
    ):
        assert paragraph(Given(text))[0] == shown
        assert both(Bullets(((Given(text),),)))[0] == f"- {shown}\n"


def test_a_web_address_in_a_text_stays_whole() -> None:
    """GitHub makes a bare address a link and would show the backslashes inside it. In LaTeX, a
    long one may break across lines, and nothing is added to it."""
    in_markdown, in_latex = paragraph(Given("see https://osf.io/a_b?c=1&d=~2#e, or a_b."))
    assert in_markdown == r"see <https://osf.io/a_b?c=1&d=~2#e>, or a\_b."
    assert in_latex.startswith(r"see https://\allowbreak{}osf.\allowbreak{}io/\allowbreak{}a\_")
    assert in_latex.replace(r"\allowbreak{}", "") == (
        r"see https://osf.io/a\_b?c=1\&d=\textasciitilde{}2\#e, or a\_b."
    )
    assert paragraph(Quoted("https://osf.io/ab"))[0] == '"<https://osf.io/ab>"'


def test_code_is_fenced_by_more_backticks_than_it_holds() -> None:
    assert paragraph(Code("a_b"))[0] == "`a_b`"
    assert paragraph(Code("a `b` c"))[0] == "``a `b` c``"
    assert paragraph(Code("`a`"))[0] == "`` `a` ``"
    assert paragraph(Code("`a"))[0] == "`` `a ``"
    assert paragraph(Code("a`"))[0] == "`` a` ``"
    assert paragraph(Code("a ``` b"))[0] == "````a ``` b````"


def test_a_bar_in_code_in_a_table_is_written_as_text() -> None:
    """Readers of Markdown differ on a "|" in code in a table; outside one, it is code."""
    in_markdown, _ = both(table(((Code("a|b"),), (Code("c_d"),))))
    assert in_markdown.splitlines()[-1] == r"| a\|b | `c_d` |"
    assert paragraph(Code("a|b"))[0] == "`a|b`"


def test_a_cell_or_an_item_that_starts_with_a_bracket_or_a_star_is_guarded_in_latex() -> None:
    """After a row's end, "[off-topic]" stops the compile and "*starred" loses its star."""
    rows = (
        ((Given("[off-topic]"),), ("[0.90, 0.98]",)),
        ((Given("*starred"),), (Given("*"),)),
    )
    in_markdown, in_latex = both(table(*rows))
    assert in_markdown.splitlines()[-2:] == [
        r"| \[off-topic\] | [0.90, 0.98] |",
        r"| \*starred | \* |",
    ]
    assert in_latex.splitlines()[-5:-3] == [
        r"\raggedright{}[off-topic] & \raggedright{}[0.90, 0.98] \tabularnewline",
        r"\raggedright{}*starred & \raggedright{}* \tabularnewline",
    ]
    assert r"\item {}[off-topic]" in both(Bullets(((Given("[off-topic]"),),)))[1]
    assert both(Listing("[off-topic]\n*starred"))[1].splitlines()[1:3] == [
        r"{}[off-topic]\par",
        r"{}*starred\par",
    ]


def test_a_table_in_both_formats() -> None:
    columns = (Column(("Code",), 0.6), Column(("Weight, ", LAMBDA), 0.4, right=True))
    rows = (
        ((Quoted("Lying"), " (", Code("lying"), ")", DAGGER), (MINUS, "0.04 [0.10,", TIE, "0.20]")),
        ((Quoted("None"),), ()),
    )
    in_markdown, in_latex = both(Table("Table S2", ("Codes of ", Quoted("Form")), columns, rows))
    assert in_markdown == (
        '**Table S2.** Codes of "Form"\n'
        "\n"
        "| Code | Weight, λ |\n"
        "| :--- | ---: |\n"
        '| "Lying" (`lying`)† | -0.04 [0.10, 0.20] |\n'
        '| "None" |  |\n'
    )
    assert in_latex == (
        "{\\small\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{longtable}{p{\\dimexpr 0.60\\linewidth-2\\tabcolsep\\relax}"
        "p{\\dimexpr 0.40\\linewidth-2\\tabcolsep\\relax}}\n"
        "\\multicolumn{2}{p{\\dimexpr \\linewidth-2\\tabcolsep\\relax}}"
        "{\\raggedright{}\\textbf{Table~S2.} Codes of ``Form''} \\tabularnewline\n"
        "\\toprule\n"
        "\\raggedright{}Code & \\raggedleft{}Weight, $\\lambda$ \\tabularnewline\n"
        "\\midrule\n"
        "\\endhead\n"
        "\\raggedright{}``Lying'' (\\texttt{lying})$\\dagger$ & "
        "\\raggedleft{}$-$0.04 [0.10,~0.20] \\tabularnewline\n"
        "\\raggedright{}``None'' &  \\tabularnewline\n"
        "\\bottomrule\n"
        "\\end{longtable}\n"
        "\\addtocounter{table}{-1}}\n"
    )


def test_every_row_needs_a_cell_for_every_column() -> None:
    uneven = Table("Table S1", ("Title",), (Column(("One",), 1.0),), ((("a",), ("b",)),))
    with pytest.raises(ValueError):
        latex([uneven])


def test_long_words_of_code_may_break_and_short_ones_may_not() -> None:
    digest = "sha256:" + "0123456789abcdef" * 4
    for block, whole in ((Paragraph((Code(digest),)), False), (table(((Code(digest),),)), False)):
        text = latex([block])
        assert (digest in text) is whole
        assert r"sha256:\allowbreak{}01234567\allowbreak{}89abcdef\allowbreak{}" in text
        assert digest in "".join(words_of_latex(text))
    # A name of ordinary length stays whole in a sentence. A table's column can be narrower.
    assert latex([Paragraph((Code("pejorative_for_speech"),))]) == (
        "\\texttt{pejorative\\_for\\_speech}\n"
    )
    narrow = latex([table(((Code("pejorative_for_speech"),),))])
    assert r"\texttt{pejorative\_\allowbreak{}for\_\allowbreak{}speech}" in narrow
    # In a sentence, 24 letters stay together, as a word and as a part of one.
    word = "abcdefghijklmnopqrstuvwx"
    assert word in latex([Paragraph((Code(word),))])
    assert word + "y" not in latex([Paragraph((Code(word + "y"),))])
    assert rf"y-\allowbreak{{}}{word}" in latex([Paragraph((Code(f"y-{word}"),))])


def test_a_short_hash_may_break_after_its_name_and_after_every_four_digits() -> None:
    assert paragraph("The prompt (", Hash("sha256:0a56109f1da2"), ").") == (
        "The prompt (sha256:0a56109f1da2).",
        "The prompt (sha256:\\allowbreak{}0a56\\allowbreak{}109f\\allowbreak{}1da2).",
    )


def test_a_long_word_from_outside_may_break_after_its_signs_only() -> None:
    host = "inference.example-university.example.org"
    for piece in (Given(host), Quoted(host)):
        assert (
            r"inference.\allowbreak{}example-\allowbreak{}university.\allowbreak{}example."
            r"\allowbreak{}org"
        ) in paragraph("It went to ", piece)[1]
    whole = [
        "api.example.org",  # not too long for a sentence
        "Donaudampfschifffahrtsgesellschaft",  # LaTeX can hyphenate it, with a hyphen
        "aujourd'hui" * 3,
        "\u0645\u0650\u0635\u0652\u0631" * 9,  # Arabic with its vowel signs
        "\u0939\u093f\u0928\u094d\u0926\u0940" * 9,  # Hindi with its vowel signs
    ]
    for word in whole:
        assert paragraph("It went to ", Given(word))[1] == f"It went to {word}"


def test_a_word_from_outside_may_break_when_its_column_is_narrower() -> None:
    names = ("anna", "coder_two", "<b>h</b>", "annotator")
    columns = tuple(Column((Given(name), " (%)"), 0.11, right=True) for name in names)
    wide = Column((Given("https://api.example.org/v1/chat/completions"),), 0.56)
    _, in_latex = both(Table("Table S1", ("Title",), (wide, *columns), ()))
    cells = in_latex.splitlines()[4].removesuffix(r" \tabularnewline").split(" & ")
    assert cells == [
        r"\raggedright{}https://\allowbreak{}api.\allowbreak{}example.\allowbreak{}org/"
        r"\allowbreak{}v1/\allowbreak{}chat/\allowbreak{}completions",
        r"\raggedleft{}anna (\%)",
        r"\raggedleft{}coder\_\allowbreak{}two (\%)",
        r"\raggedleft{}\textless{}\allowbreak{}b\textgreater{}\allowbreak{}h\textless{}/"
        r"\allowbreak{}b\textgreater{} (\%)",
        r"\raggedleft{}anno\-ta\-tor (\%)",
    ]


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        ((Given("annotator1"), " (%)"), r"anno\-ta\-tor1 (\%)"),
        ((Given("annotator-1"),), r"anno\-ta\-tor-\allowbreak{}1"),
        ((Given("ben.christopher"),), r"ben.\allowbreak{}chris\-to\-pher"),
        ((Given("Anna MOHAMMED"),), r"Anna MO\-HAM\-MED"),
        # Where a syllable is too wide, or none is found, a break comes in the middle.
        ((Given("Schwartz"),), r"Schw\-artz"),
        ((Given("A2SUAM1J3GNN3B"),), r"A2S\-UAM1\-J3G\-NN3B"),
        (
            (Given("\u041a\u043e\u043d\u0441\u0442\u0430\u043d\u0442\u0438\u043d"),),
            "\u041a\u043e\u043d\u0441\u0442\\-\u0430\u043d\u0442\u0438\u043d",  # Konstantin
        ),
        # The quotation marks take room as well.
        ((Quoted("Misinformation"),), r"``Mi\-sin\-for\-ma\-tion''"),
        ((Quoted("noble"),), r"``no\-ble''"),
        ((Quoted("noble act"),), "``noble act''"),
        # What fits stays whole, and so do letters that join, signs, and the package's own words.
        ((Given("noble"),), "noble"),
        ((Given("\u0645\u062d\u0645\u062f" * 3),), "\u0645\u062d\u0645\u062f" * 3),
        ((Given("!" * 9),), "!" * 9),
        (("Without a model code",), "Without a model code"),
        ((Quoted(""),), "``''"),
    ],
)
def test_a_word_from_outside_that_is_wider_than_its_column_may_be_hyphenated(
    cell: Line, expected: str
) -> None:
    columns = (Column(("Name",), 0.11), Column(("Rest",), 0.89))
    _, in_latex = both(Table("Table S1", ("Title",), columns, ((cell, ("x",)),)))
    row = in_latex.splitlines()[7]
    assert row == rf"\raggedright{{}}{expected} & \raggedright{{}}x \tabularnewline"


@pytest.mark.parametrize(
    ("name", "points"),
    [
        *(("ben", 14), ("annotator1", 44), ("Christopher", 48), ("Alexandra", 42)),
        *(("MOHAMMED", 60), ("Wilhelmina", 47), ("Krippendorff", 52)),
    ],
)
def test_the_estimate_of_a_names_width_is_close(name: str, points: int) -> None:
    """The names' widths in Latin Modern at 9 points, the size of the tables, in a line of 345."""
    room = 3.45 * hundredths_for((Given(name),)) - 8
    assert points <= room <= points + 9


def test_a_column_needs_room_for_the_longest_part_that_cannot_break() -> None:
    longest = hundredths_for((Given("christopher"),))
    for name in ("anna christopher", "anna_christopher", "ben-christopher"):
        assert hundredths_for((Given(name), " (%)")) == longest
    assert hundredths_for(()) < hundredths_for(("the model",)) < longest


def test_a_long_passage_of_code_has_spaces_that_can_stretch() -> None:
    """A line of the typewriter font alone has no space that LaTeX can widen."""
    fields = '{"chat_template_kwargs": {"enable_thinking": false}}'
    in_markdown, in_latex = paragraph("with ", Code(fields), ".")
    assert in_markdown == f"with `{fields}`."
    assert in_latex.count(r"\texttt{") == 3 and r":} \texttt{\{" in in_latex
    assert paragraph("with ", Code('{"type": "adaptive"}'))[1].count(r"\texttt{") == 1
    # The lines of a cell need not fill its width.
    assert both(table(((Code(fields),),)))[1].count(r"\texttt{") == 1


def test_the_lines_of_a_list_end_where_their_words_do() -> None:
    in_markdown, in_latex = both(Bullets((("One.",), ("Two.",))))
    assert in_markdown == "- One.\n- Two.\n"
    assert in_latex == ("\\begin{itemize}\\raggedright\n\\item One.\n\\item Two.\n\\end{itemize}\n")


def test_a_listing_keeps_its_lines_and_spaces() -> None:
    text = "Rules:\n\n  - two  spaces\n\ttab\r\n```\nlast  "
    in_markdown, in_latex = both(Listing(text))
    assert in_markdown == "````text\nRules:\n\n  - two  spaces\n    tab\n```\nlast\n````\n"
    assert in_latex == (
        "{\\ttfamily\\small\\raggedright\\frenchspacing\n"
        "Rules:\\par\n"
        "\\mbox{}\\par\n"
        "~~- two~ spaces\\par\n"
        "~~~~tab\\par\n"
        "\\textasciigrave{}\\textasciigrave{}\\textasciigrave{}\\par\n"
        "last\\par\n"
        "}\n"
    )


def test_an_apostrophe_is_straight_in_code_and_a_quotation_mark_in_a_sentence() -> None:
    words = "the writer's 'own' view''"
    typed = "the writer's 'own' view''".replace("'", r"\textquotesingle{}")
    for block in (Paragraph((Code(words),)), Listing(words), table(((Code(words),),))):
        assert typed in both(block)[1].replace(r"} \texttt{", " ")
    assert paragraph("In ", Given(words))[1] == "In the writer's 'own' view'{}'"


def test_headings_titles_and_links() -> None:
    in_markdown, in_latex = both(
        Heading(("Supplement",), 1),
        Heading(("Settings",)),
        Heading(("Form",), 3),
        Paragraph(("In ", Title("Science, 382"), "(6671). ", Link("https://doi.org/10.1/a"))),
    )
    assert in_markdown == (
        "# Supplement\n\n## Settings\n\n### Form\n\n"
        "In *Science, 382*(6671). https://doi.org/10.1/a\n"
    )
    assert in_latex == (
        "\\section*{Supplement}\n\n\\subsection*{Settings}\n\n\\subsubsection*{Form}\n\n"
        "In \\emph{Science, 382}(6671). \\texttt{https://doi.org/10.1/a}\n"
    )


def test_comments_come_first_in_latex() -> None:
    assert latex([Paragraph(("Text.",))], ["One.", "Two."]) == "% One.\n% Two.\nText.\n"


def test_lines_are_put_together_from_pieces_and_lines() -> None:
    first = line("The code ", Code("a"), "", ("in ", Quoted("Form")), ".")
    assert first == ("The code ", Code("a"), "in ", Quoted("Form"), ".")
    assert joined([first, ("Next.",)]) == (*first, " ", "Next.")
    assert joined([]) == ()


def test_pieces_of_different_kinds_are_not_equal() -> None:
    assert len({Given("a"), Quoted("a"), Code("a"), Hash("a"), Title("a"), Link("a")}) == 6


# The readers themselves ------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["a_b", "a <b>", "a | b", "$x$", "# a # b", "a ^ b", "@a"])
def test_the_markdown_reader_refuses_a_sign_that_is_not_escaped(text: str) -> None:
    with pytest.raises(AssertionError):
        words_of_markdown(text)


@pytest.mark.parametrize(
    "text",
    [
        "50% off",
        "a_b",
        "a--b",
        "{a",
        "a}",
        r"\input{x}",
        r"\begin{itemize}",
        r'a "b"',
        "\\begin{itemize}\n\\item [a]\n\\end{itemize}",
        r"{\raggedleft 2,000}",
    ],
)
def test_the_latex_reader_refuses_what_would_not_compile_or_would_be_lost(text: str) -> None:
    with pytest.raises(AssertionError):
        words_of_latex(text)


def test_the_latex_reader_counts_the_cells_of_each_row() -> None:
    text = latex([table((("a",), ("b",)))])
    assert words_of_latex(text)[-2:] == ["a", "b"]
    with pytest.raises(AssertionError):
        words_of_latex(text.replace(r"\raggedright{}a & ", ""))
    assert re.search(r"\| a \| b \|", markdown([table((("a",), ("b",)))]))
    assert markdown_cells(r"| a\|b | c |") == [r" a\|b ", " c "]
