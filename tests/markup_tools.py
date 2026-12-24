"""Readers for the two formats of a methods text, written apart from the writers they check.

Each gives the words that a reader of the finished document sees, without the markup, so the
two formats can be compared word for word. Both refuse what the writers should never produce: an
unescaped sign of markup, or a LaTeX command that is not on the list."""

import re
import string
from typing import NamedTuple

#: A text with every character that means something in Markdown or LaTeX, alone and in the
#: places where it would do most.
SPECIAL = (
    "\\ ` * _ [ ] < > & ~ | $ # ^ @ { } % \" ' '' ,, -- --- !`?` *x* _y_ $z$ ~~w~~ <b>h</b> "
    "&amp; a|b \\| \\\\ [l](u) ![i](u) <!-- c --> \\input{x} ``q'' x'"
)

# Markdown --------------------------------------------------------------------------------------


def words_of_markdown(source: str) -> list[str]:
    """The words of a document in Markdown."""
    seen: list[str] = []
    fence = ""
    for text in source.splitlines():
        if fence:
            if text == fence:
                fence = ""
            else:
                seen.append(text)
        elif start := re.fullmatch("(`{3,})text", text):
            fence = start[1]
        elif text.startswith("|"):
            if not re.fullmatch(r"\|( (:---|---:) \|)+", text):
                seen += [_markdown_inline(cell) for cell in markdown_cells(text)]
        else:
            seen.append(_markdown_inline(re.sub(r"\A(#{1,3}|-) ", "", text)))
    assert not fence, "a listing has no end"
    return " ".join(seen).split()


class ShownTable(NamedTuple):
    """A table as its reader sees it."""

    title: str
    headings: list[str]
    rows: list[list[str]]


def tables_of_markdown(source: str) -> dict[str, ShownTable]:
    """The tables of a document in Markdown, by their numbers, such as "S1"."""
    tables: dict[str, ShownTable] = {}
    number = ""
    for text in re.sub(r"(?ms)^(`{3,})text$.*?^\1$", "", source).splitlines():
        if start := re.fullmatch(r"\*\*Table (S\d+)\.\*\* (.*)", text):
            number = start[1]
            tables[number] = ShownTable(_markdown_inline(start[2]), [], [])
        elif text.startswith("| ") and not text.startswith(("| :-", "| -")):
            cells = [" ".join(_markdown_inline(cell).split()) for cell in markdown_cells(text)]
            _, headings, rows = tables[number]
            if headings:
                rows.append(cells)
            else:
                headings += cells
    return tables


def markdown_cells(row: str) -> list[str]:
    """The cells of a table's row, as GitHub splits them: at each "|" with no backslash."""
    assert row.startswith("| ") and row.endswith(" |"), row
    return re.findall(r"((?:\\.|[^\\|])*)\|", row[1:])


def _markdown_inline(text: str) -> str:
    seen = []
    at = 0
    while at < len(text):
        sign = text[at]
        if sign == "\\":
            assert text[at + 1] in string.punctuation, text
            seen.append(text[at + 1])
            at += 2
        elif sign == "`":
            run = re.match("`+", text[at:])[0]
            end = re.compile(f"(?<!`){run}(?!`)").search(text, at + len(run))
            assert end, f"code with no end: {text[at:]}"
            code = text[at + len(run) : end.start()]
            if code.startswith(" ") and code.endswith(" ") and code.strip():
                code = code[1:-1]
            seen.append(code)
            at = end.end()
        elif sign == "<":
            address = re.match(r"<(https?://[^\s<>]+)>", text[at:])
            assert address, f'an unescaped "<": {text[at:]}'
            seen.append(address[1])
            at += address.end()
        elif sign == "*":
            at += 1
        else:
            assert sign not in "_~|$#^@", f'an unescaped "{sign}": {text[at:]}'
            seen.append(sign)
            at += 1
    return "".join(seen)


# LaTeX -----------------------------------------------------------------------------------------

_SIGNS = {
    "textbackslash": "\\",
    "textasciicircum": "^",
    "textasciitilde": "~",
    "textless": "<",
    "textgreater": ">",
    "textbar": "|",
    "textasciigrave": "`",
    "textquotesingle": "'",
}
#: The commands a document may use, each with how many of its arguments are not words.
_COMMANDS = {
    **{"section*": 0, "subsection*": 0, "subsubsection*": 0, "textbf": 0, "texttt": 0, "emph": 0},
    **{"small": 0, "ttfamily": 0, "raggedright": 0, "raggedleft": 0, "par": 0, "item": 0},
    **{"toprule": 0, "midrule": 0, "bottomrule": 0, "endhead": 0, "tabularnewline": 0},
    **{"mbox": 1, "setlength": 2, "addtocounter": 2, "multicolumn": 2, "allowbreak": 0},
    "frenchspacing": 0,
}
_SPACES = {"par", "item", "tabularnewline", "section*", "subsection*", "subsubsection*"}
_MATH = {r"$\lambda$": "\u03bb", r"$\dagger$": "\u2020", "$-$": "-"}


def words_of_latex(source: str) -> list[str]:
    """The words of a document in LaTeX. It also checks that braces and environments are closed,
    that every command is on the list, that every row of a table has all its cells, and that the
    columns of a table fill the line."""
    seen: list[str] = []
    open_groups = 0
    environments: list[str] = []
    columns = 0
    cells = 1
    source = re.sub(r"(?m)^%.*\n", "", source)
    at = 0
    while at < len(source):
        rest = source[at:]
        if math := next((sign for sign in _MATH if rest.startswith(sign)), None):
            seen.append(_MATH[math])
            at += len(math)
        elif rest.startswith(("``", "''")):
            seen.append('"')
            at += 2
        elif command := re.match(r"\\([a-zA-Z]+\*?) *", rest):
            name = command[1]
            at += command.end()
            if name in ("begin", "end"):
                environment, at = _argument(source, at)
                assert environment in ("itemize", "longtable"), environment
                if name == "end":
                    assert environments.pop() == environment
                    continue
                environments.append(environment)
                if environment == "longtable":
                    layout, at = _argument(source, at)
                    columns = layout.count("p{")
                    widths = [float(each) for each in re.findall(r"dimexpr (\S+)\\line", layout)]
                    assert len(widths) == columns and min(widths) >= 0.1, layout
                    assert abs(sum(widths) - 1) < 0.02, (
                        f"the columns do not fill the line: {layout}"
                    )
            elif name in _SIGNS:
                assert source[at : at + 2] == "{}", rest[:40]
                seen.append(_SIGNS[name])
            elif name == "symbol":
                number, at = _argument(source, at)
                seen.append(chr(int(number)))
            else:
                assert name in _COMMANDS, f"the command {name} is not on the list"
                arguments = []
                for _ in range(_COMMANDS[name]):
                    argument, at = _argument(source, at)
                    arguments.append(argument)
                if name in _SPACES:
                    seen.append(" ")
                if name == "multicolumn":
                    cells += int(arguments[0]) - 1
                if name == "tabularnewline":
                    assert (cells, environments[-1:]) == (columns, ["longtable"]), rest[:80]
                    cells = 1
        elif rest.startswith(r"\-"):  # a place for a hyphen
            at += 2
        elif re.match(r"\\[{}$&#%_]", rest):
            seen.append(rest[1])
            at += 2
        elif rest[0] in "{}":
            open_groups += 1 if rest[0] == "{" else -1
            assert open_groups >= 0, "a brace closes nothing"
            at += 1
        elif rest[0] == "&":
            cells += 1
            seen.append(" ")
            at += 1
        else:
            assert rest[0] not in '\\$#%_^"`<>|', f"an unescaped {rest[0]}: {rest[:40]}"
            assert not re.match(r"--|,,", rest), f"LaTeX would join {rest[:2]}: {rest[:40]}"
            seen.append(" " if rest[0] == "~" else rest[0])
            at += 1
    assert (open_groups, environments) == (0, []), "a brace or an environment is not closed"
    row_end = r"\\(tabularnewline|toprule|midrule|bottomrule|endhead|item|par)"
    taken = re.search(row_end + r"\s*(\\ragged(right|left))?\s*[\[*]", source)
    assert not taken, f"a command would take the sign after it: {taken}"
    dropped = re.search(r"\\ragged(right|left) *[-+.,\d]", source)
    assert not dropped, f"pandoc would drop the number after the command: {dropped}"
    return "".join(seen).split()


def _argument(source: str, at: int) -> tuple[str, int]:
    """The text in the braces that open at ``at``, and where they end."""
    assert source[at] == "{", source[at : at + 40]
    depth = 0
    for place in range(at, len(source)):
        if source[place] in "{}" and source[place - 1] != "\\":
            depth += 1 if source[place] == "{" else -1
            if not depth:
                return source[at + 1 : place], place + 1
    raise AssertionError(f"a brace is not closed: {source[at : at + 40]}")


def same_words(markdown: str, latex: str) -> list[str]:
    """The words of both formats, which must be the same."""
    words = words_of_markdown(markdown)
    assert words == words_of_latex(latex)
    return words
