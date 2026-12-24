"""One document, two formats: the pieces a methods text is made of, and the two small writers that
turn them into Markdown and LaTeX.

A sentence is built once, as a tuple of pieces. The package's own words are plain ``str``. What
comes from a user, a codebook or a server has a type that says what it is (:class:`Given`,
:class:`Quoted`, :class:`Code`), so each writer escapes it in its own way, and both formats say the
same words.

LaTeX sets lines of a fixed width, and breaks no word that it cannot hyphenate. So its writer adds
the places where a long word may break: a hash, an address, a name or a passage of code. A table's
column can be narrower than one word, so there it also adds the places for hyphens.

A few signs in the package's own words are set differently by each writer: :data:`TIE`,
:data:`MINUS`, :data:`LAMBDA` and :data:`DAGGER`.
"""

import math
import re
import string
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

#: A space at which no line may break, as in "[0.90, 0.98]".
TIE = "\u00a0"
#: The minus sign of a number below zero.
MINUS = "\u2212"
LAMBDA = "\u03bb"
DAGGER = "\u2020"


@dataclass(frozen=True)
class Given:
    """A text that comes from outside the package, such as a coder's name or a note."""

    text: str


@dataclass(frozen=True)
class Quoted:
    """A text from outside, in quotation marks, such as a label."""

    text: str


@dataclass(frozen=True)
class Code:
    """A name or a value to set as code, such as a category's code, a hash or a setting."""

    text: str


@dataclass(frozen=True)
class Hash:
    """The start of a hash after the hash's name, such as "sha256:0a56109f1da2"."""

    text: str


@dataclass(frozen=True)
class Title:
    """The title of a publication, in italics. The package's own words only."""

    text: str


@dataclass(frozen=True)
class Link:
    """The web address of a publication. The package's own words only."""

    text: str


#: One piece of a sentence. Plain text is the package's own words.
Piece = str | Given | Quoted | Code | Hash | Title | Link
#: A sentence, a paragraph, a heading or a table's cell.
Line = tuple[Piece, ...]


@dataclass(frozen=True)
class Heading:
    """A heading. Level 1 is the document's own, and 2 and 3 are its parts."""

    line: Line
    level: int = 2


@dataclass(frozen=True)
class Paragraph:
    line: Line


@dataclass(frozen=True)
class Bullets:
    items: tuple[Line, ...]


@dataclass(frozen=True)
class Column:
    """A table's column: its heading, its share of the line's width, and its side."""

    heading: Line
    share: float
    right: bool = False


@dataclass(frozen=True)
class Table:
    """A table with its number, such as "Table S2", and its title above it."""

    number: str
    title: Line
    columns: tuple[Column, ...]
    rows: tuple[tuple[Line, ...], ...]


@dataclass(frozen=True)
class Listing:
    """A text of several lines, printed as code, line by line."""

    text: str


Block = Heading | Paragraph | Bullets | Table | Listing


def line(*parts: Piece | Line) -> Line:
    """The parts as one line. A part can be a line itself."""
    pieces: list[Piece] = []
    for part in parts:
        pieces += part if isinstance(part, tuple) else (part,)
    return tuple(piece for piece in pieces if piece != "")


def joined(lines: Iterable[Line], between: str = " ") -> Line:
    """The lines as one line, with ``between`` between them: sentences make a paragraph."""
    pieces: list[Piece] = []
    for number, part in enumerate(lines):
        if number:
            pieces.append(between)
        pieces += part
    return tuple(pieces)


#: Spaces, line breaks and control characters. Other spaces, such as the one of no width or the
#: wide one of Chinese text, are part of the text.
_BLANK = re.compile(r"[\x00-\x20\x7f-\x9f\u2028\u2029]+")


def one_line(text: str) -> str:
    """The text on one line: a line break, or a run of spaces, becomes one space."""
    return _BLANK.sub(" ", text).strip(" ")


def _listed(text: str) -> list[str]:
    """The lines of a listing. Its spaces are kept, and a tab counts as four."""
    lines = re.split(r"\r\n|[\n\r\x0b\x0c\x85\u2028\u2029]", text.expandtabs(4))
    return [re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", each).rstrip(" ") for each in lines]


# Markdown --------------------------------------------------------------------------------------

#: What CommonMark and GitHub read as markup ("$...$" is math on GitHub), and "^" and "@", which
#: other readers of Markdown, such as pandoc, use for superscripts and citations.
_MARKDOWN = re.compile(r"[\\`*_\[\]<>&~|$#^@]")
#: A web address. GitHub makes it a link by itself, and would show a backslash inside it, so it is
#: written between angle brackets, where nothing is escaped.
_ADDRESS = re.compile(r"""https?://[^\s<>|`\\"]*[^\s<>|`\\".,;:!?')\]}*_~]""")
#: The start of a list, or a line of hyphens, at the start of a paragraph.
_LIST_START = re.compile(r"\A(\d{0,9})([-+.)])(?=[\s-]|\Z)")


def _escaped_markdown(text: str) -> str:
    text = one_line(text)
    parts = []
    end = 0
    for address in _ADDRESS.finditer(text):
        parts += [_MARKDOWN.sub(r"\\\g<0>", text[end : address.start()]), f"<{address[0]}>"]
        end = address.end()
    parts.append(_MARKDOWN.sub(r"\\\g<0>", text[end:]))
    return "".join(parts)


def _markdown_code(text: str, in_table: bool) -> str:
    text = one_line(text)
    if in_table and "|" in text:
        # Readers of Markdown differ on a "|" in code in a table, so it is written as text there.
        return _escaped_markdown(text)
    fence = _fence(text, 1)
    space = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{space}{text}{space}{fence}"


def _fence(text: str, shortest: int) -> str:
    """Backticks that the text cannot close: more than any run of them in it."""
    longest = max((len(run) for run in re.findall("`+", text)), default=0)
    return "`" * max(shortest, longest + 1)


def _markdown_line(pieces: Line, *, in_table: bool = False) -> str:
    parts = []
    for piece in pieces:
        if isinstance(piece, str):
            parts.append(piece.replace(TIE, " ").replace(MINUS, "-"))
        elif isinstance(piece, Given | Hash):
            parts.append(_escaped_markdown(piece.text))
        elif isinstance(piece, Quoted):
            parts.append(f'"{_escaped_markdown(piece.text)}"')
        elif isinstance(piece, Code):
            parts.append(_markdown_code(piece.text, in_table))
        elif isinstance(piece, Title):
            parts.append(f"*{piece.text}*")
        else:
            parts.append(piece.text)
    return "".join(parts)


def _markdown_start(text: str) -> str:
    """A paragraph or an item of a list, whose first characters could start a list."""
    return _LIST_START.sub(r"\1\\\2", text)


def _markdown_table(table: Table) -> str:
    def row(cells: Iterable[Line]) -> str:
        return f"| {' | '.join(_markdown_line(cell, in_table=True) for cell in cells)} |"

    sides = " | ".join("---:" if column.right else ":---" for column in table.columns)
    lines = [
        f"**{table.number}.** {_markdown_line(table.title)}",
        "",
        row(column.heading for column in table.columns),
        f"| {sides} |",
        *(row(cells) for cells in table.rows),
    ]
    return "\n".join(lines)


def _markdown_block(block: Block) -> str:
    if isinstance(block, Heading):
        return f"{'#' * block.level} {_markdown_line(block.line)}"
    if isinstance(block, Paragraph):
        return _markdown_start(_markdown_line(block.line))
    if isinstance(block, Bullets):
        return "\n".join(f"- {_markdown_start(_markdown_line(item))}" for item in block.items)
    if isinstance(block, Table):
        return _markdown_table(block)
    lines = "\n".join(_listed(block.text))
    fence = _fence(lines, 3)
    return f"{fence}text\n{lines}\n{fence}"


def markdown(blocks: Iterable[Block]) -> str:
    """The document in Markdown, as CommonMark and GitHub read it."""
    return "\n\n".join(_markdown_block(block) for block in blocks) + "\n"


# LaTeX -----------------------------------------------------------------------------------------

_LATEX = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "&": r"\&",
        "#": r"\#",
        "%": r"\%",
        "_": r"\_",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
        "<": r"\textless{}",
        ">": r"\textgreater{}",
        "|": r"\textbar{}",
        "`": r"\textasciigrave{}",
        '"': r"\symbol{34}",
    }
)
#: In code, an apostrophe is straight, as it was typed. LaTeX would print a closing quotation mark,
#: also in its typewriter font.
_LATEX_CODE = _LATEX | {ord("'"): r"\textquotesingle{}"}
_LATEX_SIGNS = str.maketrans({TIE: "~", MINUS: "$-$", LAMBDA: r"$\lambda$", DAGGER: r"$\dagger$"})
#: Between two characters that LaTeX would join: "--" is a dash, and "''" and ",," are quotation
#: marks.
_JOINED = re.compile(r"(?<=([-',]))(?=\1)")
#: A place where a word may break without a hyphen.
_BREAK = r"\allowbreak{}"
#: A word longer than this may break across lines in a paragraph, and a word of code in a table's
#: cell. Any other word in a cell may break when it is too long for the column.
_LONG_IN_TEXT = 24
_LONG_IN_TABLE = 12
#: Where a long word of code has no sign to break after, it may break after this many characters.
_PART = 8
_SIGN = f"[{re.escape(string.punctuation)}]"
#: The parts of a long word. Each ends with its signs, and the word may break after them. An
#: apostrophe inside a word is no such sign, and neither is anything beyond ASCII, such as the
#: vowel signs of Arabic or Hindi, which belong to the letter before them.
_PARTS = re.compile(rf"(?:(?!{_SIGN}).|(?<=\w)'(?=\w))+{_SIGN}*|{_SIGN}+")
#: The end of a syllable, more or less: a vowel and the consonants after it, before a consonant, a
#: vowel and one more letter. "ch", "ph", "sh" and "th" stay together.
_SYLLABLE = re.compile(
    r"(?i)(?<=[^\W\d_])([aeiouy][^\W\d_aeiouy]*?)(?=(?:[cpst]h|[^\W\d_aeiouy])[aeiouy][^\W\d_])"
)


def _escaped_latex(text: str, *, code: bool = False) -> str:
    return _JOINED.sub("{}", one_line(text).translate(_LATEX_CODE if code else _LATEX))


def _latex_words(text: str, room: float | None) -> str:
    """A text from outside, in a paragraph or, with the ``room`` on a line, in a cell."""
    return " ".join(_latex_word(word, room) for word in one_line(text).split(" "))


def _latex_word(word: str, room: float | None) -> str:
    """One word. A long one may break after its signs, and, in a cell, LaTeX may also hyphenate a
    part that is wider than the column. In a paragraph, LaTeX knows how to hyphenate."""
    if _width(word) <= (_LONG_IN_TEXT if room is None else room):
        return _escaped_latex(word)
    parts = _PARTS.findall(word)
    if room is None:
        return _BREAK.join(map(_escaped_latex, parts))
    return _BREAK.join(_hyphenated(part, room) for part in parts)


def _hyphenated(part: str, room: float) -> str:
    """A part of a word with the places where it may be hyphenated, if it is wider than its column:
    after its syllables, and in the middle of what is still too wide.

    LaTeX hyphenates no word at the start of a cell. Its rules for English also find few places in
    a name: "MO-HAMMED" and "Venkatara-man" would still be wider than a narrow column.
    """

    def halves(text: str) -> list[str]:
        if _width(text) <= room or len(text) < 4:
            return [text]
        middle = len(text) // 2
        return [*halves(text[:middle]), *halves(text[middle:])]

    # Only in an alphabet with capital letters: a hyphen would part the joined letters of Arabic.
    hyphens = all(each.isascii() or each.lower() != each.upper() for each in part)
    if _width(part) <= room or not hyphens or part[0] in string.punctuation:
        return _escaped_latex(part)
    syllables = _SYLLABLE.sub("\\1\0", part).split("\0")
    return r"\-".join(_escaped_latex(each) for syllable in syllables for each in halves(syllable))


def _latex_word_of_code(word: str, longest: float) -> str:
    """One word of code. A long one may break after its signs, and also inside a part that is long
    itself, since LaTeX hyphenates no code."""
    if len(word) <= longest:
        return _escaped_latex(word, code=True)
    parts: list[str] = []
    for part in _PARTS.findall(word):
        if len(part) <= longest:
            parts.append(part)
        else:
            parts += [part[at : at + _PART] for at in range(0, len(part), _PART)]
    return _BREAK.join(_escaped_latex(part, code=True) for part in parts)


def _latex_code(text: str, room: float | None) -> str:
    """A name or a value as code, in a paragraph or, with the ``room`` on a line, in a cell."""
    longest = _LONG_IN_TEXT if room is None else min(_LONG_IN_TABLE, room)
    words = [_latex_word_of_code(word, longest) for word in one_line(text).split(" ")]
    if room is None and len(text) > longest:
        # The spaces of the typewriter font have a fixed width, so a line of code alone could not
        # fill the width of a paragraph. The spaces between passages of code can stretch.
        return " ".join(rf"\texttt{{{word}}}" for word in words)
    return rf"\texttt{{{' '.join(words)}}}"


def _latex_hash(text: str) -> str:
    """A hash, which may break after its name and after every four digits."""
    name, colon, digits = text.rpartition(":")
    parts = [f"{name}{colon}", *(digits[at : at + 4] for at in range(0, len(digits), 4))]
    return _BREAK.join(_escaped_latex(part) for part in parts if part)


def _width(word: str) -> float:
    """About how wide a word is, counted in letters such as "a" and "n". A letter such as "i" or
    "t" counts for less, and a capital letter, an "m" or a "w" for more."""
    narrow = sum(each in "fijlrst" for each in word)
    wide = sum(each in "mw" or each.isupper() for each in word)
    return len(word) - 0.3 * narrow + 0.5 * wide


def _room(share: float) -> float:
    """About how many letters fit on a line of a table's column, in an article with one column of
    text set in 10 points."""
    return 73 * share - 2


def hundredths_for(pieces: Line) -> int:
    """How many hundredths of the line a column needs so that these words fit in it, the longest
    of them broken after its signs."""
    texts = [piece if isinstance(piece, str) else piece.text for piece in pieces]
    words = [word for text in texts for word in one_line(text).split(" ")]
    longest = max((_width(part) for word in words for part in _PARTS.findall(word)), default=0)
    return math.ceil(100 * (longest + 2) / 73)


def _latex_line(pieces: Line, *, room: float | None = None) -> str:
    """The pieces of a paragraph or, with the ``room`` on a line of its column, of a cell."""
    parts = []
    for piece in pieces:
        if isinstance(piece, str):
            text = _JOINED.sub("{}", piece.translate(_LATEX))
            parts.append(text.translate(_LATEX_SIGNS))
        elif isinstance(piece, Given):
            parts.append(_latex_words(piece.text, room))
        elif isinstance(piece, Quoted):
            # The quotation marks take room too: both beside a word that is alone, else one.
            marks = 1 if " " in one_line(piece.text) else 2
            text = _latex_words(piece.text, None if room is None else room - marks)
            # An apostrophe at the end would join the closing marks.
            text += "{}" if text.endswith("'") else ""
            parts.append(f"``{text}''")
        elif isinstance(piece, Title):
            parts.append(rf"\emph{{{_escaped_latex(piece.text)}}}")
        elif isinstance(piece, Hash):
            parts.append(_latex_hash(piece.text))
        else:
            parts.append(_latex_code(piece.text, room))
    return "".join(parts)


def _guarded(text: str) -> str:
    """Text after an ``\\item`` or a line of a listing, whose first "[" or "*" could be read as
    part of the command before it."""
    return f"{{}}{text}" if text.startswith(("[", "*")) else text


def _latex_table(table: Table) -> str:
    def cell(content: Line, column: Column) -> str:
        # The "{}" keeps the end of the row before from taking a first "[" or "*". It also keeps
        # the number for those who convert the file: pandoc drops one right after the command.
        side = r"\raggedleft{}" if column.right else r"\raggedright{}"
        text = _latex_line(content, room=_room(column.share))
        return f"{side}{text}" if text else ""

    def row(cells: Iterable[Line]) -> str:
        placed = zip(cells, table.columns, strict=True)
        return " & ".join(cell(content, column) for content, column in placed) + end

    end = r" \tabularnewline"
    widths = "".join(
        rf"p{{\dimexpr {column.share:.2f}\linewidth-2\tabcolsep\relax}}" for column in table.columns
    )
    number = table.number.replace(" ", "~")
    title = rf"\raggedright{{}}\textbf{{{number}.}} {_latex_line(table.title)}"
    lines = [
        r"{\small\setlength{\tabcolsep}{4pt}",
        rf"\begin{{longtable}}{{{widths}}}",
        rf"\multicolumn{{{len(table.columns)}}}"
        rf"{{p{{\dimexpr \linewidth-2\tabcolsep\relax}}}}{{{title}}}{end}",
        r"\toprule",
        row(column.heading for column in table.columns),
        r"\midrule",
        r"\endhead",
        *(row(cells) for cells in table.rows),
        r"\bottomrule",
        r"\end{longtable}",
        r"\addtocounter{table}{-1}}",
    ]
    return "\n".join(lines)


def _latex_listing(text: str) -> str:
    # Without \frenchspacing, the space after a "." or a ":" is wider than the others.
    lines = [r"{\ttfamily\small\raggedright\frenchspacing"]
    for each in _listed(text):
        words = each.lstrip(" ")
        indent = "~" * (len(each) - len(words))
        shown = " ".join(_latex_word_of_code(word, _LONG_IN_TEXT) for word in words.split(" "))
        # Of several spaces in a row, LaTeX would keep one.
        shown = re.sub(r" (?= )", "~", shown)
        lines.append((_guarded(indent + shown) or r"\mbox{}") + r"\par")
    return "\n".join([*lines, "}"])


def _latex_block(block: Block) -> str:
    if isinstance(block, Heading):
        command = {1: "section", 2: "subsection", 3: "subsubsection"}[block.level]
        return rf"\{command}*{{{_latex_line(block.line)}}}"
    if isinstance(block, Paragraph):
        return _latex_line(block.line)
    if isinstance(block, Bullets):
        # Each line ends where its words do. A long address, or a name in code, would otherwise
        # leave wide gaps in the line before it, or run into the margin.
        items = [rf"\item {_guarded(_latex_line(item))}" for item in block.items]
        return "\n".join([r"\begin{itemize}\raggedright", *items, r"\end{itemize}"])
    if isinstance(block, Table):
        return _latex_table(block)
    return _latex_listing(block.text)


def latex(blocks: Iterable[Block], comments: Sequence[str] = ()) -> str:
    """The document in LaTeX, with ``comments`` on its first lines.

    Paragraphs, headings, lists and listings need no package. A table needs ``longtable`` and
    ``booktabs``.
    """
    top = "".join(f"% {comment}\n" for comment in comments)
    return top + "\n\n".join(_latex_block(block) for block in blocks) + "\n"
