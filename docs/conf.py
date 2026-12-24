"""How Sphinx builds the documentation site from this folder. CONTRIBUTING.md has the command.

The pages are Markdown files that also read well on GitHub, so what only the site needs is done
here. Nothing here makes a page load something from another host: no font, script or counter.
"""

from importlib.metadata import version as version_of

project = "reliacode"
author = "Obada Kraishan"
copyright = "2026, Obada Kraishan"
release = version = version_of("reliacode")
language = "en"

extensions = ["myst_parser", "sphinx_copybutton"]
exclude_patterns = ["_build"]
#: Print quotation marks as they are typed.
smartquotes = False

# Markdown: links to headings, formulas between dollar signs, and links for bare addresses.
# A dollar sign beside a digit or a space is a price.
myst_enable_extensions = ["dollarmath", "linkify"]
myst_heading_anchors = 4
myst_dmath_allow_digits = False
myst_dmath_allow_space = False
myst_linkify_fuzzy_links = False

html_theme = "furo"
html_title = "reliacode"
html_baseurl = "https://obadakraishan.github.io/reliacode/"
html_theme_options = {"top_of_page_buttons": []}
html_copy_source = False
#: A copy button for code, and none for what it prints.
copybutton_selector = "div:not(.highlight-text) > div.highlight pre"


def setup(app):
    from pygments.lexers.special import TextLexer

    app.add_lexer("csv", TextLexer)
