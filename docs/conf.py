"""How Sphinx builds the documentation site from this folder. CONTRIBUTING.md has the command.

The pages are Markdown files that also read well on GitHub, so what only the site needs is done
here. Nothing here makes a page load something from another host: no font, script or counter.
"""

import posixpath
import re
from importlib.metadata import version as version_of

GITHUB = "https://github.com/obadaKraishan/reliacode"

project = "reliacode"
author = "Obada Kraishan"
copyright = "2026, Obada Kraishan"
release = version = version_of("reliacode")
language = "en"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
]
exclude_patterns = ["_build"]
#: Print two hyphens as a dash, and quotation marks as they are typed.
smartquotes_action = "D"

# Markdown: links to headings, formulas between dollar signs, and links for bare addresses.
# A dollar sign beside a digit or a space is a price.
myst_enable_extensions = ["dollarmath", "linkify"]
myst_heading_anchors = 4
myst_dmath_allow_digits = False
myst_dmath_allow_space = False
myst_linkify_fuzzy_links = False

# The reference is written from the docstrings. A type comes from the code and stands beside the
# parameter's or the field's description, not in the signature.
autodoc_default_options = {"members": True, "exclude-members": "model_config"}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"
napoleon_numpy_docstring = False
napoleon_use_ivar = True
python_use_unqualified_type_names = True
python_maximum_signature_line_length = 75
toc_object_entries_show_parents = "hide"
#: The types of these packages stand on the pages by their short names, such as datetime, without a
#: link. Any other name that leads nowhere stops the build.
OTHER_PACKAGES = re.compile(r"(collections|datetime|httpx|os|pathlib|pydantic)\..+")

html_theme = "furo"
html_title = "reliacode"
html_baseurl = "https://obadakraishan.github.io/reliacode/"
html_theme_options = {"top_of_page_buttons": []}
html_static_path = ["_static"]
html_css_files = ["site.css"]
html_copy_source = False
html_use_index = False
#: Sphinx's own way loads a script from another host (see _formula below).
html_math_renderer = "mathml"
#: A copy button for code, and none for what it prints.
copybutton_selector = "div:not(.highlight-text) > div.highlight pre"
#: Copy the lines after Python's prompts, without the prompts and without the output.
copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True


def links_to_github(page: str, text: str) -> str:
    """The text of a page, with each link that leaves this folder leading to GitHub.

    A link such as ``../examples/codebooks/`` works for readers on GitHub, but the site holds no
    such file.
    """

    def address(link: re.Match[str]) -> str:
        path = posixpath.normpath(posixpath.join("docs", posixpath.dirname(page), link[1]))
        if path.startswith("docs/"):
            return link[0]
        return f"]({GITHUB}/{'tree' if link[1].endswith('/') else 'blob'}/main/{path})"

    return re.sub(r"\]\((\.\./[^)]+)\)", address, text)


def _read(app, page, source):
    source[0] = links_to_github(page, source[0])


def _signature(app, what, name, thing, options, signature, returns):
    """Leave out the signature of a record or an error, because the list below it has the same
    names. In other signatures, write a default that is a function by its name."""
    if what in ("class", "exception") and "Args:" not in thing.__doc__:
        return "", ""
    return signature and (re.sub(r"<(?:built-in )?function (\w+)[^>]*>", r"\1", signature), returns)


def _type_of_another_package(app, env, node, short_name):
    return short_name if OTHER_PACKAGES.match(node["reftarget"]) else None


def _formula(translator, node):
    """Write a formula into the page as MathML, which a browser shows without a script."""
    from docutils import nodes
    from docutils.utils.math.latex2mathml import tex2mathml

    block = isinstance(node, nodes.math_block)
    # Without an empty superscript, the h of "\\bar y_h" would stand below the y.
    formula = tex2mathml(re.sub(r"(\\bar \w)_", r"\1^{}_", node.astext()), as_block=block)
    translator.body.append(f'<div class="math">{formula}</div>' if block else formula)
    raise nodes.SkipNode


def setup(app):
    from pygments.lexers.special import TextLexer
    from sphinx.domains.python import PyObject

    app.add_lexer("csv", TextLexer)
    app.add_html_math_renderer("mathml", (_formula, None), (_formula, None))
    app.connect("source-read", _read)
    app.connect("autodoc-process-signature", _signature)
    app.connect("missing-reference", _type_of_another_package)
    # Sphinx heads a record's fields with "Variables", which are something else in a codebook.
    for field in PyObject.doc_field_types:
        if field.name == "variable":
            field.label = "Fields"
