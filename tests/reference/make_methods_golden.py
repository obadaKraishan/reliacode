"""Write the golden files of the methods text, ``tests/fixtures/methods/``, from the invented
study in ``tests/methods_case.py``.

``tests/test_methods_golden.py`` compares them with what ``methods_text()`` writes. After a change
that is meant to change the wording, write them again and read the difference before you commit it:

    uv run python tests/reference/make_methods_golden.py
    git diff tests/fixtures/methods
"""

import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent.parent
OUTPUT = TESTS / "fixtures" / "methods"

if __name__ == "__main__":
    sys.path.insert(0, str(TESTS))
    from methods_case import golden

    OUTPUT.mkdir(exist_ok=True)
    made = golden()
    made.save(OUTPUT / "methods.md", OUTPUT / "supplement.md")
    made.save(OUTPUT / "methods.tex", OUTPUT / "supplement.tex")
    print(f"Wrote the four files in {OUTPUT.relative_to(TESTS.parent)}.")
