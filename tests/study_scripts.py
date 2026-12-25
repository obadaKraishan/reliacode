"""Imports the scripts of a case study as they import each other when they are run.

The studies give their scripts the same names, so each study's modules are kept apart here: after
the import, no name stays behind for the next study to find.
"""

import importlib
import sys
from pathlib import Path
from types import ModuleType

STUDIES = Path(__file__).parent.parent / "examples"
NAMES = ("load", "ask_models", "figures")


def scripts(study: Path) -> dict[str, ModuleType]:
    """The scripts of the study in this folder, by their names."""
    before = {name: sys.modules.pop(name) for name in NAMES if name in sys.modules}
    sys.path.insert(0, str(study))
    try:
        there = [name for name in NAMES if (study / f"{name}.py").exists()]
        return {name: importlib.import_module(name) for name in there}
    finally:
        sys.path.remove(str(study))
        for name in NAMES:
            sys.modules.pop(name, None)
        sys.modules.update(before)
