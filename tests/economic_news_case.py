"""The scripts of examples/economic-news, imported as they import each other when they are run."""

import importlib
import json
import sys
from pathlib import Path

CASE = Path(__file__).parent.parent / "examples" / "economic-news"


def script(name: str):
    sys.path.insert(0, str(CASE))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(CASE))


load = script("load")
ask_models = script("ask_models")
figures = script("figures")

#: The committed figures.
RECORD = json.loads((ask_models.RESULTS / "figures.json").read_text(encoding="utf-8"))["figures"]
