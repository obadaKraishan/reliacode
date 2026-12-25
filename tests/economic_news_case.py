"""The scripts of examples/economic-news and the study's committed figures."""

import json

from study_scripts import STUDIES, scripts

CASE = STUDIES / "economic-news"
SCRIPTS = scripts(CASE)
load, ask_models, figures = SCRIPTS["load"], SCRIPTS["ask_models"], SCRIPTS["figures"]

#: The committed figures.
RECORD = json.loads((ask_models.RESULTS / "figures.json").read_text(encoding="utf-8"))["figures"]
