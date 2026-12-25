"""The scripts of examples/personal-attacks, and comments to try them with.

The real comments hold insults, slurs and threats. Every comment in the tests is invented and mild.
"""

from study_scripts import STUDIES, scripts

CASE = STUDIES / "personal-attacks"
SCRIPTS = scripts(CASE)
load = SCRIPTS["load"]
