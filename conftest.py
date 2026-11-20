"""Dev-checkout wiring for the optional research distribution.

Production installs the two wheels, whose files land in the same ``tileinfer`` directory.  In
this checkout they are separate trees, so pytest sets the explicit overlay path once; tests
that need to prove "research absent" behaviour remove it from the child environment.
"""

from __future__ import annotations

import os
import pathlib

_RESEARCH_SRC = pathlib.Path(__file__).resolve().parent / "research" / "src"
if _RESEARCH_SRC.is_dir():
    os.environ.setdefault("TILEINFER_RESEARCH_SRC", str(_RESEARCH_SRC))
