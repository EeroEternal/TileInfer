"""Dev-checkout wiring for the optional research distribution.

Production never scans ``research/``: the production package only knows its own files.  A dev
checkout keeps the research tree outside the package, so the test session mounts it explicitly
before test modules import ``tileinfer.attention``/``tileinfer.kernels``/... .  Tests that need
to prove "research absent" behaviour use a subprocess without this mount.
"""

from __future__ import annotations

import pathlib

import tileinfer
import tileinfer.models
import tileinfer.providers

_RESEARCH_SRC = pathlib.Path(__file__).resolve().parent / "research" / "src"
if _RESEARCH_SRC.is_dir():
    for package, sub in (
        (tileinfer, ""),
        (tileinfer.models, "models"),
        (tileinfer.providers, "providers"),
    ):
        overlay = _RESEARCH_SRC / "tileinfer" / sub
        if overlay.is_dir() and str(overlay) not in package.__path__:
            package.__path__.append(str(overlay))
