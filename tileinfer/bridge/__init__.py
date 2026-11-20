"""The selective interception layer; the only package allowed to import upstream.

It does exactly two jobs: **choose** an implementation from the plan, and **fill** the small
number of gaps the vendor platform does not cover.  It does not own the platform, the worker,
device memory, the KV pool or graph capture - those stay in vllm-ascend, because rewriting
them is the v2 mistake that cost 2.53x TPOT.

Importing this package is cheap and side-effect free.  ``install.install()`` is the single
entry point called by vLLM's general-plugin loader.
"""

from __future__ import annotations

# The entry point is deliberately **not** re-exported here: binding a function named
# ``install`` on the package hides the submodule of the same name, so
# ``import tileinfer.bridge.install`` would return the function instead of the module.
# Import what you need explicitly: ``from tileinfer.bridge.install import install``.
__all__: list = []
