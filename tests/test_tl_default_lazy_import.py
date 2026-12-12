"""T3: the four capability modules must not touch TileLang at import time.

A CPU-only serving process imports every provider module.  The 2026-12-11 flips made
``moe_finalize`` / ``qwen4_step_prep`` select a TileLang carrier by default, so their dormancy
has to be re-pinned; ``hc_combine`` was reverted to A/B-only (default off) the same day, so its
carrier must not even be reachable without ``..._TL=1``.  Importing the capability must not
import ``tilelang``, must not import the carrier modules, and ``available()`` / the policy
predicates must be lazy (a plain Python decision, no JIT).

Run in a subprocess so a module imported by another test can never mask a regression here.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = textwrap.dedent(
    r'''
    import sys

    class _BlockTilelang:
        """Refuse every tilelang import, like a CPU-only box without the toolchain."""

        def find_spec(self, name, path=None, target=None):
            if name == "tilelang" or name.startswith("tilelang."):
                raise ImportError("tilelang is blocked by this test")
            return None

    sys.meta_path.insert(0, _BlockTilelang())

    from tileinfer.providers.capability import (  # noqa: F401
        gbsa_qsa, hc_combine, moe_finalize, qwen4_step_prep,
    )

    assert "tilelang" not in sys.modules, sorted(k for k in sys.modules if "tilelang" in k)
    for name in ("hc_combine_tl", "hc_combine_tl_grid", "moe_finalize_tl", "moe_finalize_tl_grid",
                 "qwen4_step_prep_tl", "gbsa_qsa_tl"):
        full = "tileinfer.providers.capability." + name
        assert full not in sys.modules, f"{name} was imported at capability import time"

    # The policy predicates are pure Python: no carrier import, no device, no compile.
    assert hc_combine.tilelang_wins({"T": 8, "D": 8192, "HC": 4, "GD": 2048}) is True
    assert hc_combine.tilelang_wins({"T": 640, "D": 8192, "HC": 4, "GD": 2048}) is False
    assert hc_combine.TL_DEFAULT_ON is False
    assert hc_combine.tl_mode() == "off"
    assert moe_finalize.tilelang_wins({"T": 2}) is True
    assert moe_finalize.tilelang_wins({"T": 16}) is False
    assert qwen4_step_prep.visible_tl_wins(16) is True
    assert qwen4_step_prep.visible_tl_wins(7681) is False
    assert qwen4_step_prep.tl_enabled() is True
    assert gbsa_qsa.tl_enabled() is False

    # `available()` is lazy: it reports, it never compiles or initialises a backend.
    ok, why = hc_combine.available()
    assert isinstance(ok, bool) and isinstance(why, str)
    assert "tilelang" not in sys.modules          # available() did not import the carrier
    assert moe_finalize.metrics()["tl"]["mode"] == "default"
    print("ok")
    '''
)


def test_importing_the_capabilities_never_touches_tilelang() -> None:
    proc = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True,
                          timeout=300, cwd=_ROOT)
    assert proc.returncode == 0, f"stdout={proc.stdout[-2000:]}\nstderr={proc.stderr[-4000:]}"
    assert "ok" in proc.stdout


def test_no_carrier_module_is_imported_by_a_bare_provider_import() -> None:
    """The same pin, in-process: a stale module in ``sys.modules`` from an earlier test is fine."""
    code = textwrap.dedent(
        """
        import sys
        from tileinfer.providers.capability import hc_combine, moe_finalize
        bad = [k for k in ("tileinfer.providers.capability.hc_combine_tl_grid",
                           "tileinfer.providers.capability.moe_finalize_tl_grid")
               if k in sys.modules]
        assert not bad, bad
        print("ok")
        """
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=300, cwd=_ROOT)
    assert proc.returncode == 0, proc.stderr[-4000:]
