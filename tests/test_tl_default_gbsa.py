"""``gbsa_qsa``: the TileLang arm is **not** defaulted on, and why -- plus the T3 import gate.

Policy review 2026-12-11 (``docs/topics/step_ledger.md``).  The two kernels on this seam
(the prefix cumsum and the G2 compressor) were measured against Triton in the same process, 11
rounds x 100 graph replays (``.work/qwen4/tl_port/bench_stage_kernels.json``,
``ratio_tl_over_triton``, **> 1 = TileLang slower**):

* ``prefix.16req`` 2.274
* ``g2.decode.rows16`` 1.433
* ``g2.prefill.rows7681`` 1.382

There is no winning shape, so wiring the switch on would be a regression.  This is an
*in-progress* state, not a fallback design: the note's residual-Triton table carries the root cause
(a cross-block phase dependency), the route (multi-kernel TileLang with a GM intermediate, or
AscendC) and the dated gate that retires the Triton kernel.
"""

from __future__ import annotations

import pytest

from tileinfer.providers.capability import gbsa_qsa


@pytest.fixture(autouse=True)
def _clean():
    gbsa_qsa._TL.update(module=None, error="", calls=0, tl_calls=0, fallbacks=0,
                        fallback_reason="")
    yield
    gbsa_qsa._TL.update(module=None, error="", calls=0, tl_calls=0, fallbacks=0,
                        fallback_reason="")


def test_the_switch_is_off_by_default(monkeypatch) -> None:
    """No measured win => no flip.  ``=1`` stays as the A/B arm of the rewrite."""
    monkeypatch.delenv(gbsa_qsa.TL_ENV, raising=False)
    assert gbsa_qsa.tl_enabled() is False


@pytest.mark.parametrize("value", ["1", "true", "on", " On "])
def test_the_ab_arm_is_still_reachable(monkeypatch, value) -> None:
    monkeypatch.setenv(gbsa_qsa.TL_ENV, value)
    assert gbsa_qsa.tl_enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "2", "yes please"])
def test_everything_else_is_off(monkeypatch, value) -> None:
    monkeypatch.setenv(gbsa_qsa.TL_ENV, value)
    assert gbsa_qsa.tl_enabled() is False


def test_the_state_line_reports_the_triton_arm() -> None:
    st = gbsa_qsa.tl_state()
    assert st["enabled"] is False
    assert st["switch"] == gbsa_qsa.TL_ENV


def test_the_module_carries_the_dated_retirement_note() -> None:
    """A residual Triton kernel must name its route and its gate next to the switch."""
    src = open(gbsa_qsa.__file__, encoding="utf-8").read()
    assert "2026-12-11" in src                    # the review date
    assert "AscendC" in src                       # the route if TileLang cannot express it
    assert "2.274" in src and "1.433" in src      # the measured ratios the decision rests on
