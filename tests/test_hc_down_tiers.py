"""CPU-only tests for R45's **tiered** down launch (``hc_mix._down_tiers``).

What is pinned here, and why it is CPU-only: the schedule is pure arithmetic, so the shape of
the plan can be checked without a device even though the win it encodes was measured on one
(R43/R45: 0.897x at T=3840, ``torch.equal`` True).

The contract:

* below one full wave (``28 * 96 = 2688`` rows) the plan is ``None`` -- the caller keeps its
  single launch, so every shape that was already fine is untouched;
* from 2688 up the plan is ``k`` full waves of ``BM=96`` plus a ``BM=64`` tail for the
  remainder, and exactly one tier when the remainder is zero (the 2688 boundary is *not* a
  special case -- it is the old single launch);
* the tiers partition the rows in order (no row is visited twice or skipped), so the outputs
  are bit-identical by construction;
* the escape (``TILEINFER_QWEN4_DOWN_TIERED=0``) and the shapes that are not the ``BM=96``
  ``KS=1`` case (split-K, H1 off) all fall back to the single launch.

The device-level bitwise proof (10 shapes x {narrow on/off, rstd hint on/off}) lives in
``.work/qwen4/design/raw/r45_verify.py`` / ``R45_verify.json``; these tests only guard the rule.
"""

from __future__ import annotations

import pytest

from tileinfer.providers.capability import hc_mix as M


# --------------------------------------------------------------------------- #
# the rule
# --------------------------------------------------------------------------- #
def test_constants_match_the_measured_hardware() -> None:
    assert M._DOWN_WAVE_CORES == 28          # cube cores, R43 counter profile
    assert M._DOWN_TIER_BM == 96             # largest legal BM (112 UB, 120 MLIR)
    assert M._DOWN_TIER_TAIL_BM == 64        # 32-aligned; 48/80 measured slower
    assert M._DOWN_TIER_FULL == 28 * 96 == 2688


@pytest.mark.parametrize("t", [1, 8, 128, 256, 1024, 1536, 2048, 2687])
def test_below_one_full_wave_keeps_the_single_launch(t: int) -> None:
    bm, _bk, ks, *_ = M._dot_config(t)
    assert M._down_tiers(t, bm, ks) is None


def test_the_boundary_is_the_old_single_launch() -> None:
    """T=2688 is exactly one wave: one BM=96 tier, i.e. the pre-R45 grid (28 blocks)."""
    tiers = M._down_tiers(2688, 96, 1)
    assert tiers == ((0, 2688, 96),)
    assert -(-tiers[0][1] // tiers[0][2]) == M._DOWN_WAVE_CORES


def test_one_row_past_the_boundary_takes_the_tail() -> None:
    assert M._down_tiers(2689, 96, 1) == ((0, 2688, 96), (2688, 1, 64))


@pytest.mark.parametrize("t", [2688, 2689, 3840, 4096, 8192, 65_536])
def test_tiers_partition_the_rows_in_order(t: int) -> None:
    """Every row once, in order, and both launches are single waves when there are two."""
    tiers = M._down_tiers(t, 96, 1)
    assert tiers is not None
    off = 0
    for tier_off, rows, _bm in tiers:
        assert tier_off == off
        off += rows
    assert off == t
    assert sum(rows for _o, rows, _bm in tiers) == t
    # first launch: k full waves (28 blocks each), so the grid is 28*k -- no partial wave
    first_off, first_rows, first_bm = tiers[0]
    assert first_off == 0 and first_bm == 96
    assert first_rows % M._DOWN_TIER_FULL == 0
    assert (first_rows // 96) % M._DOWN_WAVE_CORES == 0
    # tail: BM=64 and never more than one wave of blocks (the guard below is what keeps that true)
    for _o, rows, bm in tiers[1:]:
        assert bm == M._DOWN_TIER_TAIL_BM
        assert -(-rows // bm) <= M._DOWN_WAVE_CORES


def test_the_single_launch_is_kept_when_the_tail_would_need_two_waves() -> None:
    """``r > 28*64 = 1792``: a 64 tail would be 28+ blocks, i.e. two waves -- worse than the one
    wave the single launch spends on those rows, so the plan is ``None`` (no regression).

    4481 = 2688 + 1793 is the first shape in that band; 4480 = 2688 + 1792 still tiers (28 blocks
    of 64 = exactly one wave).
    """
    assert M._down_tiers(4479, 96, 1) == ((0, 2688, 96), (2688, 1791, 64))
    assert M._down_tiers(4480, 96, 1) == ((0, 2688, 96), (2688, 1792, 64))
    assert -(-1792 // 64) == M._DOWN_WAVE_CORES
    for t in (4481, 5000, 5375, 10_000):
        assert M._down_tiers(t, 96, 1) is None
        # ... and the single launch is what covers them: the leftover after k full waves is
        # still <= one wave of 96 (ceil(r/96) <= 28 for every r < 2688)
        rest = t - (t // M._DOWN_TIER_FULL) * M._DOWN_TIER_FULL
        assert -(-rest // 96) <= M._DOWN_WAVE_CORES


def test_tail_is_absent_when_the_rows_divide() -> None:
    for k in (1, 2, 3):
        tiers = M._down_tiers(k * M._DOWN_TIER_FULL, 96, 1)
        assert len(tiers) == 1
        assert tiers[0][1] == k * M._DOWN_TIER_FULL


def test_multi_wave_shapes_are_one_launch_per_wave_pair() -> None:
    """T=3840 (the measured shape): 28x96 + 18x64 = two launches, both single-wave."""
    tiers = M._down_tiers(3840, 96, 1)
    assert tiers == ((0, 2688, 96), (2688, 1152, 64))
    blocks = [-(-rows // bm) for _o, rows, bm in tiers]
    assert blocks == [28, 18]
    assert all(b <= M._DOWN_WAVE_CORES for b in blocks)


# --------------------------------------------------------------------------- #
# the guards: anything that is not the BM=96 / KS=1 shape keeps one launch
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("t,bm,ks", [
    (4096, 32, 1),     # H1 off
    (8192, 16, 8),     # small-T split-K shape
    (4096, 96, 8),     # a hypothetical split-K at BM=96: partials, no per-row view
])
def test_other_shapes_keep_one_launch(t: int, bm: int, ks: int) -> None:
    assert M._down_tiers(t, bm, ks) is None


def test_escape_restores_the_single_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(M, "_ENV_DOWN_TIERED", 0)
    for t in (2688, 2689, 3840, 4096, 8192):
        assert M._down_tiers(t, 96, 1) is None
    monkeypatch.setattr(M, "_ENV_DOWN_TIERED", 1)
    assert M._down_tiers(3840, 96, 1) is not None


def test_env_switch_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TILEINFER_QWEN4_DOWN_TIERED", raising=False)
    assert M._env_down_tiered() == 1          # default on
    monkeypatch.setenv("TILEINFER_QWEN4_DOWN_TIERED", "0")
    assert M._env_down_tiered() == 0          # the rollback lever
    monkeypatch.setenv("TILEINFER_QWEN4_DOWN_TIERED", "1")
    assert M._env_down_tiered() == 1
    monkeypatch.setenv("TILEINFER_QWEN4_DOWN_TIERED", "")
    assert M._env_down_tiered() == 1          # empty is "unset", not "off"
    monkeypatch.setenv("TILEINFER_QWEN4_DOWN_TIERED", "not-a-number")
    assert M._env_down_tiered() == 1          # unparseable keeps the default


# --------------------------------------------------------------------------- #
# the accounting that lands in metrics()
# --------------------------------------------------------------------------- #
def test_launch_log_and_counters() -> None:
    saved_log = list(M._DOWN_TIER_LOG)
    saved = dict(M._COUNTERS)
    try:
        M.reset_counters()
        assert M.metrics()["down_tiered_calls"] == 0
        assert M.metrics()["down_launches"] == []
        M._record_down_launch(2688, 96, 28, True)
        M._record_down_launch(1152, 64, 18, True)
        M._COUNTERS["down_tiered_calls"] += 1
        M._COUNTERS["down_tier_launches"] += 2
        m = M.metrics()
        assert m["down_tiered_calls"] == 1
        assert m["down_tier_launches"] == 2
        assert m["down_launches"] == [
            {"rows": 2688, "bm": 96, "blocks": 28, "tiered": True},
            {"rows": 1152, "bm": 64, "blocks": 18, "tiered": True},
        ]
    finally:
        M._COUNTERS.clear()
        M._COUNTERS.update(saved)
        M._DOWN_TIER_LOG[:] = saved_log


def test_launch_log_is_bounded() -> None:
    saved_log = list(M._DOWN_TIER_LOG)
    try:
        del M._DOWN_TIER_LOG[:]
        for i in range(M._DOWN_TIER_LOG_MAX + 4):
            M._record_down_launch(96, 96, 1, False)
        assert len(M._DOWN_TIER_LOG) == M._DOWN_TIER_LOG_MAX
        assert all(entry["tiered"] is False for entry in M._DOWN_TIER_LOG)
    finally:
        M._DOWN_TIER_LOG[:] = saved_log
