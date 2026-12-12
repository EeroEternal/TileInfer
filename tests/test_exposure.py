"""Tests for the exposure calculator (``tools/exposure.py``).

CPU-only, no NPU, no trace: every case is a hand-built task table, so the contract
(occupancy / exposure / hidden / bubble and the two closure identities) is checked
against numbers that can be verified by hand.

Run with:  python -m pytest tests/test_exposure.py -q
"""
from __future__ import annotations

import csv
import json
import sqlite3

import numpy as np
import pytest

from tools import exposure as ex


# ------------------------------------------------------------------ hand-built traces
def test_full_overlap_gives_zero_exposure():
    """Two tasks occupying exactly the same interval: removing either wins nothing."""
    t = ex._make([("A", 0, 0.0, 10.0, "AI_CORE"), ("B", 1, 0.0, 10.0, "AI_CORE")])
    r = ex.analyze(t, [(0.0, 10.0)])
    fam = {x["family"]: x for x in r["families"]}
    assert fam["A"]["occ_ms"] == pytest.approx(0.010)
    assert fam["A"]["exposed_ms"] == pytest.approx(0.0)
    assert fam["A"]["hidden_ms"] == pytest.approx(0.010)   # all of it overlaps
    assert fam["B"]["exposed_ms"] == pytest.approx(0.0)
    assert r["summary"]["sum_exposed_ms"] == pytest.approx(0.0)
    assert r["summary"]["double_ms"] == pytest.approx(0.010)


def test_full_serial_gives_exposure_equal_to_occupancy():
    """Back-to-back tasks on one stream: each one's occupancy is its own exposure."""
    t = ex._make([("A", 0, 0.0, 10.0, "AI_CORE"), ("B", 0, 10.0, 6.0, "AI_CORE")])
    r = ex.analyze(t, [(0.0, 16.0)])
    fam = {x["family"]: x for x in r["families"]}
    for name, occ in (("A", 10.0), ("B", 6.0)):
        assert fam[name]["exposed_ms"] == pytest.approx(occ / 1e3)
        assert fam[name]["hidden_ms"] == pytest.approx(0.0)
        assert fam[name]["e_over_o"] == pytest.approx(1.0)
        assert fam[name]["bubble_ms"] == pytest.approx(0.0)
    s = r["summary"]
    assert s["busy_ms"] == pytest.approx(0.016)
    assert s["idle_ms"] == pytest.approx(0.0)
    assert s["sum_exposed_ms"] == pytest.approx(s["busy_ms"])


def test_guaranteed_lower_bound_is_only_the_unique_last_task():
    """Serial A[0,10) B[10,16): deleting B alone shortens the step by 6; deleting A alone
    shortens nothing (B still ends at 16) -> the lower bound is 6 and 0."""
    t = ex._make([("A", 0, 0.0, 10.0, "AI_CORE"), ("B", 0, 10.0, 6.0, "AI_CORE")])
    r = ex.analyze(t, [(0.0, 16.0)])
    fam = {x["family"]: x for x in r["families"]}
    assert fam["A"]["exposed_lb_ms"] == pytest.approx(0.0)
    assert fam["B"]["exposed_lb_ms"] * 1e3 == pytest.approx(6.0)
    # fully overlapping pair: neither is the unique last task -> bound is 0 for both
    t2 = ex._make([("C", 0, 0.0, 10.0, "AI_CORE"), ("D", 1, 0.0, 10.0, "AI_CORE")])
    r2 = ex.analyze(t2, [(0.0, 10.0)])
    assert all(x["exposed_lb_ms"] == pytest.approx(0.0) for x in r2["families"])
    assert r2["summary"]["sum_exposed_lb_ms"] == pytest.approx(0.0)


def test_partial_overlap_splits_into_exposed_and_hidden():
    """P1 [0,10) s0, P2 [6,16) s1: each keeps the part nobody else covers."""
    t = ex._make([("P1", 0, 0.0, 10.0, "AI_VECTOR_CORE"),
                  ("P2", 1, 6.0, 10.0, "AI_VECTOR_CORE")])
    r = ex.analyze(t, [(0.0, 16.0)])
    fam = {x["family"]: x for x in r["families"]}
    assert fam["P1"]["exposed_ms"] * 1e3 == pytest.approx(6.0)   # 0..6
    assert fam["P1"]["hidden_ms"] * 1e3 == pytest.approx(4.0)    # 6..10
    assert fam["P2"]["exposed_ms"] * 1e3 == pytest.approx(6.0)   # 10..16
    assert fam["P2"]["hidden_ms"] * 1e3 == pytest.approx(4.0)    # 6..10


def test_touching_endpoints_do_not_cover():
    """A kernel that starts exactly when another ends does not hide anything."""
    t = ex._make([("A", 0, 0.0, 5.0, "AI_CORE"), ("B", 1, 5.0, 5.0, "AI_CORE")])
    r = ex.analyze(t, [(0.0, 10.0)])
    for row in r["families"]:
        assert row["exposed_ms"] == pytest.approx(row["occ_ms"])


def test_identical_tasks_hide_each_other():
    """Two launches of the same op on two streams: each is fully hidden by the twin."""
    t = ex._make([("X", 0, 0.0, 4.0, "AI_VECTOR_CORE"),
                  ("X", 1, 0.0, 4.0, "AI_VECTOR_CORE")])
    r = ex.analyze(t, [(0.0, 4.0)])
    assert r["families"][0]["calls_per_step"] == pytest.approx(2.0)
    assert r["families"][0]["exposed_ms"] == pytest.approx(0.0)
    assert r["families"][0]["hidden_ms"] == pytest.approx(2 * 4.0 / 1e3)


# ------------------------------------------------------------------------- identities
def test_closure_identities_on_random_tasks():
    rng = np.random.default_rng(7)
    rows = []
    for i in range(200):
        rows.append((f"k{i % 7}", int(i % 5), float(rng.integers(0, 100)),
                     float(rng.integers(1, 20)), "AI_CORE"))
    t = ex._make(rows)
    r = ex.analyze(t, [(0.0, 120.0)])
    s = r["summary"]
    assert s["busy_ms"] + s["idle_ms"] == pytest.approx(s["wall_ms"])
    assert s["sum_exposed_ms"] + s["double_ms"] == pytest.approx(s["busy_ms"])
    assert s["closure_busy_idle"] < 1e-9
    assert s["closure_exposed"] < 1e-9
    assert s["sum_exposed_ms"] <= s["busy_ms"] + 1e-12


def test_sum_exposed_never_exceeds_busy_and_hidden_is_non_negative():
    rng = np.random.default_rng(11)
    rows = [(f"o{i}", int(rng.integers(0, 3)), float(rng.integers(0, 50)),
             float(rng.integers(1, 30)), "AI_CORE") for i in range(60)]
    r = ex.analyze(ex._make(rows), [(0.0, 80.0)])
    for row in r["families"]:
        assert row["exposed_ms"] >= -1e-12
        assert row["hidden_ms"] >= -1e-12
        assert row["exposed_ms"] + row["hidden_ms"] == pytest.approx(row["occ_ms"])


# ----------------------------------------------------------------------- bubble logic
def test_bubble_is_charged_to_the_launch_that_caused_it():
    """A 7 µs stream gap before C: 3 µs hidden by another stream, 4 µs device idle."""
    t = ex._make([("A", 0, 0.0, 10.0, "AI_CORE"),
                  ("B", 1, 10.0, 3.0, "AI_CORE"),
                  ("C", 0, 17.0, 5.0, "AI_CORE")])
    r = ex.analyze(t, [(0.0, 22.0)])
    fam = {x["family"]: x for x in r["families"]}
    assert fam["C"]["bubble_ms"] * 1e3 == pytest.approx(7.0)            # stream free 10..17
    assert fam["C"]["bubble_exposed_ms"] * 1e3 == pytest.approx(4.0)    # 13..17 device idle
    assert fam["C"]["bubble_ms"] - fam["C"]["bubble_exposed_ms"] == pytest.approx(3.0 / 1e3)


def test_first_task_on_stream_uses_window_start_as_bubble_origin():
    t = ex._make([("A", 4, 10.0, 5.0, "AI_CORE")])
    r = ex.analyze(t, [(4.0, 20.0)])
    assert r["families"][0]["bubble_ms"] * 1e3 == pytest.approx(6.0)


def test_stream_prev_end_is_per_stream():
    t = ex._make([("A", 0, 0.0, 5.0, "AI_CORE"), ("B", 1, 1.0, 1.0, "AI_CORE"),
                  ("C", 0, 9.0, 1.0, "AI_CORE")])
    pe = ex.stream_prev_end(t)
    assert np.isnan(pe[0]) and np.isnan(pe[1])
    assert pe[2] == pytest.approx(5.0)


# --------------------------------------------------------------------- step cutting
def test_cut_steps_uses_collective_c_index_and_drops_capture():
    rows = []
    # c=1 capture with 3 collectives, c=2 and c=3 decode with 8 collectives each
    for c, n in ((1, 3), (2, 8), (3, 8)):
        base = c * 1000.0
        for b in range(n):
            rows.append((f"hcom_allReduce_AicpuKernel_503_{b}_{c}", 175,
                         base + b, 10.0, "COMMUNICATION"))
        rows.append((f"aclnnMatmul_MatMulV3Common_{c}", 6572, base + 0.1, 20.0, "AI_CORE"))
    t = ex._make(rows)
    windows, info, ids = ex.cut_steps(t, min_steps=2)
    assert info["method"] == "hcom-c-index"
    assert info["collectives_per_step"] == 8
    assert info["steps_dropped"] == [1]
    assert len(windows) == 1                       # two decode steps -> one window
    assert windows[0] == (pytest.approx(2000.0), pytest.approx(3000.0))
    assert (ids >= 0).sum() > 0


def test_cut_steps_falls_back_to_period_cut_without_collective_names():
    # 4000 tasks with a hard period of 400 identical names -> period_cut window
    names = [f"k{i % 500}" for i in range(4000)]
    rows = [(names[i], i % 3, float(i), 1.0, "AI_CORE") for i in range(4000)]
    t = ex._make(rows)
    windows, info, ids = ex.cut_steps(t)
    assert info["method"] == "period_cut"
    assert info["period_tasks"] == pytest.approx(500, abs=5)
    assert windows


# ------------------------------------------------------------------------- family()
@pytest.mark.parametrize("raw,want", [
    ("hcom_allReduce_AicpuKernel_503_12_7", "hcom_allReduce"),
    ("hcom_allGather_AicpuKernel_503_0_1", "hcom_allGather"),
    ("aclnnMatmul_MatMulV3Common_MatMulV3", "aclnnMatmul"),
    ("aclnnGroupedMatmulV5_GroupedMatmul_0", "aclnnGroupedMatmulV5"),
    ("_hc_down_dot_kernel", "_hc_down_dot_kernel"),
    ("MatMulV3_ND_ND_ND_4", "MatMulV3_ND_ND_ND"),
])
def test_family_matches_r49_rule(raw, want):
    assert ex.family(raw) == want


# ------------------------------------------------------------------ CSV export reader
_OP_HEADER = ["Device_id", "Model ID", "Task ID", "Stream ID", "Op Name", "OP Type",
              "OP State", "Task Type", "Task Start Time(us)", "Task Duration(us)",
              "Task Wait Time(us)", "Block Num"]


def _write_export(root, tasks, api_rows=None):
    rank = root / "dp0_pp0_tp0_dcp0_ep0_rank0_1_20260101000000000_ascend_pt"
    prof = rank / "PROF_000001_20260101000000000_00000001ABCDEF"
    out = prof / "mindstudio_profiler_output"
    out.mkdir(parents=True)
    with open(out / "op_summary_slice_0_20260101.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(_OP_HEADER)
        for name, stream, start, dur, ty in tasks:
            w.writerow([0, 0, 1, stream, name, name.split("_")[0], "static", ty, start, dur, 0.0, 1])
    if api_rows:
        db = prof / "msprof_20260101000000.db"
        con = sqlite3.connect(db)
        con.execute("create table STRING_IDS (id integer primary key, value text)")
        con.execute("create table CANN_API (startNs integer, endNs integer, type integer, "
                    "globalTid integer, connectionId integer primary key, name integer)")
        for i, (name, start_us, end_us) in enumerate(api_rows, start=1):
            con.execute("insert into STRING_IDS values (?,?)", (i, name))
            con.execute("insert into CANN_API values (?,?,?,?,?,?)",
                        (int(end_us * 1e3), int(end_us * 1e3), 20000, 1, i, i))
        con.commit()
        con.close()
    return rank


def test_load_tasks_reads_op_summary_and_main_writes_json(tmp_path):
    tasks = [("aclnnMatmul_MatMulV3Common_MatMulV3", 6572, 1000.0, 30.0, "AI_CORE"),
             ("aclnnMatmul_MatMulV3Common_MatMulV3", 6572, 1030.0, 30.0, "AI_CORE"),
             ("hcom_allReduce_AicpuKernel_503_0_1", 175, 1000.0, 12.0, "COMMUNICATION")]
    _write_export(tmp_path, tasks)
    t = ex.load_tasks(tmp_path, 0)
    assert len(t) == 3
    assert np.all(np.diff(t.start) >= 0)                                  # sorted by start
    assert {t.names[i] for i in t.name_id} == {r[0] for r in tasks}
    out = tmp_path / "out.json"
    assert ex.main(["--trace", str(tmp_path), "--rank", "0", "--json", str(out),
                    "--no-host", "--evidence", ""]) == 0
    payload = json.loads(out.read_text())
    assert payload["meta"]["rank"] == 0
    assert payload["summary"]["steps"] >= 1
    assert payload["families"][0]["occ_ms"] >= payload["families"][0]["exposed_ms"]


def test_host_ledger_dispatch_to_next_kernel_start_and_empty_queue(tmp_path):
    """Dispatch at 990 -> next kernel starts 1000 (10 us, device idle = empty queue).
    Dispatch at 1002 -> the first kernel is still running (non-empty) and the next start is
    1100 (98 us later, but it is queued behind running work)."""
    tasks = [("aclnnFoo_Impl_Kernel", 5, 1000.0, 10.0, "AI_VECTOR_CORE"),
             ("aclnnFoo_Impl_Kernel", 5, 1100.0, 10.0, "AI_VECTOR_CORE")]
    api = [("aclnnFoo", 980.0, 990.0), ("aclnnFoo", 995.0, 1002.0)]
    _write_export(tmp_path, tasks, api_rows=api)
    host = ex.load_host(tmp_path, 0)
    assert host is not None and len(host.end) == 2
    t = ex.load_tasks(tmp_path, 0)
    h = ex.host_ledger(t, host)
    assert h["dispatch_rows"] == 2
    assert h["empty_queue_frac"] == pytest.approx(0.5)     # 990 idle, 1002 busy
    fam = h["families"][0]
    assert fam["api_family"] == "aclnnFoo"
    assert fam["dispatches"] == 2
    assert fam["empty_queue"] == 1
    assert fam["lat_empty_p50_us"] == pytest.approx(10.0)  # 1000 - 990
    assert fam["lat_next_start_mean_us"] == pytest.approx((10.0 + 98.0) / 2)


def test_selftest_cli_passes(capsys):
    assert ex.selftest(verbose=False) == 0
    assert ex.main(["--selftest"]) == 0
    assert "PASS" in capsys.readouterr().out


# ------------------------------------------------------- R79 roofline / monitor tables
_make = ex._make


def _with_shapes(t, shapes):
    """Attach an exported shape table to a hand-built Tasks (one shape per row, in order)."""
    t.shapes = list(shapes)
    t.shape_id = np.arange(len(t.start), dtype=np.int32) % len(shapes) if shapes else None
    return t


def test_flops_and_bytes_from_exported_shapes():
    """MatMulV3 [8,2048] x [512,2048]: flops = 2*M*N*K, bytes = (M*K + K*N + M*N)*eb."""
    shape = ("8,2048;512,2048", "8,512", "DT_BF16")
    t = _make([("aclnnMatmul_A", 0, 0.0, 10.0, "MatMulV3"),
               ("aclnnMatmul_A", 0, 10.0, 10.0, "MatMulV3")])
    _with_shapes(t, [shape])
    t.shape_id[:] = 0
    r = ex.analyze(t, [(0.0, 20.0)])
    row = {x["family"]: x for x in r["families"]}["aclnnMatmul"]
    flops_one = 2 * 8 * 512 * 2048           # 16.777 MFLOP
    bytes_one = (8 * 2048 + 512 * 2048 + 8 * 512) * 2
    assert row["flops_per_step"] == pytest.approx(2 * flops_one)
    assert row["bytes_per_step"] == pytest.approx(2 * bytes_one)
    assert row["tflops"] == pytest.approx(2 * flops_one / (20e-6) / 1e12)   # 2 x 10 us
    assert row["p_peak_pct"] == pytest.approx(row["tflops"] / ex.P_PEAK_TFLOPS * 100, rel=1e-9)
    assert row["gbs"] == pytest.approx(2 * bytes_one / (20e-6) / 1e9)
    assert row["hbm_pct"] == pytest.approx(row["gbs"] / ex.HBM_GBPS * 100, rel=1e-9)
    # grouped matmul reads one weight slice per top-k slot, not one per row
    gp = ("64,2048;256,2048,512", "64,512", "DT_BF16")
    t2 = _make([("aclnnGroupedMatmulV5_G", 0, 0.0, 50.0, "GroupedMatmul")])
    _with_shapes(t2, [gp])
    t2.shape_id[:] = 0
    g = {x["family"]: x for x in ex.analyze(t2, [(0.0, 50.0)])["families"]}[
        "aclnnGroupedMatmulV5"]
    assert g["flops_per_step"] == pytest.approx(2 * 64 * 512 * 2048)
    assert g["bytes_per_step"] == pytest.approx(
        (64 * 2048 + ex.MODEL["top_k"] * 2048 * 512 + 64 * 512) * 2)
    e_hit_upper = min(ex.MODEL["experts"], ex.MODEL["batch"] * ex.MODEL["top_k"])
    assert g["hbm_pct_upper"] == pytest.approx(g["hbm_pct"] * e_hit_upper / ex.MODEL["top_k"])


def test_p_peak_boundary_zero_and_hundred_percent():
    """0 FLOPs -> 0.0 % (not NaN); a task sized at the peak -> 100 %; unmodelled -> None."""
    # 1) collective: no arithmetic at all
    t = _make([("hcom_allReduce_AicpuKernel_1_0_1", 0, 0.0, 10.0, "COMMUNICATION")])
    c = {x["family"]: x for x in ex.analyze(t, [(0.0, 10.0)])["families"]}["hcom_allReduce"]
    assert c["flops_per_step"] == 0.0
    assert c["tflops"] == 0.0
    assert c["p_peak_pct"] == 0.0
    assert c["bottleneck"] == "latency(peer)"
    # 2) exactly at the peak: 2*M*N*K FLOPs in 5.7768 us == 371.71 TFLOPS
    m = n = k = 1024
    flops = 2 * m * n * k
    dur = flops / (ex.P_PEAK_TFLOPS * 1e12) * 1e6
    t2 = _make([("aclnnMatmul_P", 0, 0.0, dur, "MatMulV3")])
    _with_shapes(t2, [(f"{m},{k};{n},{k}", f"{m},{n}", "DT_BF16")])
    t2.shape_id[:] = 0
    p = {x["family"]: x for x in ex.analyze(t2, [(0.0, dur)])["families"]}["aclnnMatmul"]
    assert p["p_peak_pct"] == pytest.approx(100.0, rel=1e-6)
    # 3) family the export cannot describe (no shapes) -> utilization unknown, not 0
    q = _with_shapes(_make([("aclnnGenericBlockSparseAttention_X", 0, 0.0, 10.0, "GBSA")]), [])
    row = {x["family"]: x for x in ex.analyze(q, [(0.0, 10.0)])["families"]}[
        "aclnnGenericBlockSparseAttention"]
    assert row["p_peak_pct"] is None and row["hbm_pct"] is None
    assert row["headroom_50_ms"] is None
    assert row["headroom_kind"] == "unmodeled"


def test_bottleneck_and_headroom_rules():
    """The four-way judge and the real/fake headroom split, as pure functions."""
    J = ex.judge_bottleneck
    assert J(99.0, 0.0, 0.9, 0.0, 0.0, "hcom_allReduce") == "latency(peer)"   # peer wait wins
    assert J(None, None, None, None, None, "HcclLaunchAicpuKernel") == "latency(launch)"
    assert J(90.0, 10.0, 0.1, 0.60, 0.0, "aclnnMatmul") == "dma"             # measured mte2
    assert J(90.0, 10.0, 0.60, 0.10, 0.0, "aclnnMatmul") == "cube"           # measured mac
    assert J(40.0, 10.0, 0.10, 0.10, 0.10, "X") == "cube"                    # roofline only
    assert J(1.0, 55.0, 0.10, 0.10, 0.10, "X") == "dma"
    assert J(1.0, 5.0, 0.10, 0.10, 0.40, "X") == "vec"
    assert J(1.0, 5.0, 0.10, 0.10, 0.10, "X") == "latency"
    # headroom = exposed * (1 - util/target), clamped at 0
    assert ex.headroom(2.0, 20.0, 50.0) == pytest.approx(1.2)
    assert ex.headroom(2.0, 60.0, 50.0) == pytest.approx(0.0)
    assert ex.headroom(2.0, None, 50.0) is None
    # real vs fake
    assert ex.headroom_kind("latency(peer)", 1.0, 0.1, 60.0) == "fake-peer"
    assert ex.headroom_kind("latency(launch)", 0.05, None, 34.0) == "fake-latency"
    assert ex.headroom_kind("latency", 0.4, 4.7, 1.8) == "fake-latency"     # 1.8 us/call casts
    assert ex.headroom_kind("dma", 0.5, 42.0, 8.0) == "real-bw"
    assert ex.headroom_kind("cube", 0.5, 40.0, 8.0) == "real-cube"
    assert ex.headroom_kind("vec", 0.3, 3.0, 5.6) == "partial-vec"
    # no measured ratios (npz cache): the roofline alone still identifies a bandwidth lever
    assert ex.headroom_kind("latency", 0.55, 42.0, 8.3, hbm_pct=42.0) == "real-bw"
    assert ex.headroom_kind("dma", 0.0, 20.0, 8.0) == "none"
