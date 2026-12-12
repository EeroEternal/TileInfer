"""Pin the v3 perf-table semantics: streams, exposure, applicability, verdicts, reading.

Why these assertions exist
--------------------------
``table_v2`` was numerically right and read wrong three ways:

1. ``Σkernel > TPOT`` looked like a bug -- it is a *device busy-time breakdown* over three
   concurrent streams, so the sum is allowed to exceed the wall clock;
2. ``bw 0.02 %`` on an AICPU/COMMUNICATION row looked like terrible utilization -- the row writes
   an 8 KB task descriptor, has no matrix/vector/MTE2 unit, and is off the critical path, so the
   percentage must not be printed at all;
3. a mean hid a tail -- ``aclnnMatmul_MatMulV3`` is 2.16x its p50.

The v3 table (``tools/perf_table_semantics.py``) claims to fix the *reading* without touching any
number, and to answer "should this row be optimized" per row.  Every claim is checkable here:

* the breakdown adds up and ``overlap_excess == Σ - TPOT``;
* the primary sort key is exposed time, not device busy time;
* no unit-less row gets a utilization number, and no collective below the bandwidth-delay
  product (BDP) gets a bandwidth number -- both computed from the data, not assumed;
* every ``n/a`` sits next to a full-sentence explanation of why there is no headroom;
* ``是否继续优化 == 是`` is exactly the set with ``optimizable_ms >= 0.05``;
* the wording contains none of the invented terms the user rejected.

Synthetic tests keep the same contract executable when the ``.work`` artifact is absent.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tools import perf_table_semantics as sem

REPO = Path(__file__).resolve().parents[1]
ART_DIR = REPO / ".work/qwen4/monitor_r2/analysis/1211_213849"
ART = ART_DIR / "table_v3.json"
ART_MD = ART_DIR / "table_v3.md"
README = ART_DIR / "table_v3.README.md"
V2 = ART_DIR / "table_v2.json"
KT = REPO / ".work/qwen4/monitor_r2/json/kt_pooled_1211_213849.json"
DERIVED = ART_DIR / "derived.json"

TPOT_MS = 9.314035806130237
SIGMA_MS = 12.735320685039401
COMPUTE_MS = 8.359707913385847
AICPU_MS = 2.8581219724409537
COMM_MS = 1.5174907992126

#: The invented terms the user rejected, in favour of the industry wording.
BANNED_TERMS = (
    "复用律", "忙时账本", "扫描门控", "薄窗口", "W 档", "U 档", "三前提",
    "垃圾桶组", "槽", "口径", "占用受限", "暴露 0", "判据",
)


@pytest.fixture(scope="module")
def v3() -> dict:
    if not ART.is_file():
        pytest.skip(f"v3 table artifact not present: {ART}")
    return json.loads(ART.read_text())


def _rows(v3: dict) -> list[dict]:
    return v3["rows"]


def _rows_by_kernel(v3: dict) -> dict[str, dict]:
    return {r["kernel"]: r for r in v3["rows"]}


def _ledger(v3: dict) -> dict:
    return v3["summary"]["streams"]


def _tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """``[(header, rows)]`` for every markdown table in ``text``."""
    out: list[tuple[list[str], list[list[str]]]] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and set(
                lines[i + 1].replace("|", "").strip()) <= set("-: "):
            header = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            body: list[list[str]] = []
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                body.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            out.append((header, body))
            i = j
        else:
            i += 1
    return out


# --------------------------------------------------------------------------- #
# 1. the breakdown is a device busy-time breakdown, and it adds up
# --------------------------------------------------------------------------- #
def test_sigma_over_task_type_is_12_735(v3: dict) -> None:
    led = _ledger(v3)
    sigma = sum(led["task_type_ms"].values())
    assert sigma == pytest.approx(SIGMA_MS, abs=0.01)
    assert sigma == pytest.approx(led["sigma_ms"], abs=1e-9)
    assert led["sigma_ms"] == pytest.approx(sum(led["stream_ms"].values()), abs=1e-9)
    # The breakdown is the table: summing the rows themselves must give the same number.
    assert sum(r["ms_step"] for r in _rows(v3)) == pytest.approx(SIGMA_MS, abs=0.01)


def test_three_streams_and_compute_share(v3: dict) -> None:
    led = _ledger(v3)
    assert led["stream_ms"]["compute"] == pytest.approx(COMPUTE_MS, abs=0.01)
    assert led["stream_ms"]["aicpu"] == pytest.approx(AICPU_MS, abs=0.01)
    assert led["stream_ms"]["comm"] == pytest.approx(COMM_MS, abs=0.01)
    assert led["stream_ms"]["compute"] / led["tpot_ms"] == pytest.approx(0.898, abs=0.005)
    assert led["overlap_coefficient"] == pytest.approx(SIGMA_MS / TPOT_MS, rel=1e-9)
    assert led["non_compute_budget_ms"] == pytest.approx(TPOT_MS - COMPUTE_MS, abs=1e-9)
    assert led["non_compute_budget_ms"] == pytest.approx(0.9543, abs=0.001)


def test_overlap_excess_is_sigma_minus_tpot(v3: dict) -> None:
    led = _ledger(v3)
    assert led["overlap_excess_ms"] == pytest.approx(led["sigma_ms"] - led["tpot_ms"], abs=1e-9)
    assert led["overlap_excess_ms"] == pytest.approx(3.4213, abs=0.01)
    # No row may carry the excess: asynchronous rows are 0 and marked, never given a share.
    assert led["exposed_ms"]["aicpu"] == 0.0
    assert led["exposed_ms"]["comm"] == 0.0
    assert sum(r["exposed_ms_step"] for r in _rows(v3)) == pytest.approx(COMPUTE_MS, abs=1e-9)


def test_non_compute_rows_show_the_shared_upper_bound_unallocated(v3: dict) -> None:
    budget = _ledger(v3)["non_compute_budget_ms"]
    for r in _rows(v3):
        if r["stream"] == "compute":
            continue
        assert r["exposed_ms_step"] == 0.0
        assert r["exposed_display"] != f"{budget:.3f}"  # never allocated to one row
        assert "未分配" in r["exposed_display"]
        assert "不可逐行归因" in r["exposed_display"]


# --------------------------------------------------------------------------- #
# 2. the primary sort key is exposed time
# --------------------------------------------------------------------------- #
def test_primary_sort_key_is_exposed_time(v3: dict) -> None:
    assert v3["meta"]["sorted_by"] == "exposed_ms_step"
    assert v3["summary"]["sorted_by"] == "exposed_ms_step"
    exposed = [r["exposed_ms_step"] for r in _rows(v3)]
    assert exposed == sorted(exposed, reverse=True)
    # And it is genuinely a different order from v2's busy-time sort.
    busy = [r["ms_step"] for r in _rows(v3)]
    assert busy != sorted(busy, reverse=True), "rows are still sorted by device busy time"
    # The row v2 put first is now far down: it is off the critical path.
    rank = {r["kernel"]: i for i, r in enumerate(_rows(v3))}
    assert rank["HcclLaunchAicpuKernel"] > 5


# --------------------------------------------------------------------------- #
# 3. applicability conditions: no unit -> no number, no path -> no number
# --------------------------------------------------------------------------- #
def test_aicpu_and_comm_rows_have_na_unit_columns(v3: dict) -> None:
    checked = 0
    for r in _rows(v3):
        if r["task_type"] not in {"AI_CPU", "COMMUNICATION"}:
            continue
        checked += 1
        for col in ("cube_pct", "dma_pct", "vec_pct", "flops_pct"):
            assert r[col] == "n/a", (r["kernel"], col, r[col])
            assert r["na_reasons"][col] == "no_such_unit"
        assert r["bw_basis"] == "n/a"
        assert r["stream"] in {"aicpu", "comm"}
        assert r["exposed_ms_step"] == 0.0
        assert r["exposed_state"] == "UNVERIFIED"
    assert checked >= 5, f"expected the 3 AI_CPU + 2 COMMUNICATION rows, saw {checked}"


def test_off_the_critical_path_never_gets_a_utilization_number(v3: dict) -> None:
    for r in _rows(v3):
        if r["exposed_ms_step"] <= 0.0:
            assert r["bw_pct"] == "n/a", r["kernel"]
            assert r["bw_pct_1360"] == "n/a", r["kernel"]
            # Off the path AND no unit: the collective/BDP reason is the more specific one.
            assert r["n/a_reason"] in {"not_on_critical_path", "payload_below_reuse_law",
                                       "no_bytes"}, (r["kernel"], r["n/a_reason"])
            assert r["optimizable_ms"] == "n/a"
            assert r["verdict"] == "not_on_critical_path"


def test_collective_payload_below_bdp_is_na_and_computed_from_data(v3: dict) -> None:
    """All COMMUNICATION rows: ``bw_pct == "n/a"`` with the BDP reason, derived not assumed."""
    checked = 0
    for r in _rows(v3):
        if r["task_type"] != "COMMUNICATION":
            continue
        checked += 1
        per_call = r["bytes_step"] / r["calls_step"]
        assert per_call < sem.BANDWIDTH_DELAY_PRODUCT_BYTES, r["kernel"]
        assert r["payload_per_call_bytes"] == pytest.approx(per_call)
        assert r["bw_pct"] == "n/a"
        assert r["n/a_reason"] == "payload_below_reuse_law"
    assert checked >= 2


def test_bdp_is_the_documented_product() -> None:
    assert sem.BANDWIDTH_DELAY_PRODUCT_BYTES == pytest.approx(
        sem.COLLECTIVE_FIXED_US * 1e-6 * sem.COLLECTIVE_BW_GBPS * 1e9)
    assert sem.BANDWIDTH_DELAY_PRODUCT_BYTES / 1e6 == pytest.approx(9.91, abs=0.01)


def test_gated_bandwidth_never_sorts_below_the_relevance_threshold(v3: dict) -> None:
    """A number in ``bw_pct`` means bandwidth was the constraint, so it is >= 10 % of ceiling."""
    for r in _rows(v3):
        for col in ("bw_pct", "bw_pct_1360"):
            v = r[col]
            if isinstance(v, (int, float)):
                assert v >= sem.UTIL_RELEVANT_PCT, (r["kernel"], col, v)
        # The raw measurement survives for audit, whatever the gate decided.
        assert "bw_pct_measured" in r


# --------------------------------------------------------------------------- #
# 4. dual denominator: 1.22 TB/s is not this machine's reachable read ceiling
# --------------------------------------------------------------------------- #
def test_lm_head_bw_pct_1360_proves_the_second_baseline(v3: dict) -> None:
    side = {r["kernel"]: r for r in v3["side_rows"]}
    assert "lm_head" in side, "the floor-test side row is missing"
    lm = side["lm_head"]
    assert lm["in_ledger"] is False
    assert lm["bw_pct"] > 100.0
    assert 0.99 <= lm["bw_pct_1360"] / 100.0 <= 1.00
    assert lm["bw_pct_1360"] == pytest.approx(lm["bw_pct"] * sem.PEAK_BW_TBPS
                                             / sem.PEAK_BW_CEIL_TBPS, rel=1e-9)
    assert abs(lm["bw_pct"] - lm["derived_pct_of_1.22"]) < 0.01
    assert abs(lm["bw_pct_1360"] - lm["derived_pct_of_1.356"]) < 0.01
    # The side row must not leak into the breakdown.
    assert sum(r["ms_step"] for r in _rows(v3)) == pytest.approx(SIGMA_MS, abs=0.01)


# --------------------------------------------------------------------------- #
# 5. verdicts, 是否继续优化, 根因与理由
# --------------------------------------------------------------------------- #
def test_one_verdict_per_row_from_the_enum(v3: dict) -> None:
    for r in _rows(v3):
        assert r["verdict"] in sem.VERDICTS, (r["kernel"], r["verdict"])
        assert r["verdict_reasons"], r["kernel"]
        assert r["verdict"] in r["verdict_reasons"]


def test_reachability_is_one_of_three_values(v3: dict) -> None:
    """Every row has exactly one reachability label, and it is one of the three."""
    assert len(sem.REACHABILITY) == 3
    for r in _rows(v3):
        assert r["reachability"] in sem.REACHABILITY, (r["kernel"], r["reachability"])
        assert r["reachability_code"] in {
            "implementation_limited", "requires_different_batching", "launch_overhead_bound"}
    counts = v3["summary"]["reachability_counts"]
    assert set(counts) == set(sem.REACHABILITY)
    assert sum(counts.values()) == len(_rows(v3))


def test_batch_one_gemm_is_not_cashable_by_a_kernel_change(v3: dict) -> None:
    """MatMulV3: 1 token/call -> must read the whole weight matrix -> not implementation-limited."""
    r = _rows_by_kernel(v3)["aclnnMatmul_MatMulV3Common_MatMulV3"]
    assert r["reachability"] == sem.REACH_BATCH
    assert r["verdict"] == "not_reachable"
    assert r["optimizable_ms"] == "n/a"
    assert r["potential_ms_if_batched"] == pytest.approx(0.7282, abs=0.01)
    text = r["explain"]
    for needle in ("1 个 token", "读完整权重矩阵", "算术强度"):
        assert needle in text, (needle, text[:200])
    assert "0.7282" in text


def test_launch_bound_rows_are_flagged(v3: dict) -> None:
    """RecurrentGatedDeltaRule / Mm_MatMulV3: one call is below the dispatch floor."""
    kernels = (("aclnnRecurrentGatedDeltaRule_RecurrentGatedDeltaRule_"
                "RecurrentGatedDeltaRule"), "aclnnMm_MatMulV3Common_MatMulV3")
    for kernel in kernels:
        r = _rows_by_kernel(v3)[kernel]
        assert r["reachability"] == sem.REACH_LAUNCH, kernel
        assert r["verdict"] == "not_reachable", kernel
        assert r["optimizable_ms"] == "n/a"
        assert 0.0 < (r["launch_overhead_share_pct"] or 0.0) <= 100.0
        assert r["mean_us"] < 3.0 * sem.LAUNCH_FLOOR_US


def test_candidates_sum_counts_only_implementation_limited(v3: dict) -> None:
    cands = v3["summary"]["optimize_candidates"]
    assert cands, "expected the three implementation-limited candidates"
    assert all(_rows_by_kernel(v3)[c["kernel"]]["reachability"] == sem.REACH_IMPL
               for c in cands)
    impl_sum = sum(c["optimizable_ms"] for c in cands)
    assert impl_sum == pytest.approx(1.9936, abs=0.01)
    # The contrast number keeps the two other classes visible without calling them revenue.
    all_sum = v3["summary"]["optimizable_ms_sum_if_all_reachable"]
    assert all_sum == pytest.approx(2.9795, abs=0.01)
    assert all_sum - impl_sum == pytest.approx(0.9859, abs=0.02)


def test_md_candidate_section_excludes_unreachable_rows() -> None:
    if not ART_MD.is_file():
        pytest.skip(f"v3 md not present: {ART_MD}")
    text = ART_MD.read_text()
    head = text.split("## 6. 优化候选", 1)[1].split("### 6.1", 1)[0]
    tail = text.split("### 6.1", 1)[1].split("## 7.", 1)[0]
    kernels = ("aclnnMatmul_MatMulV3Common_MatMulV3",
               ("aclnnRecurrentGatedDeltaRule_RecurrentGatedDeltaRule_"
                "RecurrentGatedDeltaRule"),
               "aclnnMm_MatMulV3Common_MatMulV3")
    for kernel in kernels:
        assert kernel not in head, kernel
        assert kernel in tail, kernel


def test_continue_optimizing_is_yes_or_no_and_matches_the_threshold(v3: dict) -> None:
    yes = {r["kernel"] for r in _rows(v3) if r["continue_optimizing"] == "是"}
    no = {r["kernel"] for r in _rows(v3) if r["continue_optimizing"] == "否"}
    assert all(r["continue_optimizing"] in {"是", "否"} for r in _rows(v3))
    assert yes | no == {r["kernel"] for r in _rows(v3)}
    assert not (yes & no)
    above = {r["kernel"] for r in _rows(v3)
             if isinstance(r["optimizable_ms"], float)
             and r["optimizable_ms"] >= sem.OPTIMIZABLE_MIN_MS}
    assert yes == above, (yes ^ above)
    assert yes == {r["kernel"] for r in _rows(v3) if r["verdict"] == "optimize"}
    # ... and every candidate must be cashable by a kernel change.
    impl = {r["kernel"] for r in _rows(v3) if r["reachability"] == sem.REACH_IMPL}
    assert yes <= impl, yes - impl
    assert len(sem.VERDICTS) == 6
    for legacy in ("optimize", "no_headroom", "not_on_critical_path",
                   "metric_not_applicable", "payload_too_small"):
        assert legacy in sem.VERDICTS


def test_optimizable_is_exposed_times_one_minus_achievable_util(v3: dict) -> None:
    for r in _rows(v3):
        if not isinstance(r["optimizable_ms"], float):
            continue
        assert r["optimizable_ms"] == pytest.approx(
            r["exposed_ms_step"] * (1.0 - r["achievable_util"]), rel=1e-9)
        assert r["achievable_util"] == pytest.approx(
            min(1.0, r["bw_pct_1360"] / 100.0), rel=1e-12)


def test_every_row_has_a_full_sentence_reason(v3: dict) -> None:
    for r in _rows(v3):
        text = r["explain"]
        assert len(text) >= 100, (r["kernel"], len(text))
        assert "每步调用" in text
        assert "。" in text
        assert any(k in text for k in ("继续优化", "不继续", "停在这一步", "停在载荷放大"))


def test_optimize_candidates_are_exactly_the_optimize_verdict(v3: dict) -> None:
    cands = [c["kernel"] for c in v3["summary"]["optimize_candidates"]]
    assert set(cands) == {r["kernel"] for r in _rows(v3) if r["verdict"] == "optimize"}
    assert cands == [r["kernel"] for r in sem.optimize_candidates(_rows(v3))]
    optimizables = [c["optimizable_ms"] for c in v3["summary"]["optimize_candidates"]]
    assert optimizables == sorted(optimizables, reverse=True)
    assert len(cands) == v3["summary"]["verdict_counts"]["optimize"]


# --------------------------------------------------------------------------- #
# 6. the table must explain itself, in industry wording, with no bare marker
# --------------------------------------------------------------------------- #
def test_md_carries_the_reading_declaration() -> None:
    if not ART_MD.is_file():
        pytest.skip(f"v3 md not present: {ART_MD}")
    text = ART_MD.read_text()
    assert sem.READ_DECLARATION in text
    assert "不是墙钟分解" in text
    assert "重叠系数" in text
    assert "设备忙时分解" in text
    assert "带宽时延积" in text


def test_md_has_an_explanation_column_next_to_the_markers() -> None:
    if not ART_MD.is_file():
        pytest.skip(f"v3 md not present: {ART_MD}")
    text = ART_MD.read_text()
    assert "说明（为什么没有优化空间）" in text
    assert "根因与理由" in text
    assert "是否继续优化" in text


def test_no_bare_marker_without_a_sentence_in_the_same_row() -> None:
    if not ART_MD.is_file():
        pytest.skip(f"v3 md not present: {ART_MD}")
    markers = {"n/a", "—", "UNVERIFIED", "-"}
    for header, body in _tables(ART_MD.read_text()):
        explain_cols = [i for i, h in enumerate(header)
                        if "说明" in h or "根因" in h or "理由" in h]
        if not explain_cols:
            assert not any(set(row) & markers for row in body), header
            continue
        for row in body:
            if not (set(row) & markers):
                continue
            assert any(row[i] for i in explain_cols if i < len(row)), (row[:3], header[:3])


def test_no_invented_terms_anywhere() -> None:
    texts = []
    for path in (ART_MD, README):
        if path.is_file():
            texts.append((path.name, path.read_text()))
    if not texts:
        pytest.skip("no rendered text to scan")
    for name, text in texts:
        hits = [t for t in BANNED_TERMS if t in text]
        assert not hits, f"{name} still uses invented terms: {hits}"


def test_md_has_no_bare_dash_cells() -> None:
    if not ART_MD.is_file():
        pytest.skip(f"v3 md not present: {ART_MD}")
    for _, body in _tables(ART_MD.read_text()):
        for row in body:
            assert "—" not in row, row[:3]


def test_v3_rows_keep_every_v2_number(v3: dict) -> None:
    if not V2.is_file():
        pytest.skip(f"v2 table not present: {V2}")
    v2rows = {r["kernel"]: r for r in json.loads(V2.read_text())["rows"]}
    for r in _rows(v3):
        old = v2rows[r["kernel"]]
        for col in ("ms_step", "calls_step", "share_pct", "bytes_step"):
            assert r.get(col) == old.get(col), (r["kernel"], col)
        assert r["owner"] == old["owner"]
        assert r["family"] == old["family"]
    assert len(v2rows) == len(_rows(v3)) == 81


# --------------------------------------------------------------------------- #
# 7. synthetic: the contract holds without the artifact, and on edge cases
# --------------------------------------------------------------------------- #
def _row(kernel: str, task: str, ms: float, calls: float, mean_us: float, p50_us: float,
         bytes_step: float | None = None, flops_step: float | None = None,
         max_us: float = 0.0, **extra: object) -> dict:
    row = {"kernel": kernel, "owner": "vendor", "family": "t", "task_types": [task],
           "ms_step": ms, "calls_step": calls, "mean_us": mean_us, "p50_us": p50_us,
           "max_us": max_us, "bytes_step": bytes_step, "flops_step": flops_step,
           "cube_pct": 1.0, "dma_pct": 2.0, "vec_pct": 3.0}
    row.update(extra)
    return row


def test_stream_classification() -> None:
    assert sem.stream_of(["AI_CORE"]) == "compute"
    assert sem.stream_of(["AI_VECTOR_CORE"]) == "compute"
    assert sem.stream_of(["MIX_AIC"]) == "compute"
    assert sem.stream_of(["MIX_AIV"]) == "compute"
    assert sem.stream_of(["AI_CPU"]) == "aicpu"
    assert sem.stream_of(["COMMUNICATION"]) == "comm"
    assert sem.stream_of([]) == "other"
    assert not sem.has_unit(["AI_CPU"])
    assert not sem.has_unit(["COMMUNICATION"])
    assert sem.has_unit(["AI_VECTOR_CORE"])


def test_exposure_breakdown_on_a_synthetic_capture() -> None:
    rows = [
        _row("a", "AI_CORE", 4.0, 10, 400.0, 400.0, bytes_step=1e9),
        _row("b", "AI_VECTOR_CORE", 4.0, 10, 400.0, 400.0),
        _row("c", "AI_CPU", 2.0, 10, 200.0, 200.0),
        _row("d", "COMMUNICATION", 1.0, 10, 100.0, 100.0),
    ]
    out, led = sem.annotate(rows, tpot_ms=10.0)
    assert led["sigma_ms"] == pytest.approx(11.0)
    assert led["stream_ms"] == {"compute": 8.0, "aicpu": 2.0, "comm": 1.0, "other": 0.0}
    assert led["exposed_ms"]["compute"] == pytest.approx(8.0)
    assert led["overlap_excess_ms"] == pytest.approx(1.0)
    assert led["exposed_upper_bound_ms"]["aicpu+comm"] == pytest.approx(2.0)
    assert [r["exposed_ms_step"] for r in out] == [4.0, 4.0, 0.0, 0.0]
    assert [r["exposed_state"] for r in out] == ["PROVABLE", "PROVABLE", "UNVERIFIED", "UNVERIFIED"]
    assert "stream" not in rows[0] and "exposed_ms_step" not in rows[0]


def test_compute_over_tpot_keeps_the_stream_level_provable() -> None:
    rows = [_row("a", "AI_CORE", 8.0, 1, 8000.0, 8000.0),
            _row("b", "AI_CORE", 8.0, 1, 8000.0, 8000.0)]
    out, led = sem.annotate(rows, tpot_ms=10.0)
    assert led["exposed_ms"]["compute"] == pytest.approx(10.0)
    assert all(r["exposed_state"] == "UNVERIFIED" for r in out)
    assert sum(r["exposed_ms_step"] for r in out) == pytest.approx(10.0)


def test_gate_returns_codes_not_numbers() -> None:
    cpu = _row("cpu", "AI_CPU", 1.0, 1, 1000.0, 1000.0, bytes_step=8192.0,
               bytes_kind="assumed-payload")
    value, why = sem.gate_bw(cpu, exposed=0.0)
    assert value is None and why == "payload_below_reuse_law"
    # Big payload, but off the critical path: still no number.
    gemm = _row("gemm", "AI_CORE", 1.0, 1, 1000.0, 1000.0, bytes_step=1e8)
    assert sem.gate_bw(gemm, exposed=0.0) == (None, "not_on_critical_path")
    # On the path but a tiny payload: bandwidth is not the constraint.
    tiny = _row("tiny", "AI_VECTOR_CORE", 1.0, 1, 1000.0, 1000.0, bytes_step=8192.0)
    assert sem.gate_bw(tiny, exposed=1.0) == (None, "not_bandwidth_bound")
    # On the path with a real payload: a number, and only then.
    big = _row("big", "AI_CORE", 1.0, 1, 1000.0, 1000.0, bytes_step=8e8)
    v, why = sem.gate_bw(big, exposed=1.0)
    assert why is None and isinstance(v, float) and v > 10.0


def test_collective_below_bdp_is_latency_bound_not_bandwidth() -> None:
    row = _row("ar", "COMMUNICATION", 1.0, 1, 1000.0, 1000.0, bytes_step=8192.0)
    out, _ = sem.annotate([row], tpot_ms=10.0)
    got = out[0]
    assert got["bw_pct"] == "n/a"
    assert got["n/a_reason"] == "payload_below_reuse_law"
    assert got["verdict"] == "not_on_critical_path"
    assert got["continue_optimizing"] == "否"
    assert "带宽时延积" in got["explain"]


def test_double_baseline_and_tail_math() -> None:
    r = _row("g", "AI_CORE", 2.1941670275590615, 242.0, 9.07, 4.19, bytes_step=1987865552.0)
    out, _ = sem.annotate([r], tpot_ms=TPOT_MS)
    got = out[0]
    assert got["bw_pct"] == pytest.approx(100 * 1987865552.0
                                         / (2.1941670275590615e-3 * 1.22e12), rel=1e-9)
    assert got["bw_pct_1360"] == pytest.approx(got["bw_pct"] * 1.22 / 1.356, rel=1e-9)
    assert got["bw_basis"] == "dual-peak"
    assert got["mean_over_p50"] == pytest.approx(9.07 / 4.19)
    assert got["tail_ms_step"] == pytest.approx(2.1941670275590615 - 242.0 * 4.19 / 1000.0)
    assert got["tail_share_pct"] == pytest.approx(
        100 * got["tail_ms_step"] / 2.1941670275590615)


def test_na_is_not_zero_and_a_measured_zero_is_kept() -> None:
    rows = [_row("cpu", "AI_CPU", 1.0, 1, 1000.0, 1000.0, bytes_step=8192.0),
            _row("vec", "AI_VECTOR_CORE", 1.0, 1, 1000.0, 1000.0, bytes_step=8e8)]
    out, _ = sem.annotate(rows, tpot_ms=10.0)
    cpu, vec = {r["kernel"]: r for r in out}["cpu"], {r["kernel"]: r for r in out}["vec"]
    assert cpu["cube_pct"] == cpu["dma_pct"] == cpu["vec_pct"] == "n/a"
    assert cpu["na_reasons"]["cube_pct"] == "no_such_unit"
    assert cpu["n/a_reason_detail"] == sem.NA_REASON_LEGACY
    assert vec["cube_pct"] == 1.0 and vec["dma_pct"] == 2.0 and vec["vec_pct"] == 3.0


def test_reachability_synthetic() -> None:
    gemm = _row("g", "AI_CORE", 2.0, 100, 20.0, 20.0, bytes_step=8e8)  # 8 MB/call, 66 % of ceiling
    assert sem.reachability_of({**gemm, "family": "dense GEMM",
                                "bw_pct_1360_measured": 66.0})[1] == "requires_different_batching"
    assert sem.reachability_of({**gemm, "family": "MoE grouped GEMM",
                                "bw_pct_1360_measured": 39.0})[1] == "implementation_limited"
    tiny = _row("t", "AI_CORE", 1.0, 100, 3.0, 3.0, bytes_step=1e6)  # 10 KB/call
    assert sem.reachability_of({**tiny, "family": "dense GEMM",
                                "bw_pct_1360_measured": 5.0})[1] == "launch_overhead_bound"


def test_unreachable_rows_are_not_candidates() -> None:
    gemm = _row("g", "AI_CORE", 2.0, 100, 20.0, 20.0, bytes_step=1.6e9)  # ~59 % of ceiling
    rows = [{**gemm, "family": "dense GEMM"}]
    out, _ = sem.annotate(rows, tpot_ms=10.0)
    got = out[0]
    assert got["reachability"] == sem.REACH_BATCH
    assert got["optimizable_ms"] == "n/a"
    assert got["verdict"] in {"not_reachable", "no_headroom"}
    assert sem.optimize_candidates(out) == []
    assert got["continue_optimizing"] == "否"


def test_tail_rows_sorted_and_threshold() -> None:
    rows = [_row("flat", "AI_CORE", 1.0, 10, 100.0, 100.0),
            _row("mid", "AI_CORE", 2.0, 10, 150.0, 100.0),   # ratio 1.5 -> included
            _row("bad", "COMMUNICATION", 3.0, 10, 400.0, 100.0)]  # ratio 4, tail 2.0
    out, _ = sem.annotate(rows, tpot_ms=10.0)
    tails = sem.tail_rows(out)
    assert [r["kernel"] for r in tails] == ["bad", "mid"]
    assert tails[0]["tail_ms_step"] == pytest.approx(2.0)
    assert tails[1]["mean_over_p50"] == pytest.approx(1.5)


def test_verdict_precedence_on_synthetic_rows() -> None:
    # No unit and off the path: exposure wins (that is the HcclLaunch lesson).
    cpu = _row("cpu", "AI_CPU", 1.0, 1, 1000.0, 1000.0, bytes_step=8192.0)
    # No bytes at all, but on the path with a unit: no metric.
    nob = _row("nob", "AI_VECTOR_CORE", 1.0, 1, 1000.0, 1000.0, bytes_step=None)
    # Huge headroom on the path: optimize.
    hot = _row("hot", "AI_CORE", 2.0, 1, 2000.0, 2000.0, bytes_step=2e8)
    out, _ = sem.annotate([cpu, nob, hot], tpot_ms=10.0)
    got = {r["kernel"]: r for r in out}
    assert got["cpu"]["verdict"] == "not_on_critical_path"
    assert got["nob"]["verdict"] == "metric_not_applicable"
    assert got["hot"]["verdict"] in {"optimize", "no_headroom"}
    assert got["hot"]["continue_optimizing"] == (
        "是" if got["hot"]["verdict"] == "optimize" else "否")


def test_tpot_is_required() -> None:
    with pytest.raises(SystemExit):
        sem.upgrade({"meta": {}, "rows": []})


def test_md_renders_without_artifact(tmp_path: Path) -> None:
    payload = {"meta": {"unprofiled_tpot_ms": 10.0, "stamp": "synthetic"}, "rows": [
        _row("g", "AI_CORE", 2.0, 10, 200.0, 100.0, bytes_step=2e8),
        _row("c", "AI_CPU", 1.0, 10, 100.0, 100.0, bytes_step=8192.0),
    ]}
    out = sem.upgrade(payload)
    md = sem.render_md(out)
    assert sem.READ_DECLARATION in md
    assert "说明（为什么没有优化空间）" in md
    (tmp_path / "t.md").write_text(md)
    _header, body = _tables(md)[0] if _tables(md) else ([], [])
    assert body, "expected at least one table"
    assert re.search(r"\| \d+ \|", md)
