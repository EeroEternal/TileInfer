"""Decode-band MoE ``down`` GMM replacement (P3): one Triton kernel per slot block.

What it replaces
----------------
``AscendUnquantizedFusedMoEMethod.apply_gmm2``'s single ``torch_npu.npu_grouped_matmul``
(``vllm_ascend/ops/fused_moe/routed_experts.py:294``): the routed-experts down projection,
``[S, K] @ [E, K, N]`` with ``counts`` (``group_list_type=1``), S = slot count.

At decode (S=8, 8 distinct experts, 1 row each) the vendor operator costs 20.274 us/call and
40 calls/step make it 0.812 ms of a 9.98 ms step.  Its floor with zero groups is 15.473 us
(76% fixed scalar cost), so the winning shape is not "a faster GEMM" but "no scalar prologue".

What this module does
---------------------
Grid = ``S * NS`` programs (rank among **active** experts x column block).  Each program
decodes its own ``(expert, row_start, row_count)`` from the real ``counts[256]`` device tensor
with **one** 256-wide packed scan (``act*64 + count``) and then streams ``K x BN`` of that
expert's weight with ``tl.dot`` over a padded 16-row tile.

Measured (G0, cold, one ACL graph holding 20 calls, /20, median of 5): 11.255 us/call at
P=16/NS=2/BN=1024 = 55.0% of the 1,360 GB/s peak, versus 20.274 us/call for the vendor at the
same shape.  ``P=64`` (NS=8/BN=256) is *slower* with the real decode (13.2-14.2 us) because the
256-wide scan is per-program and there are 4x more programs: the grid was chosen by delta, not
by bandwidth (``P3_G0.md`` section 0, plan section 10).

Two grid shapes, both compile-time constants (no device value ever reaches a branch, plan 7.3):

===============  ======  ====  ====  =======  ======  ==========================
band (static S)  BN      NS    BK    ROUNDS   P       why
===============  ======  ====  ====  =======  ======  ==========================
S <= 16          1024    2     64    1        2S      c=1 main case, S=8 -> P=16
16 < S <= 32     512     4     64    2        4S      worst case M=32 = 2 row tiles
===============  ======  ====  ====  =======  ======  ==========================

UB budget (Ascend950 UB = 256 KiB, ``triton/backends/ascend/utils.py:802``): main 234 KiB,
wide 178 KiB; ``num_stages=1`` because a second 128 KiB w stage does not fit (plan section 10.1).

Layering: L4 (``providers/``) - torch + triton only, never vllm/vllm-ascend.  The bridge
(``bridge/qwen4_moe_down.py``) owns the vendor method swap and the counters dump.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

try:  # a CPU-only box has no triton, and must still be able to import the contract
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
    _TRITON_ERROR = ""
except Exception as exc:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False
    _TRITON_ERROR = f"{type(exc).__name__}: {exc}"

#: Measured, not assumed: 1 stage 13.833 us, 2 stages **11.353**, 3 stages 11.358 (clamped to
#: the same pipeline).  The naive "128 KiB per stage cannot fit" arithmetic over-counts - the
#: MTE2 pipeline splits the tile - so the shipped depth is 2 (P3_IMPL.md, G1/stages).
NUM_STAGES = 2

E = 256          # experts (Qwen4-35B-A3B), == len(counts)
K = 256          # down-proj in-dim per rank (moe_intermediate 512 / TP 2)
N = 2048         # down-proj out-dim == hidden
PER_E = K * N    # 1 MiB bf16 per expert, contiguous ND (G3: stride (524288, 2048, 1))

#: Static band: ``S = x.shape[0]``.  Both branches are compile-time constants, so the band
#: rule cannot produce a SymInt guard (plan 5.4/7.3).
#:
#: **Data-driven narrowing** (plan 10.3, P3_IMPL.md G1): the design shipped ``S <= 32`` on a
#: cost model that predates G0's delta and the real kernel.  Measured (num_stages=2): ours wins
#: only at S=8 (11.389 vs 18.460 us); S=16 is a **tie** (21.073 vs 21.012, 1.001x) and S=32
#: loses 14.4 us (the wide branch streams its weight twice).  So the shipped band is **8**,
#: and everything above delegates.
BAND_MAIN_S = 8
BAND_WIDE_S = 8

#: bf16 significand bits: ulp(x) = 2**(floor(log2|x|) - 7)
_BF16_MANT = 7

_COUNTERS: Dict[str, int] = {
    "ours_calls": 0,
    #: Every call whose bytes were produced by the vendor operator instead of ours.  The
    #: ``fallback_*`` counters are the *reasons*; this is the total, so they must satisfy
    #: ``delegated_calls == fallback_shape + fallback_disabled + fallback_probe
    #: + fallback_capture + kernel_errors`` (the last one returns the vendor result too).
    #: Kept as two numbers on purpose: the C4 c=8 criterion asks "did the vendor serve the
    #: whole call" (this one), while a diagnosis asks "why" (the reasons).  They are *not*
    #: the same on every path - ``kernel_errors`` and ``retired`` delegate without being
    #: shape/shape-band events, and the probe path delegates exactly once.
    "delegated_calls": 0,
    "fallback_shape": 0,
    "fallback_disabled": 0,
    "fallback_probe": 0,
    "kernel_errors": 0,
    "fallback_capture": 0,
    "probe_calls": 0,
    "probe_failed": 0,
    "probe_inconclusive": 0,
    "retired": 0,
}

_ENABLED = False          # frozen by the bridge's install(); the provider never reads env
_PROBED = False
_PROBE_ACTIVE = False
_CAPTURE_SAFE = False
_RETIRED_REASON = ""
_CONSECUTIVE_FAILURES = 0
_PROBE_INFO: Dict[str, Any] = {}

_VENDOR_READY = False


def available() -> Tuple[bool, str]:
    if not _TRITON_AVAILABLE:
        return False, f"triton not importable: {_TRITON_ERROR}"
    try:
        import torch_npu  # noqa: F401
    except Exception as exc:  # pragma: no cover
        return False, f"torch_npu not importable: {type(exc).__name__}: {exc}"
    return True, "ok"


def configure(enabled: bool) -> None:
    global _ENABLED
    _ENABLED = bool(enabled)


# --------------------------------------------------------------------------- #
# kernels
# --------------------------------------------------------------------------- #
if _TRITON_AVAILABLE:

    @triton.jit
    def _decode_pack(CNT, e, NE: tl.constexpr):
        """``counts[NE]`` int64 -> (expert_id, row_start, row_count, total) of active rank ``e``.

        One 256-wide scan: pack (active flag, count) as ``act*64 + count`` (count < 64 always
        holds for S <= 32) so a single ``cumsum`` yields both the exclusive active rank (high
        part) and the exclusive row prefix sum (low part).  G0 measured this at 1.744 us on
        P=16 versus 2.088 us for the two-scan version and 4.909 us at P=64.

        ``c > 0`` in the hit condition is **load bearing**: an inactive lane's exclusive rank
        also equals ``e``, so ``rank == e`` alone sums every inactive lane's index into
        ``eid`` (G0 measured 946), and ``eid * PER_E`` then walks off the weight tensor into
        an aicore trap whose stack does not name this line (G0 section 5, pitfall 1).
        """
        idx = tl.arange(0, NE)
        c = tl.load(CNT + idx).to(tl.int32)
        act = tl.where(c > 0, 1, 0)
        v = act * 64 + c
        p = tl.cumsum(v, 0) - v
        rank = p // 64
        exc = p % 64
        hit = (rank == e) & (c > 0)
        eid = tl.sum(tl.where(hit, idx, 0))
        row0 = tl.sum(tl.where(hit, exc, 0))
        cnt = tl.sum(tl.where(hit, c, 0))
        total = tl.sum(c)
        return eid, row0, cnt, total

    @triton.jit
    def _dot_round(W, X, base, xr, rm, s, acc, K: tl.constexpr, N: tl.constexpr,
                   BN: tl.constexpr, BK: tl.constexpr):
        """One 16-row tile of one expert: K loop, ``tl.dot`` (M padded to 16), fp32 acc."""
        n = tl.arange(0, BN)
        for kk in range(0, K, BK):
            k_ = kk + tl.arange(0, BK)
            w = tl.load(W + base + k_[:, None] * N + n[None, :])
            xv = tl.load(X + xr[:, None] * K + k_[None, :], mask=rm[:, None], other=0.0)
            acc = tl.dot(xv, w, acc)
        return acc

    @triton.jit
    def _zero_pad_rows(OUT, total, S: tl.constexpr, s, e, N: tl.constexpr, BN: tl.constexpr,
                       ROUNDS: tl.constexpr, PC: tl.constexpr):
        """Write 0 to the graph padding rows ``[total, S)`` (plan 7.2: no NaN, D-determinism).

        All-zero ``counts`` (and every in-band decode where ``total == S``) makes the mask
        uniformly false, so this costs no DMA; the vendor leaves these rows as uninitialised
        memory, which is why the op-level bitwise criterion only compares ``[0, total)``.

        Tiles are ``PC`` columns wide on purpose: a single ``[S, BN]`` zero tile would add
        32 KiB to an UB budget that is already at 91% (plan 10.1).
        """
        rr = tl.arange(0, 16)
        for r in tl.static_range(ROUNDS):
            pr = total + r * 16 + rr
            for c0 in tl.static_range(BN // PC):
                pn = c0 * PC + tl.arange(0, PC)
                pm = (pr[:, None] < S) & (e == 0)
                tl.store(OUT + pr[:, None] * N + s * BN + pn[None, :],
                         tl.zeros([16, PC], tl.bfloat16), mask=pm)

    @triton.jit
    def _moe_down_main(W, X, CNT, OUT, NS: tl.constexpr, PER_E: tl.constexpr,
                       K: tl.constexpr, N: tl.constexpr, NE: tl.constexpr,
                       BN: tl.constexpr, BK: tl.constexpr, S: tl.constexpr,
                       PAD_COLS: tl.constexpr):
        """S <= 16: one 16-row tile per active expert (M can never exceed S here)."""
        pid = tl.program_id(0)
        e = pid // NS
        s = pid % NS
        eid, row0, cnt, total = _decode_pack(CNT, e, NE)
        base = eid.to(tl.int64) * PER_E + s * BN
        rr = tl.arange(0, 16)
        rm = rr < cnt                          # cnt == 0 -> nothing read, nothing written
        xr = tl.minimum(row0 + rr, S - 1)      # keep addresses legal; rm kills the values
        acc = tl.zeros([16, BN], dtype=tl.float32)
        acc = _dot_round(W, X, base, xr, rm, s, acc, K, N, BN, BK)
        n = tl.arange(0, BN)
        tl.store(OUT + xr[:, None] * N + s * BN + n[None, :], acc.to(tl.bfloat16),
                 mask=rm[:, None])
        _zero_pad_rows(OUT, total, S, s, e, N, BN, 1, PAD_COLS)

    @triton.jit
    def _moe_down_wide(W, X, CNT, OUT, NS: tl.constexpr, PER_E: tl.constexpr,
                       K: tl.constexpr, N: tl.constexpr, NE: tl.constexpr,
                       BN: tl.constexpr, BK: tl.constexpr, S: tl.constexpr,
                       PAD_COLS: tl.constexpr):
        """16 < S <= 32: at most two 16-row tiles (worst case: every slot in one expert).

        The round loop is **outside** the K loop on purpose: two live [16, BN] accumulators do
        not fit the UB budget at BN=1024 (plan 10.1).  The price - an expert with cnt > 16 has
        its weight tile streamed twice - is why this branch uses BN=512 and why the band stops
        at 32 (plan 10.3).
        """
        pid = tl.program_id(0)
        e = pid // NS
        s = pid % NS
        eid, row0, cnt, total = _decode_pack(CNT, e, NE)
        base = eid.to(tl.int64) * PER_E + s * BN
        rr = tl.arange(0, 16)
        n = tl.arange(0, BN)

        rm0 = rr < cnt
        xr0 = tl.minimum(row0 + rr, S - 1)
        acc0 = _dot_round(W, X, base, xr0, rm0, s, tl.zeros([16, BN], tl.float32),
                          K, N, BN, BK)
        tl.store(OUT + xr0[:, None] * N + s * BN + n[None, :], acc0.to(tl.bfloat16),
                 mask=rm0[:, None])

        rm1 = (16 + rr) < cnt
        xr1 = tl.minimum(row0 + 16 + rr, S - 1)
        acc1 = _dot_round(W, X, base, xr1, rm1, s, tl.zeros([16, BN], tl.float32),
                          K, N, BN, BK)
        tl.store(OUT + xr1[:, None] * N + s * BN + n[None, :], acc1.to(tl.bfloat16),
                 mask=rm1[:, None])
        _zero_pad_rows(OUT, total, S, s, e, N, BN, 2, PAD_COLS)


# --------------------------------------------------------------------------- #
# static plan (never reads a device value)
# --------------------------------------------------------------------------- #
def band_for(s: int) -> Dict[str, Any]:
    """The two grid shapes (plan 10.1).  ``s`` must already be inside the band.

    The shape key is ``s <= 16`` (one 16-row tile), **not** the shipped band constant: the
    grid shapes are a property of the math, the band is a property of the measurement.

    Pure integer function: this is what makes the band rule CPU-testable and what keeps the
    trace face free of SymInt guards (the caller passes ``int(x.shape[0])`` from the op body).
    """
    if s <= 16:      # one 16-row tile is enough iff at most 16 slots exist
        bn, ns, bk, krn = 1024, 2, 64, "main"
    else:
        bn, ns, bk, krn = 512, 4, 64, "wide"
    return {"S": s, "BN": bn, "NS": ns, "BK": bk, "kernel": krn, "P": s * ns}


def plan(x: torch.Tensor, w: torch.Tensor, counts: torch.Tensor) -> Optional[Dict[str, Any]]:
    """The band gate.  ``None`` means "delegate to the vendor", never "raise" (plan 8.2).

    Everything here is a Python-level static property of the tensors (shape / dtype /
    contiguity / device type).  ``S`` is ``x.shape[0]``: a real int in eager and a SymInt only
    under tracing, where this function runs inside the opaque op body, not on the trace face.
    """
    if x.ndim != 2 or w.ndim != 3 or counts.ndim != 1:
        return None
    s = int(x.shape[0])
    if s <= 0 or s > BAND_WIDE_S:
        return None
    if w.shape[0] != E or w.shape[1] != K or w.shape[2] != N:
        return None
    if int(x.shape[1]) != K or int(counts.shape[0]) != E:
        return None
    if x.dtype is not torch.bfloat16 or w.dtype is not torch.bfloat16:
        return None
    if counts.dtype not in (torch.int64, torch.int32):
        return None
    if x.device.type != "npu":
        return None
    if not (x.is_contiguous() and w.is_contiguous() and counts.is_contiguous()):
        return None
    if getattr(w, "storage_offset", lambda: 0)() != 0:
        return None
    return band_for(s)


# --------------------------------------------------------------------------- #
# vendor delegation (used for every out-of-band shape, in the op body)
# --------------------------------------------------------------------------- #
def vendor_grouped_matmul(x: torch.Tensor, w: torch.Tensor, counts: torch.Tensor,
                          bias: Optional[torch.Tensor] = None,
                          group_list_type: int = 1) -> torch.Tensor:
    """The operator this module replaces, called with ``apply_gmm2``'s own arguments."""
    import torch_npu

    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[w] if not isinstance(w, list) else w,
        bias=[bias.to(dtype=torch.float32)] if bias is not None else None,
        split_item=2,
        group_list_type=int(group_list_type),
        group_type=0,
        group_list=counts,
    )[0]


def launch(x: torch.Tensor, w: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Run the band kernel described by :func:`plan`.  Caller has already checked the plan."""
    p = plan(x, w, counts)
    if p is None:  # pragma: no cover - callers check first
        raise ValueError("launch() called outside the band")
    s = p["S"]
    out = torch.empty((s, N), dtype=torch.bfloat16, device=x.device)
    knobs = dict(NS=p["NS"], PER_E=PER_E, K=K, N=N, NE=E, BN=p["BN"], BK=p["BK"], S=s,
                 PAD_COLS=256, num_stages=NUM_STAGES)
    if p["kernel"] == "main":
        _moe_down_main[(p["P"],)](w, x, counts, out, **knobs)
    else:
        _moe_down_wide[(p["P"],)](w, x, counts, out, **knobs)
    return out


# --------------------------------------------------------------------------- #
# runtime probe (plan 8.3): one comparison against the vendor on a real input
# --------------------------------------------------------------------------- #
def _ulp_ratio(ref: torch.Tensor, got: torch.Tensor) -> Dict[str, float]:
    a = ref.detach().to(torch.float64)
    b = got.detach().to(torch.float64)
    ulp = torch.pow(2.0, torch.floor(torch.log2(a.abs().clamp_min(1e-300))) - _BF16_MANT)
    err = (a - b).abs() / ulp
    cos = torch.nn.functional.cosine_similarity(
        torch.nan_to_num(a).flatten().view(1, -1), torch.nan_to_num(b).flatten().view(1, -1))
    return {"cosine": float(cos), "max_ulp": float(err.max()),
            "p999_ulp": float(torch.quantile(err.flatten(), 0.999))}


def probe(x: torch.Tensor, w: torch.Tensor, counts: torch.Tensor,
          eager: torch.Tensor) -> Dict[str, Any]:
    """Compare ``eager`` (ours) with the vendor on the same tensors; set ``_CAPTURE_SAFE``.

    Degenerate inputs are **inconclusive**, not failures: vLLM's profiling / warmup run
    executes the model on all-zero dummy data, and judging "failed" there would retire the
    replacement in every process that ever starts a server (P1's lesson, plan 8.4).
    """
    global _PROBED, _CAPTURE_SAFE, _PROBE_ACTIVE, _CONSECUTIVE_FAILURES, _PROBE_INFO
    info: Dict[str, Any] = {"S": int(x.shape[0]), "rows_compared": None}
    if _CONSECUTIVE_FAILURES >= 5:
        info["verdict"] = "retired"
        _PROBE_INFO = info
        return info
    ref = vendor_grouped_matmul(x, w, counts)
    _COUNTERS["probe_calls"] += 1
    # Compare only the rows that carry an expert ([0, sum(counts))).  The graph padding rows
    # are unwritten by the vendor and zeroed by us on purpose (plan 7.5), so including them
    # made every probe of a partially filled batch "fail" - measured: 2 pad rows / 8 turned
    # `verdict=failed` and delegated the whole feature to the vendor (P3_IMPL.md, G1 pad case).
    total = int(counts.sum().item())            # probe only: never on the hot path
    if total <= 0:
        _COUNTERS["probe_inconclusive"] += 1
        info.update(verdict="inconclusive", reason="counts sum to 0: no row carries an expert")
        _PROBE_INFO = info
        return info
    if float(x.abs().max()) == 0.0 or float(ref[:total].abs().max()) == 0.0:
        _COUNTERS["probe_inconclusive"] += 1
        info.update(verdict="inconclusive", reason="all-zero input or reference")
        _PROBE_INFO = info
        return info
    info["rows_compared"] = total
    m = _ulp_ratio(ref[:total], eager[:total])
    ok = m["cosine"] >= 0.9999 and m["max_ulp"] <= 8.0
    info.update(m, verdict="ok" if ok else "failed")
    _PROBE_INFO = info
    if not ok:
        _CONSECUTIVE_FAILURES += 1
        _COUNTERS["probe_failed"] += 1
        return info

    # capture self-test: the op must be replayable bit-identically or capture keeps the vendor
    cap: Dict[str, Any] = {}
    try:
        from torch_npu.npu.graphs import NPUGraph

        holder: Dict[str, torch.Tensor] = {}
        _PROBE_ACTIVE = True
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            holder["out"] = _run(x, w, counts, probing=True)
        torch.npu.current_stream().wait_stream(stream)
        torch.npu.synchronize()
        g = NPUGraph()
        with torch.npu.stream(stream):
            g.capture_begin()
            holder["out"] = _run(x, w, counts, probing=True)
            g.capture_end()
        torch.npu.synchronize()
        g.replay()
        torch.npu.synchronize()
        equal = bool(torch.equal(holder["out"][:total], eager[:total]))
        cap = {"capture_ok": True, "replay_equals_eager": equal}
        _CAPTURE_SAFE = equal
    except Exception as exc:  # noqa: BLE001 - a probe failure must never break the model
        cap = {"capture_ok": False, "error": f"{type(exc).__name__}: {exc}"}
        _CAPTURE_SAFE = False
    finally:
        _PROBE_ACTIVE = False
    info["capture"] = cap
    _PROBED = True
    _CONSECUTIVE_FAILURES = 0
    _PROBE_INFO = info
    return info


# --------------------------------------------------------------------------- #
# the single entry point every call goes through (this is the op body)
# --------------------------------------------------------------------------- #
def _is_capturing() -> bool:
    """``True`` while an NPUGraph is being recorded.

    Only ever called from the op body - never from the trace face, where this builtin is a
    dynamo skip that aborts capture at startup (plan 7.3, P1's incident).  Same helper, same
    placement as ``bridge/qwen4_hc.py``.
    """
    try:
        return bool(torch.npu.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 - no NPU / older torch_npu: assume not capturing
        return False


def _delegate(x: torch.Tensor, w: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Hand the whole call to the vendor.  **The only place** ``delegated_calls`` moves."""
    _COUNTERS["delegated_calls"] += 1
    return vendor_grouped_matmul(x, w, counts)


def _run(x: torch.Tensor, w: torch.Tensor, counts: torch.Tensor,
         probing: bool = False) -> torch.Tensor:
    """Band dispatch + three-layer fail-closed (plan 8.2).  No device value in any branch.

    ``probing=True`` is the capture self-test's own path: launch our kernel, no probe, no
    counters - otherwise the probe would recurse into itself.
    """
    global _PROBED, _CAPTURE_SAFE
    if probing:
        return launch(x, w, counts)
    p = plan(x, w, counts)
    if not _ENABLED:
        _COUNTERS["fallback_disabled"] += 1
        return _delegate(x, w, counts)
    if p is None:
        _COUNTERS["fallback_shape"] += 1
        return _delegate(x, w, counts)
    if _RETIRED_REASON:
        _COUNTERS["fallback_probe"] += 1
        return _delegate(x, w, counts)

    capturing = _is_capturing()
    if not _PROBED:
        if capturing:
            # Layer 3: a capture that starts before the first real execution must not freeze an
            # unproven decision.  Record the vendor (refuse ours), do not retire: a later eager
            # call can still prove the op.
            _COUNTERS["fallback_capture"] += 1
            return _delegate(x, w, counts)
        first = launch(x, w, counts)          # one extra call, exactly once per process
        info = probe(x, w, counts, first)
        if _CONSECUTIVE_FAILURES >= 5:
            retire(f"probe failed {_CONSECUTIVE_FAILURES} consecutive times: {info}")
        if info.get("verdict") != "ok":
            _COUNTERS["fallback_probe"] += 1
            return _delegate(x, w, counts)
        _COUNTERS["ours_calls"] += 1
        return first
    if capturing and not (_CAPTURE_SAFE or _PROBE_ACTIVE):
        _COUNTERS["fallback_capture"] += 1
        return _delegate(x, w, counts)
    _COUNTERS["ours_calls"] += 1
    try:
        return launch(x, w, counts)
    except Exception as exc:  # noqa: BLE001 - one call must not take the process down
        _COUNTERS["kernel_errors"] += 1
        retire(f"kernel raised {type(exc).__name__}: {exc}")
        return _delegate(x, w, counts)


def serve(x: torch.Tensor, w: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Public body: band dispatch + fail-closed fallbacks, all inside the opaque op."""
    return _run(x, w, counts)


def retire(reason: str) -> None:
    global _RETIRED_REASON
    if not _RETIRED_REASON:
        _RETIRED_REASON = reason
        _COUNTERS["retired"] = 1


def metrics() -> Dict[str, Any]:
    return {
        "mode": "ours" if (_ENABLED and not _RETIRED_REASON) else "vendor",
        "enabled": _ENABLED,
        "probed": _PROBED,
        "capture_safe": _CAPTURE_SAFE,
        "retired_reason": _RETIRED_REASON,
        "band": {"main_s": BAND_MAIN_S, "wide_s": BAND_WIDE_S},
        "probe": _PROBE_INFO,
        **{k: v for k, v in _COUNTERS.items()},
    }


def reset_for_tests() -> None:
    global _ENABLED, _PROBED, _CAPTURE_SAFE, _PROBE_ACTIVE, _RETIRED_REASON
    global _CONSECUTIVE_FAILURES, _PROBE_INFO, _VENDOR_READY
    _ENABLED = False
    _PROBED = False
    _CAPTURE_SAFE = False
    _PROBE_ACTIVE = False
    _RETIRED_REASON = ""
    _CONSECUTIVE_FAILURES = 0
    _PROBE_INFO = {}
    _VENDOR_READY = False
    for key in list(_COUNTERS):
        _COUNTERS[key] = 0


__all__ = [
    "E", "K", "N", "PER_E", "BAND_MAIN_S", "BAND_WIDE_S",
    "available", "configure", "band_for", "plan", "launch", "serve", "probe", "retire",
    "vendor_grouped_matmul", "metrics", "reset_for_tests",
]
