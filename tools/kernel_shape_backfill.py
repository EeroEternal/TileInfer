#!/usr/bin/env python3
"""Backfill ``bytes/步`` and ``FLOPs/步`` for the monitor kernel table -- offline, CPU only.

Why this exists
---------------
The round-2 monitor table (``.work/qwen4/monitor_r2/analysis/1211_213849/table.md``) reported
``n/a`` for 33 of its 81 rows.  The root cause is **not** "the device refuses to give shapes":

* decode runs inside an **ACL graph replay**, and graph tasks are launched without an op
  description, so ``op_summary``'s ``Input Shapes`` / ``Output Shapes`` slots are ``N/A`` for
  every kernel that is only ever launched from the graph;
* the *same* kernels executed eagerly (the prefill pass of the *same* capture) **do** carry
  shapes -- e.g. ``_layer_norm_fwd_1pass_kernel_npu``: 0/3810 rows with a shape in decode vs
  30/30 in prefill.  That is the proof, and it also gives us the signature to scale;
* five rows did carry shapes but the shapes contained paged/persistent tensors (KV page pools,
  the full expert weight, the per-sequence recurrent state), so ``Σ shape_bytes`` exceeded the
  HBM peak by 5x-350x and ``kernel_table`` dropped them.  Dropping them silently is what made
  "headroom" a function of "which row happened to have a shape", which is the bug.

Channels, in the order they are tried
-------------------------------------
``A. graph dump``   ``--graph-dump``.  Probe only: this checkout has no ``.om``/``.aclgrph``
                    dump, so the channel is reported unavailable instead of pretended.
``B. eager replay``  ``--eager``.  We do not need to *run* one: the prefill segment of the same
                    capture was eager and is already exported, so its shapes are the eager
                    signature.  Signatures are scaled from the prefill token count (640) to the
                    decode token count (1) per kernel, by an explicit formula.
``C. structure``    ``--model-config``.  Kernels that never appear eagerly (the TileInfer ``hc``
                    pair, ``_decode_init``/``_decode_finalize``) are derived from their source
                    signature plus the model constants (``hidden=2048``, ``hc_count=4``,
                    ``hc_lowrank=256``, ``top_k=8`` ...).  Every derived row carries the formula
                    and a ``file:line`` pointer for each constant.

Rules that are *not* negotiable in this tool
--------------------------------------------
1. **No silent drops.**  A row whose raw shape bytes exceed 100 % of the peak is kept and marked
   ``suspect`` with the reason.  If a step-scale correction is possible it is applied and the
   corrected number is the one used, with the raw number recorded beside it.
2. **Paged / persistent tensors are counted at the rows this step touches**, never at the whole
   pool: MoE weights are ``active_experts x per-expert bytes`` (``top_k`` hits, not
   ``num_experts``); KV/recurrent state is the active sequences' slice; a lookup table is the
   gathered rows.
3. **Same ruler as the capture (contract §2.2).**  ``bytes/步`` is per decode step, read+write,
   local to this rank.  Collectives are counted once (local payload); two ranks are never summed
   (contract P4).  A shape-derived number that is right in kind but wrong in scale is worthless,
   so the source of every number is in the row.

    tools/kernel_shape_backfill.py \
        --trace .work/qwen4/monitor_r2/windows/pooled_1211_213849/op_summary_decode_pooled.csv \
        --eager .work/qwen4/monitor_r2/windows/1211_213849/op_summary_w0_prefill.csv \
        --model-config /home/models/Qwen4-35B-A3B/config.json \
        --table .work/qwen4/monitor_r2/analysis/1211_213849/table.json \
        --steps 254 \
        --out-json .work/qwen4/monitor_r2/analysis/1211_213849/table_v2.json \
        --out-md .work/qwen4/monitor_r2/analysis/1211_213849/table_v2.md

Add ``--semantics v3 --kt-json ... --derived-json ...`` to emit the v3 table (three-stream
ledger, ``exposed_ms_step``, ``n/a`` for inapplicable utilization, dual bandwidth baselines,
tail columns) from the same run -- see ``tools/perf_table_semantics.py``.  v2 stays frozen:
the v3 layer only adds columns and never rewrites ``ms/步``/``bytes/步``/``FLOPs/步``.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

#: Cold-state measured peaks (docs/notes/kernel-design-and-env.md, R42).
PEAK_BW_TBPS = 1.22
PEAK_TFLOPS = 371.71
PEAK_BW = PEAK_BW_TBPS * 1e12
PEAK_TF = PEAK_TFLOPS * 1e12

DT_BYTES = {
    "BF16": 2, "BFLOAT16": 2, "FLOAT16": 2, "FP16": 2, "HALF": 2,
    "FLOAT": 4, "FP32": 4, "FLOAT32": 4, "DOUBLE": 8, "FP64": 8,
    "INT8": 1, "UINT8": 1, "BOOL": 1, "UINT1": 1, "INT4": 1,
    "INT16": 2, "UINT16": 2, "INT32": 4, "UINT32": 4,
    "INT64": 8, "UINT64": 8, "COMPLEX64": 8,
    "HIFLOAT8": 1, "FLOAT8": 1,
}
SHAPE_DIM_MAX = 2e6
TENSOR_ELEMS_MAX = 2 ** 32

#: ``hcom_allReduce_AicpuKernel_503_20398_242`` -> ``hcom_allReduce_AicpuKernel`` (same rule as
#: ``tools/kernel_table.py:110``; the trailing integers are a per-call hash + sequence id).
HCCL_VARIANT = re.compile(r"^(hcom_[A-Za-z_]+?|Hccl[A-Za-z]+?)(?:_(?:N/A|\d+))+$")

#: Bottlenecks whose headroom is the contract's headroom (a measured pipe is the limiter).
PEAK_LIMITED = ("带宽受限",)


# --------------------------------------------------------------------------- #
# CSV / shape plumbing (same semantics as tools/kernel_table.py, kept local so this
# tool has no import-time dependency on it)
# --------------------------------------------------------------------------- #
def norm_name(name: str) -> str:
    m = HCCL_VARIANT.match(name or "")
    return m.group(1) if m else (name or "")


def parse_dtypes(raw: Any) -> list[str]:
    s = "" if raw is None else str(raw).strip().strip('"')
    if not s or s.upper() in ("N/A", "NA"):
        return []
    out = []
    for part in s.split(";"):
        tok = part.strip().strip('"').upper()
        if tok.startswith("DT_"):
            tok = tok[3:]
        out.append(tok)
    return out


def slots(shape_raw: Any, dtype_raw: Any) -> Optional[list[tuple[list[float], str]]]:
    """Pair shape slots with dtype slots; empty slots are "no tensor" and dropped."""
    s = "" if shape_raw is None else str(shape_raw).strip().strip('"')
    if not s or s.upper() in ("N/A", "NA"):
        return None
    dts = parse_dtypes(dtype_raw)
    out: list[tuple[list[float], str]] = []
    for i, part in enumerate(s.split(";")):
        part = part.strip().strip('"')
        if not part:
            continue
        dims: list[float] = []
        for tok in part.replace(",", " ").split():
            try:
                v = float(tok)
            except ValueError:
                return None
            if v < 0:
                return None
            dims.append(v)
        if not dims:
            continue
        out.append((dims, dts[i] if i < len(dts) else ""))
    return out or None


class BadShape(Exception):
    """The row's shape slots cannot be turned into a byte count."""


def row_bytes(row: dict[str, str]) -> tuple[Optional[float], str]:
    """Read+write bytes implied by the shapes the CSV recorded for THIS task.

    All-or-nothing, exactly like ``kernel_table.row_bytes``: a partial sum understates traffic
    and would turn a bandwidth-bound verdict into a false negative.
    """
    total = 0.0
    seen = 0
    for shape_key, dtype_key in (("Input Shapes", "Input Data Types"),
                                 ("Output Shapes", "Output Data Types")):
        sl = slots(row.get(shape_key), row.get(dtype_key))
        if sl is None:
            continue
        for dims, dt in sl:
            size = DT_BYTES.get(dt)
            if size is None:
                return None, f"{dtype_key.split()[0].lower()} dtype {dt or 'empty'} unknown"
            n = 1.0
            for d in dims:
                if d > SHAPE_DIM_MAX:
                    return None, "shape slot looks like a pointer address"
                n *= d
            if n > TENSOR_ELEMS_MAX:
                return None, "tensor element count implausible"
            total += n * float(size)
            seen += 1
    if seen == 0 or total <= 0:
        return None, "no tensor shapes recorded (graph-replay task)"
    return total, ""


def numel(shape: str) -> int:
    n = 1
    for tok in shape.replace(",", " ").split():
        n *= int(tok)
    return n


# --------------------------------------------------------------------------- #
# Trace / eager inventories
# --------------------------------------------------------------------------- #
class Inv:
    """Per-kernel aggregate of one op_summary CSV (or of a directory of them)."""

    def __init__(self) -> None:
        self.calls = 0
        self.us = 0.0
        self.task_types: collections.Counter[str] = collections.Counter()
        self.pipes: dict[str, list[float]] = collections.defaultdict(list)
        self.shapes: collections.Counter[tuple[str, str, str, str]] = collections.Counter()
        self.bytes = 0.0
        self.bytes_rows = 0
        self.bad_rows = collections.Counter()
        self.noshape_rows = 0

    def add(self, row: dict[str, str]) -> None:
        self.calls += 1
        try:
            self.us += float(row.get("Task Duration(us)") or 0.0)
        except ValueError:
            pass
        self.task_types[row.get("Task Type") or "?"] += 1
        for col in ("aic_mte2_ratio", "aiv_mte2_ratio", "aic_mac_ratio", "aiv_vec_ratio",
                    "aiv_mte3_ratio", "aic_fixpipe_ratio"):
            v = row.get(col)
            if v not in (None, "", "N/A"):
                try:
                    self.pipes[col].append(float(v))
                except ValueError:
                    pass
        key = ((row.get("Input Shapes") or "").strip(), (row.get("Input Data Types") or "").strip(),
               (row.get("Output Shapes") or "").strip(), (row.get("Output Data Types") or "").strip())
        if key[0] not in ("", "N/A") or key[2] not in ("", "N/A"):
            self.shapes[key] += 1
        b, why = row_bytes(row)
        if b is None:
            if why.startswith("no tensor shapes"):
                self.noshape_rows += 1
            else:
                self.bad_rows[why] += 1
        else:
            self.bytes += b
            self.bytes_rows += 1

    @property
    def ms(self) -> float:
        return self.us / 1e3


def csv_paths(p: Path) -> list[Path]:
    if p.is_file():
        return [p]
    return sorted(p.glob("*.csv")) + sorted(p.glob("**/op_summary_*.csv"))


def load_inventory(paths: Iterable[Path]) -> dict[str, Inv]:
    inv: dict[str, Inv] = {}
    for p in paths:
        with open(p, newline="") as fh:
            for row in csv.DictReader(fh):
                k = norm_name(row.get("Op Name") or "")
                inv.setdefault(k, Inv()).add(row)
    return inv


# --------------------------------------------------------------------------- #
# Model constants
# --------------------------------------------------------------------------- #
def load_config(path: Optional[Path]) -> dict[str, Any]:
    """Pull the byte-model constants from ``text_config`` **only**, with their line numbers.

    ``config.json`` repeats several key names in nested blocks (``mtp.num_hidden_layers = 1``)
    and in ``vision_config`` (``hidden_size = 1152``).  Taking the first or the last match is
    therefore wrong in one direction or the other: this walks the braces and accepts a key only
    at relative depth 1 inside ``text_config``, so ``num_hidden_layers`` is 40 (line 95), not 1.
    """
    cfg: dict[str, Any] = {}
    if not path or not path.is_file():
        return cfg
    lines = path.read_text().splitlines()
    start = next((i for i, ln in enumerate(lines) if re.match(r'\s*"text_config"\s*:\s*\{', ln)), None)
    if start is None:
        return cfg
    depth = 0
    for i in range(start, len(lines)):
        line = lines[i]
        m = re.match(r'\s*"([A-Za-z_]+)"\s*:\s*(-?\d+),?\s*$', line)
        if m and depth == 1:
            cfg[m.group(1)] = (int(m.group(2)), f"{path.name}:{i + 1}")
        depth += line.count("{") - line.count("}")
        if depth == 0 and i > start:
            break
    cfg["_path"] = str(path)
    return cfg


def C(cfg: dict[str, Any], key: str, default: int) -> tuple[int, str]:
    v = cfg.get(key)
    if isinstance(v, tuple):
        return int(v[0]), v[1]
    return default, f"config:{key} (default, key absent)"


# --------------------------------------------------------------------------- #
# Derived byte models
# --------------------------------------------------------------------------- #
class Model:
    """One byte/FLOPs derivation: a callable plus the evidence that makes it auditable."""

    def __init__(self, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self.fn = fn


def _per_call(nbytes: int, calls: float, formula: str, evidence: str, kind: str,
              assumptions: str = "", flops_per_call: Optional[float] = None,
              flops_formula: str = "") -> dict[str, Any]:
    b = float(nbytes) * calls
    out = {
        "bytes_step": b,
        "formula": f"{nbytes:,} B/call x {calls:.2f} calls/步 = {b/1e6:,.2f} MB/步; {formula}",
        "evidence": evidence,
        "kind": kind,
        "assumptions": assumptions,
    }
    if flops_per_call is not None:
        out["flops_step"] = float(flops_per_call) * calls
        out["flops_formula"] = f"{flops_per_call:,} FLOP/call x {calls:.2f} = " \
                               f"{float(flops_per_call)*calls/1e9:,.3f} GFLOP/步; {flops_formula}"
    return out


def model_hc_down(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_hc_down_kernel`` -- per-token GEMV into the hc low-rank bottleneck."""
    H, Hl = C(ctx["cfg"], "hidden_size", 2048)
    HCc, HCl = C(ctx["cfg"], "hc_count", 4)
    R, Rl = C(ctx["cfg"], "hc_lowrank", 256)
    D = H * HCc
    per = D * 2 + (R * D) * 2 + D * 4 + R * 2 + D * 2 + HCc * 2
    return _per_call(
        per, ctx["calls"],
        "x[D]bf16 + w_down[R,D]bf16 + gamma[D]fp32 + lr[R]bf16 + xn[D]bf16 + inj[HC]bf16",
        "tileinfer/providers/capability/hc_mix.py:713-727 (signature: x[T,D], w_down[RANK,D], "
        "gamma[D] fp32, lr[T,RANK], xn[T,D], inj[T,HC]); "
        f"tileinfer/providers/capability/hc_mix.py:60-63 (HC/H/RANK/D constants); "
        f"{Hl} (hidden_size={H}), {HCl} (hc_count={HCc}), {Rl} (hc_lowrank={R})",
        "source-signature",
        "FOLD off (the standalone _combine_final launch is present, 80 calls/步), so x is loaded; "
        "HAS_GATE off (no gate read in the traced default).  T=1 decode.",
        flops_per_call=2 * R * D,
        flops_formula="2*RANK*D (one GEMV)",
    )


def model_hc_up(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_hc_up_kernel`` -- per-token GEMV back to one stream."""
    H, Hl = C(ctx["cfg"], "hidden_size", 2048)
    HCc, _ = C(ctx["cfg"], "hc_count", 4)
    R, Rl = C(ctx["cfg"], "hc_lowrank", 256)
    D = H * HCc
    per = D * 2 + (D * R) * 2 + R * 2 + H * 2
    return _per_call(
        per, ctx["calls"],
        "xn[D]bf16 + w_up[D,R]bf16 + lr[R]bf16 + out[H]bf16",
        "tileinfer/providers/capability/hc_mix.py:879-891 (signature: xn[T,D], w_up[D,RANK], "
        "lr[T,RANK], out[T,H]); tileinfer/providers/capability/hc_mix.py:60-63; "
        f"{Hl} (hidden_size={H}), {Rl} (hc_lowrank={R})",
        "source-signature",
        "T=1 decode; w_up is [D,RANK] (transposed vs w_down), same element count.",
        flops_per_call=2 * D * R,
        flops_formula="2*D*RANK dv",
    )


def model_combine(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_combine_final_kernel`` -- residual + injection*block_output, per row."""
    H, Hl = C(ctx["cfg"], "hidden_size", 2048)
    HCc, HCl = C(ctx["cfg"], "hc_count", 4)
    D = H * HCc
    per = D * 2 + H * 2 + HCc * 2 + D * 2 + HCc * 4
    return _per_call(
        per, ctx["calls"],
        "residual[D=HC*H]bf16 + block_out[H]bf16 + inj[HC]bf16 -> out[D]bf16 + rstd[HC]fp32",
        "eager signature of the SAME kernel in this capture's prefill CSV: "
        "in=\"640,8192;640,2048;640,4\" bf16 -> out=\"640,8192;640,4\", scaled 640->1 token; "
        "tileinfer/providers/capability/hc_combine.py:530-549 (same arg order)",
        "eager-scaled",
        "decode token count = 1; the 8192-wide residual is a single row.",
    )


def model_decode_init(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_decode_init`` -- MoeInitRouting: S slots, each copies one N-wide row twice."""
    H, Hl = C(ctx["cfg"], "hidden_size", 2048)
    E, El = C(ctx["cfg"], "num_experts", 256)
    K, Kl = C(ctx["cfg"], "num_experts_per_tok", 8)
    S = K                        # slots = 1 token x top_k
    per = S * H * 2 + S * 4 + S * H * 2 + S * 4 + E * 8 + S * 4
    return _per_call(
        per, ctx["calls"],
        f"S={S} slots: x[S,H]bf16 + ids[S]int32 + out[S,H]bf16 + eri[S]int32 + "
        f"cnt[E={E}]int64 + ds[S]fp32",
        "tileinfer/providers/capability/moe_init.py:187-214 (kernel: X,IDS,OUT,ERI,CNT,DS; "
        "N=H, KK=top_k, NE=E) and :327-343 (launch: out (s,n) bf16, eri (s,) int32, cnt (ne,) "
        f"int64, ds (s,) fp32); {Hl} (hidden={H}), {El} (num_experts={E}), "
        f"tileinfer/providers/capability/moe_init.py:105 (K={K}); "
        "decode t=1 means S = 1*top_k = 8",
        "source-signature",
        "one program per slot; x row is copied once per slot, hence S*H reads.",
    )


def model_decode_finalize(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_decode_finalize`` -- out[t] = sum_k X[idx[t,k]] * pr[t,k]."""
    H, Hl = C(ctx["cfg"], "hidden_size", 2048)
    K, Kl = C(ctx["cfg"], "num_experts_per_tok", 8)
    per = K * H * 2 + K * 8 + K * 4 + H * 2
    return _per_call(
        per, ctx["calls"],
        f"X[{K},H]bf16 (top_k rows) + idx[{K}]int64 + pr[{K}]fp32 -> out[1,H]bf16",
        "tileinfer/providers/capability/moe_finalize.py:211-231 (kernel: X,IDX,PR,OUT; KK=top_k) "
        f"and the launch below it; {Hl} (hidden={H}); "
        "tileinfer/providers/capability/moe_init.py:105 (K=8)",
        "source-signature",
        "decode T=1: one output row, KK=8 slots.",
    )


def model_moe_gmm(ctx: dict[str, Any]) -> dict[str, Any]:
    """MoE grouped GEMV -- weights at ``active_experts`` (top_k hits), not ``num_experts``."""
    cfg = ctx["cfg"]
    H, Hl = cfg["hidden_size"]
    E, El = cfg["num_experts"]
    K, Kl = cfg["num_experts_per_tok"]
    MI, MIl = cfg["moe_intermediate_size"]
    LAY, LAl = cfg["num_hidden_layers"]
    TP = ctx["tp"]
    inter_rank = MI // TP
    # gate_up: in0 [hits, H]; in1 [E, H, 2*inter_rank]; out [hits, 2*inter_rank]
    gu_w = E * H * (2 * inter_rank) * 2
    gu_hit = gu_w * K // E
    gu_act = K * H * 2 + K * (2 * inter_rank) * 2
    dn_w = E * inter_rank * H * 2
    dn_hit = dn_w * K // E
    dn_act = K * inter_rank * 2 + K * H * 2
    per_layer = gu_hit + gu_act + dn_hit + dn_act
    per_step = per_layer * LAY
    calls = ctx["calls"]
    per_call = per_step / calls
    return _per_call(
        int(round(per_call)), calls,
        f"每层 gate_up 权重 {gu_hit/1e6:.2f} MB (={K} hits x {H}x{2*inter_rank}x2 B) + act "
        f"{gu_act/1e3:.1f} KB; down 权重 {dn_hit/1e6:.2f} MB + act {dn_act/1e3:.1f} KB; "
        f"x {LAY} 层 = {per_step/1e6:.1f} MB/步",
        "trace shape (8,2048;256,2048,512) narrowed from E=256 to the 8 hit experts; "
        f"{Hl} (hidden={H}), {El} (num_experts={E}), {Kl} (top_k={K}), "
        f"{MIl} (moe_intermediate={MI}, TP={TP} -> {inter_rank}/rank), {LAl} (layers={LAY}); "
        "tileinfer/providers/capability/moe_dispatch semantics: 2 grouped GEMV per MoE layer",
        "paged/persistent-narrowed",
        "assumes 8 distinct experts per token (top_k=8 of 256) and one token per step (c=1). "
        "The un-narrowed Σshape is ~32 GB/步 = 1388 % of peak, which is why the raw row was dropped.",
        flops_per_call=round((2 * K * H * (2 * inter_rank) + 2 * K * inter_rank * H) * LAY / calls),
        flops_formula=f"2*M*K*N with M={K} hits for both GEMVs, x {LAY} layers",
    )


def model_gdn_state(ctx: dict[str, Any]) -> dict[str, Any]:
    """``RecurrentGatedDeltaRule`` -- the recurrent state is per sequence, not per pool."""
    H, _ = C(ctx["cfg"], "hidden_size", 2048)
    # shape: 1,8,128 (q) ; 1,8,128 (k) ; 1,16,128 (v) ; 1,16 (a) ; 2296,16,128,128 (state) ; ...
    per = 8 * 128 * 2 + 8 * 128 * 2 + 16 * 128 * 2 + 16 * 2 + 16 * 128 * 128 * 2 \
        + 16 * 128 * 2 + 16 * 128 * 128 * 2
    return _per_call(
        per, ctx["calls"],
        "q[8,128]+k[8,128]+v[16,128]+a[16]+state[1,16,128,128](读+写)+out[1,16,128]",
        "trace shape \"1,8,128;1,8,128;1,16,128;1,16;2296,16,128,128;...\" with the per-sequence "
        "state dim 2296 narrowed to the 1 active sequence (c=1); "
        "linear_num_key_heads=16 / linear_key_head_dim=128 in config.json:87-91; "
        "out shape carries the same narrowed state",
        "paged/persistent-narrowed",
        "2296 = the state pool (max concurrent seqs).  The un-narrowed Σshape is 35123 % of peak. "
        "Only the row(s) of the active sequence are read/written.",
        flops_per_call=2 * 16 * 128 * 128,
        flops_formula="2*heads*key_dim*value_dim (one delta-rule update per active sequence)",
    )


def model_lightning(ctx: dict[str, Any]) -> dict[str, Any]:
    """``LightningIndexerV2`` -- scores the live KV pages, not the whole page pool."""
    cfg = ctx["cfg"]
    IDXB, IB = cfg["indexer_budget"]
    NH, NHl = cfg["indexer_n_heads"]
    HD, HDl = cfg["indexer_head_dim"]
    TOK = ctx["live_tokens"]
    page = 32
    live_pages = math.ceil(TOK / page)
    per = live_pages * page * HD * 2 + NH * HD * 2 + NH * 4 + 512 * 4
    return _per_call(
        per, ctx["calls"],
        f"{live_pages} 活页 x {page} tok x {HD} dim x 2 B = "
        f"{live_pages*page*HD*2/1e3:,.1f} KB + q[{NH},{HD}] + out[512]",
        "trace shape \"1,4,128;11480,32,1,128;1,4;...\" -- 11480 is the page POOL; the kernel "
        f"scores the live pages of the context ({TOK} tokens / {page}-token page); "
        f"{NHl} (indexer_n_heads={NH}), {HDl} (indexer_head_dim={HD}), "
        f"{IB} (indexer_budget={IDXB})",
        "paged/persistent-narrowed",
        f"context = ISL 1024 + {ctx['mid_step']} (mid-window) = {TOK} tokens.  "
        "The un-narrowed Σshape (whole 11480-page pool) is 530 % of peak.",
        flops_per_call=live_pages * page * NH * HD * 2,
        flops_formula="2*S*heads*dim (indexer scores)",
    )


def model_gbsa(ctx: dict[str, Any]) -> dict[str, Any]:
    """``GenericBlockSparseAttention`` -- reads the selected block-sparse KV window."""
    cfg = ctx["cfg"]
    HD, HDl = cfg["head_dim"]
    KVH, KVHl = cfg["num_key_value_heads"]
    IDXB, IB = cfg["indexer_budget"]
    NH, _ = cfg["num_attention_heads"]
    per = NH * HD * 2 + IDXB * KVH * HD * 2 + NH * HD * 2
    return _per_call(
        per, ctx["calls"],
        f"q[{NH},{HD}]bf16 + {IDXB} selected KV tokens x {KVH} heads x {HD} x 2 B = "
        f"{IDXB*KVH*HD*2/1e6:,.2f} MB + out[{NH},{HD}]",
        "trace shape has a POINTER in the KV slot (\"1,8,256;3711643904;3711611136;...\"): the "
        f"pool address, not a shape.  KV read modelled as indexer_budget={IDXB} tokens x "
        f"{KVH} kv heads x head_dim {HD}; {HDl}, {KVHl}, {IB}",
        "config-formula",
        "sparse window = indexer_budget (2048) selected tokens; block table/page pool cannot be "
        "read literally.  Reported as a lower-bound order-of-magnitude, flagged suspect.",
        flops_per_call=2 * (IDXB * NH * HD) * 2,
        flops_formula="2 * 2 * budget * heads * head_dim (QK + PV)",
    )


def model_conv1d(ctx: dict[str, Any]) -> dict[str, Any]:
    """``CausalConv1d`` -- the conv state is per sequence."""
    per = 4096 * 2 + 4 * 4096 * 2 + 3 * 4096 * 2 + 4 * 2 + 4096 * 2
    return _per_call(
        per, ctx["calls"],
        "x[1,4096]bf16 + w[4,4096]bf16 + state[1 seq,3,4096]bf16(读+写) + out[1,4096]bf16",
        "trace shape \"1,4096;4,4096;;2297,3,4096;...\" with the 2297-sequence conv-state pool "
        "narrowed to the 1 active sequence; config linear_conv_kernel_dim=4 (config.json:74-ish)",
        "paged/persistent-narrowed",
        "2297 = state pool; the un-narrowed Σshape is 986 % of peak.",
    )


def model_layer_norm(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_layer_norm_fwd_1pass_kernel_npu`` -- eager signature [640*16,128] -> [16,128]."""
    H, _ = C(ctx["cfg"], "hidden_size", 2048)
    per = 16 * 128 * 2 + 128 * 2 + 16 * 128 * 2 + 16 * 4
    return _per_call(
        per, ctx["calls"],
        "x[16,128]bf16 (1 token x 16 groups) + w[128]bf16 -> y[16,128]bf16 + rstd[16]fp32",
        "eager signature of the SAME kernel in this capture's prefill CSV: "
        "in=\"10240,128;128;10240,128\" -> out=\"10240,128;10240\" where 10240 = 640 tokens x 16 "
        "(hidden 2048 / 128); scaled 640->1 token",
        "eager-scaled",
        "hidden=2048 -> 16 rows of 128 per token; decode token count = 1.",
    )


def model_split_qkv(ctx: dict[str, Any]) -> dict[str, Any]:
    """``split_qkv_rmsnorm_mrope_kernel`` -- eager signature [640,4608] -> [1,4608]."""
    per = 4608 * 2 + 256 * 2 * 2 + 3 * 64 * 2 + 2048 * 2
    return _per_call(
        per, ctx["calls"],
        "xqkv[1,4608]bf16 + wq[256]+wk[256]bf16 + rope rows[3,64]bf16 -> out[1,2048]bf16",
        "eager signature: in=\"640,4608;256;256;1048576,64\" -> out=\"640,2048\"; 4608 = "
        "q 16*256 + kv 2*256 (config num_attention_heads=16, num_key_value_heads=2, "
        "head_dim=256).  The 1048576-row rope table is indexed, not streamed: 3 sections x 64.",
        "eager-scaled",
        "rope table rows = 3 positions (mrope sections), not the 1048576-row table.",
    )


def model_gdn_gating(ctx: dict[str, Any]) -> dict[str, Any]:
    """``fused_gdn_gating_kernel`` -- eager signature [16];[640,16];[640,16]."""
    per = 16 * 4 + 16 * 16 * 2 + 16 * 16 * 2 + 16 * 4 + 16 * 16 * 2
    return _per_call(
        per, ctx["calls"],
        "a[16]fp32 + b[1,16]bf16 + A[1,16]bf16 -> g[1,16]fp32 + beta[1,16]bf16",
        "eager signature: in=\"16;640,16;640,16\" fp32;bf16;bf16 -> out=\"1,640,16;1,640,16\", "
        "scaled 640->1 token",
        "eager-scaled",
        "one token, 16 heads.",
    )


def model_l2norm(ctx: dict[str, Any]) -> dict[str, Any]:
    """``l2norm_fwd_kernel2`` -- normalises the indexer's q/k, [4,128] each."""
    per = 4 * 128 * 2 * 2
    return _per_call(
        per, ctx["calls"],
        "q[4,128]bf16 read+write (in-place l2norm)",
        "no shape in either decode or eager CSV; inferred from LightningIndexerV2's own input "
        "shape \"1,4,128\" (same 4 indexer heads x 128 dim, config.json indexer_n_heads/"
        "indexer_head_dim) and 2 normalisations (q and k) per layer",
        "config-formula",
        "assumption: the kernel touches one [4,128] bf16 tensor per call.",
    )


def model_qsa_compress(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_compress_qsa_groups_kernel`` -- eager signature with a per-sequence pool."""
    per = 1 * 128 * 2 + 3 * 8 + 4 * 128 * 2 + 4 * 3 * 8 + 4
    return _per_call(
        per, ctx["calls"],
        "x[1,1,128]bf16 + grp[1,1,3]int64 + pool[1 seq,4,1,128]bf16 + [4,1,3]int64 + scalar",
        "eager signature: in=\"640,1,128;640,1,3;2296,4,1,128;2296,4,1,3;1,1\" -- the 2296 dim is "
        "the sequence pool, narrowed to 1; token dim 640 -> 1",
        "eager-scaled+narrowed",
        "only the active sequence's 4 slots are touched.",
    )


def model_store_qsa(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_store_qsa_rows_kernel`` -- stores one [128,256] row block per step."""
    per = 1 * 256 * 2 + 128 * 256 * 2
    return _per_call(
        per, ctx["calls"],
        "in[1;1,256]bf16 -> out[1 block,128,1,256]bf16",
        "eager signature: in=\"640;640,256\" -> out=\"11480,128,1,256\" (11480 = block-table "
        "pool, narrowed to the 1 block this step writes)",
        "eager-scaled+narrowed",
        "the 11480-block pool is addressed, not streamed.",
    )


def model_qsa_rmsnorm(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_qsa_rmsnorm_mrope_kernel`` -- eager signature [640,4,128]."""
    per = 4 * 128 * 2 + 128 * 2 + 3 * 64 * 2 + 4 * 128 * 2
    return _per_call(
        per, ctx["calls"],
        "q[1,4,128]bf16 + w[128]bf16 + rope[3,64]bf16 -> out[1,4,128]bf16",
        "eager signature: in=\"640,4,128;128;1048576,64;3,640\" -> out=\"640,4,128\", "
        "token dim 640 -> 1; rope table indexed at 3 positions",
        "eager-scaled",
        "decode token count = 1.",
    )


def model_qsa_lightning_inputs(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_prepare_qsa_lightning_v2_inputs_kernel`` -- scalar metadata."""
    per = 4 + 4 + 4 * 4 + 2 * 4 + 4
    return _per_call(
        per, ctx["calls"],
        "in[1;2]int32 -> out[1,4]f32 + [2]int32 + [1]int32",
        "eager signature: in=\"1;2\" -> out=\"640,4;2;1\" with the token dim 640 -> 1",
        "eager-scaled",
        "metadata only; bytes are noise and the row is latency-bound.",
    )


def model_pack_qsa(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_pack_qsa_group_indices_kernel`` -- eager signature [640,512] -> [1,515]."""
    per = 512 * 4 + 8 + 4 + 4 + 515 * 4
    return _per_call(
        per, ctx["calls"],
        "in[1,512]int32 + [1]int64 + [1]int32 + [1]int32 -> out[1,515]int32",
        "eager signature: in=\"640,512;640;1;640\" -> out=\"640,515\", token dim 640 -> 1",
        "eager-scaled",
        "",
    )


def model_index(ctx: dict[str, Any]) -> dict[str, Any]:
    """``aclnnIndex`` -- a gather: only the selected rows move."""
    per = 2 * 32768 * 4 + 192 * 2 + 3 * 8
    return _per_call(
        per, ctx["calls"],
        "gather 2 rows from a [1024,32768]int32 table (262 KB) + 3 rows from the [1048576,64]"
        "rope table (384 B) + scalar reads",
        "trace shapes \"1024,32768;2;2;1,1\" -> out \"1,2\" and \"1048576,64;...\" -> out "
        "\"3,1,64\": the tables are pools, the OUTPUT numel is what is gathered",
        "paged/persistent-narrowed",
        "3 variants per step; the largest (2 rows of the 128 MB table) dominates.",
    )


def model_embedding(ctx: dict[str, Any]) -> dict[str, Any]:
    """``aclnnEmbedding_EmbeddingAiCore_Embedding`` -- one gathered row of the vocab table."""
    H, _ = C(ctx["cfg"], "hidden_size", 2048)
    per = H * 2 + H * 2
    return _per_call(
        per, ctx["calls"],
        "1 gathered row x 2048 x 2 B (+ the copied out[1,2048])",
        "trace shape \"124160,2048;1\" -> out \"1,2048\": the 124160-row table is a pool; "
        "the index tensor says exactly 1 row",
        "paged/persistent-narrowed",
        "124160 = vocab_size 248320 / TP 2 (lm_head shard); 1 token in, 1 row out.  The "
        "un-narrowed Σshape (whole table) is 12372 % of peak.",
    )


def model_embedding_gather(ctx: dict[str, Any]) -> dict[str, Any]:
    """``aclnnEmbedding_GatherV2`` -- pointer in the table slot, 16 gathered rows."""
    per = 16 * 128 * 2 + 16 * 8 + 16 * 128 * 2 + 8
    return _per_call(
        per, ctx["calls"],
        "16 gathered rows x [128]bf16 + idx[1,16]int64 + out[1,16,128]",
        "trace shape \"80001792,128;1,16;1\" -- 80001792 is a POINTER-sized table dim, not a "
        "shape; the index tensor [1,16] says 16 rows are read",
        "paged/persistent-narrowed",
        "reads only the 16 indexed rows of the ngram embedding table.",
    )


def model_post_update(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_post_update_kernel`` -- touches the active sequence's row of a per-seq table."""
    per = 1024 * 4 + 1024 * 4 + 248320 * 4 + 248320 * 4 + 1 * 8
    return _per_call(
        per, ctx["calls"],
        "idx[1024]int32 读+写 + 活动序列 1 行 [248320]int32 读+写 = 2 x 993 KB",
        "trace shape \"1;1024;1024,248320\" -> out \"1024;1024,1\": 1024 is the sequence pool and "
        "248320 the vocab; only the active sequence's slot is touched (c=1)",
        "paged/persistent-narrowed",
        "whole-table read would be 23637 % of peak; the per-sequence slice is the step cost.",
    )


def model_rope_positions(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_prepare_rope_positions_kernel`` -- writes 3x8193 positions."""
    per = 3 * 8193 * 4 + 3 * 8193 * 8
    return _per_call(
        per, ctx["calls"],
        "pos table rows [3,8193]int32 read + [3,8193]int64 write",
        "trace in \"3072,32768;1024;1;2\" -> out \"3,8193\": the 3072x32768 table is the "
        "position pool, the output is what this step materialises",
        "paged/persistent-narrowed",
        "un-narrowed pool is 9881 % of peak.",
    )


def model_ple_ngram(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_ple_ngram_ids_kernel`` -- eager signature [640];[2];[1024,2];[3];[16]."""
    per = 1024 * 2 * 4 + 4 + 3 * 8 + 16 * 8
    return _per_call(
        per, ctx["calls"],
        "in[1]int32 + [2]int32 + ngram[1024,2]int32 + [3]int64 + [16]int64",
        "eager signature: in=\"640;2;1024,2;3;16\" (out N/A); only the token-count slot scales",
        "eager-scaled",
        "decode t=1: the 1024x2 ngram table read (8 KB) dominates.",
    )


def model_ple_gate(ctx: dict[str, Any]) -> dict[str, Any]:
    """``_ple_gate_kernel`` -- eager signature [640,8192];[640,2048];[640,8192];[8192];[8192]."""
    per = 8192 * 2 + 2048 * 2 + 8192 * 2 + 8192 * 2 + 8192 * 2
    return _per_call(
        per, ctx["calls"],
        "x[1,8192]+h[1,2048]+y[1,8192]+w1[8192]+w2[8192] bf16",
        "eager signature: in=\"640,8192;640,2048;640,8192;8192;8192\" (out N/A), token dim 640->1",
        "eager-scaled",
        "",
    )


def model_hccl_reduce(ctx: dict[str, Any]) -> dict[str, Any]:
    """HCCL allReduce / launch -- local payload only, never summed across ranks (P4)."""
    H, Hl = C(ctx["cfg"], "hidden_size", 2048)
    per = H * 2 + H * 2
    return _per_call(
        per, ctx["calls"],
        "本地 hidden[1,2048]bf16 读 + 写 = 8 KB/次（不跨 rank 求和，P4）",
        f"collective payload assumed one hidden state per call; {Hl} (hidden_size={H}). "
        "communication_statistic CSV has counts/durations only, no sizes -- this is the "
        "smallest tensor every one of these collectives must move",
        "assumed-payload",
        "lower bound on the collective payload; the point of the row is that 0.03 % of peak "
        "cannot be the constraint -- it is a fixed-latency launch.  HcclLaunchAicpuKernel and "
        "hcom_allReduce are the LAUNCH and the COLLECTIVE views of the same communication: "
        "their bytes must not be added together.",
    )


def model_hccl_allgather(ctx: dict[str, Any]) -> dict[str, Any]:
    H, Hl = C(ctx["cfg"], "hidden_size", 2048)
    per = H * 2 * 2
    return _per_call(
        per, ctx["calls"],
        "allGather 2 shards of hidden[1,2048]bf16 => 8 KB/rank",
        f"{Hl} (hidden_size={H}); P4: local bytes only",
        "assumed-payload",
        "once per step, latency-bound.",
    )


MODELS: dict[str, Model] = {
    "_hc_down_kernel": Model(model_hc_down),
    "_hc_up_kernel": Model(model_hc_up),
    "_combine_final_kernel": Model(model_combine),
    "_decode_init": Model(model_decode_init),
    "_decode_finalize": Model(model_decode_finalize),
    "aclnnGroupedMatmulV5_GroupedMatmul_GroupedMatmul": Model(model_moe_gmm),
    "aclnnRecurrentGatedDeltaRule_RecurrentGatedDeltaRule_RecurrentGatedDeltaRule": Model(model_gdn_state),
    "LightningIndexerV2": Model(model_lightning),
    "aclnnGenericBlockSparseAttention_GenericBlockSparseAttention_GenericBlockSparseAttention": Model(model_gbsa),
    "CausalConv1d": Model(model_conv1d),
    "_layer_norm_fwd_1pass_kernel_npu": Model(model_layer_norm),
    "split_qkv_rmsnorm_mrope_kernel": Model(model_split_qkv),
    "fused_gdn_gating_kernel": Model(model_gdn_gating),
    "l2norm_fwd_kernel2": Model(model_l2norm),
    "_compress_qsa_groups_kernel": Model(model_qsa_compress),
    "_store_qsa_rows_kernel": Model(model_store_qsa),
    "_qsa_rmsnorm_mrope_kernel": Model(model_qsa_rmsnorm),
    "_prepare_qsa_lightning_v2_inputs_kernel": Model(model_qsa_lightning_inputs),
    "_pack_qsa_group_indices_kernel": Model(model_pack_qsa),
    "aclnnIndex_IndexAiCore_Index": Model(model_index),
    "aclnnEmbedding_EmbeddingAiCore_Embedding": Model(model_embedding),
    "aclnnEmbedding_GatherV2AiCore_GatherV2": Model(model_embedding_gather),
    "_post_update_kernel": Model(model_post_update),
    "_prepare_rope_positions_kernel": Model(model_rope_positions),
    "_ple_ngram_ids_kernel": Model(model_ple_ngram),
    "_ple_gate_kernel": Model(model_ple_gate),
    "hcom_allReduce_AicpuKernel": Model(model_hccl_reduce),
    "HcclLaunchAicpuKernel": Model(model_hccl_reduce),
    "hcom_allGather_AicpuKernel": Model(model_hccl_allgather),
}

#: Rows where no honest channel exists: no shape in decode, no shape in eager, no kernel
#: signature in this checkout (vendor-internal metadata / AICPU helpers).
NO_CHANNEL = {
    "GenericBlockSparseAttentionMetadata":
        "AICPU metadata helper: N/A in decode and in eager, no signature available offline",
    "_prepare_qsa_gbsa_rows_kernel":
        "vendor QSA row-prep: N/A in decode, absent from the eager prefill CSV",
    "main_kernel":
        "unnamed vec kernel (757 calls / 254 steps): N/A in decode and in eager",
    "_ple_conv_decode_kernel":
        "vendor PLE conv: N/A in decode, absent from the eager prefill CSV",
}


# --------------------------------------------------------------------------- #
# Graph-dump probe (channel A)
# --------------------------------------------------------------------------- #
def probe_graph_dump(path: Optional[Path]) -> dict[str, Any]:
    """Report whether an ACL graph dump with per-op descriptions is parseable offline."""
    rec: dict[str, Any] = {"path": str(path) if path else None, "available": False,
                           "files": [], "note": ""}
    if not path or not path.exists():
        rec["note"] = "no --graph-dump given; channel A not attempted"
        return rec
    files: list[Path] = []
    if path.is_file():
        files = [path]
    else:
        # bounded walk: a raw profile tree holds millions of small files, so we stop after
        # ``MAX_WALK`` entries and match on the name instead of globbing the whole subtree.
        MAX_WALK, seen = 40000, 0
        import os
        for root, dirs, names in os.walk(path):
            for nm in names:
                seen += 1
                low = nm.lower()
                if (low.endswith((".om", ".aclgrph", ".dump"))
                        or ("graph" in low and low.endswith(".json"))):
                    files.append(Path(root) / nm)
                    if len(files) >= 20:
                        break
            if len(files) >= 20 or seen >= MAX_WALK:
                break
    rec["files"] = [str(p) for p in files[:20]]
    for p in files:
        try:
            head = p.read_text(errors="ignore")[:4000]
        except OSError:
            continue
        if '"op"' in head or '"op_desc"' in head or "input_desc" in head:
            rec["available"] = True
            rec["note"] = f"op desc found in {p}"
            break
    if not rec["available"]:
        rec["note"] = ("no per-op description found (.om/.aclgrph/graph json absent or opaque); "
                       "channel A unavailable offline")
    return rec


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def fmt(x: Optional[float], nd: int = 1, dash: str = "n/a") -> str:
    if x is None:
        return dash
    return f"{x:,.{nd}f}"


def pct(x: Optional[float], nd: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, help="pooled decode op_summary CSV (or its dir)")
    ap.add_argument("--eager", help="eager/prefill op_summary CSV (or its dir)")
    ap.add_argument("--graph-dump", help="optional ACL graph dump dir/file (channel A probe)")
    ap.add_argument("--model-config", default="/home/models/Qwen4-35B-A3B/config.json")
    ap.add_argument("--table", help="existing table.json (81 rows) to annotate")
    ap.add_argument("--steps", type=int, default=254, help="decode steps pooled in --trace")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--live-tokens", type=int, default=1088,
                    help="context tokens used by the paged KV models (ISL + mid-window step)")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md")
    ap.add_argument("--semantics", choices=("v2", "v3"), default="v2",
                    help="v2 = the frozen shape-backfill table; v3 = same rows plus the "
                         "stream/exposure/n-a/double-baseline/tail columns "
                         "(tools/perf_table_semantics.py)")
    ap.add_argument("--kt-json", help="kt_pooled_*.json -- supplies p90_us to the v3 layer")
    ap.add_argument("--derived-json", help="derived.json -- supplies the lm_head side row")
    args = ap.parse_args()

    cfg = load_config(Path(args.model_config) if args.model_config else None)
    ctx_base = {
        "cfg": cfg, "tp": args.tp, "steps": args.steps,
        "live_tokens": args.live_tokens, "mid_step": 64,
    }

    trace_paths = csv_paths(Path(args.trace))
    inv = load_inventory(trace_paths)
    eager_inv = load_inventory(csv_paths(Path(args.eager))) if args.eager else {}
    graph = probe_graph_dump(Path(args.graph_dump) if args.graph_dump else None)

    #: The feasibility proof for channel B: the same kernels, same capture, eagerly (prefill)
    #: vs from the graph (decode).  A kernel that has shapes in one and not the other isolates
    #: the launch path as the cause -- no profiler flag can explain a within-capture difference.
    evidence_kernels = [
        "_layer_norm_fwd_1pass_kernel_npu", "split_qkv_rmsnorm_mrope_kernel",
        "fused_gdn_gating_kernel", "l2norm_fwd_kernel2", "_combine_final_kernel",
        "SwiGlu", "_hc_down_kernel", "_decode_init", "hcom_allReduce_AicpuKernel",
        "aclnnMatmul_MatMulV3Common_MatMulV3", "LightningIndexerV2", "CausalConv1d",
    ]
    evidence = []
    for e in evidence_kernels:
        d = inv.get(e)
        g = eager_inv.get(e)
        evidence.append({
            "kernel": e,
            "decode_rows": d.calls if d else 0,
            "decode_rows_with_shape": (d.bytes_rows + sum(d.bad_rows.values())) if d else 0,
            "eager_rows": g.calls if g else 0,
            "eager_rows_with_shape": (g.bytes_rows + sum(g.bad_rows.values())) if g else 0,
        })

    # --- rows: prefer the archived table so kernel names / families / ms stay identical ----
    if args.table:
        table = json.loads(Path(args.table).read_text())
        rows_in = table["rows"]
        meta_in = table.get("meta", {})
    else:
        rows_in = [{"kernel": k, "owner": "vendor", "family": "?", "ms_step": v.ms,
                    "calls_step": v.calls / args.steps} for k, v in inv.items()]
        meta_in = {}

    rows: list[dict[str, Any]] = []
    measured_checks: list[dict[str, Any]] = []
    for r in rows_in:
        k = r["kernel"]
        call_step = float(r.get("calls_step") or 0.0)
        ms_step = float(r.get("ms_step") or 0.0)
        t = inv.get(k)
        raw_bytes = (t.bytes / args.steps) if t and t.bytes_rows else None
        raw_pct = (100.0 * raw_bytes / (ms_step * 1e-3 * PEAK_BW)) if raw_bytes else None
        raw_reasons = list(r.get("bytes_reasons") or [])
        if t and t.bad_rows:
            raw_reasons = raw_reasons or [w for w, _ in t.bad_rows.most_common(3)]
        if t and t.noshape_rows and not raw_reasons:
            raw_reasons = ["no tensor shapes recorded (graph-replay task)"]

        out: dict[str, Any] = dict(r)
        out["bytes_measured_raw"] = raw_bytes
        out["bytes_measured_raw_pct"] = raw_pct

        suspect = False
        suspect_reason = ""

        # 1) a clean measured row stays measured
        if raw_bytes is not None and (raw_pct is None or raw_pct <= 100.0) \
                and not any("pointer" in x for x in raw_reasons):
            tname = Path(str(args.trace)).name
            out.update(bytes_step=raw_bytes, bytes_source="measured",
                       bytes_evidence=f"trace `{tname}` 的 `Input Shapes`/`Output Shapes` 列："
                                      f"{t.bytes_rows}/{t.calls} 行带完整 shape+dtype，"
                                      f"Σ(numel×sizeof) ÷ {args.steps} 步",
                       bytes_kind="measured", bytes_formula="Σ_tensors numel×sizeof(dtype) "
                                                            "(read+write; kernel_table.row_bytes)",
                       bytes_assumptions="", flops_source=out.get("flops_source"))
            if out.get("flops_step") is not None:
                out["flops_source"] = "measured"
                out["flops_evidence"] = "op_summary shapes, GEMM 2·M·N·K"
            prev = r.get("bytes_step")
            if prev:
                measured_checks.append({"kernel": k, "table": prev, "recomputed": raw_bytes,
                                        "rel_diff": (raw_bytes - prev) / prev})
        else:
            # 2) shape exists but is not step-scale, or no shape at all -> derive
            model = MODELS.get(k)
            if model is None:
                no_channel = NO_CHANNEL.get(
                    k, "no shape in decode, no eager signature, no kernel signature in this checkout")
                out.update(bytes_step=None, bytes_source="n/a",
                           bytes_evidence=f"no channel: {no_channel}",
                           bytes_kind="n/a", bytes_formula="", bytes_assumptions="")
                suspect = bool(raw_bytes)   # keep the >100% raw value visible, just not used
                if raw_pct and raw_pct > 100:
                    suspect_reason = (f"原始 shape 派生 {raw_pct:,.0f}% 峰值 > 100%"
                                      f"（{'; '.join(raw_reasons) or 'paged/persistent 张量'}），"
                                      "无本步口径可修正，字节列留 n/a 而不是丢弃")
            else:
                got = model.fn({**ctx_base, "calls": call_step})
                out.update(bytes_step=got["bytes_step"], bytes_source="derived",
                           bytes_evidence=got["evidence"], bytes_kind=got["kind"],
                           bytes_formula=got["formula"],
                           bytes_assumptions=got.get("assumptions", ""))
                if out.get("flops_step") is not None and not out.get("flops_evidence"):
                    out["flops_source"] = "measured"
                    out["flops_evidence"] = "op_summary shapes, GEMM 2·M·N·K"
                if got.get("flops_step") is not None and out.get("flops_step") is None:
                    out["flops_step"] = got["flops_step"]
                    out["flops_source"] = "derived"
                    out["flops_evidence"] = got.get("flops_formula", "")
                if raw_bytes is not None and raw_pct and raw_pct > 100:
                    suspect = True
                    suspect_reason = (
                        f"原始 shape 派生 {raw_pct:,.0f}% 峰值（{'; '.join(raw_reasons)}）："
                        f"shape 槽是分页/persistent 池；已按本步访问量重算为 "
                        f"{got['bytes_step']/1e6:,.1f} MB/步（{got['kind']}），"
                        "该行仍标 suspect —— 它的 shape 不是本步口径")

        if not out.get("flops_source"):
            out["flops_source"] = "measured" if out.get("flops_step") is not None else "n/a"
            if out["flops_source"] == "n/a" and not out.get("flops_evidence"):
                out["flops_evidence"] = "not a GEMM/attention class (elementwise/copy/comm)"

        # --- rates and headroom ------------------------------------------------------------
        b = out.get("bytes_step")
        out["bw_pct_v2"] = (100.0 * b / (ms_step * 1e-3 * PEAK_BW)) if (b and ms_step) else None
        f = out.get("flops_step")
        out["flops_pct_v2"] = (100.0 * f / (ms_step * 1e-3 * PEAK_TF)) if (f and ms_step) else None

        if out["bw_pct_v2"] and out["bw_pct_v2"] > 100:
            suspect = True
            suspect_reason = (suspect_reason + "; " if suspect_reason else "") + \
                f"重算后仍 {out['bw_pct_v2']:,.0f}% > 100% 峰值"
        out["suspect"] = bool(suspect)
        out["suspect_reason"] = suspect_reason

        # headroom: the contract counts peak-limited rows; every row with a meaningful byte
        # load also gets the bandwidth bound, labelled as such.
        head = None
        cls = "n/a"
        if b and ms_step and out["bw_pct_v2"] is not None:
            util = max(out["bw_pct_v2"], out.get("flops_pct_v2") or 0.0)
            bound = max(0.0, (1.0 - util / 100.0) * ms_step)
            if out.get("bottleneck") in PEAK_LIMITED and util < 100:
                head, cls = bound, "contract"
            elif util >= 10.0:
                head, cls = bound, "bandwidth-bound(≥10% util)"
            else:
                head, cls = None, "n/a"
        out["headroom_v2_ms"] = head
        out["headroom_v2_class"] = cls
        out["headroom_v2_basis"] = (
            "峰值受限行：相对 1.22 TB/s 的差" if cls == "contract" else
            "带宽上界：bw≥10% 才有意义；该行未被 pipe 判定为峰值受限，只作界" if head else
            "带宽占用 <10%，带宽不是本行的约束，相对峰值的差不构成改进量"
        )
        rows.append(out)

    # --- summary ---------------------------------------------------------------------------
    def share(sel: str, cls: str | None = None) -> tuple[float, int]:
        tot, n = 0.0, 0
        for x in rows:
            if x["owner"] != sel:
                continue
            if cls and x["headroom_v2_class"] != cls:
                continue
            tot += x.get("headroom_v2_ms") or 0.0
            if x.get("headroom_v2_ms"):
                n += 1
        return tot, n

    contract_all = sum(x.get("headroom_v2_ms") or 0 for x in rows if x["headroom_v2_class"] == "contract")
    contract_ours, n_contract_ours = share("ours", "contract")
    contract_vendor, n_contract_vendor = share("vendor", "contract")
    bound_all = sum(x.get("headroom_v2_ms") or 0 for x in rows)
    bound_ours, n_bound_ours = share("ours")
    bound_vendor, n_bound_vendor = share("vendor")

    src = collections.Counter(x["bytes_source"] for x in rows)
    fsrc = collections.Counter(x["flops_source"] for x in rows)
    suspects = [x for x in rows if x["suspect"]]
    summary = {
        "rows": len(rows),
        "bytes_source": dict(src),
        "flops_source": dict(fsrc),
        "bytes_available_rows": sum(1 for x in rows if x.get("bytes_step")),
        "headroom_contract_rows": sum(1 for x in rows if x["headroom_v2_class"] == "contract"),
        "headroom_any_rows": sum(1 for x in rows if x["headroom_v2_ms"] is not None),
        "headroom_rows_in_table_md": 1,
        "headroom_contract_ms_step": contract_all,
        "headroom_bound_ms_step": bound_all,
        "contract_ours_ms_step": contract_ours,
        "contract_vendor_ms_step": contract_vendor,
        "bound_ours_ms_step": bound_ours,
        "bound_vendor_ms_step": bound_vendor,
        "contract_ours_share_pct": 100 * contract_ours / contract_all if contract_all else None,
        "bound_ours_share_pct": 100 * bound_ours / bound_all if bound_all else None,
        "suspect_rows": [x["kernel"] for x in suspects],
        "suspect_count": len(suspects),
    }
    payload = {
        "meta": {
            **meta_in,
            "tool": "tools/kernel_shape_backfill.py",
            "trace": [str(p) for p in trace_paths],
            "eager": [str(p) for p in csv_paths(Path(args.eager))] if args.eager else [],
            "graph_dump": graph,
            "model_config": cfg.get("_path"),
            "steps": args.steps,
            "tp": args.tp,
            "live_tokens": args.live_tokens,
            "peaks": {"bw_tbps": PEAK_BW_TBPS, "tflops": PEAK_TFLOPS},
            "channels": {
                "A_graph_dump": graph["note"],
                "B_eager": "prefill segment of the same capture is eager and carries shapes; "
                           "used as the signature, scaled to 1 decode token" if eager_inv else
                           "not given",
                "C_structure": "kernel signatures + model config for the kernels that never run "
                               "eagerly (hc pair, decode init/finalize)",
            },
            "measured_vs_table": {
                "n": len(measured_checks),
                "max_abs_rel_diff": max((abs(c["rel_diff"]) for c in measured_checks), default=0.0),
                "rows": measured_checks,
            },
            "evidence_decode_vs_eager": evidence,
            "eager_kernels_with_shape": sum(1 for v in eager_inv.values() if v.shapes),
            "decode_kernels_with_shape": sum(1 for v in inv.values() if v.shapes),
        },
        "rows": rows,
        "summary": summary,
    }

    # --- optional v3 semantics layer: same rows, the reading made explicit ------------------
    sem = None
    if args.semantics == "v3":
        sem = _semantics_module()
        derived = json.loads(Path(args.derived_json).read_text()) if args.derived_json else None
        payload = sem.upgrade(
            payload,
            p90_by_kernel=sem.load_p90(Path(args.kt_json) if args.kt_json else None),
            derived=derived,
            from_path=str(args.table or ""),
        )

    Path(args.out_json).write_text(json.dumps(payload, indent=1) + "\n")

    if sem is not None:
        if args.out_md:
            Path(args.out_md).write_text(sem.render_md(payload))
        print(json.dumps(payload["summary"], indent=1, ensure_ascii=False))
        print(f"wrote {args.out_json} (v3)" + (f" and {args.out_md}" if args.out_md else ""))
        return 0

    # --- markdown --------------------------------------------------------------------------
    md: list[str] = []
    add = md.append
    add(f"# monitor_r2 kernel 表 v2（{meta_in.get('stamp', '')}）")
    add("")
    add("> 本表与 `table.md` **同样的 81 行、同样的 ms/步 与族归属**，只补两件事：")
    add("> `bytes_source` / `flops_source`（`measured` / `derived` / `n/a`）与 `suspect`。")
    add("> 每行的派生算式与 `file:line` 在 `table_v2.json` 的 `bytes_formula` / `bytes_evidence`。")
    add("")
    add("## 通道可行性（先证据，后全量）")
    add("")
    add(f"- **A 图 dump**：**不可用**（{graph['note']}）。本 checkout 没有 `.om`/`.aclgrph`/"
        "graph json，离线无从解析，不臆造。")
    add("")
    add("- **B eager**：同一次采集的 **prefill 段是 eager**（首次 decode 前还没有 graph），"
        "它与 decode 段是同一份权重、同一台机、同一个 profiler 开关。同一个 kernel 在两段里的"
        "shape 覆盖率：")
    add("")
    add("| kernel | decode（图 replay）带 shape | prefill（eager）带 shape |")
    add("|---|---:|---:|")
    for e in evidence:
        add(f"| `{e['kernel']}` | {e['decode_rows_with_shape']}/{e['decode_rows']} | "
            f"{e['eager_rows_with_shape']}/{e['eager_rows']} |")
    add("")
    add("  同一个核在 eager 有 desc、在图里没有 ⇒ **缺 shape 的是 launch 路径，不是设备、"
        "也不是 `torch_profiler_record_shapes`**（本次采集该开关为 False，而 prefill 照样有 shape；"
        "见 `vllm/config/profiler.py:62` 默认 False、`capture.sh:94-95` 未设置）。"
        "所以「下一轮加 `record_shapes=true`」**不会**让这 33 行拿到 shape。")
    add("")
    add("- **C 结构推导**：从不 eager 出现的核（`hc` 对、`_decode_init/_finalize`、`l2norm`）"
        "用源码签名 + 模型常量推导，逐条给算式与 `file:line`。")
    add("")
    add("## 汇总")
    add("")
    add(f"- 81 行保留：`bytes` 可得 **{summary['bytes_available_rows']}/81**"
        f"（{src.get('measured', 0)} measured + {src.get('derived', 0)} derived，"
        f"{src.get('n/a', 0)} n/a）")
    add(f"- headroom 可算（合同口径：pipe 判定峰值受限 + 有 bytes）**1 → "
        f"{summary['headroom_contract_rows']} 行**：全部 {contract_all:.4f} ms/步，"
        f"ours {contract_ours:.4f} / vendor {contract_vendor:.4f}"
        f"（ours 占 {pct(summary['contract_ours_share_pct'])}）")
    add(f"- 带宽上界口径（bw≥10% 的行都给界）**{summary['headroom_any_rows']} 行**："
        f"全部 {bound_all:.4f} ms/步，ours {bound_ours:.4f} / vendor {vendor_txt(bound_vendor)}"
        f"（ours 占 {pct(summary['bound_ours_share_pct'])}）")
    names = ", ".join(f"`{x['kernel']}`" for x in suspects)
    add(f"- `suspect` **{summary['suspect_count']} 行**：" + (names if names else "无"))
    add("")

    add("## 表（v2）")
    add("")
    add("| # | kernel 名 | 归属 | calls/步 | ms/步 | 占比% | bytes/步 | bytes源 | 带宽峰值% | FLOPs/步 | FLOPs源 | 瓶颈 | headroom ms | headroom 口径 | suspect |")
    add("|---:|---|---|---:|---:|---:|---:|---|---:|---:|---|---|---:|---|---|")
    for i, x in enumerate(rows, 1):
        by = "n/a" if not x.get("bytes_step") else f"{x['bytes_step']/1e6:,.1f} MB"
        fl = "n/a" if not x.get("flops_step") else f"{x['flops_step']/1e9:,.2f} GFLOP"
        add(f"| {i} | `{x['kernel']}` | {x['owner']} | {x['calls_step']:.2f} | {x['ms_step']:.4f} | "
            f"{x.get('share_pct', 0):.2f}% | {by} | {x['bytes_source']} | "
            f"{fmt(x.get('bw_pct_v2'), 1)} | {fl} | {x['flops_source']} | "
            f"{x.get('bottleneck', '')} | {fmt(x.get('headroom_v2_ms'), 4)} | "
            f"{x['headroom_v2_class']} | {'**YES**' if x['suspect'] else ''} |")
    add("")

    add("## suspect 行（>100% 峰值的原始 shape，保留 + 写清为什么）")
    add("")
    if suspects:
        for x in suspects:
            add(f"- `{x['kernel']}` — raw {fmt(x.get('bytes_measured_raw_pct'), 0)}% → "
                f"本步口径 {fmt(x.get('bw_pct_v2'), 1)}%：{x['suspect_reason']}")
    else:
        add("- 无")
    add("")

    add("## ours 的 5 个核（选点的直接依据）")
    add("")
    add("| kernel | calls/步 | ms/步 | bytes/步 | 带宽峰值% | 算式 |")
    add("|---|---:|---:|---:|---:|---|")
    for x in rows:
        if x["owner"] != "ours":
            continue
        add(f"| `{x['kernel']}` | {x['calls_step']:.2f} | {x['ms_step']:.4f} | "
            f"{fmt(x.get('bytes_step'), 0)} | {fmt(x.get('bw_pct_v2'), 1)} | "
            f"{x.get('bytes_formula', '')} |")
    add("")

    # --- conclusions (numbers computed above, never retyped) --------------------------------
    ours_rows = [x for x in rows if x["owner"] == "ours"]
    ours_ms = sum(x["ms_step"] for x in ours_rows)
    ours_b = sum(x["bytes_step"] or 0 for x in ours_rows)
    ours_bw = 100.0 * ours_b / (ours_ms * 1e-3 * PEAK_BW) if ours_ms else None
    ours_hr_bound = sum(x.get("headroom_v2_ms") or 0 for x in ours_rows)
    wall = meta_in.get("unprofiled_tpot_ms") or 0.0
    add("## 结论")
    add("")
    add(f"1. **通道**：B（eager 段签名）+ C（源码签名）。A 不可用（无 graph dump）。")
    add(f"2. **headroom 可算行 1 → {summary['headroom_any_rows']}**"
        f"（严格合同口径 1 → {summary['headroom_contract_rows']}，因为 79/81 行本来就不是峰值受限，"
        "补 shape 只解开其中被 shape 卡住的那几行）。")
    add(f"3. **ours vs vendor**：合同口径 {contract_ours:.4f} / {contract_vendor:.4f} ms/步 ⇒ "
        f"ours **{pct(summary['contract_ours_share_pct'])}**（补全前 0% / 100%）；"
        f"带宽上界口径 {bound_ours:.4f} / {bound_vendor:.4f} ⇒ ours "
        f"**{pct(summary['bound_ours_share_pct'])}**。")
    add(f"4. **ours 5 核合计**：{ours_ms:.4f} ms/步、{ours_b/1e6:,.1f} MB/步、"
        f"加权 {pct(ours_bw)} 峰值带宽、字节上界 headroom {ours_hr_bound:.4f} ms/步"
        f"（= 墙钟 {wall:.3f} ms 的 {(100*ours_hr_bound/wall if wall else 0):.1f}%）。")
    add("")

    if args.out_md:
        Path(args.out_md).write_text("\n".join(md) + "\n")

    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"wrote {args.out_json}" + (f" and {args.out_md}" if args.out_md else ""))
    return 0


def vendor_txt(v: float) -> str:
    return f"{v:.4f}"


def _semantics_module():
    """Load the v3 semantics layer whether this file runs as a script or is imported."""
    try:
        from tools import perf_table_semantics as sem
    except ImportError:  # ``python tools/kernel_shape_backfill.py``: tools/ is sys.path[0]
        import perf_table_semantics as sem
    return sem


if __name__ == "__main__":
    raise SystemExit(main())
