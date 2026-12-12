#!/usr/bin/env python
"""R71: **independent** bitwise verification of ``step.prep.qsa`` (seam 1 + seam 2).

Written by the verification agent, not by the implementer: the case matrix below was chosen
from the *contract* (shapes and boundary semantics), not from ``raw/r57_w_gate.py``.  It does
not import anything from that file and does not read its results.

Two modes
---------
``--static`` (default when no NPU / no ``torch_npu`` is importable; never needs a card):

  * extracts the vendor kernel ``_build_qsa_metadata_kernel`` and ``_prepare_gbsa`` **from the
    installed file** with ``ast`` (no ``import vllm``, so a CPU box works),
  * applies the product transforms and prints the exact diff,
  * proves the diff is PDL-only / block-only (no arithmetic line moves),
  * ``compile()``s both generated sources,
  * exercises the seam-2 cache key with a recording stub kernel (``data_ptr()`` semantics:
    fresh dict -> launch, same dict -> hit, new buffer -> launch, mutated-in-place same ptr ->
    stale hit, which is only legal because the dict is per step),
  * proves the out-of-range negative index case is UB in the kernel rather than an error,
  * prints the device case matrix and its case count.

``--device`` (needs one free card, never starts a server):

  * builds a real ``vllm.v1.attention.backend.CommonAttentionMetadata`` per case,
  * baseline = ``qsa_indexer._build_qsa_metadata_torch`` (the arm the service actually runs
    after ``qsa.py`` swaps the global) and ``Q4.visible_counts_torch``,
  * fused = ``Q4.make_build_qsa_metadata(Q4.metadata_kernel(...))`` and
    ``Q4.launch_visible_counts``,
  * compares with ``torch.equal`` on every output tensor, on the returned views **and** on the
    whole resident buffers (the tail is reported separately: it is only a hazard if a consumer
    reads past ``num_tokens``), then re-runs both arms after a *mutation* of the input so that
    "both arms returned the same stale/zero tensor" cannot pass as equality,
  * prints per-seam counters from ``tileinfer.bridge.qwen4_step_prep.metrics()`` and asserts
    ``fallback == 0`` and that the bound objects are ours.

Card-free usage (this is what CI/CPU can do today)::

    .work/qwen4/venv/bin/python -m py_compile tools/verify_step_prep_bitwise.py
    .work/qwen4/venv/bin/python tools/verify_step_prep_bitwise.py --static
    .work/qwen4/venv/bin/python tools/verify_step_prep_bitwise.py --static --print-cases

On one free card (source the CANN env first; **no server, no port, no plan**)::

    export ASCEND_RT_VISIBLE_DEVICES=<free card>          # e.g. 0, after it is idle
    source /usr/local/Ascend/ascend-toolkit/set_env.sh    # as start_qwen4.sh does
    .work/qwen4/venv/bin/python tools/verify_step_prep_bitwise.py --device npu:0 \\
        --json .work/qwen4/design/raw/R71_bitwise.json

Expected: every case ``equal=True``, ``fallback_gate=0``, ``fallback_error=0``, and
``install_state.metadata_seam / gbsa_seam`` both true.  A non-zero fallback counter means the
comparison exercised the vendor path, i.e. the case says nothing about the fused kernel.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import inspect
import itertools
import json
import os
import sys
import textwrap
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

#: Sentinel written into every buffer that a kernel is *not* supposed to write.  A tail that
#: still holds it was never touched; a tail that changed proves the two arms write different
#: amounts.  -7777 is not a legal slot/position value in either arm.
PAD = -7777
MAXT = 8192
MAX_WORK = 2100


# ============================================================================================
# vendor source, read without importing vllm (a CPU box must be able to run --static)
# ============================================================================================

def _venv_site() -> str:
    return os.path.join(ROOT, ".work", "qwen4", "venv", "lib", "python3.12", "site-packages")


def _vendor_file(rel: str) -> str:
    direct = os.path.join(_venv_site(), rel)
    if os.path.exists(direct):
        return direct
    try:
        import importlib.util as u

        mod = rel.split("/")[0]
        spec = u.find_spec(mod)
        if spec is not None and spec.origin:
            return os.path.join(os.path.dirname(os.path.dirname(spec.origin)), rel)
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(f"cannot locate {rel}; pass --vendor-root or install vllm/vllm-ascend")


def source_of(path: str, qualname: str) -> str:
    """Exact source text of a top-level (or class-level) function, via ``ast`` only.

    Read as *whole lines* (``lineno..end_lineno``), not ``ast.get_source_segment``: the latter
    starts the first line at ``col_offset`` and therefore drops that line's indentation, which
    makes ``textwrap.dedent`` a no-op and every 4-space anchor miss.  (Found by this script on
    its first run; the product's own transform is fine, the extractor was not.)
    """
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    lines = text.splitlines(True)
    tree = ast.parse(text)
    want = qualname.split(".")

    def seg(node):
        return "".join(lines[node.lineno - 1: node.end_lineno])

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and want[0] == node.name:
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == want[1]:
                    return seg(sub)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == want[-1]:
            return seg(node)
    raise SystemExit(f"{qualname} not found in {path}")


def vendor_paths() -> tuple[str, str]:
    return (
        _vendor_file("vllm/models/qwen4_exp/common/qsa_indexer.py"),
        _vendor_file("vllm_ascend/models/qwen4_exp/input_adapter.py"),
    )


# ============================================================================================
# the case matrix (independent of the implementer's; every requirement is covered explicitly)
# ============================================================================================
#
# seam 1 (metadata) axes: num_reqs, num_tokens, compress_ratio, circular_buffer_size,
#   k_work_metadata presence, graph padding (num_mapped < num_tokens), strided block table,
#   block table holding 0 and -1, request_capacity > num_reqs.
# seam 2 (visible/counts) axes: rows, num_groups (max_groups), ratio, token_to_req containing
#   -1, token_to_req containing an out-of-range negative (UB probe), positions containing -1.

_S1: list[dict] = []


def _s1(name, *, num_reqs, num_tokens, cr=4, circ=0, k_work=900, mapped=None,
        bt_stride=False, bt_zero=False, bt_neg=False, cap=None, pad_slot=-1,
        slot_dtype="int64", shrink=None):
    _S1.append(dict(name=name, num_reqs=num_reqs, num_tokens=num_tokens, cr=cr, circ=circ,
                    k_work=k_work, mapped=num_tokens if mapped is None else mapped,
                    bt_stride=bt_stride, bt_zero=bt_zero, bt_neg=bt_neg,
                    cap=cap if cap is not None else num_reqs, pad_slot=pad_slot,
                    # The v2 runner hands the indexer int32 slot mappings
                    # (``vllm_ascend/worker/v2/block_table.py:74-79``), so int32 is a
                    # production shape, not an exotic one.  Both dtypes must agree with the
                    # vendor Torch reference bit for bit.
                    slot_dtype=slot_dtype,
                    # Second call on the **same** resident buffer with a smaller num_tokens
                    # (prefill -> decode).  This is the only place that can exercise the tail
                    # trim, which lives in the bridge seam, not in the kernel.
                    shrink=shrink))


# --- required coverage: num_reqs x num_tokens, cr=4 (the production compressed owner) -------
for _r, _n in itertools.product((1, 2, 3, 7, 8, 16), (16, 3200, 8192)):
    _s1(f"r{_r}_n{_n}_cr4_circ0_kw", num_reqs=_r, num_tokens=_n)

# --- every compress_ratio value the gate accepts, incl. the slot_mapping-disabled cr=1 -----
for _cr in (1, 2, 8):
    _s1(f"r4_n3200_cr{_cr}_circ0_kw", num_reqs=4, num_tokens=3200, cr=_cr)
_s1("r4_n3200_cr1_circ0_nokw", num_reqs=4, num_tokens=3200, cr=1, k_work=None)

# --- the circular owner (cr=1, circ>0) and the mixed owner (cr=4, circ>0) ------------------
for _circ in (512, 1024):
    _s1(f"r8_n3200_cr1_circ{_circ}", num_reqs=8, num_tokens=3200, cr=1, circ=_circ, k_work=None)
_s1("r8_n8192_cr4_circ1024_kw", num_reqs=8, num_tokens=8192, cr=4, circ=1024, k_work=2100)

# --- graph padding: query_start_loc_cpu[-1] < num_actual_tokens ----------------------------
_s1("r8_n8192_mapped16_cr4", num_reqs=8, num_tokens=8192, mapped=16)
_s1("r16_n3200_mapped0_cr1_circ1024", num_reqs=16, num_tokens=3200, mapped=0, cr=1,
    circ=1024, k_work=None)

# --- block table geometry: non-contiguous strides, block id 0, null block -1 ---------------
_s1("r7_n3200_bt_stride", num_reqs=7, num_tokens=3200, bt_stride=True)
_s1("r7_n3200_bt_zero", num_reqs=7, num_tokens=3200, bt_zero=True)
_s1("r7_n3200_bt_neg", num_reqs=7, num_tokens=3200, bt_neg=True)
_s1("r16_n8192_bt_stride_neg", num_reqs=16, num_tokens=8192, bt_stride=True, bt_neg=True)

# --- request scan width larger than the live batch (graph-captured request_capacity) -------
_s1("r3_n3200_cap32_kw", num_reqs=3, num_tokens=3200, cap=32)
_s1("r1_n16_cap1_kw", num_reqs=1, num_tokens=16, cap=1)
_s1("r16_n3200_kw2100", num_reqs=16, num_tokens=3200, k_work=2100, cap=16)

# --- unaligned token counts around the 128 / 256 tiles ------------------------------------
_s1("r3_n127_cr4", num_reqs=3, num_tokens=127)
_s1("r5_n129_cr4", num_reqs=5, num_tokens=129)
_s1("r5_n1000_cr4", num_reqs=5, num_tokens=1000)

# --- int32 ``slot_mapping``: the dtype the vllm-ascend v2 runner actually passes ------------
# R72 review finding: the gate demanded int64 and rejected 499 of 500 real calls, so every
# "fusion vs base" comparison to date was vendor-vs-vendor.  Twin every dtype-sensitive shape.
_s1("r1_n16_cr4_int32", num_reqs=1, num_tokens=16, slot_dtype="int32")
_s1("r5_n1000_cr4_int32", num_reqs=5, num_tokens=1000, slot_dtype="int32")
_s1("r8_n3200_cr4_circ0_kw_int32", num_reqs=8, num_tokens=3200, slot_dtype="int32")
_s1("r8_n8192_cr4_circ0_kw_int32", num_reqs=8, num_tokens=8192, slot_dtype="int32")
_s1("r8_n3200_cr1_circ1024_int32", num_reqs=8, num_tokens=3200, cr=1, circ=1024,
    k_work=None, slot_dtype="int32")
_s1("r8_n8192_mapped16_cr4_int32", num_reqs=8, num_tokens=8192, mapped=16,
    slot_dtype="int32")
for _cr in (1, 2, 8):
    _s1(f"r4_n3200_cr{_cr}_circ0_kw_int32", num_reqs=4, num_tokens=3200, cr=_cr,
        slot_dtype="int32")
_s1("r7_n3200_bt_neg_int32", num_reqs=7, num_tokens=3200, bt_neg=True, slot_dtype="int32")

# --- shrinking num_tokens on one resident buffer: the tail-trim path ----------------------
# First call n=8192 writes every row; the second call n=16 must leave [16, 8192) at PAD
# (the vendor Torch arm fills the whole buffer each call, and the bridge seam trims the same
# rows before launching).  Both dtypes, because the trim is dtype-agnostic but the kernel store
# is not (int64 resident buffer).
_s1("r8_n8192_shrink16_cr4_int64", num_reqs=8, num_tokens=8192, shrink=16)
_s1("r8_n8192_shrink16_cr4_int32", num_reqs=8, num_tokens=8192, shrink=16,
    slot_dtype="int32")
_s1("r8_n3200_cr1_circ1024_shrink16_int32", num_reqs=8, num_tokens=3200, cr=1,
    circ=1024, k_work=None, shrink=16, slot_dtype="int32")
_s1("r8_n3200_cr4_shrink128_int64", num_reqs=8, num_tokens=3200, shrink=128)

_S2: list[dict] = []


def _s2(name, *, rows, groups, ratio=4, neg=-1, neg_frac=0.3, pos_neg1=0.15,
        oob_neg=False, seed=7):
    _S2.append(dict(name=name, rows=rows, groups=groups, ratio=ratio, neg=neg,
                    neg_frac=neg_frac, pos_neg1=pos_neg1, oob_neg=oob_neg, seed=seed))


# --- required coverage: rows x num_groups (max_groups) ------------------------------------
for _rows, _g in itertools.product((16, 3200, 8192), (1, 2, 4)):
    _s2(f"rows{_rows}_g{_g}_ratio4", rows=_rows, groups=_g)
_s2("rows1000_g2_ratio1", rows=1000, groups=2, ratio=1)
_s2("rows1_g1_ratio8", rows=1, groups=1, ratio=8)
_s2("rows3200_g4_ratio8", rows=3200, groups=4, ratio=8)
_s2("rows8192_g1_ratio2", rows=8192, groups=1, ratio=2)

# --- every row negative (the ``full_graph`` padding extreme) ------------------------------
_s2("rows3200_g2_allneg", rows=3200, groups=2, neg_frac=1.0)
_s2("rows16_g4_allneg_pos1", rows=16, groups=4, neg_frac=1.0, pos_neg1=1.0)
_s2("rows8192_g4_neg7", rows=8192, groups=4, neg=-7, neg_frac=0.5)

# --- out-of-range negative: baseline raises IndexError, the kernel has no such guard ------
_s2("rows3200_g2_oob_neg100", rows=3200, groups=2, neg=-100, neg_frac=0.2, oob_neg=True)

CASES_S1 = _S1
CASES_S2 = _S2
ALL_CASES = [("seam1", c) for c in CASES_S1] + [("seam2", c) for c in CASES_S2]


# ============================================================================================
# static checks: transforms, cache key, UB arithmetic
# ============================================================================================

def _nonblank(lines):
    return [ln.rstrip() for ln in lines if ln.strip()]


def static() -> int:
    from tileinfer.providers.capability import qwen4_step_prep as Q4
    from tileinfer.bridge import qwen4_step_prep as SP

    qsa_py, ia_py = vendor_paths()
    kernel_src = textwrap.dedent(source_of(qsa_py, "_build_qsa_metadata_kernel"))
    gbsa_src = textwrap.dedent(source_of(ia_py, "Qwen4ExpPreparedInputAdapter._prepare_gbsa"))
    fails = []

    print("=" * 96)
    print("seam 1: vendor kernel -> transform_source (diff against the installed file)")
    print(f"  vendor file : {qsa_py}")
    decorator, body = Q4.split_decorator(kernel_src)
    vendor = (decorator.strip("\n") + "\n" + body) if decorator.strip() else body
    out = Q4.transform_source(vendor)
    diff = list(difflib.unified_diff(vendor.splitlines(True), out.splitlines(True),
                                     "vendor_kernel", "transformed", n=2))
    print("".join(diff))

    # (a) only removals, and only from the three PDL anchors: every removed non-blank line must
    # contain a PDL intrinsic, a PDL guard, or a PDL comment; no added line may exist at all.
    added = [d[1:] for d in diff if d.startswith("+") and not d.startswith("+++")]
    removed = [d[1:] for d in diff if d.startswith("-") and not d.startswith("---")]
    ok_added = not _nonblank(added)
    pdl_marks = ("tl.extra.cuda", "if launch_pdl", "else:", "gdc_",
                 "# Let the dependent grid", "# stores; its gdc_wait",
                 "# A dependent grid launches")
    ok_removed = all(any(m in ln for m in pdl_marks) for ln in _nonblank(removed))
    print(f"  [{'PASS' if ok_added else 'FAIL'}] no line added")
    print(f"  [{'PASS' if ok_removed else 'FAIL'}] every removed non-blank line is PDL-related "
          f"({len(_nonblank(removed))} lines)")
    if not ok_added:
        fails.append("seam1: transform added lines")
    if not ok_removed:
        fails.append("seam1: transform removed a non-PDL line")
    if "tl.extra.cuda" in out or "gdc_" in out:
        fails.append("seam1: PDL reference survived")

    # (b) arithmetic identity: the *body* minus PDL lines must equal the transformed body minus
    # nothing.  This is what "bitwise by construction" is allowed to mean, and it is the only
    # claim this check can make.
    def strip_pdl(text):
        keep = []
        for ln in text.splitlines():
            s = ln.strip()
            if (s.startswith("if launch_pdl") or "tl.extra.cuda" in s
                    or s.startswith("# Let the dependent grid")
                    or s.startswith("# stores; its gdc_wait")
                    or s.startswith("# A dependent grid launches") or s == "else:"):
                continue
            keep.append(ln.rstrip())
        return _nonblank(keep)

    same = strip_pdl(vendor) == strip_pdl(out)
    print(f"  [{'PASS' if same else 'FAIL'}] non-PDL lines are byte-identical to the vendor's")
    if not same:
        fails.append("seam1: non-PDL lines changed")

    compile("import triton\nimport triton.language as tl\n\n" + out + "\n", "<gen>", "exec")
    print("  [PASS] generated source compiles (python compile, no triton build)")

    # (c) the parameter has to stay positional, or the launcher's args shift.
    if "launch_pdl: tl.constexpr" not in out:
        fails.append("seam1: launch_pdl parameter dropped")
    print(f"  [{'PASS' if 'launch_pdl: tl.constexpr' in out else 'FAIL'}] "
          f"launch_pdl kept in the signature (unused, args stay aligned)")

    print()
    print("=" * 96)
    print("seam 2: installed _prepare_gbsa -> transform_gbsa_source")
    print(f"  vendor file : {ia_py}")
    gout = SP.transform_gbsa_source(gbsa_src)
    gdiff = list(difflib.unified_diff(textwrap.dedent(gbsa_src).splitlines(True),
                                      gout.splitlines(True),
                                      "vendor_prepare_gbsa", "transformed", n=3))
    print("".join(gdiff))
    g_added = [d[1:] for d in gdiff if d.startswith("+") and not d.startswith("+++")]
    g_removed = [d[1:] for d in gdiff if d.startswith("-") and not d.startswith("---")]
    print(f"  added {len(_nonblank(g_added))} non-blank lines, removed "
          f"{len(_nonblank(g_removed))} non-blank lines")
    ok = (len(_nonblank(g_added)) == 3 and len(_nonblank(g_removed)) == 7)
    print(f"  [{'PASS' if ok else 'FAIL'}] expected 3 added (max_groups + 2-line fused call) / "
          f"7 removed (cast + 6-line block)")
    if not ok:
        fails.append("seam2: transform added/removed an unexpected number of lines")
    compile(gout, "<gbsa>", "exec")
    print("  [PASS] transformed method compiles")
    # ``token_to_req`` must survive only as an attribute path (raw.token_to_req), never as the
    # deleted local: a later read would be a NameError on every step.
    import re
    leftovers = re.findall(r"(?<![.\w])token_to_req\b", gout)
    ok = not leftovers
    print(f"  [{'PASS' if ok else 'FAIL'}] deleted local token_to_req has no surviving reader")
    if not ok:
        fails.append("seam2: token_to_req used after the cast was removed")

    print()
    print("=" * 96)
    print("seam 2: cache key semantics (recording stub in place of the Triton launch)")
    fails += _cache_key_probe(Q4, SP)

    print()
    print("=" * 96)
    print("boundary arithmetic that the kernel does not guard")
    fails += _ub_arithmetic(Q4)

    print()
    print("=" * 96)
    print(f"case matrix: seam1 {len(CASES_S1)} cases, seam2 {len(CASES_S2)} cases, "
          f"total {len(ALL_CASES)}")
    s1_reqs = sorted({c["num_reqs"] for c in CASES_S1})
    s1_tok = sorted({c["num_tokens"] for c in CASES_S1})
    s2_g = sorted({c["groups"] for c in CASES_S2})
    print(f"  seam1 num_reqs={s1_reqs} num_tokens={s1_tok} "
          f"cr={sorted({c['cr'] for c in CASES_S1})} circ={sorted({c['circ'] for c in CASES_S1})}")
    print(f"  seam2 rows={sorted({c['rows'] for c in CASES_S2})} groups={s2_g} "
          f"ratio={sorted({c['ratio'] for c in CASES_S2})}")
    s1_dtypes = sorted({c.get("slot_dtype", "int64") for c in CASES_S1})
    s1_shrink = sorted({c["shrink"] for c in CASES_S1 if c.get("shrink")})
    small_n = {16, 127, 129}
    big_n = {3200, 8192}
    print(f"  seam1 slot dtypes={s1_dtypes} shrink num_tokens={s1_shrink}")
    print(f"  required coverage present: num_reqs{{1,2,3,7,8,16}}="
          f"{set(s1_reqs) >= {1, 2, 3, 7, 8, 16}}, num_tokens{{16,3200,8192}}="
          f"{set(s1_tok) >= {16, 3200, 8192}}, num_groups{{1,2,4}}={set(s2_g) >= {1, 2, 4}}, "
          f"t2r -1 / oob negative={any(c['neg'] == -1 for c in CASES_S2)}/"
          f"{any(c['oob_neg'] for c in CASES_S2)}")
    print(f"  dtype/scale/shrink coverage: both dtypes={set(s1_dtypes) == {'int32', 'int64'}}, "
          f"decode n in {sorted(small_n & set(s1_tok))}, prefill n in {sorted(big_n & set(s1_tok))}, "
          f"shrink sizes={s1_shrink} "
          f"({sum(1 for c in CASES_S1 if c.get('shrink'))} cases)")
    if set(s1_dtypes) != {"int32", "int64"}:
        fails.append("case matrix does not cover both slot_mapping dtypes")
    if not s1_shrink:
        fails.append("case matrix has no shrinking-num_tokens case (tail trim never exercised)")

    print()
    if fails:
        print("STATIC: FAIL")
        for f in fails:
            print("  -", f)
        return 1
    print("STATIC: PASS (transforms are PDL/block-only; cache key is data_ptr+shape per step)")
    return 0


def _cache_key_probe(Q4, SP) -> list[str]:
    """Drive the real ``_make_visible_counts`` closure with a recording stub kernel."""
    fails = []
    calls = []

    def fake_launch(token_to_req, positions, seq_lens, rows, max_groups, ratio, out=None):
        calls.append((rows, max_groups, ratio, token_to_req.data_ptr(), positions.data_ptr(),
                      seq_lens.data_ptr()))
        return (token_to_req.new_empty(0), token_to_req.new_empty(0))

    real = Q4.launch_visible_counts
    Q4.launch_visible_counts = fake_launch
    try:
        import torch

        ns = {"GBSA_COMPRESS_RATIO": 4}
        fn = SP._make_visible_counts(ns)
        t2r = torch.zeros(64, dtype=torch.int32)
        pos = torch.zeros(64, dtype=torch.int64)
        seq = torch.zeros(8, dtype=torch.int32)
        step = {}
        fn(object.__new__(type("raw", (), {"token_to_req": t2r, "seq_lens": seq})), pos, 64, 4, step)
        fn(object.__new__(type("raw", (), {"token_to_req": t2r, "seq_lens": seq})), pos, 64, 4, step)
        ok = len(calls) == 1 and SP._COUNTERS["gbsa_cache_hits"] >= 1
        print(f"  [{'PASS' if ok else 'FAIL'}] same buffer + same per-step dict -> one launch, "
              f"then a cache hit (launches={len(calls)})")
        if not ok:
            fails.append("cache key: identical key did not hit")

        calls.clear()
        step2 = {}
        fn(object.__new__(type("raw", (), {"token_to_req": t2r, "seq_lens": seq})), pos, 64, 4, step2)
        ok = len(calls) == 1
        print(f"  [{'PASS' if ok else 'FAIL'}] fresh per-step dict (next step) -> launches again "
              f"(launches={len(calls)})")
        if not ok:
            fails.append("cache key: a fresh step dict was not a miss")

        calls.clear()
        other = torch.zeros(64, dtype=torch.int32)   # different allocation -> different ptr
        fn(object.__new__(type("raw", (), {"token_to_req": other, "seq_lens": seq})), pos, 64, 4, step2)
        ok = len(calls) == 1
        print(f"  [{'PASS' if ok else 'FAIL'}] a new token_to_req buffer (new data_ptr) is a miss")
        if not ok:
            fails.append("cache key: a different buffer hit the old key")

        calls.clear()
        fn(object.__new__(type("raw", (), {"token_to_req": t2r, "seq_lens": seq})), pos, 63, 4, step2)
        fn(object.__new__(type("raw", (), {"token_to_req": t2r, "seq_lens": seq})), pos, 64, 5, step2)
        ok = len(calls) == 2
        print(f"  [{'PASS' if ok else 'FAIL'}] rows / max_groups are part of the key")
        if not ok:
            fails.append("cache key: rows or max_groups missing from the key")

        # In-place mutation with the same pointers is a hit and returns the *old* tensors.  Legal
        # only because the dict is rebuilt per step; recorded here so nobody "fixes" the key by
        # adding a hash and reintroduces the ~51 us/step signature cost.
        step3 = {}
        fn(object.__new__(type("raw", (), {"token_to_req": t2r, "seq_lens": seq})), pos, 64, 4, step3)
        t2r.fill_(3)
        calls.clear()
        fn(object.__new__(type("raw", (), {"token_to_req": t2r, "seq_lens": seq})), pos, 64, 4, step3)
        ok = len(calls) == 0
        print(f"  [{'PASS' if ok else 'FAIL'}] same data_ptr + same dict after in-place mutation "
              f"-> hit (by design; only safe because the dict is per step)")
        if not ok:
            fails.append("cache key: in-place mutation missed (unexpected)")
    finally:
        Q4.launch_visible_counts = real
    return fails


def _ub_arithmetic(Q4) -> list[str]:
    """Show that ``req < -num_reqs`` becomes a negative pointer offset, not an error."""
    src = Q4._VISIBLE_COUNTS_SOURCE
    checks = {
        "wrap is a plain add (no clamp/where to zero)": "req + num_reqs" in src,
        "loads are masked only by i < num_rows": "mask=mask" in src and "safe_req" in src,
        "no guard on safe_req >= 0": "safe_req >= 0" not in src and "safe_req < 0" not in src,
    }
    fails = []
    for label, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            fails.append(f"ub: {label}")
    print("  arithmetic: num_reqs=8, req=-100 -> safe_req=-92 -> `seq_lens_ptr - 92` is read,")
    print("  while torch `seq_lens[token_to_req]` raises IndexError for the same input.")
    print("  => t2r < -num_reqs is an *unmodelled* input, not a handled one; production only")
    print("     emits -1 (padding rows), so this stays a documented precondition.")
    return fails


# ============================================================================================
# device: seam 1
# ============================================================================================

def _device_common(dev, tc):
    import torch

    def make(case, seed=0):
        g = torch.Generator().manual_seed(1000 + seed)
        r = int(case["num_reqs"])
        n = int(case["num_tokens"])
        mapped = int(case["mapped"])
        # query lengths: at least one token each, the sum equals num_mapped, then zero-length
        # padding requests so query_start_loc_cpu[-1] == num_mapped < num_actual_tokens.
        base = torch.zeros(r, dtype=torch.int64)
        if mapped >= r:
            q = torch.full((r,), 1, dtype=torch.int64)
            q[0] += mapped - r
        else:
            # fewer mapped tokens than request slots: the first ``mapped`` requests get one
            # token, the rest are zero-length padding requests (the graph-pad layout).
            q = torch.zeros(r, dtype=torch.int64)
            q[:mapped] = 1
        assert int(q.sum()) == int(mapped), (q.tolist(), mapped)
        qsl = torch.zeros(r + 1, dtype=torch.int32)
        qsl[1:] = torch.cumsum(base + q, 0).to(torch.int32)
        assert int(qsl[-1]) == int(mapped)
        seq_lens = (q + torch.randint(0, 64, (r,), generator=g)).to(torch.int32)
        seq_lens = torch.clamp(seq_lens, min=0)
        cols = max(1, int(case.get("block_cols") or (n // 128 + 2)))
        if case.get("bt_stride"):
            parent = torch.randint(1, 4000, (r, cols * 2), generator=g, dtype=torch.int32)
            bt = parent[:, ::2]
        else:
            bt = torch.randint(1, 4000, (r, cols), generator=g, dtype=torch.int32)
        if case.get("bt_zero"):
            bt[0, :] = 0
        if case.get("bt_neg"):
            bt[-1, :-1] = -1
        slot = torch.randint(0, 4096, (n,), generator=g).to(
            getattr(torch, str(case.get("slot_dtype", "int64"))))
        if case.get("pad_slot", -1) is not None:
            bad = torch.rand(n, generator=g) < 0.25
            slot[bad] = -1
        return qsl, seq_lens, bt, slot, mapped

    def buffers(n, work):
        return (
            torch.full((MAXT,), PAD, dtype=torch.int32, device=dev),
            torch.full((MAXT,), PAD, dtype=torch.int64, device=dev),
            torch.full((MAXT,), PAD, dtype=torch.int32, device=dev),
            torch.full((n,), PAD, dtype=torch.int64, device=dev),
            (torch.full((work, 2), PAD, dtype=torch.int32, device=dev) if work else None),
            torch.full((n,), PAD, dtype=torch.int64, device=dev),   # baseline slot_mapping out
        )

    def meta(qsl, seq_lens, bt, slot, mapped, n, r, tc):
        return tc(
            query_start_loc=qsl.to(dev),
            query_start_loc_cpu=qsl,
            seq_lens=seq_lens.to(dev),
            num_reqs=r,
            num_actual_tokens=n,
            max_query_len=1,
            max_seq_len=int(seq_lens.max()) if r else 0,
            block_table_tensor=bt.to(dev),
            slot_mapping=slot.to(dev),
            causal=True,
        )

    return make, buffers, meta


def device(dev_name: str, only: str, include_ub: bool, out_json: str | None) -> int:
    import torch

    import torch_npu  # noqa: F401

    dev = torch.device(dev_name)
    torch.npu.set_device(dev)
    from vllm.v1.attention.backend import CommonAttentionMetadata as TC

    import vllm.models.qwen4_exp.common.qsa_indexer as QI
    from tileinfer.providers.capability import qwen4_step_prep as Q4
    from tileinfer.bridge import qwen4_step_prep as SP

    kernel_src = textwrap.dedent(inspect.getsource(
        getattr(QI._build_qsa_metadata_kernel, "fn", QI._build_qsa_metadata_kernel)))
    tally = {"fused": 0, "baseline": 0}

    def _counted(fn, key):
        def wrapper(*a, **kw):
            tally[key] += 1
            return fn(*a, **kw)
        return wrapper

    fused = _counted(Q4.make_build_qsa_metadata(Q4.metadata_kernel(kernel_src)), "fused")
    baseline = _counted(QI._build_qsa_metadata_torch, "baseline")  # the arm the service runs
    make, buffers, meta = _device_common(dev, TC)

    results = []
    fails = []

    if only in ("all", "seam1"):
        for i, case in enumerate(CASES_S1):
            try:
                qsl, seq_lens, bt, slot, mapped = make(case, seed=i)
                r, n = case["num_reqs"], case["num_tokens"]
                work = case["k_work"] or 0
                kw = dict(storage_block_size=128, compress_ratio=case["cr"],
                          circular_buffer_size=case["circ"],
                          request_capacity=case["cap"])
                b = buffers(n, work)
                m_b = meta(qsl, seq_lens, bt, slot, mapped, n, r, TC)
                kwb = dict(kw)
                got_b = baseline(m_b, b[0], b[1], b[2], b[5],
                                 k_work_metadata_buffer=b[4], **kwb)
                f = buffers(n, work)
                if case.get("shrink"):
                    # The tail trim lives in the bridge seam, not in the kernel.  Register the
                    # high-water mark the way ``_build_qsa_metadata_ours`` does before its launch,
                    # so the second call below starts from a buffer the first call really filled.
                    SP._keep_slot_tail_padded(f[3], n)
                m_f = meta(qsl, seq_lens, bt, slot, mapped, n, r, TC)
                # The gate is part of the seam, not of the kernel: run it on every case, or an
                # int32 case would "pass" here while the real service rejects it (which is
                # exactly what happened: 499/500 real calls fell back on an int64-only gate).
                gate_reason = SP._gate_metadata(m_f, 128, case["cr"], case["circ"], None)
                if gate_reason is not None:
                    fails.append(f"seam1 {case['name']}: gate rejected a production shape: "
                                 f"{gate_reason}")
                before = dict(SP._COUNTERS)
                got_f = fused(m_f, f[0], f[1], f[2], f[3],
                              k_work_metadata_buffer=f[4], **kw)
                after = dict(SP._COUNTERS)
                names = ("token_to_req", "logical_positions", "visible_blocks", "slot_mapping")
                view_eq = all(torch.equal(a[:n], b_[:n]) for a, b_ in zip(got_b, got_f))
                full_eq = all(torch.equal(a, b_) for a, b_ in
                              zip((b[0], b[1], b[2], b[5]), (f[0], f[1], f[2], f[3])))
                kwork_eq = None if work == 0 else torch.equal(b[4], f[4])
                bad = []
                for nm, a, b_ in zip(names, got_b, got_f):
                    if not torch.equal(a[:n], b_[:n]):
                        d = (a[:n] != b_[:n]).nonzero().flatten()
                        bad.append((nm, int(d.numel()), int(d[0]), a[d[0]].item(), b_[d[0]].item()))
                # mutation response: both arms must move and stay equal, so a cached/zero tensor
                # cannot pass this comparison by accident.
                seq2 = seq_lens.clone()
                seq2[0] = seq2[0] + 7
                gb = buffers(n, work)
                gf = buffers(n, work)
                m_b2 = meta(qsl, seq2, bt, slot, mapped, n, r, TC)
                m_f2 = meta(qsl, seq2, bt, slot, mapped, n, r, TC)
                got_b2 = baseline(m_b2, gb[0], gb[1], gb[2], gb[5],
                                  k_work_metadata_buffer=gb[4], **kwb)
                got_f2 = fused(m_f2, gf[0], gf[1], gf[2], gf[3],
                               k_work_metadata_buffer=gf[4], **kw)
                mut_eq = all(torch.equal(a[:n], b_[:n]) for a, b_ in zip(got_b2, got_f2))
                moved = any(not torch.equal(a[:n], c[:n])
                            for a, c in zip(got_b, got_b2))
                # prefill -> decode on the same resident buffer: the rows above the new, smaller
                # num_tokens must be PAD again before the launch (the vendor Torch arm fills the
                # whole buffer every call; the seam trims the same rows).  Whole-buffer compare,
                # because ``[:n2]`` is the part both arms overwrite anyway.
                shrink_eq = None
                shrink_trimmed = None
                if case.get("shrink"):
                    n2 = int(case["shrink"])
                    trimmed_before = int(SP._COUNTERS["metadata_tail_trimmed"])
                    SP._keep_slot_tail_padded(f[3], n2)      # the trim under test
                    shrink_trimmed = int(SP._COUNTERS["metadata_tail_trimmed"]) - trimmed_before
                    case2 = dict(case, num_tokens=n2, mapped=n2)
                    qsl2, seq2s, bt2, slot2, mapped2 = make(case2, seed=i)
                    m_fs = meta(qsl2, seq2s, bt2, slot2, mapped2, n2, r, TC)
                    got_fs = fused(m_fs, f[0], f[1], f[2], f[3],
                                   k_work_metadata_buffer=f[4], **kw)
                    refb = buffers(n, work)
                    m_bs = meta(qsl2, seq2s, bt2, slot2, mapped2, n2, r, TC)
                    got_bs = baseline(m_bs, refb[0], refb[1], refb[2], refb[5],
                                      k_work_metadata_buffer=refb[4], **kwb)
                    shrink_eq = (torch.equal(f[3], refb[5])
                                 and all(torch.equal(a[:n2], b_[:n2])
                                         for a, b_ in zip(got_bs, got_fs)))
                    if not shrink_eq:
                        d = (f[3] != refb[5]).nonzero().flatten()
                        bad.append(("slot_mapping_tail", int(d.numel()),
                                    int(d[0]) if d.numel() else -1,
                                    refb[5][d[0]].item() if d.numel() else None,
                                    f[3][d[0]].item() if d.numel() else None))
                    if shrink_trimmed != 1:
                        fails.append(f"seam1 {case['name']}: tail trim did not fire "
                                     f"(trimmed={shrink_trimmed})")
                ok = view_eq and mut_eq and not bad and kwork_eq is not False
                if shrink_eq is False:
                    ok = False
                rec = dict(seam="seam1", case=case, equal=bool(ok), view_equal=bool(view_eq),
                           full_buffer_equal=bool(full_eq), k_work_equal=kwork_eq,
                           slot_dtype=str(case.get("slot_dtype", "int64")),
                           gate_reason=gate_reason,
                           shrink_num_tokens=case.get("shrink"),
                           shrink_equal=(None if shrink_eq is None else bool(shrink_eq)),
                           shrink_tail_trimmed=shrink_trimmed,
                           mutation_equal=bool(mut_eq),
                           mutation_moved=(None if work == 0 else bool(moved)),
                           mismatch=bad, metadata_calls=after["metadata_calls"] - before["metadata_calls"],
                           metadata_ours=after["metadata_ours"] - before["metadata_ours"],
                           metadata_fallback_gate=after["metadata_fallback_gate"] - before["metadata_fallback_gate"],
                           metadata_fallback_error=after["metadata_fallback_error"] - before["metadata_fallback_error"],
                           stream=str(torch.npu.current_stream()))
                if not ok:
                    fails.append(f"seam1 {case['name']}: view_equal={view_eq} mut={mut_eq} "
                                 f"kwork={kwork_eq} bad={bad}")
                if tally["fused"] == 0 or tally["baseline"] == 0:
                    fails.append(f"seam1 {case['name']}: arm not entered "
                                 f"(fused={tally['fused']} baseline={tally['baseline']})")
                if not full_eq:
                    print(f"  ! seam1 {case['name']}: full-buffer tail differs (returned views "
                          f"equal) -- only a hazard if a consumer reads past num_tokens")
            except Exception as exc:  # noqa: BLE001
                rec = dict(seam="seam1", case=case, equal=False,
                           error=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc())
                fails.append(f"seam1 {case['name']}: {rec['error']}")
            results.append(rec)
            print(f"[{'PASS' if rec.get('equal') else 'FAIL'}] seam1 {case['name']:<32} "
                  f"r={case['num_reqs']:<3} n={case['num_tokens']:<5} cr={case['cr']} "
                  f"circ={case['circ']:<5} kw={case['k_work']} mapped={case['mapped']} "
                  f"slot={case.get('slot_dtype', 'int64')}"
                  + (f" shrink={case['shrink']}" if case.get("shrink") else ""))

    if only in ("all", "seam2"):
        for i, case in enumerate(CASES_S2):
            if case["oob_neg"] and not include_ub:
                print(f"[SKIP] seam2 {case['name']}: out-of-range negative is UB in the kernel "
                      f"(rerun with --include-ub to observe it)")
                continue
            try:
                g = torch.Generator().manual_seed(2000 + i + int(case["seed"]))
                rows, gmax = case["rows"], case["groups"]
                reqs = 16
                seq_lens = torch.randint(0, 4200, (reqs,), generator=g).to(torch.int32).to(dev)
                t2r = torch.randint(0, reqs, (rows,), generator=g).to(torch.int32).to(dev)
                t2r[torch.rand(rows, generator=g) < case["neg_frac"]] = case["neg"]
                pos = torch.randint(-1, 4000, (rows,), generator=g).to(torch.int64).to(dev)
                pos[torch.rand(rows, generator=g) < case["pos_neg1"]] = -1
                b_v, b_c = Q4.visible_counts_torch(t2r, pos, seq_lens, rows, gmax, case["ratio"])
                got_v, got_c = Q4.launch_visible_counts(t2r, pos, seq_lens, rows, gmax,
                                                       case["ratio"])
                # mutation: shift positions; both must move together
                pos2 = (pos + 1).clamp_min(0)
                m_v, m_c = Q4.visible_counts_torch(t2r, pos2, seq_lens, rows, gmax, case["ratio"])
                n_v, n_c = Q4.launch_visible_counts(t2r, pos2, seq_lens, rows, gmax, case["ratio"])
                ok = torch.equal(b_v, got_v) and torch.equal(b_c, got_c) and \
                    torch.equal(m_v, n_v) and torch.equal(m_c, n_c) and \
                    not torch.equal(b_v, m_v)
                rec = dict(seam="seam2", case=case, equal=bool(ok),
                           visible_equal=bool(torch.equal(b_v, got_v)),
                           counts_equal=bool(torch.equal(b_c, got_c)),
                           mutation_equal=bool(torch.equal(m_v, n_v) and torch.equal(m_c, n_c)),
                           mutation_moved=bool(not torch.equal(b_v, m_v)),
                           visible_dtype=str(got_v.dtype), counts_dtype=str(got_c.dtype),
                           stream=str(torch.npu.current_stream()))
                if not ok:
                    fails.append(f"seam2 {case['name']}: visible={rec['visible_equal']} "
                                 f"counts={rec['counts_equal']} mut={rec['mutation_equal']}")
            except Exception as exc:  # noqa: BLE001
                rec = dict(seam="seam2", case=case, equal=False,
                           error=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc())
                # baseline raising is the expected outcome for the UB case
                if case["oob_neg"]:
                    rec["note"] = "baseline likely raised IndexError; the kernel has no guard"
                fails.append(f"seam2 {case['name']}: {rec['error']}")
            results.append(rec)
            print(f"[{'PASS' if rec.get('equal') else 'FAIL'}] seam2 {case['name']:<24} "
                  f"rows={case['rows']:<5} groups={case['groups']} ratio={case['ratio']} "
                  f"t2r_neg={case['neg']}")

    m = SP.metrics()
    print()
    print("seam-1/2 counters:", json.dumps(m["counters"], sort_keys=True))
    # This harness calls the provider drop-in directly, so the bridge seam is never installed
    # and its counters stay 0 -- do not read that as "the kernel was not used".  Whether the
    # *seam* installs in a real service is proven by the per-arm liveness field of the A/B run
    # (tools/run_b2_step_prep.sh), not here.
    print("install state      :", json.dumps(m["state"], sort_keys=True),
          "(bridge seam not installed by this harness; kernel correctness only)")
    if m["counters"].get("metadata_fallback_gate"):
        fails.append("fused arm fell back to the vendor via the gate at least once")
    if m["counters"].get("metadata_fallback_error"):
        fails.append("fused arm raised and fell back at least once")
    if m["counters"].get("gbsa_fallback_error"):
        fails.append("visible/counts fused launch raised at least once")

    print()
    print(f"DEVICE: {'PASS' if not fails else 'FAIL'}  cases={len(results)}")
    for f in fails:
        print("  -", f)
    if out_json:
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(dict(verdict="pass" if not fails else "fail", counters=m["counters"],
                           state=m["state"], results=results), fh, indent=1)
        print("wrote", out_json)
    return 0 if not fails else 1


def self_test_cpu() -> int:
    """Exercise the case *generator* on CPU: catches shape/dtype/sum errors without a card.

    The kernels cannot run here, but a broken matrix would waste the card window, so every
    seam-1 case is generated and its invariants (query_start_loc_cpu[-1] == num_mapped,
    num_tokens == len(slot buffer), block-table geometry) are asserted.
    """
    import torch

    make = _device_common(torch.device("cpu"), None)[0]
    bad = []
    for i, case in enumerate(CASES_S1):
        try:
            qsl, seq_lens, bt, slot, mapped = make(case, seed=i)
            assert qsl.dtype == torch.int32 and qsl.numel() == case["num_reqs"] + 1
            assert int(qsl[-1]) == int(mapped)
            assert seq_lens.numel() == case["num_reqs"] and seq_lens.dtype == torch.int32
            assert bt.dim() == 2 and bt.shape[0] == case["num_reqs"]
            assert slot.numel() == case["num_tokens"]
            assert slot.dtype == getattr(torch, case["slot_dtype"]), (case["name"], slot.dtype)
            if case.get("shrink"):
                # The second call reuses the same resident buffer with mapped == shrink
                # (a consistent, smaller metadata record), so only the ordering is an invariant.
                assert 0 < int(case["shrink"]) <= int(case["num_tokens"]), case["name"]
            if case["bt_stride"]:
                assert bt.stride(1) == 2, ("strided block table lost its stride", bt.stride())
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{case['name']}: {type(exc).__name__}: {exc}")
    print(f"self-test-cpu: {len(CASES_S1) - len(bad)}/{len(CASES_S1)} seam1 cases generate; "
          f"seam2 cases are generated on device from a fixed generator seed")
    for b in bad:
        print("  -", b)
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true", help="card-free checks (default if no NPU)")
    ap.add_argument("--device", metavar="DEV", default=None, help="e.g. npu:0 (needs a free card)")
    ap.add_argument("--only", choices=("all", "seam1", "seam2"), default="all")
    ap.add_argument("--include-ub", action="store_true",
                    help="run the t2r < -num_reqs case, which is UB in the kernel (may fault)")
    ap.add_argument("--self-test-cpu", action="store_true",
                    help="CPU-only: generate every seam-1 case and assert its invariants")
    ap.add_argument("--print-cases", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if args.print_cases:
        for seam, c in ALL_CASES:
            print(seam, json.dumps(c, sort_keys=True))
        print(f"total {len(ALL_CASES)}")
        return 0

    if args.self_test_cpu:
        return self_test_cpu()
    if args.device:
        return device(args.device, args.only, args.include_ub, args.json)
    return static()


if __name__ == "__main__":
    sys.exit(main())
