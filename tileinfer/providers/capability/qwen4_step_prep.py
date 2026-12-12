"""Qwen4 QSA **step-prep integer chain**: 219 host launches per decode step -> 2-3.

What it replaces
----------------
Two per-step, out-of-graph, pure-integer entry points:

1. ``vllm/models/qwen4_exp/common/qsa_indexer.py::build_qsa_metadata``  (module global).
   vllm-ascend swaps this global for ``_build_qsa_metadata_torch`` (``qsa.py:823``) because the
   upstream fused Triton kernel ``_build_qsa_metadata_kernel`` contains CUDA PDL intrinsics.
   The Torch path is ~40-50 micro-launches per call, **2 calls per step** (raw + compressed QSA
   cache owner).
2. ``vllm_ascend/models/qwen4_exp/input_adapter.py::Qwen4ExpPreparedInputAdapter._prepare_gbsa``
   (class attribute).  Its ``visible``/``counts`` prefix is the 12-op integer block the R53 trace
   found repeated **9 times per step** (once per QSA layer), ~108 micro-launches.

What this module does
---------------------
For (1) it does **not** re-implement the arithmetic: ``transform_source()`` takes the vendor
kernel's own source and deletes exactly the three PDL intrinsics, then the result is
re-``triton.jit``-ed.  Everything else stays byte identical, so bitwise equality holds **by
construction** rather than by testing.

For (2) there is no vendor fused kernel to borrow, so ``_VISIBLE_COUNTS_SOURCE`` is a direct
transcription of the five torch lines it replaces, with the two semantics that are easy to lose
kept explicitly: the ``minimum`` int32->int64 promotion (the compare is done in int64, exactly
like ``torch.minimum(int64, int32)``) and the **negative-index wraparound** (``seq_lens[req]``
with ``req == -1`` addresses the *last* row; it must not be clamped to 0).

Layering: this file is L4 (``providers/``) and stays engine-free -- torch + triton only, no
``vllm`` and no ``vllm_ascend``.  The vendor source text comes from
``tileinfer/bridge/qwen4_step_prep.py``, which also owns installation, the switches and the
per-seam counters (same split as P2's ``gbsa_qsa.py`` / ``qwen4_gbsa.py``).
"""
from __future__ import annotations

import math
import os
import textwrap
from typing import Any, Callable, Dict, Optional, Tuple

import torch

try:  # triton-ascend and CUDA triton share the API surface used here
    import triton
    import triton.language as tl

    _TRITON_MISSING = False
except Exception:  # pragma: no cover - a CPU-only box has no triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_MISSING = True

#: ``PAD_SLOT_ID`` in vLLM; the value the resident buffers must keep in their unwritten tail.
PAD_SLOT_ID = -1

#: The three PDL sites, verbatim, with the exact replacement.  Order matters only in that
#: ``gdc_wait`` and the two ``gdc_launch_dependents`` are distinct anchors; both
#: ``launch_dependents`` sites are textually identical, which is why the transform asserts the
#: count rather than doing a bare ``replace``.
_PDL_WAIT = "        tl.extra.cuda.gdc_wait()\n"
_PDL_LAUNCH = "            tl.extra.cuda.gdc_launch_dependents()\n"
_PDL_LAUNCH_2 = "            tl.extra.cuda.gdc_launch_dependents()\n"
#: Every ``if launch_pdl:`` guard that becomes an empty block after the intrinsics are gone.
_PDL_GUARDS = (
    "    if launch_pdl:\n" + _PDL_WAIT,
    "        if launch_pdl:\n"
    "            # Let the dependent grid start launch setup while these CTAs finish\n"
    "            # stores; its gdc_wait still orders access to the completed metadata.\n" + _PDL_LAUNCH,
    "    else:\n        if launch_pdl:\n"
    "            # A dependent grid launches only after every CTA has signaled.\n" + _PDL_LAUNCH_2,
)

_KERNEL_NAME = "_build_qsa_metadata_kernel"
_BUILD_ERROR: Optional[str] = None

# --------------------------------------------------------------------------------------------
# the TileLang arm (``qwen4_step_prep_tl``), **default on** where it was measured faster
# --------------------------------------------------------------------------------------------
#: One switch for both seams, because both are the same step-prep integer chain.  **Default ON**
#: (policy flip 2026-12-11, ``docs/topics/step_ledger.md``): the measured winners are the
#: visible/counts kernel in the decode band (``rows <= VISIBLE_TL_MAX_ROWS``) and every
#: ``metadata_supported`` shape.  ``=0`` is the rollback and restores the pre-existing Triton code
#: byte for byte; the module below is not imported until a call actually selects it (a CPU-only run
#: never pays for a ``tilelang`` import).
#:
#: Effectiveness (P9): this is the one flip of the three that is genuinely active -- 3/3 calls
#: per decode step (2 metadata + 1 visible).  That claim was code-derived until the counters
#: below were published in the metrics dump; ``tl_fired`` is now the artifact-level proof.
TL_ENV = "TILEINFER_STEP_PREP_TL"
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")

#: The measured winning band for ``launch_visible_counts``, in rows/tokens.
#: ``.work/qwen4/tl_port/bench_stage_kernels.json``: ``visible.decode.rows16`` ratio 0.716 (a 28 %
#: win) and ``visible.prefill.rows7681`` ratio 1.100 (a 10 % loss, same kernel).  The boundary is
#: the *decode band* -- one serving step's tokens, never a chunked-prefill row count.  **Not
#: measured between 17 and 7680**: the next measurement round must probe 129 / 512 / 1024 and move
#: this constant (or the carrier) accordingly.  It is a pure integer constant, never a device read.
VISIBLE_TL_MAX_ROWS = 128

#: Upper bound on distinct observed row counts kept in the dump histogram (then ``"other"``).
#: A serving process sees a handful of shapes; the cap only keeps a pathological request mix
#: from growing the dump without bound.
MAX_ROWS_BINS = 64

_TL: Dict[str, Any] = {
    "module": None,       # the imported ``qwen4_step_prep_tl``, once the switch is armed
    "error": "",          # why the import failed (published, never raised)
    "calls": 0,           # calls that reached the switch
    "tl_calls": 0,        # calls where TileLang was *selected* (P9: decision, not launch)
    "tl_fired": 0,        # calls where the TileLang kernel actually launched (P9: launch site)
    "fallbacks": 0,       # calls that fell back to the Triton arms
    "fallback_reason": "",  # the reason of the last fallback
    #: Observed row/token counts across both seams, for the metrics dump.  ``rows_min`` /
    #: ``rows_max`` are ``None`` until the first call; ``rows_hist`` is ``{str(rows): count}``.
    "rows_min": None,
    "rows_max": None,
    "rows_hist": {},
}


def _bump(name: str, by: int = 1) -> None:
    """Increment one ``_TL`` counter even if a test replaced the dict with a partial literal."""
    _TL[name] = int(_TL.get(name, 0)) + int(by)


def _observe_rows(rows: Any) -> None:
    """Record one observed row count for the dump; plain Python, no device, never raises.

    Called at both seams *before* the arm decision, so the histogram covers every call the
    seam saw (including the shapes that fell back), not only the TileLang hits.  This is the
    "observed rows" half of P9: a dump can answer "did it fire at c=1 / c=8 / c=16".
    """
    try:
        r = int(rows)
    except (TypeError, ValueError):
        return
    if r < 0:
        return
    lo, hi = _TL.get("rows_min"), _TL.get("rows_max")
    _TL["rows_min"] = r if lo is None else min(int(lo), r)
    _TL["rows_max"] = r if hi is None else max(int(hi), r)
    hist = _TL.setdefault("rows_hist", {})
    key = str(r)
    if key in hist or len(hist) < MAX_ROWS_BINS:
        hist[key] = int(hist.get(key, 0)) + 1
    else:
        hist["other"] = int(hist.get("other", 0)) + 1


def tl_enabled(tl: Optional[bool] = None) -> bool:
    """Is the TileLang arm *allowed* on this call?  Default **on**; only an explicit false is off.

    This is the capability-level switch.  Which *shapes* actually take it is a separate, measured
    predicate -- :func:`visible_tl_wins` for the visible/counts kernel and
    ``metadata_supported`` for the metadata builder -- so flipping this switch can never widen the
    set of shapes beyond what was measured.
    """
    if tl is not None:
        return bool(tl)
    return os.environ.get(TL_ENV, "").strip().lower() not in _FALSE


def visible_tl_wins(rows: int) -> bool:
    """The measured predicate for ``launch_visible_counts``: decode band only.  Pure integer rule."""
    try:
        rows = int(rows)
    except (TypeError, ValueError):
        return False
    return 0 < rows <= VISIBLE_TL_MAX_ROWS


def tl_module():
    """The TileLang arm module, imported on first use; ``None`` (plus a reason) if unavailable."""
    if _TL["module"] is not None or _TL["error"]:
        return _TL["module"]
    try:
        from . import qwen4_step_prep_tl as module

        ok, why = module.available()
        if not ok:
            _TL["error"] = why
            return None
        _TL["module"] = module
    except Exception as exc:  # noqa: BLE001 - fail closed, publish the reason
        _TL["error"] = f"{type(exc).__name__}: {exc}"
        return None
    return _TL["module"]


def tl_state() -> Dict[str, Any]:
    """Which arm ran, and why.  Read by the tests and by the metrics dump / ``tileinfer plan:``.

    ``tl_calls`` is the **decision** count (TileLang selected for this call);
    ``tl_fired`` is the **launch** count (the carrier call returned).  A dump that only
    carried the former could not tell a default flip that fires from one that is merely
    installed -- the exact blind spot P9 exists to close.
    """
    return {
        "switch": TL_ENV,
        "enabled": tl_enabled(),
        "visible_max_rows": VISIBLE_TL_MAX_ROWS,
        "module": None if _TL["module"] is None else _TL["module"].__name__,
        "error": _TL["error"],
        "calls": _TL["calls"],
        "tl_calls": _TL.get("tl_calls", 0),
        "tl_fired": _TL.get("tl_fired", 0),
        "fallbacks": _TL["fallbacks"],
        "fallback_reason": _TL["fallback_reason"],
        "rows_min": _TL.get("rows_min"),
        "rows_max": _TL.get("rows_max"),
        "rows_hist": dict(_TL.get("rows_hist") or {}),
    }


def _tl_metadata_arm(common_attn_metadata, token_to_req_buffer, logical_positions_buffer,
                     visible_blocks_buffer, slot_mapping_buffer, storage_block_size,
                     compress_ratio, circular_buffer_size, k_work_metadata_buffer,
                     request_capacity, tl):
    """The metadata builder through TileLang, or ``None`` when the shape is out of contract.

    Never raises: every rejection is a fallback to the Triton arm, with the reason recorded.  A
    serving step must not be lost because an optimisation was over-eager.
    """
    if not tl_enabled(tl):
        return None
    module = tl_module()
    if module is None:
        _TL["fallbacks"] += 1
        _TL["fallback_reason"] = f"tilelang arm unavailable: {_TL['error']}"
        return None
    num_reqs = int(common_attn_metadata.query_start_loc.shape[0]) - 1
    _observe_rows(num_reqs)
    ok, why = module.metadata_supported(num_reqs, common_attn_metadata.block_table_tensor,
                                        common_attn_metadata.slot_mapping)
    if not ok:
        _TL["fallbacks"] += 1
        _TL["fallback_reason"] = why
        return None
    # P9: selected -- counted before the launch attempt, so a carrier that raises is visible
    # as ``tl_calls > tl_fired`` instead of vanishing into ``fallbacks``.
    _bump("tl_calls")
    try:
        out = module.build_qsa_metadata_tl(
            common_attn_metadata,
            token_to_req_buffer, logical_positions_buffer, visible_blocks_buffer,
            slot_mapping_buffer,
            storage_block_size=storage_block_size, compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            k_work_metadata_buffer=k_work_metadata_buffer,
            request_capacity=request_capacity,
        )
    except Exception as exc:  # noqa: BLE001
        _TL["fallbacks"] += 1
        _TL["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        return None
    # P9: the launch site, after the carrier call returned.
    _bump("tl_fired")
    return out


def split_decorator(src: str) -> Tuple[str, str]:
    """Split ``inspect.getsource`` output into its decorator block and the ``def`` itself.

    The decorator here is **multi-line** (``do_not_specialize=[...]``) and it is part of the
    kernel's contract, not decoration: dropping it would make Triton specialise on the *values*
    of ``num_reqs`` / ``num_tokens`` and compile a new variant per batch shape.  So it is kept
    verbatim and emitted above the transformed body, and the result is **not** re-``jit``-ed
    (the generated module already did it).
    """
    lines = src.splitlines()
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("def ", "class ", "async def ")):
            return "\n".join(lines[:i]), "\n".join(lines[i:])
    raise RuntimeError("no `def`/`class` line found in the vendor kernel source")


def strip_decorators(src: str) -> str:
    """Just the ``def``: the form a caller wants when it re-``jit``-es the body itself."""
    return split_decorator(src)[1] + "\n"


def transform_source(src: str) -> str:
    """The whole modification of the vendor kernel, as a pure string function.

    Removes the three CUDA PDL intrinsics and the ``if launch_pdl:`` guards that would
    otherwise become empty blocks.  Nothing else changes: no arithmetic, no argument list, no
    ``tl.store`` order.  ``launch_pdl`` stays in the signature (now unused) so the launcher's
    positional arguments keep lining up with the vendor's.

    Raises on any anchor miss: a silently under-transformed kernel would keep a
    ``tl.extra.cuda`` reference that triton-ascend resolves at build time.
    """
    # ``inspect.getsource`` of the last statement in a function can arrive without a trailing
    # newline; the guard anchors are whole lines, so normalise that here rather than making each
    # anchor carry a "newline or end of string" variant.
    out = src if src.endswith("\n") else src + "\n"
    for anchor in _PDL_GUARDS:
        if anchor not in out:
            raise RuntimeError(
                "PDL anchor not found in the vendor kernel; refusing to build a "
                f"half-transformed kernel (anchor starts {anchor.strip()[:48]!r})"
            )
        out = out.replace(anchor, "")
    if "tl.extra.cuda" in out:
        raise RuntimeError("vendor kernel still references tl.extra.cuda after the transform")
    if "launch_pdl" not in out:
        raise RuntimeError("transform dropped the `launch_pdl` parameter, launcher args would shift")
    return out


def build_metadata_kernel(vendor_source: str):
    """Transform + re-JIT the vendor fused kernel.  Raises on any anchor miss (fail-closed)."""
    global _BUILD_ERROR
    import triton

    from . import _kernel_file

    try:
        decorator, body = split_decorator(textwrap.dedent(vendor_source))
        src = transform_source((decorator + "\n" + body) if decorator.strip() else body)
        header = "import triton\nimport triton.language as tl\n\n"
        module = _kernel_file.load_module("p57_step_prep", header + src + "\n")
        built = getattr(module, _KERNEL_NAME)
        # The generated module kept the vendor's `@triton.jit(...)`; re-jitting it would wrap a
        # JITFunction.  Only a decorator-less body needs the explicit jit.
        return built if hasattr(built, "fn") else triton.jit(built)
    except Exception as exc:  # noqa: BLE001
        _BUILD_ERROR = f"{type(exc).__name__}: {exc}"
        raise


_KERNEL = None
_KERNEL_KEY = None


def metadata_kernel(vendor_source: str):
    global _KERNEL, _KERNEL_KEY
    key = (len(vendor_source), vendor_source[:64])
    if _KERNEL is None or _KERNEL_KEY != key:
        _KERNEL = build_metadata_kernel(vendor_source)
        _KERNEL_KEY = key
    return _KERNEL


def available(vendor_source: Optional[str] = None) -> Tuple[bool, str]:
    if _TRITON_MISSING:
        return False, "triton is not importable in this environment"
    if vendor_source is None:
        return True, ""
    try:
        metadata_kernel(vendor_source)
    except Exception as exc:  # noqa: BLE001
        return False, f"step-prep kernel unavailable: {type(exc).__name__}: {exc}"
    return True, ""


def make_build_qsa_metadata(kernel: Any, tl: Optional[bool] = None) -> Callable[..., Any]:
    """A drop-in for ``qsa_indexer.build_qsa_metadata`` that uses ``kernel``.

    Body is a line-by-line transcription of upstream ``build_qsa_metadata_triton`` with exactly
    two differences: the kernel object comes from the caller, and ``launch_pdl`` is pinned to
    ``False`` (the intrinsics it guarded no longer exist; the value only lands in an unused
    constexpr slot).

    ``tl`` overrides ``TILEINFER_STEP_PREP_TL`` for the returned callable (tests and the A/B
    bench).  ``None`` -- the default -- reads the environment on **every** call, and with the
    variable unset the body below runs exactly as before: no import, no branch, no allocation.
    """

    def build_qsa_metadata(
        common_attn_metadata,
        token_to_req_buffer,
        logical_positions_buffer,
        visible_blocks_buffer,
        slot_mapping_buffer,
        *,
        storage_block_size: int,
        compress_ratio: int,
        circular_buffer_size: int = 0,
        k_work_metadata_buffer=None,
        request_capacity: Optional[int] = None,
    ):
        _TL["calls"] += 1
        _tl_out = _tl_metadata_arm(
            common_attn_metadata, token_to_req_buffer, logical_positions_buffer,
            visible_blocks_buffer, slot_mapping_buffer, storage_block_size, compress_ratio,
            circular_buffer_size, k_work_metadata_buffer, request_capacity, tl)
        if _tl_out is not None:
            return _tl_out
        num_tokens = common_attn_metadata.num_actual_tokens
        num_mapped_tokens = int(common_attn_metadata.query_start_loc_cpu[-1])
        token_to_req = token_to_req_buffer[:num_tokens]
        logical_positions = logical_positions_buffer[:num_tokens]
        visible_blocks = visible_blocks_buffer[:num_tokens]
        slot_mapping = slot_mapping_buffer[:num_tokens]
        num_reqs = common_attn_metadata.query_start_loc.shape[0] - 1
        assert num_reqs > 0

        if k_work_metadata_buffer is not None:
            if request_capacity is None:
                request_capacity = num_reqs
            assert request_capacity >= num_reqs
            request_scan_size = 1 << int(math.ceil(math.log2(request_capacity)))
            max_num_work = k_work_metadata_buffer.shape[0]
        else:
            request_scan_size = 1
            max_num_work = 0

        if num_tokens == 0 and k_work_metadata_buffer is None:
            return token_to_req, logical_positions, visible_blocks, slot_mapping

        block_table = common_attn_metadata.block_table_tensor
        num_search_steps = int(math.ceil(math.log2(num_reqs)))
        work_search_steps = int(math.ceil(math.log2(num_reqs)))
        num_token_blocks = -(-num_tokens // 128)
        num_work_blocks = (
            -(-max_num_work // 256) if k_work_metadata_buffer is not None else 0
        )
        kernel[(max(num_token_blocks, num_work_blocks, 1),)](
            common_attn_metadata.query_start_loc,
            common_attn_metadata.seq_lens,
            common_attn_metadata.slot_mapping,
            block_table,
            token_to_req,
            logical_positions,
            visible_blocks,
            slot_mapping,
            k_work_metadata_buffer,
            block_table.stride(0),
            block_table.stride(1),
            num_reqs,
            num_mapped_tokens,
            num_tokens,
            max_num_work,
            num_search_steps,
            work_search_steps,
            storage_block_size,
            compress_ratio,
            circular_buffer_size,
            block_table.shape[1],
            launch_pdl=False,
            TOKEN_BLOCK_SIZE=128,
            REQUEST_SCAN_SIZE=request_scan_size,
            WORK_BLOCK_SIZE=256,
            num_warps=4,
        )
        if circular_buffer_size == 0 and compress_ratio == 1:
            slot_mapping = common_attn_metadata.slot_mapping[:num_tokens]
        return token_to_req, logical_positions, visible_blocks, slot_mapping

    return build_qsa_metadata


# --------------------------------------------------------------------------------------------
# seam 2: the 9x-repeated 12-op integer block in ``_prepare_gbsa``
# --------------------------------------------------------------------------------------------

_VISIBLE_COUNTS_SOURCE = '''
import triton
import triton.language as tl


@triton.jit
def _tileinfer_visible_counts_kernel(
    token_to_req_ptr,
    positions_ptr,
    seq_lens_ptr,
    visible_ptr,
    counts_ptr,
    num_rows,
    num_reqs,
    RATIO: tl.constexpr,
    MAX_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """visible = minimum(pos+1, seq_lens[req]).clamp_min(0); counts = visible//RATIO capped.

    ``positions`` is int64 upstream and ``seq_lens`` is int32, so ``torch.minimum`` promotes the
    int32 side and compares in **int64**.  Reproduced literally: the load widens, the compare is
    int64, and the narrowing to int32 happens at the same point as upstream's ``.to(int32)``.

    A negative request index addresses from the end (``-1`` is the last request), which is what
    the graph-padding rows rely on; ``req + num_reqs`` is that, and is *not* a clamp to 0.

    **Input contract (R72 item 6, recorded not clamped):** every element of ``token_to_req`` must
    be in ``[-num_reqs, num_reqs)``.  In that range the wrap above is exactly torch's negative
    indexing, which is the only thing the vendor torch arm does (``seq_lens[t2r]``).  Outside it
    torch raises ``IndexError`` while this kernel would form a pointer outside ``seq_lens`` --
    an *unmodelled* input, not a handled one.  No clamp is added on purpose: clamping ``-1`` to
    request 0 would silently change the padding-row semantics the wrap exists to preserve, and a
    masked load would turn a contract violation into a defined-but-wrong value.  The contract
    holds at the call site (``input_adapter.py:328-332``, reached from
    ``qsa_indexer.QSAIndexerMetadataBuilder.build``), because ``token_to_req`` is produced with
    values in ``[0, num_reqs)`` only -- see ``_token_request_mapping_kernel``
    (``vllm/v1/attention/ops/metadata.py:24-29``) and the fused metadata kernel's
    ``tl.where(mapped, request_idx, 0)`` store.  Never ``-1`` in production; ``-1`` is only the
    graph-padding value other callers of this kernel may use.
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < num_rows
    req = tl.load(token_to_req_ptr + i, mask=mask, other=0)          # int32
    safe_req = tl.where(req < 0, req + num_reqs, req)
    seq = tl.load(seq_lens_ptr + safe_req, mask=mask, other=0)       # int32
    pos = tl.load(positions_ptr + i, mask=mask, other=-1)            # int64
    promoted = tl.minimum(tl.maximum(pos + 1, 0), seq.to(tl.int64))
    visible = promoted.to(tl.int32)
    counts = tl.minimum(visible // RATIO, MAX_GROUPS)
    tl.store(visible_ptr + i, visible, mask=mask)
    tl.store(counts_ptr + i, counts, mask=mask)
'''

_VC_KERNEL = None
_VC_BUILD_ERROR: Optional[str] = None


def visible_counts_kernel():
    """Build (once) the fused visible/counts kernel."""
    global _VC_KERNEL, _VC_BUILD_ERROR
    if _VC_KERNEL is not None:
        return _VC_KERNEL
    if _TRITON_MISSING:
        raise RuntimeError("triton is not importable in this environment")
    import triton

    from . import _kernel_file

    try:
        module = _kernel_file.load_module("p57_visible_counts", _VISIBLE_COUNTS_SOURCE)
        built = module._tileinfer_visible_counts_kernel
        _VC_KERNEL = built if hasattr(built, "fn") else triton.jit(built)
        return _VC_KERNEL
    except Exception as exc:  # noqa: BLE001
        _VC_BUILD_ERROR = f"{type(exc).__name__}: {exc}"
        raise


#: Rows per program.  256 int32 elements is 4 vector instructions on the 56-core AIV; the tile
#: is a pure streaming pass, so there is nothing to keep resident in UB between tiles.
VC_BLOCK = 256


def launch_visible_counts(
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    rows: int,
    max_groups: int,
    ratio: int,
    out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    *,
    tl: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One launch for the whole 12-op block.

    ``rows`` may exceed ``token_to_req.numel()`` only if the caller sliced it; the kernel is
    driven by ``rows`` and masks, matching the ``[:rows]`` slicing upstream does.

    ``tl`` overrides ``TILEINFER_STEP_PREP_TL`` for this call; ``None`` reads the environment
    (default **on**, but only for ``visible_tl_wins(rows)``).  Outside that band, and with
    ``TILEINFER_STEP_PREP_TL=0``, the Triton launch below is byte-for-byte the pre-existing one.
    """
    if positions.device.type != "npu":  # a CPU box or a CPU-only unit test: no Triton backend
        raise RuntimeError("visible/counts fused launch needs an npu device")
    _TL["calls"] += 1
    _observe_rows(rows)
    if tl_enabled(tl) and not visible_tl_wins(rows):
        # Not a failure: this is the measured losing shape (prefill row counts, ratio 1.100).
        _TL["fallbacks"] += 1
        _TL["fallback_reason"] = f"visible rows={int(rows)} outside the measured decode band"
    if tl_enabled(tl) and visible_tl_wins(rows):
        module = tl_module()
        if module is not None:
            # P9: selected -- counted before the launch attempt.
            _bump("tl_calls")
            try:
                visible, counts = module.launch_visible_counts_tl(
                    token_to_req, positions, seq_lens, rows, max_groups, ratio, out)
            except Exception as exc:  # noqa: BLE001 - fail closed onto the Triton arm
                _TL["fallbacks"] += 1
                _TL["fallback_reason"] = f"{type(exc).__name__}: {exc}"
            else:
                # P9: the launch site, after the carrier call returned.
                _bump("tl_fired")
                return visible, counts
        else:
            _TL["fallbacks"] += 1
            _TL["fallback_reason"] = f"tilelang arm unavailable: {_TL['error']}"
    kernel = visible_counts_kernel()
    if out is None:
        visible = torch.empty(rows, dtype=torch.int32, device=positions.device)
        counts = torch.empty(rows, dtype=torch.int32, device=positions.device)
    else:
        visible, counts = out
    grid = (-(-rows // VC_BLOCK),)
    kernel[grid](
        token_to_req,
        positions,
        seq_lens,
        visible,
        counts,
        int(rows),
        int(seq_lens.numel()),
        RATIO=int(ratio),
        MAX_GROUPS=int(max_groups),
        BLOCK=VC_BLOCK,
    )
    return visible, counts


def visible_counts_torch(
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    rows: int,
    max_groups: int,
    ratio: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The vendor's own five lines, kept here as the reference arm of the bitwise probe.

    ``seq_lens[token_to_req]`` is a *plain* torch index, so ``t2r < -num_reqs`` (or a positive
    index past the end) raises ``IndexError`` here -- that is the baseline behaviour the fused
    kernel's input contract is written against (see the kernel docstring, R72 item 6).
    """
    visible = torch.minimum(
        positions.add(1).clamp_min(0),
        seq_lens[token_to_req],
    ).to(torch.int32)
    counts = visible.floor_divide(ratio).clamp_max(max_groups)
    return visible, counts


__all__ = [
    "PAD_SLOT_ID",
    "TL_ENV", "VISIBLE_TL_MAX_ROWS", "visible_tl_wins", "MAX_ROWS_BINS",
    "VC_BLOCK",
    "available",
    "build_metadata_kernel",
    "launch_visible_counts",
    "make_build_qsa_metadata",
    "metadata_kernel",
    "split_decorator",
    "strip_decorators",
    "tl_enabled",
    "tl_module",
    "tl_state",
    "transform_source",
    "visible_counts_kernel",
    "visible_counts_torch",
]
