"""Installation half of P2 ② (compress G2): the only place that touches vllm-ascend.

Split mirrors P1's ``bridge/qwen4_hc.py``: ``providers/capability/gbsa_qsa.py`` owns the kernel
transform and the launch (torch + triton only), this module owns

* reading the vendor kernel source and its MRoPE constants,
* the fused-only gate (R1) with its fallback counters,
* the mutating custom op that makes the kernel usable inside an NPUGraph,
* the metrics block that lands in ``tileinfer.bridge.metrics`` dumps.

Gate rationale (design §3.2): the grid cut is only legal in the fused specialization.  The
non-fused path really writes zeros for the 3/4 non-aligned rows (``qsa.py:217-222`` has no
valid-slot mask), so truncating its grid would drop those zero writes and break bitwise
equality.  The branch depends on the model's structure only, never on per-step data, so it
cannot cause a recompile storm.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import torch

from ..providers.capability import gbsa_qsa

_VENDOR_MODULE = "vllm_ascend.ops.triton.qwen4_exp.qsa"
_MODEL_MODULE = "vllm_ascend.models.qwen4_exp.qsa"

_ENABLED = False                     # TILEINFER_QWEN4_GBSA_COMPRESS=1, frozen at install()
_MODE = "vendor"                     # "g2" once installed
_ORIG: Any = None
_INSTALLED = False
_PCP_ACTIVE = False                  # PCP's full-graph path writes -1 positions (qsa.py:840-850)

_VENDOR_SOURCE: str = ""
_ROTARY_DIM = 0
_MROPE_H = 0
_MROPE_W = 0

_COUNTERS: Dict[str, int] = {
    "ours_calls": 0, "vendor_calls": 0, "fallback_non_fused": 0,
    "fallback_disabled": 0, "fallback_pcp": 0, "kernel_errors": 0,
}

_OP = None
_STORE_INSTALLED = False
#: Why the last install attempt ended the way it did.  Published in ``metrics()`` so the dump
#: can explain an empty block instead of just showing zeros.
_LAST_REASON = "not attempted"
#: The same for the store pair, kept separate so a store attempt cannot overwrite the reason
#: the compress block reports (they are two independent switches).
_STORE_REASON = "not attempted"

def configure_from_env() -> Dict[str, Any]:
    """Read the switch **once**; nothing on the trace surface touches ``os.environ``."""
    global _ENABLED
    _ENABLED = os.environ.get("TILEINFER_QWEN4_GBSA_COMPRESS", "").strip().lower() in (
        "1", "true", "yes", "on")
    return {"enabled": _ENABLED}


def load_vendor() -> Tuple[str, int, int, int]:
    """Vendor kernel source + the two MRoPE constants the generated file needs."""
    global _VENDOR_SOURCE, _ROTARY_DIM, _MROPE_H, _MROPE_W
    if _VENDOR_SOURCE:            # source + constants are process-constant; `getsource` is ~1 ms
        return _VENDOR_SOURCE, _ROTARY_DIM, _MROPE_H, _MROPE_W
    import importlib
    import inspect

    Q = importlib.import_module(_VENDOR_MODULE)
    fn = getattr(Q._compress_qsa_groups_kernel, "fn", Q._compress_qsa_groups_kernel)
    _VENDOR_SOURCE = inspect.getsource(fn)
    _ROTARY_DIM = int(Q._FUSED_ROPE_DIM)
    _MROPE_H = int(Q._FUSED_MROPE_SECTIONS[1])
    _MROPE_W = int(Q._FUSED_MROPE_SECTIONS[2])
    return _VENDOR_SOURCE, _ROTARY_DIM, _MROPE_H, _MROPE_W


def available() -> Tuple[bool, str]:
    try:
        load_vendor()
    except Exception as exc:  # noqa: BLE001
        return False, f"vendor kernel not importable: {type(exc).__name__}: {exc}"
    return gbsa_qsa.available(_VENDOR_SOURCE, _ROTARY_DIM, _MROPE_H, _MROPE_W)


def _register_op():
    """The op body is the only place that counts (P1: counters on the trace surface recompile)."""
    global _OP

    @torch.library.custom_op("tileinfer::gbsa_compress_g2", mutates_args=("compressed_cache",))
    def gbsa_compress_g2(
        raw_keys: torch.Tensor,
        raw_positions: torch.Tensor,
        compressor_state_cache: torch.Tensor,
        rope_cache: torch.Tensor,
        compressor_state_block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        query_start_loc: torch.Tensor,
        logical_positions: torch.Tensor,
        compressed_slots: torch.Tensor,
        norm_weight: torch.Tensor,
        rotary_cache: torch.Tensor,
        compressed_cache: torch.Tensor,
        rows: int,
        compress_ratio: int,
        norm_eps: float,
    ) -> None:
        _COUNTERS["ours_calls"] += 1
        gbsa_qsa.launch_g2(
            raw_keys, raw_positions, compressor_state_cache, rope_cache,
            compressor_state_block_table, token_to_req, query_start_loc,
            logical_positions, compressed_slots, raw_keys, raw_positions[:, 0],
            norm_weight, rotary_cache, compressed_cache,
            rows=rows, ratio=compress_ratio,
            num_compressor_state_blocks=compressor_state_cache.shape[0],
            num_requests=query_start_loc.numel() - 1,
            vendor_source=_VENDOR_SOURCE, mrope_h=_MROPE_H, mrope_w=_MROPE_W,
            norm_eps=norm_eps, rotary_rows=rotary_cache.shape[0],
        )

    @gbsa_compress_g2.register_fake
    def _(raw_keys, raw_positions, compressor_state_cache, rope_cache,
          compressor_state_block_table, token_to_req, query_start_loc, logical_positions,
          compressed_slots, norm_weight, rotary_cache, compressed_cache, rows,
          compress_ratio, norm_eps):
        return None

    _OP = gbsa_compress_g2
    return gbsa_compress_g2


def _make_wrapper(orig):
    def qsa_compress_groups_with_ratio_g2(
        raw_keys, raw_positions, compressor_state_cache, compressor_state_block_table,
        token_to_req, query_start_loc, logical_positions, compressed_slots, compress_ratio,
        rope_cache=None, *, norm_weight=None, rotary_cache=None, compressed_cache=None,
        norm_eps=1e-6,
    ):
        if compressed_cache is None or norm_weight is None or rotary_cache is None:
            _COUNTERS["fallback_non_fused"] += 1
            return orig(raw_keys, raw_positions, compressor_state_cache,
                        compressor_state_block_table, token_to_req, query_start_loc,
                        logical_positions, compressed_slots, compress_ratio, rope_cache,
                        norm_weight=norm_weight, rotary_cache=rotary_cache,
                        compressed_cache=compressed_cache, norm_eps=norm_eps)
        if _MODE != "g2" or _PCP_ACTIVE:
            _COUNTERS["fallback_pcp" if _PCP_ACTIVE else "fallback_disabled"] += 1
            return orig(raw_keys, raw_positions, compressor_state_cache,
                        compressor_state_block_table, token_to_req, query_start_loc,
                        logical_positions, compressed_slots, compress_ratio, rope_cache,
                        norm_weight=norm_weight, rotary_cache=rotary_cache,
                        compressed_cache=compressed_cache, norm_eps=norm_eps)
        rows = token_to_req.numel()
        _OP(raw_keys, raw_positions, compressor_state_cache, rope_cache,
            compressor_state_block_table, token_to_req, query_start_loc, logical_positions,
            compressed_slots, norm_weight, rotary_cache, compressed_cache,
            int(rows), int(compress_ratio), float(norm_eps))
        return None

    qsa_compress_groups_with_ratio_g2.__tileinfer_g2__ = True
    qsa_compress_groups_with_ratio_g2.__wrapped__ = orig
    return qsa_compress_groups_with_ratio_g2


def _report(result: Dict[str, Any], *, store: bool = False) -> Dict[str, Any]:
    """Record the outcome in the metrics block (a disabled feature must still be explainable)."""
    global _LAST_REASON, _STORE_REASON
    if store:
        _STORE_REASON = str(result.get("reason") or "ok")
    else:
        _LAST_REASON = str(result.get("reason") or "ok")
    try:
        from . import metrics as _metrics

        _metrics.record_gbsa(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    return result


def install(pcp_active: bool = False) -> Dict[str, Any]:
    """Patch the model-visible symbol.  Fused-only gate: non-fused keeps the original grid."""
    global _ORIG, _MODE, _INSTALLED, _PCP_ACTIVE, _LAST_REASON
    configure_from_env()
    if not _ENABLED:
        return _report({"installed": False, "reason": "disabled by TILEINFER_QWEN4_GBSA_COMPRESS"})
    ok, why = available()
    if not ok:
        return _report({"installed": False, "reason": why})
    _PCP_ACTIVE = bool(pcp_active)
    import importlib

    model_qsa = importlib.import_module(_MODEL_MODULE)
    _ORIG = model_qsa.qsa_compress_groups_with_ratio
    if getattr(_ORIG, "__tileinfer_g2__", False):
        return {"installed": True, "reason": "already installed"}
    model_qsa.qsa_compress_groups_with_ratio = _make_wrapper(_ORIG)
    _register_op()
    _MODE = "g2"
    _INSTALLED = True
    try:  # P7: the counters must land in the metrics dump, not only in process state
        from . import metrics as _metrics

        _metrics.record_gbsa(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    _LAST_REASON = "ok"
    return {"installed": True, "reason": "ok", "enabled": True, "pcp": _PCP_ACTIVE}


def metrics() -> Dict[str, Any]:
    return {
        "mode": _MODE,
        "installed": _INSTALLED,
        "enabled": _ENABLED,
        "reason": _LAST_REASON,
        "store": {
            "installed": _STORE_INSTALLED,
            "reason": _STORE_REASON,
            **{k: v for k, v in _STORE_COUNTERS.items()},
        },
        "pcp_fallback": _PCP_ACTIVE,
        **{k: v for k, v in _COUNTERS.items()},
        "prefix_recomputed_per_call": True,
        "counts_are_static_in_graph": True,
        "counts_note": "counted inside the custom-op body (eager + capture); replay runs no Python",
    }


def state() -> Dict[str, Any]:
    return {"enabled": _ENABLED, "mode": _MODE, **metrics()}


def reset_for_tests() -> None:
    global _ENABLED, _MODE, _INSTALLED, _PCP_ACTIVE, _ORIG, _OP
    for key in _COUNTERS:
        _COUNTERS[key] = 0
    _ENABLED, _MODE, _INSTALLED, _PCP_ACTIVE = False, "vendor", False, False
    _ORIG, _OP = None, None


# --------------------------------------------------------------------------- #
# ③ store 4->2: merge the two *pairs* of `_store_qsa_cache_rows` calls
# --------------------------------------------------------------------------- #
# The two calls inside a pair share one `slot_mapping` and one row count, so they can be one
# launch.  Both pairs live inside vendor methods, so the merge is done the same way ② relocates
# the kernel: take the vendor source, change only the paired statements, exec it back onto the
# class.  The rest of each method stays byte-identical.
_STORE_PAIRS = ("_update_and_compress", "do_kv_cache_update")

_STORE_ORIG: Dict[str, Any] = {}
_STORE_COUNTERS: Dict[str, int] = {
    "pair_calls": 0, "single_calls": 0, "fallback": 0,
}


def _pair_source_update_and_compress(src: str) -> str:
    # `inspect.getsource` on a method is dedented first, so the body sits at 4 spaces
    old = (
        "    _store_qsa_cache_rows(raw_key_cache, raw_metadata.slot_mapping,"
        " token_k[:num_tokens])\n"
        "    if rope_position_cache is not None:\n"
        "        _store_qsa_cache_rows(\n"
        "            rope_position_cache,\n"
        "            raw_metadata.slot_mapping,\n"
        "            position_rows,\n"
        "        )\n"
    )
    new = (
        "    if rope_position_cache is not None:\n"
        "        _store_pair(\n"
        "            raw_key_cache,\n"
        "            raw_metadata.slot_mapping,\n"
        "            token_k[:num_tokens],\n"
        "            rope_position_cache,\n"
        "            position_rows,\n"
        "        )\n"
        "    else:\n"
        "        _store_qsa_cache_rows(raw_key_cache, raw_metadata.slot_mapping,"
        " token_k[:num_tokens])\n"
    )
    if old not in src:
        raise RuntimeError("raw/rope store pair no longer matches the vendor method")
    return src.replace(old, new, 1)


def _pair_source_do_kv_cache_update(src: str) -> str:
    old = (
        "    _store_qsa_cache_rows(key_cache, slot_mapping, key)\n"
        "    _store_qsa_cache_rows(value_cache, slot_mapping, value)\n"
    )
    new = "    _store_pair(key_cache, slot_mapping, key, value_cache, value)\n"
    if old not in src:
        raise RuntimeError("K/V store pair no longer matches the vendor method")
    return src.replace(old, new, 1)


def _store_pair(cache_a, slot_mapping, rows_a, cache_b, rows_b) -> None:
    """Model-side pair store: same fixups as ``_store_qsa_cache_rows``, one launch."""
    from ..providers.capability import gbsa_store

    def normalise(cache, rows):
        if cache.shape[2] > 1:
            cache = cache.view(cache.shape[0], cache.shape[1], 1, -1)
            rows = rows.flatten(1)
        return cache, rows

    cache_a, rows_a = normalise(cache_a, rows_a)
    cache_b, rows_b = normalise(cache_b, rows_b)
    _STORE_COUNTERS["pair_calls"] += 1
    gbsa_store.store_rows_pair(cache_a, slot_mapping, rows_a, cache_b, slot_mapping, rows_b)


def install_store() -> Dict[str, Any]:
    """Patch the two vendor methods so each store pair becomes one launch."""
    global _STORE_INSTALLED
    if not os.environ.get("TILEINFER_QWEN4_GBSA_STORE", "").strip().lower() in (
            "1", "true", "yes", "on"):
        return _report({"installed": False, "store": False,
                        "reason": "disabled by TILEINFER_QWEN4_GBSA_STORE"}, store=True)
    ok, why = gbsa_store_available()
    if not ok:
        return _report({"installed": False, "store": False, "reason": why}, store=True)
    import importlib
    import inspect

    model_qsa = importlib.import_module(_MODEL_MODULE)
    transforms = {
        "_update_and_compress": _pair_source_update_and_compress,
        "do_kv_cache_update": _pair_source_do_kv_cache_update,
    }
    done = []
    for name, transform in transforms.items():
        for cls_name in ("AscendQSAIndexer", "AscendQSAImpl"):
            cls = getattr(model_qsa, cls_name, None)
            if cls is None or name not in cls.__dict__:
                continue
            original = getattr(cls, name)
            if getattr(original, "__tileinfer_pair__", False):
                continue
            import textwrap

            src = transform(textwrap.dedent(inspect.getsource(original)))
            namespace = dict(model_qsa.__dict__)
            namespace["_store_pair"] = _store_pair
            namespace["_store_qsa_cache_rows"] = model_qsa._store_qsa_cache_rows
            exec(compile(src, f"<tileinfer:{name}>", "exec"), namespace)  # noqa: S102
            patched = namespace[name]
            patched.__tileinfer_pair__ = True
            patched.__wrapped__ = original
            _STORE_ORIG[name] = original
            setattr(cls, name, patched)
            done.append(name)
            break
    _STORE_INSTALLED = bool(done)
    return _report({"installed": _STORE_INSTALLED, "methods": done,
                    "reason": "ok" if done else "no matching vendor method found"}, store=True)


def gbsa_store_available() -> Tuple[bool, str]:
    from ..providers.capability import gbsa_store

    return gbsa_store.available()


def store_metrics() -> Dict[str, Any]:
    return {
        "installed": _STORE_INSTALLED,
        "reason": _STORE_REASON,
        **{k: v for k, v in _STORE_COUNTERS.items()},
    }


def reset_store_for_tests() -> None:
    global _STORE_INSTALLED
    _STORE_INSTALLED = False
    _STORE_ORIG.clear()
    for key in _STORE_COUNTERS:
        _STORE_COUNTERS[key] = 0
