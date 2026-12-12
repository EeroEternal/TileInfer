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

import logging
import os
from typing import Any, Dict, Tuple

import torch

from ..providers.capability import gbsa_compress_store, gbsa_qsa

_VENDOR_MODULE = "vllm_ascend.ops.triton.qwen4_exp.qsa"
_MODEL_MODULE = "vllm_ascend.models.qwen4_exp.qsa"

_ENABLED = False                     # default on; TILEINFER_QWEN4_GBSA_COMPRESS=0 disables
_RUNTIME_COMPRESS_FILE = "TILEINFER_QWEN4_GBSA_COMPRESS_FILE"
_RUNTIME_STORE_FILE = "TILEINFER_QWEN4_GBSA_STORE_FILE"


def _runtime_flag(env_name: str):
    """Optional per-call A/B switch: file containing 0/1; unset -> None."""
    path = os.environ.get(env_name, "").strip()
    if not path:
        return None
    try:
        with open(path) as fh:
            return fh.read().strip().lower() in {"1", "true", "yes", "on"}
    except OSError:
        return None


_MODE = "vendor"                     # "g2" once installed
_ORIG: Any = None
_INSTALLED = False
_PCP_ACTIVE = False                  # PCP's full-graph path writes -1 positions (qsa.py:840-850)

_VENDOR_SOURCE: str = ""
_ROTARY_DIM = 0
_MROPE_H = 0
_MROPE_W = 0

_COUNTERS: Dict[str, Any] = {
    "ours_calls": 0, "vendor_calls": 0, "fallback_non_fused": 0,
    "fallback_disabled": 0, "fallback_pcp": 0, "kernel_errors": 0,
    #: Requests above ``MAX_G2_REQUESTS``: the only limit the G2 locator has, and one the
    #: kernel cannot assert for itself (R34 §1).
    "fallback_num_requests": 0,
    #: Rows at or below ``G2_MIN_ROWS`` (R38).  Counted apart from the request ceiling so a
    #: metrics dump can tell "too small to pay off" from "too many requests to address".
    "fallback_rows": 0,
    #: The reason of the last fail-closed fallback, so a metrics dump explains the zeros.
    "fallback_reason": "",
    "fallback_runtime": 0,
}

#: ``gbsa_qsa.G2_SEARCH_STEPS`` bisection steps address at most ``2**12 = 4096`` requests.  R30
#: verified chunked prefill 14/14 bitwise, but only ever with the default (small) request count:
#: the ceiling itself was never asserted, so an over-limit batch would have made the locator
#: produce wrong rows *silently*.  At the boundary the wrapper returns to the vendor instead.
MAX_G2_REQUESTS = 1 << gbsa_qsa.G2_SEARCH_STEPS

#: Row floor for the grid cut (R38).  G2 is only cheaper when the *rows* dominate the launch;
#: below the floor the launch is dispatch-bound (one extra Triton launch for the prefix kernel)
#: and the locator's per-program overhead is pure loss -- which is exactly why the R35 A/B lost
#: 1.1% of TPOT while compressing: decode steps call this kernel with ``rows == num_requests``.
#:
#: R38 device scan (same process, NPU events + eager per-call latency, 6 alternating rounds,
#: median; prefill family = 4 requests, decode family = 1 token per request):
#: prefill 16 rows 0.89x/0.85x, 64 rows 0.82x/0.99x, 256 rows 0.88x/1.04x, 512 rows
#: 1.06x/1.29x, 1024 rows 1.78x/1.49x, 3840 rows 3.54x/2.20x; decode 1..1024 rows 0.60-0.90x
#: (events) / 0.68-0.88x (eager), i.e. it never wins.  The crossing for the family G2 is meant
#: for is (64, 256] in eager terms and (256, 512] when both metrics must agree; the largest row
#: count that still *lost* anywhere is 256, and rounding that up to a power of two (also a
#: multiple of 128) gives 256 -- so no measured regression survives the gate while every
#: measured win (>= 512 rows) is kept.
G2_MIN_ROWS_DEFAULT = 256
#: Live value: ``G2_MIN_ROWS_DEFAULT`` unless ``TILEINFER_QWEN4_GBSA_G2_MIN_ROWS`` overrides it.
G2_MIN_ROWS = G2_MIN_ROWS_DEFAULT
_MIN_ROWS_ENV = "TILEINFER_QWEN4_GBSA_G2_MIN_ROWS"

#: Warning keys already emitted in this process.  The wrapper is on the hot path; "this start
#: never used G2" must be visible once, not once per call.
_WARNED: Dict[str, bool] = {}


def _warn_once(key: str, message: str) -> None:
    """Emit one WARNING per distinct problem in this process.  Never raises."""
    if _WARNED.get(key):
        return
    _WARNED[key] = True
    try:
        logging.getLogger(__name__).warning("qwen4 gbsa compress: %s", message)
    except Exception:  # noqa: BLE001 - a warning must never break the call
        pass

_OP = None
_STORE_INSTALLED = False
#: Why the last install attempt ended the way it did.  Published in ``metrics()`` so the dump
#: can explain an empty block instead of just showing zeros.
_LAST_REASON = "not attempted"
#: The same for the store pair, kept separate so a store attempt cannot overwrite the reason
#: the compress block reports (they are two independent switches).
_STORE_REASON = "not attempted"

def configure_from_env() -> Dict[str, Any]:
    """Read the switches **once**; nothing on the trace surface touches ``os.environ``."""
    global _ENABLED, G2_MIN_ROWS
    _ENABLED = os.environ.get("TILEINFER_QWEN4_GBSA_COMPRESS", "1").strip().lower() in (
        "1", "true", "yes", "on")
    G2_MIN_ROWS = _read_min_rows()
    return {"enabled": _ENABLED, "g2_min_rows": G2_MIN_ROWS}


def _read_min_rows() -> int:
    """``TILEINFER_QWEN4_GBSA_G2_MIN_ROWS`` or the measured default.  Never raises.

    A bad value cannot be allowed to disable the floor silently *or* to crash install: it keeps
    the default and says so once.  ``0`` is legal and means "no row floor" (the R30/R35
    behaviour), which is what an A/B re-run needs.
    """
    raw = os.environ.get(_MIN_ROWS_ENV)
    if raw is None or not raw.strip():
        return G2_MIN_ROWS_DEFAULT
    try:
        value = int(raw.strip(), 0)
    except ValueError:
        _warn_once(f"env:{_MIN_ROWS_ENV}",
                   f"{_MIN_ROWS_ENV}={raw!r} is not an integer; using {G2_MIN_ROWS_DEFAULT}")
        return G2_MIN_ROWS_DEFAULT
    if value < 0:
        _warn_once(f"env:{_MIN_ROWS_ENV}",
                   f"{_MIN_ROWS_ENV}={value} is negative; using {G2_MIN_ROWS_DEFAULT}")
        return G2_MIN_ROWS_DEFAULT
    return value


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
        runtime = _runtime_flag(_RUNTIME_COMPRESS_FILE)
        if _MODE != "g2" or _PCP_ACTIVE or runtime is False:
            if runtime is False:
                _COUNTERS["fallback_runtime"] += 1
            else:
                _COUNTERS["fallback_pcp" if _PCP_ACTIVE else "fallback_disabled"] += 1
            return orig(raw_keys, raw_positions, compressor_state_cache,
                        compressor_state_block_table, token_to_req, query_start_loc,
                        logical_positions, compressed_slots, compress_ratio, rope_cache,
                        norm_weight=norm_weight, rotary_cache=rotary_cache,
                        compressed_cache=compressed_cache, norm_eps=norm_eps)
        # Fail closed on the one input the kernel cannot check for itself: the locator's
        # bisection is ``G2_SEARCH_STEPS`` deep, so it only addresses 2**steps requests.
        # Above that the vendor path runs and the reason is published (R34 §1).
        num_requests = int(query_start_loc.numel()) - 1
        if num_requests > MAX_G2_REQUESTS:
            _COUNTERS["fallback_num_requests"] += 1
            # Derived from the live threshold: a hard-coded 4096 would keep lying after
            # ``G2_SEARCH_STEPS`` changes (R36 §6.1).
            _COUNTERS["fallback_reason"] = f"num_requests>{MAX_G2_REQUESTS}"
            _warn_once(
                "num_requests",
                f"num_requests={num_requests} > {MAX_G2_REQUESTS} "
                f"(G2_SEARCH_STEPS={gbsa_qsa.G2_SEARCH_STEPS}); vendor path for this call, "
                f"G2 must not guess rows beyond 2**{gbsa_qsa.G2_SEARCH_STEPS} requests",
            )
            return orig(raw_keys, raw_positions, compressor_state_cache,
                        compressor_state_block_table, token_to_req, query_start_loc,
                        logical_positions, compressed_slots, compress_ratio, rope_cache,
                        norm_weight=norm_weight, rotary_cache=rotary_cache,
                        compressed_cache=compressed_cache, norm_eps=norm_eps)
        rows = token_to_req.numel()
        # R38 row floor: below it the grid cut cannot pay for its own launch.  The vendor path
        # is also the bitwise oracle, so a small call is bit-exact by construction.
        if rows <= G2_MIN_ROWS:
            _COUNTERS["fallback_rows"] += 1
            _COUNTERS["fallback_reason"] = f"rows<={G2_MIN_ROWS}"
            _warn_once(
                "rows",
                f"rows={rows} <= {G2_MIN_ROWS} (G2_MIN_ROWS, R38 device crossing); vendor "
                f"path for this call, G2's prefix launch costs more than the rows it saves",
            )
            return orig(raw_keys, raw_positions, compressor_state_cache,
                        compressor_state_block_table, token_to_req, query_start_loc,
                        logical_positions, compressed_slots, compress_ratio, rope_cache,
                        norm_weight=norm_weight, rotary_cache=rotary_cache,
                        compressed_cache=compressed_cache, norm_eps=norm_eps)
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
        # The live row floor, so a dump explains why a decode-shaped start counted no G2 calls
        # (R38).  Not a counter: it is a configuration value, frozen at ``install()``.
        "g2_min_rows": G2_MIN_ROWS,
        **{k: v for k, v in _COUNTERS.items()},
        "prefix_recomputed_per_call": True,
        "counts_are_static_in_graph": True,
        "counts_note": "counted inside the custom-op body (eager + capture); replay runs no Python",
    }


def state() -> Dict[str, Any]:
    return {"enabled": _ENABLED, "mode": _MODE, **metrics()}


def reset_for_tests() -> None:
    global _ENABLED, _MODE, _INSTALLED, _PCP_ACTIVE, _ORIG, _OP, G2_MIN_ROWS
    for key in _COUNTERS:
        _COUNTERS[key] = "" if key == "fallback_reason" else 0
    _WARNED.clear()
    _ENABLED, _MODE, _INSTALLED, _PCP_ACTIVE = False, "vendor", False, False
    _ORIG, _OP = None, None
    G2_MIN_ROWS = G2_MIN_ROWS_DEFAULT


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
    if _runtime_flag(_RUNTIME_STORE_FILE) is False:
        import importlib

        vendor = importlib.import_module("vllm_ascend.models.qwen4_exp.qsa")
        vendor._store_qsa_cache_rows(cache_a, slot_mapping, rows_a)  # noqa: SLF001
        vendor._store_qsa_cache_rows(cache_b, slot_mapping, rows_b)  # noqa: SLF001
        _STORE_COUNTERS["single_calls"] += 1
        return
    _STORE_COUNTERS["pair_calls"] += 1
    gbsa_store.store_rows_pair(cache_a, slot_mapping, rows_a, cache_b, slot_mapping, rows_b)


def install_store() -> Dict[str, Any]:
    """Patch the two vendor methods so each store pair becomes one launch."""
    global _STORE_INSTALLED
    if not os.environ.get("TILEINFER_QWEN4_GBSA_STORE", "1").strip().lower() in (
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

# --------------------------------------------------------------------------- #
# ⑤+⑥ compress + raw/rope ring store: one persistent kernel with a core barrier
# --------------------------------------------------------------------------- #
# Gate: TILEINFER_QWEN4_GBSA_COMPRESS_STORE=1 (default auto: off when G2 is
# installed, on when G2 is off/not installed).  The fused kernel runs vendor compress.
_CS_ENV = "TILEINFER_QWEN4_GBSA_COMPRESS_STORE"
_CS_ENABLED = False
_CS_INSTALLED = False
_CS_REASON = "not attempted"
_CS_ORIG: Any = None
_CS_SOURCE = ""
_CS_COUNTERS: Dict[str, int] = {
    "fused_calls": 0, "rows": 0, "fallback_non_fused": 0,
    "fallback_pcp": 0, "kernel_errors": 0,
}


def compress_store_configure_from_env() -> Dict[str, Any]:
    global _CS_ENABLED
    raw = os.environ.get(_CS_ENV, "").strip()
    if raw:
        _CS_ENABLED = raw.lower() in ("1", "true", "yes", "on")
    else:
        # The fused kernel runs vendor compress, so it is only the default when G2
        # did not install; with the shipped G2 default it stays off.
        _CS_ENABLED = not _INSTALLED
    return {"enabled": _CS_ENABLED, "default_from_g2": not raw}


def compress_store_metrics() -> Dict[str, Any]:
    return {
        "installed": _CS_INSTALLED,
        "reason": _CS_REASON,
        **{k: v for k, v in _CS_COUNTERS.items()},
    }


def _cs_update_and_compress(self, token_k, positions, raw_metadata, compressed_metadata):
    """Fused compress + raw/rope store, with the vendor method as the fallback."""
    global _CS_REASON
    if getattr(raw_metadata, "pcp_context", None) is not None:
        _CS_COUNTERS["fallback_pcp"] += 1
        return _CS_ORIG(self, token_k, positions, raw_metadata, compressed_metadata)
    num_tokens = int(raw_metadata.num_actual_tokens)
    if num_tokens <= 0:
        return _CS_ORIG(self, token_k, positions, raw_metadata, compressed_metadata)
    raw_key_cache = self.raw_key_cache.key_cache
    rope_position_cache = self.raw_key_cache.rope_position_cache
    compressed_cache = self.compressed_key_cache.kv_cache
    try:
        if rope_position_cache is None or not self._fused_norm_rope_eligible(
                token_k, positions, compressed_cache):
            _CS_COUNTERS["fallback_non_fused"] += 1
            return _CS_ORIG(self, token_k, positions, raw_metadata, compressed_metadata)
        import importlib

        qsa_indexer = importlib.import_module("vllm.models.qwen4_exp.common.qsa_indexer")
        position_rows = qsa_indexer.canonical_qsa_rope_positions(positions)[:num_tokens].to(
            device=raw_key_cache.device)
        rotary_cache = self.rotary_emb._match_cos_sin_cache_dtype(token_k)  # noqa: SLF001
        section = list(getattr(self.rotary_emb, "mrope_section", []) or [0, 0, 0])
        gbsa_compress_store.launch(
            token_k[:num_tokens],
            position_rows,
            raw_key_cache,
            rope_position_cache,
            raw_metadata.block_table,
            raw_metadata.token_to_req,
            raw_metadata.query_start_loc,
            raw_metadata.logical_positions,
            compressed_metadata.slot_mapping,
            self.k_layernorm.weight,
            rotary_cache,
            compressed_cache,
            raw_metadata.slot_mapping,
            vendor_source=_CS_SOURCE,
            compress_ratio=self.compress_ratio,
            norm_eps=self.k_layernorm.variance_epsilon,
            mrope_h=section[1] if len(section) > 1 else 0,
            mrope_w=section[2] if len(section) > 2 else 0,
        )
        _CS_COUNTERS["fused_calls"] += 1
        _CS_COUNTERS["rows"] += num_tokens
        return None
    except Exception as exc:  # noqa: BLE001 - vendor fallback must win
        _CS_COUNTERS["kernel_errors"] += 1
        _CS_REASON = f"{type(exc).__name__}: {exc}"
        return _CS_ORIG(self, token_k, positions, raw_metadata, compressed_metadata)


def install_compress_store() -> Dict[str, Any]:
    """Patch ``AscendQSAIndexer._update_and_compress`` once.  Never raises."""
    global _CS_INSTALLED, _CS_REASON, _CS_ORIG, _CS_SOURCE
    if _CS_INSTALLED:
        return {"installed": True, "reason": _CS_REASON, **compress_store_metrics()}
    compress_store_configure_from_env()
    if not _CS_ENABLED:
        _CS_REASON = (
            "disabled by default (G2 installed; set COMPRESS=0 and COMPRESS_STORE=1 to use it)"
            if _INSTALLED else f"disabled by {_CS_ENV}"
        )
        return {"installed": False, "reason": _CS_REASON, **compress_store_metrics()}
    if _INSTALLED:
        # The fused kernel runs the vendor compress body; an installed G2 patches a
        # different compress launch that this wrapper bypasses.  Keep one at a time.
        _CS_REASON = "conflicts with installed G2 (TILEINFER_QWEN4_GBSA_COMPRESS=1)"
        return {"installed": False, "reason": _CS_REASON, **compress_store_metrics()}
    try:
        import importlib

        model_qsa = importlib.import_module(_MODEL_MODULE)
        source, rotary_dim, mrope_h, mrope_w = load_vendor()
        ok, why = gbsa_compress_store.available(source)
        if not ok:
            _CS_REASON = why
            return {"installed": False, "reason": _CS_REASON, **compress_store_metrics()}
        _CS_SOURCE = source
        _CS_ORIG = model_qsa.AscendQSAIndexer.__dict__.get("_update_and_compress")
        if _CS_ORIG is None:
            raise RuntimeError("AscendQSAIndexer._update_and_compress is not defined on the class")
        model_qsa.AscendQSAIndexer._update_and_compress = _cs_update_and_compress
        _CS_INSTALLED = True
        _CS_REASON = "ok"
        print(f"[tileinfer] gbsa_compress_store install: {compress_store_metrics()}", flush=True)
        return {"installed": True, "reason": _CS_REASON, **compress_store_metrics()}
    except Exception as exc:  # noqa: BLE001
        _CS_REASON = f"{type(exc).__name__}: {exc}"
        return {"installed": False, "reason": _CS_REASON, **compress_store_metrics()}


def reset_compress_store_for_tests() -> None:
    global _CS_INSTALLED, _CS_REASON, _CS_ORIG, _CS_SOURCE
    _CS_INSTALLED = False
    _CS_REASON = "not attempted"
    _CS_ORIG = None
    _CS_SOURCE = ""
    for key in _CS_COUNTERS:
        _CS_COUNTERS[key] = 0
