"""Installation half of P1 (indexer bypass) and P3 (compress skip): the only place that touches
``vllm_ascend``.

Split mirrors ``qwen4_gbsa.py`` / ``qwen4_meta_fuse.py``: ``providers/capability/
qwen4_indexer_bypass.py`` owns the two predicates and the reference arithmetic, this module owns

* the three vendor call sites (LI chain, LI metadata, compress launch) and their bindings,
* the two switches and the graph-capture gate that decides whether a per-step branch may exist
  at all,
* the ``metrics`` blocks that make "the switch is on and nothing fired" audible (P9).

The three sites
---------------
``chain``     ``vllm_ascend.models.qwen4_exp.qsa.qsa_select_paged_tokens_lightning_v2`` -- the
              LI launch, ``prepare_qsa_lightning_v2_inputs`` and the pack launch: 10 x (14.30 +
              2.98 + 2.95) us/step in the round-3 ledger.  Replaced by one vectorised fill of the
              caller's index buffer (the selection *is* ``0..n-1``, see the provider docstring).
``metadata``  ``Qwen4ExpPreparedInputAdapter._prepare_lightning``'s
              ``lightning_indexer_metadata`` op: 89.23 us/step, once per step.  It runs *outside*
              the captured graph (``prepare_attention_metadata`` is called "before graph
              replay"), so its per-step decision is not frozen -- but it is only skipped when the
              chain site may also be skipped, because the metadata tensor is LI's argument.
``compress``  ``qsa_compress_groups_with_ratio``: 9.79 us x 10 layers.  Skipped only when every
              row of the step has an invalid compressed slot, in which case the launch writes
              nothing to the cache and both non-fused outputs are zeros.

The graph-capture gate (why this feature is fail-closed on a captured service)
-----------------------------------------------------------------------------
A Python branch inside a captured ACL graph is evaluated once, at capture.  A per-step bypass
decided there would apply to every later replay -- including replays whose context is far past
``token_topk`` -- which is a silent wrong answer, not a lost optimisation.  So:

* ``chain`` bypasses *inside a capture* only when the decision is graph-invariant, i.e. when
  ``ceil(max_model_len / compress_ratio) <= block_topk``: no request that process will ever serve
  can leave the budget;
* ``chain`` bypasses *outside* a capture step (eager service, or prefill steps of a
  ``FULL_DECODE_ONLY`` service) on the per-step bound, which is exact there;
* ``compress`` never bypasses when frozen: "no group completes" advances every replay.

The gate reads ``model_config.enforce_eager`` / ``compilation_config.cudagraph_mode`` (config
integers, no device read) and, belt and braces, ``torch.npu.is_current_stream_capturing()``.  An
unreadable config is treated as "graph service" -- fail-closed means "no gain", never "wrong
answer".  ``TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH=0|1`` overrides the detection for an experiment.

Counters
--------
``indexer_bypass``: ``calls`` / ``bypassed`` / ``skipped_reason`` / ``bypassed_chain`` /
``bypassed_metadata`` / ``reason_hist`` / ``filled_rows`` / ``errors``.
``compress_skip``: ``calls`` / ``skipped`` / ``skipped_reason`` / ``reason_hist`` / ``errors``.
``bypassed`` is the number of steps where the *chain* site did not launch LI/prepare/pack; a run
with ``calls > 0`` and ``bypassed == 0`` is a gate that never fires, and ``reason_hist`` says why.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import torch

from ..providers.capability import qwen4_indexer_bypass as P

_MODEL_MODULE = "vllm_ascend.models.qwen4_exp.qsa"
_ADAPTER_MODULE = "vllm_ascend.models.qwen4_exp.input_adapter"
_INDEXER_MODULE = "vllm.models.qwen4_exp.common.qsa_indexer"
_SELECT_NAME = "qsa_select_paged_tokens_lightning_v2"
_COMPRESS_NAME = "qsa_compress_groups_with_ratio"
_ADAPTER_CLASS = "Qwen4ExpPreparedInputAdapter"
_PREPARE_NAME = "_prepare_lightning"
#: The QSA layer class that owns ``_update_and_compress``.  P3 needs it because the compress
#: launcher is called with tensors only: the step metadata (phases, host lengths) is not an
#: argument, so the decision is taken one frame up and published for the duration of the call.
_LAYER_CLASS = "AscendQSAIndexer"
_UPDATE_NAME = "_update_and_compress"
#: The indexer metadata builder: the only place that still has ``CommonAttentionMetadata``'s
#: *host* mirrors (``seq_lens_cpu_upper_bound`` / ``query_start_loc_cpu``) in the same frame.
_INDEXER_BUILDER = "QSAIndexerMetadataBuilder"

#: Experiment override for the graph-capture detection (``0`` = eager, ``1`` = captured).
_GRAPH_ENV = "TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH"

_ENABLED = False                    # P1: TILEINFER_QWEN4_INDEXER_BYPASS=1
_COMPRESS_ENABLED = False           # P3: TILEINFER_QWEN4_COMPRESS_SKIP=1
_SWITCH_RAW = ""
_COMPRESS_RAW = ""
_INSTALLED = False
_COMPRESS_INSTALLED = False
_REASON = "not attempted"
_COMPRESS_REASON = "not attempted"

_ORIG_SELECT: Any = None
_ORIG_COMPRESS: Any = None
_ORIG_PREPARE: Any = None
_ORIG_UPDATE: Any = None
_ORIG_BUILD: Any = None
#: The current step's P3 decision, published by ``_update_and_compress`` for the launcher one
#: frame below it.  ``None`` outside that call, which the launcher reads as "no decision".
_STEP_DECISION: Optional[P.Decision] = None

_GRAPH_MODE_CACHE: Optional[bool] = None
_MAX_MODEL_LEN_CACHE: Optional[int] = None

_COUNTERS: Dict[str, Any] = {
    "calls": 0,
    "bypassed": 0,
    "bypassed_chain": 0,
    "bypassed_metadata": 0,
    "skipped_reason": "",
    "reason_hist": {},
    "filled_rows": 0,
    "errors": 0,
    "provider_calls": 0,
    "metadata_calls": 0,
}

_COMPRESS_COUNTERS: Dict[str, Any] = {
    "calls": 0,
    "skipped": 0,
    "skipped_reason": "",
    "reason_hist": {},
    "errors": 0,
    "rows_skipped": 0,
}

_WARNED: Dict[str, bool] = {}


def _warn_once(key: str, message: str) -> None:
    if _WARNED.get(key):
        return
    _WARNED[key] = True
    try:
        logging.getLogger(__name__).warning("qwen4 indexer bypass: %s", message)
    except Exception:  # noqa: BLE001 - a warning must never break the call
        pass


def _bump(hist: Dict[str, int], reason: str) -> None:
    hist[reason] = int(hist.get(reason, 0)) + 1


def configure_from_env() -> Dict[str, Any]:
    """Read both switches **once**; the hot path never touches ``os.environ``."""
    global _ENABLED, _COMPRESS_ENABLED, _SWITCH_RAW, _COMPRESS_RAW
    _SWITCH_RAW = os.environ.get(P.ENV_ENABLE, "")
    _COMPRESS_RAW = os.environ.get(P.ENV_COMPRESS_SKIP, "")
    enabled = P.parse_switch(_SWITCH_RAW)
    compress = P.parse_switch(_COMPRESS_RAW)
    if enabled is None and _SWITCH_RAW.strip():
        _warn_once("p1-switch", f"{P.ENV_ENABLE}={_SWITCH_RAW!r} is not a switch; staying off")
    if compress is None and _COMPRESS_RAW.strip():
        _warn_once("p3-switch", f"{P.ENV_COMPRESS_SKIP}={_COMPRESS_RAW!r} is not a switch; "
                                f"staying off")
    _ENABLED = bool(enabled) and not os.environ.get(P.ENV_DISABLE)
    _COMPRESS_ENABLED = bool(compress) and not os.environ.get(P.ENV_DISABLE_COMPRESS)
    return {"enabled": _ENABLED, "compress_skip": _COMPRESS_ENABLED}


def reset_for_tests() -> None:
    """Forgot every binding and counter.  Tests only; never called on a serving path."""
    global _INSTALLED, _COMPRESS_INSTALLED, _REASON, _COMPRESS_REASON
    global _ORIG_SELECT, _ORIG_COMPRESS, _ORIG_PREPARE, _ENABLED, _COMPRESS_ENABLED
    global _GRAPH_MODE_CACHE, _MAX_MODEL_LEN_CACHE, _ORIG_UPDATE, _ORIG_BUILD, _STEP_DECISION
    _uninstall_chain(quiet=True)
    _uninstall_compress(quiet=True)
    _INSTALLED = False
    _COMPRESS_INSTALLED = False
    _REASON = "not attempted"
    _COMPRESS_REASON = "not attempted"
    _ORIG_SELECT = None
    _ORIG_COMPRESS = None
    _ORIG_PREPARE = None
    _ORIG_UPDATE = None
    _ORIG_BUILD = None
    _STEP_DECISION = None
    _ENABLED = False
    _COMPRESS_ENABLED = False
    _GRAPH_MODE_CACHE = None
    _MAX_MODEL_LEN_CACHE = None
    for key in list(_COUNTERS):
        _COUNTERS[key] = {} if key == "reason_hist" else (0 if key != "skipped_reason" else "")
    for key in list(_COMPRESS_COUNTERS):
        _COMPRESS_COUNTERS[key] = {} if key == "reason_hist" else (
            0 if key != "skipped_reason" else "")
    _WARNED.clear()


# --------------------------------------------------------------------------------------------
# graph / config probes (host integers only)
# --------------------------------------------------------------------------------------------
def _current_config() -> Any:
    try:
        from vllm.config import get_current_vllm_config

        return get_current_vllm_config()
    except Exception:  # noqa: BLE001 - no context is "unknown", which fails closed
        return None


def max_model_len() -> Optional[int]:
    """The model's maximum context, as a config integer; ``None`` when unreadable.

    This is the only bound that is constant for a captured graph's whole life, and therefore the
    only one a frozen branch may use.
    """
    global _MAX_MODEL_LEN_CACHE
    if _MAX_MODEL_LEN_CACHE is not None:
        return _MAX_MODEL_LEN_CACHE
    cfg = _current_config()
    model = getattr(cfg, "model_config", None)
    value = getattr(model, "max_model_len", None)
    try:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            _MAX_MODEL_LEN_CACHE = int(value)
    except Exception:  # noqa: BLE001
        return None
    return _MAX_MODEL_LEN_CACHE


def graph_mode() -> bool:
    """Does this process capture ACL graphs for decode?  Unknown -> ``True`` (fail closed)."""
    global _GRAPH_MODE_CACHE
    if _GRAPH_MODE_CACHE is not None:
        return _GRAPH_MODE_CACHE
    override = P.parse_switch(os.environ.get(_GRAPH_ENV))
    if override is not None:
        _GRAPH_MODE_CACHE = bool(override)
        return _GRAPH_MODE_CACHE
    answer = True
    try:
        cfg = _current_config()
        model = getattr(cfg, "model_config", None)
        if model is not None and bool(getattr(model, "enforce_eager", False)):
            answer = False
        else:
            comp = getattr(cfg, "compilation_config", None)
            mode = getattr(comp, "cudagraph_mode", None)
            name = str(getattr(mode, "name", mode) or "").upper()
            if name.endswith("NONE"):
                answer = False
    except Exception:  # noqa: BLE001 - unreadable config keeps the conservative answer
        answer = True
    _GRAPH_MODE_CACHE = bool(answer)
    return _GRAPH_MODE_CACHE


def in_capture() -> bool:
    """Is the current stream capturing?  Never raises; unknown is ``False`` (the config gate
    above is the load-bearing one, this is the second line of defence)."""
    try:
        npu = getattr(torch, "npu", None)
        probe = getattr(npu, "is_current_stream_capturing", None)
        if probe is None:
            return False
        return bool(probe())
    except Exception:  # noqa: BLE001
        return False


def _frozen(metadata: Any) -> bool:
    """Would a branch taken now be baked into a captured graph?

    Inside a capture: yes.  Outside one, only a uniform-decode step of a graph service is
    captured at all (``FULL_DECODE_ONLY``), so prefill and mixed steps -- which run eagerly --
    keep the per-step answer.
    """
    if in_capture():
        return True
    if not graph_mode():
        return False
    prefills = getattr(metadata, "num_prefills", 0)
    try:
        return int(prefills) == 0
    except Exception:  # noqa: BLE001 - unknown phase is the conservative one
        return True


# --------------------------------------------------------------------------------------------
# decisions
# --------------------------------------------------------------------------------------------
def _chain_decision(
    *,
    query: Any,
    metadata: Any,
    token_topk: Any,
    compress_ratio: Any,
    out: Any,
) -> P.Decision:
    width = None
    if out is not None:
        try:
            width = int(out.shape[1])
        except Exception:  # noqa: BLE001
            width = -1
    else:
        try:
            width = P.selection_width(int(token_topk), int(compress_ratio))
        except Exception:  # noqa: BLE001
            width = None
    rows = None
    if query is not None:
        try:
            rows = int(query.shape[0])
        except Exception:  # noqa: BLE001
            rows = None
    return P.decide_indexer_bypass(
        enabled=_ENABLED,
        site=P.SITE_CHAIN,
        rows=rows,
        token_topk=token_topk,
        compress_ratio=compress_ratio,
        max_seq_len=getattr(metadata, "max_seq_len", None),
        max_model_len=max_model_len(),
        graph_frozen=_frozen(metadata),
        out_width=width,
    )


def _metadata_decision(*, metadata: Any, layer: Any) -> P.Decision:
    indexer = getattr(layer, "indexer", None)
    topk = getattr(indexer, "token_topk", None)
    ratio = getattr(indexer, "compress_ratio", None)
    rows = getattr(metadata, "num_actual_tokens", None)
    try:
        width = P.selection_width(int(topk), int(ratio))
    except Exception:  # noqa: BLE001
        width = None
    return P.decide_indexer_bypass(
        enabled=_ENABLED,
        site=P.SITE_METADATA,
        rows=rows,
        token_topk=topk,
        compress_ratio=ratio,
        max_seq_len=getattr(metadata, "max_seq_len", None),
        max_model_len=max_model_len(),
        graph_frozen=_frozen(metadata),
        out_width=width,
    )


def _compress_decision(*, metadata: Any, ratio: Any, rows: Any) -> P.Decision:
    lens, qlens, exact = _host_lengths(metadata)
    return P.decide_compress_skip(
        enabled=_COMPRESS_ENABLED,
        rows=rows,
        compress_ratio=ratio,
        num_prefills=getattr(metadata, "num_prefills", 0),
        max_query_len=getattr(metadata, "max_query_len", None),
        seq_lens_host=lens,
        seq_lens_exact=exact,
        query_lens_host=qlens,
        graph_frozen=_frozen(metadata),
    )


def _host_lengths(metadata: Any) -> tuple:
    """``(seq_lens, query_lens, exact)`` from host mirrors only -- no device read.

    ``seq_lens_cpu_upper_bound`` is exact for every row outside async spec decode
    (``vllm/v1/attention/backend.py:450-454``) and optimistic inside it, so the exactness flag is
    the *absence* of a speculative config, not a property of the tensor.
    """
    lens = getattr(metadata, "_tileinfer_seq_lens_host", None)
    qlens = getattr(metadata, "_tileinfer_query_lens_host", None)
    if lens is None:
        return None, None, False
    exact = bool(getattr(metadata, "_tileinfer_seq_lens_exact", False))
    return list(lens), (None if qlens is None else list(qlens)), exact


# --------------------------------------------------------------------------------------------
# the fill (what replaces LI + prepare + pack)
# --------------------------------------------------------------------------------------------
def _fill_full_selection(
    *,
    query: Any,
    metadata: Any,
    token_topk: int,
    compress_ratio: int,
    out: Any,
) -> Any:
    rows = int(query.shape[0])
    width = P.selection_width(int(token_topk), int(compress_ratio))
    if out is None:
        out = torch.empty((rows, width), dtype=torch.int32, device=query.device)
    positions = metadata.logical_positions[:rows]
    lengths = metadata.seq_lens
    token_to_req = metadata.token_to_req[:rows]
    packed = P.full_selection_rows(
        positions=positions,
        lengths=lengths,
        token_to_req=token_to_req,
        compress_ratio=int(compress_ratio),
        token_topk=int(token_topk),
    )
    if tuple(out.shape)[0] != rows:
        # The vendor clears the whole caller buffer before packing the live rows; padding rows
        # must stay -1 or a stale selection from the previous step leaks into GBSA.
        out.fill_(-1)
    out[:rows, :width].copy_(packed.to(device=out.device, dtype=out.dtype))
    _COUNTERS["filled_rows"] = int(_COUNTERS["filled_rows"]) + rows
    return out


# --------------------------------------------------------------------------------------------
# bindings
# --------------------------------------------------------------------------------------------
def _uninstall_chain(quiet: bool = False) -> None:
    global _INSTALLED
    if _ORIG_SELECT is None and _ORIG_PREPARE is None:
        # Nothing was bound: do **not** import the vendor module just to restore nothing.  A
        # needless import of ``vllm_ascend.models.qwen4_exp.qsa`` is ~seconds and it pollutes
        # ``sys.modules`` for every other test in the process.
        _INSTALLED = False
        return
    try:
        import importlib

        module = importlib.import_module(_MODEL_MODULE)
        if _ORIG_SELECT is not None:
            setattr(module, _SELECT_NAME, _ORIG_SELECT)
        adapter = importlib.import_module(_ADAPTER_MODULE)
        cls = getattr(adapter, _ADAPTER_CLASS, None)
        if cls is not None and _ORIG_PREPARE is not None:
            setattr(cls, _PREPARE_NAME, _ORIG_PREPARE)
        _INSTALLED = False
    except Exception as exc:  # noqa: BLE001 - an uninstall must never raise
        if not quiet:
            _warn_once("uninstall", f"uninstall failed: {type(exc).__name__}: {exc}")


def _uninstall_compress(quiet: bool = False) -> None:
    global _COMPRESS_INSTALLED, _STEP_DECISION
    _STEP_DECISION = None
    if _ORIG_COMPRESS is None and _ORIG_UPDATE is None and _ORIG_BUILD is None:
        _COMPRESS_INSTALLED = False
        return
    try:
        import importlib

        module = importlib.import_module(_MODEL_MODULE)
        if _ORIG_COMPRESS is not None:
            setattr(module, _COMPRESS_NAME, _ORIG_COMPRESS)
        layer_cls = getattr(module, _LAYER_CLASS, None)
        if layer_cls is not None and _ORIG_UPDATE is not None:
            setattr(layer_cls, _UPDATE_NAME, _ORIG_UPDATE)
        indexer = importlib.import_module(_INDEXER_MODULE)
        builder = getattr(indexer, _INDEXER_BUILDER, None)
        if builder is not None and _ORIG_BUILD is not None:
            setattr(builder, "build", _ORIG_BUILD)
        _STEP_DECISION = None
        _COMPRESS_INSTALLED = False
    except Exception as exc:  # noqa: BLE001
        if not quiet:
            _warn_once("uninstall-compress", f"uninstall failed: {type(exc).__name__}: {exc}")


def _select_wrapper(query, compressed_key_cache, attn_metadata, token_topk, compress_ratio,
                    out=None):
    """P1 ``chain`` site."""
    global _ORIG_SELECT
    _COUNTERS["calls"] = int(_COUNTERS["calls"]) + 1
    _COUNTERS["provider_calls"] = int(_COUNTERS["provider_calls"]) + 1
    try:
        decision = _chain_decision(
            query=query, metadata=attn_metadata, token_topk=token_topk,
            compress_ratio=compress_ratio, out=out,
        )
    except Exception as exc:  # noqa: BLE001 - a gate that raises must not break the forward
        _COUNTERS["errors"] = int(_COUNTERS["errors"]) + 1
        _warn_once("chain-decide", f"{type(exc).__name__}: {exc}")
        return _ORIG_SELECT(query, compressed_key_cache, attn_metadata, token_topk,
                            compress_ratio, out)
    if not decision.ok:
        _COUNTERS["skipped_reason"] = decision.reason
        _bump(_COUNTERS["reason_hist"], decision.reason)
        return _ORIG_SELECT(query, compressed_key_cache, attn_metadata, token_topk,
                            compress_ratio, out)
    try:
        result = _fill_full_selection(
            query=query, metadata=attn_metadata, token_topk=token_topk,
            compress_ratio=compress_ratio, out=out,
        )
    except Exception as exc:  # noqa: BLE001 - fall back to the vendor chain, never a half fill
        _COUNTERS["errors"] = int(_COUNTERS["errors"]) + 1
        _warn_once("chain-fill", f"{type(exc).__name__}: {exc}")
        return _ORIG_SELECT(query, compressed_key_cache, attn_metadata, token_topk,
                            compress_ratio, out)
    _COUNTERS["bypassed"] = int(_COUNTERS["bypassed"]) + 1
    _COUNTERS["bypassed_chain"] = int(_COUNTERS["bypassed_chain"]) + 1
    _COUNTERS["skipped_reason"] = P.R_OK
    _bump(_COUNTERS["reason_hist"], P.R_OK)
    return result


def _prepare_lightning_wrapper(self, layer, metadata, *, prepared_this_step):
    """P1 ``metadata`` site: 89.23 us/step, one call, outside the captured graph."""
    global _ORIG_PREPARE
    _COUNTERS["metadata_calls"] = int(_COUNTERS["metadata_calls"]) + 1
    try:
        decision = _metadata_decision(metadata=metadata, layer=layer)
    except Exception as exc:  # noqa: BLE001
        _COUNTERS["errors"] = int(_COUNTERS["errors"]) + 1
        _warn_once("meta-decide", f"{type(exc).__name__}: {exc}")
        return _ORIG_PREPARE(self, layer, metadata, prepared_this_step=prepared_this_step)
    if not decision.ok:
        _bump(_COUNTERS["reason_hist"], decision.reason)
        return _ORIG_PREPARE(self, layer, metadata, prepared_this_step=prepared_this_step)
    # The metadata tensor is LI's argument; it is only dead when the chain site also bypasses
    # for this same step.  Both read the same host field of the same metadata object, so the two
    # answers agree by construction -- but say it in code, because a divergence here is exactly
    # the "stale metadata + fresh index buffer" class of bug.
    _COUNTERS["bypassed_metadata"] = int(_COUNTERS["bypassed_metadata"]) + 1
    _bump(_COUNTERS["reason_hist"], P.R_OK)
    return None


def _update_and_compress_wrapper(self, token_k, positions, raw_metadata, compressed_metadata):
    """P3's decision frame: it is the only frame that holds the step metadata.

    Everything else in the method (the raw-ring store, the position-row store) still runs; only
    the compress launch below us is dropped, and only when the decision says the launch is a
    no-op.  The decision is published in a module global for exactly the duration of this call
    (synchronous, single-threaded per forward), so the launcher's own frame needs no new
    argument -- the vendor ABI stays untouched.
    """
    global _STEP_DECISION, _ORIG_UPDATE
    previous = _STEP_DECISION
    try:
        rows = int(token_k.shape[0])
        _STEP_DECISION = _compress_decision(
            metadata=compressed_metadata, ratio=getattr(self, "compress_ratio", None), rows=rows
        )
    except Exception as exc:  # noqa: BLE001 - a gate that raises must not break the forward
        _COUNTERS["errors"] = int(_COUNTERS["errors"]) + 1
        _warn_once("compress-frame", f"{type(exc).__name__}: {exc}")
        _STEP_DECISION = P.Decision(False, "decide_failed", "compress")
    try:
        return _ORIG_UPDATE(self, token_k, positions, raw_metadata, compressed_metadata)
    finally:
        _STEP_DECISION = previous


def _compress_wrapper(
    raw_keys,
    raw_positions,
    compressor_state_cache,
    compressor_state_block_table,
    token_to_req,
    query_start_loc,
    logical_positions,
    compressed_slots,
    compress_ratio,
    rope_cache=None,
    **kwargs,
):
    """P3: drop the launch when every row's compressed slot is invalid."""
    global _ORIG_COMPRESS
    _COMPRESS_COUNTERS["calls"] = int(_COMPRESS_COUNTERS["calls"]) + 1
    decision = _STEP_DECISION
    try:
        rows = int(token_to_req.numel())
    except Exception:  # noqa: BLE001
        rows = 0
    if decision is None:
        decision = P.Decision(False, "no_step_metadata", "compress")
    elif decision.ok and decision.bound and rows and rows != decision.bound:
        # The frame counted ``token_k`` rows, the launcher counts ``token_to_req`` rows; a
        # disagreement means the batch changed under us.  Never skip on a stale count.
        decision = P.Decision(False, "rows_mismatch", "compress")
    if not decision.ok:
        _COMPRESS_COUNTERS["skipped_reason"] = decision.reason
        _bump(_COMPRESS_COUNTERS["reason_hist"], decision.reason)
        return _ORIG_COMPRESS(
            raw_keys, raw_positions, compressor_state_cache, compressor_state_block_table,
            token_to_req, query_start_loc, logical_positions, compressed_slots, compress_ratio,
            rope_cache, **kwargs,
        )
    fused = kwargs.get("compressed_cache") is not None
    _COMPRESS_COUNTERS["skipped"] = int(_COMPRESS_COUNTERS["skipped"]) + 1
    _COMPRESS_COUNTERS["rows_skipped"] = int(_COMPRESS_COUNTERS["rows_skipped"]) + rows
    _COMPRESS_COUNTERS["skipped_reason"] = P.R_OK
    _bump(_COMPRESS_COUNTERS["reason_hist"], P.R_OK)
    if fused:
        # The fused arm returns nothing and writes only under ``valid_slot``: nothing to write.
        return None
    return P.zeros_outputs(
        rows,
        int(raw_keys.shape[-1]),
        raw_keys.dtype,
        raw_keys.device,
        first_position_width=int(raw_positions.shape[-1]),
    )


def attach_step_metadata(metadata: Any, *, seq_lens_host, query_lens_host,
                         seq_lens_exact: bool) -> None:
    """Hand P3 its host mirrors.  Called by :func:`stamp_step_metadata`; never by a kernel.

    Kept as a separate function so a test can drive the P3 gate without a vendor build.
    """
    try:
        setattr(metadata, "_tileinfer_seq_lens_host", tuple(int(x) for x in seq_lens_host))
        setattr(metadata, "_tileinfer_query_lens_host",
                None if query_lens_host is None else tuple(int(x) for x in query_lens_host))
        setattr(metadata, "_tileinfer_seq_lens_exact", bool(seq_lens_exact))
    except Exception:  # noqa: BLE001 - a read-only metadata object simply gets no P3 arm
        pass


def _host_vector(value: Any) -> Optional[list]:
    """A host-side vector as a Python list, or ``None``.  A device tensor is **not** read.

    ``seq_lens_cpu_upper_bound`` and ``query_start_loc_cpu`` are CPU tensors by contract
    (``vllm/v1/attention/backend.py:401-403, 450-454``); anything else is refused rather than
    silently synchronised.
    """
    if value is None:
        return None
    try:
        device = getattr(value, "device", None)
        if device is not None and getattr(device, "type", "") != "cpu":
            return None
        if hasattr(value, "tolist"):
            return [int(x) for x in value.tolist()]
        return [int(x) for x in value]
    except Exception:  # noqa: BLE001
        return None


def stamp_step_metadata(metadata: Any, common: Any, *, speculative: bool) -> None:
    """Copy ``CommonAttentionMetadata``'s host mirrors onto the indexer metadata object.

    ``seq_lens_cpu_upper_bound`` is documented exact for every row outside async spec decode
    (``vllm/v1/attention/backend.py:450-454``), so its exactness is decided by the *absence of a
    speculative config*, not by inspecting the tensor.  Unknown means "not exact" and P3 then
    fails closed -- the only cost is the lost skip.
    """
    if metadata is None or common is None:
        return
    lens = _host_vector(getattr(common, "seq_lens_cpu_upper_bound", None))
    if lens is None:
        lens = _host_vector(getattr(common, "seq_lens_cpu", None))
    starts = _host_vector(getattr(common, "query_start_loc_cpu", None))
    qlens = None
    if starts is not None and len(starts) >= 2:
        qlens = [max(starts[i + 1] - starts[i], 0) for i in range(len(starts) - 1)]
    if lens is None:
        return
    if qlens is not None and len(qlens) != len(lens):
        # Padded / virtual batches can disagree; without a consistent pair the gate is blind.
        qlens = None
    attach_step_metadata(metadata, seq_lens_host=lens, query_lens_host=qlens,
                         seq_lens_exact=not speculative)


def _build_wrapper(self, common_prefix_len, common_attn_metadata, fast_build=False):
    """Stamp P3's host mirrors on the metadata the layer will receive this step."""
    global _ORIG_BUILD
    metadata = _ORIG_BUILD(self, common_prefix_len, common_attn_metadata, fast_build=fast_build)
    try:
        config = getattr(self, "vllm_config", None)
        speculative = getattr(config, "speculative_config", None) is not None
        stamp_step_metadata(metadata, common_attn_metadata, speculative=speculative)
    except Exception as exc:  # noqa: BLE001 - a stamp failure must not break metadata build
        _warn_once("stamp", f"{type(exc).__name__}: {exc}")
    return metadata


def _off_reason(env: str, raw: str) -> str:
    """Why an arm did not arm, in a form the self-report line can print verbatim."""
    if not raw.strip():
        return f"{env} unset (default off)"
    if P.parse_switch(raw) is None:
        return f"{env}={raw!r} is not a switch (0|off / 1|on); staying off"
    return f"disabled by {env}"


def install() -> Dict[str, Any]:
    """Bind P1.  Returns ``{"installed": bool, "reason": str}``; never raises."""
    global _INSTALLED, _REASON, _ORIG_SELECT, _ORIG_PREPARE
    configure_from_env()
    if not _ENABLED:
        _REASON = _off_reason(P.ENV_ENABLE, _SWITCH_RAW)
        return {"installed": False, "reason": _REASON}
    if _INSTALLED:
        return {"installed": True, "reason": "already installed"}
    try:
        import importlib

        module = importlib.import_module(_MODEL_MODULE)
        adapter = importlib.import_module(_ADAPTER_MODULE)
    except Exception as exc:  # noqa: BLE001 - missing vendor module is a reportable state
        _REASON = f"vendor module unavailable: {type(exc).__name__}: {exc}"
        return {"installed": False, "reason": _REASON}
    try:
        if not hasattr(module, _SELECT_NAME):
            _REASON = f"{_MODEL_MODULE} has no {_SELECT_NAME} (vendor drift)"
            return {"installed": False, "reason": _REASON}
        _ORIG_SELECT = getattr(module, _SELECT_NAME)
        setattr(module, _SELECT_NAME, _select_wrapper)
        cls = getattr(adapter, _ADAPTER_CLASS, None)
        if cls is not None and hasattr(cls, _PREPARE_NAME):
            _ORIG_PREPARE = getattr(cls, _PREPARE_NAME)
            setattr(cls, _PREPARE_NAME, _prepare_lightning_wrapper)
    except Exception as exc:  # noqa: BLE001 - a half install must roll back, not linger
        _uninstall_chain(quiet=True)
        _REASON = f"bind failed: {type(exc).__name__}: {exc}"
        return {"installed": False, "reason": _REASON}
    _INSTALLED = True
    _REASON = "ok"
    _register_metrics()
    return {"installed": True, "reason": "ok"}


def install_compress_skip() -> Dict[str, Any]:
    """Bind P3.  Independent of P1: different launch, different failure mode."""
    global _COMPRESS_INSTALLED, _COMPRESS_REASON, _ORIG_COMPRESS
    configure_from_env()
    if not _COMPRESS_ENABLED:
        _COMPRESS_REASON = _off_reason(P.ENV_COMPRESS_SKIP, _COMPRESS_RAW)
        return {"installed": False, "reason": _COMPRESS_REASON}
    if _COMPRESS_INSTALLED:
        return {"installed": True, "reason": "already installed"}
    try:
        import importlib

        module = importlib.import_module(_MODEL_MODULE)
    except Exception as exc:  # noqa: BLE001
        _COMPRESS_REASON = f"vendor module unavailable: {type(exc).__name__}: {exc}"
        return {"installed": False, "reason": _COMPRESS_REASON}
    if not hasattr(module, _COMPRESS_NAME):
        _COMPRESS_REASON = f"{_MODEL_MODULE} has no {_COMPRESS_NAME} (vendor drift)"
        return {"installed": False, "reason": _COMPRESS_REASON}
    try:
        _ORIG_COMPRESS = getattr(module, _COMPRESS_NAME)
        setattr(module, _COMPRESS_NAME, _compress_wrapper)
    except Exception as exc:  # noqa: BLE001
        _COMPRESS_REASON = f"bind failed: {type(exc).__name__}: {exc}"
        return {"installed": False, "reason": _COMPRESS_REASON}
    layer_cls = getattr(module, _LAYER_CLASS, None)
    if layer_cls is None or not hasattr(layer_cls, _UPDATE_NAME):
        _uninstall_compress(quiet=True)
        _COMPRESS_REASON = f"{_MODEL_MODULE} has no {_LAYER_CLASS}.{_UPDATE_NAME} (vendor drift)"
        return {"installed": False, "reason": _COMPRESS_REASON}
    try:
        global _ORIG_UPDATE, _ORIG_BUILD
        _ORIG_UPDATE = getattr(layer_cls, _UPDATE_NAME)
        setattr(layer_cls, _UPDATE_NAME, _update_and_compress_wrapper)
        indexer = importlib.import_module(_INDEXER_MODULE)
        builder = getattr(indexer, _INDEXER_BUILDER, None)
        if builder is not None and hasattr(builder, "build"):
            _ORIG_BUILD = getattr(builder, "build")
            setattr(builder, "build", _build_wrapper)
    except Exception as exc:  # noqa: BLE001 - a half install must roll back, not linger
        _uninstall_compress(quiet=True)
        _COMPRESS_REASON = f"bind failed: {type(exc).__name__}: {exc}"
        return {"installed": False, "reason": _COMPRESS_REASON}
    _COMPRESS_INSTALLED = True
    _COMPRESS_REASON = "ok"
    _register_metrics()
    return {"installed": True, "reason": "ok"}


def uninstall() -> None:
    """Restore both vendor symbols (tests and rollback)."""
    _uninstall_chain()
    _uninstall_compress()


# --------------------------------------------------------------------------------------------
# metrics / state
# --------------------------------------------------------------------------------------------
def _register_metrics() -> None:
    try:
        from . import metrics as metrics_module

        metrics_module.register_indexer_bypass(indexer_bypass_metrics)
        metrics_module.register_compress_skip(compress_skip_metrics)
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not break the install
        _warn_once("metrics", f"metrics registration failed: {type(exc).__name__}: {exc}")


def indexer_bypass_metrics() -> Dict[str, Any]:
    """The ``metrics`` block.  Read-only snapshot; never raises."""
    try:
        return {
            "calls": int(_COUNTERS["calls"]),
            "bypassed": int(_COUNTERS["bypassed"]),
            "bypassed_chain": int(_COUNTERS["bypassed_chain"]),
            "bypassed_metadata": int(_COUNTERS["bypassed_metadata"]),
            "filled_rows": int(_COUNTERS["filled_rows"]),
            "skipped_reason": str(_COUNTERS["skipped_reason"]),
            "reason_hist": dict(_COUNTERS["reason_hist"]),
            "metadata_calls": int(_COUNTERS["metadata_calls"]),
            "errors": int(_COUNTERS["errors"]),
            "installed": bool(_INSTALLED),
            "switch": P.ENV_ENABLE,
            "graph_mode": bool(graph_mode()),
        }
    except Exception:  # noqa: BLE001
        return {}


def compress_skip_metrics() -> Dict[str, Any]:
    try:
        return {
            "calls": int(_COMPRESS_COUNTERS["calls"]),
            "skipped": int(_COMPRESS_COUNTERS["skipped"]),
            "skipped_reason": str(_COMPRESS_COUNTERS["skipped_reason"]),
            "reason_hist": dict(_COMPRESS_COUNTERS["reason_hist"]),
            "rows_skipped": int(_COMPRESS_COUNTERS["rows_skipped"]),
            "errors": int(_COMPRESS_COUNTERS["errors"]),
            "installed": bool(_COMPRESS_INSTALLED),
            "switch": P.ENV_COMPRESS_SKIP,
            "graph_mode": bool(graph_mode()),
        }
    except Exception:  # noqa: BLE001
        return {}


def state() -> Dict[str, Any]:
    """One-line self-report state (``selfreport.feature_states`` reads ``state()``).

    Before any install attempt the reason is derived from the environment, so a report line
    never says "not attempted" where it could say "the switch is unset (default off)".
    """
    reason = _REASON
    if reason == "not attempted":
        reason = _off_reason(P.ENV_ENABLE, os.environ.get(P.ENV_ENABLE, ""))
    compress_reason = _COMPRESS_REASON
    if compress_reason == "not attempted":
        compress_reason = _off_reason(P.ENV_COMPRESS_SKIP, os.environ.get(P.ENV_COMPRESS_SKIP, ""))
    return {
        "installed": bool(_INSTALLED),
        "enabled": bool(_ENABLED),
        "reason": reason,
        "compress_installed": bool(_COMPRESS_INSTALLED),
        "compress_enabled": bool(_COMPRESS_ENABLED),
        "compress_reason": compress_reason,
        "graph_mode": bool(graph_mode()),
        "bypassed": int(_COUNTERS["bypassed"]),
        "calls": int(_COUNTERS["calls"]),
        "compress_skipped": int(_COMPRESS_COUNTERS["skipped"]),
        "compress_calls": int(_COMPRESS_COUNTERS["calls"]),
    }


__all__ = [
    "attach_step_metadata",
    "compress_skip_metrics",
    "configure_from_env",
    "graph_mode",
    "in_capture",
    "indexer_bypass_metrics",
    "install",
    "install_compress_skip",
    "max_model_len",
    "reset_for_tests",
    "state",
    "uninstall",
]
