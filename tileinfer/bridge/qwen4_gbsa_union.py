"""Install the prefill Union raw-group path (pack + QsaUnionInputs fusion).

Evidence
--------
* Vendor path: ``LightningIndexerV2 -> pack_qsa_group_indices_npu -> qsa_union_inputs``.
* ``QsaUnionInputs`` reads only the first ``block_topk`` columns of
  ``compact_indices`` and derives the residual tail from ``visible_lengths``;
  the three trailing columns produced by pack are decode/MTP-only.
* On the 950PR, a 3840-row prefill produced 1,441,280 complete group slots and
  the raw indexer output already had ``-1`` in every column beyond the row's
  complete count.  Union filters negative IDs, so raw groups are bitwise
  equivalent to pack for prefill-only steps.

The patch is deliberately narrow:

* only used when the request plan is **prefill-only** (mixed steps keep pack for
  their decode spans);
* only when the indexer is not in MTP ``skip_topk`` reuse;
* the pack call is replaced by a copy of the same group columns into the same
  buffer, so ``compact_indices`` keeps its ``[rows, block_topk + ratio - 1]``
  shape and the Union op contract is untouched;
* every failure falls back to the vendor pack call.

Gate: ``TILEINFER_QWEN4_GBSA_UNION_FUSE`` (default on; ``0`` disables).
The isolated interleaved E2E was in the noise, but the G2+store+union stacked
E2E is positive (median -5.36 ms TTFT), so the feature ships on.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import torch

from ..providers.capability import gbsa_union

_ENV = "TILEINFER_QWEN4_GBSA_UNION_FUSE"
_RUNTIME_ENV = "TILEINFER_QWEN4_GBSA_UNION_FUSE_FILE"

_STATE: Dict[str, Any] = {
    "installed": False,
    "reason": "not attempted",
    "enabled": False,
    "skip": False,
    "planned_steps": 0,
    "raw_calls": 0,
    "rows": 0,
    "packed_calls": 0,
    "fallback_error": 0,
    "last_error": None,
    "gate_logs": 0,
    "narrow_calls": 0,
    "narrow_rows": 0,
    "narrow_reason": "",
}

_ORIG: Dict[str, Any] = {}
_PATCHED = False


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _runtime_override():
    """Optional per-step switch for A/B runs: read ``0``/``1`` from a file.

    The file is read on the host once per metadata build, never in a kernel.
    A missing file or unset variable leaves the plan-based decision unchanged.
    """
    path = os.environ.get(_RUNTIME_ENV, "").strip()
    if not path:
        return None
    try:
        with open(path) as fh:
            return _truthy(fh.read())
    except OSError:
        return None


def configure_from_env() -> Dict[str, Any]:
    enabled = _truthy(os.environ.get(_ENV, "1"))
    _STATE["enabled"] = enabled
    return {"enabled": enabled}


def _raw_pack(block_indices, query_positions, sequence_lengths, token_to_req,
              compress_ratio, token_topk, out=None):
    """The vendor pack's slot, with a prefill-only raw-group fast path."""
    if _STATE["skip"] and out is not None:
        try:
            if int(compress_ratio) <= 0:
                raise ValueError("non-positive compress ratio")
            block_topk = int(token_topk) // int(compress_ratio)
            copied_rows, _ = gbsa_union.copy_raw_groups(
                block_indices, out, block_topk,
            )
            if _STATE["raw_calls"] == 0:
                print(
                    "[tileinfer] GBSA union raw-group path active: "
                    f"rows={copied_rows} block_topk={block_topk}",
                    flush=True,
                )
            _STATE["raw_calls"] += 1
            _STATE["rows"] += copied_rows
            return out
        except Exception as exc:  # noqa: BLE001 - vendor fallback must win
            _STATE["fallback_error"] += 1
            _STATE["packed_calls"] += 1
            _STATE["last_error"] = f"{type(exc).__name__}: {exc}"
    else:
        _STATE["packed_calls"] += 1
    return _ORIG["pack"](
        block_indices, query_positions, sequence_lengths, token_to_req,
        compress_ratio, token_topk, out,
    )


def _indexer_forward(self, *args, **kwargs):
    """Arm the fast path for exactly one selection call."""
    skip = False
    try:
        pair = self._metadata()
        if pair is not None:
            compressed = pair[1]
            skip = bool(getattr(compressed, "qsa_skip_pack", False)) and not bool(
                getattr(self, "skip_topk", False)
            )
    except Exception:  # noqa: BLE001 - metadata is the vendor's own check
        skip = False
    _STATE["skip"] = skip
    try:
        return _ORIG["forward"](self, *args, **kwargs)
    finally:
        _STATE["skip"] = False


def _prepare_step_metadata(self, attn_metadata, layer_names, rows, prepared_metadata_ids):
    result = _ORIG["prepare"](self, attn_metadata, layer_names, rows, prepared_metadata_ids)
    skip = False
    try:
        if layer_names:
            main = attn_metadata.get(layer_names[0])
            plan = getattr(main, "qsa_request_plan", None)
            layer = self.vllm_config.compilation_config.static_forward_context.get(layer_names[0])
            indexer = getattr(layer, "indexer", None)
            skip = bool(
                plan is not None
                and gbsa_union.is_prefill_only_plan(plan)
                and indexer is not None
                and not bool(getattr(indexer, "skip_topk", False))
            )
            runtime = _runtime_override()
            if runtime is not None:
                # A/B only: ``0`` forces the vendor pack, ``1`` allows the
                # plan-gated copy.  A mixed step still keeps the vendor pack.
                skip = skip and runtime
            if skip:
                _STATE["planned_steps"] += 1
            if _STATE["gate_logs"] < 3:
                _STATE["gate_logs"] += 1
                print(
                    "[tileinfer] gbsa_union gate: "
                    f"plan={'yes' if plan is not None else 'no'} "
                    f"union={len(getattr(plan, 'union_batches', ()))} "
                    f"decode={len(getattr(plan, 'decode_spans', ()))} "
                    f"skip_topk={getattr(indexer, 'skip_topk', None)} skip={skip}",
                    flush=True,
                )
            if main is not None:
                main.qsa_skip_pack = skip
            if indexer is not None:
                compressed = attn_metadata.get(indexer.compressed_key_cache.prefix)
                if compressed is not None:
                    compressed.qsa_skip_pack = skip
                # ``_run_qsa`` reads the raw side metadata; the pack gate reads the
                # compressed side.  Mark both so the narrow buffer follows the same
                # decision as the raw-group skip.
                raw = attn_metadata.get(indexer.raw_key_cache.prefix)
                if raw is not None:
                    raw.qsa_skip_pack = skip
    except Exception as exc:  # noqa: BLE001 - metadata shape is vendor-owned
        _STATE["last_error"] = f"{type(exc).__name__}: {exc}"
        skip = False
    return result



# --------------------------------------------------------------------------- #
# Contiguous prefill-only selection buffer: drop the Union `.contiguous()` copy
# --------------------------------------------------------------------------- #
def _narrow_buffer(layer: Any, rows: int) -> torch.Tensor:
    """Persistent [rows, 515] int32 buffer for the prefill-only union path."""
    width = int(layer.indexer.token_topk // layer.indexer.compress_ratio
                + layer.indexer.compress_ratio - 1)
    buf = getattr(layer, "_tileinfer_union_buffer", None)
    device = layer.topk_indices_buffer.device
    if buf is None or buf.shape[0] < rows or buf.shape[1] != width:
        buf = torch.empty((rows, width), dtype=torch.int32, device=device)
        layer._tileinfer_union_buffer = buf
    return buf


def _union_topk_view(layer: Any, rows: int) -> torch.Tensor:
    """Return the producer buffer: contiguous narrow in prefill-union, else full."""
    try:
        if getattr(layer, "_tileinfer_union_narrow", False):
            view = _narrow_buffer(layer, rows)[:rows]
            if _STATE["narrow_calls"] == 0:
                print(
                    f"[tileinfer] gbsa_union narrow buffer active: rows={rows} "
                    f"width={view.shape[1]}",
                    flush=True,
                )
            _STATE["narrow_calls"] += 1
            _STATE["narrow_rows"] += rows
            return view
    except Exception as exc:  # noqa: BLE001 - fall back to the vendor full buffer
        _STATE["narrow_reason"] = f"{type(exc).__name__}: {exc}"
        layer._tileinfer_union_narrow = False
    return layer.topk_indices_buffer[:rows]


def _union_selected_width(layer: Any, rows: int) -> int:
    try:
        if getattr(layer, "_tileinfer_union_narrow", False):
            return _narrow_buffer(layer, rows).shape[1]
    except Exception:  # noqa: BLE001
        layer._tileinfer_union_narrow = False
    return int(layer.indexer.output_width)


def _narrow_source_run(src: str) -> str:
    if "_tileinfer_union_narrow" in src:
        return src
    anchor = "    selected = self.indexer(\n"
    if anchor not in src:
        raise RuntimeError("union narrow: selected = self.indexer anchor missing")
    src = src.replace(
        anchor,
        "    self._tileinfer_union_narrow = bool(getattr(side_metadata, 'qsa_skip_pack', False))\n"
        + anchor,
        1,
    )
    old_buf = "        self.topk_indices_buffer[:num_tokens],"
    if old_buf not in src:
        raise RuntimeError("union narrow: topk buffer anchor missing")
    src = src.replace(old_buf, "        _union_topk_view(self, num_tokens),", 1)
    old_check = "    if selected.shape != (num_tokens, self.indexer.output_width):"
    if old_check not in src:
        raise RuntimeError("union narrow: shape check anchor missing")
    src = src.replace(
        old_check,
        "    if selected.shape != (num_tokens, _union_selected_width(self, num_tokens)):",
        1,
    )
    return src


def _narrow_source_dispatch(src: str) -> str:
    old = "    selected_indices = layer.topk_indices_buffer[:num_tokens]"
    if old not in src:
        raise RuntimeError("union narrow: dispatch buffer anchor missing")
    return src.replace(old, "    selected_indices = _union_topk_view(layer, num_tokens)", 1)


def _install_narrow(qsa: Any) -> list[str]:
    import inspect
    import textwrap

    done = []
    targets = (
        ("AscendQwen4ExpQSAAttention", "_run_qsa", _narrow_source_run),
        ("AscendQSAImpl", "_dispatch_qsa", _narrow_source_dispatch),
    )
    for cls_name, name, transform in targets:
        cls = getattr(qsa, cls_name, None)
        if cls is None:
            continue
        original = cls.__dict__.get(name)
        if original is None or getattr(original, "__tileinfer_union_narrow__", False):
            continue
        src = transform(textwrap.dedent(inspect.getsource(original)))
        namespace = dict(qsa.__dict__)
        namespace["_union_topk_view"] = _union_topk_view
        namespace["_union_selected_width"] = _union_selected_width
        exec(compile(src, f"<tileinfer:union-narrow:{cls_name}.{name}>", "exec"), namespace)  # noqa: S102
        patched = namespace[name]
        patched.__tileinfer_union_narrow__ = True
        patched.__wrapped__ = original
        _ORIG[name] = original
        setattr(cls, name, patched)
        done.append(f"{cls_name}.{name}")
    return done


def install() -> Dict[str, Any]:
    """Patch the vendor selection + metadata builder once.  Never raises."""
    global _PATCHED
    if _PATCHED:
        return dict(_STATE)
    configure_from_env()
    if not _STATE["enabled"]:
        _STATE.update(installed=False, reason=f"disabled by {_ENV}")
        return dict(_STATE)
    try:
        import vllm_ascend.models.qwen4_exp.lightning_indexer as li
        import vllm_ascend.models.qwen4_exp.qsa as qsa
        import vllm_ascend.ops.triton.qwen4_exp.qsa as pack_mod

        # Resolve every symbol before touching a class, so a vendor rename
        # cannot leave half the patch installed.
        pack_orig = pack_mod.pack_qsa_group_indices_npu
        forward_orig = qsa.AscendQSAIndexer.forward
        prepare_orig = qsa.AscendQSAMetadataBuilder.prepare_step_metadata

        _ORIG["pack"] = pack_orig
        _ORIG["forward"] = forward_orig
        _ORIG["prepare"] = prepare_orig
        pack_mod.pack_qsa_group_indices_npu = _raw_pack
        li.pack_qsa_group_indices_npu = _raw_pack
        # ``qsa.py`` imports the launcher by value, and its internals resolve
        # pack through lightning_indexer's globals; patching both namespaces is
        # still the cheapest way to stay correct across vendor refactors.
        qsa.pack_qsa_group_indices_npu = _raw_pack
        qsa.AscendQSAIndexer.forward = _indexer_forward
        qsa.AscendQSAMetadataBuilder.prepare_step_metadata = _prepare_step_metadata
        try:
            narrow_methods = _install_narrow(qsa)
            narrow_reason = "ok" if narrow_methods else "no matching methods"
        except Exception as exc:  # noqa: BLE001 - union itself still works
            narrow_methods = []
            narrow_reason = f"{type(exc).__name__}: {exc}"

        _PATCHED = True
        _STATE.update(installed=True, reason="ok", narrow_methods=narrow_methods,
                      narrow_reason=narrow_reason)
        print(f"[tileinfer] gbsa_union install: {_STATE}", flush=True)
        return dict(_STATE)
    except Exception as exc:  # noqa: BLE001 - a missing symbol leaves vendor running
        _STATE.update(installed=False, reason=f"{type(exc).__name__}: {exc}")
        return dict(_STATE)


def state() -> Dict[str, Any]:
    return dict(_STATE)


__all__ = ["install", "state", "configure_from_env"]
