"""Debug-only capture of one real Qwen4 indexer input for quantization recall."""

from __future__ import annotations

import os
from typing import Any, Dict

_ENV = "TILEINFER_INDEXER_CAPTURE"
_PATH = "TILEINFER_INDEXER_CAPTURE_PATH"
_GROUPS_ENV = "TILEINFER_INDEXER_CAPTURE_GROUPS"
_STATE: Dict[str, Any] = {
    "installed": False, "captured": 0, "path": "",
    "groups": 0, "groups_path": "",
}
_ORIG = {}


def _truthy(name):
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def install():
    global _ORIG, _STATE
    if not _truthy(_ENV):
        _STATE.update(installed=False, reason=f"{_ENV} off")
        return dict(_STATE)
    try:
        import vllm_ascend.models.qwen4_exp.lightning_indexer as li
        import vllm_ascend.models.qwen4_exp.qsa as qsa

        _ORIG["li"] = li.qsa_select_paged_tokens_lightning_v2
        _ORIG["qsa"] = qsa.qsa_select_paged_tokens_lightning_v2
        path = os.environ.get(_PATH, "/tmp/qwen4_indexer_capture")

        def wrapper(query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out=None):
            if _STATE["captured"] == 0:
                try:
                    if query.shape[0] <= 512:
                        return _ORIG["li"](query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out)
                    payload = {
                        "query": query.detach().to("cpu"),
                        "cache": compressed_key_cache.detach().to("cpu"),
                        "block_table": attn_metadata.block_table.detach().to("cpu"),
                        "seq_lens": attn_metadata.seq_lens.detach().to("cpu"),
                        "token_to_req": attn_metadata.token_to_req.detach().to("cpu"),
                        "logical_positions": attn_metadata.logical_positions.detach().to("cpu"),
                        "rows": query.shape[0],
                        "token_topk": int(token_topk),
                        "compress_ratio": int(compress_ratio),
                    }
                    target = f"{path}.{os.getpid()}.pt"
                    import torch
                    torch.save(payload, target)
                    _STATE["captured"] = 1
                    _STATE["path"] = target
                    print(f"[tileinfer] captured indexer input -> {target}", flush=True)
                except Exception as exc:
                    print(f"[tileinfer] indexer capture failed: {exc!r}", flush=True)
            return _ORIG["li"](query, compressed_key_cache, attn_metadata, token_topk, compress_ratio, out)

        li.qsa_select_paged_tokens_lightning_v2 = wrapper
        qsa.qsa_select_paged_tokens_lightning_v2 = wrapper

        if _truthy(_GROUPS_ENV):
            import torch
            import vllm_ascend.ops.triton.qwen4_exp.qsa as pack_mod

            _ORIG["pack"] = pack_mod.pack_qsa_group_indices_npu

            def pack_wrapper(block_indices, query_positions, sequence_lengths, token_to_req,
                             compress_ratio, token_topk, out=None):
                packed = _ORIG["pack"](
                    block_indices, query_positions, sequence_lengths, token_to_req,
                    compress_ratio, token_topk, out,
                )
                if _STATE["groups"] == 0 and block_indices.shape[0] > 512:
                    try:
                        target = f"{path}.groups.{os.getpid()}.pt"
                        torch.save({
                            "groups": block_indices.detach().to("cpu"),
                            "query_positions": query_positions.detach().to("cpu"),
                            "sequence_lengths": sequence_lengths.detach().to("cpu"),
                            "token_to_req": token_to_req.detach().to("cpu"),
                            "packed": packed.detach().to("cpu"),
                            "rows": block_indices.shape[0],
                            "token_topk": int(token_topk),
                            "compress_ratio": int(compress_ratio),
                        }, target)
                        _STATE["groups"] = 1
                        _STATE["groups_path"] = target
                        print(f"[tileinfer] captured raw indexer groups -> {target}", flush=True)
                    except Exception as exc:
                        print(f"[tileinfer] indexer group capture failed: {exc!r}", flush=True)
                return packed

            pack_mod.pack_qsa_group_indices_npu = pack_wrapper
            li.pack_qsa_group_indices_npu = pack_wrapper

        _STATE.update(installed=True, reason="ok")
        print("[tileinfer] indexer capture installed", flush=True)
        return dict(_STATE)
    except Exception as exc:
        _STATE.update(installed=False, reason=f"{type(exc).__name__}: {exc}")
        return dict(_STATE)


def state(): return dict(_STATE)


__all__ = ["install", "state"]
