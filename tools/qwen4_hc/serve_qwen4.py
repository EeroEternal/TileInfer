"""Launcher: install the Qwen4 HC dispatch shim, then run `vllm serve` unchanged.

Usage (same args as `vllm serve`):

    python tools/qwen4_hc/serve_qwen4.py serve /home/models/Qwen4-35B-A3B \
      --trust-remote-code --tensor-parallel-size 2 --max-model-len 8192 --port 18201

Set `TILEINFER_QWEN4_HC_MIX=1` to enable the optimized chain (default 0 = pure vendor, the
baseline arm). `hc_fused.py` calls `torch.ops...text_gated_residual` fresh on every request,
so installing here (before requests) is enough; no vllm/vllm-ascend source is edited.
"""

from __future__ import annotations

import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)


def _force_canonical_cann() -> None:
    """Make every process (API server + workers) use one CANN python package.

    The host's login shell sources ``/home/dlb/Ascend/.../set_env.sh`` (see ~/.bashrc), so a
    stray, older ``cann_ops_transformer`` can win in some processes. Mixing it with the
    runtime CANN means the Python wrapper and the compiled torch-extension ``.so`` disagree
    on op signatures (e.g. ``lightning_indexer_metadata``). Pin the runtime CANN
    (``ASCEND_HOME_PATH``) at the front and drop any shadow copy already imported.
    Pair this with a private ``TORCH_EXTENSIONS_DIR`` so the ``.so`` is rebuilt compatibly.
    """
    site = os.path.join(os.environ.get("ASCEND_HOME_PATH", ""), "python", "site-packages")
    if not os.path.isdir(os.path.join(site, "cann_ops_transformer")):
        return
    if site in sys.path:
        sys.path.remove(site)
    sys.path.insert(0, site)
    mod = sys.modules.get("cann_ops_transformer")
    if mod is not None:
        pkg_dir = os.path.dirname(getattr(mod, "__file__", "") or "")
        if not os.path.exists(os.path.join(pkg_dir, "ops", "mhc", "text_gated_residual")):
            for key in [k for k in list(sys.modules) if k == "cann_ops_transformer" or k.startswith("cann_ops_transformer.")]:
                del sys.modules[key]


def _default_private_ext_cache() -> None:
    """Keep torch-extension builds per-CANN, so wrapper and .so never straddle two CANN trees.

    The shared ~/.cache/torch_extensions can hold extensions built against a different CANN
    (e.g. by another user's job); loading those with this CANN's Python wrapper gives
    signature mismatches such as `lightning_indexer_metadata`. Default to a private dir keyed
    by the CANN home (opt out by setting TORCH_EXTENSIONS_DIR yourself).
    """
    if os.environ.get("TORCH_EXTENSIONS_DIR"):
        return
    import hashlib
    import tempfile
    home = os.environ.get("ASCEND_HOME_PATH", "cann")
    tag = hashlib.sha1(home.encode()).hexdigest()[:8]
    path = os.path.join(tempfile.gettempdir(), "tileinfer_qwen4_hc_ext", tag)
    os.makedirs(path, exist_ok=True)
    os.environ["TORCH_EXTENSIONS_DIR"] = path
    print(f"[qwen4-hc] private TORCH_EXTENSIONS_DIR={path}", file=sys.stderr, flush=True)


def _boot() -> None:
    _force_canonical_cann()
    _default_private_ext_cache()
    # NOTE: the Qwen4 HC combine+mix fusion is installed by the repo's own
    # ``tileinfer.bridge.install`` -> ``compat_hooks`` -> ``tileinfer.bridge.qwen4_hc_combine_mix``
    # (env-gated by TILEINFER_QWEN4_HC_COMBINE_MIX).  Do NOT install the old
    # ``tools/qwen4_hc`` research bridge here, or both would patch combine_and_mix.
    # NOTE: do not force a CANN site-packages onto sys.path here. The torch extension
    # cache (/root/.cache/torch_extensions) is shared across jobs on this host and some
    # extensions were built against a different CANN; mixing a forced Python package with
    # those cached .so files breaks unrelated ops (e.g. lightning_indexer).
    if os.environ.get("TILEINFER_QWEN4_HC_DEBUGPATH", "0") == "1":
        print(f"[qwen4-hc][path] pid={os.getpid()} argv0={sys.argv[0]}\n[qwen4-hc][path] sys.path={sys.path}"
              f"\n[qwen4-hc][path] PYTHONPATH={os.environ.get('PYTHONPATH','<unset>')}", file=sys.stderr, flush=True)
        print(f"[qwen4-hc][path] already-imported cann modules={sorted(k for k in sys.modules if k.startswith('cann_ops_transformer'))[:6]}",
              file=sys.stderr, flush=True)
    try:
        import cann_ops_transformer as _c  # noqa: F401

        has_mhc = os.path.exists(
            os.path.join(os.path.dirname(_c.__file__), "ops", "mhc", "text_gated_residual")
        )
        print(f"[qwen4-hc] cann_pkg={_c.__file__} text_gated_residual={has_mhc}",
              file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[qwen4-hc] cann_pkg import failed: {exc!r}", file=sys.stderr, flush=True)
    if os.environ.get("TILEINFER_QWEN4_HC_MIX", "0").strip().lower() in {"1", "true", "yes", "on"}:
        try:
            from tools.qwen4_hc import hc_dispatch

            print(f"[qwen4-hc] install {hc_dispatch.install()}", file=sys.stderr, flush=True)
        except Exception as exc:  # noqa: BLE001 - never block the server
            print(f"[qwen4-hc] install failed, vendor path: {exc!r}", file=sys.stderr, flush=True)
    else:
        print("[qwen4-hc] MIX=0: vendor arm", file=sys.stderr, flush=True)


_boot()


from vllm.entrypoints.cli.main import main  # noqa: E402


def _truthy(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


# Post-vllm-import installs.  They must run *here* (vllm already imported), not in the early
# ``compat_hooks`` bring-up pass: at plugin-load time ``hc_fused`` is not importable yet, so our
# hook returns "not installed".  Module-level code runs in every spawned worker too, so the
# class is patched in the processes that execute the model.  Direct ``install()`` calls bypass
# ``compat_hooks``'s cache (which would replay the early failure).
if _truthy("TILEINFER_QWEN4_HC_FORCE_REPO_MIX"):
    try:
        from tileinfer.bridge.qwen4_hc import install as _install_mix
        print(f"[qwen4-hc] repo HC.mix: {_install_mix()}", file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[qwen4-hc] repo HC.mix install failed: {exc!r}", file=sys.stderr, flush=True)
if _truthy("TILEINFER_QWEN4_HC_COMBINE", "1"):
    try:
        from tileinfer.bridge.qwen4_hc_combine import install as _install_combine
        print(f"[qwen4-hc] repo HC.combine: {_install_combine()}", file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[qwen4-hc] repo HC.combine install failed: {exc!r}", file=sys.stderr, flush=True)
if _truthy("TILEINFER_QWEN4_HC_COMBINE_MIX"):
    try:
        from tileinfer.bridge.qwen4_hc_combine_mix import install as _install_fused
        print(f"[qwen4-hc] fused combine+mix: {_install_fused()}", file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[qwen4-hc] fused combine+mix install failed: {exc!r}", file=sys.stderr, flush=True)

try:
    from tileinfer.bridge import qwen4_mtp_compat as _mtp_compat
    print(f"[qwen4-hc] MTP compat: {_mtp_compat.install()}", file=sys.stderr, flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[qwen4-hc] MTP compat install failed: {exc!r}", file=sys.stderr, flush=True)

try:
    from tileinfer.bridge import qwen4_indexer_capture as _idx_capture
    print(f"[qwen4-hc] indexer capture: {_idx_capture.install()}", file=sys.stderr, flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[qwen4-hc] indexer capture install failed: {exc!r}", file=sys.stderr, flush=True)

# vLLM spawns EngineCore/workers and re-imports this main module in each child
# (``__name__ == "__mp_main__"``). `_boot()` must run there too so the shim is installed in
# the processes that actually execute the model; only the CLI entry must be guarded, or the
# child re-runs the whole server during bootstrap.
def _inject_prefill_graph() -> None:
    """Opt-in prefill capture: FULL_AND_PIECEWISE unless the caller set a mode.

    A/B on 2026-12-11: 4K TTFT 210.88 -> 209.72 ms (paired median -0.52 ms,
    4/8), output identical; marginal, so it stays off by default.
    """
    if not _truthy("TILEINFER_QWEN4_PREFILL_GRAPH"):
        return
    if "--compilation-config" in sys.argv or "--compilation_config" in sys.argv:
        return
    sys.argv.extend(["--compilation-config", '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'])
    print("[qwen4-hc] prefill graph: FULL_AND_PIECEWISE injected", file=sys.stderr, flush=True)


if __name__ == "__main__":
    _inject_prefill_graph()
    raise SystemExit(main())
