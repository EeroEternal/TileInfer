"""Qwen4 MTP draft compatibility for checkpoints that predate the Qwen4Moe -> Qwen4Exp rename.

Why this module exists
----------------------
``/home/models/Qwen4-35B-A3B`` ships an MTP head (``mtp.*``: 31 tensors / 1.599 GiB,
``text_config.mtp_num_hidden_layers = 1``) but declares the *pre-rename* model types
(``model_type = qwen4_moe``, ``text_config.model_type = qwen4_moe_text``).  vLLM's MTP draft
selection only recognises the new spelling::

    # vllm/config/speculative.py:1032 (SpeculativeConfig.hf_config_override)
    if hf_config.model_type in {"qwen4_exp", "qwen4_exp_text"}:
        hf_config.model_type = "qwen4_exp_mtp"
    if hf_config.model_type == "qwen4_exp_mtp":
        ...
        hf_config.update({"n_predict": n_predict, "architectures": ["Qwen4ExpMTP"]})

so the draft config keeps the *target* architecture and ``load_eagle_model`` rebuilds a second
full 40-layer Qwen4 in the same process.  vllm-ascend then refuses the duplicate GDN layer
name (``language_model.model.layers.0.linear_attn``) and the server dies 63 s in.

Why the obvious fix does not work
---------------------------------
The draft ``ModelConfig`` is built from a **fresh parse** of the same checkpoint with
``hf_overrides = compose_draft_hf_overrides(target.hf_overrides, ...)``; it does not share the
target's ``hf_config`` object.  Rewriting ``EngineArgs``/``model_config.hf_config.model_type``
earlier in the process therefore never reaches the draft (that path only changes the target,
and it is not where the MTP branch reads from).  The callable that vLLM hands to the draft
``ModelConfig`` -- ``SpeculativeConfig.hf_config_override`` -- is the seam upstream and
vllm-ascend both extend for exactly this rewrite, and the config it receives is the draft
checkpoint's own copy.

What this hook does
-------------------
Wraps ``SpeculativeConfig.__post_init__`` (to record the *requested* speculative method) and
``SpeculativeConfig.hf_config_override`` (to apply the rewrite upstream would have applied for
a ``qwen4_exp`` checkpoint), then leaves every other draft untouched:

* **strictly conditioned**: only when the requested method is MTP *and* the draft checkpoint
  declares ``qwen4_moe`` / ``qwen4_moe_text`` and actually carries ``mtp_num_hidden_layers``;
* **fail-closed**: the update set is computed before anything is mutated, and a failure
  restores the previous attributes and returns the config unchanged -- the process then behaves
  exactly like the vendor path (MTP still fails to initialise), so this hook can only remove
  that failure, never introduce a new one;
* **rollback**: ``TILEINFER_DISABLE_QWEN4_MTP_COMPAT=1`` restores the vendor path.

What it does *not* do: decide whether speculative decoding runs.  Since the capability became
a declared one (``spec.mtp``, optional, plan-driven), ``bridge.autostart`` injects
:data:`PLAN_SPECULATIVE_CONFIG` into ``EngineArgs`` only when the plan selects it; this module
then makes that configuration work.  It is installed unconditionally and stays a no-op for
every start that never builds a draft, which is also what keeps the legacy
``EXTRA_VLLM_ARGS="--speculative-config ..."`` escape hatch working unchanged.

Getting from "draft config is right" to "server serves" needed two more shims, both kept here
because they are the same incompatibility seen from the next layers down; neither is active
unless something actually builds a draft:

* :func:`install_model_creation_hook` wraps ``BaseModelLoader.initialize_model`` so that
  :func:`patch_mtp_padded_shards` can run the vendor's own
  ``finalize_qwen4_padded_shards`` after ``AscendQwen4ExpMTP.load_weights`` (vllm-ascend 0.34
  forgets the checkpoint-less hyper-connection padding shard for the MTP draft only).
* The config gate in :mod:`tileinfer.bridge.seams` lets the draft's ``VllmConfig`` through
  (``autostart.is_speculative_draft_config``): the plan describes the served checkpoint, and a
  draft architecture is *supposed* to differ from it.

No site-packages file is modified: the wrappers are installed in-process and are importable by
reference, because the composed override callable rides on the draft ``ModelConfig`` into
spawned engine-core processes.
"""

from __future__ import annotations

import contextvars
import logging
import os
import sys
import threading
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger("tileinfer.bridge")

DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_MTP_COMPAT"
#: Values of ``DISABLE_ENV`` that turn the hook off.  Absent / anything else keeps it on: the
#: behaviour is strictly conditioned, so the default must not need an opt-in to stay useful.
_OFF = frozenset({"1", "true", "yes", "on", "y"})

#: Top-level model types of the pre-rename Qwen4 MoE family.  ``qwen4_moe_text`` is included
#: for a checkpoint that promotes its ``text_config`` (the same rewrite then reads the MTP
#: fields from the promoted config itself).
QWEN4_MOE_MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text"})

#: Literals copied from the upstream branch.  Kept here instead of imported so this module
#: stays importable without vLLM (unit tests, the planning CLI, undeclared models).
QWEN4_EXP_MTP_MODEL_TYPE = "qwen4_exp_mtp"
QWEN4_EXP_MTP_ARCH = "Qwen4ExpMTP"

#: The ``speculative_config`` a plan selection injects into ``EngineArgs``.  Exactly the arm
#: the device evidence was measured on (``docs/notes/mtp-trial.md`` §9): n=1 on TP=2 gave
#: TPOT 10.29 -> 6.72 ms (-34.7%) and 94-100% acceptance at +536 MB HBM.  n=2 is deliberately
#: *not* the default: it was only 7.7% faster than n=1, cost +1812 MB and dropped acceptance to
#: 89%, so it trades the whole memory budget for a number inside the noise of the A/B.
#: Kept here, next to the shim that makes ``method="mtp"`` resolve to the draft head, rather
#: than in ``autostart``: the payload and the rewrite describe the same checkpoint fact.
PLAN_SPECULATIVE_CONFIG = {"method": "mtp", "num_speculative_tokens": 1}

#: Requested speculative method of the draft config currently being built.  Set by the
#: ``__post_init__`` wrapper, read by ``hf_config_override``; a ``ContextVar`` so that a
#: concurrent config build in another thread/task cannot leak its method into this one.
_METHOD: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "tileinfer_speculative_method", default=None
)

_LOCK = threading.Lock()
_INSTALLED = False
_CREATION_HOOK = None
_ORIGINAL_OVERRIDE = None
_ORIGINAL_POST_INIT = None
#: The ``SpeculativeConfig`` class ``install`` wrapped.  ``reset`` restores *this* object instead
#: of re-importing ``vllm.config.speculative``: a test that swaps ``sys.modules`` (all the fake
#: vendor modules do) would otherwise restore the real class's method onto the fake class, or
#: vice versa, and the failure looks like a rewrite bug three tests later.
_WRAPPED_CLASS: Any = None
_STATUS: Dict[str, Any] = {
    "installed": False,
    "reason": "not installed",
    "injections": 0,
    "last": None,
    "padding_fix": False,
    "creation_hook": False,
}

#: vllm-ascend's MTP draft class.  Matched by name so this module stays importable without the
#: vendor package (unit tests, planning CLI) and costs nothing in processes that never build one.
MTP_DRAFT_CLASS = "AscendQwen4ExpMTP"


def enabled() -> bool:
    """Whether the hook is allowed to act (``DISABLE_ENV`` rollback)."""
    raw = os.environ.get(DISABLE_ENV, "")
    return str(raw).strip().lower() not in _OFF


def _mtp_method_names() -> frozenset:
    """Method names that mean MTP, including the deprecated aliases vLLM still accepts."""
    names = {"mtp"}
    try:
        from typing import get_args

        from vllm.config.speculative import MTPModelTypes

        names |= {str(name).lower() for name in get_args(MTPModelTypes)}
    except Exception:  # noqa: BLE001 - vLLM absent (unit tests) or an older API
        pass
    return frozenset(names)


def _text_config(hf_config: Any) -> Any:
    """The config that carries the text/MTP fields (``text_config`` when nested)."""
    nested = getattr(hf_config, "text_config", None)
    return nested if nested is not None else hf_config


def mtp_compat_updates(hf_config: Any) -> Optional[Dict[str, Any]]:
    """The attribute updates upstream would apply, or ``None`` when this is not that config.

    Pure: reads the config, mutates nothing.  ``None`` is the answer for every checkpoint the
    hook must not touch, including a config already rewritten to ``qwen4_exp_mtp``.
    """
    model_type = str(getattr(hf_config, "model_type", "") or "")
    if model_type not in QWEN4_MOE_MODEL_TYPES:
        return None
    text = _text_config(hf_config)
    n_predict = getattr(text, "mtp_num_hidden_layers", None)
    if n_predict is None:
        n_predict = getattr(text, "num_nextn_predict_layers", None)
    try:
        n_predict = int(n_predict)
    except (TypeError, ValueError):
        return None
    if n_predict < 1:
        return None
    # Upstream dereferences ``text_config.hc_count`` unconditionally; a checkpoint without it
    # would raise inside the rewrite, so it is part of the eligibility test, not a fallback.
    hc_count = getattr(text, "hc_count", None)
    if hc_count is None:
        return None
    share = getattr(hf_config, "index_share_for_mtp_iteration", None)
    if share is None:
        share = getattr(text, "index_share_for_mtp_iteration", False)
    return {
        "model_type": QWEN4_EXP_MTP_MODEL_TYPE,
        "hc_mult": int(hc_count),
        "n_predict": n_predict,
        "architectures": [QWEN4_EXP_MTP_ARCH],
        "index_share_for_mtp_iteration": bool(share),
    }


def apply_mtp_compat(hf_config: Any, *, method: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Rewrite ``hf_config`` in place when it is an MTP draft of a pre-rename Qwen4 checkpoint.

    Returns the applied updates (for logs/tests), or ``None`` when nothing was done.  Every
    precondition is checked before the first mutation and a failed mutation is rolled back, so
    the caller can rely on "either fully applied or untouched".
    """
    if not enabled():
        return None
    requested = method if method is not None else _METHOD.get()
    requested = str(requested or "").strip().lower()
    if requested not in _mtp_method_names():
        return None
    updates = mtp_compat_updates(hf_config)
    if not updates:
        return None

    previous = {key: getattr(hf_config, key, None) for key in updates}
    existed = {key: hasattr(hf_config, key) for key in updates}
    try:
        for key, value in updates.items():
            setattr(hf_config, key, value)
    except Exception as exc:  # noqa: BLE001 - fail closed: restore and leave the vendor path
        for key, value in previous.items():
            try:
                if existed[key]:
                    setattr(hf_config, key, value)
                else:
                    delattr(hf_config, key)
            except Exception:  # noqa: BLE001 - restoring must never replace the real error
                pass
        logger.warning(
            "TileInfer: Qwen4 MTP model_type compatibility could not be applied (%s: %s); "
            "the draft config is unchanged and MTP will follow the vendor path",
            type(exc).__name__,
            exc,
        )
        _STATUS["reason"] = f"injection failed: {type(exc).__name__}: {exc}"
        return None

    _STATUS["injections"] = int(_STATUS.get("injections") or 0) + 1
    _STATUS["last"] = {
        "from_model_type": str(previous.get("model_type")),
        "to_model_type": QWEN4_EXP_MTP_MODEL_TYPE,
        "n_predict": updates["n_predict"],
        "hc_mult": updates["hc_mult"],
    }
    message = (
        "TileInfer: injected MTP model_type compatibility "
        f"{previous.get('model_type')!r} -> {QWEN4_EXP_MTP_MODEL_TYPE!r} for the draft config "
        f"(architectures={updates['architectures']}, n_predict={updates['n_predict']}, "
        f"hc_mult={updates['hc_mult']}); same checkpoint, alias only"
    )
    logger.info(message)
    # Same reason as ``install.py``: this runs before vLLM installs its log handlers on the
    # API-server path, so the logger record can be dropped; the stderr line is the contract.
    print(f"[tileinfer] {message}", file=sys.stderr, flush=True)
    return updates


def hf_config_override(hf_config: Any, transformers_mtp_overrides: Any = None) -> Any:
    """Module-level replacement for ``SpeculativeConfig.hf_config_override``.

    It must stay module-level (picklable by reference): the draft ``ModelConfig`` keeps the
    composed override callable and that callable is pickled into engine-core workers.  It also
    must never raise -- the vendor's own branches run first, and a failure here would turn a
    start that works today into a traceback.
    """
    original = _ORIGINAL_OVERRIDE
    if original is not None:
        if transformers_mtp_overrides is None:
            result = original(hf_config)
        else:
            result = original(hf_config, transformers_mtp_overrides)
        if result is not None:
            hf_config = result
    if transformers_mtp_overrides is not None:
        # The Transformers modeling backend builds the MTP draft from the target's config and
        # its overrides; upstream skips every checkpoint rewrite in that mode, so do we.
        return hf_config
    try:
        apply_mtp_compat(hf_config)
    except Exception as exc:  # noqa: BLE001 - never break a start from a config shim
        logger.warning(
            "TileInfer: Qwen4 MTP model_type compatibility skipped (%s: %s)",
            type(exc).__name__,
            exc,
        )
    return hf_config


def _vendor_finalize_padded_shards() -> Any:
    """vllm-ascend's own finaliser for the checkpoint-less HC padding shard."""
    from vllm_ascend.models.qwen4_exp.model import finalize_qwen4_padded_shards

    return finalize_qwen4_padded_shards


def patch_mtp_padded_shards(model: Any, *, finalize: Any = None) -> bool:
    """Make the Ascend Qwen4 MTP draft finalise its checkpoint-less HC padding shard.

    Second half of the same incompatibility, found on the machine: with the draft config now
    built as ``Qwen4ExpMTP``, vllm-ascend 0.34 fails weight loading with::

        ValueError: Following weights were not initialized from checkpoint:
          {'model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject.weight.2',
           'model.layers.0.mlp_hyper_connection.input_mix_weight_down_block_inject.weight.2'}

    ``GatedResidual`` pads its merged down-projection to 16 rows with a shard that no checkpoint
    carries (``pad_size = (-(hc_lowrank + hc_count)) % 16``), and ``AscendQwen4ExpForCausalLM``
    marks that shard loaded in ``finalize_qwen4_padded_shards`` -- but the MTP wrapper
    (``AscendQwen4ExpMTP``) inherits ``load_weights`` from upstream and never calls it, so the
    loader's "every parameter was initialised" check fires.  The fix mirrors the target wrapper:
    run the vendor's own finaliser after the draft's weights load.

    The class is patched once, when vLLM constructs it (see
    :func:`install_model_creation_hook`), so no process pays for importing the Qwen4 model
    modules unless it actually builds an MTP draft.
    """
    cls = type(model)
    if cls.__name__ != MTP_DRAFT_CLASS:
        return False
    if getattr(cls, "_tileinfer_padded_shards", False):
        return True
    original_load_weights = cls.load_weights

    def load_weights(self: Any, weights: Any) -> Any:
        loaded = original_load_weights(self, weights)
        finalize_fn = finalize or _vendor_finalize_padded_shards()
        finalize_fn(self)
        return loaded

    load_weights._tileinfer_padded_shards = True  # type: ignore[attr-defined]
    cls.load_weights = load_weights  # type: ignore[method-assign]
    cls._tileinfer_padded_shards = True
    _STATUS["padding_fix"] = True
    message = (
        f"TileInfer: patched {cls.__name__}.load_weights to finalise the checkpoint-less "
        "hyper-connection padding shard (vllm-ascend leaves it unmarked for the MTP draft)"
    )
    logger.info(message)
    print(f"[tileinfer] {message}", file=sys.stderr, flush=True)
    return True


def install_model_creation_hook() -> Dict[str, Any]:
    """Wrap vLLM's model constructor so :func:`patch_mtp_padded_shards` sees the draft class.

    ``BaseModelLoader.create_model`` calls ``initialize_model`` *before* ``load_weights``, which
    is the only point where the draft exists and the loader's missing-parameter check has not run
    yet.  The wrapper costs one name comparison per model construction.
    """
    global _CREATION_HOOK
    try:
        from vllm.model_executor.model_loader import base_loader
    except Exception as exc:  # noqa: BLE001 - not under vLLM
        return {"installed": False, "reason": f"model loader unavailable: {type(exc).__name__}: {exc}"}
    with _LOCK:
        if _CREATION_HOOK is not None:
            return {"installed": True, "reason": "already installed"}
        original = base_loader.initialize_model

        def initialize_model(*args: Any, **kwargs: Any) -> Any:
            model = original(*args, **kwargs)
            try:
                patch_mtp_padded_shards(model)
            except Exception as exc:  # noqa: BLE001 - never break model construction
                logger.warning(
                    "TileInfer: MTP padding-shard finaliser not installed (%s: %s)",
                    type(exc).__name__,
                    exc,
                )
            return model

        initialize_model._tileinfer_mtp_padding = True  # type: ignore[attr-defined]
        base_loader.initialize_model = initialize_model
        _CREATION_HOOK = original
        _STATUS["creation_hook"] = True
    return {"installed": True, "reason": "wrapped BaseModelLoader.initialize_model"}


def install() -> Dict[str, Any]:
    """Install the two wrappers once per process.  Never raises; returns a status record."""
    global _INSTALLED, _ORIGINAL_OVERRIDE, _ORIGINAL_POST_INIT, _WRAPPED_CLASS
    if not enabled():
        _STATUS.update(installed=False, reason=f"disabled by {DISABLE_ENV}")
        logger.info(
            "TileInfer: Qwen4 MTP model_type compatibility disabled by %s; vendor path",
            DISABLE_ENV,
        )
        return dict(_STATUS)
    try:
        from vllm.config.speculative import SpeculativeConfig
    except Exception as exc:  # noqa: BLE001 - not under vLLM (e.g. a CPU unit test)
        _STATUS.update(installed=False, reason=f"vllm unavailable: {type(exc).__name__}: {exc}")
        return dict(_STATUS)

    with _LOCK:
        if _INSTALLED:
            return dict(_STATUS)
        _WRAPPED_CLASS = SpeculativeConfig
        if not getattr(SpeculativeConfig.hf_config_override, "_tileinfer_mtp_compat", False):
            if _ORIGINAL_OVERRIDE is None:
                _ORIGINAL_OVERRIDE = SpeculativeConfig.hf_config_override
            hf_config_override._tileinfer_mtp_compat = True  # type: ignore[attr-defined]
            SpeculativeConfig.hf_config_override = staticmethod(hf_config_override)  # type: ignore[method-assign]
        if not getattr(SpeculativeConfig.__post_init__, "_tileinfer_mtp_compat", False):
            if _ORIGINAL_POST_INIT is None:
                _ORIGINAL_POST_INIT = SpeculativeConfig.__post_init__
            original_post_init = _ORIGINAL_POST_INIT

            def _post_init(self: Any) -> Any:
                token = _METHOD.set(str(getattr(self, "method", "") or ""))
                try:
                    return original_post_init(self)
                finally:
                    _METHOD.reset(token)

            _post_init._tileinfer_mtp_compat = True  # type: ignore[attr-defined]
            SpeculativeConfig.__post_init__ = _post_init  # type: ignore[method-assign]
        _INSTALLED = True
        _STATUS.update(installed=True, reason="wrapped SpeculativeConfig.hf_config_override")
    # Directly patch the known draft class too: some vLLM versions import
    # ``initialize_model`` into another module, so the creation hook may not see it.
    try:
        from vllm_ascend.models.qwen4_exp.mtp import AscendQwen4ExpMTP
        from vllm_ascend.models.qwen4_exp.model import finalize_qwen4_padded_shards

        if not getattr(AscendQwen4ExpMTP, "_tileinfer_padded_shards", False):
            original_load = AscendQwen4ExpMTP.load_weights

            def load_weights(self: Any, weights: Any) -> Any:
                loaded = original_load(self, weights)
                finalize_qwen4_padded_shards(self)
                return loaded

            load_weights._tileinfer_padded_shards = True  # type: ignore[attr-defined]
            AscendQwen4ExpMTP.load_weights = load_weights  # type: ignore[method-assign]
            AscendQwen4ExpMTP._tileinfer_padded_shards = True  # type: ignore[attr-defined]
            _STATUS["padding_fix"] = True
            print("[tileinfer] directly patched AscendQwen4ExpMTP.load_weights for HC padding shard",
                  file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("TileInfer: direct MTP padding patch failed: %s", exc)

    # Outside the lock: ``install_model_creation_hook`` is independent and must not deadlock.
    creation = install_model_creation_hook()
    if not creation.get("installed"):
        _STATUS["reason"] = f"{_STATUS['reason']}; padding hook: {creation.get('reason')}"
    logger.info(
        "TileInfer: Qwen4 MTP model_type compatibility installed "
        "(strict: method=mtp and draft model_type in %s; padding hook=%s)",
        sorted(QWEN4_MOE_MODEL_TYPES),
        "on" if creation.get("installed") else "off",
    )
    return dict(_STATUS)


def status() -> Dict[str, Any]:
    """A copy of the install/injection record (for the bridge self-report and tests)."""
    return dict(_STATUS)


def reset() -> None:
    """Test helper: restore whatever was wrapped and forget the status."""
    global _INSTALLED, _CREATION_HOOK, _ORIGINAL_OVERRIDE, _ORIGINAL_POST_INIT, _WRAPPED_CLASS
    with _LOCK:
        if _CREATION_HOOK is not None:
            try:
                from vllm.model_executor.model_loader import base_loader

                base_loader.initialize_model = _CREATION_HOOK
            except Exception:  # noqa: BLE001 - reset is best-effort
                pass
        _CREATION_HOOK = None
        target = _WRAPPED_CLASS
        if target is None and _INSTALLED:
            try:
                from vllm.config.speculative import SpeculativeConfig as target  # noqa: F401
            except Exception:  # noqa: BLE001 - reset is best-effort
                target = None
        if _INSTALLED and target is not None:
            try:
                if _ORIGINAL_POST_INIT is not None and getattr(
                    target.__post_init__, "_tileinfer_mtp_compat", False
                ):
                    target.__post_init__ = _ORIGINAL_POST_INIT  # type: ignore[method-assign]
                if _ORIGINAL_OVERRIDE is not None:
                    target.hf_config_override = staticmethod(_ORIGINAL_OVERRIDE)  # type: ignore[method-assign]
            except Exception:  # noqa: BLE001 - reset is best-effort
                pass
        _INSTALLED = False
        _ORIGINAL_OVERRIDE = None
        _ORIGINAL_POST_INIT = None
        _WRAPPED_CLASS = None
        _STATUS.update(
            installed=False, reason="reset", injections=0, last=None,
            padding_fix=False, creation_hook=False,
        )
    _METHOD.set(None)


__all__ = [
    "DISABLE_ENV",
    "PLAN_SPECULATIVE_CONFIG",
    "QWEN4_MOE_MODEL_TYPES",
    "apply_mtp_compat",
    "enabled",
    "hf_config_override",
    "install",
    "install_model_creation_hook",
    "mtp_compat_updates",
    "patch_mtp_padded_shards",
    "reset",
    "status",
]
