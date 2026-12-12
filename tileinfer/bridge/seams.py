"""The six access-point mechanisms, implemented as *seams* over the vendor platform.

Rules this module follows, from ``docs/integration.md``:

* **No source edits.**  Everything here is an entry-point call, a table write or a method
  wrapper applied at process start.
* **No platform slot.**  The platform plugin stays vllm-ascend's; we only wrap its decision
  methods after it has been chosen.
* **Idempotent.**  Each seam marks the patched object, so the second process or the second
  call is a no-op.
* **Never raises out.**  A seam that cannot install returns ``False`` with a reason; the
  installer logs it and the vendor path continues unchanged.
* **Not the hot path.**  Only the graph counters run per step, and they increment integers.

The six mechanisms and where each lives:

==================  =====================================================
``plugin_entry``    ``pyproject.toml`` -> :func:`tileinfer.bridge.install.install`
``impl_table``      :func:`install_impl_table` (CustomOp / dispatch table)
``model_table``     :func:`install_model_table` (ModelRegistry)
``attn_select``     :func:`install_attention_selector` (platform hook wrapper)
``method_wrap``     :func:`install_method_wrappers` (ordinary functions)
``graph_hook``      :func:`install_graph_hook` (dispatcher + capture counters)
==================  =====================================================
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import metrics
from .results import InstallResult
from ..observ import inference, phase

logger = logging.getLogger("tileinfer.bridge")


class SeamResult(InstallResult):
    """Outcome of one seam, expressed with the common install-result type."""

    def __init__(
        self,
        name: str,
        ok: bool,
        detail: str = "",
        installed: Optional[Iterable[str]] = None,
        skipped: Optional[Iterable[str]] = None,
        failed: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(
            name=name,
            ok=ok,
            installed=list(installed or []),
            skipped=list(skipped or []),
            failed=dict(failed or {}),
            detail=detail,
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SeamResult({self.name!r}, ok={self.ok}, detail={self.detail!r})"


def _step_shape(scheduler_output: Any) -> tuple[str, int, int]:
    """Return ``(kind, scheduled_tokens, scheduled_requests)`` for one engine step."""
    scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
    decode = bool(scheduled) and max(int(v) for v in scheduled.values()) <= 1
    kind = "decode" if decode else "prefill"
    tokens = sum(int(v) for v in scheduled.values()) if scheduled else 0
    return kind, tokens, len(scheduled) if scheduled else 0


def _maybe_hook_npu_step() -> None:
    """Wrap vllm-ascend's runner lazily, at the first scheduler step.

    Importing ``vllm_ascend.worker.model_runner_v1`` during bridge installation
    triggers a circular import (``experts_selector`` -> ``device_op`` -> ops);
    by the first scheduler step the module is already in ``sys.modules``, so the
    class can be wrapped without importing it eagerly.

    The host-attribution probe (``TILEINFER_HOST_ATTR``) binds here too, and for the same
    reason: ``execute_model`` is the worker's one per-step entry point, and the class only
    exists once the worker has started.  ``install_runner`` is a no-op unless the probe is
    armed, so the default path gains one function call per *first step*, not per step.
    """
    from .compat import NPU_RUNNER_MODULES

    for mod_name in NPU_RUNNER_MODULES:
        mod = sys.modules.get(mod_name)
        cls = getattr(mod, "NPUModelRunner", None) if mod is not None else None
        if cls is None:
            continue
        if not getattr(cls, "_tileinfer_host_step_hooked", False):
            original = cls.execute_model

            def timed_execute(
                self: Any,
                scheduler_output: Any,
                *args: Any,
                _original: Any = original,
                **kwargs: Any,
            ) -> Any:
                kind, _tokens, _seqs = _step_shape(scheduler_output)
                start = time.perf_counter()
                try:
                    return _original(self, scheduler_output, *args, **kwargs)
                finally:
                    inference.record_duration(kind, time.perf_counter() - start)

            cls.execute_model = timed_execute
            cls._tileinfer_host_step_hooked = True

            # Only on the first hook: this pass runs on every step, and an unarmed probe must
            # cost nothing at all in a region that is already host-bound.
            try:
                from . import host_attr

                host_attr.install_runner(cls)
            except Exception:  # noqa: BLE001 - a diagnostic must never break a step
                pass


def _count_phase_step(scheduler_output: Any) -> None:
    """One engine step; a batch whose largest scheduled count is 1 is decode."""
    try:
        kind, tokens, seqs = _step_shape(scheduler_output)
        phase.count_step(kind)
        inference.record_batch(kind, tokens, seqs)
        _maybe_hook_npu_step()
    except Exception:
        pass


def _hook_dispatcher(CudagraphDispatcher: Any) -> None:
    """≤0.2x: ``CudagraphDispatcher.dispatch`` returns ``(mode, descriptor)``."""
    original_init = CudagraphDispatcher.initialize_cudagraph_keys
    original_dispatch = CudagraphDispatcher.dispatch

    def initialize_cudagraph_keys(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original_init(self, *args, **kwargs)
        try:
            keys = {
                getattr(mode, "name", str(mode)): len(values)
                for mode, values in getattr(self, "cudagraph_keys", {}).items()
            }
            mode_name = getattr(getattr(self, "cudagraph_mode", None), "name", "")
            metrics.record_capture(keys, mode_name)
        except Exception:
            metrics.COUNTERS.errors += 1
        return result

    def dispatch(self: Any, num_tokens: int, uniform_decode: bool = False, *args: Any, **kwargs: Any) -> Any:
        mode, descriptor = original_dispatch(self, num_tokens, uniform_decode, *args, **kwargs)
        try:
            valid_modes = kwargs.get("valid_modes")
            if valid_modes is None and len(args) >= 3:
                valid_modes = args[2]
            graph_allowed = True
            if valid_modes is not None:
                graph_allowed = any(
                    getattr(item, "name", "") in {"FULL", "PIECEWISE"} for item in valid_modes
                )
            mode_name = getattr(mode, "name", str(mode))
            metrics.record_dispatch(bool(uniform_decode), mode_name, graph_allowed)
            if mode_name == "NONE":
                inference.record_graph(fallback=bool(uniform_decode) and graph_allowed)
            else:
                inference.record_graph(hit=True)
        except Exception:
            metrics.COUNTERS.errors += 1
        return mode, descriptor

    CudagraphDispatcher.initialize_cudagraph_keys = initialize_cudagraph_keys
    CudagraphDispatcher.dispatch = dispatch


def _hook_manager(CudaGraphManager: Any) -> None:
    """0.34+: ``CudaGraphManager.dispatch`` returns one ``BatchExecutionDescriptor``.

    The descriptor carries ``cg_mode``; a batch that takes a graph and one that falls back to
    eager are told apart by that field alone, so the counters keep the same meaning as the
    dispatcher era.  ``capture`` is the manager's own capture entry point (the runner's
    ``capture_model`` calls it), so counting there does not depend on which runner class the
    vendor platform installed.
    """
    original_dispatch = CudaGraphManager.dispatch
    original_capture = CudaGraphManager.capture

    def dispatch(
        self: Any,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: Any = None,
        num_active_loras: int = 0,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        desc = original_dispatch(
            self, num_reqs, num_tokens, uniform_token_count, num_active_loras, *args, **kwargs
        )
        try:
            uniform_decode = uniform_token_count is not None
            mode = getattr(desc, "cg_mode", None)
            mode_name = getattr(mode, "name", str(mode))
            metrics.record_dispatch(bool(uniform_decode), mode_name, True)
            if mode_name == "NONE":
                inference.record_graph(fallback=bool(uniform_decode))
            else:
                inference.record_graph(hit=True)
        except Exception:
            metrics.COUNTERS.errors += 1
        return desc

    def capture(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original_capture(self, *args, **kwargs)
        try:
            graphs = len(getattr(self, "graphs", None) or {})
            tokens = []
            try:
                tokens = list(self.captured_token_counts())
            except Exception:
                pass
            mode_name = getattr(getattr(self, "cudagraph_mode", None), "name", "")
            metrics.record_capture({"token_keys": len(tokens), "graphs": graphs}, mode_name)
            metrics.record_capture_done(graphs)
        except Exception:
            metrics.COUNTERS.errors += 1
        return result

    CudaGraphManager.dispatch = dispatch
    CudaGraphManager.capture = capture


def install_graph_hook() -> SeamResult:
    """Count captures and steady-state decode fallbacks without changing dispatch.

    The decision object moved between releases (see :mod:`tileinfer.bridge.compat`): 0.23 has
    ``CudagraphDispatcher``, 0.34 has ``CudaGraphManager``.  Both are wrapped here with the
    same observable meaning — a counter, never a change of what runs.
    """
    from . import compat

    target, api = compat.cudagraph_dispatch()
    if target is None:
        return SeamResult(
            "graph_hook",
            False,
            f"no cudagraph dispatch object on this stack: {compat.where('CudagraphDispatcher')}",
        )

    if getattr(target, "_tileinfer_graph_hooked", False):
        return SeamResult("graph_hook", True, f"already installed ({api})")

    try:
        if api == "dispatcher":
            _hook_dispatcher(target)
        else:
            _hook_manager(target)
    except Exception as exc:
        return SeamResult("graph_hook", False, f"{api} wrapper unavailable: {exc}")

    try:
        GPUModelRunner = compat.require("GPUModelRunner")
        if not getattr(GPUModelRunner, "_tileinfer_step_hooked", False):
            original_execute = GPUModelRunner.execute_model

            def execute_model(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
                # One call is one engine step.  This works in eager mode too, where
                # CudagraphDispatcher.dispatch is bypassed entirely.
                _count_phase_step(scheduler_output)
                kind, tokens, seqs = _step_shape(scheduler_output)
                with inference.step(kind, tokens=tokens, seqs=seqs):
                    return original_execute(self, scheduler_output, *args, **kwargs)

            GPUModelRunner.execute_model = execute_model
            GPUModelRunner._tileinfer_step_hooked = True

        # The host-attribution probe binds to the same per-step entry point (no-op unless
        # ``TILEINFER_HOST_ATTR`` armed it).  On vllm-ascend the NPU runner defines its own
        # ``execute_model`` and shadows this one, so this is the non-NPU/cpu-stack coverage.
        try:
            from . import host_attr

            host_attr.install_runner(GPUModelRunner)
        except Exception:  # noqa: BLE001 - a diagnostic must never break a step
            pass

        if not getattr(GPUModelRunner, "_tileinfer_capture_hooked", False):
            original_capture = GPUModelRunner.capture_model

            def capture_model(self: Any, *args: Any, **kwargs: Any) -> Any:
                result = original_capture(self, *args, **kwargs)
                graphs = 0
                manager = getattr(self, "cudagraph_manager", None) or getattr(
                    self, "cudagraph_dispatcher", None
                )
                try:
                    if manager is not None and hasattr(manager, "get_capture_descs"):
                        descs = manager.get_capture_descs()
                        graphs = sum(len(group) for _, group in descs)
                    elif manager is not None:
                        graphs = len(getattr(manager, "graphs", None) or {})
                except Exception:
                    metrics.COUNTERS.errors += 1
                metrics.record_capture_done(graphs)
                return result

            GPUModelRunner.capture_model = capture_model
            GPUModelRunner._tileinfer_capture_hooked = True
    except Exception as exc:
        return SeamResult("graph_hook", False, f"capture wrapper unavailable: {exc}")


    target._tileinfer_graph_hooked = True
    used = compat.where("CudagraphDispatcher" if api == "dispatcher" else "CudaGraphManager")

    # Eager mode bypasses CudagraphDispatcher.dispatch; the scheduler is the other
    # place that sees exactly one object per engine step, and it does not depend on the
    # NPU runner class (importing that early causes a vllm-ascend circular import).
    try:
        from vllm.v1.core.sched.scheduler import Scheduler

        if not getattr(Scheduler, "_tileinfer_step_hooked", False):
            original_schedule = Scheduler.schedule

            def schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
                out = original_schedule(self, *args, **kwargs)
                _count_phase_step(out)
                return out

            Scheduler.schedule = schedule
            Scheduler._tileinfer_step_hooked = True
    except Exception:
        pass

    return SeamResult("graph_hook", True, f"{api} counters installed via {used}")


def install_attention_selector(plan: Any) -> SeamResult:
    """Wrap the vendor platform's backend hook; return the planned class path.

    With a ``vendor`` selection this returns exactly what the vendor returned - the seam is
    installed and observable, but numerics are untouched.  A non-vendor selection is only
    returned when the plan names one explicitly.
    """
    try:
        from vllm_ascend.platform import NPUPlatform
    except Exception as exc:
        return SeamResult("attn_select", False, f"vllm-ascend platform unavailable: {exc}")

    if getattr(NPUPlatform, "_tileinfer_attn_hooked", False):
        return SeamResult("attn_select", True, "already installed")

    original = NPUPlatform.get_attn_backend_cls.__func__

    def choose(capability: str, vendor_path: str) -> str:
        selection = plan.selection(capability) if plan is not None else None
        if selection is None or selection.source == "vendor":
            return vendor_path
        return selection.impl or vendor_path

    def get_attn_backend_cls(cls: Any, selected_backend: Any, attn_selector_config: Any, num_heads: Optional[int] = None) -> str:
        vendor_path = original(cls, selected_backend, attn_selector_config, num_heads)
        chosen = choose("attention.full", vendor_path)
        metrics.record_attention_backend(chosen)
        return chosen

    NPUPlatform.get_attn_backend_cls = classmethod(get_attn_backend_cls)
    NPUPlatform._tileinfer_attn_hooked = True
    metrics.record_attention_backend("vendor:deferred")
    return SeamResult("attn_select", True, "platform hook wrapped (vendor path unchanged)")


#: Once per process: the draft ``VllmConfig`` re-enters the gate for every speculative model
#: load, and a repeated line would bury the one fact worth reading.
_DRAFT_GATE_LOGGED = False


def _log_draft_gate_pass(vllm_config: Any) -> None:
    """Record that the config gate let the speculative draft through (once per process)."""
    global _DRAFT_GATE_LOGGED
    if _DRAFT_GATE_LOGGED:
        return
    _DRAFT_GATE_LOGGED = True
    model_config = getattr(vllm_config, "model_config", None)
    archs = list(getattr(model_config, "architectures", None) or [])
    message = (
        "TileInfer: config gate passed the speculative draft through "
        f"(draft architectures={archs}); the plan describes the served checkpoint, not the draft"
    )
    logger.info(message)
    # The same stderr contract as ``install.py``: this can run before vLLM installs handlers.
    print(f"[tileinfer] {message}", file=sys.stderr, flush=True)


def install_config_gate(plan: Any) -> SeamResult:
    """Abort startup if the live checkpoint is not the model the plan was built for.

    The plan is computed from a checkpoint's ``config.json`` at deploy time, but the serving
    command names a path independently.  A mismatch here is the one case where the bridge must
    fail *closed*: injecting a plan for a different architecture would silently select
    implementations for the wrong layer shapes.  The check happens before the model is loaded
    (``check_and_update_config`` runs before weight loading), so the failure is cheap.
    """
    if plan is None:
        return SeamResult("config_gate", False, "no plan")
    try:
        from vllm_ascend.platform import NPUPlatform
    except Exception as exc:
        return SeamResult("config_gate", False, f"vllm-ascend platform unavailable: {exc}")
    if getattr(NPUPlatform, "_tileinfer_config_gate", False):
        return SeamResult("config_gate", True, "already installed")

    original = NPUPlatform.check_and_update_config.__func__

    def check_and_update_config(cls: Any, vllm_config: Any) -> None:
        # A speculative draft re-enters ``VllmConfig.__post_init__`` as
        # ``replace(target, model_config=draft_model_config)``; its architecture differs from
        # the served checkpoint by design, so the plan must not be checked against it.  Only
        # the plan checks are skipped -- the vendor normalisation still runs for the draft.
        from .autostart import is_speculative_draft_config, parallel_axes_from_vllm_config

        if is_speculative_draft_config(vllm_config):
            _log_draft_gate_pass(vllm_config)
            return original(cls, vllm_config)
        model_config = getattr(vllm_config, "model_config", None)
        archs = list(getattr(model_config, "architectures", None) or [])
        if archs and plan.model.arch not in archs:
            raise RuntimeError(
                "TileInfer plan/model mismatch: plan is for "
                f"{plan.model.arch!r} ({plan.model.name}), live checkpoint declares {archs!r}; "
                "rebuild the plan with `tileinfer plan build --model <path>`"
            )
        # The plan records the sharding it was computed for.  A provider declared
        # single-card must not receive locally sharded tensors: the failure mode is wrong
        # numbers, not an exception.  This check runs in every process that normalises a
        # VllmConfig (API server, EngineCore, workers), which is what makes an inherited
        # plan safe rather than merely present.
        from ..contracts.capabilities import parallel_supports

        axes = parallel_axes_from_vllm_config(vllm_config)
        if not parallel_supports(plan.parallel, axes):
            raise RuntimeError(
                "TileInfer plan/parallel mismatch: plan is for "
                f"{list(plan.parallel)}, live config is {list(axes)}; rebuild the plan or "
                "change the parallel arguments"
            )
        return original(cls, vllm_config)

    NPUPlatform.check_and_update_config = classmethod(check_and_update_config)
    NPUPlatform._tileinfer_config_gate = True
    return SeamResult("config_gate", True, f"arch={plan.model.arch}")


def install_impl_table(plan: Any, *, allow_unservable: bool = False) -> SeamResult:
    """Install the plan's non-vendor providers through the v3 ``impl_table`` seam.

    The plan is authoritative: no plan, no ``impl_table`` access point, or no non-vendor
    selection means no operator write.  The v2 ``install_ops`` table is deliberately not
    imported; its implementations now live under ``tileinfer.providers``.
    """
    if plan is None:
        return SeamResult("impl_table", False, "no plan")
    try:
        from .impl_table import install as install_providers

        report = install_providers(plan, allow_unservable=allow_unservable)
    except Exception as exc:  # noqa: BLE001 - a failed provider must not aborts the bridge
        return SeamResult(
            "impl_table", False, f"provider table failed: {type(exc).__name__}: {exc}"
        )
    detail = report.summary()
    if report.skipped:
        detail += " | skipped: " + "; ".join(report.skipped)
    if report.failed:
        detail += " | " + "; ".join(f"{k}: {v}" for k, v in report.failed.items())
    return SeamResult("impl_table", report.ok, detail)


def install_model_table(plan: Any) -> SeamResult:
    """Run the plan's ordered model adapter pipeline (config -> model -> parser)."""
    if plan is None:
        return SeamResult("model_table", False, "no plan")
    from .model_adapters import install_model_adapters

    result = install_model_adapters(plan)
    return SeamResult(
        "model_table",
        result.ok,
        result.detail or result.summary(),
        installed=result.installed,
        skipped=result.skipped,
        failed=result.failed,
    )

def install_method_wrappers(plan: Any) -> SeamResult:
    """Ordinary-method seam.  Currently only the dispatcher, which is the graph hook."""
    return SeamResult("method_wrap", True, "covered by graph_hook; no extra wrappers")


def install_op_audit(path: str) -> Dict[str, Any]:
    """Record which implementation every engine op instance actually got.

    A diagnostic, not a plan seam: enabled only when ``TILEINFER_AUDIT`` names an output path,
    and built on the existing ``method_wrap`` mechanism rather than a new access point.  Both
    entry points run once per module construction, never per token, so the request path is
    untouched.

    Why both: ``CustomOp`` dispatches per op and falls back to ``forward_native`` (plain
    torch) when the vendor registered no implementation under that class name.
    ``PluggableLayer`` replaces a whole layer class.  Counting only the first would miss the
    linear / MoE / attention layers, which are most of the work per token.
    """
    report: Dict[str, Any] = {"ok": False, "patched": [], "path": path, "detail": ""}
    try:
        from ..observ import opaudit
    except Exception as exc:  # pragma: no cover - defensive
        report["detail"] = f"opaudit unavailable: {exc}"
        return report

    try:
        opaudit.configure(path)
    except Exception as exc:  # pragma: no cover - defensive
        report["detail"] = f"opaudit.configure failed: {exc}"
        return report

    try:
        from vllm.model_executor.custom_op import CustomOp, PluggableLayer
    except Exception as exc:
        report["detail"] = f"vllm custom_op unavailable: {exc}"
        return report

    if not getattr(CustomOp, "_tileinfer_audited", False):
        original_dispatch = CustomOp.dispatch_forward

        def dispatch_forward(self, *args, **kwargs):
            fn = original_dispatch(self, *args, **kwargs)
            func = getattr(fn, "__func__", fn)
            opaudit.record(
                type(self).__name__,
                base="custom_op",
                module=type(self).__module__,
                forward=getattr(func, "__name__", type(fn).__name__),
                forward_module=getattr(func, "__module__", ""),
            )
            return fn

        CustomOp.dispatch_forward = dispatch_forward
        CustomOp._tileinfer_audited = True
        report["patched"].append("CustomOp.dispatch_forward")

        # Call counts separate "this class exists in the model" from "this class runs every
        # token".  Only the base ``forward`` is wrapped: the suspect classes in this release
        # (chunk rule, MoE method) do not override it, and at ~1 us per call the sample run is
        # still cheap while the default path is untouched.
        original_forward = CustomOp.forward

        def forward(self, *args, **kwargs):
            opaudit.record_call(type(self).__name__)
            return original_forward(self, *args, **kwargs)

        CustomOp.forward = forward
        report["patched"].append("CustomOp.forward")

    if not getattr(PluggableLayer, "_tileinfer_audited", False):
        original_new = PluggableLayer.__new__

        def __new__(cls, *args, **kwargs):
            instance = original_new(cls, *args, **kwargs)
            actual = type(instance)
            opaudit.record(
                actual.__name__,
                base="pluggable",
                module=actual.__module__,
                forward="forward",
                forward_module=actual.__module__,
            )
            return instance

        PluggableLayer.__new__ = __new__
        PluggableLayer._tileinfer_audited = True
        report["patched"].append("PluggableLayer.__new__")

    if not report["patched"]:
        report["detail"] = "already installed"
    report["ok"] = True
    return report


def install_all(plan: Any, *, allow_unservable: bool | None = None) -> Dict[str, Any]:
    """Install the seams named by the plan.  Returns a report; never raises.

    ``allow_unservable`` defaults to the plan's own explicit ``instrumentation.bringup``
    marker.  This keeps normal plans on the fail-closed path without an ambient env switch;
    an internal caller may still pass the argument explicitly.
    """
    if allow_unservable is None:
        instrumentation = getattr(plan, "instrumentation", None)
        allow_unservable = bool(
            isinstance(instrumentation, dict) and instrumentation.get("bringup")
        )
    report: Dict[str, Any] = {"seams": [], "ok": True}
    access = set(getattr(plan, "access_points", ()) or ())
    results = []
    # Every mechanism is independent and is installed only when the plan names it.  The
    # plugin entry itself is the caller; ``method_wrap`` carries the config gate.
    if "method_wrap" in access:
        results.append(install_config_gate(plan))
    if "graph_hook" in access:
        results.append(install_graph_hook())
    if "attn_select" in access:
        results.append(install_attention_selector(plan))
    non_vendor = [
        s
        for s in getattr(plan, "selections", ())
        if getattr(s, "source", "vendor") != "vendor"
    ]
    if non_vendor and "impl_table" not in access:
        results.append(
            SeamResult(
                "impl_table",
                False,
                "non-vendor selections but no impl_table access point; "
                "refusing silent vendor fallback",
            )
        )
    elif "impl_table" in access:
        results.append(install_impl_table(plan, allow_unservable=allow_unservable))
    if "model_table" in access:
        results.append(install_model_table(plan))
    report["seams"] = [r.as_dict() for r in results]
    critical = {"config_gate", "graph_hook", "attn_select", "impl_table"}
    if "model_table" in access:
        # A requested model registration is load-bearing: an out-of-tree model that cannot be
        # registered must fail the install, not fall back to a vendor architecture.
        critical.add("model_table")
    report["ok"] = all(r.ok for r in results if r.name in critical)
    return report
