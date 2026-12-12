"""The ``vllm.general_plugins`` entry point: one idempotent ``install()`` per process.

This is the **only** entry point the package registers.  There is deliberately no platform
plugin: ``vllm-ascend`` owns that slot, and a second claimant makes the process refuse to
start before any of our code can explain itself (``docs/integration.md`` §2).

Order of operations, and why it is fixed:

1. **Arm autostart.**  vLLM calls this entry point with no arguments, so the model is not
   known here.  ``autostart.arm()`` wraps ``EngineArgs.create_model_config`` so the decision
   runs later, when ``--model`` has been parsed but ``ModelConfig`` does not exist yet.  It is
   always armed, even in worker processes where it simply never fires.
2. **Read an explicit plan.**  ``TILEINFER_PLAN`` names a plan file produced by
   ``tileinfer plan build`` or by a parent process.  If it is set but missing, the vendor path
   runs exactly as it would without us installed.  If it is unset, nothing is installed here:
   there is no default declaration, because a guess here is how a plan for model A gets
   applied to model B.
3. **Version gate.**  The plan records the vLLM / vllm-ascend / Python versions it was
   computed against.  A mismatch means "do not inject": the usual symptom of injecting across
   versions is wrong numbers, not a traceback.
4. **Apply, once.**  Counters, model adapters and the plan's seams, idempotently; a required
   adaptation that fails is a hard failure for that plan (``apply_plan`` returns ``False``).
5. **Probe what actually took effect** and log one line.  We never infer "it must have
   worked" from a table write (``docs/integration.md`` §7).

Red lines honoured here: no model config is read at plugin load (the entry point is
argument-free), no kernel is compiled, and no exception leaves this function.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Any, Dict, Optional

from ..contracts.plan import Plan
from ..contracts.capabilities import REGION_CAPABILITIES, REGION_HOOKS, region_for_capability
from . import metrics, seams

logger = logging.getLogger("tileinfer.bridge")
# vLLM configures handlers for its own loggers but not necessarily the root level; without
# this, the one-line install record is filtered out before it reaches the server log.
logger.setLevel(logging.INFO)

ENTRY_POINT = "vllm.general_plugins:tileinfer"
PLAN_ENV = "TILEINFER_PLAN"
DISABLE_ENV = "TILEINFER_V3"
STRICT_ENV = "TILEINFER_BRIDGE_STRICT"
MANIFEST_ENV = "TILEINFER_MANIFEST"
AUDIT_ENV = "TILEINFER_AUDIT"
AUDIT_DEFAULT_PATH = "/tmp/tileinfer-ops.json"
PHASE_ENV = "TILEINFER_PHASE_TIMING"
PHASE_PATH_ENV = "TILEINFER_PHASE_PATH"
PHASE_DEFAULT_PATH = "/tmp/tileinfer-phase.json"
_AUDIT_OFF = {"", "0", "false", "off", "no"}
_AUDIT_DEFAULT = {"1", "true", "on", "yes"}


class RegionInstallError(RuntimeError):
    """A plan claims a whole region and the region could not be installed.

    Deliberately an exception and not a ``False`` return: when a plan says "our implementation
    owns this layer", a failed install that lets the process continue serves the vendor layer
    while every artefact says otherwise - the "plan lies" failure (review R3,
    ``docs/project-structure.md`` §2 "已纳管但必需适配无法满足则拒绝启动",
    ``docs/acceptance.md`` §214 "静默回退次数稳态为 0").  ``install()`` re-raises it instead of
    swallowing it like every other failure.
    """


def _region_claims(plan: Optional[Plan]) -> Dict[str, str]:
    """What a region in ``plan`` owns, as ``{capability-or-hook: owner}``.

    Derived from the plan on every call (no process-level claim table: a second global is how
    the v1 design leaked state between the API server and the workers).

    * a suppressed row (``covered_by`` set) claims its capability for the owner;
    * a region owner row claims **every** capability in
      ``REGION_CAPABILITIES[region]``, not only the ones that happen to have a row.  A covered
      capability with no provider anywhere (``moe.init`` / ``moe.finalize`` / ``moe.down``) has
      no row that could carry ``covered_by``, and its env-gated bring-up hook is the *only*
      install path left; claiming the whole set is what shadows it.  Deriving claims from rows
      alone left those three installable inside a region run - the double replacement of one
      weight region (review B-F2);
    * a region owner row additionally claims the hooks the region covers that have no
      capability name (``contracts/capabilities.REGION_HOOKS``).  Hooks that *do* have one are
      shadowed through the capability claim, so the two lists cannot drift apart.

    ``setdefault`` keeps the first writer, so an explicit ``covered_by`` row keeps its own owner
    if it ever disagrees with the owner row's provider; the covered set is the fallback.
    """
    if plan is None:
        return {}
    selections = list(getattr(plan, "selections", ()) or ())
    claims: Dict[str, str] = {}
    for selection in selections:
        owner = str(getattr(selection, "covered_by", "") or "")
        if owner:
            claims.setdefault(str(selection.capability), owner)
    for selection in selections:
        region = region_for_capability(str(selection.capability))
        if not region:
            continue
        provider = str(selection.provider)
        for capability in REGION_CAPABILITIES.get(region, ()):
            claims.setdefault(str(capability.value), provider)
        for hook in REGION_HOOKS.get(region, ()):
            claims.setdefault(str(hook), provider)
    return claims


def _refuse_region_failure(plan: Plan, report: Dict[str, Any]) -> None:
    """Raise when the plan selects a region and the ``impl_table`` seam did not install.

    Only the region case is fail-closed here.  An operator-level provider that fails still
    leaves a correct vendor path for *that operator*, which is the documented behaviour; a
    region that fails leaves the whole layer on the vendor path while the plan says otherwise,
    which is a different class of lie.
    """
    regions = [
        selection
        for selection in getattr(plan, "selections", ()) or ()
        if region_for_capability(str(selection.capability))
    ]
    if not regions:
        return
    row = next(
        (seam for seam in report.get("seams", ()) if seam.get("name") == "impl_table"), None
    )
    if row is not None and row.get("ok"):
        return
    detail = (row or {}).get("detail") or "impl_table seam was not installed"
    names = ", ".join(f"{s.capability}->{s.provider}" for s in regions)
    logger.error(
        "TileInfer v3 bridge: plan %s selects region(s) %s but the implementation install "
        "failed (%s); refusing to start on the vendor path",
        plan.plan_id,
        names,
        detail,
    )
    raise RegionInstallError(
        f"plan {plan.plan_id} selects region {names} but the impl_table install failed "
        f"({detail}); refusing to start on the vendor path "
        f"(docs/project-structure.md §2: 已纳管但必需适配无法满足则拒绝启动)"
    )


def _audit_path() -> Optional[str]:
    """Where the op audit writes, or ``None`` when it is off (the default)."""
    raw = os.environ.get(AUDIT_ENV, "").strip()
    if raw.lower() in _AUDIT_OFF:
        return None
    return AUDIT_DEFAULT_PATH if raw.lower() in _AUDIT_DEFAULT else raw


def _phase_path() -> Optional[str]:
    """Where phase timing writes, or ``None`` when it is off (the default)."""
    raw = os.environ.get(PHASE_ENV, "").strip()
    if raw.lower() in _AUDIT_OFF:
        return None
    return os.environ.get(PHASE_PATH_ENV, "").strip() or PHASE_DEFAULT_PATH

_LOCK = threading.Lock()
_INSTALLED = False
_STATUS: Dict[str, Any] = {
    "installed": False,
    "skipped": None,
    "plan_id": None,
    "plan_source": None,
    "seams": [],
    "versions": {},
}


def _versions() -> Dict[str, str]:
    import importlib.metadata

    def _v(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except Exception:
            return "missing"

    return {
        "vllm": _v("vllm"),
        "vllm_ascend": _v("vllm_ascend"),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": _v("torch"),
    }


def _load_plan() -> tuple[Optional[Plan], Optional[str]]:
    """An explicit plan, or ``(None, why)``.  Never guesses a declaration.

    A missing file and an unset variable are both "no plan": the first is a deployment typo
    worth a warning, the second is the normal autostart path.
    """
    plan_path = os.environ.get(PLAN_ENV)
    if not plan_path:
        return None, "unset"
    if not os.path.exists(plan_path):
        return None, f"{PLAN_ENV}={plan_path} does not exist"
    return Plan.load(plan_path), plan_path


def _gate(plan: Plan, live: Dict[str, str], axes=None) -> Optional[str]:
    from .runtime_gate import check_plan

    if axes is None and not os.environ.get("TILEINFER_BRIDGE_IGNORE_PARALLEL"):
        try:
            from ..resolve.probe import probe

            axes = probe().parallel_axes()
        except Exception:
            axes = None
    return check_plan(
        plan,
        live,
        parallel_axes=axes,
        check_versions=not os.environ.get("TILEINFER_BRIDGE_IGNORE_VERSIONS"),
    )


def install() -> bool:
    """Apply an explicit plan, and always arm the model-aware autostart hook.

    Safe to call many times and from many processes.  Arming happens even when no plan is
    present yet: the plan is produced later, inside ``EngineArgs.create_model_config``.
    """
    global _INSTALLED
    # Measurement-only, default off: per-step host-CPU vs device-span decomposition of
    # ``NPUModelRunner.execute_model`` (does ``wk.exec`` measure work or a device wait?).
    # Deliberately *before* the V3 gate, because the comparison arm is ``TILEINFER_V3=0``.
    # Its own env var; unset means the module is never imported, so a normal run is unchanged
    # (tests/test_bridge_exec_decomp).
    if os.environ.get("TILEINFER_EXEC_DECOMP", "").strip():
        try:
            from . import exec_decomp

            _STATUS["exec_decomp"] = exec_decomp.install()
        except Exception as exc:  # noqa: BLE001 - a probe must not break startup
            _STATUS["exec_decomp"] = {"installed": False,
                                      "reason": f"{type(exc).__name__}: {exc}"}
    # Measurement-only, and deliberately *before* the gate: the arm whose collective count has
    # to be measured is the one where the bridge is otherwise off (``TILEINFER_V3=0``), and that
    # arm returns at the end of this block.  The switch is its own env var; with it unset
    # nothing here is imported, so a normal run is unchanged (tests/test_bridge_collective_count).
    try:
        from . import coll_count

        if coll_count.requested():
            metrics_path = os.environ.get("TILEINFER_METRICS_PATH", "").strip()
            if metrics_path and metrics.path() is None:
                metrics.configure(metrics_path)
            _STATUS["collectives"] = coll_count.install()
            # A measurement session may also want the read-only host timeline, which the
            # bring-up pass below (and therefore a V3=0 arm) never reaches.
            if os.environ.get("TILEINFER_STEP_TIMELINE", "").strip():
                from .compat_hooks import install_compat_hook

                _STATUS["step_timeline"] = install_compat_hook("qwen4_step_timeline").extra
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not break startup
        _STATUS["collectives"] = {"installed": False, "reason": f"{type(exc).__name__}: {exc}"}
    if os.environ.get(DISABLE_ENV, "1").strip().lower() in {"0", "false", "off", "no"}:
        _STATUS.update(installed=False, skipped=f"{DISABLE_ENV} disables the bridge")
        logger.info("TileInfer v3 bridge: disabled by %s", DISABLE_ENV)
        return False
    with _LOCK:
        if _INSTALLED:
            return True
        try:
            live = _versions()
            _STATUS["versions"] = live

            # Argument-free entry point: remember the hook that will see the model later.
            from . import autostart

            _STATUS["autostart"] = autostart.arm()

            # The plan is read *before* the bring-up pass: the pass has to know which hooks a
            # region already owns, otherwise it installs them first and the region can never
            # take them back (claims are derived from the plan, never from a process global).
            plan, source = _load_plan()
            _STATUS["plan_source"] = source
            claims = _region_claims(plan)

            # Env-gated bring-up hooks are installed here, not only inside ``apply_plan``: the
            # default Qwen4 plan is all-vendor, and ``autostart.activate`` returns before
            # ``apply_plan`` for it, so a pass that lived only there ran in *no* process and
            # the cann-sig adapter was never armed (R28 §1 环2).  Unconditional and fail-open;
            # the call in ``apply_plan`` is kept (and idempotent) so a plan's own seams still
            # run first for plans that do inject.
            try:
                from .compat_hooks import install_bringup_hooks

                _STATUS["bringup"] = install_bringup_hooks(claims=claims)
            except Exception as exc:  # noqa: BLE001 - a bring-up patch must not break startup
                _STATUS["bringup"] = {"error": f"{type(exc).__name__}: {exc}"}

            # Checkpoint-compat shim for the MTP draft of pre-rename Qwen4 checkpoints.  It is
            # not a plan seam (it changes no kernel and no vendor decision) and it is strictly
            # conditioned, so it is installed here, before any plan is *applied*: the draft
            # config is built inside ``EngineArgs.create_engine_config`` for *any* plan.
            try:
                from . import qwen4_mtp_compat

                _STATUS["mtp_compat"] = qwen4_mtp_compat.install()
            except Exception as exc:  # noqa: BLE001 - a config shim must not break startup
                _STATUS["mtp_compat"] = {
                    "installed": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                }

            if plan is None:
                _STATUS["skipped"] = source
                logger.info(
                    "TileInfer v3 bridge: no plan yet (%s); autostart %s",
                    source,
                    _STATUS["autostart"].get("detail"),
                )
                return False
            return apply_plan(plan, source=source, axes=_plan_axes(plan))
        except RegionInstallError:
            # The one failure that must not be downgraded to "vendor path continues": the plan
            # says the layer is ours, so a half-install would serve a different model from the
            # one the plan describes.  Re-raised before the ``TILEINFER_BRIDGE_STRICT`` check
            # on purpose - correctness must not depend on an environment variable.
            _STATUS["skipped"] = "region install failed (refusing to start)"
            raise
        except Exception as exc:  # entry points must never raise: upstream catches imports only
            _STATUS["skipped"] = f"{type(exc).__name__}: {exc}"
            logger.exception("TileInfer v3 bridge failed to install; vendor path continues")
            if os.environ.get(STRICT_ENV):
                raise
            return False


def _plan_axes(plan: Optional[Plan] = None):
    """Live sharding axes for the runtime gate, or the plan's own axes.

    A process that loads an explicit plan (EngineCore, a worker) often has no engine
    arguments to probe: it would report ``("single",)`` even when the deployment is TP=2 and
    reject a correct plan.  The plan's recorded axes are the only fact available before
    ``VllmConfig`` exists; ``autostart.verify_final_config`` re-checks the *real* config
    after it is built, so trusting the plan here does not hide a mismatch.
    """
    if os.environ.get("TILEINFER_BRIDGE_IGNORE_PARALLEL"):
        return None
    if plan is not None and plan.parallel:
        return tuple(plan.parallel)
    try:
        from ..resolve.probe import probe

        return probe().parallel_axes()
    except Exception:
        return None


def apply_plan(plan: Plan, *, source: str, axes=None) -> bool:
    """Install one fully-built plan.  Returns ``False`` when the plan must not be applied.

    Callers that already require the adaptation (autostart, explicit deploy) treat ``False``
    as a startup failure; ``install()`` reports it and lets the vendor path run.
    """
    global _INSTALLED
    live = _STATUS.get("versions") or _versions()
    _STATUS["versions"] = live
    _STATUS["plan_source"] = source
    _STATUS["plan_id"] = plan.plan_id
    gate = _gate(plan, live, axes=axes)
    if gate:
        _STATUS["skipped"] = gate
        logger.warning("TileInfer v3 bridge: %s; not injecting", gate)
        return False

    # One ordered adapter pipeline: config adapter -> model register_config ->
    # register_models -> parser.  It must run before vLLM constructs ModelConfig,
    # and the model_table seam later reuses the cached result.
    from .model_adapters import ModelAdapters

    adapters = ModelAdapters.from_plan(plan)
    adapter_result = adapters.install()
    _STATUS["model_adapters"] = adapter_result.as_dict()
    if adapters.requested and not adapter_result.ok:
        _STATUS["skipped"] = f"model adapters failed: {adapter_result.detail}"
        logger.error(
            "TileInfer v3 bridge: model adapters failed (%s); refusing partial install",
            adapter_result.detail,
        )
        return False

    metrics.COUNTERS.plan_id = plan.plan_id
    instrumentation = plan.instrumentation or {}
    metrics_path = os.environ.get(
        "TILEINFER_METRICS_PATH", instrumentation.get("metrics_path")
    )
    metrics.configure(
        metrics_path,
        int(instrumentation.get("dump_every_decode_steps", 500)),
    )

    phase_path = _phase_path()
    if phase_path:
        try:
            from ..observ import phase

            phase.configure(phase_path)
            _STATUS["phase"] = {
                "path": phase_path,
                "mode": os.environ.get(PHASE_ENV, ""),
            }
        except Exception as exc:  # a diagnostic must not break install
            _STATUS["phase"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}

    # Generic per-op coverage: wrap vLLM's CustomOp/PluggableLayer dispatch boundaries,
    # not model classes.  Opt-in, and independent of the plan's provider choices.
    try:
        from ..observ import opprofile

        _STATUS["op_timing"] = opprofile.install()
    except Exception as exc:  # a diagnostic must not break install
        _STATUS["op_timing"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}

    # A plan built explicitly for candidate bring-up carries its own marker; the seam
    # reads it and still keeps the normal (no marker) path fail-closed.
    report = seams.install_all(plan)
    _STATUS["seams"] = report["seams"]
    # Fail closed *before* anything else runs when a region was selected and its install
    # failed: see ``_refuse_region_failure`` / ``RegionInstallError``.
    _refuse_region_failure(plan, report)

    # Env-gated bring-up features (moe.down, gbsa compress/store) are enabled by *their own*
    # switch, not by a plan selection: the default Qwen4 plan is all-vendor and does not even
    # carry the impl_table access point, so before this pass existed the env var had no effect
    # and produced no signal.  A failure here must not fail the install (the vendor path is
    # correct); it is surfaced by the self-report directly below.  ``claims`` is what stops the
    # pass from installing a hook a region already owns (review B-F2).
    try:
        from .compat_hooks import install_bringup_hooks

        _STATUS["bringup"] = install_bringup_hooks(claims=_region_claims(plan))
    except Exception as exc:  # noqa: BLE001 - a bring-up patch must not break startup
        _STATUS["bringup"] = {"error": f"{type(exc).__name__}: {exc}"}

    # One deterministic line per process, naming all features with requested / installed /
    # a short reason.  "Switch on, nothing installed" still gets its own WARNING.  Never raises.
    try:
        from .selfreport import log_feature_report

        _STATUS["features"] = log_feature_report()
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not break install
        _STATUS["features"] = {"error": f"{type(exc).__name__}: {exc}"}

    # Operator installation is part of the ``impl_table`` seam and is driven by the
    # plan.  There is deliberately no global v2 operator-install call here: the v2
    # operator table is frozen and the v3 providers are installed only when selected.

    # Diagnostic, off unless asked for: which implementation each op instance got.
    audit_path = _audit_path()
    if audit_path:
        try:
            _STATUS["audit"] = seams.install_op_audit(audit_path)
        except Exception as exc:  # never let a diagnostic break the install
            _STATUS["audit"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    # Critical seams (config gate, graph hook, attention selector, and a requested
    # provider table) must all be in place; a partial install is reported as failure.
    _STATUS["installed"] = bool(report["ok"])
    _INSTALLED = bool(report["ok"])

    ok = [s["name"] for s in report["seams"] if s["ok"]]
    bad = [s for s in report["seams"] if not s["ok"]]
    skipped = ",".join(f"{s['name']}:{s['detail']}" for s in bad) or "none"
    message = (
        f"TileInfer v3 bridge: {plan.summary()} | seams={','.join(ok) or 'none'} "
        f"| skipped={skipped} | metrics={metrics_path}"
    )
    if audit_path:
        message += f" | audit={audit_path}"
    logger.info(message)
    # A general plugin may run before vLLM installs its log handlers (the API server
    # path does), so the logger record can be dropped.  One stderr line is the
    # observability contract; it cannot raise and does not touch the request path.
    print(f"[tileinfer] {message}", file=sys.stderr, flush=True)
    return bool(report["ok"])


def uninstall() -> None:
    """Best-effort: clear our hooks so the vendor path is restored in tests."""
    global _INSTALLED
    try:
        from . import compat

        target, _api = compat.cudagraph_dispatch()
        if target is not None and hasattr(target, "_tileinfer_graph_hooked"):
            delattr(target, "_tileinfer_graph_hooked")
    except Exception:
        pass
    try:
        from vllm_ascend.platform import NPUPlatform

        if hasattr(NPUPlatform, "_tileinfer_attn_hooked"):
            delattr(NPUPlatform, "_tileinfer_attn_hooked")
    except Exception:
        pass
        pass
    _INSTALLED = False
    _STATUS["installed"] = False
    _STATUS["skipped"] = "uninstalled"


def status() -> Dict[str, Any]:
    """Machine-readable install status, for ``doctor`` and the acceptance evidence."""
    data = dict(_STATUS)
    data["metrics"] = metrics.COUNTERS.snapshot()
    data["metrics_path"] = metrics.path()
    return data


__all__ = [
    "install",
    "uninstall",
    "status",
    "RegionInstallError",
    "ENTRY_POINT",
    "PLAN_ENV",
    "DISABLE_ENV",
]
