"""Automatic planning and early registration for a standard vLLM startup.

Why this module exists
----------------------
The bridge entry point (``vllm.general_plugins``) is called by vLLM with **no arguments**, at
several points: CLI parser construction, ``EngineArgs.__post_init__``, the ModelRegistry
inspection subprocess, ``EngineCore`` and every worker.  None of them names the model, so the
old flow guessed a declaration (``TILEINFER_MANIFEST``, default ``qwen3_6``) at plugin load
time - before ``vllm serve --model ...`` was even parsed.  That guess is the root of the
"plan for A, serve B" class of bugs.

This module moves the decision to the first point where the model is known and the model
config does not exist yet: ``EngineArgs.create_model_config()``.  Arming is cheap and
side-effect free; the work happens when that method is called:

    create_model_config()
        read <model>/config.json                 (no transformers, no engine import)
        match a declaration by arch/model_type   (unknown -> vendor path, do nothing)
        probe + decide                           (pure decision)
        pinned plan file? -> replay its inputs, compare field by field; any difference ->
                             raise.  The file is what runs: no second plan is written
        required gap -> raise                    (fail closed, before any registration)
        no pinned file? -> write the full plan + export TILEINFER_PLAN
        inject the plan's EngineArgs fields      (spec.mtp -> speculative_config; before the
                                                  startup-mode guard, and before vLLM builds
                                                  SpeculativeConfig inside create_engine_config)
        register config/model/parser             (before ModelConfig is built)
        install the plan's seams

    create_engine_config()
        verify the final VllmConfig             (arch, parallel axes, context length)

Child processes (EngineCore, workers) inherit ``TILEINFER_PLAN`` and re-apply the same full
plan in ``install()``; the config gate re-checks it per process.  Because a pinned file is
never replaced, the parent and every child share one plan id - a parent that exported its own
recomputation would silently give the workers a different decision (the Qwen4 ``mix.hc``
bring-up ran exactly that way: two ids, capability installed nowhere that ran the model).
Ray actors do not inherit the environment, so a Ray start that needs an adaptation is rejected
until actor-level propagation exists - that is an explicit scope boundary, not an oversight.

What is *not* verified here: requested vs resolved dtype/quant/KV dtype.  Turning those into
a gate needs the exact normalisation rules for every quantisation method; until then the
plan records them and the verification reports them as ``unknown`` rather than assuming.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import time
import threading
from typing import Any, Dict, Optional, Tuple

from ..contracts.capabilities import parallel_supports
from ..contracts.plan import Plan
from ..manifests import manifest_for_checkpoint
from ..resolve.decide import OPT_IN_ENV, POLICIES, decide, split_opt_in
from ..resolve.probe import probe

logger = logging.getLogger("tileinfer.bridge")

PLAN_ENV = "TILEINFER_PLAN"
MANIFEST_ENV = "TILEINFER_MANIFEST"
POLICY_ENV = "TILEINFER_POLICY"

#: The optional capability this module can turn into an ``EngineArgs`` field.  Named here as
#: data (not a provider name) so the injection is driven by the *decision*, exactly like every
#: other seam: if the plan has no such row, this module does nothing at all.
SPEC_MTP = "spec.mtp"

#: Capability rows that are not served by the vendor table but by a provider we install.
_VENDOR_SOURCE = "vendor"

_LOCK = threading.Lock()
_ARMED = False
_ACTIVE: Optional[Plan] = None
_APPLIED: Optional[str] = None


def active_plan() -> Optional[Plan]:
    """The plan this process decided on (or loaded from ``TILEINFER_PLAN``)."""
    return _ACTIVE


def reset() -> None:
    """Test hook: forget the active plan and the arming flag."""
    global _ARMED, _ACTIVE, _APPLIED
    with _LOCK:
        _ARMED = False
        _ACTIVE = None
        _APPLIED = None


def requires_layer(plan: Plan) -> bool:
    """Whether the plan asks TileInfer to install something load-bearing.

    A vendor-only plan (e.g. the Qwen control model) is still useful as a record, but it must
    not gate a startup: vLLM is already serving that model, and policing it would turn a
    diagnostic layer into a new failure source.
    """
    if plan.model_impl or plan.config_impl or plan.reasoning_parser_impl:
        return True
    return any(getattr(s, "source", _VENDOR_SOURCE) != _VENDOR_SOURCE for s in plan.selections)


def _policy() -> str:
    policy = (os.environ.get(POLICY_ENV) or "tileinfer_first").strip()
    if policy not in POLICIES:
        raise RuntimeError(
            f"TileInfer: unknown {POLICY_ENV}={policy!r}; known: {list(POLICIES)}"
        )
    return policy


def _opt_in() -> Tuple[str, ...]:
    """Optional capabilities this start asks for (same spelling as ``--opt-in``).

    ``autostart.activate`` recomputes the decision from the environment in the API-server
    process instead of trusting the ``TILEINFER_PLAN`` file (children load the file; the
    parent's job is to decide for the checkpoint it is actually starting).  An opt-in decision
    therefore has to be reproducible from the environment as well - that is what this variable
    is for, and the start script re-exports it next to ``TILEINFER_POLICY``.
    """
    return split_opt_in(os.environ.get(OPT_IN_ENV))


def plan_path(plan: Plan) -> str:
    """A per-process file holding the *full* plan, so children load a plan, not an id."""
    root = os.environ.get("TILEINFER_PLAN_DIR") or tempfile.gettempdir()
    name = f"tileinfer-plan-{os.getpid()}-{plan.plan_id}.json"
    return os.path.join(root, name)


def _gap_message(manifest: Any, gaps: list) -> str:
    details = "; ".join(f"{g.capability}: {g.reason}" for g in gaps) or "unknown gap"
    return (
        f"TileInfer: {manifest.name} cannot be served on this machine: {details}. "
        "Nothing was registered; the vendor path was not modified."
    )


def plan_for_checkpoint(
    model: str,
    *,
    tp: int = 1,
    ep: int = 1,
    dp: int = 1,
    pp: int = 1,
    opt_in: Optional[Tuple[str, ...]] = None,
    allow_candidates: bool = False,
) -> Tuple[Optional[Plan], Any, Any, Any]:
    """``(plan, gap_report, manifest, env)`` for a checkpoint; ``(None, None, None, None)``.

    Pure with respect to the process: no environment write, no registration.  ``activate``
    adds those steps.  ``opt_in`` defaults to ``TILEINFER_OPT_IN`` so a parent process
    reproduces the plan file the start script built; callers that decide on a different input
    pass it explicitly.

    ``allow_candidates`` is not a decision this process can take on its own: there is no
    environment spelling of ``plan build --allow-candidates``, and the start script always
    passes it.  ``activate`` therefore replays the flag recorded in the pinned plan file and
    passes it here; a process without a plan file keeps the previous ``False``.
    """
    manifest, config = manifest_for_checkpoint(model, os.environ.get(MANIFEST_ENV) or None)
    if manifest is None:
        return None, None, None, None
    env = probe(tp_size=tp, ep_size=ep, dp_size=dp, pp_size=pp)
    requested = _opt_in() if opt_in is None else tuple(opt_in)
    plan, report = decide(
        manifest,
        env,
        policy=_policy(),
        allow_candidates=allow_candidates,
        opt_in=requested,
    )
    return plan, report, manifest, env


def _write_and_export(plan: Plan) -> str:
    path = plan_path(plan)
    plan.write(path)
    os.environ[PLAN_ENV] = path
    return path


def _pinned_plan() -> Optional[Tuple[Plan, str]]:
    """The plan ``TILEINFER_PLAN`` pins, as ``(plan, path)``, or ``None``.

    ``None`` covers both "nothing pinned" and "the file cannot be read/validated": the latter
    is ``install``'s failure to report (it logs the gate reason and lets the vendor path run),
    and turning it into an autostart refusal here would replace a diagnostic with a crash.
    """
    path = os.environ.get(PLAN_ENV)
    if not path:
        return None
    try:
        return Plan.load(path), path
    except Exception:  # noqa: BLE001 - see docstring
        return None


_MISSING = object()


def _selection_rows(selections: Any) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    for row in selections or ():
        rows[str(row.get("capability"))] = row
    return rows


def _describe_selection(row: Optional[Dict[str, Any]]) -> str:
    if row is None:
        return "no selection"
    return f"provider={row.get('provider')} impl={row.get('impl')} source={row.get('source')}"


def _plan_differences(pinned: Plan, decided: Plan) -> list:
    """Every field on which two plans differ, as one readable line each.

    The comparison uses :meth:`Plan.identity` - exactly the fields ``Plan.compute_id``
    hashes - so "no differences" is equivalent to "the same plan id", and the list is the
    actionable form of the same fact.  ``reason`` prose is excluded (it names the policy and
    is not identity), which is why two plans that install the same providers compare equal
    even when the explanation differs.
    """
    left, right = pinned.identity(), decided.identity()
    rows: list = []
    for key in sorted(set(left) | set(right)):
        a = left.get(key, _MISSING)
        b = right.get(key, _MISSING)
        if a == b:
            continue
        if key == "selections":
            pinned_rows = _selection_rows(() if a is _MISSING else a)
            decided_rows = _selection_rows(() if b is _MISSING else b)
            for capability in sorted(set(pinned_rows) | set(decided_rows)):
                row_a = pinned_rows.get(capability)
                row_b = decided_rows.get(capability)
                if row_a == row_b:
                    continue
                rows.append(
                    f"{capability}: pinned {_describe_selection(row_a)}; "
                    f"recomputed {_describe_selection(row_b)}"
                )
            continue
        if isinstance(a, dict) or isinstance(b, dict):
            mapping_a = a if isinstance(a, dict) else {}
            mapping_b = b if isinstance(b, dict) else {}
            for field in sorted(set(mapping_a) | set(mapping_b)):
                if mapping_a.get(field) != mapping_b.get(field):
                    rows.append(
                        f"{key}.{field}: pinned={mapping_a.get(field)!r} "
                        f"recomputed={mapping_b.get(field)!r}"
                    )
            continue
        rows.append(f"{key}: pinned={a!r} recomputed={b!r}")
    return rows


def _check_pinned_plan_agrees(
    pinned: Plan,
    decided: Plan,
    *,
    path: str,
    env: Any,
    policy: str,
    opt_in: Tuple[str, ...],
    allow_candidates: bool,
) -> None:
    """Fail closed unless the pinned plan file **is** the decision this process recomputed.

    ``activate`` cannot apply two plans: the shell pinned one audited file (``--allow-candidates``
    bring-up, possibly an opt-in), and the process recomputes from ``EngineArgs`` because
    children need a file while the parent owns the decision.  For that to be one decision, the
    recompute is fed the pinned file's own build inputs (today the only one without an
    environment spelling is ``allow_candidates``) and then compared **field by field** against
    the file.  Any difference in a *selection* - required or optional, ours or vendor's - means
    the audited plan is not the plan that would run.  That is not hypothetical: the Qwen4
    bring-up ran one process group with two plan ids, because ``activate`` recomputed without
    ``--allow-candidates`` and replaced the audited ``mix.hc -> tileinfer.qwen4_hc_mix`` file
    with ``mix.hc -> vllm_ascend.text_gated_residual``, which is what every worker then loaded
    (``.work/qwen4/logs/cap_1210_085155.log``: lines 11 vs 22/354/376).  It raises instead of
    picking a winner.

    The report is deliberately explicit: capability, both providers, and the inputs that could
    have produced the difference (both policies, both environments).  A message that only says
    "the ids differ" cannot be acted on.
    """
    differences = _plan_differences(pinned, decided)
    stale_id = pinned.plan_id != pinned.compute_id()
    if not differences and not stale_id:
        return
    pinned_policy = pinned.instrumentation.get("policy", "<not recorded by this plan file>")
    pinned_allow = pinned.instrumentation.get(
        "allow_candidates", "<not recorded by this plan file>"
    )
    detail = "\n".join(f"    {row}" for row in differences) or (
        "    (none: the selections agree; the recorded plan_id does not describe the file)"
    )
    # A file whose content no longer hashes to the plan_id it records was edited after it was
    # audited.  The difference list already fails closed; naming the stale id as well saves the
    # reader from trusting the id on the (wrong) assumption that it still describes the file.
    stale = ""
    if stale_id:
        stale = (
            f"  note:       recorded plan_id={pinned.plan_id} does not match the file's "
            f"content (content hashes to {pinned.compute_id()}); the file was edited after "
            "it was audited\n"
        )
    raise RuntimeError(
        "TileInfer: the plan file in TILEINFER_PLAN disagrees with the decision this process "
        "recomputed; refusing to start, because the audited plan must be the plan that runs "
        "(installing either one silently makes the other a lie).\n"
        f"  file:       {path}\n"
        f"  pinned:     plan_id={pinned.plan_id} policy={pinned_policy} "
        f"allow_candidates={pinned_allow} parallel={list(pinned.parallel)} "
        f"versions={pinned.versions.as_dict()}\n"
        f"  recomputed: plan_id={decided.plan_id} policy={policy} "
        f"allow_candidates={allow_candidates} opt_in={list(opt_in)} "
        f"parallel={list(env.parallel_axes())} env={env.as_dict()}\n"
        f"{stale}"
        f"  differences:\n{detail}\n"
        "  Rebuild the plan with `python -m tileinfer.cli.plan build` using the arguments this "
        "start uses (same --tp/--policy/--opt-in/--allow-candidates), or start with the "
        "TILEINFER_PLAN that build wrote."
    )


def activate(
    model: str,
    *,
    tp: int = 1,
    ep: int = 1,
    dp: int = 1,
    pp: int = 1,
    engine_args: Any = None,
) -> Optional[Plan]:
    """Decide for ``model`` and register whatever the plan requires, before ModelConfig.

    A pinned plan file is **authoritative**: when ``TILEINFER_PLAN`` names a valid plan for
    this checkpoint, that exact plan is applied and ``TILEINFER_PLAN`` is left pointing at it,
    so the parent and every child share one plan id.  The recomputation still runs, fed with
    the file's own build inputs, but only as a *check* against drift; it never replaces the
    file.  Without a plan file the previous behaviour is unchanged: decide, write, export.

    Raises only for a *declared* model whose required adaptation cannot be satisfied (or whose
    pinned plan contradicts this machine): that is the fail-closed contract.  An undeclared
    model is a no-op, so installing TileInfer never changes an unrelated startup.
    """
    global _ACTIVE, _APPLIED
    if _ACTIVE is not None:
        return _ACTIVE

    pinned = _pinned_plan()
    # ``--allow-candidates`` has no environment spelling and the start script always passes
    # it, so a pinned plan's own record is the only way the recomputation can be comparing
    # like with like.  Without a plan file the flag stays off (default path, unchanged).
    allow_candidates = (
        bool(pinned[0].instrumentation.get("allow_candidates")) if pinned is not None else False
    )
    policy = _policy()
    opt_in = _opt_in()
    plan, report, manifest, env = plan_for_checkpoint(
        model,
        tp=tp,
        ep=ep,
        dp=dp,
        pp=pp,
        opt_in=opt_in,
        allow_candidates=allow_candidates,
    )
    if plan is None:
        logger.info(
            "TileInfer: %r is not a declared model; vendor path unchanged", model
        )
        return None

    source_path: Optional[str] = None
    if pinned is not None:
        pinned_plan, pinned_path = pinned
        _check_pinned_plan_agrees(
            pinned_plan,
            plan,
            path=pinned_path,
            env=env,
            policy=policy,
            opt_in=opt_in,
            allow_candidates=allow_candidates,
        )
        # The file wins, including its plan_id: a new file here would export a different id
        # to children and split one process group into two plans (the bug this check exists
        # to make impossible).
        plan = pinned_plan
        source_path = pinned_path

    _ACTIVE = plan
    required = [g for g in report.gaps if g.required]
    # ``instrumentation.bringup`` is the plan's own audited marker (``plan build
    # --allow-candidates``): a required gap it records is the explicit bring-up window, not a
    # startup this layer must reject - the start script's content check owns that decision.
    # A recomputed plan never carries the marker, so the no-file path is unchanged.
    bringup = bool(getattr(plan, "instrumentation", {}).get("bringup"))
    if not report.servable and requires_layer(plan) and not bringup:
        raise RuntimeError(_gap_message(manifest, required))
    if not report.servable and not requires_layer(plan):
        logger.warning(
            "TileInfer: %s has gaps but needs no TileInfer adaptation; vendor path unchanged: %s",
            manifest.name,
            "; ".join(f"{g.capability}: {g.reason}" for g in required) or "none",
        )
        return plan
    if not requires_layer(plan):
        logger.info(
            "TileInfer: %s is served by the vendor path; no injection (plan %s)",
            manifest.name,
            plan.plan_id,
        )
        return plan

    if engine_args is not None:
        # Plan-driven engine arguments go in *before* the guard: the guard's job is to reject a
        # startup this layer cannot own (a Ray actor, a second checkpoint), so it has to see the
        # same speculative configuration the engine will see.  Today it only rejects a spec
        # config that names its own draft weights - method=mtp with weights from the served
        # checkpoint is explicitly allowed - and injecting after the check would silently
        # depend on that permissiveness staying exactly as it is.
        inject_speculative_config(engine_args, plan)
        reason = unsupported_startup_reason(engine_args)
        if reason:
            raise RuntimeError(
                f"TileInfer: {manifest.name} needs a TileInfer adaptation, but this startup "
                f"mode is not supported: {reason}"
            )

    path = source_path if source_path is not None else _write_and_export(plan)
    from .install import apply_plan

    if not apply_plan(plan, source=f"auto:{path}", axes=env.parallel_axes()):
        raise RuntimeError(
            f"TileInfer: plan {plan.plan_id} for {manifest.name} could not be applied; "
            "refusing to start with a partially installed adaptation"
        )
    _APPLIED = plan.plan_id
    return plan


def parallel_axes_from_vllm_config(config: Any) -> Tuple[str, ...]:
    """Sharding axes actually active in a ``VllmConfig`` (``("single",)`` if none)."""
    parallel = getattr(config, "parallel_config", None)
    if parallel is None:
        return ("single",)
    axes = []
    if int(getattr(parallel, "tensor_parallel_size", 1) or 1) > 1:
        axes.append("tp")
    if int(getattr(parallel, "pipeline_parallel_size", 1) or 1) > 1:
        axes.append("pp")
    if int(getattr(parallel, "data_parallel_size", 1) or 1) > 1:
        axes.append("dp")
    if bool(getattr(parallel, "enable_expert_parallel", False)):
        axes.append("ep")
    return tuple(axes) or ("single",)


def is_speculative_draft_config(config: Any) -> bool:
    """True when ``config.model_config`` *is* the speculative draft of the same ``VllmConfig``.

    The MTP and EAGLE runners build the draft's ``VllmConfig`` with
    ``dataclasses.replace(target, model_config=speculative_config.draft_model_config)``
    (``vllm/models/qwen4_exp/*/mtp.py::_make_draft_vllm_config``), so that object re-enters
    every ``VllmConfig.__post_init__`` hook -- including this layer's config gate and the
    vendor platform's normalisation.  A draft's architecture *must* differ from the served
    checkpoint (that is what a draft is), so the plan must not be checked against it.

    Identity, not the architecture string, is the test: the draft runner reuses the exact
    ``ModelConfig`` object the spec config holds, while the served model's is a different one.
    """
    spec = getattr(config, "speculative_config", None)
    draft = getattr(spec, "draft_model_config", None) if spec is not None else None
    return draft is not None and getattr(config, "model_config", None) is draft


def speculative_config_for(plan: Optional[Plan]) -> Optional[Dict[str, Any]]:
    """The ``speculative_config`` this plan asks for, or ``None``.

    Three conditions, all fail-closed:

    * the plan must carry a non-vendor ``spec.mtp`` row.  No row -> no injection, which is the
      "default off" half: a plan built without ``--opt-in spec.mtp`` cannot turn MTP on by
      accident, and this function is the only producer of that field;
    * the compatibility shim must be enabled (``TILEINFER_DISABLE_QWEN4_MTP_COMPAT=1`` wins
      over the plan).  Without the shim vLLM rebuilds a full 40-layer draft and the server
      dies 63 s in, so injecting the config while the rollback is set would turn the rollback
      arm into a crash.  The rollback has to stay a rollback;
    * the payload comes from the declaration's evidence (n=1), not from a magic number here.
    """
    if plan is None:
        return None
    selection = plan.selection(SPEC_MTP)
    if selection is None or getattr(selection, "source", "vendor") == "vendor":
        return None
    from . import qwen4_mtp_compat

    if not qwen4_mtp_compat.enabled():
        logger.info(
            "TileInfer: plan %s selects %s but %s is set; the vendor path runs and no "
            "speculative_config is injected",
            getattr(plan, "plan_id", "?"),
            SPEC_MTP,
            qwen4_mtp_compat.DISABLE_ENV,
        )
        return None
    return dict(qwen4_mtp_compat.PLAN_SPECULATIVE_CONFIG)


def inject_speculative_config(engine_args: Any, plan: Optional[Plan]) -> bool:
    """Write the plan's speculative decision into ``EngineArgs``.  Returns whether it wrote.

    Idempotent, and it never overwrites an explicit command-line configuration: an operator who
    passed ``--speculative-config`` asked for exactly that, and silently replacing it would make
    ``EXTRA_VLLM_ARGS`` unpredictable.  (The legacy escape hatch keeps working through this
    branch: it is the reason the field is allowed to be pre-set at all.)

    Why this point: ``EngineArgs.create_model_config`` runs inside
    ``create_engine_config`` *before* ``create_speculative_config`` builds the
    ``SpeculativeConfig``, so the dict is picked up by vLLM's own path - no internal API is
    called and no field is invented.  ``activate`` calls this before
    ``unsupported_startup_reason`` so the guard sees the same object the engine will see.
    """
    spec = speculative_config_for(plan)
    if not spec or engine_args is None:
        return False
    current = getattr(engine_args, "speculative_config", None)
    if current is not None:
        if current == spec:
            return False
        logger.warning(
            "TileInfer: plan %s selects %s but this start already has "
            "speculative_config=%r; keeping the command-line value (the plan does not "
            "overwrite an explicit engine argument)",
            getattr(plan, "plan_id", "?"),
            SPEC_MTP,
            current,
        )
        return False
    engine_args.speculative_config = spec
    from . import qwen4_mtp_compat

    message = (
        f"TileInfer: injected speculative_config={spec!r} from plan "
        f"{getattr(plan, 'plan_id', '?')} ({SPEC_MTP} is selected in the plan; "
        f"rollback {qwen4_mtp_compat.DISABLE_ENV}=1)"
    )
    logger.info(message)
    # Same reason as ``install.py``: create_model_config may run before vLLM installs its log
    # handlers, so the stderr line is the observable contract.
    print(f"[tileinfer] {message}", file=sys.stderr, flush=True)
    return True


def parallel_sizes_from_engine_args(engine_args: Any) -> Dict[str, int]:
    """Translate ``EngineArgs`` fields into the probe's size arguments."""
    tp = int(getattr(engine_args, "tensor_parallel_size", 1) or 1)
    dp = int(getattr(engine_args, "data_parallel_size", 1) or 1)
    ep = tp * dp if bool(getattr(engine_args, "enable_expert_parallel", False)) else 1
    return {
        "tp": tp,
        "ep": ep,
        "dp": dp,
        "pp": int(getattr(engine_args, "pipeline_parallel_size", 1) or 1),
    }


def verify_final_config(config: Any) -> None:
    """Re-check the decision against the final, normalised ``VllmConfig``.

    Only enforced for plans that install something: a vendor-only record must not reject a
    startup the vendor itself accepts.
    """
    plan = _ACTIVE
    if plan is None or not requires_layer(plan):
        return
    model_config = getattr(config, "model_config", None)
    archs = list(getattr(model_config, "architectures", None) or [])
    if archs and plan.model.arch not in archs:
        raise RuntimeError(
            "TileInfer plan/model mismatch: plan is for "
            f"{plan.model.arch!r} ({plan.model.name}), live config declares {archs!r}"
        )
    axes = parallel_axes_from_vllm_config(config)
    if not parallel_supports(plan.parallel, axes):
        raise RuntimeError(
            "TileInfer plan/parallel mismatch: plan was computed for "
            f"{list(plan.parallel)}, live config is {list(axes)}; rebuild the plan or "
            "change the parallel arguments"
        )
    support = plan.support or {}
    verified = support.get("max_context_verified")
    actual = getattr(model_config, "max_model_len", None)
    if isinstance(verified, int) and isinstance(actual, int) and actual > verified:
        raise RuntimeError(
            f"TileInfer: {plan.model.name} is verified up to {verified} tokens, "
            f"but the live config asks for {actual}; this range is not declared supported"
        )


def _warm_scan_decay() -> None:
    """Compile the fused decay kernels before the first request.

    vLLM's own ``profile_run`` does not reach the batched scan path, so without this the
    first request pays the JIT on the critical path: measured 2026-12-04, nc=4 -> nc=3 ->
    nc=2, +8.2 s with an empty TileLang cache and +0.34 s with a warm one.

    This runs at ``create_engine_config``: in-process, before any request, after the plan
    has been verified.  It must never block startup.  Whether the device is initialised
    this early is not guaranteed on every platform, so a failure here degrades to the old
    behaviour (JIT on the first request) instead of failing the server.
    """
    raw = os.environ.get("TILEINFER_SCAN_DECAY_WARMUP", "1").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return
    try:
        from ..providers.capability.state import scan_diag256

        if not scan_diag256.enabled():
            return  # fusion is off in this deployment: compiling would be pure startup cost
        start = time.perf_counter()
        count = scan_diag256.warmup()
        message = (
            f"TileInfer: scan_diag256 warmup compiled {count} kernels "
            f"in {time.perf_counter() - start:.1f} s"
        )
        logger.info(message)
        # Same reason as ``install.py``: this runs before vLLM installs its log handlers on
        # the API-server path, so the logger record can be dropped.  Start-up cost must be
        # visible to ops, so the stderr line is the contract.
        print(f"[tileinfer] {message}", file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001 - warmup must never block startup
        logger.warning("TileInfer: scan_diag256 warmup skipped (%s)", exc)

    # The fused epilogue compiles on the same critical path: without this the first
    # batched chunk pays ~1.4 s of JIT inside the serving step.
    try:
        from ..providers.capability.state import scan_epilogue

        if not scan_epilogue.enabled():
            return
        start = time.perf_counter()
        count = scan_epilogue.warmup()
        message = (
            f"TileInfer: scan_epilogue warmup compiled {count} kernels "
            f"in {time.perf_counter() - start:.1f} s"
        )
        logger.info(message)
        print(f"[tileinfer] {message}", file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001 - warmup must never block startup
        logger.warning("TileInfer: scan_epilogue warmup skipped (%s)", exc)


def arm() -> Dict[str, Any]:
    """Wrap ``EngineArgs`` once per process.  Never raises: returns a status record."""
    global _ARMED
    with _LOCK:
        if _ARMED:
            return {"armed": True, "detail": "already armed"}
    try:
        from vllm.engine.arg_utils import EngineArgs
    except Exception as exc:  # noqa: BLE001 - not under vLLM (e.g. a CPU unit test)
        return {"armed": False, "detail": f"vllm unavailable: {type(exc).__name__}: {exc}"}

    original_model = EngineArgs.create_model_config
    original_engine = EngineArgs.create_engine_config
    if getattr(original_model, "_tileinfer_autostart", False):
        with _LOCK:
            _ARMED = True
        return {"armed": True, "detail": "already wrapped"}

    def create_model_config(self: Any) -> Any:
        plan = _ACTIVE
        if plan is not None:
            _verify_checkpoint_matches_plan(getattr(self, "model", ""), plan)
            # A process that already decided (``activate`` ran, or the plan was applied by
            # ``install``) must still give *this* ``EngineArgs`` the same plan-driven fields;
            # ``activate`` only ever sees the first one.
            inject_speculative_config(self, plan)
        else:
            activate(
                getattr(self, "model", ""),
                engine_args=self,
                **parallel_sizes_from_engine_args(self),
            )
        return original_model(self)

    def create_engine_config(self: Any, *args: Any, **kwargs: Any) -> Any:
        config = original_engine(self, *args, **kwargs)
        verify_final_config(config)
        _warm_scan_decay()
        return config

    create_model_config._tileinfer_autostart = True  # type: ignore[attr-defined]
    create_engine_config._tileinfer_autostart = True  # type: ignore[attr-defined]
    EngineArgs.create_model_config = create_model_config  # type: ignore[method-assign]
    EngineArgs.create_engine_config = create_engine_config  # type: ignore[method-assign]
    with _LOCK:
        _ARMED = True
    logger.info("TileInfer: autostart armed on EngineArgs.create_model_config")
    return {"armed": True, "detail": "wrapped EngineArgs"}


def unsupported_startup_reason(engine_args: Any) -> str:
    """A start-up mode this layer cannot own, or ``""``.

    Rejecting is limited to Ray actors and an independent draft model: Ray does not inherit
    ``TILEINFER_PLAN`` into its actors, so a required adaptation would silently miss the
    processes that run the model; a draft is a second checkpoint and this layer decides for
    one model per process.  Direct ``VllmConfig`` construction has no ``EngineArgs`` hook at
    all - it is documented as out of scope rather than silently half-supported.
    """
    backend = str(getattr(engine_args, "distributed_executor_backend", "") or "").lower()
    if backend == "ray":
        return (
            "Ray backend does not propagate TILEINFER_PLAN into actors, so a required "
            "adaptation would be missing where the model actually runs; use a local "
            "executor or an explicit TILEINFER_PLAN per actor once that is supported"
        )
    spec = getattr(engine_args, "speculative_config", None)
    if spec and not _spec_is_same_checkpoint(spec):
        return (
            "speculative decoding with a draft model needs a second decision; this layer "
            "decides for one checkpoint per process"
        )
    return ""


#: Speculative methods whose draft head lives **inside the served checkpoint**.  MTP ships as
#: ``mtp.*`` tensors of the model being served (Qwen4-35B-A3B: 31 tensors), so there is no
#: second checkpoint and the "one decision per process" objection does not apply.  Anything
#: that names its own draft weights (``draft_model``/``eagle*``) is still rejected.
_SAME_CHECKPOINT_SPEC_METHODS = frozenset({"mtp"})


def _spec_is_same_checkpoint(spec: Any) -> bool:
    """True when ``spec`` drafts with weights from the served checkpoint.

    Accepts both the dict form (``EngineArgs`` before construction) and the validated config
    object (``VllmConfig`` path).  An explicit ``model``/``draft_model_path`` always wins over
    the method name, so a mislabelled external draft cannot slip through on ``method="mtp"``.
    """
    if isinstance(spec, dict):
        method = str(spec.get("method") or "").strip().lower()
        external = spec.get("model") or spec.get("draft_model_path")
    else:
        method = str(getattr(spec, "method", "") or "").strip().lower()
        external = getattr(spec, "model", None) or getattr(spec, "draft_model_path", None)
        if external is None and getattr(spec, "draft_model_config", None) is not None:
            external = getattr(spec.draft_model_config, "model", None)
    if external:
        return False
    return method in _SAME_CHECKPOINT_SPEC_METHODS


def _verify_checkpoint_matches_plan(model: str, plan: Plan) -> None:
    """A second, different checkpoint in one process must not reuse the first plan."""
    from ..manifests import read_checkpoint_config

    config = read_checkpoint_config(model)
    if config is None:
        return
    archs = [str(a) for a in (config.get("architectures") or [])]
    if archs and plan.model.arch not in archs:
        raise RuntimeError(
            "TileInfer: one process already decided a plan for "
            f"{plan.model.arch!r}, but is now asked to load {archs!r}; "
            "start a fresh process for a different model"
        )


__all__ = [
    "MANIFEST_ENV",
    "OPT_IN_ENV",
    "PLAN_ENV",
    "POLICY_ENV",
    "SPEC_MTP",
    "activate",
    "active_plan",
    "arm",
    "inject_speculative_config",
    "parallel_axes_from_vllm_config",
    "parallel_sizes_from_engine_args",
    "plan_for_checkpoint",
    "plan_path",
    "requires_layer",
    "speculative_config_for",
    "unsupported_startup_reason",
    "reset",
    "verify_final_config",
]
