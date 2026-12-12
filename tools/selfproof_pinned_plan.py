#!/usr/bin/env python3
"""Offline proof that the plan a shell audited is the plan that runs (no device, no server).

Why this script exists
----------------------
R? measured one process group with **two** plan ids: the API process logged
``plan_id=9126628fda14f7e5`` with ``mix.hc -> tileinfer.qwen4_hc_mix`` (the file
``start_qwen4.sh`` built with ``--allow-candidates``) and then wrote/exported its own
recomputation ``plan_id=ee340a226ad4b05f`` with ``mix.hc -> vllm_ascend.text_gated_residual``,
which is the plan ``EngineCore`` and both ``VllmWorker`` processes then loaded.  The audited
capability was installed in no process that ran the model.

``bridge/autostart`` now treats a pinned plan file as authoritative and uses the
recomputation only as a drift check.  This script proves both halves without touching a card:

1. **One plan id.**  Build the bring-up plan exactly as the start script does
   (``python -m tileinfer.cli.plan build --allow-candidates``), pin it, run ``activate()`` in
   this process and read the inherited ``TILEINFER_PLAN`` from a child process.  Every id
   printed must equal the file's.
2. **Fail closed on drift.**  Hand-edit ``mix.hc`` in a copy of the plan (ours -> vendor) and
   show that ``activate()`` refuses to start and names capability, both providers, and both
   decisions' inputs.

The plan's *installation* is stubbed (``install.apply_plan``): this is a proof about which plan
is chosen and exported, and it must run on a CPU box.  Run it with the deployment interpreter,
because the probe reads the installed vLLM/vllm-ascend versions from it::

    .work/qwen4/venv/bin/python tools/selfproof_pinned_plan.py \
        --model /home/models/Qwen4-35B-A3B --tp 2

Exit code 0 means both proofs held.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tileinfer.bridge import autostart  # noqa: E402
from tileinfer.bridge import install as install_module  # noqa: E402
from tileinfer.contracts.plan import Plan  # noqa: E402


def _run(cmd, **kwargs) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), **kwargs)
    return proc


def diagnose(model: str, tp: int) -> None:
    """Why the shell build and the pre-fix ``activate`` recompute diverged.

    Both sides call the same pure ``decide()`` against the same ``probe()``; the only input
    that differs is ``allow_candidates`` - the shell passes ``--allow-candidates`` (it is how
    ``start_qwen4.sh`` builds the Qwen4 bring-up plan) and ``activate`` did not pass it at all
    (there is no environment spelling for it).  Printing the environment, policy, opt-in and
    both selections' reasons is the point: nothing about the *machine* differed.
    """
    from tileinfer.manifests import manifest_for_checkpoint
    from tileinfer.resolve.decide import OPT_IN_ENV, decide, split_opt_in
    from tileinfer.resolve.probe import probe

    manifest, _config = manifest_for_checkpoint(model, None)
    if manifest is None:
        raise SystemExit(f"{model!r} is not a declared checkpoint")
    env = probe(tp_size=tp, ep_size=1, dp_size=1, pp_size=1)
    policy = os.environ.get("TILEINFER_POLICY") or "tileinfer_first"
    opt_in = split_opt_in(os.environ.get(OPT_IN_ENV))
    shell, _shell_report = decide(
        manifest, env, policy=policy, allow_candidates=True, opt_in=opt_in
    )
    pre_fix, _pre_fix_report = decide(
        manifest, env, policy=policy, allow_candidates=False, opt_in=opt_in
    )

    print("=" * 78)
    print("0. why the shell build and the old activate() recompute diverged")
    print("=" * 78)
    print("env seen by both sides (probe() is identical; no field differs):")
    for key, value in env.as_dict().items():
        print(f"  {key}: {value}")
    print(f"policy (both sides) : {policy}")
    print(f"opt_in (both sides) : {list(opt_in)}")
    print("allow_candidates    : shell/file=True (--allow-candidates)   "
          "old activate()=False (never passed)")
    print()
    print(f"shell/file decision : plan_id={shell.plan_id}")
    print(f"old activate()      : plan_id={pre_fix.plan_id}")
    capabilities = sorted(
        {s.capability for s in shell.selections} | {s.capability for s in pre_fix.selections}
    )
    differing = 0
    for capability in capabilities:
        left = shell.selection(capability)
        right = pre_fix.selection(capability)
        left_key = (left.provider, left.source) if left else None
        right_key = (right.provider, right.source) if right else None
        if left_key == right_key:
            continue
        differing += 1
        print(f"  {capability}:")
        print(f"    shell/file : provider={left.provider if left else None} "
              f"source={left.source if left else None} | reason={left.reason if left else None}")
        print(f"    activate() : provider={right.provider if right else None} "
              f"source={right.source if right else None} | "
              f"reason={right.reason if right else None}")
    print(f"differing capabilities: {differing}")
    if differing != 1:
        raise SystemExit(
            "the divergence this script documents is one bring-up-only capability; "
            f"got {differing} - the diagnosis below is about a different machine state"
        )


def build_plan(model: str, tp: int, out: Path) -> Plan:
    """``python -m tileinfer.cli.plan build`` with the start script's own arguments."""
    cmd = [
        sys.executable,
        "-m",
        "tileinfer.cli.plan",
        "build",
        "--model",
        model,
        "--out",
        str(out),
        "--tp",
        str(tp),
        "--policy",
        "tileinfer_first",
        "--allow-candidates",
    ]
    print(f"$ {' '.join(cmd)}")
    proc = _run(cmd)
    print(proc.stdout.strip())
    # The CLI exits 2 for the expected "NOT SERVABLE bring-up plan" verdict; the file is
    # written before that verdict (start_qwen4.sh accepts 0 and 2 for exactly this reason).
    if proc.returncode not in (0, 2):
        raise SystemExit(f"plan build failed (exit {proc.returncode}): {proc.stderr}")
    return Plan.load(str(out))


def activate_with_stubbed_install(model: str, tp: int):
    """``activate()`` with the kernel/vendor installation replaced by a recorder.

    ``activate`` imports ``apply_plan`` inside the function, so patching the module attribute
    is what the real call resolves; everything before it (pinned-plan load, replay, full
    comparison, write/export decision) runs unmodified.
    """
    recorded: dict = {}
    original = install_module.apply_plan

    def _record(plan: Plan, **_kwargs) -> bool:
        recorded["plan_id"] = plan.plan_id
        recorded["source"] = _kwargs.get("source")
        return True

    install_module.apply_plan = _record
    try:
        autostart.reset()
        plan = autostart.activate(model, tp=tp)
    finally:
        install_module.apply_plan = original
    return plan, recorded


def child_plan_id() -> str:
    """What a child process (EngineCore / worker) loads from the inherited environment."""
    code = (
        "from tileinfer.bridge import install\n"
        "plan, source = install._load_plan()\n"
        "print(plan.plan_id)\n"
        "print(plan.selection('mix.hc').provider)\n"
        "print(source)\n"
    )
    proc = _run([sys.executable, "-c", code])
    if proc.returncode != 0:
        raise SystemExit(f"child read failed: {proc.stderr}")
    return proc.stdout.strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/models/Qwen4-35B-A3B")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--workdir", default=None)
    args = parser.parse_args(argv)

    workdir = Path(args.workdir or tempfile.mkdtemp(prefix="tileinfer-selfproof-"))
    workdir.mkdir(parents=True, exist_ok=True)
    plan_path = workdir / "serve.plan.json"

    diagnose(args.model, args.tp)
    print()

    print("=" * 78)
    print("1. build the bring-up plan the start script pins")
    print("=" * 78)
    built = build_plan(args.model, args.tp, plan_path)
    hc = built.selection("mix.hc")
    print(f"file       : {plan_path}")
    print(f"plan_id    : {built.plan_id}")
    print(f"mix.hc     : {hc.provider if hc else None}")
    print(f"bringup    : {built.instrumentation.get('bringup')!r} "
          f"allow_candidates={built.instrumentation.get('allow_candidates')!r}")
    if hc is None or hc.provider != "tileinfer.qwen4_hc_mix":
        raise SystemExit(
            "this proof needs a plan that selects mix.hc -> tileinfer.qwen4_hc_mix; "
            "run it with the deployment venv interpreter"
        )

    print()
    print("=" * 78)
    print("2. activate() in the API process (pinned plan authoritative)")
    print("=" * 78)
    os.environ[autostart.PLAN_ENV] = str(plan_path)
    applied, recorded = activate_with_stubbed_install(args.model, args.tp)
    exported = os.environ.get(autostart.PLAN_ENV)
    print(f"activated  : plan_id={applied.plan_id} "
          f"mix.hc={applied.selection('mix.hc').provider}")
    print(f"applied    : plan_id={recorded.get('plan_id')} source={recorded.get('source')}")
    print(f"exported   : {autostart.PLAN_ENV}={exported}")
    print(f"same file  : {exported == str(plan_path)}")

    print()
    print("=" * 78)
    print("3. a child process inherits TILEINFER_PLAN and loads the same plan")
    print("=" * 78)
    child = child_plan_id().splitlines()
    print(f"child      : plan_id={child[0]} mix.hc={child[1]}")
    print(f"child file : {child[2]}")

    ids = {built.plan_id, applied.plan_id, recorded.get("plan_id"), child[0]}
    print()
    print(f"observed plan ids: {sorted(ids)}")
    if len(ids) != 1:
        raise SystemExit(f"FAIL: expected exactly one plan id, got {sorted(ids)}")
    assert exported == str(plan_path), "the pinned path must stay exported, not be replaced"
    print("PASS: one plan id, equal to the audited file")

    print()
    print("=" * 78)
    print("4. tamper with mix.hc (ours -> vendor) and activate again")
    print("=" * 78)
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    for row in payload["selections"]:
        if row["capability"] == "mix.hc":
            row.update(
                provider="vllm_ascend.text_gated_residual",
                impl="torch.ops.cann_ops_transformer.text_gated_residual",
                source="vendor",
            )
    tampered = workdir / "tampered.plan.json"
    tampered.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"tampered   : {tampered}")
    print(f"file says  : mix.hc -> vllm_ascend.text_gated_residual")
    os.environ[autostart.PLAN_ENV] = str(tampered)
    autostart.reset()
    try:
        activate_with_stubbed_install(args.model, args.tp)
    except RuntimeError as exc:
        message = str(exc)
        print("refused    : RuntimeError")
        print(message)
        needed = (
            "mix.hc",
            "pinned provider=vllm_ascend.text_gated_residual",
            "recomputed provider=tileinfer.qwen4_hc_mix",
            "policy=",
            "env=",
        )
        missing = [token for token in needed if token not in message]
        if missing:
            raise SystemExit(f"FAIL: the refusal does not list {missing}")
        print()
        print("PASS: refused to start and listed the differing capability, both providers, "
              "both policies and the recomputed environment")
    else:
        raise SystemExit("FAIL: a tampered plan was accepted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
