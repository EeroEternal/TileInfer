"""``python -m tileinfer.cli.plan`` - build / show / verify the deployment plan."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

from ..contracts.plan import Plan
from ..manifests import MANIFESTS, manifest_for_checkpoint
from ..resolve.decide import OPT_IN_ENV, POLICIES, decide, split_opt_in
from ..resolve.probe import probe


def build(args: argparse.Namespace) -> int:
    try:
        manifest, _config = manifest_for_checkpoint(args.model, args.manifest_id)
    except KeyError as exc:
        print(f"unknown manifest: {exc}", file=sys.stderr)
        return 2
    if manifest is None:
        print(
            f"no declaration matches {args.model!r}; known keys: {sorted(MANIFESTS)}",
            file=sys.stderr,
        )
        return 2
    env = probe(
        tp_size=args.tp,
        ep_size=args.ep,
        dp_size=args.dp,
        pp_size=args.pp,
    )
    allow_candidates = bool(getattr(args, "allow_candidates", False))
    # ``--opt-in`` is the plan-expressible form of "off by default": an optional capability
    # (today only ``spec.mtp``) is never selected implicitly, so the flag is also the only way
    # to prove the default-off path.  The environment is the fallback, not the primary input:
    # a start script exports ``TILEINFER_OPT_IN`` and rebuilds the plan with the same list, so
    # the parent process (which recomputes the decision) and the children (which load the file)
    # cannot disagree.
    raw_opt_in = getattr(args, "opt_in", None)
    opt_in = split_opt_in(raw_opt_in if raw_opt_in is not None else os.environ.get(OPT_IN_ENV))
    try:
        plan, report = decide(
            manifest,
            env,
            policy=args.policy,
            allow_candidates=allow_candidates,
            opt_in=opt_in,
        )
    except ValueError as exc:
        print(f"cannot build a plan: {exc}", file=sys.stderr)
        return 2
    if allow_candidates:
        # A bring-up plan is marked as such, and it stays ``servable=false``: the flag only
        # puts declared candidates into the plan so ``impl_table`` can install them for the
        # C1/C2 window.  It is not a way to promote a candidate (``acceptance.md`` §5).
        plan.instrumentation["bringup"] = True
        plan.instrumentation["allow_candidates"] = True

    plan.write(args.out)
    gaps_path = args.gaps or (os.path.splitext(args.out)[0] + ".gaps.json")
    report.write(gaps_path)
    print(plan.summary())
    print(report.summary())
    for gap in report.gaps:
        print(f"GAP {gap.capability}: {gap.reason}")
    if not report.servable:
        print("NOT SERVABLE on this machine", file=sys.stderr)
        return 2
    return 0


def show(args: argparse.Namespace) -> int:
    plan = Plan.load(args.plan)
    data = plan.as_dict()
    data["summary"] = plan.summary()
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


def verify(args: argparse.Namespace) -> int:
    plan = Plan.load(args.plan)
    env = probe()
    live = {
        "vllm": env.vllm or "missing",
        "vllm_ascend": env.vllm_ascend or "missing",
        "python": env.python,
    }
    want = {
        "vllm": plan.versions.vllm,
        "vllm_ascend": plan.versions.vllm_ascend,
        "python": plan.versions.python,
    }
    mismatches = {k: (want[k], live[k]) for k in want if want[k] != live[k]}
    if mismatches:
        print("VERSION MISMATCH (plan -> live):", json.dumps(mismatches, ensure_ascii=False))
        return 1
    print("OK", plan.summary())
    return 0


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="tileinfer.cli.plan", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="probe the machine and write a plan file")
    p_build.add_argument("--model", required=True, help="checkpoint directory containing config.json")
    p_build.add_argument("--out", required=True, help="plan JSON to write")
    p_build.add_argument("--gaps", default=None, help="gap report JSON (default: <out>.gaps.json)")
    p_build.add_argument("--manifest-id", default=None, help="override the declaration lookup key")
    p_build.add_argument("--policy", default="tileinfer_first", choices=POLICIES)
    p_build.add_argument(
        "--allow-candidates",
        action="store_true",
        help=(
            "explicit bring-up: select declared candidates (plan stays servable=false and "
            "records instrumentation.bringup=true)"
        ),
    )
    p_build.add_argument(
        "--opt-in",
        default=None,
        metavar="CAP[,CAP]",
        help=(
            "comma-separated optional capabilities the plan should select (today: spec.mtp). "
            f"Absent means off, and {OPT_IN_ENV} is the fallback so a start script's rebuild "
            "matches what the engine process decides"
        ),
    )
    for axis, flag in (("tp", "--tp"), ("ep", "--ep"), ("dp", "--dp"), ("pp", "--pp")):
        p_build.add_argument(
            flag,
            type=int,
            default=None,
            dest=axis,
            metavar="N",
            help=(
                f"{axis.upper()} size the plan is computed for "
                f"(default: TILEINFER_{axis.upper()}_SIZE or 1)"
            ),
        )
    p_build.set_defaults(func=build)

    p_show = sub.add_parser("show", help="print a plan")
    p_show.add_argument("plan")
    p_show.set_defaults(func=show)

    p_verify = sub.add_parser("verify", help="compare a plan's version triangle with this machine")
    p_verify.add_argument("plan")
    p_verify.set_defaults(func=verify)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
