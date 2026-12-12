#!/usr/bin/env python3
"""Fail-closed content check for the TileInfer plan ``start_qwen4.sh`` is about to bake in.

Why this exists
---------------
The plan CLI exits **2** both for the expected "bring-up plan, NOT SERVABLE" verdict *and* for a
broken environment.  R36 measured the second case: with ``vllm_ascend`` unimportable the CLI
still writes a plan (``plan_id=a551c8cb…``, ``selections=1``, every row vendor) and exits 2, so
the start script accepted it, served the vendor path and still logged a ``plan_id`` — the exact
"looks fine, runs the baseline" failure mode this round is removing.

The check therefore looks at the *content*, not the exit code:

* ``selections`` must reach the known-good count (9; the ``56d941de3af8102f`` plan);
* at least one ``mix.hc`` selection must be ours: ``tileinfer.qwen4_hc_mix``.

That is the JSON form of ``bridge/autostart.requires_layer`` (a plan the vendor alone cannot
satisfy).  A weak plan is **rejected**: the caller must not start.  ``TILEINFER_ALLOW_WEAK_PLAN=1``
is the one explicit escape hatch, for someone who really means to start a degraded plan.

Exit codes: 0 = accepted (or escaped), 1 = unreadable/invalid plan, 2 = weak plan rejected.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, List

#: The historical good plan (``raw/serve.plan.json``, ``56d941de3af8102f``) has nine rows; a
#: degraded one (vendor import failed) has one.  It became **ten** in R103: Qwen4's declaration
#: now requires ``step.prep.qsa`` as well, and every required capability produces exactly one row
#: in a bring-up plan.  Keeping this at nine would let a plan that lost one row pass.  Override
#: for a legitimately different model with ``TILEINFER_EXPECT_SELECTIONS``.
#:
#: It stays ten when the plan opts into the optional ``spec.mtp`` (that adds an eleventh row):
#: the check is a **minimum**, because an optional capability is a decision the operator makes,
#: not a capability the model needs.  Requiring eleven would make a legitimate default-off plan
#: unstartable, and requiring ten-with-a-constraint would duplicate ``decide`` here.
EXPECTED_SELECTIONS = 10
#: The capability the Qwen4 bring-up exists to select, and the provider that must serve it.
REQUIRED_CAPABILITY = "mix.hc"
REQUIRED_PROVIDER = "tileinfer.qwen4_hc_mix"

ENV_EXPECT = "TILEINFER_EXPECT_SELECTIONS"
ENV_ALLOW = "TILEINFER_ALLOW_WEAK_PLAN"


def _expected() -> int:
    raw = os.environ.get(ENV_EXPECT)
    if raw is None or not raw.strip():
        return EXPECTED_SELECTIONS
    try:
        value = int(raw)
    except ValueError:
        print(f"plan check: {ENV_EXPECT}={raw!r} is not an integer", file=sys.stderr)
        raise SystemExit(1)
    if value < 1:
        print(f"plan check: {ENV_EXPECT} must be >= 1, got {value}", file=sys.stderr)
        raise SystemExit(1)
    return value


def check(plan: Any, expected: int) -> List[str]:
    """Return the reasons the plan is too weak to start; empty means accepted."""
    if not isinstance(plan, dict):
        return ["plan is not a JSON object"]
    selections = plan.get("selections")
    if not isinstance(selections, list):
        selections = []
    rows = [row for row in selections if isinstance(row, dict)]
    problems = []
    if len(rows) < expected:
        problems.append(f"selections={len(rows)} < expected {expected}")
    ours = [
        row for row in rows
        if row.get("capability") == REQUIRED_CAPABILITY
        and row.get("provider") == REQUIRED_PROVIDER
        and row.get("source") != "vendor"
    ]
    if not ours:
        problems.append(
            f"no {REQUIRED_CAPABILITY} -> {REQUIRED_PROVIDER} selection "
            f"(requires_layer is false: the vendor path would serve)")
    return problems


#: The only switch that actually makes an arm vendor: ``install()`` returns before any
#: ``arm()``/bring-up hook runs (``tileinfer/bridge/install.py:48,143-146``), so the plan is
#: never even read.  Unsetting ``TILEINFER_PLAN`` is *not* enough -- ``start_qwen4.sh:68-84``
#: builds a plan of its own, byte-identical to the default combination (same
#: ``plan_id=9126628fda14f7e5``), and plan decisions do not gate every seam anyway, so a
#: vendor plan with the bridge installed still serves our kernels.  R99/R105/R108's "vendor
#: baselines" were contaminated exactly this way.
VENDOR_ENV = "TILEINFER_V3"
OURS_MARKERS = ("tileinfer.",)


def check_vendor_arm(plan: Any, env: Optional[dict] = None) -> List[str]:
    """Problems that would make a supposedly-vendor arm secretly serve our kernels."""
    env = os.environ if env is None else env
    problems: List[str] = []
    value = env.get(VENDOR_ENV)
    if value is None or str(value).strip().lower() not in {"0", "false", "off", "no"}:
        problems.append(
            f"{VENDOR_ENV} is {value!r}: the bridge will install, so this arm is not vendor "
            f"(set {VENDOR_ENV}=0; unsetting TILEINFER_PLAN does not disable the bridge)"
        )
    selections = plan.get("selections") if isinstance(plan, dict) else None
    for row in selections or []:
        provider = str(row.get("provider", "")) if isinstance(row, dict) else ""
        if any(provider.startswith(marker) for marker in OURS_MARKERS):
            problems.append(f"selection names our provider {provider!r} in a vendor arm")
    return problems


def main(argv: List[str]) -> int:
    args = list(argv[1:])
    require_vendor = "--require-vendor" in args
    if require_vendor:
        args.remove("--require-vendor")
    if len(args) != 1:
        print(f"usage: {argv[0]} [--require-vendor] <plan.json>", file=sys.stderr)
        return 1
    path = args[0]
    try:
        with open(path, encoding="utf-8") as handle:
            plan = json.load(handle)
    except OSError as exc:
        print(f"plan check: cannot read {path}: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"plan check: {path} is not valid JSON: {exc}", file=sys.stderr)
        return 1

    if require_vendor:
        vendor_problems = check_vendor_arm(plan)
        if vendor_problems:
            print("tileinfer plan check: NOT A VENDOR ARM -- "
                  + "; ".join(vendor_problems), file=sys.stderr)
            return 3
        print(f"tileinfer plan check: ok vendor arm ({VENDOR_ENV}=0, no our-selections)")
        return 0

    expected = _expected()
    problems = check(plan, expected)
    plan_id = plan.get("plan_id", "?") if isinstance(plan, dict) else "?"
    selections = plan.get("selections") if isinstance(plan, dict) else None
    count = len(selections) if isinstance(selections, list) else 0

    if not problems:
        print(f"tileinfer plan check: ok plan_id={plan_id} selections={count} "
              f"(expected >= {expected}, {REQUIRED_CAPABILITY} -> {REQUIRED_PROVIDER})")
        return 0

    if os.environ.get(ENV_ALLOW) == "1":
        print(f"tileinfer plan check: BYPASSED by {ENV_ALLOW}=1 for a weak plan "
              f"plan_id={plan_id} selections={count} (expected >= {expected}); "
              f"reason: {'; '.join(problems)}", file=sys.stderr)
        return 0

    print(f"tileinfer plan check: REJECTED weak plan {path}", file=sys.stderr)
    print(f"  plan_id:               {plan_id}", file=sys.stderr)
    print(f"  selections:            {count}   (expected >= {expected})", file=sys.stderr)
    print(f"  required selection:    {REQUIRED_CAPABILITY} -> {REQUIRED_PROVIDER}",
          file=sys.stderr)
    for problem in problems:
        print(f"  reason:                {problem}", file=sys.stderr)
    print(f"  expected:              selections >= {expected} and a non-vendor "
          f"{REQUIRED_CAPABILITY} -> {REQUIRED_PROVIDER} row", file=sys.stderr)
    print(f"  refusing to start (fail-closed).  {ENV_ALLOW}=1 is the explicit escape hatch.",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
