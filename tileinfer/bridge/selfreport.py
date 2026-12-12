"""Deterministic one-line self-report: what was asked for, what is actually installed.

Why this file exists: three env-gated features shipped, two of them had no install path at
all in a normal service run.  The service came up healthy, emitted tokens and said nothing, so
"the switch is on" and "the switch did nothing" looked identical from outside.  Performance
work that cannot be seen failing is indistinguishable from performance work that is absent.

Contract:

* **one line per process**, always, and every known feature is always in it - a missing column
  is itself a bug, so the report never filters;
* the line is ``[tileinfer] pid=<pid> rank=<rank> features <name>=<status>(<short reason>) ...``
  and it is built from state the feature itself publishes (no inference from env alone);
* ``<status>`` is one of ``installed`` / ``requested-but-not-installed`` / ``not-requested``
  (a feature that produced no state at all renders as ``missing`` - itself a bug, never a
  silently dropped column);
* every feature with ``requested=1`` and ``installed=0`` still gets its **own extra WARNING**
  line carrying the full reason (not an ERROR: the vendor path is correct and the service must
  keep running);
* rows are **never de-duplicated across processes**: collapsing four ranks into one line once
  hid a real "this rank never installed" bug.  Every process prints its own pid/rank.

``rank`` comes from the environment, then from ``torch.distributed``; when neither is available
it is ``-1`` and the report says so instead of raising.

Every query is wrapped: a diagnostic must never break a start-up.
"""

from __future__ import annotations

import importlib
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger("tileinfer.bridge")

_TRUE = {"1", "true", "yes", "on"}

#: The features this report is contracted to name on every line, in this order.  ``hc_combine``
#: (P7) and ``sampler_topk`` are opt-in: an opt-in feature is exactly the kind whose
#: "the switch is on and nothing happened" failure must be visible.
KNOWN_FEATURES = (
    "hc_mix",
    "gbsa_compress",
    "gbsa_store",
    "moe_down",
    "hc_combine",
    "sampler_topk",
)

STATUS_INSTALLED = "installed"
STATUS_REQUESTED_NOT_INSTALLED = "requested-but-not-installed"
STATUS_NOT_REQUESTED = "not-requested"
STATUS_MISSING = "missing"

#: Rank environment variables, most specific first.  ``LOCAL_RANK`` is a node-local index but
#: it is still the right number for "which process is this" when nothing better exists.
_RANK_ENVS = (
    "TILEINFER_RANK",
    "RANK",
    "LOCAL_RANK",
    "OMPI_COMM_WORLD_RANK",
    "SLURM_PROCID",
)


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def _tiling_label(v: Any) -> str:
    """``on``/``off`` for the H1 down-tiling switch; ``?`` when the state did not say."""
    if v is None:
        return "?"
    return "on" if int(v) else "off"


def _block(module: str, state_fn: str = "state") -> Dict[str, Any]:
    """Read one feature's own state; never raise."""
    try:
        mod = importlib.import_module(module)
        state = getattr(mod, state_fn)()
        if not isinstance(state, dict):
            return {"installed": False, "reason": f"{module}.{state_fn}() returned {type(state).__name__}"}
        return state
    except Exception as exc:  # noqa: BLE001 - a missing module is a reportable state
        return {"installed": False, "reason": f"{module} unavailable: {type(exc).__name__}: {exc}"}


def current_rank() -> int:
    """Best-effort rank of *this* process; ``-1`` when nothing can say.  Never raises."""
    for name in _RANK_ENVS:
        raw = os.environ.get(name, "").strip()
        if not raw:
            continue
        try:
            return int(raw)
        except ValueError:
            continue
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:  # noqa: BLE001 - a diagnostic must never break a start-up
        pass
    return -1


def feature_states() -> List[Dict[str, Any]]:
    """One record per feature: ``{feature, requested, installed, reason, env, state}``.

    ``requested`` is what the configuration asked for, ``installed`` is what the feature says
    it actually did - the pair is the whole point, because a switch that is on while nothing is
    installed is exactly the failure this file was written for.
    """
    rows: List[Dict[str, Any]] = []

    def add(feature: str, env: str, requested: bool, installed: bool, reason: str,
            state: Dict[str, Any]) -> None:
        rows.append(
            {
                "feature": feature,
                "env": env,
                "requested": bool(requested),
                "installed": bool(installed),
                "reason": reason or "ok",
                "state": state,
            }
        )

    # hc_mix has no enable switch: it is installed by the plan when the plan selects it, and
    # its own mode says whether the patched path is the one in use.
    hc = _block("tileinfer.bridge.qwen4_hc")
    hc_mode = str(hc.get("mode") or "vendor")
    hc_patched = bool(hc.get("patched"))
    # ``mode=auto`` is the module's default and does not mean "asked for": the request is
    # either an explicit non-auto mode (env) or the module actually being patched.  Otherwise
    # a normal all-vendor plan would print a WARNING on every start, which is how a warning
    # stops being read.
    add(
        "hc_mix",
        "TILEINFER_QWEN4_HC_MIX",
        requested=hc_patched or hc_mode not in ("auto", "vendor"),
        installed=hc_patched,
        reason=(
            f"mode={hc_mode}; down_tiling={_tiling_label(hc.get('down_tiling'))}"
            if hc_patched
            else f"mode={hc_mode}; hc.mix not selected by this plan"
        ),
        state=hc,
    )

    gb = _block("tileinfer.bridge.qwen4_gbsa")
    gb_installed = bool(gb.get("installed"))
    add(
        "gbsa_compress",
        "TILEINFER_QWEN4_GBSA_COMPRESS",
        requested=_truthy("TILEINFER_QWEN4_GBSA_COMPRESS"),
        installed=gb_installed,
        reason=str(gb.get("reason") or ("ok" if gb_installed else "not installed")),
        state=gb,
    )
    store = _block("tileinfer.bridge.qwen4_gbsa", "store_metrics")
    store_installed = bool(store.get("installed"))
    add(
        "gbsa_store",
        "TILEINFER_QWEN4_GBSA_STORE",
        requested=_truthy("TILEINFER_QWEN4_GBSA_STORE"),
        installed=store_installed,
        reason=(
            "ok"
            if store_installed
            else str(store.get("reason") or "not installed (store pair still two launches)")
        ),
        state=store,
    )
    cs = _block("tileinfer.bridge.qwen4_gbsa", "compress_store_metrics")
    cs_installed = bool(cs.get("installed"))
    add(
        "gbsa_compress_store",
        "TILEINFER_QWEN4_GBSA_COMPRESS_STORE",
        requested=_truthy("TILEINFER_QWEN4_GBSA_COMPRESS_STORE"),
        installed=cs_installed,
        reason=str(cs.get("reason") or ("ok" if cs_installed else "not installed")),
        state=cs,
    )
    union = _block("tileinfer.bridge.qwen4_gbsa_union")
    union_installed = bool(union.get("installed"))
    add(
        "gbsa_union",
        "TILEINFER_QWEN4_GBSA_UNION_FUSE",
        requested=_truthy("TILEINFER_QWEN4_GBSA_UNION_FUSE"),
        installed=union_installed,
        reason=str(union.get("reason") or ("ok" if union_installed else "not installed")),
        state=union,
    )

    md = _block("tileinfer.bridge.qwen4_moe_down")
    md_installed = bool(md.get("installed"))
    add(
        "moe_down",
        "TILEINFER_QWEN4_MOE_DOWN",
        requested=_truthy("TILEINFER_QWEN4_MOE_DOWN"),
        installed=md_installed,
        reason=str(md.get("reason") or ("ok" if md_installed else "not installed")),
        state=md,
    )

    hcc = _block("tileinfer.bridge.qwen4_hc_combine")
    hcc_installed = bool(hcc.get("installed"))
    add(
        "hc_combine",
        "TILEINFER_QWEN4_HC_COMBINE",
        requested=_truthy("TILEINFER_QWEN4_HC_COMBINE"),
        installed=hcc_installed,
        reason=str(hcc.get("reason") or ("ok" if hcc_installed else "not installed")),
        state=hcc,
    )

    sm = _block("tileinfer.bridge.qwen4_sampler")
    sm_installed = bool(sm.get("installed"))
    add(
        "sampler_topk",
        "TILEINFER_QWEN4_SAMPLER_TOPK",
        requested=_truthy("TILEINFER_QWEN4_SAMPLER_TOPK"),
        installed=sm_installed,
        reason=str(sm.get("reason") or ("ok" if sm_installed else "not installed")),
        state=sm,
    )
    return rows


def status_for(row: Dict[str, Any]) -> str:
    """``installed`` / ``requested-but-not-installed`` / ``not-requested``."""
    if row.get("installed"):
        return STATUS_INSTALLED
    if row.get("missing"):
        return STATUS_MISSING
    if row.get("requested"):
        return STATUS_REQUESTED_NOT_INSTALLED
    return STATUS_NOT_REQUESTED


def short_reason(reason: Any, limit: int = 72) -> str:
    """One-line, length-bounded reason for the summary line.  The WARNING keeps the full text."""
    text = " ".join(str(reason or "ok").split()) or "ok"
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "\u2026"
    return text


def token_for(row: Dict[str, Any]) -> str:
    """``name=status(short reason)`` - the per-feature column of the process line."""
    return f"{row['feature']}={status_for(row)}({short_reason(row.get('reason'))})"


def report_line(
    rows: Optional[List[Dict[str, Any]]] = None,
    *,
    pid: Optional[int] = None,
    rank: Optional[int] = None,
) -> str:
    """Render the one-line, all-features report for this process.

    Missing features are *not* dropped: a known feature absent from ``rows`` is rendered as
    ``name=missing(no state reported)`` so the gap stays visible on the line.  This function
    is pure rendering - it never raises on odd input.
    """
    try:
        rows = feature_states() if rows is None else list(rows)
    except Exception as exc:  # noqa: BLE001 - rendering must not break a start-up
        rows = [{"feature": name, "requested": False, "installed": False,
                 "reason": f"feature_states() failed: {type(exc).__name__}: {exc}"}
                for name in KNOWN_FEATURES]

    pid = os.getpid() if pid is None else int(pid)
    rank = current_rank() if rank is None else int(rank)

    positions: Dict[str, int] = {}
    ordered: List[Dict[str, Any]] = []
    for row in rows:
        try:
            name = str(row["feature"])
        except Exception:  # noqa: BLE001 - a malformed record is itself reportable
            continue
        if name in positions:  # last one wins, but never drop the name
            ordered[positions[name]] = row
        else:
            positions[name] = len(ordered)
            ordered.append(row)
    for name in KNOWN_FEATURES:
        if name not in positions:
            ordered.append(
                {"feature": name, "requested": False, "installed": False,
                 "missing": True, "reason": "no state reported"}
            )

    columns = " ".join(token_for(row) for row in ordered)
    return f"[tileinfer] pid={pid} rank={rank} features {columns}"


def warning_line(row: Dict[str, Any], *, pid: int, rank: int) -> str:
    """The extra, per-feature WARNING line: full reason, no truncation."""
    return (
        f"[tileinfer] pid={pid} rank={rank} feature={row['feature']} "
        f"env={row.get('env', '')} requested={int(bool(row.get('requested')))} "
        f"installed={int(bool(row.get('installed')))} reason={row.get('reason', '')}"
    )


def log_feature_report(*, stream: bool = True, pid: Optional[int] = None,
                       rank: Optional[int] = None) -> List[Dict[str, Any]]:
    """Emit one INFO summary line, plus one WARNING per requested-but-not-installed feature.

    ``stream=True`` also writes the lines to stderr: the plugin entry can run before vLLM
    installs its logging handlers (the API-server path does), which drops the records.  The
    stderr line is the observability contract, the log record is for the log file.
    """
    import sys

    rows = feature_states()
    pid = os.getpid() if pid is None else int(pid)
    rank = current_rank() if rank is None else int(rank)

    text = report_line(rows, pid=pid, rank=rank)
    logger.info("%s", text)
    if stream:
        try:
            print(text, file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001 - a closed stderr must not fail start-up
            pass

    for row in rows:
        if not (row.get("requested") and not row.get("installed")):
            continue
        warn = warning_line(row, pid=pid, rank=rank)
        logger.warning(
            "%s  <-- WARNING: env asks for this feature but it is NOT installed; "
            "the vendor path is running",
            warn,
        )
        if stream:
            try:
                print(warn, file=sys.stderr, flush=True)
            except Exception:  # noqa: BLE001 - a closed stderr must not fail start-up
                pass
    return rows


__all__ = [
    "KNOWN_FEATURES",
    "current_rank",
    "feature_states",
    "log_feature_report",
    "report_line",
    "short_reason",
    "status_for",
    "token_for",
    "warning_line",
]
