"""A/B arm: the two zero-fills in the c=1 decode step that are dead by construction.

Audit: ``docs/topics/step_ledger.md`` (Part A) proves, per call site, which of the
85 ``InplaceZero`` / ``InplaceCopy`` / ``InplaceCast`` invocations per step are waste and which are
load-bearing.  Plan and decision rule: ``docs/topics/step_ledger.md`` (Part C).
This module is the *only* code change of that investigation; it removes exactly the two zero-fills
that survived the proof:

======================  =====  ==================================================================
``gdn.core_attn_out``   30     ``torch.zeros`` for the GDN core-attention output, immediately
                               overwritten by ``qwen_gdn_attention_core`` for every row it will
                               ever be read at (``core_attn_out[:num_actual_tokens] = X``)
``qsa.output``          10     ``output.zero_()`` before GBSA/`fia_short`, which write every row
                               whenever the buffer has no graph-padding rows
======================  =====  ==================================================================

Why a switch and not a default flip: the two sites together are **0.077 ms/step of exclusive device
time** by the profiled per-call means (``sum = 30 x 1.990 us + 10 x 1.703 us = 76.72 us``, trace
``.work/qwen4/vs_vendor/json/dedup_ours_w0_decode.csv``).  That is 3.8x the c=1 A/A noise of
0.02 ms, so it is measurable - but ``docs/development-rules.md`` §0.3 makes a default flip require
product-level firing proof on a card (protocol P9), and the design doc pre-registers a 0.10 ms gate
on the measured Delta that has not been run.  Until it has, this is an A/B arm whose ``delete_when``
is recorded in ``compat_hooks.HOOKS``.

The decision has to be taken where Python still runs on **every** step, never at trace time.  The
first iteration put the GDN predicate in the traced ``forward`` and it was baked there: dynamo
evaluated it against the profiling dummy batch (``EWTRACE rows=8192 covers=False
compiling=True``) and vLLM's ``DynamicShapesType.BACKED`` deliberately drops shape guards, so the
``rows>=2`` graph served the 1-token decode for ever (30 ``ZerosLike`` stayed).  The landing point
is the one the split already points at:

GDN - ``_forward_core`` is the body of ``vllm::qwen_gdn_attention_core``, a default *splitting* op
(``vllm/config/compilation.py``), so its Python body runs **eagerly at replay** with the live
metadata.  The arm therefore moves the fill there:

* ``forward`` allocates ``torch.empty`` in the graph - no fill kernel, nothing to bake;
* the ``_forward_core`` **prologue** zeroes ``core_attn_out[num_actual_tokens:]`` when the merge
  will cover only that prefix.  It must run **before** the merge: the merge writes rows and may
  read a neighbour row, and a graph-pool residual there would be a wrong answer, not a slow one;
* both of the vendor's early returns - ``attn_metadata is None`` (V1 profile run) and ``prefix not
  in attn_metadata`` (MRV2 profiling) - zero the **whole** buffer first, so an early return can
  never hand unwritten rows to the consumer.

QSA keeps the eager-body predicate it already had: ``output.shape[0] == num_tokens`` (no padding
rows).  Each row then belongs to a request with at least one token, and both backends cover every
such row - GBSA writes ``output[:num_tokens]``, and the ``fia_short`` loop assigns ``output[_rows]``
for every request whose ``_rows`` is non-empty (which it is, by construction).

Fail-closed rule: the allocation is only switched to ``torch.empty`` once the ``_forward_core``
patch is *proven* to sit on the executed class (binding by ``__code__`` identity, like the forward
copy, plus adoption at layer construction).  If it cannot be proven, ``forward`` keeps the
vendor's ``torch.zeros`` and the reason is counted (``gdn_zeros_kept`` / ``gdn_core_ok=false`` in
the metrics block), so "armed and never fired" is never confused with "armed and safe".  Neither
shim reads a device value and neither does a device-to-host copy, so both stay outside the
graph-capture hazard the vendor comments warn about.

Env
---
Default **on** since the landing gate (``docs/topics/step_ledger.md`` §5 "落地记录"): the kernel
count 42 -> 2 is proven, and the P7 fixed-answer set is bitwise identical between the off and on
arms.  ``TILEINFER_QWEN4_ELEMENT_WASTE=0`` (or ``false``/``no``/``off``) installs nothing and
leaves every vendor byte in place; an unset or unrecognized value installs both patches.
``TILEINFER_DISABLE_QWEN4_ELEMENT_WASTE=1``
    the rollback arm, and it **wins** over the enable var, so an experiment cannot be left armed by
    an inherited environment.

Both switches are read once, at ``install()``; nothing on the trace surface touches ``os.environ``.

Counters
--------
``zeros_skipped`` / ``zeros_kept`` / ``gdn_zeros_kept`` / ``gdn_tail_zeroed`` /
``gdn_tail_full`` / ``gdn_tail_unprovable`` / ``qsa_zeros_skipped`` / ``qsa_zeros_kept`` are
incremented **only in eager**.  The allocation shim runs at trace time, where a counter mutation
would be a graph break, so its increments are skipped (``torch.compiler.is_compiling()`` is
constant-folded) exactly as ``bridge/qwen4_moe_finalize.py`` does for its static declines.  The op
body does run eagerly at replay, so its three counters are real per-step liveness evidence.  The
falsifier is still the profiler's kernel count (``[1,16,128] ZerosLike`` 30 -> 0); the counters
exist so that ``--enforce-eager`` and the CPU tests can tell "armed and fired" from "armed and
never reached".

GDN binding
-----------
``patch_qwen3_5`` copies ``AscendGatedDeltaNetAttention.forward`` **and**
``AscendGatedDeltaNetAttention._forward_core`` onto ``QwenGatedDeltaNetAttention``: the *executed*
class is the Qwen one, and a patch left on the Ascend class alone is installed on a class nothing
calls (measured A1: ``sites=2`` but the GDN ``ZerosLike`` count did not move).  The copy is a
**function-object assignment**, so its discriminator is ``__code__`` identity - never a class
name.  Install therefore scans ``sys.modules`` for every class holding a ``forward`` (and the same
for ``_forward_core``) with the pristine code object and rebinds all of them
(``gdn_candidates`` / ``gdn_adopted``); a copy the vendor makes *later* is caught at the first
layer construction, which is the one point reached before any forward (``gdn_late_adopt`` /
``gdn_core_late_adopt``).  ``gdn_binding`` / ``gdn_core_binding`` are the canonical Qwen class's
status, and a ``not-adopted`` (or ``skipped``) binding with no adoption is surfaced as
``GATE-NEVER-FIRED`` in the self-report.

Measured outcome, 2026-12-11 - iteration 1 (``docs/topics/step_ledger.md`` Part C falsifier)
-------------------------------------------------------------------------------------------
The forward-binding fix worked and was *not* what failed.  Per-worker metrics from a real B run
read ``gdn_binding=adopted`` and the construction line reads ``QwenGatedDeltaNetAttention ...
forward_patched=True``; the QSA half of the arm fired (``[1,8,256] 10.00 -> 0.00`` per step,
``qsa_zeros_skipped`` counted in the worker).

The GDN half did **not** fire, and the reason was upstream of this module: ``forward`` is inside
the compiled region, so its ``if`` was evaluated once, at trace time, against the *profiling*
dummy batch - ``EWTRACE`` reported ``rows=8192 covers=False compiling=True`` for layer 0 - and
the result was baked into the graph.  vLLM compiles with ``DynamicShapesType.BACKED``, which
deliberately drops shape guards, so the ``>=2``-token graph was replayed for the 1-token decode
step instead of being retraced at ``rows == 1`` (``[1,16,128]`` allocation, still 30
``ZerosLike``/step).

Iteration 2 (this file): the fill moved into the ``_forward_core`` prologue (``torch.empty`` in the
graph, ``core_attn_out[actual:]`` zeroed in the eager op body, both early returns covered), so the
decision is taken by replayed Python with live metadata.  Plan id ``9126628fda14f7e5``.
"""

from __future__ import annotations

import os
import sys
import textwrap
from typing import Any, Dict, Optional, Tuple

import torch

#: Enable switch.  ``on`` by default since the landing gate; rollback is the disable var.
_ENV = "TILEINFER_QWEN4_ELEMENT_WASTE"
#: Rollback arm; wins over ``_ENV``.
_DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_ELEMENT_WASTE"

_TRUE = {"1", "true", "yes", "on"}
#: Explicit off values; anything else (including unset) leaves the shipped default on.
_FALSE = {"0", "false", "no", "off", "disable", "disabled"}

_ENABLED = False
_INSTALLED = False
_INSTALLED_WHERE: Tuple[str, ...] = ()
_REPORT: Dict[str, Any] = {}
#: ``key -> (owner, attribute, original)``.  A key may name a *binding* rather than a source site:
#: the vendor copies the Ascend forward onto the Qwen class, and a stand-down has to give every
#: binding back or the report would say "off" while an executed class still points at a patch.
_ORIG: Dict[str, Any] = {}
#: ``[(owner, original_init)]`` for the late-adoption hook (model construction only).
_INIT_ORIG: list = []
#: The patched forward, kept so the late-adoption hook can rebind a copy made after install.
_PATCHED_FORWARD = None
#: The patched core method, kept for the same reason (the vendor copies it in the same pass).
_PATCHED_CORE = None
#: Fail-closed gate for the allocation: True only once the executed class is proven to run *our*
#: ``_forward_core`` (the body that zeroes the unwritten rows).  While it is False the allocation
#: stays ``torch.zeros`` - the vendor's guarantee, at the vendor's cost.
_GDN_CORE_OK = False

#: Eager-only counters (see the module docstring: under ``torch.compile`` these stay at 0).
_COUNTERS = {
    "zeros_skipped": 0,
    "zeros_kept": 0,
    #: GDN allocations served as ``torch.empty`` (the core patch is proven) vs kept as zeros.
    "gdn_zeros_kept": 0,
    #: The op body's three outcomes: a padded step zeroed its tail, an early return zeroed the
    #: whole buffer, and an unproven row count fell back to zeroing everything.
    "gdn_tail_zeroed": 0,
    "gdn_tail_full": 0,
    "gdn_tail_unprovable": 0,
    "qsa_zeros_skipped": 0,
    "qsa_zeros_kept": 0,
    #: How often a layer *construction* had to adopt a ``forward`` (and ``_forward_core``) the
    #: vendor copied after us.  One per late copy is the design target; the guard is a single
    #: ``getattr`` on the fast path.
    "gdn_late_adopt": 0,
    "gdn_core_late_adopt": 0,
}

#: ``vllm_ascend.attention.gdn``: the class that owns ``forward``, and the anchor inside it.
#: The class is copied onto ``QwenGatedDeltaNetAttention`` by ``patch_qwen3_5`` (see ``_install``).
_GDN_MODULE = "vllm_ascend.attention.gdn"
_GDN_CLASS = "AscendGatedDeltaNetAttention"
_GDN_METHOD = "forward"
_GDN_ANCHOR = "core_attn_out = torch.zeros("
_GDN_GUARD = "num_v_heads"
_GDN_SHIM = "_tileinfer_core_attn_out"

#: The second patched method: the *body* of the splitting op, which runs eagerly at replay.
#: ``_forward_core`` writes ``core_attn_out[:num_actual_tokens]`` in every merge branch, so the
#: rows past that prefix are the only ones the fill has to cover.
_GDN_CORE_METHOD = "_forward_core"
_GDN_CORE_SHIM = "_tileinfer_gdn_zero_unwritten"
#: The two early returns that hand the buffer on without merging, and the guard line above each.
_GDN_CORE_NONE_GUARD = "if attn_metadata is None:"
_GDN_CORE_PREFIX_GUARD = "if head_sharded_pcp and self.prefix not in attn_metadata:"
#: The prologue line the tail zero is inserted after; it is also what the merge uses.
_GDN_CORE_ROWS_LINE = "num_actual_tokens = attn_metadata.num_actual_tokens"
#: Every merge branch writes this slice; its presence *after* the prologue is the structural proof
#: that the tail zero precedes the merge.
_GDN_CORE_MERGE = "core_attn_out[:num_actual_tokens]"

#: The class the *vendor* copies the Ascend forward onto, and the module it lives in.  This is the
#: executed class for Qwen3.5/Next-family models; ``gdn_binding`` reports its state by name.
_GDN_EXEC_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_GDN_EXEC_CLASS = "QwenGatedDeltaNetAttention"
#: ``patch_qwen3_5`` is the module that performs the copy.  Its presence in ``sys.modules`` at
#: install time proves the copy already happened, which is what turns "no candidate yet" into the
#: hard ``not-adopted`` verdict instead of the honest "pending".
_GDN_COPY_MODULE = "vllm_ascend.patch.worker.patch_qwen3_5"

#: Install/late-adopt bookkeeping, published verbatim in ``metrics()``.  The blank map is the
#: single source of truth so install / uninstall / reset cannot drift apart.
_GDN_STATE_BLANKS: Dict[str, Any] = {
    "gdn_candidates": 0,
    "gdn_adopted": 0,
    "late_checked": 0,
    "late_seen": "",
    "late_miss": "",
    "pristine_code": None,
    #: the same three facts for ``_forward_core``; ``gdn_core_ok`` mirrors :data:`_GDN_CORE_OK`
    #: and is the single number an operator should read when the GDN ``ZerosLike`` does not move.
    "gdn_core_candidates": 0,
    "gdn_core_adopted": 0,
    "core_late_checked": 0,
    "core_late_seen": "",
    "core_late_miss": "",
    "core_pristine_code": None,
    "build_logged": 0,
}
_GDN_STATE: Dict[str, Any] = dict(_GDN_STATE_BLANKS)

#: ``vllm_ascend.models.qwen4_exp.qsa``: the Ascend QSA owner's dispatch method.
_QSA_MODULE = "vllm_ascend.models.qwen4_exp.qsa"
_QSA_CLASS = "AscendQSAImpl"
_QSA_METHOD = "_dispatch_qsa"
_QSA_ANCHOR = "output.zero_()"
#: The line that must precede it: the shim is handed the very ``num_tokens`` the vendor computed.
_QSA_PRECEDES = "num_tokens = attn_metadata.num_actual_tokens"
_QSA_SHIM = "_tileinfer_qsa_output_zero"


def configure_from_env() -> Dict[str, Any]:
    """Read both switches **once**.  Returns what was read, for the install record."""
    raw = (os.environ.get(_ENV) or "").strip().lower()
    disabled = (os.environ.get(_DISABLE_ENV) or "").strip().lower() in _TRUE
    # Default on: only an explicit off value turns the arm off (an unrecognized value is still
    # the shipped default, not a typo that silently disables a landed optimization).
    requested = raw not in _FALSE
    return {
        "requested": requested and not disabled,
        "env_value": raw,
        "disabled_by": _DISABLE_ENV if disabled else "",
    }


def enabled() -> bool:
    return _ENABLED


def _note(counter: str) -> None:
    """Increment one counter unless this is the trace face (a graph break costs a recompile)."""
    try:
        if torch.compiler.is_compiling():
            return
    except Exception:  # noqa: BLE001 - an older torch must not break the vendor path
        return
    _COUNTERS[counter] = _COUNTERS.get(counter, 0) + 1


# --------------------------------------------------------------------------- #
# shim 1: the GDN core-attention output buffer
# --------------------------------------------------------------------------- #
def covers_whole_buffer(step, rows: int) -> bool:
    """Pure predicate: does this step's GDN merge write **every** row of the buffer?

    The whole proof is one observation about ``gdn.py``: *all three* merge branches at the end of
    ``_forward_core`` write the same slice - ``core_attn_out[:num_actual_tokens] = ...`` for the
    spec/non-spec merge, the spec-only merge and the plain decode merge alike - and nothing ever
    writes a row past ``num_actual_tokens``.  The consumer (``forward``, line 606) then reshapes
    the *whole* buffer, tail included.  So the zero is dead exactly when

        ``num_actual_tokens == num_tokens``

    and for no other reason: prefill, spec decode and plain decode all reduce to it.  An earlier
    draft also required ``num_prefills == 0`` and ``spec_decode_metadata is None``; the trace that
    motivates the arm (``dedup_ours_w0_decode.csv``, 30 x ``[1,16,128]`` zeros per step) runs with
    the MTP sampler active, so those extra conditions would have held the arm at zero gain while
    the buffer was in fact fully covered - a guard that is not part of the proof is a way to lose
    the experiment silently, not a safety net.

    The two early returns in ``_forward_core`` (``attn_metadata is None`` on a V1 profile run, and
    a PCP metadata miss) are covered *outside* this predicate: both mean the step cannot be looked
    up from the forward context at all, and :func:`_gdn_zero_unwritten` zeroes the whole buffer
    then.  This predicate is kept as the readable statement of the merge property the op-body fill
    relies on (and the CPU tests pin its truth table); the runtime decision is no longer taken
    from it, because that decision has to run at replay, not at trace.
    """
    if step is None:
        return False
    try:
        num_actual = int(getattr(step, "num_actual_tokens", -1))
        rows = int(rows)
    except Exception:  # noqa: BLE001 - a symbolic/absent count cannot be proven
        return False
    return num_actual > 0 and num_actual == rows


#: Diagnostic switch for the first calls through the eager op body (NOT for measurement runs).
#: A line here is the direct proof that the *body* - not the graph - took the decision; without it
#: "the count did not move" is indistinguishable from "the body never ran".
#: Off by default; the name avoids the ``TILEINFER_`` prefix on purpose so an experiment's env
#: scrub cannot silently drop it.
_PROBE_ENV = "EW_PROBE"
_PROBE_LIMIT = 40
_PROBE_N = 0
#: Read once at install (the trace surface never touches ``os.environ``); False unless asked for.
_PROBE_ON = False


def _probe_tail(rows: int, actual, action: str) -> None:
    """One line per probed op-body call: the buffer rows, the live count and the action taken."""
    global _PROBE_N
    if _PROBE_N >= _PROBE_LIMIT:
        return
    _PROBE_N += 1
    try:
        import logging

        try:
            capturing = bool(torch.npu.is_current_stream_capturing())
        except Exception:  # noqa: BLE001
            capturing = None
        logging.getLogger("tileinfer.bridge").warning(
            "EWPROBE pid=%s capturing=%s rows=%s actual=%r action=%s",
            os.getpid(), capturing, rows, actual, action)
    except Exception:  # noqa: BLE001 - a diagnostic must never break a step
        pass


def _core_attn_out(prefix: str, shape, dtype=None, device=None) -> torch.Tensor:
    """The GDN core-attention buffer: ``torch.empty`` once the op-body fill is proven, else zeros.

    Called as ``_tileinfer_core_attn_out(self.prefix, (rows, heads, dim), dtype=..., device=...)``
    from the patched allocation line, i.e. the argument list is the vendor's own, unchanged.

    This function runs at **trace** time, so it must not look at any step metadata - that was the
    iteration-1 bug (the trade was baked against the profiling dummy batch and never re-evaluated
    under ``DynamicShapesType.BACKED``).  The only decision here is the install-time one in
    :data:`_GDN_CORE_OK`, which says the executed class runs the patched ``_forward_core`` - the
    body that zeroes every row the merge will not write.  ``prefix`` is unused beyond diagnostics.
    """
    if _ENABLED and _GDN_CORE_OK:
        _note("zeros_skipped")
        return torch.empty(shape, dtype=dtype, device=device)
    # Fail closed: no proven tail fill means the vendor's zeroed allocation stays, at its cost.
    _note("zeros_kept")
    _note("gdn_zeros_kept")
    return torch.zeros(shape, dtype=dtype, device=device)


def _gdn_zero_unwritten(core_attn_out: torch.Tensor, actual) -> None:
    """Zero every row of ``core_attn_out`` the merge will **not** write.  Runs in the op body.

    Four cases, all fail-closed:

    * ``actual`` not int-able: zero the whole buffer - no proof, so no residual row survives;
    * ``actual <= 0``: zero the whole buffer.  This is the face of the vendor's two early returns
      (``attn_metadata is None`` on a V1 profile run, ``prefix not in attn_metadata`` on MRV2
      profiling), where nothing is merged at all; passing ``0`` is what makes them covered;
    * ``actual < rows``: zero the tail.  It must happen **before** the merge, because a row-wise
      merge may read a neighbour row and a graph-pool residual there is a wrong answer;
    * ``actual >= rows``: every row is merged, so no kernel at all (the 1-token decode case).

    The row count comes from the live metadata of *this* replay, never from a graph being built:
    this function only ever runs inside the splitting op's eager body.
    """
    rows = int(core_attn_out.shape[0])
    try:
        actual = int(actual)
    except Exception:  # noqa: BLE001 - a symbolic count inside the op is "not provable"
        _note("gdn_tail_unprovable")
        if _PROBE_ON:
            _probe_tail(rows, actual, "full-unprovable")
        core_attn_out.zero_()
        return
    if actual <= 0:
        _note("gdn_tail_full")
        if _PROBE_ON:
            _probe_tail(rows, actual, "full-early-return")
        core_attn_out.zero_()
        return
    if actual >= rows:
        if _PROBE_ON:
            _probe_tail(rows, actual, "covered")
        return
    _note("gdn_tail_zeroed")
    if _PROBE_ON:
        _probe_tail(rows, actual, "tail")
    core_attn_out[actual:].zero_()


# --------------------------------------------------------------------------- #
# shim 2: the QSA attention output buffer
# --------------------------------------------------------------------------- #
def qsa_has_no_padding_rows(output_rows, num_tokens) -> bool:
    """Pure predicate: does the QSA output buffer hold real tokens only?

    ``output.shape[0] == num_tokens`` is the whole proof: the buffer is sized to this step's
    token count, so there is no padding row left for the zero to protect.
    """
    try:
        return int(num_tokens) > 0 and int(output_rows) == int(num_tokens)
    except Exception:  # noqa: BLE001 - a symbolic shape cannot be proven
        return False


def _qsa_output_zero(output: torch.Tensor, num_tokens) -> None:
    """Zero the QSA output buffer unless the step has no padding rows to protect.

    ``output.shape[0] == num_tokens`` means every row is a real token row, and every real token row
    is written by exactly one of the two backends (see the module docstring).  Anything else keeps
    the zero, which is what protects the padding rows a replayed graph can leave behind.
    """
    if _ENABLED and qsa_has_no_padding_rows(output.shape[0], num_tokens):
        _note("qsa_zeros_skipped")
        return None
    _note("qsa_zeros_kept")
    return output.zero_()


# --------------------------------------------------------------------------- #
# the three source transforms (pure string functions: the CPU tests pin them)
# --------------------------------------------------------------------------- #
def _patched_gdn_source(src: str) -> Dict[str, Any]:
    """Rename the GDN allocation from ``torch.zeros`` to the shim, keeping every argument."""
    body = textwrap.dedent(src)
    if _GDN_SHIM in body:
        raise RuntimeError(f"{_GDN_METHOD} is already patched")
    count = body.count(_GDN_ANCHOR)
    if count != 1:
        raise RuntimeError(f"expected exactly 1 {_GDN_ANCHOR!r} in {_GDN_METHOD}, found {count}")
    start = body.index(_GDN_ANCHOR)
    end = body.find("\n", start)
    line = body[start:end if end >= 0 else len(body)]
    # Fail closed on a change in *what is allocated*: the proof is about this buffer's shape
    # (rows, num_v_heads // tp_size, head_v_dim) and the merge that fills it.
    tail = body[start:body.find("\n)", start)]
    if _GDN_GUARD not in tail:
        raise RuntimeError(
            f"the allocation after {_GDN_ANCHOR!r} no longer sizes itself from {_GDN_GUARD!r}; "
            "refusing to skip a zero whose buffer changed"
        )
    new_line = line.replace(_GDN_ANCHOR, f"core_attn_out = {_GDN_SHIM}(self.prefix, ")
    out = body[:start] + new_line + body[(end if end >= 0 else len(body)):]
    return {
        "source": out,
        "removed_lines": 1,
        "removed": line + "\n",
        "inserted": new_line + "\n",
        "anchor_line": body[:start].count("\n"),
    }


def _patched_gdn_core_source(src: str) -> Dict[str, Any]:
    """Insert the tail fill into ``_forward_core``: prologue, and both early returns.

    The method is the eager body of ``vllm::qwen_gdn_attention_core``, so the two ``if``s below are
    evaluated at **replay** with live metadata (that is the whole reason this landing point exists).
    The transform therefore has to prove three things about the source it is about to change:

    * both early returns (``attn_metadata is None`` and the MRV2 ``prefix not in attn_metadata``)
      are bare ``return`` statements directly under their guard - they get a whole-buffer fill;
    * the row-count line is unique, and the fill inserted after it precedes every merge;
    * there is no ``return`` between that fill and the merge, so no path can skip it after we
      decided the tail needs zeroing.

    Any drift in one of those is a ``RuntimeError``: nothing is patched and the vendor's zero
    stays (fail closed), rather than a half-covered buffer being handed to the consumer.
    """
    body = textwrap.dedent(src)
    if _GDN_CORE_SHIM in body:
        raise RuntimeError(f"{_GDN_CORE_METHOD} is already patched")
    lines = body.splitlines()
    inserted: list[str] = []

    def _indent(line: str) -> str:
        return line[: len(line) - len(line.lstrip())]

    def fill_before_return(guard: str) -> None:
        hits = [i for i, line in enumerate(lines) if line.strip() == guard]
        if len(hits) != 1:
            raise RuntimeError(
                f"expected exactly 1 {guard!r} in {_GDN_CORE_METHOD}, found {len(hits)}")
        g = hits[0]
        j = g + 1
        while j < len(lines) and (not lines[j].strip() or lines[j].strip().startswith("#")):
            j += 1
        if j >= len(lines) or lines[j].strip() != "return":
            raise RuntimeError(
                f"{guard!r} in {_GDN_CORE_METHOD} does not return directly; refusing to cover "
                "an early path whose body might write the buffer")
        guard_indent, ret_indent = _indent(lines[g]), _indent(lines[j])
        if not ret_indent.startswith(guard_indent + " "):
            raise RuntimeError(
                f"{guard!r}: the return is not nested under the guard; the whole-buffer fill "
                "would be dead code")
        line = f"{ret_indent}{_GDN_CORE_SHIM}(core_attn_out, 0)"
        lines.insert(j, line)
        inserted.append(line)

    fill_before_return(_GDN_CORE_NONE_GUARD)
    fill_before_return(_GDN_CORE_PREFIX_GUARD)

    rows = [i for i, line in enumerate(lines) if line.strip() == _GDN_CORE_ROWS_LINE]
    if len(rows) != 1:
        raise RuntimeError(
            f"expected exactly 1 {_GDN_CORE_ROWS_LINE!r} in {_GDN_CORE_METHOD}, found {len(rows)}")
    r = rows[0]
    prologue = f"{_indent(lines[r])}{_GDN_CORE_SHIM}(core_attn_out, num_actual_tokens)"
    lines.insert(r + 1, prologue)
    inserted.append(prologue)

    merge = [i for i, line in enumerate(lines) if _GDN_CORE_MERGE in line]
    if not merge:
        raise RuntimeError(
            f"{_GDN_CORE_METHOD} no longer writes {_GDN_CORE_MERGE!r}; the tail fill has no "
            "reason to exist")
    if min(merge) < r + 1:
        raise RuntimeError(
            f"{_GDN_CORE_METHOD}: the merge appears before {_GDN_CORE_ROWS_LINE!r}; refusing to "
            "insert a fill that would run after the write it is meant to precede")
    for between in lines[r + 1:]:
        if between.strip() == "return":
            raise RuntimeError(
                f"{_GDN_CORE_METHOD}: a return sits between the tail fill and the merge, so a "
                "step could leave the tail uninitialised")
    return {
        "source": "\n".join(lines) + "\n",
        "removed_lines": 0,
        "removed": "",
        "inserted": "\n".join(inserted) + "\n",
        "anchor_line": r,
    }


def _patched_qsa_source(src: str) -> Dict[str, Any]:
    """Replace the one ``output.zero_()`` statement with the guard shim.

    Indentation is derived from the line itself rather than hard-coded: ``inspect.getsource``
    returns the method at its class indentation, and ``textwrap.dedent`` then removes that common
    prefix, so an anchor written with literal spaces would break on the next refactor.
    """
    body = textwrap.dedent(src)
    if _QSA_SHIM in body:
        raise RuntimeError(f"{_QSA_METHOD} is already patched")
    count = body.count(_QSA_ANCHOR)
    if count != 1:
        raise RuntimeError(f"expected exactly 1 {_QSA_ANCHOR!r} in {_QSA_METHOD}, found {count}")
    i = body.index(_QSA_ANCHOR)
    line_start = body.rfind("\n", 0, i) + 1
    line_end = body.find("\n", i)
    line_end = len(body) if line_end < 0 else line_end
    line = body[line_start:line_end]
    if line.strip() != _QSA_ANCHOR:
        raise RuntimeError(
            f"the anchor in {_QSA_METHOD} is not a statement of its own: {line.strip()!r}")
    indent = line[: len(line) - len(line.lstrip())]
    before = body[:line_start]
    if _QSA_PRECEDES not in before.splitlines()[-1]:
        raise RuntimeError(
            f"{_QSA_METHOD}: the line before {_QSA_ANCHOR!r} is not {_QSA_PRECEDES!r}; the shim "
            "would receive the wrong token count, so nothing is patched"
        )
    new_line = f"{indent}{_QSA_SHIM}(output, num_tokens)"
    out = body[:line_start] + new_line + body[line_end:]
    return {
        "source": out,
        "removed_lines": 1,
        "removed": line + "\n",
        "inserted": new_line + "\n",
        "anchor_line": before.count("\n"),
    }


# --------------------------------------------------------------------------- #
# install / uninstall
# --------------------------------------------------------------------------- #
def _inspect_source(fn) -> str:
    import inspect

    return inspect.getsource(fn)


def _load_module(name: str):
    """``sys.modules`` first, import only as a fallback.

    Re-importing a submodule re-runs every parent package ``__init__``, and a vllm-ascend parent
    that imports the child from its own ``__init__`` would hand back a *different* module object
    than the one the worker already holds - the patch would then land on a module nothing calls.
    The executed path always has the module loaded, so this is also the cheaper lookup.
    """
    module = sys.modules.get(name)
    if module is not None:
        return module
    import importlib

    return importlib.import_module(name)


def _patch_class(module_name: str, class_name: str, method: str, transform, shim_name: str,
                 shim) -> Dict[str, Any]:
    """Apply one transform to ``module:class.method`` and publish the shim on the module.

    Dynamo re-resolves a traced function's globals through its **module** namespace, so the shim
    has to exist there too and not only in the ``exec`` namespace (the lesson recorded in
    ``bridge/qwen4_moe_finalize.py``).
    """
    module = _load_module(module_name)
    cls = getattr(module, class_name)
    orig = getattr(cls, method)
    if getattr(orig, "__tileinfer_element_waste__", False):
        return {"site": f"{module_name}:{class_name}.{method}", "installed": True,
                "reason": "already installed"}
    plan = transform(_inspect_source(orig))
    ns = dict(getattr(orig, "__globals__", {}))
    ns[shim_name] = shim
    exec(compile(plan["source"], f"<tileinfer:{class_name}.{method}>", "exec"), ns)  # noqa: S102
    patched = ns[method]
    patched.__tileinfer_element_waste__ = True
    patched.__wrapped__ = orig
    setattr(module, shim_name, shim)
    setattr(cls, method, patched)
    _ORIG[f"{module_name}:{class_name}.{method}"] = (cls, method, orig)
    return {
        "site": f"{module_name}:{class_name}.{method}",
        "installed": True,
        "reason": "ok",
        "anchor_line": plan["anchor_line"],
        "removed": plan["removed"],
        "inserted": plan["inserted"],
    }


def _is_patched(fn, shim=None) -> bool:
    """Is this function one of ours?  Flag first, then the shim name inside the code object.

    The flag is what :func:`_patch_class` sets.  The ``co_names`` check catches the second-hand
    case - a copy that lost ``__dict__`` (a re-``exec``'d function, a wrapper) - without ever
    trusting a class name: a function that loads one of our shims *is* our body, whatever class it
    was assigned to.  ``shim`` narrows the check when the caller cares which method this is.
    """
    if fn is None:
        return False
    if getattr(fn, "__tileinfer_element_waste__", False):
        return True
    code = getattr(fn, "__code__", None)
    names = getattr(code, "co_names", ()) if code is not None else ()
    for candidate in ((shim,) if shim else (_GDN_SHIM, _GDN_CORE_SHIM)):
        if candidate in names:
            return True
    return False


def _definer(cls, fn, attr: str = "forward"):
    """The class in ``cls``'s MRO whose own ``__dict__`` holds ``fn`` (so each binding is one)."""
    for base in getattr(cls, "__mro__", ()):
        if base.__dict__.get(attr) is fn:
            return base
    return cls


def _gdn_holders(code, attr: str = "forward"):
    """Every ``attr`` binding in ``sys.modules`` whose ``__code__`` **is** ``code``.

    The discriminator is code-object identity, never a name.  ``patch_qwen3_5`` copies by
    assignment - ``QwenGatedDeltaNetAttention.forward = AscendGatedDeltaNetAttention.forward``
    (and the same for ``_forward_core``) - so the pristine function object is shared by two classes
    and both share its one code object.  A class that merely *inherits* the method is folded onto
    the class that defines it, so every binding is counted (and rebound) exactly once.

    Only already-imported modules are scanned: importing more modules to find a copy would re-run
    parent ``__init__``s and can hand back a *different* module object than the worker holds.
    """
    import types
    import warnings

    found = []
    seen = set()
    for mod_name, mod in list(sys.modules.items()):
        if not isinstance(mod, types.ModuleType):
            continue
        try:
            attrs = list(vars(mod).items())
        except Exception:  # noqa: BLE001 - a module with a broken __dict__ must not stop the scan
            continue
        for _attr, obj in attrs:
            # Reading attributes off arbitrary classes can trip a lazy/deprecated descriptor
            # (torch.distributed's ``reduce_op`` is one); a scan must not spray warnings.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if not isinstance(obj, type):
                    continue
                try:
                    fn = getattr(obj, attr, None)
                except Exception:  # noqa: BLE001 - a hostile descriptor is not a candidate
                    continue
                if getattr(fn, "__code__", None) is not code:
                    continue
            owner = _definer(obj, fn, attr)
            if id(owner) in seen:
                continue
            seen.add(id(owner))
            found.append((mod_name, owner, attr, fn))
    return found


def _bind_gdn_holder(module_name, owner, attr, orig, patched) -> None:
    setattr(owner, attr, patched)
    qual = getattr(owner, "__qualname__", getattr(owner, "__name__", "?"))
    _ORIG[f"{module_name}:{qual}.{attr}"] = (owner, attr, orig)


def _bind_gdn_holders(holders, patched) -> int:
    """Rebind every holder that still carries the pristine function; return how many."""
    n = 0
    for mod_name, owner, attr, orig in holders:
        try:
            current = getattr(owner, attr)
        except Exception:  # noqa: BLE001
            continue
        if _is_patched(current):
            continue
        try:
            _bind_gdn_holder(mod_name, owner, attr, orig, patched)
            n += 1
        except Exception:  # noqa: BLE001 - one unwritable owner must not cost the others
            continue
    return n


def _adopt_qwen_binding(attr: str, shim: str, patched, holders, pristine, label: str) -> Dict[str, Any]:
    """Report the binding of one ``attr`` on the **executed** GDN class, by ``__code__`` identity.

    ``patch_qwen3_5`` does ``QwenGatedDeltaNetAttention.<attr> = AscendGatedDeltaNetAttention.<attr>``
    for both ``forward`` and ``_forward_core``.  If that ran before us, the Qwen class still holds
    the pristine function object and patching only the Ascend class changes nothing at runtime - the
    exact "installed and not on the executed path" failure the registry calls out.  Install rebinds
    every holder found by :func:`_gdn_holders`; this function then answers whether the executed
    class is covered, and *why*.  A vendor that swaps in a *different* function is reported, never
    patched.
    """
    try:
        module = _load_module(_GDN_EXEC_MODULE)
        cls = getattr(module, _GDN_EXEC_CLASS)
        current = getattr(cls, attr)
    except Exception as exc:  # noqa: BLE001 - absent/renamed model module is not a failure
        return {"binding": "skipped", "reason": f"{type(exc).__name__}: {exc}"}
    was_candidate = any(owner is cls for (_m, owner, _a, _f) in (holders or []))
    if _is_patched(current, shim):
        return {"binding": "adopted",
                "reason": ("same code object as the Ascend method" if was_candidate
                           else "already covered")}
    if pristine is not None and getattr(current, "__code__", None) is pristine:
        # Only reachable when the scan did not run (a unit test calling this directly).
        _bind_gdn_holder(_GDN_EXEC_MODULE, cls, attr, current, patched)
        return {"binding": "adopted", "reason": "same code object as the Ascend method"}
    return {
        "binding": "not-adopted",
        "reason": (
            f"{_GDN_EXEC_CLASS}.{attr} is not the Ascend {attr}; the patch is on "
            f"{_GDN_CLASS}.{attr} only ({label})"
        ),
    }


def _adopt_qwen_gdn_binding(patched_forward, holders=None) -> Dict[str, Any]:
    """``forward``: the class status plus the fail-closed gate reads this at install."""
    return _adopt_qwen_binding(_GDN_METHOD, _GDN_SHIM, patched_forward, holders,
                               _GDN_STATE.get("pristine_code"), "forward")


def _adopt_qwen_gdn_core_binding(patched_core, holders=None) -> Dict[str, Any]:
    """``_forward_core``: the executed body that decides whether ``torch.empty`` is safe."""
    return _adopt_qwen_binding(_GDN_CORE_METHOD, _GDN_CORE_SHIM, patched_core, holders,
                               _GDN_STATE.get("core_pristine_code"), "core")


def _late_adopt_one(cls, attr: str, shim: str, patched, pristine_key: str, checked_key: str,
                    seen_key: str, miss_key: str, adopted_key: str, counter: str) -> None:
    """Adopt one late copy of ``attr`` on ``cls`` (a no-op once the class holds our body)."""
    if patched is None:
        return
    try:
        fn = getattr(cls, attr, None)
    except Exception:  # noqa: BLE001 - construction must never fail because of this hook
        return
    if fn is None or _is_patched(fn, shim):
        return
    _GDN_STATE[checked_key] = int(_GDN_STATE.get(checked_key) or 0) + 1
    _GDN_STATE[seen_key] = (f"{getattr(cls, '__module__', '?')}:"
                            f"{getattr(cls, '__qualname__', cls)}")
    code = _GDN_STATE.get(pristine_key)
    if code is None:
        _GDN_STATE[miss_key] = f"no pristine code object recorded for {attr} at install"
        return
    n = _bind_gdn_holders(_gdn_holders(code, attr), patched)
    if n:
        _GDN_STATE[adopted_key] = int(_GDN_STATE.get(adopted_key) or 0) + n
        _note(counter)
        _GDN_STATE[miss_key] = ""
        _log_once(f"late-adopted {n} GDN {attr} binding(s) at layer construction "
                  f"({_GDN_STATE[seen_key]})")
    else:
        _GDN_STATE[miss_key] = (
            f"{_GDN_STATE[seen_key]}.{attr} is neither patched nor a copy of the pristine "
            f"Ascend {attr}"
        )
        _log_once("late-adopt MISS: " + _GDN_STATE[miss_key])


def _late_adopt(layer) -> None:
    """Adopt a copy the vendor made *after* install, the first time a layer is constructed.

    Install-time scanning cannot see a copy that does not exist yet, and layer construction is
    the one point every GDN layer passes through before any forward runs.  The fast path is one
    ``getattr`` plus a flag test per method; once a class is adopted its attribute is ours, so
    every later construction (and every replay) is the fast path.  Counted once per adoption
    (``gdn_late_adopt`` / ``gdn_core_late_adopt``), never per call.

    This is also where the fail-closed allocation gate is re-decided: if the executed class's
    ``_forward_core`` ends up neither ours nor the pristine copy, the allocation must go back to
    ``torch.zeros`` (``_GDN_CORE_OK = False``), or a tail nobody filled would be read.
    """
    global _GDN_CORE_OK
    if not _ENABLED or _PATCHED_FORWARD is None:
        return
    try:
        cls = type(layer)
    except Exception:  # noqa: BLE001 - construction must never fail because of this hook
        return
    if not _GDN_STATE.get("build_logged"):
        # One line per process: which class is actually constructed, and are its bodies ours.
        # This is the "installed on a class nothing calls" answer, and it costs one log line.
        _GDN_STATE["build_logged"] = 1
        _log_once(f"gdn layer constructed: {getattr(cls, '__module__', '?')}:"
                  f"{getattr(cls, '__qualname__', cls)} "
                  f"forward_patched={_is_patched(getattr(cls, _GDN_METHOD, None), _GDN_SHIM)} "
                  f"core_patched={_is_patched(getattr(cls, _GDN_CORE_METHOD, None), _GDN_CORE_SHIM)}")
    _late_adopt_one(cls, _GDN_METHOD, _GDN_SHIM, _PATCHED_FORWARD, "pristine_code",
                    "late_checked", "late_seen", "late_miss", "gdn_adopted", "gdn_late_adopt")
    _late_adopt_one(cls, _GDN_CORE_METHOD, _GDN_CORE_SHIM, _PATCHED_CORE, "core_pristine_code",
                    "core_late_checked", "core_late_seen", "core_late_miss",
                    "gdn_core_adopted", "gdn_core_late_adopt")
    if _PATCHED_CORE is not None:
        core_patched = _is_patched(getattr(cls, _GDN_CORE_METHOD, None), _GDN_CORE_SHIM)
        if core_patched:
            _GDN_CORE_OK = True
        elif _GDN_CORE_OK:
            _GDN_CORE_OK = False
            _log_once(
                "GATE-NEVER-FIRED: the executed GDN class's _forward_core is not the patched "
                "body; the core-attention allocation keeps torch.zeros (tails are not covered)")


def _install_late_adopt_hook(patched_forward, pristine_code, patched_core=None,
                             core_pristine_code=None) -> Dict[str, Any]:
    """Wrap ``__init__`` on the executed GDN classes so a late vendor copy is still adopted.

    The hook lives on the model-construction path, never on the forward path: after the first
    construction the class attribute is patched and the guard returns on its first test.  Both
    classes get an *own* ``__init__`` binding, so the hook survives the vendor's later
    ``__init__`` patch in either order (if ``patch_qwen3_5`` runs after us it captures our
    wrapper as ``_GDN_ORIGINAL_INIT`` and calls it; if it ran before us, we wrap its wrapper).
    """
    global _PATCHED_FORWARD, _PATCHED_CORE
    _PATCHED_FORWARD = patched_forward
    _PATCHED_CORE = patched_core
    _GDN_STATE["pristine_code"] = pristine_code
    _GDN_STATE["core_pristine_code"] = core_pristine_code
    hooked = []

    def make_wrapper(orig):
        def _tileinfer_gdn_init(self, *args, **kwargs):
            orig(self, *args, **kwargs)
            _late_adopt(self)

        _tileinfer_gdn_init.__wrapped__ = orig
        _tileinfer_gdn_init.__tileinfer_element_waste_init__ = True
        return _tileinfer_gdn_init

    for module_name, class_name in ((_GDN_EXEC_MODULE, _GDN_EXEC_CLASS),
                                    (_GDN_MODULE, _GDN_CLASS)):
        try:
            module = _load_module(module_name)
            cls = getattr(module, class_name)
            orig = getattr(cls, "__init__")
        except Exception:  # noqa: BLE001 - a class we cannot hook is reported, not fatal
            continue
        if getattr(orig, "__tileinfer_element_waste_init__", False):
            continue
        wrapper = make_wrapper(orig)
        try:
            setattr(cls, "__init__", wrapper)
        except Exception:  # noqa: BLE001
            continue
        _INIT_ORIG.append((cls, orig))
        hooked.append(f"{module_name}:{class_name}.__init__")
    return {"late_hook": hooked}



def _install_gdn() -> list:
    """Patch the Ascend core body first, then the allocation, then rebind every copy of both.

    The order matters: the candidate sets are taken *before* any source transform runs (afterwards
    the Ascend class no longer matches its own pristine code), the core body is transformed first
    because the allocation may only become ``torch.empty`` once that body is proven to fill the
    tail, and every other holder of either code object is rebound in the same pass.

    ``gdn_candidates`` / ``gdn_core_candidates`` count those other holders - the vendored copies
    made by ``patch_qwen3_5`` - so ``adopted == 0`` with ``candidates > 0`` is a half-install a
    reader can see, not a silent one.  Returns a list of site dicts (core, forward, late hook).
    """
    global _GDN_CORE_OK, _PATCHED_CORE
    gdn_mod = _load_module(_GDN_MODULE)
    gdn_cls = getattr(gdn_mod, _GDN_CLASS)
    for key, blank in _GDN_STATE_BLANKS.items():
        _GDN_STATE[key] = blank
    _GDN_CORE_OK = False
    pristine_forward = getattr(gdn_cls, _GDN_METHOD)
    pristine_forward_code = getattr(pristine_forward, "__code__", None)
    forward_holders = (_gdn_holders(pristine_forward_code)
                       if pristine_forward_code is not None else [])
    pristine_core = getattr(gdn_cls, _GDN_CORE_METHOD, None)
    pristine_core_code = getattr(pristine_core, "__code__", None)
    core_holders = (_gdn_holders(pristine_core_code, _GDN_CORE_METHOD)
                    if pristine_core_code is not None else [])
    _GDN_STATE["pristine_code"] = pristine_forward_code
    _GDN_STATE["core_pristine_code"] = pristine_core_code

    sites = []
    core_site_name = f"{_GDN_MODULE}:{_GDN_CLASS}.{_GDN_CORE_METHOD}"
    try:
        core_site = _patch_class(_GDN_MODULE, _GDN_CLASS, _GDN_CORE_METHOD,
                                 _patched_gdn_core_source, _GDN_CORE_SHIM, _gdn_zero_unwritten)
    except Exception as exc:  # noqa: BLE001 - a failed patch must leave the vendor path intact
        core_site = {"site": core_site_name, "installed": False,
                     "reason": f"{type(exc).__name__}: {exc}"}
    if core_site.get("installed"):
        patched_core = getattr(gdn_cls, _GDN_CORE_METHOD)
        others = [h for h in core_holders if h[1] is not gdn_cls]
        adopted = _bind_gdn_holders(others, patched_core)
        binding = _adopt_qwen_gdn_core_binding(patched_core, core_holders)
        core_site["binding"] = binding
        core_site["gdn_core_candidates"] = len(others)
        core_site["gdn_core_adopted"] = adopted
        _GDN_STATE["gdn_core_candidates"] = len(others)
        _GDN_STATE["gdn_core_adopted"] = adopted
        # ``skipped`` means the executed model module is not importable here (CPU tests, a
        # non-Qwen model): the Ascend class is then the executed one and we just patched it.
        _GDN_CORE_OK = binding.get("binding") in ("adopted", "skipped")
        if not _GDN_CORE_OK:
            _log_once("GATE-NEVER-FIRED: " + str(binding.get("reason") or "core not adopted"))
    sites.append(core_site)

    forward_site_name = f"{_GDN_MODULE}:{_GDN_CLASS}.{_GDN_METHOD}"
    if core_site.get("installed"):
        try:
            forward_site = _patch_class(_GDN_MODULE, _GDN_CLASS, _GDN_METHOD,
                                        _patched_gdn_source, _GDN_SHIM, _core_attn_out)
        except Exception as exc:  # noqa: BLE001
            forward_site = {"site": forward_site_name, "installed": False,
                            "reason": f"{type(exc).__name__}: {exc}"}
    else:
        forward_site = {
            "site": forward_site_name, "installed": False,
            "reason": "the GDN core fill is not proven; the vendor's torch.zeros stays",
        }
    if forward_site.get("installed"):
        patched_forward = getattr(gdn_cls, _GDN_METHOD)
        others = [h for h in forward_holders if h[1] is not gdn_cls]
        adopted = _bind_gdn_holders(others, patched_forward)
        forward_site["binding"] = _adopt_qwen_gdn_binding(patched_forward, forward_holders)
        forward_site["gdn_candidates"] = len(others)
        forward_site["gdn_adopted"] = adopted
        _GDN_STATE["gdn_candidates"] = len(others)
        _GDN_STATE["gdn_adopted"] = adopted
        forward_site.update(_install_late_adopt_hook(
            patched_forward, pristine_forward_code,
            getattr(gdn_cls, _GDN_CORE_METHOD, None) if core_site.get("installed") else None,
            pristine_core_code))
    sites.append(forward_site)
    return sites


def install(enabled: Optional[bool] = None) -> Dict[str, Any]:
    """Idempotent, fail-closed, default on (rollback: ``TILEINFER_DISABLE_QWEN4_ELEMENT_WASTE``).

    Never raises into a start-up path.
    """
    global _ENABLED, _INSTALLED, _INSTALLED_WHERE, _REPORT, _PROBE_ON
    env = configure_from_env()
    if enabled is not None:
        env = dict(env, requested=bool(enabled), overridden=True)
    _ENABLED = bool(env["requested"])
    _PROBE_ON = bool(os.environ.get(_PROBE_ENV))
    if not _ENABLED:
        if _INSTALLED:
            # The switch went off under a running process: leaving the patch in place while
            # reporting "disabled" is the one state a reader cannot tell from "never installed".
            uninstall()
            _REPORT = {"installed": False,
                       "reason": "disabled; the previous install was removed", **env}
        else:
            _REPORT = {"installed": False,
                       "reason": "disabled (TILEINFER_QWEN4_ELEMENT_WASTE in {off,0,no,false})",
                       **env}
        _publish_metrics()
        return _REPORT
    if _INSTALLED:
        _REPORT = {**_REPORT, **env, "reason": "already installed"}
        return _REPORT
    sites = []
    try:
        sites.extend(_install_gdn())
    except Exception as exc:  # noqa: BLE001 - a failed patch must leave the vendor path intact
        sites.append({"site": f"{_GDN_MODULE}:{_GDN_CLASS}.{_GDN_METHOD}", "installed": False,
                      "reason": f"{type(exc).__name__}: {exc}"})
    try:
        sites.append(_patch_class(_QSA_MODULE, _QSA_CLASS, _QSA_METHOD,
                                  _patched_qsa_source, _QSA_SHIM, _qsa_output_zero))
    except Exception as exc:  # noqa: BLE001
        sites.append({"site": f"{_QSA_MODULE}:{_QSA_CLASS}.{_QSA_METHOD}", "installed": False,
                      "reason": f"{type(exc).__name__}: {exc}"})
    installed = [s["site"] for s in sites if s.get("installed")]
    _INSTALLED_WHERE = tuple(installed)
    _INSTALLED = bool(installed)
    _REPORT = {
        "installed": _INSTALLED,
        "reason": "ok" if _INSTALLED else "no site accepted the patch",
        "sites": sites,
        **env,
    }
    if not _INSTALLED:
        _log_warning("switch is on but no site could be patched (vendor unchanged)")
    _publish_metrics()
    return _REPORT


def _publish_metrics() -> None:
    """Register the block in the metrics dump.  Both arms register: the dump must say which ran."""
    try:
        from . import metrics as _metrics

        _metrics.record_element_waste(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass


def _log_warning(message: str) -> None:
    import logging

    global _WARNED
    if not _WARNED:
        _WARNED = True
        logging.getLogger("tileinfer.bridge").warning("qwen4_element_waste: %s", message)


_WARNED = False
#: Messages already logged once (the late-adoption verdict is per class, not per call).
_LOGGED: set = set()


def _log_once(message: str) -> None:
    """Log one diagnostic per distinct message: the late-adoption verdict must be visible."""
    import logging

    if message in _LOGGED:
        return
    _LOGGED.add(message)
    logging.getLogger("tileinfer.bridge").warning("qwen4_element_waste: %s", message)


def uninstall() -> None:
    """Put the saved originals back (bit-identical by construction) and stand down."""
    global _INSTALLED, _INSTALLED_WHERE, _REPORT, _ENABLED, _PATCHED_FORWARD, _PATCHED_CORE
    global _GDN_CORE_OK, _PROBE_ON
    shims = {_GDN_METHOD: _GDN_SHIM, _GDN_CORE_METHOD: _GDN_CORE_SHIM,
             _QSA_METHOD: _QSA_SHIM}
    for key, (owner, attr, orig) in list(_ORIG.items()):
        module_name = key.partition(":")[0]
        try:
            setattr(owner, attr, orig)
        except Exception:  # noqa: BLE001 - teardown must not raise
            pass
        try:
            module = _load_module(module_name)
            shim = shims.get(attr)
            if shim is not None and getattr(module, shim, None) is not None:
                delattr(module, shim)
        except Exception:  # noqa: BLE001 - teardown must not raise
            pass
    _ORIG.clear()
    for owner, orig in _INIT_ORIG:
        try:
            setattr(owner, "__init__", orig)
        except Exception:  # noqa: BLE001
            pass
    _INIT_ORIG.clear()
    _PATCHED_FORWARD = None
    _PATCHED_CORE = None
    _GDN_CORE_OK = False
    for key, blank in _GDN_STATE_BLANKS.items():
        _GDN_STATE[key] = blank
    try:  # an uninstalled arm must not leave a block claiming it is armed
        from . import metrics as _metrics

        _metrics.record_element_waste(None)
    except Exception:  # noqa: BLE001
        pass
    _ENABLED = False
    _INSTALLED = False
    _INSTALLED_WHERE = ()
    _PROBE_ON = False
    _REPORT = {"installed": False, "reason": "uninstalled"}


#: What the arm can remove, from the profiled per-call means of
#: ``.work/qwen4/vs_vendor/json/dedup_ours_w0_decode.csv``: 30 x 1.990 us (``InplaceZero``
#: [1,16,128] over 30 GDN layers) + 10 x 1.703 us (``InplaceZero`` [1,8,256] over 10 QSA layers).
PAYLOAD_CALLS_PER_STEP = 40
PAYLOAD_US_PER_STEP = 76.7
COUNTER_SCOPE = (
    "eager counters are a liveness hint only: this arm's evidence is the graph-face kernel "
    "count (ZerosLike per step) and the trace device time of the deleted kernels"
)


def _binding(attr: str, shim: str) -> str:
    """Live status of one method on the **executed** GDN class: adopted/not-adopted/skipped.

    Read from the class at call time rather than from the install snapshot: the vendored copy can
    be made after install, and the late-adoption hook is exactly the case where the install-time
    answer would be wrong.  Only meaningful while the arm is installed.
    """
    if not _INSTALLED:
        return ""
    try:
        cls = getattr(_load_module(_GDN_EXEC_MODULE), _GDN_EXEC_CLASS)
        fn = getattr(cls, attr, None)
    except Exception:  # noqa: BLE001 - absent model module is reported, not raised
        return "skipped"
    if _is_patched(fn, shim):
        return "adopted"
    return "not-adopted"


def _binding_reason(attr: str, shim: str, miss_key: str) -> str:
    try:
        cls = getattr(_load_module(_GDN_EXEC_MODULE), _GDN_EXEC_CLASS)
        fn = getattr(cls, attr, None)
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    if _is_patched(fn, shim):
        return f"executed class holds the patched {attr}"
    if _GDN_STATE.get(miss_key):
        return str(_GDN_STATE[miss_key])
    return (
        f"{_GDN_EXEC_CLASS}.{attr} is not the Ascend {attr}; the patch is on "
        f"{_GDN_CLASS}.{attr} only"
    )


def _gdn_binding() -> str:
    return _binding(_GDN_METHOD, _GDN_SHIM)


def _gdn_binding_reason() -> str:
    return _binding_reason(_GDN_METHOD, _GDN_SHIM, "late_miss")


def _gdn_core_binding() -> str:
    return _binding(_GDN_CORE_METHOD, _GDN_CORE_SHIM)


def _gdn_core_binding_reason() -> str:
    return _binding_reason(_GDN_CORE_METHOD, _GDN_CORE_SHIM, "core_late_miss")


def metrics() -> Dict[str, Any]:
    return {
        "installed": _INSTALLED,
        "enabled": _ENABLED,
        "sites": list(_INSTALLED_WHERE),
        #: ``adopted`` / ``not-adopted`` / ``skipped`` for the GDN patch's second binding: the
        #: executed forward may have been copied onto the Qwen class before we got here, and
        #: "installed but on a class nothing calls" is exactly what this column rules out.
        "gdn_binding": str(_gdn_binding() or ""),
        "gdn_binding_reason": _gdn_binding_reason() if _INSTALLED else "",
        #: The same for ``_forward_core``, the body that fills the tail, plus the fail-closed gate
        #: it drives: ``gdn_core_ok=false`` means the allocation deliberately stayed
        #: ``torch.zeros`` and the GDN kernel count is expected *not* to move.
        "gdn_core_binding": str(_gdn_core_binding() or ""),
        "gdn_core_binding_reason": _gdn_core_binding_reason() if _INSTALLED else "",
        "gdn_core_ok": bool(_GDN_CORE_OK),
        #: How many vendored copies of the Ascend method the install-time scan saw, and how many
        #: of them it rebound.  ``candidates>0, adopted==0`` is the half-install that the A1 run
        #: shipped (patch on Ascend, executed class untouched).
        "gdn_candidates": int(_GDN_STATE.get("gdn_candidates") or 0),
        "gdn_adopted": int(_GDN_STATE.get("gdn_adopted") or 0),
        "gdn_core_candidates": int(_GDN_STATE.get("gdn_core_candidates") or 0),
        "gdn_core_adopted": int(_GDN_STATE.get("gdn_core_adopted") or 0),
        #: Layer constructions that found the executed class still unpatched (the late copy), and
        #: the class that was seen.  ``late_checked>0, late_adopt==0`` is a real dead end.
        "gdn_late_checked": int(_GDN_STATE.get("late_checked") or 0),
        "gdn_late_seen": str(_GDN_STATE.get("late_seen") or ""),
        "gdn_late_miss": str(_GDN_STATE.get("late_miss") or ""),
        "gdn_core_late_checked": int(_GDN_STATE.get("core_late_checked") or 0),
        "gdn_core_late_seen": str(_GDN_STATE.get("core_late_seen") or ""),
        "gdn_core_late_miss": str(_GDN_STATE.get("core_late_miss") or ""),
        #: A site that refused its patch, with the reason.  Two sites and one binding is the
        #: realistic half-install (a vendor import that fails, a drifted anchor), and it must not
        #: read as "arm on, zero gain" in the dump.
        "site_failures": {
            str(s["site"]): str(s.get("reason") or "")
            for s in (_REPORT.get("sites") or [])
            if not s.get("installed")
        },
        "payload_calls_per_step": PAYLOAD_CALLS_PER_STEP,
        "payload_us_per_step": PAYLOAD_US_PER_STEP,
        "counter_scope": COUNTER_SCOPE,
        #: Diagnostic switch state, per process.  A probe that reports nothing is otherwise
        #: indistinguishable from a probe that never reached the process that runs the model.
        "probe": bool(_PROBE_ON),
        **_COUNTERS,
    }


def state() -> Dict[str, Any]:
    return {
        **metrics(),
        "reason": str(_REPORT.get("reason") or "install() not called in this process"),
        "requested": bool(_REPORT.get("requested", False)),
        "env_value": str(_REPORT.get("env_value", "")),
    }


def reset_for_tests() -> None:
    global _ENABLED, _INSTALLED, _INSTALLED_WHERE, _REPORT, _WARNED, _PATCHED_FORWARD
    global _PATCHED_CORE, _GDN_CORE_OK, _PROBE_ON
    _ENABLED = False
    _INSTALLED = False
    _INSTALLED_WHERE = ()
    _PROBE_ON = False
    _REPORT = {}
    _WARNED = False
    _PATCHED_FORWARD = None
    _PATCHED_CORE = None
    _GDN_CORE_OK = False
    _ORIG.clear()
    _INIT_ORIG.clear()
    for key, blank in _GDN_STATE_BLANKS.items():
        _GDN_STATE[key] = blank
    for key in _COUNTERS:
        _COUNTERS[key] = 0


__all__ = [
    "install",
    "uninstall",
    "metrics",
    "state",
    "enabled",
    "configure_from_env",
    "reset_for_tests",
    "_core_attn_out",
    "_gdn_zero_unwritten",
    "_qsa_output_zero",
    "covers_whole_buffer",
    "qsa_has_no_padding_rows",
    "_patched_gdn_source",
    "_patched_gdn_core_source",
    "_patched_qsa_source",
]
