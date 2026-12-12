"""Switch parsing and the **structural gate** for ``hc_mix``'s weight prefetch (P1 / P2).

This module is deliberately inert: it never launches, imports triton, or touches a device.  It
answers two questions that ``hc_mix`` asks at import and per call:

1. **What did the switch ask for?**  ``TILEINFER_QWEN4_HC_PREFETCH`` is a word from the same
   alphabet as ``TILEINFER_QWEN4_HC_T1_SPLITK``, but the default is **on** since the 2026-12-11
   landing gate (``docs/topics/hc_chain.md`` §11)::

       unset / ""                     3   down P1 + up P2 (the shipped default)
       0 / off / none                 0   incumbent (no new kwarg is dispatched)
       1 / on / all / both            3   down P1 + up P2
       down / w_down / p1             1   P1 only
       up / w_up / streams / p2       2   P2 only

   ``TILEINFER_DISABLE_QWEN4_HC_PREFETCH=1`` is the rollback arm and **wins** over every word
   above (element_waste's convention), so an inherited environment cannot leave the arm armed.

   An unrecognised word is **not** guessed: it resolves to 0 and carries ``bad_word`` so the
   caller can count the refusal (a typo must never silently measure A against A).

2. **Is the kernel source still the shape the prefetch arm was written for?**  The arm is a
   *source-order* transformation: the first ``w_down`` tile must be loaded exactly once, above
   the ``sumsq`` reduce; the up kernel must have exactly four stream tiles, consumed in
   ``s = 0,1,2,3`` order, with ``wv0``/``wv1`` above the loop and ``wv2``/``wv3`` issued one
   stream ahead (the two-deep pipeline; see :func:`check_up_source`).  The **four-deep** shape
   is rejected with :data:`UP_FOUR_DEEP_UB`: the production JIT cannot compile it
   (``ub overflow, requires 2637824 bits while 2031616 bits available``) and the process would
   retire to vendor rather than run a slower arm.  These are not documentation
   claims -- :func:`check_down_source` / :func:`check_up_source` parse the live kernel source
   and return a reason string instead of a boolean, so a refactor that moves or duplicates a
   load **disables the arm** rather than silently compiling a different schedule.

The per-call half (:func:`check_call`) rejects operand types the kernels were not compiled for
(a fp32 ``w_down`` would compile a different tile, not reorder a bf16 one).

Nothing here knows ``D`` / ``RANK``; the caller passes the expected shapes so this module stays
free of the operator's constants and of a circular import.
"""

from __future__ import annotations

import re

#: The one environment variable.  Read once in ``hc_mix`` (N3: never on the hot path).
ENV = "TILEINFER_QWEN4_HC_PREFETCH"
#: Rollback arm; wins over ``ENV`` (the element_waste convention).
DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_HC_PREFETCH"

PREFETCH_DOWN = 1
PREFETCH_UP = 2
#: The shipped default: both halves armed when the switch is unset (landing 2026-12-11).
DEFAULT_BITS = PREFETCH_DOWN | PREFETCH_UP
#: Truthy values for the disable var.  Anything else (including unset) does not disable.
TRUE_WORDS = frozenset({"1", "true", "yes", "on"})

#: Same shape as ``hc_mix._T1_SPLITK_WORDS``: word -> bits.  ``""`` is the "set but empty" case.
WORDS = {
    "": 0, "0": 0, "off": 0, "none": 0,
    "1": 3, "on": 3, "all": 3, "both": 3,
    "down": 1, "w_down": 1, "p1": 1,
    "up": 2, "w_up": 2, "streams": 2, "p2": 2,
}

#: Reason strings.  They are metrics keys, so they are stable and specific.
BAD_WORD = "bad_word"
KERNEL_NAME = "kernel_name_mismatch"
DOWN_NOT_FOUND = "down_first_load_not_found"
DOWN_NOT_UNIQUE = "down_first_load_not_unique"
DOWN_SHAPE = "down_first_load_shape"
DOWN_AFTER_REDUCE = "down_first_load_after_reduce"
DOWN_NO_REDUCE = "down_reduce_not_found"
UP_SEGMENTS = "up_segments_not_4"
#: A four-deep up kernel is refused by name, with the service JIT's own error text: it does not
#: fit the production UB, and hc_mix retires the *whole process* to vendor when the JIT raises.
UP_FOUR_DEEP_UB = ("up_four_deep_ub_overflow: the four-deep pipeline needs 2637824 bits of UB "
                   "while 2031616 bits are available (service JIT: 'ub overflow, requires "
                   "2637824 bits while 2031616 bits available'); use the two-deep schedule")
UP_AFTER_ACCUMULATE = "up_load_after_accumulate"
UP_S_MISSING = "up_s_dependency_missing"
UP_S_ORDER = "up_s_order_broken"
W_DOWN_TYPE = "w_down_type"
W_DOWN_SHAPE = "w_down_shape"
W_UP_TYPE = "w_up_type"
W_UP_SHAPE = "w_up_shape"
TRITON_UNAVAILABLE = "triton_unavailable"
SOURCE_UNAVAILABLE = "source_unavailable"
T1_SPLITK_ARM = "t1_splitk_arm"


def parse_switch(raw: "str | None") -> "tuple[int, str | None]":
    """``(bits, rejection_reason)`` for one raw environment value.

    ``None`` (unset) and ``""`` mean **the shipped default, both halves on** -- not a rejection.
    Any other unknown word is fail-closed to 0 **and** returns ``bad_word`` so the caller
    increments the histogram.
    """
    if raw is None:
        return DEFAULT_BITS, None
    word = raw.strip().lower()
    if word == "":
        return DEFAULT_BITS, None
    bits = WORDS.get(word)
    if bits is None:
        return 0, BAD_WORD
    return bits, None


def resolve(enable_raw: "str | None", disable_raw: "str | None") -> "tuple[int, str | None, str]":
    """``(bits, rejection_reason, disabled_by)`` for the full switch pair.

    The disable var is checked first and **wins**: it is the rollback arm, and a half-armed
    experiment left in an inherited environment is exactly what it exists to prevent.
    """
    if (disable_raw or "").strip().lower() in TRUE_WORDS:
        return 0, None, DISABLE_ENV
    bits, reason = parse_switch(enable_raw)
    return bits, reason, ""


def _lines(source: str):
    return source.splitlines()


def _find(pattern: str, source: str):
    return [m for m in re.finditer(pattern, source, re.MULTILINE)]


def _line_of(source: str, index: int) -> int:
    return source.count("\n", 0, index) + 1


def check_down_source(source: str, kernel_name: str):
    """Validate P1's structural preconditions on ``_hc_down_kernel``'s source.

    Returns ``None`` when the arm is safe to enable, else one of the ``DOWN_*`` / name reasons.
    """
    if kernel_name != "_hc_down_kernel":
        return KERNEL_NAME
    loads = _find(r"^[ \t]*wv_pf[ \t]*=[ \t]*tl\.load\(", source)
    if not loads:
        return DOWN_NOT_FOUND
    if len(loads) != 1:
        return DOWN_NOT_UNIQUE
    m = loads[0]
    # The prefetched tile must be *the first K block for this program's rows*: the pointer
    # expression has to mention both ``rows`` and ``tl.arange(0, BK)``.  A load of some other
    # tile would technically be "one load above sumsq" and would not be this prefetch.
    window = source[m.start(): m.start() + 400]
    if "rows" not in window or "tl.arange(0, BK)" not in window:
        return DOWN_SHAPE
    # ... and it must be guarded by the constexpr, otherwise the default-off arm would load it.
    guard = source.rfind("if PREFETCH:", 0, m.start())
    if guard < 0 or source[guard:m.start()].count("\n") > 4:
        return DOWN_SHAPE
    reduce_at = source.find("sumsq = tl.sum")
    if reduce_at < 0:
        return DOWN_NO_REDUCE
    if m.start() > reduce_at:
        return DOWN_AFTER_REDUCE
    return None


def check_up_source(source: str, kernel_name: str):
    """Validate P2's **two-deep** structural preconditions on ``_hc_up_kernel``'s source.

    ``s`` is the stream index; its consumption order is the order of the four ``acc +=``
    terms, so the check is on the ``wv = wvN`` chain.  The shipped schedule holds two bf16
    tiles: ``wv0``/``wv1`` are issued above the loop, ``wv2`` is issued at ``s == 1`` (before
    ``wv1`` is consumed) and ``wv3`` at ``s == 2`` (before ``wv2`` is consumed).  The check
    pins exactly that: a refactor that sinks a load, drops the lookahead, or reorders the
    consumption must *disable* the arm rather than silently compile a different schedule.
    """
    if kernel_name != "_hc_up_kernel":
        return KERNEL_NAME
    loads = _find(r"^[ \t]*wv([0-3])[ \t]*=[ \t]*tl\.load\(\s*w_up_ptr", source)
    digits = [int(m.group(1)) for m in loads]
    if len(loads) != 4 or sorted(digits) != [0, 1, 2, 3]:
        return UP_SEGMENTS
    at = {int(m.group(1)): m.start() for m in loads}
    loop_at = source.find("for s in tl.static_range(HC_CONST)")
    if loop_at < 0:
        return UP_S_MISSING
    if all(at[n] < loop_at for n in (0, 1, 2, 3)):
        # the retired four-deep prologue: four tiles resident at once, 322 KiB > 248 KiB UB
        return UP_FOUR_DEEP_UB
    for m in loads:
        guard = source.rfind("if PREFETCH", 0, m.start())
        if guard < 0 or source[guard:m.start()].count("\n") > 12:
            return UP_SEGMENTS
    consume = _find(r"^[ \t]*wv[ \t]*=[ \t]*wv([0-3])\.to\(", source)
    consume_digits = [int(m.group(1)) for m in consume]
    if len(consume) != 4:
        return UP_S_MISSING
    if consume_digits != [0, 1, 2, 3]:
        return UP_S_ORDER
    c_at = {int(m.group(1)): m.start() for m in consume}
    # first pair hoisted above the loop
    if not (at[0] < loop_at and at[1] < loop_at):
        return UP_AFTER_ACCUMULATE
    # second pair issued inside the loop but *before* the consumption chain: at unroll step
    # s=1 the wv2 load precedes wv1's use, at s=2 the wv3 load precedes wv2's use.
    if at[2] < loop_at or at[3] < at[2]:
        return UP_S_ORDER
    if at[2] > c_at[0] or at[3] > c_at[0]:
        return UP_AFTER_ACCUMULATE
    for n, step in ((2, 1), (3, 2)):
        if source.find(f"if s == {step}:", loop_at, at[n]) < 0:
            return UP_S_ORDER
    return None


def check_call(down, up, down_shape, up_shape):
    """Per-call operand gate: ``{"down": reason|None, "up": reason|None}``.

    The kernels are compiled for bf16 operands.  A fp32/other dtype would compile a *different*
    tile (same source, different type) -- the one thing this arm must never do silently.
    """
    reasons = {"down": None, "up": None}
    if down is None or str(getattr(down, "dtype", "")) != "torch.bfloat16":
        reasons["down"] = W_DOWN_TYPE
    elif getattr(down, "ndim", None) != 2 or tuple(down.shape) != tuple(down_shape):
        reasons["down"] = W_DOWN_SHAPE
    if up is None or str(getattr(up, "dtype", "")) != "torch.bfloat16":
        reasons["up"] = W_UP_TYPE
    elif getattr(up, "ndim", None) != 2 or tuple(up.shape) != tuple(up_shape):
        reasons["up"] = W_UP_SHAPE
    return reasons


def describe() -> dict:
    """Small dict for the metrics block (no counters; pure description of the alphabet)."""
    return {
        "env": ENV,
        "disable_env": DISABLE_ENV,
        "default_bits": DEFAULT_BITS,
        "words": {k: v for k, v in sorted(WORDS.items()) if k},
        "down_bit": PREFETCH_DOWN,
        "up_bit": PREFETCH_UP,
    }
