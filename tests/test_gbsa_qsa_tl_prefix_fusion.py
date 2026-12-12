"""CPU tests for the **prefix fusion** in the TileLang G2 arm (``gbsa_qsa_tl``).

The change under test: the TL arm used to launch two kernels per G2 call -- the standalone
prefix kernel (``_build_prefix`` / ``gbsa_qsa._prefix_kernel``, 2.42 us at 16 requests on device)
and then the compressor.  The prefix cumsum now runs in the compressor's own block prologue, so
the TL arm issues **one** launch, like the Triton arm (which structurally cannot fold it: its G2
kernel takes ``prefix`` as an input argument).  Design note and expected effect:
``docs/topics/platform_facts.md`` §3 (original ``docs/design/tl_slow_shapes_rootcause_20261211.md`` §2.2/§2.8, 已归档).

Two claims, both checked here on a CPU box (no NPU, no device compile):

1. **The launch disappeared.**  This is a statement about the *launch plan*, so it is checked
   three ways rather than by grepping one file for one word:

   * the AST of ``launch_g2_tl`` calls ``kern`` exactly once and never names
     ``group_prefix_tl`` / ``_prefix_kernel`` -- the plan itself has one launch node;
   * with ``_g2_kernel`` replaced by a spy and ``group_prefix_tl`` replaced by a bomb, the real
     ``launch_g2_tl`` runs on CPU tensors, records exactly one launch, and does not explode;
   * the emitted TIR of the fused kernel (``_build_g2(...).script()`` is frontend-only, so it
     does not touch a card) contains one ``prim_func`` and one ``blockIdx.x`` loop -- one kernel
     -- whose prologue reads ``QSL`` **before** the first ``RAW`` load and whose ``GP`` buffer is
     written only.

2. **The arithmetic is bitwise identical.**  ``_prefix_standalone_order`` and
   ``_prefix_fused_order`` are pure-torch transcriptions of the two kernels: the standalone one
   is ``res[r] = 0; for j in range(r + 1): res[r] += ceil(qsl[j+1] - qsl[j], ratio)``, the fused
   one splits that into a per-request count vector (same expression, same int32 type) and the
   same ascending accumulation.  They are ``torch.equal`` for every shape in the bench family,
   and both are also equal to a third order (``cumsum``): these counts are non-negative and tiny,
   so int32 addition is exact and no order can change a bit.  That is why the fusion is bitwise
   by construction and not by tolerance.

Run::

    .work/qwen4/venv/bin/python -m pytest tests/test_gbsa_qsa_tl_prefix_fusion.py -v
"""

from __future__ import annotations

import ast
import inspect
import textwrap
import types

import pytest
import torch

from tileinfer.providers.capability import gbsa_qsa, gbsa_qsa_tl

#: Frontend-only (no device, no ``tilelang.compile``) TIR checks need the tilelang import the
#: arm itself needs.  Without it the arm cannot run at all, so those cases skip rather than lie.
needs_tilelang = pytest.mark.skipif(
    not gbsa_qsa_tl._TL, reason=f"tilelang is not importable here: {gbsa_qsa_tl._TL_ERR}")


# ============================================================================================
# 1. the launch plan: one launch, and it is not the prefix kernel
# ============================================================================================


def test_launch_plan_of_launch_g2_tl_is_one_launch():
    """Parse ``launch_g2_tl`` and count what it launches.

    A plain substring grep would pass on a plan that still launched the prefix through an alias,
    so the function is parsed: every ``ast.Call`` is collected, the launch is the one call whose
    callee is the local kernel object (``kern``), and no call may name a prefix entry point.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(gbsa_qsa_tl.launch_g2_tl)))
    called = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]

    assert "group_prefix_tl" not in called, f"the TL G2 plan still launches the prefix: {called}"
    assert "_prefix_kernel" not in called, f"the TL G2 plan still launches the prefix: {called}"
    assert called.count("kern") == 1, f"expected exactly one device launch, got {called}"
    # the builder lookup is a compile-cache hit, not a launch, and there is exactly one of them
    assert called.count("_g2_kernel") == 1, called


def test_module_has_no_prefix_call_site_in_the_tl_g2_path():
    """``group_prefix_tl`` must survive only for ``gbsa_qsa``'s Triton-path seam.

    Checked on the AST rather than on the text: the docstring is allowed to *explain* the fusion
    (and does name both entry points), but no code path may reference them.
    """
    source = inspect.getsource(gbsa_qsa_tl)
    tree = ast.parse(textwrap.dedent(inspect.getsource(gbsa_qsa_tl.launch_g2_tl)))
    referenced = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    referenced |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for token in ("group_prefix_tl", "_prefix_kernel"):
        assert token not in referenced, f"launch_g2_tl still references {token}"
    # the function itself is kept (the Triton arm and the device probe use it)
    assert "def group_prefix_tl(" in source
    assert "group_prefix_tl" in gbsa_qsa_tl.__all__


class _SpyKernel:
    """Records how many times, and with what, the compiled G2 kernel is called."""

    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))


def _cpu_g2_arguments(rows=16, num_requests=16, head_dim=128):
    """The production argument list, CPU tensors, decode shape (``[1] * 16`` requests)."""
    qsl = torch.arange(0, num_requests + 1, dtype=torch.int32)
    raw_keys = torch.zeros(rows, 1, head_dim, dtype=torch.bfloat16)
    return dict(
        raw_keys=raw_keys,
        raw_positions=torch.zeros(rows, 1, 3, dtype=torch.int64),
        compressor_state_cache=torch.zeros(8, 128, 1, head_dim, dtype=torch.bfloat16),
        rope_cache=torch.zeros(8, 128, 1, 3, dtype=torch.int64),
        compressor_state_block_table=torch.zeros(num_requests, 1, dtype=torch.int32),
        token_to_req=torch.arange(rows, dtype=torch.int32),
        query_start_loc=qsl,
        logical_positions=torch.arange(rows, dtype=torch.int64),
        compressed_slots=torch.full((rows,), -1, dtype=torch.int64),
        norm_weight=torch.zeros(head_dim, dtype=torch.bfloat16),
        rotary_cache=torch.zeros(4096, 64, dtype=torch.bfloat16),
        compressed_cache=torch.zeros(16, 128, 1, head_dim, dtype=torch.bfloat16),
    )


def test_exactly_one_launch_on_cpu_tensors(monkeypatch):
    """Drive the real function with a spy; the prefix entry point is a bomb, not a stub."""
    spy = _SpyKernel()
    monkeypatch.setattr(gbsa_qsa_tl, "_g2_kernel", lambda *a, **k: spy)
    monkeypatch.setattr(gbsa_qsa_tl, "group_prefix_tl",
                        lambda *a, **k: pytest.fail("the standalone TL prefix kernel was launched"))
    monkeypatch.setattr(gbsa_qsa_tl, "_prefix_kernel",
                        lambda *a, **k: pytest.fail("the standalone TL prefix kernel was built"))

    args = _cpu_g2_arguments()
    prefix = gbsa_qsa_tl.launch_g2_tl(
        args["raw_keys"], args["raw_positions"], args["compressor_state_cache"],
        args["rope_cache"], args["compressor_state_block_table"], args["token_to_req"],
        args["query_start_loc"], args["logical_positions"], args["compressed_slots"],
        args["norm_weight"], args["rotary_cache"], args["compressed_cache"],
        rows=16, ratio=4, num_compressor_state_blocks=8, num_requests=16,
        rotary_dim=64, mrope_h=11, mrope_w=10, rotary_rows=4096)

    assert len(spy.calls) == 1, f"expected one launch, got {len(spy.calls)}"
    launch_args = spy.calls[0][0]
    # 13 tensors + 6 scalars: the compressor's ABI, unchanged by the fusion
    assert len(launch_args) == 19, len(launch_args)
    # ``GP`` is now the *output* the kernel publishes into, and it is the tensor returned
    assert launch_args[12] is prefix
    assert prefix.dtype is torch.int32 and prefix.numel() == 16
    # no prefilled values: the tensor is scratch the kernel writes, never an input it reads
    assert prefix.device.type == "cpu"


def test_a_supplied_prefix_is_used_as_the_publish_target(monkeypatch):
    """A caller with a capture-safe buffer passes it; nothing is allocated and nothing is read."""
    spy = _SpyKernel()
    monkeypatch.setattr(gbsa_qsa_tl, "_g2_kernel", lambda *a, **k: spy)
    args = _cpu_g2_arguments()
    mine = torch.full((16,), -7, dtype=torch.int32)
    out = gbsa_qsa_tl.launch_g2_tl(
        args["raw_keys"], args["raw_positions"], args["compressor_state_cache"],
        args["rope_cache"], args["compressor_state_block_table"], args["token_to_req"],
        args["query_start_loc"], args["logical_positions"], args["compressed_slots"],
        args["norm_weight"], args["rotary_cache"], args["compressed_cache"],
        rows=16, ratio=4, num_compressor_state_blocks=8, num_requests=16,
        rotary_dim=64, mrope_h=11, mrope_w=10, rotary_rows=4096, prefix=mine)
    assert out is mine and spy.calls[0][0][12] is mine
    assert int(mine[0]) == -7, "the host must not fill it: the kernel owns those words now"


@needs_tilelang
@pytest.mark.parametrize("ratio", [1, 4])
def test_fused_tir_is_one_kernel_with_the_prefix_in_its_prologue(ratio):
    """The emitted TIR: one kernel, prefix cumsum in the prologue, ``GP`` write-only."""
    script = gbsa_qsa_tl._build_g2(32, 1, 128, 64, ratio, 11, 10, 1e-6).script()

    # ---- one kernel: one prim_func, one block-binding loop -------------------------------
    assert script.count("@T.prim_func") == 1, "the fused kernel must be a single prim_func"
    assert script.count('thread="blockIdx.x"') == 1, "the fused kernel must be a single launch"

    # ---- the prefix arithmetic is in the prologue, before the first dependent load -------
    first_qsl, first_raw = script.index("QSL["), script.index("RAW[")
    assert first_qsl < first_raw, "the prefix must be computed before the first RAW load"
    # phase 1: the standalone kernel's per-request expression, same int32 type, same `//`
    assert "cnt[r] = T.if_then_else(r < num_requests" in script
    assert "QSL[T.min(r + 1, num_requests)] - QSL[T.min(r, num_requests)]" in script
    if ratio > 1:  # the frontend folds `+ 1 - 1` and `// 1` away for ratio == 1
        assert f"+ {ratio} - 1) // {ratio}" in script, "the ceil-div expression changed"
    # phase 2: the standalone kernel's ascending accumulation, term for term
    assert "for j in range(r + 1)" in script
    assert "gp[r] = gp[r] + cnt[j]" in script
    assert "gp[r] = 0" in script

    # ---- GP is an output now: exactly one occurrence, and it is a store ------------------
    assert script.count("GP[") == 1, "GP must be written, never read"
    assert "GP[r] = gp[r]" in script
    assert "gp[r] = GP[" not in script and "= GP[" not in script


@needs_tilelang
def test_the_standalone_kernel_and_the_prologue_use_the_same_count_expression():
    """Structural half of the bitwise claim: the term is literally the same expression.

    The standalone kernel evaluates ``(qsh[j + 1] - qsh[j] + ratio - 1) // ratio`` per term; the
    prologue evaluates ``(QSL[r + 1] - QSL[r] + ratio - 1) // ratio`` once per request into
    ``cnt``.  Same operands, same int32 type, same floor-div: the *values* are equal, so the only
    question left is the accumulation order -- which is the same as well (ascending ``j``).
    """
    standalone = gbsa_qsa_tl._build_prefix(gbsa_qsa_tl.PREFIX_CAP).script()
    fused = gbsa_qsa_tl._build_g2(32, 1, 128, 64, 4, 11, 10, 1e-6).script()

    assert "(qsh[j + 1] - qsh[j] + ratio - 1) // ratio" in standalone
    assert "for j in range(r + 1)" in standalone and "res[r] = res[r] +" in standalone
    assert "(QSL[T.min(r + 1, num_requests)] - QSL[T.min(r, num_requests)] + 4 - 1) // 4" in fused
    assert "for j in range(r + 1)" in fused
    # both start the accumulator at zero and add ascending, one term at a time
    assert "res[r] = 0" in standalone and "gp[r] = 0" in fused


# ============================================================================================
# 2. the arithmetic: both orders, bitwise, on CPU
# ============================================================================================


def _prefix_standalone_order(qsl: torch.Tensor, ratio: int) -> torch.Tensor:
    """``_build_prefix``'s kernel, transcribed: lane r re-sums its own r+1 counts, ascending.

    Mirrors the *statements* of the TileLang kernel: ``stage qsh`` (an int32 copy of QSL, zero
    past the runtime count), ``res[r] = 0``, then ``res[r] = res[r] + ceil(qsh[j+1]-qsh[j])``
    for ``j`` in ``0..r`` -- int32 throughout, so a transcription, not an approximation.
    """
    n = int(qsl.numel()) - 1
    cap = gbsa_qsa_tl.PREFIX_CAP
    qsh = torch.zeros(cap + 1, dtype=torch.int32)
    for r in range(cap + 1):
        qsh[r] = qsl[r] if r <= n else 0
    out = torch.zeros(n, dtype=torch.int32)
    for r in range(n):
        acc = torch.zeros((), dtype=torch.int32)
        for j in range(r + 1):
            acc = acc + (qsh[j + 1] - qsh[j] + (ratio - 1)) // ratio
        out[r] = acc
    return out


def _prefix_fused_order(qsl: torch.Tensor, ratio: int) -> torch.Tensor:
    """The G2 prologue, transcribed: one count vector, then the same ascending scan.

    The TIR clamps the QSL index with ``T.min(.., num_requests)`` for the lanes past the runtime
    count and discards their value with the predicate, so the transcription does the same.
    """
    n = int(qsl.numel()) - 1
    cap = gbsa_qsa_tl.PREFIX_CAP
    cnt = torch.zeros(cap, dtype=torch.int32)
    for r in range(cap):
        if r < n:
            lo = qsl[min(r, n)]
            hi = qsl[min(r + 1, n)]
            cnt[r] = (hi - lo + (ratio - 1)) // ratio
        else:
            cnt[r] = 0
    gp = torch.zeros(n, dtype=torch.int32)
    for r in range(n):
        gp[r] = 0
        for j in range(r + 1):
            gp[r] = gp[r] + cnt[j]
    return gp


def _prefix_third_order(qsl: torch.Tensor, ratio: int) -> torch.Tensor:
    """A third order (vectorised cumsum) -- the Triton arm's shape, for the order argument."""
    lengths = (qsl[1:] - qsl[:-1]).to(torch.int64)
    groups = (lengths + (ratio - 1)) // ratio
    return torch.cumsum(groups, 0).to(torch.int32)


def _qsl(lengths) -> torch.Tensor:
    lens = torch.tensor(list(lengths), dtype=torch.int32)
    qsl = torch.zeros(lens.numel() + 1, dtype=torch.int32)
    qsl[1:] = torch.cumsum(lens, 0)
    return qsl


#: Every shape family the bench and the seam can produce: the bench's 16 requests of length 1
#: (``prefix.16req`` / ``g2.decode.rows16``), 481-token chunks (``g2.prefill.rows7681``), mixed
#: lengths, zero-length requests (the reason the prefix is *inclusive*), single requests, and the
#: compiled-capacity bound ``PREFIX_CAP - 1``.
_SHAPES = {
    "bench-decode-16x1": [1] * 16,
    "bench-prefill-16x481": [481] * 16,
    "mixed": [3, 0, 7, 1, 64, 5, 0, 2, 9, 1, 1, 128, 17, 4, 2, 6],
    "zeros-in-front": [0, 0, 0, 5, 5],
    "single": [1],
    "two-requests": [2, 3],
    "cap-255": [4] * 255,
}


@needs_tilelang
@pytest.mark.parametrize("ratio", [1, 2, 4, 8])
@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_prefix_both_orders_are_bitwise_equal(shape, ratio):
    """The fused prologue and the standalone kernel agree bit for bit, at every bench shape."""
    qsl = _qsl(_SHAPES[shape])
    standalone = _prefix_standalone_order(qsl, ratio)
    fused = _prefix_fused_order(qsl, ratio)
    third = _prefix_third_order(qsl, ratio)
    assert torch.equal(fused, standalone), f"{shape} ratio={ratio}: fused order differs"
    assert torch.equal(third, standalone), f"{shape} ratio={ratio}: cumsum order differs"
    assert fused.dtype is torch.int32 and standalone.dtype is torch.int32


@needs_tilelang
@pytest.mark.parametrize("ratio", [1, 2, 4, 8])
def test_prefix_matches_the_shipped_torch_reference(ratio):
    """The same values as ``gbsa_qsa.group_prefix``'s CPU branch, i.e. the torch reference."""
    for shape in sorted(_SHAPES):
        qsl = _qsl(_SHAPES[shape])
        want = gbsa_qsa.group_prefix(qsl, ratio)
        assert torch.equal(_prefix_fused_order(qsl, ratio), want), f"{shape} ratio={ratio}"
        assert torch.equal(_prefix_standalone_order(qsl, ratio), want), f"{shape} ratio={ratio}"


@needs_tilelang
def test_prefix_values_never_overflow_int32():
    """Why the order argument is airtight here: the counts are tiny, so int32 addition is exact.

    ``PREFIX_CAP - 1`` requests over at most 8192 tokens gives a prefix of at most 8192 (ratio 1)
    or 2048 (ratio 4).  Far below ``2**31 - 1``, so no wrap can exist for an order to disagree on.
    """
    qsl = _qsl([8192 // (gbsa_qsa_tl.PREFIX_CAP - 1)] * (gbsa_qsa_tl.PREFIX_CAP - 1))
    for ratio in (1, 4):
        fused = _prefix_fused_order(qsl, ratio)
        assert int(fused.max()) <= 8192
        assert torch.equal(fused, _prefix_standalone_order(qsl, ratio))


# ============================================================================================
# 3. the seam around it: the gate is untouched, and the kept function is still wired
# ============================================================================================


@pytest.mark.parametrize("raw,expected", [
    ("1", True), ("true", True), (" On ", True), ("0", False), ("", False), ("tilelang", False),
])
def test_env_gate_is_unchanged(monkeypatch, raw, expected):
    monkeypatch.setenv(gbsa_qsa_tl.TL_ENV, raw)
    assert gbsa_qsa_tl.enabled() is expected
    assert gbsa_qsa.tl_enabled() is expected


def test_gate_defaults_off(monkeypatch):
    monkeypatch.delenv(gbsa_qsa_tl.TL_ENV, raising=False)
    assert gbsa_qsa_tl.enabled() is False
    assert gbsa_qsa.tl_enabled() is False


class _NpuishDevice:
    type = "npu"


class _NpuishQsl:
    """Just enough surface for ``group_prefix`` to take its on-device branch."""

    device = _NpuishDevice()

    def numel(self) -> int:
        return 5


def test_group_prefix_tl_is_still_the_tl_arm_of_group_prefix(monkeypatch):
    """The kept function is not dead code: ``gbsa_qsa.group_prefix`` still routes to it."""
    seen = []

    def fake_group_prefix_tl(qsl, ratio, out=None):
        seen.append((qsl, ratio))
        return "tl-prefix"

    module = types.SimpleNamespace(group_prefix_tl=fake_group_prefix_tl)
    monkeypatch.setattr(gbsa_qsa, "tl_module", lambda: module)
    monkeypatch.setattr(gbsa_qsa, "_TL", {"module": module, "error": "", "calls": 0,
                                          "tl_calls": 0, "fallbacks": 0, "fallback_reason": ""})
    monkeypatch.setenv(gbsa_qsa.TL_ENV, "1")

    qsl = _NpuishQsl()
    assert gbsa_qsa.group_prefix(qsl, 4) == "tl-prefix"
    assert seen == [(qsl, 4)]
