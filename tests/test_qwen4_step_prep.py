"""R57 ``step.prep.qsa``: the string transforms, the switches, the fail-closed gate, and the
R72 fixes (captured fallback arm, self-report row, live counters, SIGTERM manifest, slot tail).

The device-side bitwise probe lives in ``.work/qwen4/design/raw/r57_w_gate.py`` (78/78
``torch.equal`` cases); this file keeps the parts that must hold on a **CPU-only** box:
the two source transforms are pure string functions, and a half-applied transform must raise
rather than produce a kernel that silently keeps a CUDA intrinsic.

The transform tests are not ceremony: both anchors are exact and version-sensitive, which is the
whole reason ``install()`` is allowed to fail closed on them.  A test that only asserted
"transform_source returns a string" would pass on a transform that changed nothing.

The R72 tests below are the ones that had to be able to go red before the fix:
``test_install_before_the_qsa_import_captures_the_torch_fallback`` fails on the old
``_ORIG_METADATA_TORCH = current`` line, ``test_slot_mapping_tail_is_pad_after_a_shrinking_step``
fails without the high-water mark, and ``test_no_counter_is_declared_without_an_increment`` fails
on ``metadata_rebinds``.  The old W-gate could not see any of them: it imported ``qsa`` *before*
``install()``, i.e. the opposite of the real service order (R71 §1.6).
"""
from __future__ import annotations

import builtins
import json
import math
import os
import sys
import types

import pytest

from tileinfer.providers.capability import qwen4_step_prep as Q4

#: A stand-in with the vendor kernel's exact PDL layout (indentation included): the wait inside
#: an ``if launch_pdl:`` at function level, and the two ``gdc_launch_dependents`` sites -- one
#: 8-space ``if`` inside the work block, one inside a function-level ``else:``.  The trailing
#: newline is deliberately absent on the last line: ``inspect.getsource`` can return it that way
#: and that exact case broke the transform once.
VENDOR_KERNEL = '''@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_tokens",
    ]
)
def _build_qsa_metadata_kernel(
    token_to_req_ptr,
    logical_positions_ptr,
    launch_pdl: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    pid = tl.program_id(0)
    token_idx = pid * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    if token_to_req_ptr is not None:
        if launch_pdl:
            # Let the dependent grid start launch setup while these CTAs finish
            # stores; its gdc_wait still orders access to the completed metadata.
            tl.extra.cuda.gdc_launch_dependents()

        tl.store(token_to_req_ptr + token_idx, 0)

    else:
        if launch_pdl:
            # A dependent grid launches only after every CTA has signaled.
            tl.extra.cuda.gdc_launch_dependents()'''


def test_transform_removes_all_three_pdl_sites():
    out = Q4.transform_source(VENDOR_KERNEL)
    assert "tl.extra.cuda" not in out
    assert "gdc_wait" not in out and "gdc_launch_dependents" not in out
    # the guards go with them, or the `if launch_pdl:` bodies would be empty blocks
    assert out.count("if launch_pdl") == 0
    # ... and nothing else moves
    assert "token_idx = pid * TOKEN_BLOCK_SIZE" in out
    assert "def _build_qsa_metadata_kernel(" in out
    assert "launch_pdl: tl.constexpr," in out, "the parameter must stay, the args are positional"


def test_transform_keeps_the_decorator_and_its_do_not_specialize():
    decorator, body = Q4.split_decorator(VENDOR_KERNEL)
    assert decorator.lstrip().startswith("@triton.jit(")
    assert "do_not_specialize=[" in decorator
    assert body.lstrip().startswith("def _build_qsa_metadata_kernel(")
    # Dropping the decorator would make Triton specialise on the *values* of num_reqs /
    # num_tokens, i.e. compile a new variant per batch shape.
    transformed = Q4.transform_source(decorator + "\n" + body)
    assert "do_not_specialize" in transformed


def test_transform_is_idempotent_on_its_own_output():
    once = Q4.transform_source(VENDOR_KERNEL)
    with pytest.raises(RuntimeError):
        # A second pass must fail closed rather than silently succeed: the anchors are gone,
        # and a transform that "succeeds" on already-transformed source cannot detect drift.
        Q4.transform_source(once)


def test_transform_fails_closed_when_an_anchor_is_missing():
    damaged = VENDOR_KERNEL.replace("        tl.extra.cuda.gdc_wait()\n", "")
    with pytest.raises(RuntimeError):
        Q4.transform_source(damaged)


def test_transform_fails_closed_when_a_cuda_reference_survives():
    leakage = VENDOR_KERNEL + "\n\ndef _other():\n    tl.extra.cuda.gdc_wait()\n"
    # Removing the three anchors still leaves this one, so the check must fire.
    with pytest.raises(RuntimeError):
        Q4.transform_source(leakage)


# --------------------------------------------------------------------------------------------
# seam 2: the ``_prepare_gbsa`` prefix
# --------------------------------------------------------------------------------------------

GBSA_SRC = '''    def _prepare_gbsa(self, layer, main, raw, *, full_graph, prepared_this_step):
        live_rows = int(main.num_actual_tokens)
        rows = int(raw.token_to_req.shape[0]) if full_graph else live_rows
        requests = int(raw.seq_lens.shape[0])
        token_to_req = raw.token_to_req[:rows].to(torch.int64)
        positions = raw.logical_positions[:rows]
        visible = torch.minimum(
            positions.add(1).clamp_min(0),
            raw.seq_lens[token_to_req],
        ).to(torch.int32)
        counts = visible.floor_divide(GBSA_COMPRESS_RATIO)
        max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
        counts = counts.clamp_max(max_groups)
        signature = (rows, requests)
        return visible, counts
'''


def test_gbsa_transform_replaces_the_block_and_drops_the_dead_cast():
    from tileinfer.bridge.qwen4_step_prep import transform_gbsa_source

    out = transform_gbsa_source(GBSA_SRC)
    assert "torch.minimum(" not in out
    assert "raw.seq_lens[token_to_req]" not in out
    # The int64 cast had exactly one consumer (the gather above); leaving it would be nine dead
    # launches per step, so it must be gone rather than merely unused.
    assert ".to(torch.int64)" not in out
    assert "_tileinfer_visible_counts(" in out
    # max_groups is still computed by the vendor expression, and still before the fused call
    assert "layer.indexer.token_topk // layer.indexer.compress_ratio" in out
    assert out.index("max_groups =") < out.index("_tileinfer_visible_counts(")
    # everything else is byte identical
    for kept in ("live_rows = int(main.num_actual_tokens)", "signature = (rows, requests)",
                 "return visible, counts"):
        assert kept in out


def test_gbsa_transform_fails_closed_on_anchor_drift():
    from tileinfer.bridge.qwen4_step_prep import transform_gbsa_source

    with pytest.raises(RuntimeError):
        transform_gbsa_source(GBSA_SRC.replace("positions.add(1).clamp_min(0)",
                                               "positions.add(1).clamp_(min=0)"))


# --------------------------------------------------------------------------------------------
# switches and the launch-count guarantees
# --------------------------------------------------------------------------------------------

def test_configure_from_env_reads_the_three_switches(monkeypatch):
    for name in ("TILEINFER_STEP_PREP_QSA", "TILEINFER_DISABLE_QWEN4_STEP_PREP",
                 "TILEINFER_STEP_PREP_MANIFEST", "TILEINFER_STEP_PREP_MANIFEST_EVERY"):
        monkeypatch.delenv(name, raising=False)
    assert Q4 is not None
    from tileinfer.bridge import qwen4_step_prep as SP

    # R103: unset is *on*.  ``explicit`` is what separates a deliberate 0 from the default, so
    # that "not this model" can stay quiet while "somebody asked for it" is reported.
    assert SP.configure_from_env() == {
        "enabled": True, "disabled": False, "explicit": False,
        "manifest": False, "manifest_every": 0,
    }
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_STEP_PREP", "1")
    assert SP.configure_from_env()["disabled"] is True
    monkeypatch.setenv("TILEINFER_STEP_PREP_MANIFEST", "true")
    assert SP.configure_from_env()["manifest"] is True
    # R72 item 4, second belt: "every N calls" is a number, junk parses to off (never raises)
    monkeypatch.setenv("TILEINFER_STEP_PREP_MANIFEST_EVERY", "250")
    assert SP.configure_from_env()["manifest_every"] == 250
    monkeypatch.setenv("TILEINFER_STEP_PREP_MANIFEST_EVERY", "not-a-number")
    assert SP.configure_from_env()["manifest_every"] == 0


def _all_step_prep_envs(monkeypatch) -> None:
    for name in ("TILEINFER_STEP_PREP_QSA", "TILEINFER_DISABLE_QWEN4_STEP_PREP",
                 "TILEINFER_STEP_PREP_MANIFEST", "TILEINFER_STEP_PREP_MANIFEST_EVERY",
                 "TILEINFER_STEP_PREP_QSA_CONTROL", "TILEINFER_STEP_PREP_QSA_POLL_EVERY"):
        monkeypatch.delenv(name, raising=False)


def test_the_enable_switch_is_three_valued_and_on_is_the_default(monkeypatch):
    """R103: **unset = on**, ``0|false|no|off`` = off, ``1|true|yes|on`` = on, junk = off.

    The default flipped because the B2 device judgement PASSed, so this test pins the whole
    value table rather than one branch: the failure a default-on switch invites is an operator
    who believes a typo turned it off, which is why junk fails closed and warns once.
    """
    from tileinfer.bridge import qwen4_step_prep as SP

    _all_step_prep_envs(monkeypatch)
    assert SP.configure_from_env()["enabled"] is True
    assert SP.configure_from_env()["explicit"] is False

    for value in ("0", "false", "no", "off", "FALSE", " off "):
        monkeypatch.setenv("TILEINFER_STEP_PREP_QSA", value)
        assert SP.configure_from_env()["enabled"] is False, value
        assert SP.configure_from_env()["explicit"] is True, value

    for value in ("1", "true", "yes", "on", "ON"):
        monkeypatch.setenv("TILEINFER_STEP_PREP_QSA", value)
        assert SP.configure_from_env()["enabled"] is True, value

    # Unparseable -> fail closed.  The default already is on, so the accident this prevents is
    # not "armed by a typo" but "believed off while it stays on": it is off, and it says so.
    monkeypatch.setattr(SP, "_BAD_VALUE_WARNED", False)
    monkeypatch.setenv("TILEINFER_STEP_PREP_QSA", "yes-please")
    assert SP.configure_from_env()["enabled"] is False
    assert SP._BAD_VALUE_WARNED is True


def test_install_is_on_by_default_before_any_vendor_import(monkeypatch):
    """With no env at all, ``install()`` proceeds to bind instead of short-circuiting.

    The old contract was the opposite (``disabled by default: set ...=1``), and that is exactly
    why the optimisation shipped but was never selected: no start script set the variable.
    """
    from tileinfer.bridge import qwen4_step_prep as SP

    _all_step_prep_envs(monkeypatch)
    saved = dict(SP._STATE)
    SP._STATE.update(_FRESH_STATE)
    seen = []
    monkeypatch.setattr(SP, "_install_metadata_seam",
                        lambda report: seen.append("metadata") or False)
    monkeypatch.setattr(SP, "_install_gbsa_seam", lambda report: seen.append("gbsa") or True)
    monkeypatch.setattr(SP, "_arm_toggle_from_env", lambda: None)
    try:
        result = SP.install()
        assert seen == ["metadata", "gbsa"], "the unset switch must reach the binders"
        assert result["installed"] is True
        assert result["disabled"] is False
        assert "disabled" not in result["reason"]
    finally:
        SP._STATE.clear()
        SP._STATE.update(saved)


def test_an_explicit_zero_turns_install_off_without_importing_anything(monkeypatch):
    """``TILEINFER_STEP_PREP_QSA=0`` is the documented opt-out, and it is not "default off"."""
    import builtins

    from tileinfer.bridge import qwen4_step_prep as SP

    _all_step_prep_envs(monkeypatch)
    monkeypatch.setenv("TILEINFER_STEP_PREP_QSA", "0")
    original_import = builtins.__import__

    def _poisoned(name, *args, **kwargs):
        if "vllm" in name:
            raise AssertionError(f"install() imported {name} with the switch explicitly off")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _poisoned)
    saved = dict(SP._STATE)
    SP._STATE.update(_FRESH_STATE)
    try:
        result = SP.install()
        assert result["installed"] is False
        assert result["reason"].startswith("disabled by TILEINFER_STEP_PREP_QSA=0")
        assert "default is on" in result["reason"], result["reason"]
    finally:
        SP._STATE.clear()
        SP._STATE.update(saved)


def test_disable_env_short_circuits_install_before_any_vendor_import(monkeypatch):
    """The rollback arm must not import vllm or vllm-ascend at all."""
    from tileinfer.bridge import qwen4_step_prep as SP

    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_STEP_PREP", "1")
    state = {"installed": False, "disabled": False, "reason": "not attempted",
             "metadata_seam": False, "gbsa_seam": False}
    saved = dict(SP._STATE)
    SP._STATE.update(state)
    try:
        result = SP.install()
        assert result["installed"] is False
        assert result["disabled"] is True
        assert result["reason"].startswith("disabled by TILEINFER_DISABLE_QWEN4_STEP_PREP")
    finally:
        SP._STATE.clear()
        SP._STATE.update(saved)


def test_gate_rejects_shapes_outside_the_int32_proof():
    """The gate is the only thing between a new batch shape and a wrong answer, so its
    rejections are pinned one by one (design §4.2)."""
    torch = pytest.importorskip("torch")
    from tileinfer.bridge.qwen4_step_prep import _gate_metadata

    class _Meta:
        num_actual_tokens = 16
        query_start_loc = torch.zeros(5, dtype=torch.int32)
        block_table_tensor = torch.zeros((4, 64), dtype=torch.int32)
        slot_mapping = torch.zeros(16, dtype=torch.int64)

    meta = _Meta()
    assert _gate_metadata(meta, 128, 4, 0, None) is None
    assert _gate_metadata(meta, 128, 3, 0, None) is not None      # ratio not in (1,2,4,8)
    assert _gate_metadata(meta, 0, 4, 0, None) is not None        # storage_block_size <= 0
    assert _gate_metadata(meta, 128, 4, -1, None) is not None     # negative ring
    # int32 is what the vllm-ascend v2 runner actually passes, and the kernel only reads it
    # (``>= 0``) into the vendor's int64 buffer, so it must pass; a non-integer must not.
    meta.slot_mapping = torch.zeros(16, dtype=torch.int32)
    assert _gate_metadata(meta, 128, 4, 0, None) is None
    meta.slot_mapping = torch.zeros(16, dtype=torch.float32)
    assert _gate_metadata(meta, 128, 4, 0, None) is not None      # slot_mapping not int32/int64
    meta.slot_mapping = torch.zeros(16, dtype=torch.int64)
    meta.block_table_tensor = torch.zeros((4, 8193), dtype=torch.int32)
    assert _gate_metadata(meta, 128, 4, 0, None) is not None      # over the int32 proof
    meta.block_table_tensor = torch.zeros((4, 64), dtype=torch.int32)
    meta.num_actual_tokens = 0
    assert _gate_metadata(meta, 128, 4, 0, None) is not None      # empty batch -> vendor


@pytest.mark.skipif(
    os.environ.get("TILEINFER_RUN_NPU_TESTS", "") != "1",
    reason="device lane; run .work/qwen4/design/raw/r57_w_gate.py for the full 78-case matrix",
)
def test_visible_counts_kernel_matches_the_vendor_lines_on_device():
    torch = pytest.importorskip("torch")
    import torch_npu  # noqa: F401

    dev = torch.device("npu:0")
    g = torch.Generator().manual_seed(11)
    rows, requests, max_groups = 3200, 16, 4
    seq_lens = torch.randint(0, 4200, (requests,), generator=g).to(torch.int32).to(dev)
    t2r = torch.randint(0, requests, (rows,), generator=g).to(torch.int32).to(dev)
    t2r[torch.rand(rows, generator=g) < 0.3] = -1      # padding rows: negative index wrap
    pos = torch.randint(-1, 4000, (rows,), generator=g).to(torch.int64).to(dev)
    pos[torch.rand(rows, generator=g) < 0.15] = -1
    ref_v, ref_c = Q4.visible_counts_torch(t2r, pos, seq_lens, rows, max_groups, 4)
    got_v, got_c = Q4.launch_visible_counts(t2r, pos, seq_lens, rows, max_groups, 4)
    assert torch.equal(ref_v, got_v)
    assert torch.equal(ref_c, got_c)


# --------------------------------------------------------------------------------------------
# R72: the install/ordering fixes.  These use a stand-in vendor module instead of the installed
# vLLM so the *order* can be reproduced exactly -- that order is the bug.
# --------------------------------------------------------------------------------------------

_FRESH_STATE = {
    "installed": False,
    "reason": "not attempted",
    "disabled": False,
    "metadata_seam": False,
    "gbsa_seam": False,
    "vendor_source_len": 0,
    "gbsa_transform": "not attempted",
    "fallback_target": None,
    # R103: whether the model is one the capability covers.  ``True`` is the "nothing is known
    # yet" value -- the quiet not-applicable path is the *exception*, set only by ``install()``
    # after it has established that neither vendor qwen4 module exists.
    "applicable": True,
}


@pytest.fixture
def step_prep(monkeypatch):
    """``tileinfer.bridge.qwen4_step_prep`` with its process globals reset, restored afterwards."""
    from tileinfer.bridge import qwen4_step_prep as SP

    saved = (
        dict(SP._STATE), dict(SP._COUNTERS),
        SP._ORIG_METADATA_TORCH, SP._ORIG_METADATA_CURRENT, SP._OURS, SP._ORIG_PREPARE_GBSA,
        dict(SP._PRIMED_BUFFERS), set(SP._FALLBACK_SHAPES),
        SP._MANIFEST_DUMPED, SP._SIGTERM_PREV, SP._MANIFEST_EVERY,
        dict(SP._GATE_REASONS),
        {k: (dict(v) if isinstance(v, dict) else v) for k, v in SP._GATE_PROBES.items()},
        SP._MANIFEST_ARMED,
    )
    SP._STATE.clear()
    SP._STATE.update(_FRESH_STATE)
    for key in SP._COUNTERS:
        SP._COUNTERS[key] = 0
    SP._ORIG_METADATA_TORCH = None
    SP._ORIG_METADATA_CURRENT = None
    SP._OURS = None
    SP._PRIMED_BUFFERS.clear()
    SP._FALLBACK_SHAPES.clear()
    SP._MANIFEST_DUMPED = False
    SP._SIGTERM_PREV = None
    SP._MANIFEST_EVERY = 0
    SP._GATE_REASONS.clear()
    SP._GATE_PROBES.update({"pass": None, "fail": None})
    SP._MANIFEST_ARMED = False
    try:
        yield SP
    finally:
        SP._STATE.clear()
        SP._STATE.update(saved[0])
        for key in SP._COUNTERS:
            SP._COUNTERS[key] = saved[1].get(key, 0)
        (SP._ORIG_METADATA_TORCH, SP._ORIG_METADATA_CURRENT, SP._OURS,
         SP._ORIG_PREPARE_GBSA) = saved[2], saved[3], saved[4], saved[5]
        SP._PRIMED_BUFFERS.clear()
        SP._PRIMED_BUFFERS.update(saved[6])
        SP._FALLBACK_SHAPES.clear()
        SP._FALLBACK_SHAPES.update(saved[7])
        SP._MANIFEST_DUMPED = saved[8]
        SP._SIGTERM_PREV = saved[9]
        SP._MANIFEST_EVERY = saved[10]
        SP._GATE_REASONS.clear()
        SP._GATE_REASONS.update(saved[11])
        SP._GATE_PROBES.update(saved[12])
        SP._MANIFEST_ARMED = saved[13]


def _fake_qsa_indexer(monkeypatch):
    """Vendor module *as it looks right after its own import*: the Triton path is the global.

    ``qsa_indexer.py:570-572`` assigns ``build_qsa_metadata = build_qsa_metadata_triton`` at
    import; ``qsa.py:823`` later reassigns it to ``_build_qsa_metadata_torch``.  That split is
    the whole point of the ordering test, so both objects and their names are the real ones.
    """
    module = types.ModuleType("vllm.models.qwen4_exp.common.qsa_indexer")
    calls = []

    def build_qsa_metadata_triton(*args, **kwargs):
        calls.append("triton")
        return "TRITON"

    def _build_qsa_metadata_torch(*args, **kwargs):
        calls.append("torch")
        return "TORCH"

    def _build_qsa_metadata_kernel(token_to_req_ptr, launch_pdl, TOKEN_BLOCK_SIZE):
        # Only ``inspect.getsource`` is used: the Triton build is stubbed out below, and the
        # transform of the real body is covered by the VENDOR_KERNEL tests at the top of the file.
        return None

    module.build_qsa_metadata = build_qsa_metadata_triton
    module._build_qsa_metadata_torch = _build_qsa_metadata_torch
    module._build_qsa_metadata_kernel = _build_qsa_metadata_kernel
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.common.qsa_indexer", module)
    # The compiler is not this test's subject and CPU boxes have no device; the capture/binding
    # logic (the actual bug) stays real.
    monkeypatch.setattr(Q4, "available", lambda src: (True, ""))
    monkeypatch.setattr(Q4, "metadata_kernel", lambda src: object())
    return module, calls, _build_qsa_metadata_torch, build_qsa_metadata_triton


class _EmptyBatch:
    """The cheapest gate rejection: ``num_actual_tokens == 0`` returns before any tensor work."""

    class _QSL:
        shape = (1,)

    num_actual_tokens = 0
    query_start_loc = _QSL()
    block_table_tensor = None


def _decode_batch(torch, num_tokens: int, slot_dtype=None):
    """A metadata record that passes ``_gate_metadata`` (so the *error* fallback is reachable).

    ``slot_dtype`` defaults to int64 (the dtype the vendor Triton arm saw upstream); the
    vllm-ascend v2 runner passes int32, so tests that model production pass it explicitly.
    """

    class _Meta:
        pass

    meta = _Meta()
    meta.num_actual_tokens = num_tokens
    meta.query_start_loc = torch.zeros(3, dtype=torch.int32)      # 2 requests
    meta.block_table_tensor = torch.zeros((2, 4), dtype=torch.int32)
    meta.slot_mapping = torch.zeros(num_tokens, dtype=slot_dtype or torch.int64)
    return meta


def test_install_before_the_qsa_import_captures_the_torch_fallback(monkeypatch, step_prep):
    """R71 §1.6 / R72 item 1: the real order is plugin-install **then** ``qsa.py`` import.

    The old code captured ``build_qsa_metadata`` *as it was at install time* -- the Triton PDL
    kernel -- so a gate rejection re-entered the path vllm-ascend itself replaced.  This test
    reproduces the service order (Triton global first, Torch swap second) and would fail on that
    line (captured name ``build_qsa_metadata_triton``, fallback calls ``['triton']``).
    """
    fake, calls, real_torch, real_triton = _fake_qsa_indexer(monkeypatch)
    SP = step_prep
    assert fake.build_qsa_metadata is real_triton       # state at plugin-install time

    assert SP._install_metadata_seam(None) is True

    # THE fix: the captured fallback is the Torch arm, not the Triton arm the global held.
    assert SP._ORIG_METADATA_TORCH is real_torch
    assert SP._ORIG_METADATA_TORCH is not real_triton
    assert SP._STATE["fallback_target"] == "_build_qsa_metadata_torch"
    assert fake.build_qsa_metadata is SP._build_qsa_metadata_ours

    # the late ``qsa.py:823`` assignment reads the attribute we already patched
    fake.build_qsa_metadata = fake._build_qsa_metadata_torch
    assert fake.build_qsa_metadata is SP._build_qsa_metadata_ours

    calls.clear()
    out = fake.build_qsa_metadata(_EmptyBatch(), None, None, None, None,
                                  storage_block_size=128, compress_ratio=4)
    assert out == "TORCH"
    assert calls == ["torch"], f"fallback arm called {calls}"
    assert SP._COUNTERS["metadata_fallback_gate"] == 1
    # the dump-time identity probe that replaced the old dead ``metadata_rebinds`` counter
    seams = SP.metrics()["seams"]
    assert seams["global_is_ours"] is True
    assert seams["torch_attr_is_ours"] is True
    assert seams["fallback"] == "_build_qsa_metadata_torch"


def test_the_error_fallback_also_uses_the_torch_arm(monkeypatch, step_prep):
    """The second fallback arm (``except`` after a kernel failure) captures the same object."""
    torch = pytest.importorskip("torch")
    fake, calls, _, _ = _fake_qsa_indexer(monkeypatch)
    SP = step_prep
    assert SP._install_metadata_seam(None) is True
    fake.build_qsa_metadata = fake._build_qsa_metadata_torch      # late qsa.py import

    def _boom(*args, **kwargs):
        raise RuntimeError("synthetic kernel failure")

    monkeypatch.setattr(SP, "_OURS", _boom)
    calls.clear()
    out = fake.build_qsa_metadata(_decode_batch(torch, 8), torch.empty(8, dtype=torch.int32),
                                  torch.empty(8, dtype=torch.int64),
                                  torch.empty(8, dtype=torch.int32),
                                  torch.empty(16, dtype=torch.int64),
                                  storage_block_size=128, compress_ratio=4)
    assert out == "TORCH"
    assert calls == ["torch"]
    assert SP._COUNTERS["metadata_fallback_error"] == 1


def test_slot_mapping_tail_is_pad_after_a_shrinking_step(monkeypatch, step_prep):
    """R71 §1.5 / R72 item 5: ``num_tokens`` shrinks inside one process (prefill -> decode).

    The resident ``slot_mapping_buffer`` is sized ``max_num_batched_tokens`` and lives for the
    process, so a "prime once" is only equivalent to the vendor's per-call ``out.fill_(-1)``
    while ``num_tokens`` never decreases.  The fused stub below writes ``[:n]`` only, exactly like
    the real kernel (the PDL transform does not change that store mask).
    """
    torch = pytest.importorskip("torch")
    SP = step_prep

    def _fused(meta, t2r, lp, vb, slot_mapping_buffer, **kwargs):
        n = int(meta.num_actual_tokens)
        slot_mapping_buffer[:n] = torch.arange(100, 100 + n, dtype=slot_mapping_buffer.dtype)
        return t2r, lp, vb, slot_mapping_buffer[:n]

    monkeypatch.setattr(SP, "_OURS", _fused)
    buffer = torch.empty(16, dtype=torch.int64)

    def _call(n):
        t2r = torch.zeros(n, dtype=torch.int32)
        return SP._build_qsa_metadata_ours(
            _decode_batch(torch, n), t2r, torch.empty(n, dtype=torch.int64),
            torch.empty(n, dtype=torch.int32), buffer,
            storage_block_size=128, compress_ratio=4)

    def _reference(n):
        ref = torch.full((16,), -1, dtype=torch.int64)      # what the vendor torch arm produces
        ref[:n] = torch.arange(100, 100 + n, dtype=torch.int64)
        return ref

    _call(8)
    assert torch.equal(buffer, _reference(8))
    # shrink: [3, 8) held this run's values a moment ago; the old code left them there
    _call(3)
    assert torch.equal(buffer, _reference(3))
    assert SP._COUNTERS["metadata_tail_trimmed"] == 1
    # grow again: the rows above the new n must still be -1
    _call(10)
    assert torch.equal(buffer, _reference(10))
    # and a repeated same-size step pays no trim
    _call(10)
    assert SP._COUNTERS["metadata_tail_trimmed"] == 1
    assert SP._COUNTERS["metadata_tail_primed"] == 1


def test_the_gate_accepts_int32_slot_mapping_as_the_v2_runner_sends(step_prep):
    """R72 review: production's v2 runner passes **int32** slot mappings, and we rejected them.

    ``vllm_ascend/worker/v2/block_table.py:74-79`` allocates ``slot_mappings`` as int32
    ("reshape_and_cache requires int32 slot mappings"); it reaches the indexer through
    ``attn_utils.py:479/504`` -> ``qsa_indexer.py:696``.  The fused kernel only *reads* it,
    element-wise: ``tl.load(common_slot_mapping_ptr + token_idx, mask=mapped, other=-1) >= 0``
    (``qsa_indexer.py:316``) -- a value load with an int literal compare, no ``.to(tl.int64)``
    and no pointer arithmetic on the slot value -- and the *output* is always the vendor's
    resident int64 buffer (``qsa_indexer.py:634-635``).  So int32 and int64 are equally
    supported; the int64-only gate rejected 499 of 500 real calls and the fused path never ran
    (``metadata_ours=0``, ``path_fused_calls=0``).
    """
    torch = pytest.importorskip("torch")
    SP = step_prep
    kwargs = dict(storage_block_size=128, compress_ratio=4, circular_buffer_size=0,
                  k_work_metadata_buffer=None)
    int32 = _decode_batch(torch, 8, slot_dtype=torch.int32)
    int64 = _decode_batch(torch, 8, slot_dtype=torch.int64)
    assert SP._gate_metadata(int32, **kwargs) is None, "int32 is the production dtype"
    assert SP._gate_metadata(int64, **kwargs) is None

    # A float slot_mapping is still rejected, and the reject is bucketed by *which* check fired
    # (the histogram is what turns "fallback_gate=499" into a diagnosis).
    bad = _decode_batch(torch, 8, slot_dtype=torch.float32)
    reason = SP._gate_metadata(bad, **kwargs)
    assert reason == "common slot_mapping dtype torch.float32", reason
    SP._note_gate(reason, bad, 128, 4, 0)
    assert SP._gate_report()["gate_reasons"] == {"slot_mapping dtype not int32/int64": 1}

    # The manifest's ``gate_inputs`` must report the dtype that was really on the metadata.
    assert SP._probe_gate_inputs(int32, 128, 4, 0)["slot_mapping_dtype"] == "torch.int32"
    assert SP._probe_gate_inputs(int64, 128, 4, 0)["slot_mapping_dtype"] == "torch.int64"
    SP._MANIFEST_ARMED = True
    SP._note_gate(reason, bad, 128, 4, 0)
    fail_probe = SP._gate_report()["gate_inputs"]["fail"]
    assert fail_probe["slot_mapping_dtype"] == "torch.float32"
    assert fail_probe["reason"] == "common slot_mapping dtype torch.float32"


def test_the_primed_buffer_cache_is_bounded_and_eviction_only_costs_a_reprime(
        monkeypatch, step_prep):
    """R72 review: ``_PRIMED_BUFFERS`` must not grow without bound (or pin buffers forever).

    A caller that hands us a fresh ``slot_mapping`` per step (any non-resident path) would
    otherwise grow the dict forever *and* keep every one of those buffers alive through the
    strong reference -- a silent OOM with no error and no counter.  The cap is safe because an
    evicted buffer's next visit takes the "first prime" branch: a whole-buffer ``fill_(-1)``
    before the kernel writes ``[:n]``, which is exactly what the vendor Torch arm does anyway.
    """
    torch = pytest.importorskip("torch")
    SP = step_prep
    limit = SP.MAX_PRIMED_BUFFERS
    assert limit >= 2
    dtype = torch.int64

    # (c) the resident buffer is touched every step: one prime, then nothing (no trim, no evict)
    resident = torch.zeros(16, dtype=dtype)
    for _ in range(4):
        SP._keep_slot_tail_padded(resident, 8)
    assert len(SP._PRIMED_BUFFERS) == 1
    assert SP._COUNTERS["metadata_tail_primed"] == 1
    assert SP._COUNTERS["metadata_tail_trimmed"] == 0
    assert SP._COUNTERS["metadata_tail_evicted"] == 0
    assert bool((resident == -1).all())

    def _reset():
        SP._PRIMED_BUFFERS.clear()
        for k in ("metadata_tail_primed", "metadata_tail_trimmed", "metadata_tail_evicted"):
            SP._COUNTERS[k] = 0

    # (a) N > cap distinct buffers: the dict never exceeds the cap; the two oldest are dropped
    _reset()
    buffers = [torch.zeros(16, dtype=dtype) for _ in range(limit + 2)]
    for buf in buffers:
        SP._keep_slot_tail_padded(buf, 16)
        assert len(SP._PRIMED_BUFFERS) <= limit
    assert len(SP._PRIMED_BUFFERS) == limit
    assert SP._COUNTERS["metadata_tail_evicted"] == 2
    assert SP.metrics()["primed_buffers"] == limit
    assert SP.metrics()["primed_buffer_limit"] == limit

    # (b) an evicted buffer comes back: full re-prime, so no stale slot survives in the tail
    victim = buffers[0]                        # oldest -> the first victim
    victim[:8] = 5                             # what the kernel of the previous step wrote
    primed_before = SP._COUNTERS["metadata_tail_primed"]
    SP._keep_slot_tail_padded(victim, 3)
    assert SP._COUNTERS["metadata_tail_primed"] == primed_before + 1   # "first prime" branch
    assert bool((victim == -1).all()), "an evicted buffer must be re-filled, not trusted"
    assert len(SP._PRIMED_BUFFERS) == limit

    # ... while a still-tracked buffer only trims, and keeps the kernel's own ``[:n)`` rows
    survivor = buffers[-1]
    survivor[:8] = 5
    trimmed_before = SP._COUNTERS["metadata_tail_trimmed"]
    SP._keep_slot_tail_padded(survivor, 3)
    assert SP._COUNTERS["metadata_tail_trimmed"] == trimmed_before + 1
    assert bool((survivor[3:8] == -1).all()) and bool((survivor[:3] == 5).all())

    # (b') through the real entry point: the evicted resident buffer's tail is -1 again
    _reset()
    buffer = torch.empty(16, dtype=dtype)

    def _fused(meta, t2r, lp, vb, slot_mapping_buffer, **kwargs):
        n = int(meta.num_actual_tokens)
        slot_mapping_buffer[:n] = torch.arange(100, 100 + n, dtype=slot_mapping_buffer.dtype)
        return t2r, lp, vb, slot_mapping_buffer[:n]

    monkeypatch.setattr(SP, "_OURS", _fused)

    def _call(n):
        t2r = torch.zeros(n, dtype=torch.int32)
        return SP._build_qsa_metadata_ours(
            _decode_batch(torch, n), t2r, torch.empty(n, dtype=torch.int64),
            torch.empty(n, dtype=torch.int32), buffer,
            storage_block_size=128, compress_ratio=4)

    def _reference(n):
        ref = torch.full((16,), -1, dtype=dtype)
        ref[:n] = torch.arange(100, 100 + n, dtype=torch.int64)
        return ref

    _call(8)
    for _ in range(limit):                    # a non-resident caller floods the cache
        SP._keep_slot_tail_padded(torch.zeros(16, dtype=dtype), 16)
    assert len(SP._PRIMED_BUFFERS) == limit
    _call(3)                                  # the resident buffer was evicted -> re-primed
    assert torch.equal(buffer, _reference(3))
    assert SP._COUNTERS["metadata_tail_evicted"] > 0


def test_no_counter_is_declared_without_an_increment(step_prep):
    """R72 item 3: no fake metrics.  Every declared counter must be bumped somewhere.

    ``metadata_rebinds`` could never fire (a rebind removes the only observer), and two more
    entries were declared without a single ``+=``; the identity probe in ``metrics()['seams']``
    is the observable replacement.
    """
    import inspect

    SP = step_prep
    source = inspect.getsource(SP)
    dead = [name for name in SP._COUNTERS if f'_COUNTERS["{name}"] += 1' not in source]
    assert dead == [], f"counters declared but never incremented: {dead}"
    assert "metadata_rebinds" not in SP._COUNTERS
    assert "seams" in SP.metrics()


def test_manifest_is_dumped_once_on_sigterm_and_chains_the_previous_handler(monkeypatch, step_prep, capsys):
    """R72 item 4: the B2 teardown is ``kill -TERM``, which never runs ``atexit``."""
    SP = step_prep
    chained = []
    monkeypatch.setattr(SP, "_SIGTERM_PREV", lambda signum, frame: chained.append(signum))

    SP._on_sigterm(15, None)
    SP._dump_manifest()          # the atexit path, later: must be a no-op (idempotent)

    err = capsys.readouterr().err
    assert err.count("TILEINFER_STEP_PREP_MANIFEST") == 1, err
    assert chained == [15], "the previous SIGTERM disposition must still run"


def test_a_preexisting_sigterm_handler_is_not_swallowed(monkeypatch, step_prep):
    """Chaining contract: ``SIG_IGN`` stays ignored, a default disposition re-raises."""
    import signal

    SP = step_prep
    monkeypatch.setattr(SP, "_MANIFEST_DUMPED", True)      # do not write a line in this test
    monkeypatch.setattr(SP, "_SIGTERM_PREV", signal.SIG_IGN)
    monkeypatch.setattr(SP.signal, "signal", lambda *a: (_ for _ in ()).throw(
        AssertionError("re-raise attempted under SIG_IGN")))
    SP._on_sigterm(15, None)                                # must simply return


def test_the_manifest_dump_is_armed_for_both_exit_paths(monkeypatch, step_prep):
    """``install()`` with ``MANIFEST=1`` arms SIGTERM and ``atexit``; ``MANIFEST`` alone does not.

    R103: the capability is on when unset, so the "must not arm" arm of this test is the explicit
    ``TILEINFER_STEP_PREP_QSA=0`` (and the rollback switch), not the absence of the variable.
    """
    import signal

    SP = step_prep
    real_arm = SP._install_manifest_dump
    armed = []
    monkeypatch.setattr(SP, "_install_manifest_dump", lambda: armed.append(1))
    monkeypatch.delenv("TILEINFER_STEP_PREP_QSA", raising=False)
    monkeypatch.setenv("TILEINFER_STEP_PREP_MANIFEST", "1")
    monkeypatch.setattr(SP, "_install_metadata_seam", lambda report: False)
    monkeypatch.setattr(SP, "_install_gbsa_seam", lambda report: False)
    monkeypatch.setattr(SP, "_vendor_qwen4_absent", lambda: False)
    SP.install()
    # unset = on, so the manifest path *is* armed now; what must not arm is an explicit opt-out.
    assert armed == [1]
    assert SP._MANIFEST_EVERY == 0

    monkeypatch.setenv("TILEINFER_STEP_PREP_QSA", "0")
    armed.clear()
    SP._STATE.update(_FRESH_STATE)
    SP.install()
    assert armed == [], "an explicitly disabled run must not print an all-zero manifest"

    monkeypatch.setenv("TILEINFER_STEP_PREP_QSA", "1")
    monkeypatch.setenv("TILEINFER_STEP_PREP_MANIFEST_EVERY", "5")
    SP._STATE.update(_FRESH_STATE)
    SP.install()
    assert armed == [1]
    assert SP._MANIFEST_EVERY == 5          # the periodic belt is armed with the manifest

    # now the real helper, on this (main) thread: both exit paths get armed
    registered = []
    monkeypatch.setattr(SP.atexit, "register", lambda fn, *a, **k: registered.append(fn))
    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(SP, "_SIGTERM_PREV", None)
    monkeypatch.setattr(SP, "_install_manifest_dump", real_arm)
    try:
        SP._install_manifest_dump()
        assert signal.getsignal(signal.SIGTERM) is SP._on_sigterm
        assert registered == [SP._dump_manifest]              # atexit path also armed
        SP._install_manifest_dump()                           # idempotent: not wrapped twice
        assert signal.getsignal(signal.SIGTERM) is SP._on_sigterm
        assert registered == [SP._dump_manifest]
    finally:
        signal.signal(signal.SIGTERM, previous)
        SP._SIGTERM_PREV = None
        SP._MANIFEST_DUMPED = True                            # silence the pytest atexit hook


def test_the_manifest_can_also_be_dumped_every_n_calls(monkeypatch, step_prep, capsys):
    """R72 item 4, second belt: the periodic line survives a replaced SIGTERM handler.

    vLLM's engine core installs its own ``SIGTERM`` handler (``vllm/v1/engine/core.py:1715``);
    if that lands after ours, the exit dump never happens.  ``TILEINFER_STEP_PREP_MANIFEST_EVERY``
    writes a line from the hot path instead, so the evidence cannot be intercepted.  Default 0
    keeps the default-off behaviour untouched.
    """
    SP = step_prep
    monkeypatch.delenv("TILEINFER_STEP_PREP_MANIFEST_EVERY", raising=False)
    assert SP.configure_from_env()["manifest_every"] == 0
    monkeypatch.setenv("TILEINFER_STEP_PREP_MANIFEST_EVERY", "2")
    assert SP.configure_from_env()["manifest_every"] == 2

    monkeypatch.setattr(SP, "_MANIFEST_EVERY", 2)
    SP._COUNTERS["metadata_calls"] = 2          # every-2nd call
    SP._maybe_periodic_manifest()
    SP._COUNTERS["metadata_calls"] = 3          # between the two multiples: silent
    SP._maybe_periodic_manifest()
    SP._COUNTERS["metadata_calls"] = 4          # next multiple
    SP._maybe_periodic_manifest()
    err = capsys.readouterr().err
    assert err.count("TILEINFER_STEP_PREP_MANIFEST") == 2, err
    assert err.count('"kind": "periodic"') == 2


def test_the_self_report_names_step_prep_and_its_rejection_reason(monkeypatch, step_prep, capsys):
    """R72 item 2: ``grep step.prep`` must hit, with the *reason* the install refused.

    ``selfreport.KNOWN_FEATURES`` did not contain ``step_prep``, so neither B2 arm's log had a
    single line about the feature: "off", "requested" and "refused to bind" were indistinguishable
    from outside the process.
    """
    from tileinfer.bridge import selfreport

    SP = step_prep
    module = types.ModuleType("vllm.models.qwen4_exp.common.qsa_indexer")

    def mystery_build(*args, **kwargs):     # a name outside ``_KNOWN_METADATA_FNS``
        return None

    module.build_qsa_metadata = mystery_build
    module._build_qsa_metadata_torch = mystery_build
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.common.qsa_indexer", module)
    monkeypatch.setenv("TILEINFER_STEP_PREP_QSA", "1")
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_STEP_PREP", raising=False)
    monkeypatch.setattr(SP, "_install_gbsa_seam", lambda report: False)

    state = SP.install()
    assert state["installed"] is False
    assert "fail-closed" in state["reason"]

    rows = selfreport.log_feature_report(stream=True)
    row = next(r for r in rows if r["feature"] == "step_prep")
    assert row["requested"] is True and row["installed"] is False
    assert "fail-closed" in row["reason"]

    err = capsys.readouterr().err
    assert "step_prep=requested-but-not-installed(" in err
    assert "feature=step_prep" in err                       # the full-reason WARNING line
    assert "build_qsa_metadata is 'mystery_build'" in err

    # and the default (switch unset) column still names the feature, with its own reason
    monkeypatch.delenv("TILEINFER_STEP_PREP_QSA", raising=False)
    SP._STATE.update(_FRESH_STATE)
    assert "step_prep=" in selfreport.report_line(selfreport.feature_states())
    # The column exists even when the feature published no state at all: that is what
    # ``KNOWN_FEATURES`` buys, and it is the assertion that fails if the name is dropped again.
    line = selfreport.report_line(
        [{"feature": "hc_mix", "requested": False, "installed": False, "reason": "ok"}],
        pid=1, rank=0,
    )
    assert "step_prep=missing(no state reported)" in line, line


def test_out_of_contract_token_to_req_is_documented_not_silently_clamped():
    """R72 item 6: ``t2r < -num_reqs`` stays a *documented contract*, not a clamp.

    Baseline torch raises ``IndexError``; the fused kernel has no guard on purpose (a clamp would
    silently map padding ``-1`` to request 0, and a masked load would turn a contract violation
    into a defined-but-wrong value).  The contract plus its call-site proof is in the kernel
    docstring; this test pins both the baseline behaviour and the decision.
    """
    torch = pytest.importorskip("torch")
    seq = torch.zeros(8, dtype=torch.int32)
    t2r = torch.full((4,), -100, dtype=torch.int32)
    pos = torch.zeros(4, dtype=torch.int64)
    with pytest.raises(IndexError):
        Q4.visible_counts_torch(t2r, pos, seq, 4, 4, 4)

    src = Q4._VISIBLE_COUNTS_SOURCE
    assert "[-num_reqs, num_reqs)" in src                   # the contract is stated where it lives
    assert "req + num_reqs" in src                          # the -1 wrap is *not* clamped to 0
    assert "index_select" not in src and "clamp" in src.split("Input contract")[1]


# --------------------------------------------------------------------------------------------
# R77 runtime A/B toggle (``TILEINFER_STEP_PREP_QSA_CONTROL`` / ``..._POLL_EVERY``)
#
# The instrument whose whole purpose is to cut the arm-to-arm sigma from ~1 ms (two service
# restarts, minutes apart) to the within-process ~50 us.  It can lie in exactly five ways, and
# each one is pinned below:
#   (a) it adds a syscall to the default path          -> no open/stat when CONTROL is unset
#   (b) flipping it changes an output byte             -> per-call ``torch.equal`` vs the vendor
#       reference, including at the switch points (a single differing byte would be measured as
#       "the host", which is the failure mode this whole round exists to remove)
#   (c) a half-written / unreadable control file guesses -> keep the previous path, never raise
#   (d) it reads the file every step                   -> at most ceil(calls / POLL_EVERY) polls
#   (e) the shared primed-slot high-water mark is stale after a vendor block -> the tail above
#       ``num_tokens`` must still be ``-1`` when the fused path comes back
# --------------------------------------------------------------------------------------------


def _arm_toggle(monkeypatch, SP, control, every=1):
    """Arm the toggle without going through ``install()`` (tests drive the seam directly)."""
    monkeypatch.setattr(SP, "_TOGGLE_PATH", None if control is None else str(control))
    monkeypatch.setattr(SP, "_TOGGLE_EVERY", every)
    monkeypatch.setattr(SP, "_TOGGLE_TICK", 0)
    monkeypatch.setattr(SP, "_TOGGLE_FUSED", True)


def _fused_stub(torch):
    """The fused kernel's write pattern: ``[:n]`` only, and nothing above it."""

    def _fused(meta, t2r, lp, vb, slot_mapping_buffer, **kwargs):
        n = int(meta.num_actual_tokens)
        slot_mapping_buffer[:n] = torch.arange(100, 100 + n, dtype=slot_mapping_buffer.dtype)
        t2r.fill_(7)
        lp.fill_(8)
        vb.fill_(9)
        return t2r, lp, vb, slot_mapping_buffer[:n]

    return _fused


def _vendor_stub(torch):
    """Exactly what the vendor Torch arm does: fill the **whole** resident buffer, then ``[:n]``."""

    def _vendor(meta, t2r, lp, vb, slot_mapping_buffer, **kwargs):
        n = int(meta.num_actual_tokens)
        slot_mapping_buffer.fill_(-1)
        slot_mapping_buffer[:n] = torch.arange(100, 100 + n, dtype=slot_mapping_buffer.dtype)
        t2r.fill_(7)
        lp.fill_(8)
        vb.fill_(9)
        return t2r, lp, vb, slot_mapping_buffer[:n]

    return _vendor


def _make_buffers(torch, n):
    return (torch.zeros(n, dtype=torch.int32), torch.zeros(n, dtype=torch.int64),
            torch.zeros(n, dtype=torch.int32))


def _seam_call(SP, torch, n, buffer):
    t2r, lp, vb = _make_buffers(torch, n)
    out = SP._build_qsa_metadata_ours(
        _decode_batch(torch, n), t2r, lp, vb, buffer,
        storage_block_size=128, compress_ratio=4,
    )
    return out, (t2r, lp, vb)


def _vendor_reference(torch, vendor, n, size):
    """The vendor arm's own output for ``n`` on a fresh buffer of ``size``: the reference."""
    buffer = torch.empty(size, dtype=torch.int64)
    t2r, lp, vb = _make_buffers(torch, n)
    out = vendor(_decode_batch(torch, n), t2r, lp, vb, buffer,
                 storage_block_size=128, compress_ratio=4)
    return buffer, out, (t2r, lp, vb)


def test_control_unset_adds_zero_syscalls_to_the_hot_path(monkeypatch, step_prep):
    """(a) The default path is byte-for-byte today's: no ``open``, no ``stat``, no poll."""
    torch = pytest.importorskip("torch")
    SP = step_prep
    _arm_toggle(monkeypatch, SP, None)
    monkeypatch.setattr(SP, "_OURS",
                        lambda meta, t2r, lp, vb, slot, **kw: (t2r, lp, vb, slot[:1]))
    monkeypatch.setattr(
        SP, "_ORIG_METADATA_TORCH",
        lambda *a, **kw: pytest.fail("CONTROL unset: the vendor arm must be unreachable"),
    )

    buffer = torch.empty(16, dtype=torch.int64)
    t2r, lp, vb = _make_buffers(torch, 8)
    meta = _decode_batch(torch, 8)

    opens, stats = [], []
    real_open, real_stat = builtins.open, os.stat
    monkeypatch.setattr(builtins, "open",
                        lambda *a, **k: (opens.append(a[0]), real_open(*a, **k))[1])
    monkeypatch.setattr(os, "stat",
                        lambda *a, **k: (stats.append(a[0]), real_stat(*a, **k))[1])

    SP._build_qsa_metadata_ours(meta, t2r, lp, vb, buffer,
                                storage_block_size=128, compress_ratio=4)

    assert opens == [], f"CONTROL unset must not open anything, got {opens}"
    assert stats == [], f"CONTROL unset must not stat anything, got {stats}"
    assert SP._COUNTERS["toggle_polls"] == 0
    assert SP._COUNTERS["toggle_switches"] == 0
    assert SP._COUNTERS["path_fused_calls"] == 1
    assert SP._COUNTERS["path_vendor_calls"] == 0
    toggle = SP.metrics()["toggle"]
    assert toggle["armed"] is False
    assert toggle["path"] == "fused"


def test_toggle_alternates_paths_and_every_call_is_bitwise_identical(monkeypatch, step_prep,
                                                                     tmp_path):
    """(b) The on/off sequence really switches, and no switch point changes a byte.

    ``n`` grows and shrinks across the switches on purpose: the fused arm relies on priming plus
    a trim, while the vendor arm fills the whole resident buffer every call, so a length change
    at the switch point is where the two arms could disagree.  The reference is produced by
    calling the vendor stub itself on a **fresh** buffer, not by re-deriving what it "should" do.
    """
    torch = pytest.importorskip("torch")
    SP = step_prep
    control = tmp_path / "toggle.control"
    control.write_text("on\n")
    _arm_toggle(monkeypatch, SP, control, every=1)
    vendor = _vendor_stub(torch)
    monkeypatch.setattr(SP, "_ORIG_METADATA_TORCH", vendor)
    monkeypatch.setattr(SP, "_OURS", _fused_stub(torch))
    buffer = torch.empty(16, dtype=torch.int64)

    seq = ["1", "1", "0", "0", "1", "0", "0", "1"]
    lengths = [8, 9, 10, 8, 12, 7, 16, 6]
    fused_calls = vendor_calls = 0
    for call, (body, n) in enumerate(zip(seq, lengths)):
        control.write_text(body + "\n")
        out, got = _seam_call(SP, torch, n, buffer)
        ref_buf, ref_out, ref_in = _vendor_reference(torch, vendor, n, 16)
        where = f"call {call}: state={body} n={n}"
        assert torch.equal(buffer, ref_buf), f"{where}: resident buffer differs from vendor"
        assert torch.equal(out[3], ref_out[3]), f"{where}: returned slot view differs"
        for got_t, ref_t, name in ((out[0], ref_out[0], "token_to_req"),
                                   (out[1], ref_out[1], "logical_positions"),
                                   (out[2], ref_out[2], "visible_blocks")):
            assert torch.equal(got_t, ref_t), f"{where}: {name} differs from vendor"
            assert got_t.dtype == ref_t.dtype, f"{where}: {name} dtype differs"
        if body == "1":
            fused_calls += 1
        else:
            vendor_calls += 1
        assert SP._COUNTERS["path_fused_calls"] == fused_calls, where
        assert SP._COUNTERS["path_vendor_calls"] == vendor_calls, where
        assert SP._COUNTERS["toggle_polls"] == call + 1, where

    # initial state is fused, so only the 1->0 / 0->1 / 1->0 / 0->1 edges count as switches
    assert SP._COUNTERS["toggle_switches"] == 4
    assert SP.metrics()["toggle"]["path"] == "fused"


def test_illegal_or_unreadable_control_keeps_the_previous_path(monkeypatch, step_prep,
                                                               tmp_path):
    """(c) Fail-safe, not fail-open and not fail-crash: no new information, no state change."""
    torch = pytest.importorskip("torch")
    SP = step_prep
    control = tmp_path / "toggle.control"
    control.write_text("on\n")
    _arm_toggle(monkeypatch, SP, control, every=1)
    vendor = _vendor_stub(torch)
    monkeypatch.setattr(SP, "_ORIG_METADATA_TORCH", vendor)
    monkeypatch.setattr(SP, "_OURS", _fused_stub(torch))
    buffer = torch.empty(16, dtype=torch.int64)

    def _expect(path, n, name):
        out, _ = _seam_call(SP, torch, n, buffer)
        ref_buf, ref_out, _ = _vendor_reference(torch, vendor, n, 16)
        assert torch.equal(buffer, ref_buf), f"{name}: path changed on bad input"
        assert torch.equal(out[3], ref_out[3]), name
        return out

    _expect("fused", 8, "initial on")
    assert SP._COUNTERS["path_fused_calls"] == 1

    # a half-written / junk / empty control file: keep fused, do not raise, do not count a switch
    for junk in ("banana\n", "", "on\n\n0\n", "true\n"):
        control.write_text(junk)
        _expect("fused", 9, f"junk {junk!r}")
    control.unlink()
    _expect("fused", 10, "missing file")
    assert SP._COUNTERS["path_fused_calls"] == 6
    assert SP._COUNTERS["path_vendor_calls"] == 0
    assert SP._COUNTERS["toggle_switches"] == 0

    # a valid token on the same file still works, and its own junk keeps *that* state
    control.write_text("off\n")
    _expect("vendor", 11, "explicit off")
    control.write_text("<html>404</html>\n")
    _expect("vendor", 12, "junk while off")
    assert SP._COUNTERS["path_vendor_calls"] == 2
    assert SP._COUNTERS["toggle_switches"] == 1
    assert SP.metrics()["toggle"]["path"] == "vendor"

    # the two accepted spellings are case-insensitive on/off, and nothing else is accepted
    control.write_text("ON\n")
    _expect("fused", 13, "ON")
    control.write_text("Off\n")
    _expect("vendor", 14, "Off")
    assert SP._COUNTERS["toggle_switches"] == 3


def test_poll_every_bounds_the_control_reads(monkeypatch, step_prep, tmp_path):
    """(d) 100 calls at POLL_EVERY=16 read the file at most ceil(100/16)=7 times."""
    torch = pytest.importorskip("torch")
    SP = step_prep
    control = tmp_path / "toggle.control"
    control.write_text("on\n")
    every = 16
    _arm_toggle(monkeypatch, SP, control, every=every)
    monkeypatch.setattr(SP, "_ORIG_METADATA_TORCH", _vendor_stub(torch))
    monkeypatch.setattr(SP, "_OURS", _fused_stub(torch))
    buffer = torch.empty(16, dtype=torch.int64)

    calls = 100
    for _ in range(calls):
        _seam_call(SP, torch, 8, buffer)

    polls = SP._COUNTERS["toggle_polls"]
    assert polls <= math.ceil(calls / every), f"{polls} polls for {calls} calls at every={every}"
    assert polls >= 1
    assert SP._COUNTERS["path_fused_calls"] == calls
    assert SP._COUNTERS["toggle_switches"] == 0


def test_primed_high_water_stays_valid_across_a_vendor_block(monkeypatch, step_prep, tmp_path):
    """(e) A vendor block between two fused blocks must not leave stale slots in the tail.

    The resident buffer is filled whole by the vendor arm and only ``[:n]`` by the fused kernel,
    so the high-water mark has to follow **both** arms.  Without the vendor-side update the mark
    stays at the last fused ``n``; a vendor call with a larger ``n`` then leaves its slot values
    in ``[next_n, vendor_n)`` and the next (smaller) fused call skips the trim -- exactly the
    stale tail this test would catch.
    """
    torch = pytest.importorskip("torch")
    SP = step_prep
    control = tmp_path / "toggle.control"
    control.write_text("on\n")
    _arm_toggle(monkeypatch, SP, control, every=1)
    vendor = _vendor_stub(torch)
    monkeypatch.setattr(SP, "_ORIG_METADATA_TORCH", vendor)
    monkeypatch.setattr(SP, "_OURS", _fused_stub(torch))
    buffer = torch.empty(16, dtype=torch.int64)
    key = (id(buffer), 16)

    _seam_call(SP, torch, 8, buffer)
    assert SP._COUNTERS["metadata_tail_primed"] == 1
    assert SP._PRIMED_BUFFERS[key][1] == 8

    control.write_text("off\n")
    _seam_call(SP, torch, 16, buffer)          # vendor: fills the whole buffer, writes all 16
    assert len(SP._PRIMED_BUFFERS) == 1, "the vendor block must not evict the primed entry"
    assert SP._PRIMED_BUFFERS[key][1] == 16, "high-water must follow the vendor fill"

    control.write_text("on\n")
    out, _ = _seam_call(SP, torch, 12, buffer)  # fused: writes [:12] only, high-water trims
    ref_buf, ref_out, _ = _vendor_reference(torch, vendor, 12, 16)
    assert torch.equal(buffer, ref_buf), "stale slot values survived the switch back to fused"
    assert torch.equal(out[3], ref_out[3])
    assert bool((buffer[12:] == -1).all()), f"tail is {buffer[12:].tolist()}, want -1"
    assert SP._PRIMED_BUFFERS[key][1] == 12
    assert SP._COUNTERS["metadata_tail_primed"] == 1, "no re-prime: the entry stayed valid"
    assert SP._COUNTERS["metadata_tail_trimmed"] == 1


def test_toggle_counters_are_in_metrics_and_in_the_manifest(monkeypatch, step_prep, tmp_path,
                                                            capsys):
    """The four counters are the liveness evidence: both paths ran.  Metrics *and* manifest."""
    torch = pytest.importorskip("torch")
    SP = step_prep
    control = tmp_path / "toggle.control"
    control.write_text("on\n")
    _arm_toggle(monkeypatch, SP, control, every=1)
    monkeypatch.setattr(SP, "_ORIG_METADATA_TORCH", _vendor_stub(torch))
    monkeypatch.setattr(SP, "_OURS", _fused_stub(torch))
    buffer = torch.empty(16, dtype=torch.int64)

    _seam_call(SP, torch, 8, buffer)            # fused
    control.write_text("off\n")
    _seam_call(SP, torch, 8, buffer)            # vendor
    control.write_text("on\n")
    _seam_call(SP, torch, 8, buffer)            # fused

    metrics = SP.metrics()
    counters = metrics["counters"]
    assert counters["toggle_polls"] == 3
    assert counters["path_fused_calls"] == 2
    assert counters["path_vendor_calls"] == 1
    assert counters["toggle_switches"] == 2
    assert metrics["toggle"]["armed"] is True
    assert metrics["toggle"]["control"] == str(control)
    assert metrics["toggle"]["poll_every"] == 1

    SP._write_manifest("exit")
    lines = [ln for ln in capsys.readouterr().err.splitlines()
             if ln.startswith("TILEINFER_STEP_PREP_MANIFEST ")]
    assert len(lines) == 1
    payload = json.loads(lines[0].split(" ", 1)[1])
    for name in ("toggle_polls", "path_fused_calls", "path_vendor_calls", "toggle_switches"):
        assert payload["counters"][name] == counters[name], name
    assert payload["toggle"]["armed"] is True
    assert payload["toggle"]["path"] == "fused"


# R77.1 gate diagnosis: a real B2 run reported ``metadata_fallback_gate=499`` with
# ``metadata_ours=0`` -- the fused path never ran, and the *counter* could not say which of the
# ten checks rejected every call.  These two tests pin the histogram and the input snapshot; the
# snapshot is what turns "the gate blocks" into "the gate blocks **because** slot_mapping is
# int32", which is the branch vllm-ascend's v2 runner actually produces
# (``worker/v2/block_table.py``: "reshape_and_cache requires int32 slot mappings").
# --------------------------------------------------------------------------------------------


def _gate_meta(torch, num_tokens: int, *, num_reqs: int = 2, table_shape=(2, 4),
               table_dtype=None, slot_dtype=None):
    """A metadata record with exactly one overridable field (the gate reads nothing else)."""
    meta = _decode_batch(torch, num_tokens)
    meta.query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32)
    meta.block_table_tensor = torch.zeros(table_shape, dtype=table_dtype or torch.int32)
    meta.slot_mapping = torch.zeros(num_tokens, dtype=slot_dtype or torch.int64)
    return meta


def _gate_call(SP, torch, meta, *, compress_ratio: int = 4, circular: int = 0):
    n = int(meta.num_actual_tokens)
    return SP._build_qsa_metadata_ours(
        meta, torch.zeros(n, dtype=torch.int32), torch.zeros(n, dtype=torch.int64),
        torch.zeros(n, dtype=torch.int32), torch.zeros(16, dtype=torch.int64),
        storage_block_size=128, compress_ratio=compress_ratio,
        circular_buffer_size=circular,
    )


def test_gate_reasons_bucket_each_rejection_and_a_pass_leaves_them_alone(monkeypatch, step_prep,
                                                                       capsys):
    """Five distinct rejections -> five buckets; a passing call changes none of them."""
    torch = pytest.importorskip("torch")
    SP = step_prep
    SP._MANIFEST_ARMED = True
    SP._ORIG_METADATA_TORCH = lambda *a, **k: ("vendor",)
    SP._OURS = lambda *a, **k: ("fused",)

    cases = [
        (_gate_meta(torch, 0), 4, "empty batch"),
        (_gate_meta(torch, 9000), 4, "num_tokens > MAX_TOKENS"),
        (_gate_meta(torch, 8), 3, "compress_ratio not in VALID_COMPRESS_RATIOS"),
        (_gate_meta(torch, 8, table_shape=(2, 9000)), 4,
         "block_table width > MAX_BLOCK_TABLE_COLUMNS"),
        (_gate_meta(torch, 8, table_dtype=torch.float16), 4,
         "block_table dtype not int32/int64"),
    ]
    for meta, ratio, expected in cases:
        assert _gate_call(SP, torch, meta, compress_ratio=ratio) == ("vendor",), expected
    assert SP._COUNTERS["metadata_fallback_gate"] == 5
    assert SP._COUNTERS["metadata_ours"] == 0

    before = {bucket: 1 for _, _, bucket in cases}
    report = SP.metrics()
    assert report["gate_reasons"] == before
    assert report["gate_rejections"] == 5
    # Input snapshot: the *first* rejection was the empty batch, so that is the recorded one, and
    # the constants travel with it so the numbers can be judged without the source at hand.
    fail = report["gate_inputs"]["fail"]
    assert fail["reason"] == "empty batch"
    assert fail["num_tokens"] == 0 and fail["num_reqs"] == 2
    assert fail["slot_mapping_dtype"] == "torch.int64"
    assert fail["max_tokens"] == 8192 and fail["max_block_table_columns"] == 8192
    assert fail["valid_compress_ratios"] == [1, 2, 4, 8]
    assert report["gate_inputs"]["pass"] is None

    # Top-``limit`` only, highest count first and insertion order for ties (deterministic).
    top2 = SP._gate_report(limit=2)["gate_reasons"]
    assert list(top2) == ["empty batch", "num_tokens > MAX_TOKENS"] and set(top2.values()) == {1}

    # A passing call must not move the histogram, and it records the pass snapshot once.
    assert _gate_call(SP, torch, _gate_meta(torch, 12)) == ("fused",)
    after = SP.metrics()
    assert after["gate_reasons"] == before
    assert after["gate_rejections"] == 5
    assert SP._COUNTERS["metadata_ours"] == 1
    assert after["gate_inputs"]["pass"]["num_tokens"] == 12
    assert after["gate_inputs"]["pass"]["compress_ratio"] == 4
    assert "reason" not in after["gate_inputs"]["pass"]

    # The same block travels in the manifest the driver actually reads.
    SP._write_manifest("exit")
    lines = [line for line in capsys.readouterr().err.splitlines()
             if line.startswith("TILEINFER_STEP_PREP_MANIFEST ")]
    payload = json.loads(lines[-1].split(" ", 1)[1])
    assert payload["gate_reasons"] == before
    assert payload["gate_rejections"] == 5
    assert payload["gate_inputs"]["fail"]["reason"] == "empty batch"
    assert payload["gate_inputs"]["pass"]["num_tokens"] == 12


def test_the_gate_accepts_the_int32_slot_mapping_of_the_real_ascend_runner(step_prep):
    """The branch that blocked all 499 real calls: slot_mapping is int32 on the v2 runner.

    ``vllm_ascend/worker/v2/block_table.py`` allocates ``slot_mappings`` as ``torch.int32``
    ("vllm-ascend's reshape_and_cache function requires int32 slot mappings") and
    ``worker/v2/attn_utils.py`` hands that tensor to ``AscendCommonAttentionMetadata.slot_mapping``
    -- the same object ``QSAIndexerMetadataBuilder.build`` passes to ``build_qsa_metadata``.
    The old gate required int64, so 499/500 real calls fell back before the kernel was reached
    (``metadata_ours=0``, ``path_fused_calls=0``).  The kernel only **reads** it element-wise
    (``qsa_indexer.py:316``, ``>= 0`` against an int literal) and writes the vendor's resident
    int64 buffer, so the input dtype changes no output byte; the gate now accepts both.

    The diagnostic surface is pinned here too: the reject bucket still names the check, and the
    snapshot still reports the *actual* dtype of whatever was rejected.
    """
    torch = pytest.importorskip("torch")
    SP = step_prep
    SP._MANIFEST_ARMED = True
    SP._ORIG_METADATA_TORCH = lambda *a, **k: ("vendor",)
    SP._OURS = lambda *a, **k: ("fused",)

    assert _gate_call(SP, torch, _gate_meta(torch, 8, slot_dtype=torch.int32)) == ("fused",)
    assert SP._COUNTERS["metadata_fallback_gate"] == 0
    assert SP._COUNTERS["path_fused_calls"] == 1
    assert SP.metrics()["gate_inputs"]["pass"]["slot_mapping_dtype"] == "torch.int32"

    # a non-integer dtype is still a rejection, and it is bucketed by the dtype check (not "other")
    assert _gate_call(SP, torch, _gate_meta(torch, 8, slot_dtype=torch.float32)) == ("vendor",)
    assert SP._COUNTERS["metadata_fallback_gate"] == 1
    report = SP.metrics()
    assert report["gate_reasons"] == {"slot_mapping dtype not int32/int64": 1}
    assert report["gate_rejections"] == 1
    fail = report["gate_inputs"]["fail"]
    assert fail["reason"] == "common slot_mapping dtype torch.float32"
    assert fail["slot_mapping_dtype"] == "torch.float32"
    assert fail["block_table_dtype"] == "torch.int32"
    assert fail["block_table_shape"] == [2, 4]


# --------------------------------------------------------------------------------------------
# R103: default-on, the install-liveness verdict that default-on requires, and the plan row
# --------------------------------------------------------------------------------------------

def _set_decode_steps(monkeypatch, value: int) -> None:
    """Drive the *existing* per-step counter instead of inventing a second one."""
    from tileinfer.bridge import metrics as metrics_mod

    monkeypatch.setattr(metrics_mod.COUNTERS, "decode_calls", int(value))


def test_health_is_ok_only_once_a_metadata_call_arrives(step_prep, monkeypatch):
    """Bound + no call is not yet a failure, and a call clears the question entirely."""
    SP = step_prep
    SP._STATE.update(installed=True, applicable=True)
    _set_decode_steps(monkeypatch, 0)
    block = SP.health()
    assert block["verdict"] == "installed-but-never-called"
    assert block["ok"] is False and block["failed"] is False
    assert block["steps"] == 0 and block["calls"] == 0

    SP._COUNTERS["metadata_calls"] = 2
    SP._COUNTERS["metadata_ours"] = 2
    block = SP.health()
    assert block["verdict"] == "installed"
    assert block["ok"] is True and block["failed"] is False
    assert block["ours"] == 2


def test_health_reports_installed_without_calls_after_the_step_threshold(step_prep, monkeypatch):
    """The R77.1 failure mode, turned into a verdict: bound, steps ran, zero calls -> FAILED.

    The threshold is what separates "the service has not decoded yet" from "the seam is on a
    path that does not exist", and it is measured in *decode steps already counted by the graph
    dispatcher*, not in wall time (a queue that never decodes must not look like a failure).
    """
    SP = step_prep
    assert SP.NO_CALL_STEPS_MIN >= 100, "a handful of warm-up steps must not be able to trip it"
    SP._STATE.update(installed=True, applicable=True)

    _set_decode_steps(monkeypatch, SP.NO_CALL_STEPS_MIN - 1)
    assert SP.health()["verdict"] == "installed-but-never-called"

    _set_decode_steps(monkeypatch, SP.NO_CALL_STEPS_MIN)
    block = SP.health()
    assert block["verdict"] == "installed-without-calls"
    assert block["failed"] is True and block["ok"] is False
    assert block["steps"] == SP.NO_CALL_STEPS_MIN
    assert block["steps_min"] == SP.NO_CALL_STEPS_MIN

    # one call, at any point, clears it: the verdict is about entering the seam, not about speed
    SP._COUNTERS["metadata_calls"] = 1
    assert SP.health()["verdict"] == "installed"


def test_health_distinguishes_not_installed_from_not_applicable(step_prep, monkeypatch):
    SP = step_prep
    _set_decode_steps(monkeypatch, 10_000)
    block = SP.health()
    assert block["verdict"] == "not-installed"
    assert block["failed"] is False, "an off switch is a decision, not a failure"

    SP._STATE.update(installed=False, applicable=False,
                     reason="not applicable: no qwen4 modules")
    assert SP.health()["verdict"] == "not-applicable"
    assert SP.health()["failed"] is False


def test_the_failed_verdict_reaches_the_manifest_and_the_self_report(step_prep, monkeypatch, capsys):
    """A verdict a reader has to derive from three counters is a verdict nobody reads."""
    from tileinfer.bridge import selfreport

    SP = step_prep
    SP._STATE.update(installed=True, applicable=True,
                     reason="metadata seam bound, gbsa seam bound")
    _set_decode_steps(monkeypatch, SP.NO_CALL_STEPS_MIN + 5)

    SP._write_manifest("exit")
    line = [row for row in capsys.readouterr().err.splitlines()
            if row.startswith("TILEINFER_STEP_PREP_MANIFEST ")]
    assert len(line) == 1
    payload = json.loads(line[0].split(" ", 1)[1])
    assert payload["health"]["verdict"] == "installed-without-calls"
    assert payload["health"]["failed"] is True

    state = SP.state()
    assert state["verified"] is False
    assert "verdict=installed-without-calls" in state["reason"]
    assert "FAILED install" in state["reason"]

    row = {r["feature"]: r for r in selfreport.feature_states()}["step_prep"]
    assert row["installed"] is True
    assert "installed-without-calls" in row["reason"]
    assert "FAILED" in row["reason"]


def test_a_non_qwen4_model_is_reported_not_applicable_without_a_warning(step_prep, monkeypatch,
                                                                        caplog):
    """Default-on must be silent on the models the capability does not cover.

    A warning per start on LFM3/Nemotron is how the *one* warning that matters gets filtered out
    of the log; asking for it explicitly is different, and that case still warns.
    """
    import logging as logging_mod

    SP = step_prep
    for name in ("TILEINFER_STEP_PREP_QSA", "TILEINFER_DISABLE_QWEN4_STEP_PREP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(SP, "_install_metadata_seam", lambda report: False)
    monkeypatch.setattr(SP, "_install_gbsa_seam", lambda report: False)
    monkeypatch.setattr(SP, "_vendor_qwen4_absent", lambda: True)
    monkeypatch.setattr(SP, "_capability_in_plan", lambda: None)
    monkeypatch.setattr(SP, "_arm_toggle_from_env", lambda: None)

    with caplog.at_level(logging_mod.INFO, logger=SP.logger.name):
        result = SP.install()
    assert result["installed"] is False
    assert result["applicable"] is False
    assert result["reason"].startswith("not applicable")
    assert SP.health()["verdict"] == "not-applicable"
    warnings = [rec for rec in caplog.records if rec.levelno >= logging_mod.WARNING]
    assert warnings == [], [rec.getMessage() for rec in warnings]

    # ... but an operator who asks for it on a model without the modules gets told
    monkeypatch.setenv("TILEINFER_STEP_PREP_QSA", "1")
    SP._STATE.update(_FRESH_STATE)
    caplog.clear()
    with caplog.at_level(logging_mod.WARNING, logger=SP.logger.name):
        result = SP.install()
    assert result["applicable"] is True
    assert result["installed"] is False
    assert [rec.levelno for rec in caplog.records if rec.levelno >= logging_mod.WARNING]


def test_the_plan_decides_whether_a_failed_default_on_install_is_loud(step_prep, monkeypatch,
                                                                    tmp_path, caplog):
    """The plan is the authority on which model this is, so it is the authority on "not applicable".

    Two starts, same missing seams, same (present) vendor modules, different plan: the model whose
    declaration does not require ``step.prep.qsa`` gets a quiet no-op, the one that does gets the
    failure on ``report.failed``.  Reading this from the plan rather than from "did the module
    import" matters because a vLLM build that ships the qwen4 modules while serving another model
    would otherwise warn on every start.
    """
    import logging as logging_mod

    SP = step_prep
    plan = tmp_path / "serve.plan.json"
    monkeypatch.setenv("TILEINFER_PLAN", str(plan))
    monkeypatch.setattr(SP, "_install_metadata_seam", lambda report: False)
    monkeypatch.setattr(SP, "_install_gbsa_seam", lambda report: False)
    monkeypatch.setattr(SP, "_vendor_qwen4_absent", lambda: False)   # modules are present
    monkeypatch.setattr(SP, "_arm_toggle_from_env", lambda: None)
    for name in ("TILEINFER_STEP_PREP_QSA", "TILEINFER_DISABLE_QWEN4_STEP_PREP"):
        monkeypatch.delenv(name, raising=False)

    plan.write_text(json.dumps({"selections": [{"capability": "attention.full"}]}))
    assert SP._capability_in_plan() is False
    caplog.clear()
    with caplog.at_level(logging_mod.INFO, logger=SP.logger.name):
        result = SP.install()
    assert result["applicable"] is False and result["installed"] is False
    assert not [rec for rec in caplog.records if rec.levelno >= logging_mod.WARNING]

    plan.write_text(json.dumps({"selections": [{"capability": "step.prep.qsa"}]}))
    assert SP._capability_in_plan() is True
    SP._STATE.update(_FRESH_STATE)
    caplog.clear()
    with caplog.at_level(logging_mod.WARNING, logger=SP.logger.name):
        result = SP.install()
    assert result["applicable"] is True and result["installed"] is False
    assert [rec for rec in caplog.records if rec.levelno >= logging_mod.WARNING]

    # an unreadable plan is "unknown", never "absent": a broken file must not silence a failure
    plan.write_text("{not json")
    assert SP._capability_in_plan() is None


def test_default_on_seam_two_is_bitwise_equal_to_the_vendor_method(step_prep, monkeypatch):
    """No env at all: the installed transform returns the vendor method's exact bytes.

    The device-side ``torch.equal`` probe (``TILEINFER_RUN_NPU_TESTS=1``) is the real W gate; this
    is its CPU shadow, and it exists because the *default* changed: a claim of "bitwise" that is
    only ever exercised on a box somebody remembered to set a variable on is not a claim about the
    path a service actually takes.  The fused launch's device half is replaced by an independent
    transcription of the kernel's documented semantics (wraparound index, int32 compare,
    floor-divide, clamp), so a transform that dropped a step cannot agree by construction.
    """
    torch = pytest.importorskip("torch")
    SP = step_prep
    assert SP.configure_from_env()["enabled"] is True, "R103: unset is on"

    namespace = {"GBSA_COMPRESS_RATIO": 4, "torch": torch}
    exec(compile("class Qwen4ExpPreparedInputAdapter:\n" + GBSA_SRC,  # noqa: S102
                 "<vendor input_adapter>", "exec"), namespace)
    vendor_cls = namespace["Qwen4ExpPreparedInputAdapter"]
    original = vendor_cls._prepare_gbsa

    namespace["_tileinfer_visible_counts"] = SP._make_visible_counts(namespace)
    exec(compile(SP.transform_gbsa_source(GBSA_SRC), "<tileinfer _prepare_gbsa>", "exec"),  # noqa: S102
         namespace)
    patched = namespace["_prepare_gbsa"]
    assert patched is not original

    def _cpu_kernel(token_to_req, positions, seq_lens, rows, max_groups, ratio):
        index = token_to_req.long()
        index = torch.where(index < 0, index + seq_lens.numel(), index)
        visible = torch.minimum(
            positions.add(1).clamp_min(0), seq_lens.index_select(0, index)
        ).to(torch.int32)
        return visible, visible.floor_divide(ratio).clamp_max(max_groups)

    monkeypatch.setattr(Q4, "launch_visible_counts", _cpu_kernel)

    layer = types.SimpleNamespace(indexer=types.SimpleNamespace(token_topk=8, compress_ratio=4))
    generator = torch.Generator().manual_seed(7)
    for rows, requests in ((16, 4), (5, 3), (64, 2)):
        seq_lens = torch.randint(1, 4000, (requests,), generator=generator).to(torch.int64)
        token_to_req = torch.randint(-requests, requests, (rows,), generator=generator).to(
            torch.int32)
        positions = torch.randint(-1, 3800, (rows,), generator=generator).to(torch.int64)

        def _raw():
            return types.SimpleNamespace(token_to_req=token_to_req.clone(),
                                         logical_positions=positions.clone(),
                                         seq_lens=seq_lens.clone())

        main = types.SimpleNamespace(num_actual_tokens=rows)
        want_visible, want_counts = vendor_cls()._prepare_gbsa(
            layer, main, _raw(), full_graph=False, prepared_this_step={})
        # ``patched`` is the module-level function ``_install_gbsa_seam`` execs and then assigns
        # to the class, so the first argument is the instance and nothing else.
        got_visible, got_counts = patched(
            types.SimpleNamespace(), layer, main, _raw(), full_graph=False,
            prepared_this_step={})
        assert torch.equal(want_visible, got_visible), (rows, requests)
        assert torch.equal(want_counts, got_counts), (rows, requests)
        assert got_visible.dtype is torch.int32 and got_counts.dtype is torch.int32


def test_the_declaration_is_a_default_and_the_manifest_requires_the_capability():
    """Where "default" is actually written down: the spec, the registry, and the requirement.

    A plan can only select a capability the manifest *requires* (``resolve.decide`` iterates that
    tuple), so promoting the provider without touching the declaration would have changed nothing
    observable -- the exact shape of the original bug (implemented, never selected).
    """
    from tileinfer.contracts.capabilities import Capability
    from tileinfer.manifests.qwen4 import QWEN4
    from tileinfer.providers.global_ import GLOBAL_PROVIDERS, QWEN4_STEP_PREP
    from tileinfer.providers.registry import records_for, vendor_provider

    assert QWEN4_STEP_PREP.status == "default"
    assert QWEN4_STEP_PREP.evidence_level == "device-c4"
    assert "r103" in QWEN4_STEP_PREP.evidence and "-210" in QWEN4_STEP_PREP.evidence
    assert GLOBAL_PROVIDERS[QWEN4_STEP_PREP.name] is QWEN4_STEP_PREP
    assert Capability.STEP_PREP_QSA.value in QWEN4.required_capabilities

    record = {r.name: r for r in records_for(Capability.STEP_PREP_QSA)}[QWEN4_STEP_PREP.name]
    assert record.origin == "global" and record.selectable is True
    # the baseline arm must stay declarable, or vendor_first has nothing to plan
    assert vendor_provider(Capability.STEP_PREP_QSA) is not None


def test_the_default_plan_selects_it_and_vendor_first_still_plans_the_vendor_arm():
    """The end-to-end selection, on both policies, plus the bring-up flag that must not demote it."""
    from tileinfer.contracts.capabilities import Capability
    from tileinfer.manifests.qwen4 import QWEN4
    from tileinfer.resolve.decide import decide
    from tileinfer.resolve.probe import Environment

    env = Environment(vllm="0.23.0", vllm_ascend="0.34.0rc1", python="3.12.14",
                      torch="2.10.0", device_type="A5", has_vendor=True)
    capability = Capability.STEP_PREP_QSA.value

    plan, report = decide(QWEN4, env)
    row = {sel.capability: sel for sel in plan.selections}[capability]
    assert (row.provider, row.source) == ("tileinfer.qwen4_step_prep", "tileinfer")
    assert report.servable is True and not report.gaps
    assert len(plan.selections) == len(QWEN4.required_capabilities) == 10

    # ``--allow-candidates`` (what the start script always passes) must not displace a validated
    # default with the candidate that shares the capability.
    plan, _ = decide(QWEN4, env, allow_candidates=True)
    row = {sel.capability: sel for sel in plan.selections}[capability]
    assert row.provider == "tileinfer.qwen4_step_prep"

    plan, report = decide(QWEN4, env, policy="vendor_first", allow_candidates=True)
    row = {sel.capability: sel for sel in plan.selections}[capability]
    assert (row.provider, row.source) == ("vllm_ascend.qsa_step_prep", "vendor")
    assert report.servable is True
