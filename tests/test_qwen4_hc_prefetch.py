"""P1/P2 weight prefetch for ``hc_mix``: switch, structural gate, dispatch, codegen, numerics.

Everything here runs **without a card**.  That is deliberate: the two changes are *source-order*
changes, so the load-bearing evidence is (a) what the switch decides, (b) that the emitted TTIR
really moves the weight load, and (c) that the floating-point operation sequence does not move.
The device measurement (0.190 / 0.197 ms/step upper bounds) is a separate, on-card experiment.

What each group pins
--------------------
``switch``          the word alphabet, the **shipped default (both halves on)**, the rollback
                    ``TILEINFER_DISABLE_QWEN4_HC_PREFETCH``, and ``bad_word`` fail-closed
                    counting.
``dispatch``        the frozen T=1 launch tuple with the switch off (no ``PREFETCH`` kwarg at
                    all), the two on-arms, the T>=2 dot path, and the split-K refusal.
``structure``       the five fail-closed counter-examples: non-unique first block load, segment
                    count != 4, broken ``s`` order, kernel-name mismatch, ``w_down`` type.
``codegen``         a CPU TTIR compile of both arms: the off-arm TTIR is byte-identical to the
                    frozen pre-change digest, and the on-arm places the first ``w_down`` load
                    above the ``sumsq`` reduce and the four ``w_up`` tiles two-deep (one reduce
                    ahead), with an **identical fp op sequence**.
``numerics``        a CPU reference of both kernels: reordered loads are ``torch.equal``; the
                    ``s`` order is shown to be load-bearing (reversing it is *not* equal).
``metrics / plan``  the four counters plus the explanation block, and the pinned plan id.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from tileinfer.providers.capability import hc_mix as M
from tileinfer.providers.capability import hc_prefetch as PF

D, H, HC, RANK = M.D, M.H, M.HC, M.RANK
ROOT = Path(__file__).resolve().parents[1]

#: TTIR digest of the **pre-change** kernels (``git show HEAD:tileinfer/.../hc_mix.py``),
#: normalized as in :func:`_ttir_digest`: SSA ids -> ``%v``, source locations removed, the
#: private ``tt.func`` helpers (``tl.sum`` / ``sigmoid`` / ``_bf16_rne``) included.  Frozen here
#: so the *default-off* arm cannot silently compile a different programme.
FROZEN_TTIR_SHA = {
    "down": "e8f7a64783ffdd590ed2ae67ba8ed1bbfe0c169f9c42ed86c42fcb800115fbc9",
    "up": "11d94811d9687010d004510f645f248d8d082e7fa227c1aa128d5899a439f8cb",
}

DOWN_SIG = {
    "x_ptr": "*bf16", "w_down_ptr": "*bf16", "gamma_ptr": "*fp32", "lr_ptr": "*bf16",
    "xn_ptr": "*bf16", "inj_ptr": "*bf16", "gate_ptr": "*bf16", "fold_res_ptr": "*bf16",
    "fold_blk_ptr": "*bf16", "fold_inj_ptr": "*bf16", "T": "i32", "PREFETCH": "constexpr",
}
#: ``pick_blocks(1, 32)`` -> n_out=32, BT=1, RB=8, BK=2048; gate + narrow on (the production
#: T=1 decode call).
DOWN_CE = {
    "n_out": 32, "BT": 1, "RB": 8, "BK": 2048, "HAS_GATE": True, "NARROW": True, "EPS": 1e-6,
    "D_CONST": D, "HC_CONST": HC, "H_CONST": H, "RANK_CONST": RANK, "FOLD": False,
    "FOLD_INJECTION": False,
}
UP_SIG = {
    "xn_ptr": "*bf16", "w_up_ptr": "*bf16", "lr_ptr": "*bf16", "out_ptr": "*bf16", "T": "i32",
    "PREFETCH": "constexpr",
}
UP_CE = {
    "n_cb": 32, "BT": 1, "CB": 64, "D_CONST": D, "H_CONST": H, "HC_CONST": HC,
    "RANK_CONST": RANK, "NARROW": True,
}


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
class _Kernel:
    """Records ``kernel[grid](*args, **kwargs)``; never launches anything."""

    def __init__(self, name: str):
        self.name = name
        self.calls: list = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append({"kernel": self.name, "grid": tuple(grid), "args": args,
                               "kwargs": dict(kwargs)})
            return None

        return launch


@pytest.fixture()
def kernels(monkeypatch):
    names = ("_hc_down_kernel", "_hc_up_kernel", "_hc_stats_kernel", "_hc_down_dot_kernel",
             "_hc_up_dot_kernel", "_hc_up_dot_resident_kernel", "_hc_splitk_reduce_kernel")
    recs = {n: _Kernel(n) for n in names}
    for n, rec in recs.items():
        monkeypatch.setattr(M, n, rec)
    M.reset_counters()
    return recs


def _off(monkeypatch):
    """Force the two frozen switches off without touching the process environment."""
    monkeypatch.setattr(M, "_ENV_HC_PREFETCH", 0)
    monkeypatch.setattr(M, "_ENV_T1_SPLITK", 0)
    monkeypatch.setattr(M, "_PREFETCH_STRUCT", {"down": None, "up": None})
    monkeypatch.setattr(M, "_PREFETCH_STRUCT_BITS", 3)


def _on(monkeypatch, bits=3, struct=None):
    monkeypatch.setattr(M, "_ENV_HC_PREFETCH", bits)
    monkeypatch.setattr(M, "_PREFETCH_DISABLED_BY", "")
    monkeypatch.setattr(M, "_PREFETCH_STRUCT", struct or {"down": None, "up": None})
    monkeypatch.setattr(M, "_PREFETCH_STRUCT_BITS", 3)
    monkeypatch.setattr(M, "_ENV_T1_SPLITK", 0)


def _inputs(t=1, gate=True, down_dtype=torch.bfloat16, up_dtype=torch.bfloat16):
    torch.manual_seed(0)
    x = torch.randn((t, D), dtype=torch.bfloat16)
    down = torch.randn((RANK, D), dtype=down_dtype)
    up = torch.randn((D, RANK), dtype=up_dtype)
    gamma = torch.randn((D,), dtype=torch.float32)
    g = torch.randn((HC, D), dtype=torch.bfloat16) if gate else None
    return x, down, up, gamma, g


def _launches(recs):
    return {n: [c["grid"] for c in r.calls] for n, r in recs.items() if r.calls}


def _ttir(fn, signature, constexprs, prefetch, arch="Ascend910B"):
    """Compile one Triton kernel to TTIR on CPU (no device, no launcher)."""
    pytest.importorskip("triton")
    from triton._C.libtriton import ir
    from triton.backends.ascend.compiler import NPUOptions
    from triton.compiler.compiler import ASTSource

    ctx = ir.context()
    ir.load_dialects(ctx)
    sig = dict(signature)
    ce = dict(constexprs)
    ce["PREFETCH"] = bool(prefetch)
    src = ASTSource(fn=fn, signature=sig, constexprs=ce)
    opts = NPUOptions(arch=arch, num_warps=32)
    return str(src.make_ir(None, opts, {}, {}, ctx))


def _loc_stripped_sha(text: str) -> str:
    """sha256 of a TTIR module with every ``loc``/``#loc`` annotation removed.

    Line numbers in ``loc(...)`` move whenever the source above a kernel changes, so the only
    stable "same programme" digest is the op stream.  This is the recipe used for the frozen
    pre-change digests.
    """
    import hashlib

    text = re.sub(r" loc\(#loc\d*\)", "", text)
    text = re.sub(r"#loc\d* = loc\([^\n]*\)\n", "", text)
    return hashlib.sha256(text.encode()).hexdigest()


#: Frozen pre-change (2026-12-11, before the default-on flip) off-arm TTIR digests.  The raw
#: recipe is ``_ttir(..., prefetch=False)`` on the production arch, loc-stripped; the service
#: recipe is the on-card JIT's cached ``_hc_*_kernel.ttir``, same strip.  The off path is not
#: touched by the flip, so both must still hold.
OFF_TTIR_RAW_SHA = {
    "down": "029d94823939d0127bc6e81f8152f524837d8b960ff494d42c57644ae8fc0576",
    "up": "d3e1b750f29f347a96689488b7590e601e39358a8fb9bec6fbed11c8447c7f41",
}
OFF_TTIR_SERVICE_SHA = {
    "down": "d37a811081a9a8e4c35b39531fd5c5c08d3089dfdc8ddd5ee135eb45ecba0e56",
    "up": "72e7bf53e24c69d52568f8c8fcd0a93bcd7f6837f2cf95182b43956566746715",
}
#: JIT cache dirs that produced the service digests (present only on the landing machine).
SERVICE_CACHE = Path("/root/.triton/cache")
SERVICE_OFF_DIRS = {
    "down": "P6FKTFOAGFAZFVSR3OZIEEUO4D5UZ4WLABL4WPKKQVAXPI5VM3NA",
    "up": "WAV6CCRYH45TMIW6RZQVMDIAS5VIR5SA6HVTDWPMTDONSHOJ5N4Q",
}


def _main_body(ttir: str) -> str:
    """The public kernel's body, without the private ``tl.sum``/``sigmoid`` helper funcs."""
    return ttir.split("tt.func private")[0]


def _load_lines(ttir: str, tile: str):
    """Line numbers of ``tt.load`` ops whose result type is exactly ``tile``."""
    out = []
    for i, ln in enumerate(_main_body(ttir).splitlines(), 1):
        if "tt.load" in ln and f"tensor<{tile}x!tt.ptr<bf16>>" in ln:
            out.append(i)
    return out


def _sum_lines(ttir: str):
    """Line numbers of the ``tl.sum`` calls (the reductions; ``tl.sum`` is outlined)."""
    return [i for i, ln in enumerate(_main_body(ttir).splitlines(), 1)
            if "tt.call" in ln and "standard.sum__" in ln]


def _ttir_digest(ttir: str) -> str:
    """Normalized sha256 of a whole TTIR module (SSA ids and source locations removed)."""
    import hashlib

    out = []
    for ln in ttir.splitlines():
        s = ln.strip()
        if not s or s.startswith("//") or s.startswith("#"):
            continue
        s = re.sub(r"loc\([^)]*\)", "loc", s)
        s = re.sub(r"%\w+", "%v", s)
        s = re.sub(r"#[a-z]+\d+", "#loc", s)
        out.append(s)
    return hashlib.sha256("\n".join(out).encode()).hexdigest()


def _fp_ops(ttir: str):
    """The floating-point arithmetic op sequence (loads/address math/width changes removed)."""
    out = []
    for ln in _main_body(ttir).splitlines():
        s = ln.strip()
        if not s.startswith("%"):
            continue
        if not any(t in s for t in ("f32", "bf16", "mulf", "addf", "subf", "divf", "tt.call")):
            continue
        if any(t in s for t in ("tt.load", "tt.addptr", "tt.splat", "tt.broadcast",
                                "tt.expand_dims")):
            continue
        s = re.sub(r"loc\([^)]*\)", "", s)
        s = re.sub(r"%\w+", "%v", s)
        s = re.sub(r"@[^\s(]+", "@f", s)
        out.append(s)
    return out


# =============================================================================================
# switch
# =============================================================================================
@pytest.mark.parametrize("raw,expected", [
    (None, 3), ("", 3), ("0", 0), ("off", 0), ("none", 0), ("  OFF  ", 0),
    ("1", 3), ("on", 3), ("all", 3), ("both", 3),
    ("down", 1), ("w_down", 1), ("p1", 1),
    ("up", 2), ("w_up", 2), ("streams", 2), ("p2", 2), ("  UP  ", 2),
])
def test_switch_words(raw, expected):
    assert PF.parse_switch(raw) == (expected, None)


def test_default_is_on_and_disable_wins(monkeypatch):
    """Unset means the shipped default (both halves); the rollback var beats every word."""
    assert PF.parse_switch(None) == (3, None)
    assert PF.parse_switch("") == (3, None)
    assert PF.resolve("all", "1") == (0, None, PF.DISABLE_ENV)
    assert PF.resolve(None, " TRUE ") == (0, None, PF.DISABLE_ENV)
    assert PF.resolve("down", "0") == (1, None, "")
    assert PF.resolve("off", None) == (0, None, "")
    # the one importer reads the pair at import time; a second call re-reads the same env
    monkeypatch.setenv(PF.ENV, "all")
    monkeypatch.setenv(PF.DISABLE_ENV, "1")
    assert M._env_hc_prefetch() == 0
    assert M.metrics()["hc_prefetch"]["disabled_by"] == PF.DISABLE_ENV
    monkeypatch.delenv(PF.DISABLE_ENV)
    assert M._env_hc_prefetch() == 3, "unset/disabled-off must fall back to the shipped default"
    assert M.metrics()["hc_prefetch"]["disabled_by"] == ""
    monkeypatch.delenv(PF.ENV)
    assert M._env_hc_prefetch() == 3


def test_unknown_switch_word_is_off_and_counted(monkeypatch):
    monkeypatch.setenv(PF.ENV, "prefetch-everything")
    M.reset_counters()
    assert M._env_hc_prefetch() == 0
    assert M.metrics()["hc_prefetch_rejected_reason"] == {PF.BAD_WORD: 1}
    # ... and the one-shot warning does not become a counter per call.
    assert M._env_hc_prefetch() == 0
    assert M.metrics()["hc_prefetch_rejected_reason"] == {PF.BAD_WORD: 2}


def test_switch_off_also_means_no_call_counter(monkeypatch, kernels):
    _off(monkeypatch)
    x, down, up, gamma, gate = _inputs()
    M.hc_mix(x, down, up, gamma, 1e-6, gate)
    m = M.metrics()
    assert (m["hc_prefetch_calls"], m["hc_prefetch_down_applied"],
            m["hc_prefetch_up_applied"]) == (0, 0, 0)


# =============================================================================================
# dispatch: default off is the frozen launch tuple (no PREFETCH kwarg)
# =============================================================================================
def test_switch_off_dispatch_is_frozen(monkeypatch, kernels):
    """The pre-change T=1 tuple, read off ``hc_mix.py`` and pinned as constants."""
    _off(monkeypatch)
    x, down, up, gamma, gate = _inputs()
    out, inj = M.hc_mix(x, down, up, gamma, 1e-6, gate)

    assert tuple(out.shape) == (1, H) and tuple(inj.shape) == (1, HC)
    assert _launches(kernels) == {"_hc_down_kernel": [(32,)], "_hc_up_kernel": [(32,)]}
    d = kernels["_hc_down_kernel"].calls[0]
    assert d["kwargs"] == {"n_out": 32, "BT": 1, "RB": 8, "BK": 2048, "HAS_GATE": True,
                           "NARROW": True, "EPS": 1e-6, "D_CONST": D, "HC_CONST": HC,
                           "H_CONST": H, "RANK_CONST": RANK, "FOLD": False,
                           "FOLD_INJECTION": False}
    assert "PREFETCH" not in d["kwargs"], "default-off must not send the new constexpr"
    u = kernels["_hc_up_kernel"].calls[0]
    assert u["kwargs"] == {"n_cb": 32, "BT": 1, "CB": 64, "D_CONST": D, "H_CONST": H,
                           "HC_CONST": HC, "RANK_CONST": RANK, "NARROW": True}
    assert "PREFETCH" not in u["kwargs"]


def test_switch_on_all_sends_prefetch_to_both(monkeypatch, kernels):
    _on(monkeypatch)
    x, down, up, gamma, gate = _inputs()
    M.hc_mix(x, down, up, gamma, 1e-6, gate)
    assert _launches(kernels) == {"_hc_down_kernel": [(32,)], "_hc_up_kernel": [(32,)]}
    assert kernels["_hc_down_kernel"].calls[0]["kwargs"]["PREFETCH"] is True
    assert kernels["_hc_up_kernel"].calls[0]["kwargs"]["PREFETCH"] is True
    m = M.metrics()
    assert (m["hc_prefetch_calls"], m["hc_prefetch_down_applied"],
            m["hc_prefetch_up_applied"]) == (1, 1, 1)


def test_switch_down_only_sends_down(monkeypatch, kernels):
    _on(monkeypatch, bits=1)
    x, down, up, gamma, gate = _inputs()
    M.hc_mix(x, down, up, gamma, 1e-6, gate)
    assert kernels["_hc_down_kernel"].calls[0]["kwargs"]["PREFETCH"] is True
    assert "PREFETCH" not in kernels["_hc_up_kernel"].calls[0]["kwargs"]
    m = M.metrics()
    assert (m["hc_prefetch_down_applied"], m["hc_prefetch_up_applied"]) == (1, 0)


def test_switch_up_only_sends_up(monkeypatch, kernels):
    _on(monkeypatch, bits=2)
    x, down, up, gamma, gate = _inputs()
    M.hc_mix(x, down, up, gamma, 1e-6, gate)
    assert "PREFETCH" not in kernels["_hc_down_kernel"].calls[0]["kwargs"]
    assert kernels["_hc_up_kernel"].calls[0]["kwargs"]["PREFETCH"] is True
    m = M.metrics()
    assert (m["hc_prefetch_down_applied"], m["hc_prefetch_up_applied"]) == (0, 1)


def test_t_ge_2_never_reaches_the_vector_kernels(monkeypatch, kernels):
    """The arm is a T=1 vector-path change; the dot path must not see the kwarg."""
    _on(monkeypatch)
    x, down, up, gamma, gate = _inputs(t=8)
    M.hc_mix(x, down, up, gamma, 1e-6, gate)
    assert "_hc_down_kernel" not in _launches(kernels)
    m = M.metrics()
    assert (m["hc_prefetch_calls"], m["hc_prefetch_down_applied"],
            m["hc_prefetch_up_applied"]) == (1, 0, 0)


def test_t1_splitk_arm_refuses_the_prefetch(monkeypatch, kernels):
    _on(monkeypatch)
    monkeypatch.setattr(M, "_ENV_T1_SPLITK", M.T1_SPLITK_DOWN | M.T1_SPLITK_UP)
    x, down, up, gamma, gate = _inputs()
    M.hc_mix(x, down, up, gamma, 1e-6, gate)
    assert "_hc_down_dot_kernel" in _launches(kernels)
    m = M.metrics()
    assert (m["hc_prefetch_down_applied"], m["hc_prefetch_up_applied"]) == (0, 0)
    assert m["hc_prefetch_rejected_reason"].get(PF.T1_SPLITK_ARM) == 1


# =============================================================================================
# structural / operand gate: the five counter-examples
# =============================================================================================
def _live_down_src():
    import inspect

    return inspect.getsource(M._hc_down_kernel.fn)


def _live_up_src():
    import inspect

    return inspect.getsource(M._hc_up_kernel.fn)


def test_structural_gate_accepts_the_live_source():
    assert PF.check_down_source(_live_down_src(), "_hc_down_kernel") is None
    assert PF.check_up_source(_live_up_src(), "_hc_up_kernel") is None
    assert M._PREFETCH_STRUCT == {"down": None, "up": None}


def test_duplicate_first_block_load_is_rejected():
    src = _live_down_src() + "\n    wv_pf = tl.load(w_down_ptr + rows[:, None])\n"
    assert PF.check_down_source(src, "_hc_down_kernel") == PF.DOWN_NOT_UNIQUE


def test_missing_first_block_load_is_rejected():
    src = _live_down_src().replace("wv_pf = tl.load(", "wv_pf_disabled = tl.load(")
    assert PF.check_down_source(src, "_hc_down_kernel") == PF.DOWN_NOT_FOUND


#: The retired four-deep prologue, verbatim in shape: all four tiles above the loop.
FOUR_DEEP_UP_SRC = """
@triton.jit
def _hc_up_kernel(xn_ptr, w_up_ptr, lr_ptr, out_ptr, T, PREFETCH: tl.constexpr):
    if PREFETCH:
        wv0 = tl.load(w_up_ptr + a)
        wv1 = tl.load(w_up_ptr + b)
        wv2 = tl.load(w_up_ptr + c)
        wv3 = tl.load(w_up_ptr + d)
    for s in tl.static_range(HC_CONST):
        if s == 0:
            wv = wv0.to(tl.float32)
        elif s == 1:
            wv = wv1.to(tl.float32)
        elif s == 2:
            wv = wv2.to(tl.float32)
        else:
            wv = wv3.to(tl.float32)
"""


def test_four_deep_up_source_is_rejected_with_the_service_ub_error():
    """Four tiles resident do not fit the production UB; the reason carries the JIT's own text."""
    why = PF.check_up_source(FOUR_DEEP_UP_SRC, "_hc_up_kernel")
    assert why == PF.UP_FOUR_DEEP_UB
    for token in ("ub overflow", "2637824 bits", "2031616 bits"):
        assert token in why


def test_off_ttir_is_unchanged_from_the_pre_flip_baseline():
    """The off-arm programme must stay byte-identical to the pre-flip one (two recipes)."""
    for name, fn, sig, ce in (("down", M._hc_down_kernel, DOWN_SIG, DOWN_CE),
                              ("up", M._hc_up_kernel, UP_SIG, UP_CE)):
        assert _loc_stripped_sha(_ttir(fn, sig, ce, prefetch=False,
                                       arch="Ascend950PR_957c")) == OFF_TTIR_RAW_SHA[name]
    missing = [n for n, d in SERVICE_OFF_DIRS.items()
               if not (SERVICE_CACHE / d / f"_hc_{n}_kernel.ttir").exists()]
    if missing:
        pytest.skip(f"service JIT cache absent for {missing}; raw-recipe half asserted")
    for name, digest in OFF_TTIR_SERVICE_SHA.items():
        path = SERVICE_CACHE / SERVICE_OFF_DIRS[name] / f"_hc_{name}_kernel.ttir"
        assert _loc_stripped_sha(path.read_text()) == digest


def test_up_segment_count_must_be_four():
    src = re.sub(r"^[ \t]*wv3[ \t]*=.*?k_offs\[None, :\]\)\n", "", _live_up_src(),
                 flags=re.MULTILINE | re.DOTALL)
    assert PF.check_up_source(src, "_hc_up_kernel") == PF.UP_SEGMENTS


def test_up_s_order_break_is_rejected():
    src = _live_up_src()
    # Rewire the four consumption branches to 3,2,1,0 (the loads are still 0..3).
    for old, new in (("wv = wv0.to", "wv = wvTMP.to"),
                     ("wv = wv1.to", "wv = wv0.to"),
                     ("wv = wv2.to", "wv = wv1.to"),
                     ("wv = wv3.to", "wv = wv2.to"),
                     ("wv = wvTMP.to", "wv = wv3.to")):
        src = src.replace(old, new)
    assert PF.check_up_source(src, "_hc_up_kernel") == PF.UP_S_ORDER


def test_up_missing_s_chain_is_rejected():
    src = _live_up_src().replace("wv = wv0.to(tl.float32)", "wv0.to(tl.float32)")
    assert PF.check_up_source(src, "_hc_up_kernel") == PF.UP_S_MISSING


def test_kernel_name_mismatch_is_rejected():
    assert PF.check_down_source(_live_down_src(), "_hc_down_kernel_v2") == PF.KERNEL_NAME
    assert PF.check_up_source(_live_up_src(), "_hc_up_kernel_v2") == PF.KERNEL_NAME


def test_w_down_type_mismatch_is_rejected():
    reasons = PF.check_call(torch.zeros((RANK, D), dtype=torch.float32),
                            torch.zeros((D, RANK), dtype=torch.bfloat16), (RANK, D), (D, RANK))
    assert reasons == {"down": PF.W_DOWN_TYPE, "up": None}


def test_w_up_shape_mismatch_is_rejected():
    reasons = PF.check_call(torch.zeros((RANK, D), dtype=torch.bfloat16),
                            torch.zeros((D, RANK + 1), dtype=torch.bfloat16), (RANK, D),
                            (D, RANK))
    assert reasons == {"down": None, "up": PF.W_UP_SHAPE}


def test_fp32_w_down_disables_the_half_and_counts(monkeypatch, kernels):
    _on(monkeypatch)
    x, down, up, gamma, gate = _inputs(down_dtype=torch.float32)
    M.hc_mix(x, down, up, gamma, 1e-6, gate)
    assert "PREFETCH" not in kernels["_hc_down_kernel"].calls[0]["kwargs"]
    assert kernels["_hc_up_kernel"].calls[0]["kwargs"]["PREFETCH"] is True
    m = M.metrics()
    assert (m["hc_prefetch_down_applied"], m["hc_prefetch_up_applied"]) == (0, 1)
    assert m["hc_prefetch_rejected_reason"].get(PF.W_DOWN_TYPE) == 1


def test_mask_prefetch_bits_is_per_half():
    assert M._mask_prefetch_bits(3, {"down": None, "up": None}) == (3, [])
    assert M._mask_prefetch_bits(3, {"down": PF.DOWN_NOT_UNIQUE, "up": None}) == (
        2, [PF.DOWN_NOT_UNIQUE])
    assert M._mask_prefetch_bits(3, {"down": None, "up": PF.UP_SEGMENTS}) == (
        1, [PF.UP_SEGMENTS])
    assert M._mask_prefetch_bits(1, {"down": None, "up": PF.UP_SEGMENTS}) == (1, [])


def test_a_gated_out_half_dispatches_the_other_half(monkeypatch, kernels):
    _on(monkeypatch)
    monkeypatch.setattr(M, "_PREFETCH_STRUCT", {"down": PF.DOWN_NOT_UNIQUE, "up": None})
    monkeypatch.setattr(M, "_PREFETCH_STRUCT_BITS", 2)
    x, down, up, gamma, gate = _inputs()
    M.hc_mix(x, down, up, gamma, 1e-6, gate)
    assert "PREFETCH" not in kernels["_hc_down_kernel"].calls[0]["kwargs"]
    assert kernels["_hc_up_kernel"].calls[0]["kwargs"]["PREFETCH"] is True
    m = M.metrics()
    assert (m["hc_prefetch_down_applied"], m["hc_prefetch_up_applied"]) == (0, 1)
    assert m["hc_prefetch"]["effective"] == 2
    assert m["hc_prefetch"]["struct_down"] == PF.DOWN_NOT_UNIQUE


# =============================================================================================
# codegen: TTIR load order (CPU compile, no device)
# =============================================================================================
def test_default_off_ttir_matches_the_frozen_pre_change_digest():
    for name, fn, sig, ce in (("down", M._hc_down_kernel, DOWN_SIG, DOWN_CE),
                              ("up", M._hc_up_kernel, UP_SIG, UP_CE)):
        assert _ttir_digest(_ttir(fn, sig, ce, prefetch=False)) == FROZEN_TTIR_SHA[name]


def test_default_off_ttir_is_identical_in_a_clean_subprocess():
    """sha256 proof from a separate process: env unset and ``=0`` both hit the frozen digest."""
    script = textwrap.dedent(
        """
        import hashlib, json, re, sys
        from tileinfer.providers.capability import hc_mix as M

        DOWN_SIG = %r
        DOWN_CE = %r
        UP_SIG = %r
        UP_CE = %r

        def digest(ttir):
            out = []
            for ln in ttir.splitlines():
                s = ln.strip()
                if not s or s.startswith("//") or s.startswith("#"):
                    continue
                s = re.sub(r"loc\\([^)]*\\)", "loc", s)
                s = re.sub(r"%%\\w+", "%%v", s)
                s = re.sub(r"#[a-z]+\\d+", "#loc", s)
                out.append(s)
            return hashlib.sha256("\\n".join(out).encode()).hexdigest()

        def ttir(fn, sig, ce):
            from triton._C.libtriton import ir
            from triton.backends.ascend.compiler import NPUOptions
            from triton.compiler.compiler import ASTSource
            ctx = ir.context(); ir.load_dialects(ctx)
            src = ASTSource(fn=fn, signature=dict(sig), constexprs=dict(ce))
            opts = NPUOptions(arch="Ascend910B", num_warps=32)
            return str(src.make_ir(None, opts, {}, {}, ctx))

        d = dict(DOWN_CE); d["PREFETCH"] = False
        u = dict(UP_CE); u["PREFETCH"] = False
        print(json.dumps({"down": digest(ttir(M._hc_down_kernel, DOWN_SIG, d)),
                          "up": digest(ttir(M._hc_up_kernel, UP_SIG, u))}))
        """ % (DOWN_SIG, DOWN_CE, UP_SIG, UP_CE))
    pytest.importorskip("triton")
    digests = []
    for value in (None, "0"):
        env = dict(os.environ)
        env.pop(PF.ENV, None)
        if value is not None:
            env[PF.ENV] = value
        proc = subprocess.run([sys.executable, "-c", script], cwd=str(ROOT), env=env,
                              capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stderr[-2000:]
        digests.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    assert digests[0] == digests[1] == FROZEN_TTIR_SHA


def test_codegen_moves_the_first_w_down_load_above_the_sumsq_reduce():
    off = _ttir(M._hc_down_kernel, DOWN_SIG, DOWN_CE, prefetch=False)
    on = _ttir(M._hc_down_kernel, DOWN_SIG, DOWN_CE, prefetch=True)
    wv_off, wv_on = _load_lines(off, "8x2048"), _load_lines(on, "8x2048")
    sums_off, sums_on = _sum_lines(off), _sum_lines(on)
    assert len(wv_off) == 4 and len(wv_on) == 4       # kb = 0..3, one tile each
    # The first ``tl.sum`` in the down body is ``sumsq`` (then one scalar s_g and one dot
    # reduce per K block, plus the gate dot -- 13 in total with the gate on).
    assert len(sums_off) == 13 and len(sums_on) == 13
    assert wv_off[0] > sums_off[0], "incumbent: first weight load is after the reduce"
    assert wv_on[0] < sums_on[0], "prefetch: first weight load must be before the reduce"


def test_codegen_pipelines_w_up_two_deep_before_each_stream_reduce():
    """The shipped P2 is a 2-deep pipeline: peak two bf16 tiles, every tile one reduce ahead.

    The four-deep shape (all four loads above the loop) was rejected by the production JIT with
    ``ub overflow, requires 2637824 bits while 2031616 bits available``; this test pins the
    fallback that replaced it, not the dead shape.
    """
    off = _ttir(M._hc_up_kernel, UP_SIG, UP_CE, prefetch=False)
    on = _ttir(M._hc_up_kernel, UP_SIG, UP_CE, prefetch=True)
    wv_off, wv_on = _load_lines(off, "64x256"), _load_lines(on, "64x256")
    sums_off, sums_on = _sum_lines(off), _sum_lines(on)
    assert len(wv_off) == len(wv_on) == 4
    assert len(sums_off) == len(sums_on) == 4
    # incumbent: each stream's reduce happens before the next stream's load (serial).
    assert sums_off[0] < wv_off[1]
    # 2-deep: pair 0/1 above the first reduce, then 2 and 3 issued one reduce ahead.
    assert wv_on[0] < wv_on[1] < sums_on[0]
    assert sums_on[0] < wv_on[2] < sums_on[1]
    assert sums_on[1] < wv_on[3] < sums_on[2]


def test_codegen_fp_op_sequence_is_unchanged_by_the_reorder():
    """Only loads/address math move; the arithmetic programme is identical (W-grade claim)."""
    for fn, sig, ce, name in ((M._hc_down_kernel, DOWN_SIG, DOWN_CE, "down"),
                              (M._hc_up_kernel, UP_SIG, UP_CE, "up")):
        off = _ttir(fn, sig, ce, prefetch=False)
        on = _ttir(fn, sig, ce, prefetch=True)
        assert _fp_ops(on) == _fp_ops(off), name


def _ttir_after_passes(ttir_text):
    """Run the backend's real TTIR stage (``make_ttir``) on CPU, no device.

    This is the stage that owns inliner/CSE/LICM/canonicalize and the Ascend
    ``graph_optimize`` pass, i.e. the first place a prefetch could be undone.
    """
    pytest.importorskip("triton")
    import tempfile

    from triton._C.libtriton import ir
    from triton.backends.ascend.compiler import AscendBackend, NPUOptions, make_ttir
    from triton.backends.compiler import GPUTarget

    ctx = ir.context()
    ir.load_dialects(ctx)
    AscendBackend(GPUTarget("npu", "Ascend910B", 0)).load_dialects(ctx)
    fd, path = tempfile.mkstemp(suffix=".ttir")
    with os.fdopen(fd, "w") as fh:
        fh.write(ttir_text)
    mod = ir.parse_mlir_module(path, ctx)
    mod.context = ctx
    os.unlink(path)
    make_ttir(mod, {"hash": "test"}, NPUOptions(arch="Ascend910B", num_warps=32))
    return str(mod)


def test_the_ttir_pass_pipeline_does_not_undo_the_prefetch():
    """The first place a hoisted load could be sunk: ``make_ttir`` (CSE/LICM/canonicalize)."""
    for name, fn, sig, ce, tile in (("down", M._hc_down_kernel, DOWN_SIG, DOWN_CE, "8x2048"),
                                    ("up", M._hc_up_kernel, UP_SIG, UP_CE, "64x256")):
        off = _ttir_after_passes(_ttir(fn, sig, ce, prefetch=False))
        on = _ttir_after_passes(_ttir(fn, sig, ce, prefetch=True))
        wv_off = _load_lines(off, tile)
        wv_on = _load_lines(on, tile)
        rd_off = [i for i, ln in enumerate(_main_body(off).splitlines(), 1)
                  if '"tt.reduce"' in ln]
        rd_on = [i for i, ln in enumerate(_main_body(on).splitlines(), 1)
                 if '"tt.reduce"' in ln]
        if name == "down":
            assert wv_off[0] > rd_off[0] and wv_on[0] < rd_on[0]
        else:
            assert rd_off[0] < wv_off[1], "incumbent is serial after the passes"
            assert wv_on[0] < wv_on[1] < rd_on[0], "the first pair is hoisted"
            assert rd_on[0] < wv_on[2] < rd_on[1], "wv2 must stay one reduce ahead"
            assert rd_on[1] < wv_on[3] < rd_on[2], "wv3 must stay one reduce ahead"


# =============================================================================================
# numerics: a CPU reference of both kernels, same arithmetic, different read order
# =============================================================================================
def _bf16(x):
    return x.to(torch.bfloat16).float()


def _ref_down(x, w_down, gamma, gate, prefetch, n_out=2, bk=8):
    """The vector down kernel at one token, with the P1 load hoisted (or not)."""
    x = x.float()
    hc, h, dd, rank = HC, H, D, RANK
    rb = rank // n_out
    lrs = []
    injs = []
    for ob in range(n_out):
        rows = torch.arange(ob * rb, (ob + 1) * rb)
        cache = {}
        if prefetch:
            cache[0] = w_down[rows, :bk].float()
        xrow = x[0].view(hc, h)
        sumsq = (xrow * xrow).sum(dim=1)
        scale = torch.rsqrt(sumsq / h + 1e-6)
        acc = torch.zeros(rb, dtype=torch.float32)
        inj = torch.zeros(hc, dtype=torch.float32)
        for kb in range(dd // bk):
            k = kb * bk
            group = k // h
            xc = x[0, k:k + bk]
            gc = gamma[k:k + bk].float()
            xnb = _bf16((xc * (1.0 + gc)) * scale[group])
            wv = cache[kb] if kb in cache else w_down[rows, k:k + bk].float()
            acc = acc + (wv * xnb).sum(dim=1)
            if gate is not None:
                gw = gate[:, k:k + bk].float()
                inj = inj + (gw * xnb).sum(dim=1)
        lr = _bf16(acc / hc)
        lrs.append(_bf16(lr * torch.sigmoid(lr)))
        injs.append(2.0 * torch.sigmoid(_bf16(inj / hc)))
    return torch.cat(lrs), torch.cat(injs)


def _ref_up(xn, w_up, lr, prefetch, cb=64, n_cb=32):
    """The vector up kernel: four stream tiles, ``s = 0,1,2,3`` consumption."""
    out = torch.zeros(H, dtype=torch.float32)
    order = [0, 1, 2, 3]
    for b in range(n_cb):
        c_offs = torch.arange(b * cb, (b + 1) * cb)
        tiles = {}
        if prefetch:
            tiles = {s: w_up[(c_offs + s * H), :].float() for s in order}
        acc = torch.zeros(cb, dtype=torch.float32)
        for s in order:
            wv = tiles[s] if s in tiles else w_up[(c_offs + s * H), :].float()
            g = (wv * lr.float()[None, :]).sum(dim=1)
            acc = acc + torch.sigmoid(_bf16(g)) * xn[(c_offs + s * H)].float()
        out[c_offs] = acc / HC
    return out.to(torch.bfloat16)


def test_numerical_equivalence_reordered_loads_down():
    torch.manual_seed(11)
    x = torch.randn((1, D), dtype=torch.bfloat16)
    w_down = torch.randn((RANK, D), dtype=torch.bfloat16)
    gamma = torch.randn((D,), dtype=torch.float32)
    gate = torch.randn((HC, D), dtype=torch.bfloat16)
    a = _ref_down(x, w_down, gamma, gate, prefetch=False)
    b = _ref_down(x, w_down, gamma, gate, prefetch=True)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_numerical_equivalence_reordered_loads_up():
    torch.manual_seed(12)
    xn = torch.randn((D,), dtype=torch.bfloat16)
    w_up = torch.randn((D, RANK), dtype=torch.bfloat16)
    lr = torch.randn((RANK,), dtype=torch.bfloat16)
    a = _ref_up(xn, w_up, lr, prefetch=False)
    b = _ref_up(xn, w_up, lr, prefetch=True)
    assert torch.equal(a, b)


def test_the_s_order_is_load_bearing():
    """A deliberately non-associative four-term sum: reversing ``s`` is *not* equal."""
    terms = [1e8, 1.0, -1e8, 1.0]

    def accumulate(order):
        acc = torch.zeros((), dtype=torch.float32)
        for i in order:
            acc = acc + torch.tensor(terms[i], dtype=torch.float32)
        return acc

    forward = accumulate([0, 1, 2, 3])
    reversed_ = accumulate([3, 2, 1, 0])
    assert torch.equal(forward, torch.tensor(1.0))
    assert not torch.equal(forward, reversed_), "s order must be preserved, not just permuted"


# =============================================================================================
# metrics, reset, plan id
# =============================================================================================
def test_metrics_has_both_prefetch_blocks(monkeypatch, kernels):
    _on(monkeypatch)
    x, down, up, gamma, gate = _inputs()
    M.hc_mix(x, down, up, gamma, 1e-6, gate)
    m = M.metrics()
    assert m["hc_prefetch_calls"] == 1
    assert m["hc_prefetch_down_applied"] == 1
    assert m["hc_prefetch_up_applied"] == 1
    assert isinstance(m["hc_prefetch_rejected_reason"], dict)
    assert m["hc_prefetch"] == {"env": PF.ENV, "requested": 3, "effective": 3,
                                "struct_down": "ok", "struct_up": "ok",
                                "disabled_by": ""}


def test_reset_counters_clears_the_reason_histogram(monkeypatch, kernels):
    _on(monkeypatch)
    M._record_prefetch_reject("synthetic")
    assert M.metrics()["hc_prefetch_rejected_reason"] == {"synthetic": 1}
    M.reset_counters()
    assert M.metrics()["hc_prefetch_rejected_reason"] == {}
    assert M.metrics()["hc_prefetch_calls"] == 0


def test_the_plan_id_does_not_move():
    """A default-off bring-up hook must not churn the shipped plan identity."""
    pinned = json.loads((ROOT / "tests" / "fixtures" / "qwen4_serve_plan.json").read_text())
    assert pinned["plan_id"] == "9126628fda14f7e5"
    from tileinfer.contracts.plan import Plan

    assert Plan.from_dict(pinned).compute_id() == "9126628fda14f7e5"
