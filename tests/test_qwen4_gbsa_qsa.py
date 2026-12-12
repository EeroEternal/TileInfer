"""CPU tests for P2 ② (G2 compress): the source transform, the grid math, and the gate.

No device: the kernel itself is verified bitwise on hardware by `raw/P2_B1_g2_bitwise.py`.
"""

from __future__ import annotations

import inspect
import logging

import pytest
import torch

from tileinfer.bridge import qwen4_gbsa
from tileinfer.providers.capability import gbsa_qsa


VENDOR_LIKE = '''def _compress_qsa_groups_kernel(
    raw_keys_ptr,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESS_RATIO: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    # body unchanged below this line
    for group_offset in tl.range(0, COMPRESS_RATIO):
        acc += group_offset
'''


def test_transform_relocates_the_row_and_keeps_the_body() -> None:
    out = gbsa_qsa.transform_source(VENDOR_LIKE)
    assert "def _compress_qsa_groups_g2(" in out
    assert "group_prefix_ptr," in out
    # the locator landed where `row = tl.program_id(0)` was
    assert "program = tl.program_id(0)" in out
    assert "row = query_row_start + phase + COMPRESS_RATIO * group_index" in out
    # ... and the vendor body after it is byte-identical to the input body
    body_in = VENDOR_LIKE.split("    row = tl.program_id(0)\n", 1)[1]
    body_out = out.split("vendor body from here", 1)[1].split("\n", 1)[1]
    assert body_out.rstrip("\n") == body_in.rstrip("\n")


def test_transform_refuses_a_moved_anchor() -> None:
    with pytest.raises(RuntimeError, match="no longer starts"):
        gbsa_qsa.transform_source(VENDOR_LIKE.replace("row = tl.program_id(0)", "row = 0"))


def test_transform_refuses_a_signature_change() -> None:
    with pytest.raises(RuntimeError, match="signature anchor"):
        gbsa_qsa.transform_source(
            VENDOR_LIKE.replace("    num_requests,\n", "    num_reqs,\n"))


def test_transform_refuses_a_body_that_reads_program_id() -> None:
    bad = VENDOR_LIKE + "    other = tl.program_id(0)\n"
    with pytest.raises(RuntimeError, match="body itself reads program_id"):
        gbsa_qsa.transform_source(bad)


def test_group_prefix_is_the_exclusive_cumsum_of_ceil() -> None:
    qsl = torch.tensor([0, 480, 960, 961], dtype=torch.int32)
    # ceil(480/4)=120, ceil(480/4)=120, ceil(1/4)=1  -> inclusive cumsum [120,240,241]
    assert gbsa_qsa.group_prefix(qsl, 4).tolist() == [120, 240, 241]
    assert gbsa_qsa.group_prefix(qsl, 4).dtype is torch.int32


def test_group_prefix_covers_ragged_lengths() -> None:
    # 3 + 5 + 4 tokens: ceil(3/4)=1, ceil(5/4)=2, ceil(4/4)=1 -> [1,3,4]
    qsl = torch.tensor([0, 3, 8, 12], dtype=torch.int32)
    assert gbsa_qsa.group_prefix(qsl, 4).tolist() == [1, 3, 4]


def test_group_prefix_with_an_empty_request() -> None:
    # an empty request must not swallow the next request's first group
    qsl = torch.tensor([0, 8, 8, 16], dtype=torch.int32)
    assert gbsa_qsa.group_prefix(qsl, 4).tolist() == [2, 2, 4]


def _locate(p: int, prefix, qsl, positions, ratio=4):
    """Python model of the kernel's locator: must agree with the kernel by construction."""
    total = int(prefix[-1])
    if p >= total:
        return None
    lo, hi = 0, len(prefix) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if int(prefix[mid]) > p:
            hi = mid
        else:
            lo = mid + 1
    req = lo
    base = int(prefix[req - 1]) if req > 0 else 0
    k = p - base
    qstart, qend = int(qsl[req]), int(qsl[req + 1])
    phase = (ratio - 1 - int(positions[qstart]) % ratio) % ratio
    row = qstart + phase + ratio * k
    return None if row >= qend else row


def test_locator_covers_every_aligned_row_exactly_once() -> None:
    # the completeness claim, checked by construction over several packings
    cases = [
        ([0, 8, 16], 8),            # equal lengths, phase 0 in both
        ([0, 8, 13, 21], 8),        # ragged, phases differ
        ([0, 8, 8, 16], 8),         # an empty request in the middle
        ([0, 1, 5, 9], 4),          # one-token request at the front
    ]
    for lengths, per in cases:
        qsl = torch.tensor(lengths, dtype=torch.int32)
        total = int(lengths[-1])
        offset = 0
        positions = torch.zeros(total, dtype=torch.int64)
        for r in range(len(lengths) - 1):
            n = lengths[r + 1] - lengths[r]
            positions[offset:offset + n] = torch.arange(n, dtype=torch.int64) + (r * 3) % 7
            offset += n
        prefix = gbsa_qsa.group_prefix(qsl, 4).tolist()
        produced = []
        for p in range(-(-total // 4) + (len(lengths) - 1)):
            row = _locate(p, prefix, qsl.tolist(), positions.tolist())
            if row is not None:
                produced.append(row)
        # every aligned row (pos % 4 == 3) is produced exactly once
        aligned = [i for i in range(total) if int(positions[i]) % 4 == 3]
        assert sorted(produced) == aligned, (lengths, sorted(produced), aligned)
        assert len(set(produced)) == len(produced)


def test_gate_falls_back_on_the_non_fused_path(monkeypatch) -> None:
    # R1: the grid cut is only legal in the fused specialization, where the store carries the
    # valid-slot mask.  Non-fused must call the original function object, not an equivalent.
    calls = {"orig": 0}

    def orig(*args, **kwargs):
        calls["orig"] += 1
        return ("orig", args[0].shape)

    qwen4_gbsa.reset_for_tests()
    wrapper = qwen4_gbsa._make_wrapper(orig)
    out = wrapper(torch.zeros(8, 1, 128, dtype=torch.bfloat16), None, None, None, None, None,
                  None, None, 4)
    assert calls["orig"] == 1 and out[0] == "orig"
    assert qwen4_gbsa._COUNTERS["fallback_non_fused"] == 1


def test_gate_uses_the_op_on_the_fused_path(monkeypatch) -> None:
    seen = {}

    def fake_op(*args):
        seen["called"] = True
        seen["rows"] = args[-3]
        seen["ratio"] = args[-2]

    def orig(*args, **kwargs):  # must not be called
        raise AssertionError("the fused path must not call the vendor wrapper")

    qwen4_gbsa.reset_for_tests()
    qwen4_gbsa._MODE = "g2"
    monkeypatch.setattr(qwen4_gbsa, "_OP", fake_op)
    wrapper = qwen4_gbsa._make_wrapper(orig)
    tok = torch.zeros(3840, 1, 128, dtype=torch.bfloat16)
    wrapper(tok, None, torch.zeros(4), torch.zeros(2, 1, 128),
            torch.zeros(3840, dtype=torch.int32),          # token_to_req -> rows = 3840
            torch.zeros(9, dtype=torch.int32),             # query_start_loc
            torch.zeros(3840),                             # logical_positions
            torch.zeros(3840),                             # compressed_slots
            4,                                             # compress_ratio
            torch.zeros(1),                                # rope_cache
            norm_weight=torch.zeros(128), rotary_cache=torch.zeros(8, 64),
            compressed_cache=torch.zeros(4, 16, 1, 128))
    assert seen["called"] is True
    assert seen["rows"] == 3840 and seen["ratio"] == 4


def test_gate_pcp_uses_the_original_grid() -> None:
    calls = {"orig": 0}

    def orig(*args, **kwargs):
        calls["orig"] += 1
        return None

    qwen4_gbsa.reset_for_tests()
    qwen4_gbsa._MODE = "g2"
    qwen4_gbsa._PCP_ACTIVE = True
    wrapper = qwen4_gbsa._make_wrapper(orig)
    wrapper(torch.zeros(8, 1, 128, dtype=torch.bfloat16), None, None, None, None, None, None,
            None, 4, None, norm_weight=torch.zeros(128), rotary_cache=torch.zeros(8, 64),
            compressed_cache=torch.zeros(4, 16, 1, 128))
    # positional order is the vendor's: (..., compressed_slots, compress_ratio, rope_cache)
    assert calls["orig"] == 1
    assert qwen4_gbsa._COUNTERS["fallback_pcp"] == 1


def test_gate_falls_back_above_the_g2_request_ceiling(monkeypatch, caplog) -> None:
    # G2_SEARCH_STEPS = 12 -> the locator addresses at most 2**12 = 4096 requests.  R30 proved
    # the rows bitwise but never the ceiling; 4097 must take the vendor path, and say so once.
    calls = {"orig": 0, "op": 0}

    def orig(*args, **kwargs):
        calls["orig"] += 1
        return ("orig", args[0].shape)

    def fake_op(*args):
        calls["op"] += 1

    qwen4_gbsa.reset_for_tests()
    qwen4_gbsa._MODE = "g2"
    monkeypatch.setattr(qwen4_gbsa, "_OP", fake_op)
    wrapper = qwen4_gbsa._make_wrapper(orig)
    tok = torch.zeros(8, 1, 128, dtype=torch.bfloat16)
    qsl = torch.zeros(4098, dtype=torch.int32)          # num_requests = 4097
    for _ in range(2):
        out = wrapper(tok, None, torch.zeros(4), torch.zeros(2, 1, 128),
                      torch.zeros(8, dtype=torch.int32), qsl,
                      torch.zeros(8), torch.zeros(8), 4, torch.zeros(1),
                      norm_weight=torch.zeros(128), rotary_cache=torch.zeros(8, 64),
                      compressed_cache=torch.zeros(4, 16, 1, 128))
        assert out[0] == "orig"
    assert calls == {"orig": 2, "op": 0}
    assert qwen4_gbsa._COUNTERS["fallback_num_requests"] == 2
    # The reason must quote the live threshold, not a literal: with G2_SEARCH_STEPS=13 it
    # becomes ``num_requests>8192`` without touching the wrapper (R36 §6.1).
    assert qwen4_gbsa._COUNTERS["fallback_reason"] == \
        f"num_requests>{qwen4_gbsa.MAX_G2_REQUESTS}"
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1 and "4097" in warnings[0].getMessage()


def test_gate_uses_g2_at_the_request_ceiling(monkeypatch) -> None:
    # 4096 is still addressable: the boundary itself must not fall back.  The row count is kept
    # above the R38 row floor so this case isolates the *request* ceiling (otherwise the row
    # gate would answer first and the test would prove nothing).
    calls = {"orig": 0, "op": 0}

    def orig(*args, **kwargs):
        calls["orig"] += 1

    def fake_op(*args):
        calls["op"] += 1

    rows = qwen4_gbsa.G2_MIN_ROWS + 8
    qwen4_gbsa.reset_for_tests()
    qwen4_gbsa._MODE = "g2"
    monkeypatch.setattr(qwen4_gbsa, "_OP", fake_op)
    wrapper = qwen4_gbsa._make_wrapper(orig)
    tok = torch.zeros(rows, 1, 128, dtype=torch.bfloat16)
    qsl = torch.zeros(4097, dtype=torch.int32)          # num_requests = 4096
    wrapper(tok, None, torch.zeros(4), torch.zeros(2, 1, 128),
            torch.zeros(rows, dtype=torch.int32), qsl,
            torch.zeros(rows), torch.zeros(rows), 4, torch.zeros(1),
            norm_weight=torch.zeros(128), rotary_cache=torch.zeros(8, 64),
            compressed_cache=torch.zeros(4, 16, 1, 128))
    assert calls == {"orig": 0, "op": 1}
    assert qwen4_gbsa._COUNTERS["fallback_num_requests"] == 0
    assert qwen4_gbsa._COUNTERS["fallback_rows"] == 0
    assert qwen4_gbsa._COUNTERS["fallback_reason"] == ""


# --------------------------------------------------------------------------- #
# R38: the row floor (G2 only pays off above a measured row count)
# --------------------------------------------------------------------------- #
def _fused_call(wrapper, rows: int, num_requests: int = 4):
    """One fused-path call whose ``token_to_req`` has ``rows`` entries."""
    qsl = torch.zeros(num_requests + 1, dtype=torch.int32)
    return wrapper(torch.zeros(rows, 1, 128, dtype=torch.bfloat16), None,
                   torch.zeros(4), torch.zeros(2, 1, 128),
                   torch.zeros(rows, dtype=torch.int32), qsl,
                   torch.zeros(rows), torch.zeros(rows), 4, torch.zeros(1),
                   norm_weight=torch.zeros(128), rotary_cache=torch.zeros(8, 64),
                   compressed_cache=torch.zeros(4, 16, 1, 128))


def test_gate_falls_back_below_the_row_floor(monkeypatch, caplog) -> None:
    # R38 device scan: at rows <= 256 the G2 prefix launch costs more than the rows it saves
    # (0.87x at 64 rows, 0.90x eager), which is why R35 saw TPOT +1.1% while compressing.
    calls = {"orig": [], "op": []}

    def orig(*args, **kwargs):
        calls["orig"].append(args[0].shape[0])
        return ("orig", args[0].shape[0])

    def fake_op(*args):
        calls["op"].append(args[-3])

    qwen4_gbsa.reset_for_tests()
    qwen4_gbsa._MODE = "g2"
    monkeypatch.setattr(qwen4_gbsa, "_OP", fake_op)
    wrapper = qwen4_gbsa._make_wrapper(orig)
    for rows in (1, 63, qwen4_gbsa.G2_MIN_ROWS):
        out = _fused_call(wrapper, rows)
        assert out == ("orig", rows)
    assert calls["orig"] == [1, 63, qwen4_gbsa.G2_MIN_ROWS] and calls["op"] == []
    # the row floor is its own counter: a decode start must not look like an over-limit batch
    assert qwen4_gbsa._COUNTERS["fallback_rows"] == 3
    assert qwen4_gbsa._COUNTERS["fallback_num_requests"] == 0
    assert qwen4_gbsa._COUNTERS["fallback_reason"] == f"rows<={qwen4_gbsa.G2_MIN_ROWS}"
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1 and "rows=1" in warnings[0].getMessage()


def test_gate_uses_g2_one_row_above_the_floor(monkeypatch) -> None:
    seen = {}

    def fake_op(*args):
        seen["rows"] = args[-3]

    def orig(*args, **kwargs):
        raise AssertionError("above the row floor the vendor wrapper must not run")

    qwen4_gbsa.reset_for_tests()
    qwen4_gbsa._MODE = "g2"
    monkeypatch.setattr(qwen4_gbsa, "_OP", fake_op)
    wrapper = qwen4_gbsa._make_wrapper(orig)
    rows = qwen4_gbsa.G2_MIN_ROWS + 1
    _fused_call(wrapper, rows)
    assert seen["rows"] == rows
    assert qwen4_gbsa._COUNTERS["fallback_rows"] == 0
    assert qwen4_gbsa._COUNTERS["fallback_reason"] == ""


def test_row_floor_env_override(monkeypatch, caplog) -> None:
    env = "TILEINFER_QWEN4_GBSA_G2_MIN_ROWS"
    qwen4_gbsa.reset_for_tests()

    monkeypatch.setenv(env, "1024")
    assert qwen4_gbsa.configure_from_env()["g2_min_rows"] == 1024
    assert qwen4_gbsa.G2_MIN_ROWS == 1024

    monkeypatch.setenv(env, "0")                 # legal: the pre-R38 gate, for A/B re-runs
    assert qwen4_gbsa.configure_from_env()["g2_min_rows"] == 0

    monkeypatch.setenv(env, "nope")              # a typo must not disable the floor quietly
    assert qwen4_gbsa.configure_from_env()["g2_min_rows"] == qwen4_gbsa.G2_MIN_ROWS_DEFAULT
    qwen4_gbsa.configure_from_env()              # second read: still one warning
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1 and "nope" in warnings[0].getMessage()

    monkeypatch.delenv(env)
    assert qwen4_gbsa.configure_from_env()["g2_min_rows"] == qwen4_gbsa.G2_MIN_ROWS_DEFAULT


def test_metrics_expose_the_counters() -> None:
    qwen4_gbsa.reset_for_tests()
    block = qwen4_gbsa.metrics()
    for key in ("mode", "installed", "ours_calls", "vendor_calls", "fallback_non_fused",
                "fallback_disabled", "fallback_pcp", "counts_are_static_in_graph",
                # R38: the row floor must be explainable from a metrics dump
                "fallback_rows", "g2_min_rows"):
        assert key in block
    assert block["g2_min_rows"] == qwen4_gbsa.G2_MIN_ROWS_DEFAULT
    assert block["counts_are_static_in_graph"] is True


# --------------------------------------------------------------------------- #
# ③ store 4->2 (merged pair kernel)
# --------------------------------------------------------------------------- #
def test_pair_kernel_source_keeps_both_segments_masked() -> None:
    from tileinfer.providers.capability import gbsa_store

    src = gbsa_store.MERGED_KERNEL_SOURCE
    # each segment keeps its own valid predicate and its own clamp
    assert src.count("valid_a = ") == 1 and src.count("valid_b = ") == 1
    assert src.count("safe_a = ") == 1 and src.count("safe_b = ") == 1
    assert src.count("tl.store(") == 2          # one store per segment
    for token in ("slot_a >= 0", "slot_b >= 0", "capacity_a", "capacity_b"):
        assert token in src
    assert "tl.program_id(0)" in src            # row-ascending order is preserved


def test_normalise_trims_both_segments_to_the_shorter_one() -> None:
    from tileinfer.providers.capability import gbsa_store

    cache = torch.zeros(4, 16, 1, 8)
    slots = torch.zeros(10, dtype=torch.int64)
    rows = torch.zeros(6, 8)
    _, s, r, n = gbsa_store._normalise(cache, slots, rows)
    assert n == 6 and s.shape[0] == 6 and r.shape[0] == 6
    rows3 = torch.zeros(6, 1, 8)
    _, _, r3, _ = gbsa_store._normalise(cache, slots, rows3)
    assert r3.shape == (6, 8)                    # [head=1] is squeezed exactly like the vendor


def test_generated_kernel_from_the_real_vendor_source_is_valid_python() -> None:
    """Cheap guard before a device window: the generated file must at least parse."""
    import ast

    src = gbsa_qsa.transform_source(qwen4_gbsa.load_vendor()[0])
    ast.parse(src)                       # syntax
    tree = ast.parse(src)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef)][0]
    assert fn.name == "_compress_qsa_groups_g2"
    params = [a.arg for a in fn.args.args]
    assert "group_prefix_ptr" in params
    assert params.index("group_prefix_ptr") == params.index("num_requests") + 1
    # exactly one `return` early (the locator's slack exit) plus the ones inside the vendor body
    body = src.split("vendor body from here", 1)[1]
    assert "tl.program_id(0)" not in body
