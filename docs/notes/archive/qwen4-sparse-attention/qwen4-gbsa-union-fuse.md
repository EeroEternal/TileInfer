> **2026-12-11 更新**：interleaved ABBA 已完成，E2E **未见收益**（A 221.22 vs B 222.22 ms，配对中位 −0.80 ms，4/8 B 更快）。本文保留设计与逐位细节；结论见 `docs/notes/qwen4-sparse-attention.md` §3.2。

# Qwen4 GBSA prefill: pack + QsaUnionInputs fusion

Status: **implemented, default off** (`TILEINFER_QWEN4_GBSA_UNION_FUSE=1` enables).
The code and bitwise evidence are complete; the project rule requires a clean
end-to-end A/B before changing the default, and the 2026-12-11 window was
blocked by co-tenant occupancy.
Scope: prefill-only steps. Decode and mixed prefill/decode keep the vendor pack.

## 1. What was fused

Vendor prefill chain:

```text
LightningIndexerV2 -> pack_qsa_group_indices_npu -> qsa_union_inputs -> GenericBlockSparseAttention
```

`pack_qsa_group_indices_npu` writes:

- columns `0 .. block_topk-1`: selected compressed-group IDs;
- columns `block_topk .. block_topk+ratio-2`: the current incomplete-group token tail.

`QsaUnionInputs` only reads the first `block_topk` columns.  Its kernel:

1. masks negative IDs;
2. keeps IDs `< visible_lengths // compress_ratio`;
3. re-derives the residual tail from `visible_lengths` and `block_y=4`.

The three tail columns are a decode/MTP contract (`prepare_qsa_gbsa_inputs`
and `fia_short` read them), not a prefill one.  So for prefill-only steps the
pack kernel's group-column work can be replaced by copying the indexer's raw
group tensor into the same buffer slot.

## 2. Why the copy is bitwise equivalent

On a 3840-row prefill (TP2, 950PR) with the real LightningIndexerV2:

| property | value |
|---|---:|
| complete group slots (`sum min((pos+1)//4, seq_len//4, 512)`) | 1,441,280 |
| raw IDs valid inside those slots | 1,441,280 |
| raw IDs valid beyond those slots | **0** |
| raw IDs invalid inside those slots | **0** |
| packed first-512 columns == raw first-512 columns | **True** |

The indexer leaves `-1` in every column at or past the row's complete-group
count; Union drops negative IDs.  The copy therefore produces the same set of
blocks as pack, and the tail is irrelevant.

On-device equivalence (`tests/test_qwen4_gbsa_union_fuse.py`) compares
`union_idx`, `union_count` and `exact_mask` bit-for-bit after:

```text
baseline: pack(raw) -> union
fused:    copy(raw) -> union
```

All five parametrized device cases pass (the sixth row is an extra ad-hoc check):

| requests / rows | result |
|---|---|
| 1 × 3840 | equal |
| 1 × 1024 | equal |
| 3 × 480 = 1440 | equal |
| 33 + 32 + 32 = 97 (partial tail, non-multiple of 8) | equal |
| 4 × 256 = 1024 | equal |
| 2 × 2048 = 4096 | equal (ad-hoc check) |

## 3. Integration and gates

Bridge: `tileinfer/bridge/qwen4_gbsa_union.py`
Provider: `tileinfer/providers/capability/gbsa_union.py`
Bring-up hook: `qwen4_gbsa_union` in `tileinfer/bridge/compat_hooks.py`

The bridge wraps three vendor points:

1. `AscendQSAMetadataBuilder.prepare_step_metadata` marks the step's compressed
   metadata with `qsa_skip_pack = True` only when:
   - `qsa_request_plan` exists;
   - it has at least one `union_batches` entry;
   - it has **no** `decode_spans` (prefill-only);
   - the indexer is not in MTP `skip_topk` reuse.
2. `AscendQSAIndexer.forward` arms the copy for exactly that selection call.
3. `pack_qsa_group_indices_npu` copies `block_indices` into
   `out[:rows, :block_topk]` when armed; every shape/exception mismatch falls
   back to the vendor pack.

`compact_indices` keeps its `[rows, block_topk + ratio - 1]` shape, so the
Union op ABI is unchanged.  No CANN C++/tiling/proto rebuild is involved.

For A/B only, `TILEINFER_QWEN4_GBSA_UNION_FUSE_FILE` names a one-line file read
on the host once per metadata build: `0` forces the vendor pack, `1` allows the
plan-gated copy.  It is unset in production.

## 4. Cost and measured effect

Component time on a 3840-row prefill, 950PR (median, 50 reps, same stream):

| component | µs |
|---|---:|
| `out.fill_(-1)` | 8.7 |
| selection with no-op pack (LI + fill) | 194.4 |
| selection with vendor pack | 197.3 |
| selection with raw copy | 197.0 |
| vendor pack alone (strided/contiguous) | 40.4 |
| raw copy alone (`copy_`, 7.9 MB) | 6.4–7.2 |
| `contiguous()` of the 515-wide view | 7.9 |
| `qsa_union_inputs` | ~198 |

The kernel-level saving is real (40.4 → ~7 µs, one fewer launch), but it is
**much smaller than the earlier 1.6–1.9 ms/block estimate**, which had counted
a write/read round trip that Union still has to do.  A per-call, synchronized
selection+union latency check measured **736.7 → 675.1 µs/layer**, i.e.
**~62 µs/layer**, or **~0.6 ms per 4K block across 10 GBSA layers** (~0.3% of
TTFT).  The host was shared with co-tenant Qwen4 services during this run, so
the number should be re-confirmed in a clean window.

Note: the `out.fill_(-1)` and the `.contiguous()` before Union are unchanged.
A follow-up can narrow the fill to `block_topk + ratio - 1` columns and/or keep a
persistent contiguous 515 buffer per layer, but that changes the selection
caller's buffer view and is deliberately out of this patch.

## 4.1 End-to-end A/B methodology and status

A first sequential-restart ABBA (A vendor, B fused, A,B,B,A, 3840-token
prefill, 16 prompts/seed) ran on 2026-12-11 but the host was shared with
co-tenant Qwen4 servers.  TTFT moved by ~15 ms between two starts of the same
arm while the expected effect is ~0.6 ms; that run is **not adopted** as
evidence.  Partial means (A=218.1 ms start 0, B=232.7 ms start 1, B=220.5 ms
start 2) are recorded only to show why restart-level ABBA is unusable here.

The adopted harness is `tools/qwen4_hc/ab_union_interleaved.py`: one server,
one process, one clock, and a per-step runtime flag.  Each seed runs A,B,B,A
with the same prompt set, so the comparison is paired and no model reload or
server restart sits between the arms.  It exits 3 if the fused path never logs
``raw-group path active``.  A clean 2-card window is still needed; the watcher
in `.work/qwen4/union_fuse_ab/` retries when one appears.

## 5. What is still open

- **Clean end-to-end A/B**: the interleaved harness is ready; 2026-12-11 was
  blocked by co-tenant occupancy on every card pair.  The unit/device
  equivalence and component timings are complete.  This is the only gate left
  before flipping the default to on.
- **Native op contract**: passing the raw `groups [rows, block_topk]` directly
  to a future `qsa_union_inputs` variant would remove the copy and let the
  indexer write its output in place.  It requires a CANN tiling/ABI change and
  is not needed for this fusion.
- **Fill/contiguous cleanup** as described above, if a clean A/B shows the
  remaining 16 µs/layer matters.

## 6. Rollback

```bash
# default is off; this is the enable switch:
export TILEINFER_QWEN4_GBSA_UNION_FUSE=1
# or the shared GBSA kill switch:
export TILEINFER_DISABLE_QWEN4_GBSA=1
```

The installer is fail-open: a missing vendor symbol or an unexpected metadata
shape leaves the vendor pack running and records the reason in
`tileinfer.bridge.qwen4_gbsa_union.state()`.
