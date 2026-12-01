# Kernel prewarm cache (M2)

Borrowed from DeepJIT's compile-cache practice, reduced to what TileInfer can enforce without
owning the TileLang cache format:

- **ordered cache roots** (`--cache-roots`, `TILELANG_CACHE_DIR`, `TILEINFER_CACHE_ROOTS`):
  each root is probed with a bounded I/O timeout; a root is disabled after three failed probes
  and the next one is selected. A hung network filesystem therefore degrades to a fallback,
  not a blocked boot.
- **content keys**: every prewarmed variant is keyed by its spec (kind, batch, heads, dim,
  page size, pool pages, dtype) plus a source generation (hash of the kernel sources and
  `_version.py`). A kernel source edit cannot silently reuse an old object.
- **markers + manifest**: after a successful compile the script writes a marker under
  `<root>/.tileinfer/markers/` and a manifest at
  `<root>/.tileinfer-prebuilt.manifest.json` (override with `--manifest`).
- **verify-only**: `scripts/prewarm-tileinfer-kernels.py --verify-only ...` checks every
  expected marker and exits non-zero on a miss, so the deploy step can gate on cache
  completeness without compiling.
- **doctor**: `tileinfer doctor` checks `TILEINFER_KERNEL_MANIFEST` (or the manifest in
  `TILELANG_CACHE_DIR`): root health plus marker completeness. No manifest → `SKIP`, not a
  false pass.

## Usage

```bash
# build and record
TILELANG_CACHE_DIR=/data/tl_cache \
  python scripts/prewarm-tileinfer-kernels.py --kv-heads 2 --group 8 --dim 256 \
    --block-size 2048 --num-engine-pages 2288 --max-num-reqs 32 \
    --max-num-batched-tokens 8192 --max-model-len 32768 --prefill

# gate a deployment without compiling
TILELANG_CACHE_DIR=/data/tl_cache \
  python scripts/prewarm-tileinfer-kernels.py --verify-only \
    --kv-heads 2 --group 8 --dim 256 --block-size 2048 \
    --num-engine-pages 2288 --max-num-reqs 32 \
    --max-num-batched-tokens 8192 --max-model-len 32768 --prefill

# server/doctor
TILEINFER_KERNEL_MANIFEST=/data/tl_cache/.tileinfer-prebuilt.manifest.json \
  tileinfer doctor
```

The manifest is a receipt, not a replacement for TileLang's own cache: it proves *this spec*
was compiled into *this root* under *this source generation*. Clearing the root removes both.

## Device validation (2026-12-01)

Ran the real compile path on one 950PR, decode bucket 1 (`kv_heads=2 group=8 dim=256
block=2048`, pool 2288 pages), NOT plan-only:

- TileLang compiled in 98 s; marker + manifest written under the cache root;
- `--verify-only` returned 0 with the same generation;
- deleting the marker made `--verify-only` return 1 (`1/1 variants missing`);
- `tileinfer doctor`'s `kernel_cache` check reported PASS after restore, FAIL while missing.

Known limitation: the marker proves "prewarm ran for this spec under this generation", not
that the TileLang artifact files still exist. Clearing TileLang's version directory while
keeping `.tileinfer/markers` would still verify. Recording the artifact file set (or at least
a per-variant artifact count) is the next hardening step before this is treated as a strict
cache-integrity gate.
