# Provenance: `text_gated_residual` (CANN ops-transformer)

Pristine upstream source for the HC (HyperConnection) `text_gated_residual` op, vendored so the
build no longer depends on a throwaway `/tmp` checkout and so the "source vs binary mismatch"
confusion cannot recur.

## Source

| | |
|---|---|
| Upstream | `https://gitcode.com/cann/ops-transformer` |
| Commit | `a15db9d25d7dc6149e03a9ed428740a5aef5e0c1` (2026-12-08) |
| Path | `mhc/text_gated_residual/` |
| Extraction | `git archive HEAD mhc/text_gated_residual` (working-tree edits excluded) |
| License | CANN Open Software License Agreement v2.0, see `LICENSE` |

## What this copy is (and is not)

- It is the **pristine** `op_host/` + `op_kernel/` source, extracted from git `HEAD`, **without**
  the local A1B4-generalization experiment.
- The experiment had edited 5 files (they show as `M` in the upstream checkout):
  `op_kernel/text_gated_residual.cpp`,
  `op_kernel/arch35/small_model_a1b4/{a1b4_hc_small_fused_kernel,a1b4_c0_n4k,a1b4_block_epilogue_hc_v0_vf}.hpp`,
  `op_host/text_gated_residual_tiling.cpp`. Those edits changed the A1B4 eligibility constants
  from the legacy `10240/320/2560` to Qwen4's `8192/256/2048` and produced wrong numbers.
- This copy keeps the **upstream** constants; do not reintroduce those edits.

## Verified correspondence to CANN 9.3.0.P253

The local CANN image ships the same kernel source:

```
.../cann-9.3.0.P253/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/text_gated_residual/op_kernel
```

`diff -rq` between that directory and this copy's `op_kernel/` is identical except that the image
does not ship `arch22/` (A2-only code). Therefore the public source **is** the P253 source; the
earlier "mismatch" was self-inflicted by the A1B4 edits above.

## Key structural fact

The A1B4 small-model fast path is gated in `op_kernel/text_gated_residual.cpp` to
`D==10240u && R==320u && H==2560u`. Qwen4 is `D=8192, R=256, C=4, H=2048`, so in production it
runs the **general path**, not A1B4. Optimize the general path (or add a Qwen4-specific tiling
key); do not generalize A1B4 constants.

## Building a custom op from this source

The op is meant to be built with the full upstream repo (cmake/common/build.sh). To rebuild
locally, check out upstream at the pinned commit, replace `mhc/text_gated_residual/` with this
pristine copy (it should already match), then:

```bash
bash build.sh --pkg --soc=ascend950 --ops=text_gated_residual -j8
# extract and point the runtime at the custom vendor package
./build_out/cann-ops-transformer-custom_linux-x86_64.run --extract=/path/to/tgr_custom --noexec
export ASCEND_CUSTOM_OPP_PATH=/path/to/tgr_custom/packages/vendors/custom_transformer:$ASCEND_CUSTOM_OPP_PATH
```

Confirm the custom op is actually loaded (e.g. a one-line `[qwen4_hc]` print in the host tiling)
before timing it. The build needs `bisheng` + Catlass, which are part of the CANN toolkit.

## Scope / license note

This directory is **not** part of the `tileinfer` wheel and must not be imported by the production
package. It is a build-time source pin for research. Redistribution is governed by the CANN Open
Software License Agreement v2.0 in `LICENSE`.
