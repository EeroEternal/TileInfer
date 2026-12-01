# Qwen3.6-35B-A3B per-op profile (2026-12-01)

Purpose: before choosing a fusion target, measure where a step actually spends time on one
Ascend950PR. This is the Step-1 account; it is not an end-to-end A/B.

## Environment

- `.venv_qwen`: torch 2.10 + torch_npu 2.10 + vLLM 0.23.0 + **vllm-ascend 0.23.0-950**
  (the 950 wheel is required: the generic 0.23 wheel looks for `aclnnCausalConv1d`, which
  CANN 9.3 only exposes as `aclnnCausalConv1dFn` in the base `libopapi.so`).
- CANN 9.3.0; custom ops from
  `vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so`.
  Run with `ASCEND_CUSTOM_OPP_PATH=<vendor>`, that `op_api/lib` on `LD_LIBRARY_PATH`, and
  `LD_PRELOAD=libcust_opapi.so` (plus the GCC-13 libstdc++ for that preload).
- Model `/home/models/Qwen3.6-35B-A3B`; single NPU 0; `max-model-len 4096`,
  `max-num-seqs 16`; offline `LLM` + `ProfilerConfig(profiler="torch")`.

## Decode account (`prompt=16`, `max_tokens=128`, 4 profiled decode steps)

`op_statistic.csv`, sorted by total device time:

| share | op / core | note |
|---:|---|---|
| 28.1% | `GroupedMatmul` / AI_CORE | MoE expert GEMMs |
| 22.0% | `MatMulV3` / AI_CORE | dense projections (QKV/O/GDN/gate) |
| 6.1% | `recompute_w_u_fwd_kernel` | GDN chunk path |
| 5.5% | `MatMulV3` / MIX_AIC | fused/cube-vector mix |
| 4.3% | `solve_tril_16x16_kernel` | GDN chunk path |
| 4.1% | `Transpose` | layout churn |
| 3.1% | `ChunkGatedDeltaRuleFwdH` | GDN |
| 3.0% | `fused_gdn_gating_kernel` | GDN |
| 2.9% | `MoeInitRoutingV3` | MoE routing |
| 1.9% | `Add` | elementwise |
| 1.7% | `AddRmsNorm` | norms |
| 1.5% | `SwiGlu` | MoE activation |
| 1.1% | `RecurrentGatedDeltaRule` | GDN decode |
| 1.1% | `CausalConv1d` | GDN conv |
| 1.1% | `Slice` | layout |
| 0.9% | `MoeFinalizeRoutingV2` | MoE combine |
| 0.8% | `MoeGatingTopK` | MoE routing |
| **0.8%** | **`FusedInferAttentionScore`** | 10 full-attention layers |
| 0.4% | `split_qkv_rmsnorm_mrope_kernel` | already fused by vendor |

Grouped by family (approximate, decode):

| family | share |
|---|---:|
| MoE (GEMM + routing + finalize + SwiGLU) | **~33%** |
| GDN (all chunk/recurrent/gating/conv kernels) | **~21%** |
| dense GEMM (`MatMulV3`) | **~27%** |
| full attention | **~1%** |
| norms / transpose / elementwise | remainder |

## Prefill account (`prompt=2048`, `max_tokens=64`)

The same ordering holds: `GroupedMatmul` 30.4%, `MatMulV3` 16.5%, GDN kernels ~21%,
`FusedInferAttentionScore` 1.4%. Prefill does not change the target choice.

## Decision

- **Do not start with the head_dim=256 + mrope attention fusion.** Full attention is ~1% of
  decode; even a perfect fused kernel cannot move the end-to-end number. The vendor already
  emits `split_qkv_rmsnorm_mrope_kernel` (0.4%).
- **MoE is the largest bucket (~33%)**, but DeepGEMM's m-grouped layout is not the answer for
  decode: at 256 experts the 256-row psum alignment pads a handful of tokens per expert by
  hundreds of times (the same effect measured on Nemotron). Its gated MegaMoE/low-latency
  path matches Qwen's SwiGLU and is the candidate to evaluate, not m-grouped.
- **GDN (~21%) is the cleanest Qwen-specific target**: seven small kernels
  (`recompute_w_u`, `solve_tril`, `ChunkGatedDeltaRule`, `gating`, `recurrent`, `conv`,
  `ChunkFwdO`) on 30 of 40 layers. Fusing/reducing launches here follows the FlashMLA
  “fuse at the dataflow boundary” idea without touching the vendor scheduler.
- Attention/vocab/sampler ideas from DeepSeek are not where Qwen spends time.

## Reproduce

```bash
source /home/dlb/Ascend/install/cann-9.3.0/set_env.sh
V=$PWD/.venv_qwen/lib/python3.12/site-packages/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export ASCEND_RT_VISIBLE_DEVICES=0
export ASCEND_CUSTOM_OPP_PATH=$V:$ASCEND_CUSTOM_OPP_PATH
export LD_LIBRARY_PATH=<gcc13>/lib:$V/op_api/lib:$LD_LIBRARY_PATH
export LD_PRELOAD=$V/op_api/lib/libcust_opapi.so
python scripts/profile_qwen36.py --model /home/models/Qwen3.6-35B-A3B \
  --prompt-tokens 16 --output-tokens 128 --active 5 --profile-dir /tmp/qwen36-prof-dec
```

The script now reads `ASCEND_PROFILER_OUTPUT/op_statistic.csv` and prints the top ops.
