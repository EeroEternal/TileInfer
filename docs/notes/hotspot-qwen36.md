# Qwen3.6-35B-A3B 热点表（950PR，profiler 实测）

> 数据来源：`torch_npu.profiler` 的 `kernel_details.csv`，在引擎内抓真实请求（baseline vendor plan，graph 模式，固定 KV 5GiB）。
> **所有时间是 device 侧 kernel 耗时**，不含 host。单位：**µs = 微秒，ms = 毫秒**（1 ms = 1000 µs）。
> 峰值实测（同一块 950PR）：**HBM 1.21 TB/s，FP16 Cube 371.8 TFLOP/s**，roofline 拐点 ≈ 306 FLOP/byte。

## 0. 一页结论

| 阶段 | 最大热点 | 占比 | 瓶颈类型 | 唯一有效的优化方向 |
|---|---|---:|---|---|
| **prefill 8K** | MoE grouped GEMM | 33% | compute（90 TF/s，24% 峰值） | 提升 grouped GEMM 效率 / 减少路由开销 |
| | dense GEMM（MatMulV3） | 14% | compute（**353 TF/s，95% 峰值**） | **已接近算力上限，只能量化** |
| | GDN 六阶段 | 22% | 效率低（14–37%） | 提高 kernel 效率（PTO 目前只兑现一部分） |
| | 布局转换（Transpose） | 5% | **带宽打满（1210 GB/s，100%）** | 只能**减少搬运量**（融合/改布局） |
| **decode**（每 step 9.70 ms） | dense GEMM（权重流式） | 41% | memory（826 GB/s，68% 峰值） | **只有量化**（W8A8/W4A8） |
| | MoE experts | 24% | memory（851 GB/s，70%） | **只有量化** |

---

## 1. Prefill 算子表

### 1.1 prefill 8192 tokens（一次请求；TTFT ≈ 588 ms，device 合计 553 ms，4 个 2048-chunk × 40 层）

| 算子（profiler 名） | 类别 | 调用次数 | 总耗时 (ms) | 单次 (µs) | 占比 | 实测效率 | 瓶颈 |
|---|---|---:|---:|---:|---:|---|---|
| `aclnnGroupedMatmulV5` | **MoE routed experts** | 320 | **182.6** | 571 | **33.0%** | 90 TF/s (24%), 158 GB/s | compute，未饱和 |
| `aclnnMatmul_MatMulV3` | dense GEMM（qkv/o/in/out/shared/lm_head） | 1084 | **76.2** | 70 | 13.8% | **353 TF/s (95%)** | **compute，接近上限** |
| `aclnnChunkGatedDeltaRuleFwdH` | GDN chunk_h（AscendC） | 120 | 39.2 | 327 | 7.1% | 53 TF/s (14%), 158 GB/s | 低效 |
| `recompute_w_u_fwd_kernel` | GDN wy_fast（Triton） | 120 | 30.2 | 252 | 5.5% | 68 TF/s (18%), 202 GB/s | 低效 |
| `Transpose`（InplaceCopy） | 布局转换 | 1680 | 26.3 | 15.7 | 4.8% | **1210 GB/s (100%)** | **带宽打满** |
| `FusedInferAttentionScore` | full attention | 40 | 24.1 | 603 | 4.4% | 228 TF/s (61%) | compute |
| `solve_tril_16x16` + `merge_16x16` | GDN solve_tril（Triton，2 kernel） | 240 | 29.6 | 123 | 5.4% | **5 GB/s (0.4%)** | **极低效** |
| `aclnnChunkFwdO` | GDN chunk_o（AscendC） | 120 | 18.6 | 155 | 3.4% | 328 GB/s (27%) | 低效 |
| `fused_gdn_gating_kernel` | GDN 门控 | 120 | 16.0 | 133 | 2.9% | — | — |
| `MoeInitRoutingV3` | MoE 路由 | 160 | 14.6 | 91 | 2.6% | — | — |
| `TensorMove`/`Slice`/`ZerosLike` | 布局/清零 | 1684 | 27.2 | — | 4.9% | — | 搬运 |
| 其余（norm/SwiGLU/elementwise…） | — | — | ~68 | — | ~12% | — | — |

**GDN prefill 六阶段合计 ≈ 123 ms，占 prefill 22%**；MoE + dense GEMM 合计 47%。

### 1.2 prefill 1024 tokens（TTFT ≈ 103 ms，device 合计 103 ms）

| 算子 | 调用次数 | 总耗时 (ms) | 单次 (µs) | 占比 |
|---|---:|---:|---:|---:|
| MoE grouped GEMM | 160 | 45.4 | 284 | 44.0% |
| dense GEMM（MatMulV3） | 542 | 14.7 | 27 | 14.3% |
| GDN chunk_h | 30 | 5.5 | 184 | 5.4% |
| GDN 门控 | 60 | 4.2 | 70 | 4.1% |
| GDN wy_fast | 30 | 3.9 | 129 | 3.8% |
| Transpose | 420 | 3.8 | 8.9 | 3.6% |
| GDN solve_tril | 30 | 3.0 | 98 | 2.9% |
| MoE 路由 | 80 | 2.7 | 34 | 2.7% |
| GDN chunk_o | 30 | 2.4 | 81 | 2.4% |
| 其余 | — | ~17.5 | — | ~17% |

短 prefill 里 MoE 占比更高（44%），GDN 合计约 15%。

---

## 2. Decode 算子表（B=1，每 step；TPOT ≈ 9.70 ms，64 步实测）

| 算子 | 类别 | 次/step | ms/step | 单次 (µs) | 占比 | 实测效率 | 瓶颈 |
|---|---|---:|---:|---:|---:|---|---|
| `aclnnMatmul_MatMulV3` | dense GEMM（权重流式） | 271 | **3.97** | 14.7 | **40.9%** | **826 GB/s (68%)** | **memory** |
| `aclnnGroupedMatmulV5` | MoE experts（8/层） | 80 | **2.37** | 29.6 | **24.4%** | **851 GB/s (70%)** | **memory** |
| `MoeInitRoutingV3` | MoE 路由 | 40 | 0.43 | 10.6 | 4.4% | — | — |
| `fused_gdn_gating_kernel` | GDN 门控 | 30 | 0.25 | 8.4 | 2.6% | — | — |
| `AddRmsNorm` | norm | 80 | 0.22 | 2.8 | 2.3% | — | — |
| `RecurrentGatedDeltaRule` | GDN 状态更新 | 29.5 | 0.22 | 7.4 | 2.3% | 288 GB/s (24%) | memory |
| `SwiGlu` | MoE 激活 | 80 | 0.20 | 2.5 | 2.0% | — | — |
| `Adds`/`Add`/`Mul`/`Sigmoid`/`ReduceSum`… | elementwise | ~350 | ~0.75 | ~2 | ~8% | — | — |
| `FusedInferAttentionScore` | full attention | 10 | 0.12 | 11.8 | 1.2% | — | — |
| `CausalConv1d` | GDN conv | 30 | 0.14 | 4.5 | 1.4% | — | — |
| 其余（transpose/norm/gate…） | — | — | ~1.3 | — | ~13% | — | — |

decode 是**纯权重流式**：dense + MoE 合计 6.3 ms（65%），带宽利用率 68–70%，算术强度 ≈ 1。
**结论：decode 只能靠减少权重字节（量化），kernel 优化没有空间。**

---

## 3. Roofline（实测效率 vs 峰值）

| 模块 | 阶段 | FLOPs | 字节 | 算术强度 (FLOP/B) | 实测 TFLOP/s | 实测 GB/s | 判定 |
|---|---|---:|---:|---:|---:|---:|---|
| MoE experts | prefill 8K | 16.5 TF | 28.9 GB | 572 | 90 (24%) | 158 (13%) | compute，**未饱和** |
| dense GEMM | prefill 8K | 26.9 TF | ~权重 | ~27000 | **353 (95%)** | — | **compute，接近上限** |
| GDN chunk_h | prefill 8K | 2.1 TF | 6.2 GB | 334 | 53 (14%) | 158 (13%) | compute，**低效** |
| GDN wy_fast | prefill 8K | 2.1 TF | 6.1 GB | 338 | 68 (18%) | 202 (17%) | compute，**低效** |
| GDN solve_tril | prefill 8K | 0.004 TF | 0.1 GB | 21 | 0.1 (0%) | **5 (0.4%)** | memory，**极低效** |
| GDN chunk_o | prefill 8K | 2.6 TF | 6.1 GB | 422 | 138 (37%) | 328 (27%) | compute，低效 |
| full attention | prefill 8K | 5.5 TF | 1.4 GB | 4045 | 228 (61%) | 56 (5%) | compute |
| Transpose/布局 | prefill 8K | 0 | 31.8 GB | 0 | — | **1210 (100%)** | **带宽打满** |
| MoE experts | decode/step | ~0.1 GF | 2.0 GB | ~1 | 0.9 | **851 (70%)** | memory |
| dense GEMM | decode/step | ~3 GF | 3.3 GB | ~1 | 0.8 | **826 (68%)** | memory |

---

## 4. 优化方向（按热点 + 算力/带宽判定）

### 4.1 有空间（prefill）

| 方向 | 依据 | 预期 |
|---|---|---|
| **MoE grouped GEMM 效率** | 33% 占比，只到 24% 算力 | 每提升 10 个百分点 ≈ 省 18 ms（3% TTFT） |
| **GDN kernel 效率（PTO）** | 22% 占比，各阶段只用 14–37%；PTO 已把 wy/chunk_h 提到 2–4x | 端到端已验证 4K/8K −3.9%/−5.0%；KKT 仍是 3x 损失 |
| **solve_tril** | 5.4% 占比，带宽仅 0.4% | PTO 已提速 6x；上限约 1% e2e |
| **减少布局转换** | Transpose 已打满带宽，只能减少搬运量 | 融合算子/改 layout，每省 10 ms ≈ 1.7% |

### 4.2 没有空间（除非量化）

| 方向 | 依据 |
|---|---|
| **prefill dense GEMM** | 353 TF/s，**95% 峰值** |
| **decode 全部** | 权重流式，68–70% 带宽，AI≈1；**只能 W8A8/W4A8 量化** |

### 4.3 理论上限

- prefill 8K：device 553 ms，若 MoE 提到 50% 算力 + GDN 提到 2x + 布局减半 → 约 **400 ms（−28%）**；再往下只能量化。
- decode：9.70 ms/step，W8A8 理论约 **5.5 ms**（−43%），W4A8 约 **3.5 ms**。

---

## 5. 复现

```bash
# profiler hook：tools/megagdn/verify/profiling/sitecustomize.py
# prefill：发一次 ≥128 token 请求后 STOP（用下一个 prefill 触发落盘）
# decode ：短 prompt + max_tokens=64，profiler 覆盖整个生成
# 聚合脚本：按 Name 汇总 Duration(us)，用 Input Shapes 区分 M=1(decode)/M=T(prefill)
```
- 数据：`.work/deepseek/megagdn-pto/extra-info/prof_vendor_{1k,8k}/`、`prof_decode/`
- 单位：CSV 的 `Duration(us)` 是微秒。
