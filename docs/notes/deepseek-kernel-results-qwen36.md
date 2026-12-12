# DeepGEMM × Qwen3.6：单算子结果与集成状态（950PR）

> 只保留**可信的单算子直接测速**（直接调 `.so`）和**有效的端到端重测**。
> 口径：decode TPOT = **9.32 ms**（B=1, S=1024, graph 模式），下文"占 decode"指该模块合计实测 / 9.32 ms。

## 0. M 与阶段的关系

单算子里的 **M = GEMM 的 token 数（矩阵行数）**，直接对应执行阶段：

| M | 阶段 | 原因 |
|---|---|---|
| **1 / 16** | **decode** | decode 每次生成 1 个 token，M = batch size |
| **512 / 1024 / 4096** | **prefill** | prefill 一次处理整个 prompt，M = 序列长度 |

## 1. 涉及的算子及其作用

| 算子 | 来源 | 作用 |
|---|---|---|
| `bf16_gemm_nt` | DeepGEMM-Ascend | bf16 稠密 GEMM：`out[M,N] = x[M,K] @ w[N,K]^T`，decode 小 M 时比 ACLNN 快 |
| `F.linear` / ACLNN matmul | vllm-ascend（vendor） | 厂商稠密 GEMM，当前所有线性层的默认实现 |
| `m_grouped_bf16_gemm_nt_contiguous` | DeepGEMM-Ascend | 分组 GEMM，按专家分组计算（psum 布局，需 scatter） |
| `npu_grouped_matmul` | vllm-ascend（vendor） | 厂商分组 GEMM，MoE 路由专家的默认实现 |

## 2. DeepGEMM dense GEMM —— decode 阶段

每个线性层的作用：

| 层（真实名） | 作用 | 次数 | 形状 N×K |
|---|---|---:|---|
| `self_attn.o_proj` | 把 full-attention 输出投回 hidden | 10 | 2048×4096 |
| `linear_attn.out_proj` | 把 GDN 输出投回 hidden | 30 | 2048×4096 |
| `mlp.shared_expert.gate_up_proj` | shared expert 的 gate/up 投影 | 40 | 1024×2048 |
| `mlp.shared_expert.down_proj` | shared expert 的 down 投影 | 40 | 2048×512 |
| `linear_attn.in_proj_ba` | GDN 的 b/a 门控投影 | 30 | 64×2048 |
| `linear_attn.in_proj_qkvz` | GDN 的 q/k/v/z 输入投影 | 30 | 12288×2048 |
| `self_attn.qkv_proj` | full attention 的 QKV 投影 | 10 | 9216×2048 |
| `lm_head` | 输出到词表 | 1 | 248320×2048 |

### 2.1 单算子时间（M=1，decode B=1）

| 层 | 算子对比 | DeepGEMM ms | ACLNN ms | 每层省 | 合计省（×次数） | 占 decode |
|---|---|---:|---:|---:|---:|---:|
| `o_proj` | `bf16_gemm_nt` vs ACLNN | 0.0142 | 0.0181 | 0.0039 | 0.039 ms (×10) | 0.42% |
| `out_proj` | `bf16_gemm_nt` vs ACLNN | 0.0142 | 0.0181 | 0.0039 | 0.117 ms (×30) | 1.25% |
| `shared_expert.gate_up` | `bf16_gemm_nt` vs ACLNN | 0.0051 | 0.0057 | 0.0006 | 0.024 ms (×40) | 0.26% |
| `shared_expert.down` | `bf16_gemm_nt` vs ACLNN | 0.0034 | 0.0042 | 0.0008 | 0.032 ms (×40) | 0.34% |
| `in_proj_ba` | N=64 不满足 N%128，**不可用** | 0.0030 | 0.0032 | — | — | — |
| `in_proj_qkvz` | 无收益，不替换 | 0.0390 | 0.0394 | — | — | — |
| `qkv_proj` | 基本持平，不替换 | 0.0315 | 0.0322 | — | — | — |
| `lm_head` | 略慢，不替换 | 0.7484 | 0.7433 | — | — | — |
| **可替换层合计** | | **0.908 ms** | **1.120 ms** | | **0.212 ms** | **2.27%** |

（合计 = 每层 × 次数；"占 decode" = 合计实测 / 9.32 ms。）

### 2.2 单算子时间（M=16，decode B=16）

| 层 | DeepGEMM ms | ACLNN ms | 合计省（×次数） |
|---|---:|---:|---:|
| `o_proj` (×10) | 0.0156 | 0.0185 | 0.029 ms |
| `out_proj` (×30) | 0.0156 | 0.0187 | 0.093 ms |
| `shared_expert.gate_up` (×40) | 0.0057 | 0.0058 | 0.004 ms |
| `shared_expert.down` (×40) | 0.0036 | 0.0043 | 0.028 ms |
| **可替换层合计** | | | **0.154 ms** |

**结论：DeepGEMM dense 是 decode 阶段对 `o_proj`、`out_proj`、`shared_expert` 的优化，理论可省约 0.21 ms（占 TPOT 2.27%）。`in_proj_ba` 因对齐不可用；`in_proj_qkvz`/`qkv_proj`/`lm_head` 无收益。**

## 3. DeepGEMM grouped GEMM —— 不可集成

目标层：`mlp.experts`（256 个路由专家，top-8）。算子：`m_grouped_bf16_gemm_nt_contiguous`（DeepGEMM）vs `npu_grouped_matmul`（vendor）。

| 场景 | 阶段 | vendor ms | DG kernel ms | DG+scatter ms | 结论 |
|---|---|---:|---:|---:|---|
| decode_b1（8 tokens） | decode | 0.0907 | 0.0746 | 0.0924 | 仅 B=1 有收益，加 scatter 后无收益 |
| decode_b16 | decode | 0.6300 | 0.8595 | 0.9965 | 负收益 |
| prefill_1024 / 4096 | prefill | 1.303 / 1.722 | 1.813 / 1.911 | 2.076 / 2.345 | 负收益 |
| prefill_no_pad_65536 | prefill | 2.2110 | 2.0673 | 2.7449 | 仅无 padding 有收益，加 scatter 后负收益 |

**结论：grouped GEMM 在 Qwen3.6 上不可集成（psum 布局需要 scatter，抵消收益）。**

## 4. 集成状态（hook 已确认在 decode 图中被调用）

**关键修正：用 custom op 保留运行时分支。** Python `apply` 里的 `if x.shape[0] <= 16` 会在 torch.compile 追踪时按 prefill 形状（M=2048）特化，decode 重放走不到 DeepGEMM。现在把运行时判断包进 opaque custom op `tileinfer::gemm_or_vendor`，Dynamo 不内联它，所以 **DeepGEMM 被烤进 decode 图**。

**证据**：EngineCore 日志 `[PATCH] deepgemm_dense CALLED count=1` / `count=1000` 出现在 `Capturing CUDA graphs (decode, FULL)` 内。

**注意**：decode 图重放不会重新执行 op 的 Python，运行时计数不再增长；验证必须看 **capture 阶段日志**。

其他修正：
- **路由缓存**：`id(layer)` → 是否目标层，避免 per-call 字符串匹配。
- **ND 副本**：`layer.weight_nd` 在 NZ 转换前保存；DeepGEMM 用 ND，vendor 大 M 仍用 NZ。
- **固定 KV**：`--kv-cache-memory 5368709120`（5.0GiB），baseline 与 candidate 相同。
- **双卡交错**：baseline 与 candidate 各占一张卡，`c4_bench` 逐轮交错采样；再交换两张卡复跑一轮，抵消单卡差异。

## 5. 有效重测（固定 KV 5.0GiB、graph 模式、双卡交错 A/B）

| 场景 | baseline | DeepGEMM | 变化 | baseline tok/s | DeepGEMM tok/s |
|---|---:|---:|---:|---:|---:|
| decode:1:1024 (TPOT) | 9.302 ms | **9.097 ms** | **-2.2%** | 103.7 | 106.4 |
| decode:16:1024 (TPOT) | 13.978 ms | **13.802 ms** | **-1.3%** | 1061.2 | 1080.8 |
| conc:16 (TPOT) | 14.530 ms | **14.239 ms** | **-2.0%** | 1016.4 | 1044.2 |

- **噪声带**：baseline 自身双采样 decode:1 TPOT 9.733 vs 9.871（约 1.4%），所以 -2.2% 刚超出噪声。
- **输出一致性全部通过**（短/中/长 prompt）。
- **与理论吻合**：decode 实测 -2.2% 对应理论 2.27%。

**prefill 不记录收益（复核结论）**：custom op 只在 `M <= 16` 走 DeepGEMM，prefill 的 `M` 为 1024/4096/8192，必然回退 vendor。实测 1K/4K/8K prefill 在两次换卡交错 A/B 中差异约 ±1–2%，且方向随卡互换反号（baseline card0 vs candidate card2 时 candidate 慢 1–1.5%，互换后 candidate 快 1.7–2.4%），属于跨卡/窗口噪声；同时 `/tmp/deepgemm_dense_calls.txt` 在 prefill 前后保持不变（1920 → 1920），证明 prefill 未调用 DeepGEMM。此前“prefill -4~5%”是两次独立启动的跨窗口比较，已删除。

**结论：DeepGEMM dense 的端到端收益真实但很小，仅在 decode（约 2%），与"能碰的层合计只有 ~1.1 ms"一致。可作 candidate，不作主线。**

## 6. 复现

```bash
# 单算子（GEMM）
python tools/deepseek/bench_gemm_qwen36.py --json-out /tmp/gemm_dense_qwen_cold2.json
python tools/deepseek/bench_moe_fusedmoe.py --json-out /tmp/moe_fused_qwen.json
# 端到端（双卡交错 A/B，固定 KV；baseline 与 candidate 各占一张卡）
# 终端 A: ASCEND_RT_VISIBLE_DEVICES=0 python tools/perf/serve_qwen36.py \
#           --patch none --kv-cache-memory 5368709120 --port 8360
# 终端 B: ASCEND_RT_VISIBLE_DEVICES=1 python tools/perf/serve_qwen36.py \
#           --patch deepgemm_bringup --kv-cache-memory 5368709120 --port 8362
python tools/perf/c4_bench.py --port-a 8360 --port-b 8362 --rounds 5 \
    --scenarios decode:1:1024 decode:16:1024 prefill:1024 prefill:4096 prefill:8192 conc:16
# prefill 只用于确认不退化；DeepGEMM 不在 prefill 路径上（M>16 回退 vendor）。
# 可交换两张卡再跑一轮：prefill 差值随卡反号即为噪声。
# 调用断言：prefill 前后 cat /tmp/deepgemm_dense_calls.txt 应保持不变。
```
