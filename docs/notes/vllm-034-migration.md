# vLLM 0.34 迁移记录（进行中）

目标环境：`/home/userlist/zxs/TileInfer/.work/qwen4/venv`

| 组件 | 版本 |
|---|---|
| vLLM | 0.34.0 |
| vllm-ascend | 0.34.0rc1 |
| transformers | 5.19.0 |
| torch_npu | 2.10.0.post7 |
| CANN | 9.3.0 |

分支：`vllm-034-migration`（从 `xjx1-dev` 的 checkpoint `eae580b` 切出）。

## 已完成

- `pyproject.toml` 的 vLLM pin 改为 `>=0.34,<0.35`。
- MegaGDN patch 同时支持新旧 FLA 路径：
  - 旧：`vllm.model_executor.layers.fla.ops`
  - 新：`vllm.third_party.flash_linear_attention.ops`
  - 同时 patch `vllm_ascend.ops.triton.fla.chunk` 和已导入模块的本地别名
    （`qwen_gdn_linear_attn.fla_chunk_gated_delta_rule`、
    `vllm_ascend.attention.gdn.chunk_gated_delta_rule`）。
- `chunk_gated_delta_rule` wrapper 接受 0.34 新增的
  `chunk_indices/chunk_offsets/core_attn_out/aiter_prefill_metadata` 参数。
- `megagdn_staged` 的计数 wrapper 同步覆盖新旧路径。
- graph hook 增加 vLLM 0.34 的 `CudaGraphManager` fallback，不再直接 skip。
- 测试 fixture 的版本三角从 0.23 改为 0.34。
- 在新 venv 中通过：
  ```text
  tests/test_v3_contracts.py
  tests/test_v3_impl_table.py
  tests/test_autostart.py
  tests/test_megagdn_hook.py
  ```
  共 54 passed。

## 已验证

- vLLM 0.34 baseline 可以启动并加载 Qwen3.6（`--text-only --enforce-eager`）。
- `tileinfer` 的 `vllm.general_plugins` entry point 正常加载。
- `plan build` 能生成 0.34 版本三角的 Qwen3.6 计划。
- `apply_pto_patch()` 在 0.34 下返回 active，package/submodule/qwen alias 都被 patch。
- graph hook 在 0.34 下安装成功（`CudaGraphManager dispatch/capture counters`）。

## 0.34 端到端结果（单卡、text-only、eager、关闭 prefix cache）

在卡 3 上用同一张卡顺序跑 baseline 和 MegaGDN，5 轮 p50：

| T | vLLM 0.34 baseline（新 fused 路径） | 强制旧 Triton，PTO 关闭 | MegaGDN PTO |
|---:|---:|---:|---:|
| 2048 | 105.79 ms | 151.71 ms | 137.24 ms |
| 4096 | 166.62 ms | 222.06 ms | 230.46 ms |
| 8192 | 297.06 ms | 389.29 ms | 421.05 ms |

三组数据把根因拆开了：

1. **新 vendor fused 路径本身快很多**：baseline 105.79/166.62/297.06 ms；
   强制回退到旧 Triton（PTO 关闭）变成 151.71/222.06/389.29 ms，
   仅“换回旧路径”就多花 46/56/92 ms。
2. **PTO 在 0.34 上并不比旧 Triton 快**：PTO 137.24/230.46/421.05 ms，
   2K 略快于旧 Triton，4K/8K 反而更慢（+8/+32 ms）。
3. 因此整体比 baseline 慢 30–42% 的主因是**丢掉了 0.34 的新 fused FLA prefill
   路径**（`DeviceOperator.fla_gdn_prefill` / `npu_chunk_gated_delta_rule`），
   次因才是 PTO 在新版本/新运行时下没有旧版本那种优势。

### 单算子对比（每层一次 GDN prefill，T=2048/4096/8192）

同一批随机输入，直接调用一次 GDN prefill，warmup 3 次后取 10 次中位数
（单位 ms，包含该调用的 host launch，调用后同步）：

| T | vendor fused（1 个 CANN op） | PTO staged（6 个 kernel） | PTO mega（1 个 kernel） |
|---:|---:|---:|---:|
| 2048 | **0.694** | 1.564 | 1.103 |
| 4096 | **1.366** | 2.270 | 2.380 |
| 8192 | **2.669** | 4.061 | 4.584 |

按 30 个 GDN 层折算：

| T | vendor fused | PTO staged | PTO mega |
|---:|---:|---:|---:|
| 2048 | 20.8 ms | 46.9 ms | 33.1 ms |
| 4096 | 41.0 ms | 68.1 ms | 71.4 ms |
| 8192 | 80.1 ms | 121.8 ms | 137.5 ms |

结论：

- vendor fused 比 PTO staged 快 **1.5–2.25x**，比 PTO mega 快 **1.6–1.75x**；
- PTO mega 在 2K 比 staged 快，但 4K/8K 反而更慢（全局 barrier 成本），
  说明 0.34 下 mega 的收益也被新运行时吃掉了；
- 单算子差值（12–57 ms）小于端到端差值（31–124 ms），剩下的是 wrapper 的
  q/k l2norm、dtype 转换、workspace 分配和 Python/host 开销；
- 旧的 Triton vendor 在 0.34 独立进程里缺 `chunk_gated_delta_rule_fwd_h_vllm`
  注册，无法直接单算子测；端到端“强制旧 Triton、PTO 关闭”是 151.7/222.1/389.3 ms，
  已经比 vendor fused 慢 46/56/92 ms。

**根因不是 PTO patch 没生效，而是 0.34 的 vendor 已经换成更快的 fused CANN op；
PTO 仍是 fp16 + 多 kernel/barrier 路径，单算子就慢 1.5–2.25x。**

### 适配新的 fused 入口后的结果

迁移分支现在不再强制回退旧 Triton，而是同时 hook 两个新入口：

- `DeviceOperator.fla_gdn_prefill`（FLA fused op）
- `AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused`（`torch_npu.npu_chunk_gated_delta_rule`）

适配后的 candidate 端到端（同卡、text-only、eager、关闭 prefix cache、5 轮 p50）：

| T | vendor fused | MegaGDN fused adapter |
|---:|---:|---:|
| 2048 | 105.79 ms | 134.80 ms |
| 4096 | 166.62 ms | 228.13 ms |
| 8192 | 297.06 ms | 416.41 ms |

结论：**入口适配成功，但性能仍然更慢**。适配后先做了两个 wrapper 优化：

- 复用 workspace 缓冲：几乎无收益（分配器已经很快）；
- 把 q/k/v/g/beta 显式 `.contiguous()`：有收益，2K 从 143.6 ms 降到 134.8 ms，
  4K/8K 也降约 8–11 ms；说明 vLLM 传入的 q/k/v 存在非连续视图。

即使这样，仍比 vendor fused 慢 30–40%。
原因是单算子层面 PTO 就比 vendor fused 慢 1.5–1.75x，换入口只解决了“能否接管”，
没有解决“接管后更快”。

正确性方面，随机 2K 输入下 PTO 输出相对 vendor fused 的 relRMSE 约 **0.0049**，
final state 需要转置后才能对齐（已修）；首 token 与 baseline 不一致（空格 vs `-`），
说明精度差异比 0.23 时更明显，正式使用前必须跑 lm-eval。

### 如果还要优化 PTO，优先级是什么

按收益从高到低：

1. **先解决 dtype 和中间量**
   - vendor fused 是 bf16；PTO 全链路 fp16，入口/出口各有一次 cast。
   - 把 PTO 的 A/A_inv/S 改成 bf16 或 fp32，至少去掉 cast 和精度损失；
   - 但 bf16 尾数更少，需要重新验证 A≈0.97 的三角求逆范围。

2. **按 T 自适应选择 staged / mega**
   - 实测：2K mega 1.103 ms < staged 1.564 ms；
   - 4K staged 2.270 ms < mega 2.380 ms；
   - 8K staged 4.061 ms < mega 4.584 ms。
   - 可以做 `T<=2048 -> mega`、`T>=4096 -> staged` 的 dispatch，先拿到 2K 的收益，
     避免 4K/8K 被 barrier 拖慢。

3. **KKT 的 GQA 复用**
   - 当前 32 个 value head 各算一次 `K·Kᵀ`，但只有 16 个 key head；
   - 按 key head 算一次再广播到 2 个 value head，KKT 理论上可减半；
   - KKT 单算子约 57 µs/次，减半约省 28 µs/次 ×30 层 ≈ 0.86 ms/2K，
     端到端约 0.8%，收益不大但确定。

4. **减少 barrier / launch**
   - mega 的 7 次全局 barrier 在 4K/8K 已经比 staged 更贵；
   - 可以改成分块局部同步、双缓冲、persistent kernel，或把 chunk_h/chunk_o 融合；
   - 这些能改善 PTO 自身，但很难弥补与 vendor fused 的 1.5x 差距。

5. **不要做的**
   - 继续在旧 Triton 路径上调 KKT/bd16：vendor 已经不 Care 这条路径；
   - 只改输入 dtype 而不改 A/A_inv/S：精度和范围问题仍在。

**最终判断：** 在 0.34 上，PTO 的上限大约是“比旧 Triton 快、比 vendor fused 慢”；
除非把 PTO 也做成单个 bf16 fused op，否则不建议继续投入。GDN 只占 prefill 约 22%，
把精力放到 prefill MoE 和 decode 量化更划算。

MegaGDN 的 PTO 调用计数为 900，说明补丁确实生效；慢的原因不是“没装上”。

**结论：不要把当前 MegaGDN 作为 0.34 的默认或推荐候选。** 如果要在 0.34 上继续做
GDN 优化，必须直接适配新的 fused FLA prefill 入口，而不是强制回退到旧 Triton 路径；
否则一定负收益。

## 未完成 / 阻塞

- 新 venv 没有 `datasets`；lm-eval 需要单独环境或安装兼容版本。
- `docs/status.md`、`docs/hardware-checklist.md` 等仍有 0.23 口径，尚未全部更新。

## 风险

- 上游 `megagdn-pto` pinned commit 仍无 LICENSE；迁移不改变这一点。
- 0.34 的 GDN 调用点可能同时存在 `qwen_gdn_linear_attn` 和
  `vllm_ascend.attention.gdn` 两条路径；当前 patch 覆盖了两者，但需要在真实
  prefill 日志里确认实际走的是哪一条。
