# 使用 zxs Qwen4 环境评估 HC 优化

> 结论：zxs 环境可用，而且已经有**完整的 HC 优化实现**和实测结果。
> 但它是 **prefill-only 收益**（TTFT −2.3%），decode 没有提升；decode 仍应走 vendor + batching。

## 1. 环境

```text
venv:   /home/userlist/zxs/TileInfer/.work/qwen4/venv
env:    /home/userlist/zxs/TileInfer/run_env_cannimage.sh
CANN:   .work/qwen4/cann_image/usr/local/Ascend/cann-9.3.0.P253
```

启动：

```bash
source /home/userlist/zxs/TileInfer/run_env_cannimage.sh
```

zxs 的 `start_qwen4.sh` 使用同一 P253 镜像，支持 32K、TP2、graph 模式；
`ASCEND_RT_VISIBLE_DEVICES=1,2` 是它默认卡。

## 2. zxs 已经做了什么

代码：

```text
/home/userlist/zxs/TileInfer/tileinfer/providers/capability/hc_mix.py
/home/userlist/zxs/TileInfer/tileinfer/models/qwen4_hc.py
```

两个 Triton kernel 替代 CANN 的 5 个串行 phase：

- `_hc_down_kernel`：grouped Gemma RMSNorm + down 8192→256 + SiLU + injection；
- `_hc_up_kernel`：up 256→8192 + sigmoid + 4 流加权平均；
- 另有一个 stats kernel 用于逐流平方和。

集成开关：

```bash
TILEINFER_QWEN4_HC_MIX=1
TILEINFER_QWEN4_HC_DOWN_TILING=0/1   # H1，T>=2688 时 down BM=96
```

服务启动日志里可以看到：

```text
feature=hc_mix installed=1 reason=mode=auto
```

## 3. 单算子数据（zxs `bench_hc.json`）

device event 时间：

| T | CANN | Triton HC |
|---:|---:|---:|
| 1 | **22.158 µs** | 47.74 µs（0.46x） |
| 8 | **27.451 µs** | 62.011 µs（0.44x） |
| 128 | **47.057 µs** | 759.675 µs（0.06x） |

结论：

- **decode T=1/8 Triton 比 CANN 慢约 2.2x**；
- T=128 prefill 也远慢于 CANN；
- Triton 的收益只来自 H1 down tiling 对 **T≥2688** 的 prefill 大块。

## 4. 服务 ABBA 结果（zxs `C1_ab.log`）

同 session、TP2、graph、4K prefill：

| 版本 | TTFT | TPOT |
|---|---:|---:|
| T0（CANN HC） | 219.07 ms | 9.69 ms |
| T1（Triton HC + H1） | **213.94 ms** | 9.68 ms |

kernel 时间（4K 请求）：

| kernel | T0 | T1 |
|---|---:|---:|
| `_hc_down_dot_kernel` | 185.02 µs | **105.28 µs** |
| `_hc_up_dot_kernel` | 245.21 µs | 244.76 µs |
| `_hc_stats_kernel` | 53.22 µs | 52.98 µs |

结论：

- **TTFT −5.13 ms（−2.3%）**，来自 down tiling；
- **TPOT 基本不变（−0.10%）**；
- H1 只在 `T >= 96*28 = 2688` 生效，decode T 小，不受影响。

## 5. 为什么 decode 没有收益

- decode 的 HC mix 是 T=1，权重流 8.49 MB，但 CANN 已经把 5 个 phase 融在一个 kernel；
- Triton 版本是 2 个 kernel，多了 global dependency 和 launch；
- zxs 的单算子数据：T=1 CANN 22.2 µs，Triton 47.7 µs；
- 所以 decode 继续用 CANN，优化只能是 batching（T=8 时权重摊薄）。

## 6. 对我们的建议

1. **可以基于公开 ops-transformer 源码构建 custom op**：经 2026-12-08 复核，公开 commit `a15db9d2` 与 P253 镜像 `op_kernel` 逐字节一致（仅缺 A2 专用 `arch22`）；此前"不匹配"是本地 A1B4 实验改动导致。pristine 源码见 `vendor/ops-transformer-text-gated-residual/`；Qwen4 走通用路径，A1B4 常量仍不可改；
2. **复用 zxs 的 `hc_mix.py` + H1 tiling**：
   - 把 `tileinfer/providers/capability/hc_mix.py` 和 `tileinfer/models/qwen4_hc.py` 移植到我们的仓库；
   - 用 `TILEINFER_QWEN4_HC_MIX=1` 做 prefill A/B；
   - 预期 4K TTFT −2.3%，decode 不变；
3. **decode 仍走 vendor CANN + batching**：
   - c8–c64 提升吞吐；
   - 不要在 decode 上用 Triton HC；
4. **如果还要更大的 HC 收益**：只能写单 persistent AscendC kernel，但 zxs 的两 kernel Triton 数据说明风险高、收益有限；
5. **Phase 0/1 的原计划调整**：
   - Phase 0 的基线仍有效；
   - Phase 1 不做 CANN combine+mix 融合，改为“接入 zxs Triton HC（prefill-only）”；
   - Phase 2 的 Qwen4 专用 kernel 暂缓，除非目标明确是 prefill 且接受 2.3% 上限。

## 7. 复现

```bash
source /home/userlist/zxs/TileInfer/run_env_cannimage.sh
cd /home/userlist/zxs/TileInfer
.work/qwen4/venv/bin/python .work/qwen4/design/raw/bench_hc.py --iters 50
```

服务 A/B：

```bash
TILEINFER_QWEN4_HC_MIX=1 TILEINFER_QWEN4_HC_DOWN_TILING=1 \
  ./start_qwen4.sh
```

数据：

```text
.work/qwen4/design/raw/bench_hc.json
.work/qwen4/design/raw/C1_ab.log
.work/qwen4/design/raw/C1_ab_service.json
.work/qwen4/design/raw/C1_H1_RESULT_checkpoint.md
```

## 8. 关键修正：zxs 的“融合”不是单 kernel

zxs 的 HC 不是把 5 个 phase 融成一个 kernel，而是 **2 个 Triton kernel**：

```text
_hc_down_kernel: norm + down + silu + inject
_hc_up_kernel:   up + sigmoid + mean
```

为什么是两个而不是一个：

- up 需要完整的 rank-256 向量，存在 grid-wide 依赖；
- triton-ascend 没有 global barrier / atomics；
- 单 kernel 要么每个 program 重复读 4MB down 权重，要么自旋死锁。

所以它把“5 个串行 phase”降到“2 个 kernel”，**不是 1 个**；combine 仍然独立。
decode T=1 单算子 47.7 µs，仍慢于 CANN 22.2 µs。

## 9. 三项特性合并后的真实收益

zxs `CAMPAIGN_final3`（A=全部关闭，B=HC mix+H1+GBSA compress+GBSA store+MoE down）：

| 指标 | A（全关） | B（全开） | Δ |
|---|---:|---:|---:|
| prefill TTFT | 256.75 ms | **213.56 ms** | **−16.82%** |
| decode TPOT | 11.07 ms | **9.68 ms** | **−12.63%** |
| prefill e2e | 334.01 ms | 280.68 ms | −15.97% |
| decode e2e | 2955.96 ms | 2652.19 ms | −10.28% |

注意：**HC 本身只贡献约 −2.3% TTFT**；TPOT 的 −12.6% 主要来自 `moe_down` 等特性，
不是 HC。因此后续不能只盯 HC。

## 10. 后续改进顺序（重新整理）

### P0：移植 zxs 的 Qwen4 特性包

不要把 zxs 的 Triton 实现当成 decode 方案（decode 慢 2.2x）。短期先移植 zxs 已验证的实现（prefill-only），
同时 CANN custom op 路线已解禁（源码可得，见 §6.1），可在通用路径上做 Qwen4 专用 tiling 后再评估。

- `tileinfer/providers/capability/hc_mix.py`
- `tileinfer/models/qwen4_hc.py`
- `tileinfer/bridge/qwen4_hc.py`
- `tileinfer/bridge/qwen4_moe_down.py`
- `tileinfer/bridge/qwen4_gbsa.py`
- `tileinfer/bridge/compat_hooks.py` 对应 hook
- `tileinfer/providers/candidates.py` 对应 candidate

开关：

```bash
TILEINFER_QWEN4_HC_MIX=1
TILEINFER_QWEN4_GBSA_COMPRESS=1
TILEINFER_QWEN4_GBSA_STORE=1
TILEINFER_QWEN4_MOE_DOWN=1
```

保留 fail-closed：`TILEINFER_DISABLE_*` / `MODE=vendor`。

### P1：做三项特性的消融，不要只报合并数

| 组 | HC | H1 | GBSA | MoE down | 目的 |
|---|---|---|---|---|---|
| A | off | off | off | off | 纯 vendor 基线 |
| B1 | on | off | off | off | HC 单独 |
| B2 | on | on | off | off | +H1 |
| B3 | on | on | on | off | +GBSA |
| B4 | on | on | on | on | 全开 |

预期：

- HC 单独：prefill −2.3%，decode 不变；
- H1：4K/8K prefill 再 −2~4%；
- GBSA compress/store：prefill/首 token；
- MoE down：decode TPOT 约 −0.28 ms/step（zxs 微测 2.84%），合并 campaign 里更大；
- 全开：目标 TTFT −16.8%、TPOT −12.6%。

### P2：决定默认与适用范围

- HC mix/H1：只在 **T>=2688** 的大 prefill 有收益，小 T 仍 vendor；
- auto band `T<=16` 或 `T>=1024` 才走 Triton，其他走 vendor；
- MoE down：只在 `S<=8` 有效，`S=16` 打平，S=24/32 负收益；
- GBSA compress/store：需要按 seq_len 验证。

### P3：HC 的进一步空间

- 不要做单 kernel Triton：zxs 已证明 decode 会慢 2.2x；
- 不要做 CANN A1B4/combine 融合：公开源码与 P253 二进制不匹配；
- 如果还要 HC decode 收益，只能写 **Qwen4 专用 persistent AscendC kernel**，工作量大、上限约 10–12% TPOT；
- 当前性价比最高的是 batching（c8–c64）和 MoE down。

### P4：HC 之外的 Qwen4 大头

- MoE down/decode：已证明有效；
- MoE 权重量化 W8A8/W4A8；
- GBSA compress/store；
- lm_head 量化；
- MTP/speculative decoding；
- QSA 短 context skip。

## 11. 一句话

zxs 能“融合”，是因为它只把 HC 的 5 个 phase 降到 2 个 Triton kernel，
并把收益放在 **大 T prefill 的 H1 tiling**；它没有解决 decode 单算子慢的问题。
后续不要继续修 CANN custom op，应该**移植 zxs 的 Qwen4 特性包（HC + GBSA + MoE down）**，
用消融确认每项贡献，再决定默认；HC decode 的更大收益只能靠 batching 或专用 persistent kernel。
