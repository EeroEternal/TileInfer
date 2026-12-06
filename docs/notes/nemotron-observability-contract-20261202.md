# 通用性能指标契约（2026-12-02）

> 完整版（含 decode step、launch/gap、HBM 分类、通信、scan 实测）见
> [`nemotron-inference-metrics-20261202.md`](nemotron-inference-metrics-20261202.md)。

目标：不再每次分析都临时加 profiler。凡是“优化前必须知道”的指标，统一走同一条采集链路。

## 1. 必测指标

| 指标 | 级别 | 为什么必须 | 当前实现 |
|---|---|---|---|
| 阶段耗时 | phase | 先定位慢的阶段 | `tileinfer.observ.phase` |
| 单算子耗时 | op | 定位 kernel | `op_summary` / `phase` |
| HBM read/write bytes | op | 判断权重/激活流量 | `tileinfer.observ.npu_metrics` |
| HBM read/write BW | op | 判断是否接近带宽上限 | 同上 |
| L2 hit rate | op | 区分 HBM 与 L2 命中 | `l2_cache.csv` |
| MTE2/MTE3/vector/cube | op | 判断哪条 pipe 受限 | `PipeUtilization`（独立一次采集） |
| launch 次数 / host-device gap | phase | 判断是否 launch/同步受限 | phase calls + host time |
| 路由分布 | MoE | active experts / group size | `tileinfer.observ.moestats` |
| FLOPs / bytes / AI / roofline | 派生 | 判断 compute/memory bound | 由 shape + 上表计算 |

## 2. 已补齐的采集器

`tileinfer/observ/npu_metrics.py`：

```python
from tileinfer.observ.npu_metrics import profile_ops

result = profile_ops(fn, "/tmp/profile", warmup=1, active=2)
# result["ops"]: duration_us, read_bytes, write_bytes,
#               read_bw_gbs, write_bw_gbs, l2_hit_rate, pipe
```

- level 1，`AiCMetrics.Memory`；
- 解析 `op_summary.csv` 的 `aic_main_mem_read_bw` / `aiv_main_mem_read_bw`；
- 对 chip-v6 的 16x 系数做显式缩放（`main_mem_scale`，可覆盖）；
- 通过 `l2_cache.csv` 合并 L2 hit；
- pipe 利用率用 `metric="PipeUtilization"` 单独跑一次，按 op name 合并。

### 校准

2K-token、active=59 的合成 MoE，2 次调用：

```text
GroupedMatmulV5: 2.417 GB / 2 = 1.21 GB/call
理论 w1+w2: 59 * 19.96 MB = 1.18 GB/call
```

所以 16x 缩放和“按 call 读权重”的口径是对的。

16K-token、同样的权重：

```text
GroupedMatmulV5: 18.67 GB / 2 = 9.33 GB/call
```

这不是“权重变大”，而是大 M 下 cube 的 M tile 会多次重读权重 tile。  
因此**增大 batch 的收益主要来自把 HBM 带宽和 cube 利用率拉高，而不是简单把权重字节按 token 摊薄**。

## 3. 本轮实测：MoE 瓶颈

2K-token 合成 call：

| 算子 | 时间 | 主存读 | 读 BW | 说明 |
|---|---:|---:|---:|---|
| `GroupedMatmulV5` | 2378 us / 2 calls | 2.417 GB | 1016 GB/s | **83% of 1.22 TB/s copy 校准值** |
| `Mul`（combine 一部分） | 640 us | 0.114 GB | 178 GB/s | 不是 HBM 瓶颈 |
| `IndexSelect`（gather） | 307 us | 0.075 GB | 244 GB/s | 不是 HBM 瓶颈 |

同一 2K call 的 pipe：`aic_mte2_ratio` **0.98–0.99**，`aic_mac_ratio` **0.59–0.62**，
`aic_mte3_ratio` **0**。这不是“cube 算力不够”，而是 **MTE2 load/HBM read 几乎占满**；
cube MAC 只有约 60%。

结论：

```text
MoE 的主瓶颈是 GroupedMatmul 的 HBM 读，不是 combine/gather。
```

16K-token 同权重：

| 算子 | 时间 | 主存读 | 读 BW |
|---|---:|---:|---:|
| `GroupedMatmulV5` | 13140 us / 2 calls | 18.67 GB | 1421 GB/s |

读 BW 超过 1.22 TB/s 的 copy 校准值，说明：

- 1.22 TB/s 是 copy 口径，不是 read-only 上限；
- 或者大 M 下计数器/缩放口径需要单独校准；
- 但**相对结论成立**：GMM 在大 batch 下明显更接近带宽/算力上限；
- 2K 的 `aic_mte2_ratio≈0.99` 已经足够说明是 load/HBM 读瓶颈，
  16K 的收益是把这个瓶颈的带宽利用率拉高，而不是把权重字节按 token 简单摊薄。

## 4. 优化决策

既然瓶颈是 GMM 的权重读/带宽利用率：

1. **增大每 call token 数**：2048 → 16384  
   权重 tile 的读带宽利用率提高，cube 的 M 更大；不是继续调 gather/combine。
2. **不要先做 combine fusion**：combine 的 HBM 只有 ~178 GB/s，远未到带宽。
3. **不要先调 group size**：grouped matmul 已经是 83% HBM；先解决“每次只有 2K token”的问题。
4. **scan fusion 仍独立**：它和 MoE 的权重带宽无关。

## 5. 结果

4K/8K 基本不变（0.403→0.405、0.752→0.752）；32K/128K 明显下降：

| 长度 | batch 2048 TTFT | batch 16384 TTFT | 降幅 | MoE 2048 | MoE 16384 | 降幅 |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 0.403 | 0.405 | 噪声 | 119.3 | 117.1 | -1.8% |
| 8K | 0.752 | 0.752 | 0 | 216.1 | 204.7 | -5.3% |
| 32K | 3.427 | **2.959** | **-13.7%** | 1243.9 | 750.4 | **-39.7%** |
| 128K | 15.403 | **13.829** | **-10.2%** | 4867.3 | 2693.7 | **-44.7%** |

128K 子阶段：

| 子阶段 | batch 2048 | batch 16384 |
|---|---:|---:|
| `gmm_gate_up` | 1732.7 ms | 652.2 ms |
| `gmm_down` | 1658.0 ms | 558.4 ms |
| `combine` | 839.8 ms | 877.1 ms |
| `gather` | 194.9 ms | 294.5 ms |
| `act` | 96.3 ms | 196.3 ms |

注意：batch 变大后 combine/gather/act 的单 call 工作量变大，绝对时间不一定下降；  
但 GMM 的降幅远大于它们，所以总 MoE 仍下降 44.7%。

## 6. 下一步

1. **把 16384 作为长上下文 prefill 的推荐值**，4K/8K 保持 2048 即可；
2. combine 现在约 0.88 s，且 HBM 只有 ~178 GB/s，下一轮做确定性 fused reduction；
3. 用 `PipeUtilization` 再采一次，确认 GMM 是 MTE2 还是 cube 受限；
4. 若 HBM 已接近 read-only 上限，再考虑权重量化/更激进的复用，而不是调 group size；
5. scan elementwise fusion 仍单独推进。
