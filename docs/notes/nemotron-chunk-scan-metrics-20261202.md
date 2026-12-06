# Nemotron chunk_scan + MoE 最新指标（2026-12-02）

口径：单请求，eager，`max_tokens=1`，`max_num_batched_tokens=2048`。4K/8K 来自
`tools/nemotron/profile_c4.py`；32K/128K 来自长上下文 phase 采集。

## 0. 最新：batch 16384 + scan in-place

口径：单请求，eager，`max_tokens=1`；4K/8K 用 batch 2048，32K/128K 用 batch 16384。
scan 已包含 `g/cf/y_diag/xdt/z` 的原地优化。

| 长度 | TTFT | chunk_scan | MoE | conv(device) |
|---|---:|---:|---:|---:|
| 4K | **0.408 s** | 164.1 ms | 117.1 ms | ~27 ms |
| 8K | **0.752 s** | ~326 ms | 204.7 ms | ~48 ms |
| 32K | **2.915 s** | 1257.1 ms | 751.5 ms | 168.5 ms |
| 128K | **13.522 s** | 4922.0 ms | 2686.0 ms | 616.1 ms |

相对上一轮 32K/128K（2.959/13.829 s，scan 1299.8/5076.3 ms）：
scan -3.3%/-3.0%，TTFT -1.5%/-2.2%。4K scan 170.8→164.1 ms（-3.9%）。

下面第 1 节起是历史 2048-batch 口径，保留用于对比。

## 1. 端到端

| 长度 | TTFT | chunk_scan | MoE | conv(device) | 其它（含 attention/API） |
|---|---:|---:|---:|---:|---:|
| 4K | **0.403 s** | 170.8 ms | 119.3 ms | 26.3 ms | 86.8 ms |
| 8K | **0.752 s** | 335.7 ms | 216.1 ms | 45.1 ms | 155.4 ms |
| 32K | **3.427 s** | 1339.8 ms | 1243.9 ms | 168.2 ms | 674.9 ms |
| 128K | **15.403 s** | 5242.1 ms | 4867.3 ms | 673.1 ms | 4620.3 ms |

32K/128K 这轮没有单独记录 attention；128K 的“其它”包含 attention，不是纯 API。

## 2. scan 自身

| 长度 | scan 调用 | 总耗时 | 每次均值 | p50 | 最初基线 | 降幅 |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 46 | 170.8 ms | 3.713 ms | 3.641 ms | 321 ms | 46.8% |
| 8K | 92 | 335.7 ms | 3.649 ms | 3.587 ms | 638 ms | 47.4% |
| 32K | 368 | 1339.8 ms | 3.641 ms | 3.619 ms | 2512 ms | 46.7% |
| 128K | 1449 | 5242.1 ms | 3.618 ms | 3.627 ms | 9883 ms | 46.9% |

## 3. MoE 子阶段（128K）

| 子阶段 | 耗时 |
|---|---:|
| `gmm_gate_up` | 1732.7 ms |
| `gmm_down` | 1658.0 ms |
| `combine` | 839.8 ms |
| `gather` | 194.9 ms |
| `act` | 96.3 ms |

优化：单次 gather、去掉 `out` 零初始化。4K/8K/128K 的 MoE 降幅约 4.3–5.8%，
gather 降幅约 39–44%。

## 4. MoE 路由（4K 干净窗口）

46 calls，94,208 tokens，565,248 slots，top_k=6：

- union active experts：128/128；
- active experts/call：均值 59.3，最大 90；
- top-6 share：11.2%；
- group size CV：0.49；
- max group/call：2048。

开关：`TILEINFER_MOE_STATS=1`；路径 `TILEINFER_MOE_STATS_PATH`；`SIGUSR1` dump。

## 4.1 长上下文 prefill batch

`--max-num-batched-tokens 16384`（4K/8K 保持 2048）：

| 长度 | TTFT | MoE | gmm_gate_up | gmm_down | combine | gather | act |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32K | **2.959 s** | 750.4 ms | 164.0 ms | 148.9 ms | 277.2 ms | 81.0 ms | 50.3 ms |
| 128K | **13.829 s** | 2693.7 ms | 652.2 ms | 558.4 ms | 877.1 ms | 294.5 ms | 196.3 ms |

相对 2048-token：32K/128K MoE 降 39.7%/44.7%，TTFT 降 13.7%/10.2%；
4K/8K 基本不变（0.405/0.752 s）。

## 5. 正确性

- `tests/test_mamba2_ops.py`：15 passed；
- 相关组合（dt floor/offline/C3 metrics/MoE observer）：55 passed；
- `test_moe_ops + observer + mamba2_ops`：46 passed；
- 256/head-major vs 128 原始块：输出最大差 0.0078（bf16），state 最大差 4.9e-06；
- 4K 图模式：`captured_graphs=8`、`errors=0`、无 fallback；图模式 TTFT 未作为性能结论。
