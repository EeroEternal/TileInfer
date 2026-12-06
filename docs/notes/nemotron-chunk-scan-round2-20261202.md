# Nemotron chunk_scan 第二轮：per-kernel 分析与优化（2026-12-02）

## 1. 这轮先回答“空间在哪里”

上一轮只看到 scan 总算力和总带宽都低。这轮用 `torch_npu.profiler` 的 kernel 级
`PipeUtilization` / `ArithmeticUtilization` 字段看每个算子的主导 pipe（T=256）：

| 算子 | 单次耗时 | 主导指标 | 结论 |
|---|---:|---|---|
| `BatchMatMulV3` | 55.5 us | cube 90%，MAC 91% | 该 shape 已接近矩阵单元峰值，**不要重写 BMM** |
| `Mul` (4M 元素) | 25.1 us | MTE2 82%，vector 7% | 纯搬运受限，减少中间量/融合 |
| `Transpose` (16 MB) | 24.7 us | MTE2 68%，MTE3 22% | 布局转换；head-major 可消掉主 transpose |
| `Add` (1M) | 12.1 us | MTE2 82%，MTE3 49% | load/store 都活跃；MTE2 更高，不能仅凭 MTE3 较低判“写回受限” |
| `Exp` (4M) | 16.1 us | MTE3 82% | store pipe 占用高；是否 HBM 写受限需 bytes/BW 确认 |
| `MaskedFill` | 11.5 us | MTE2 72% | 可与 mask/exp 合并 |
| `Sub` | 11.5 us | MTE2 73% | 生成 [T,T,H] 的中间量 |
| `Cumsum` | 8.5 us | block=1，vector 63% | 只有单核，量小但并行度差 |

注意：MTE2/MTE3 是 AI Vector Core 上两条可以并发的搬运 pipe 的**活跃时间占比**，不是 HBM 带宽利用率，也不要求相加等于 100%；不能只凭“MTE3 比 MTE2 低”判断写回受限。

关键结论：

> BMM 虽然占 28.7%，但 cube 已到 **90%**；scan 的主要剩余空间在 **71% 的非 BMM
> 路径**，而它们大多是 MTE2/MTE3 受限，不是算力受限。

所以这轮不再加 tile、不再重写 BMM，而是：

1. 去掉 `[T,T,H] -> [H,T,T]` 的 16 MB transpose；
2. 把 mask/exp 改成 in-place；
3. 缓存 causal mask；
4. 把 `xdt` 也直接生成成 head-major，省掉 BMM 前的 1M transpose。

## 2. 改了什么

### 2.1 head-major diag 路径

```python
g = torch.einsum("thn,shn->hts", cf, bf)       # [H,T,T]
diff = da_h[:, :, None] - da_h[:, None, :]      # [H,T,T]
diff.masked_fill_(~causal.unsqueeze(0), -inf)
torch.exp(diff, out=diff)
m = g * diff
xdt_h = xf.permute(1, 0, 2) * dtf.permute(1, 0)[..., None]  # [H,T,P]
y_diag_h = torch.bmm(m, xdt_h)                  # [H,T,P]
y_diag = y_diag_h.permute(1, 0, 2)              # [T,H,P], 1M view
```

旧路径 `m` 是 `[T,T,H]`，BMM 前要 transpose 成 `[H,T,T]`，是 4M 元素/16 MB 的
布局转换。新路径转的是 1M 的 `xdt`/输出，主 transpose 消失。

### 2.2 in-place mask/exp + mask cache

```python
diff.masked_fill_(~causal[..., None], float("-inf"))
torch.exp(diff, out=diff)
```

mask 仍必须在 exp 前：严格上三角可能为正，exp 后溢出成 inf，`inf * 0` 是 NaN。

## 3. 指标

同口径：单请求，eager，`max_tokens=1`，默认 2048 scheduler chunk；32K/128K 为同窗口
长上下文 phase。

| 长度 | TTFT | chunk_scan | scan p50/次 | MoE | conv(device) | 其它（含 attention/API） |
|---|---:|---:|---:|---:|---:|---:|
| 4K | **0.435 s** | 171.9 ms | 3.660 ms | 125.3 ms | 25.3 ms | 112.8 ms |
| 8K | **0.786 s** | 343.7 ms | 3.679 ms | 229.4 ms | 50.7 ms | 162.1 ms |
| 32K | **3.534 s** | 1360.1 ms | 3.681 ms | 1300.3 ms | 174.4 ms | 699.2 ms |
| 128K | **15.919 s** | 5305.8 ms | 3.665 ms | 5084.6 ms | 704.2 ms | 4824.4 ms |

> 32K/128K 这轮 phase 没有单独记录 attention（只有 scan/MoE/conv），所以 attention 在
> “其它”里。128K 的其它 4.82 s 不是纯 API，包含未单独打点的 attention。

相对最初基线：

| 长度 | TTFT 前 | TTFT 后 | TTFT 降幅 | scan 前 | scan 后 | scan 降幅 |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 0.582 | 0.435 | 25.3% | 321 | 171.9 | 46.4% |
| 8K | 1.085 | 0.786 | 27.6% | 638 | 343.7 | 46.1% |
| 32K | 4.692 | 3.534 | 24.7% | 2512 | 1360.1 | 45.9% |
| 128K | 20.499 | 15.919 | 22.3% | 9883 | 5305.8 | 46.3% |

相对上一轮（202.6/393.5/1594.0/6777.3）：

| 长度 | scan 降幅 | TTFT 降幅 |
|---|---:|---:|
| 4K | 15.2% | 1.1% |
| 8K | 12.6% | 5.1% |
| 32K | 14.7% | 8.1% |
| 128K | 21.7% | 11.7% |

128K 的 TTFT 降了 2.11 s，scan 解释了 **1.47 s**；其余约 0.64 s 来自 conv/窗口波动，
不能全部算在 scan 头上。scan p50 从约 4.25 ms 降到约 3.67 ms（-13.7%），这个更可归因。

256-token 块仍是拐点：

| T | 每 token 时间 |
|---:|---:|
| 128 | 2.008 us |
| 192 | 1.352 us |
| **256** | **1.357 us** |
| 320 | 1.425 us |
| 384 | 1.520 us |
| 512 | 1.765 us |

192 和 256 基本持平；256 是现有 128 边界能合并到的最大整块，继续增大反而差。

## 4. MoE 通用监测：已补齐

新增 [`moestats.py`](../../tileinfer/observ/moestats.py)，在通用 `fused_experts` 边界观察
`topk_ids`，不认模型名：

- `tokens_per_expert`；
- `active_experts`（union + 每 call 均值/最大值）；
- `max_group` / `mean_group` / `p50` / `p95`；
- `top_k_share`、`cv`（group size 的变异系数）；
- 开关：`TILEINFER_MOE_STATS=1`；
- 路径：`TILEINFER_MOE_STATS_PATH`，默认 `/tmp/tileinfer-moe-stats.json`；
- `SIGUSR1` dump；`atexit` 也写；EngineCore 不依赖 atexit。

4K 实测（干净测量窗口：46 calls，94,208 tokens，565,248 slots，top_k=6）：

| 指标 | 值 |
|---|---:|
| union active experts | 128 / 128 |
| active experts/call 均值 | 59.3 |
| active experts/call 最大 | 90 |
| top-6 share | 11.2% |
| group size CV | 0.49 |
| max group/call | 2048 |

解释：

- 每个 call 2048 token，平均碰 **59.3/128** 个专家，最大 90 个；
- top-6 只占 11.2%，不是“少数专家吃掉全部 token”，但一个 batch 会覆盖大部分专家；
- 这解释了为什么“top-6”不等于“只读 6 个专家权重”：grouped GEMM 仍要为几十个 group 读权重；
- **路由统计不等于 HBM 字节**；grouped GEMM 实际读多少权重仍要 msprof 的 HBM 计数器。

## 5. 正确性

- `tests/test_mamba2_ops.py`：15 passed；
- `test_mamba2_dt_floor`、`test_nemotron_offline`、`test_nemotron_c3_metrics`、
  `test_observ_moestats` 一起：**55 passed**；
- 256 合并/head-major 与 128 原始块对比：输出最大差 0.0078（bf16），state 最大差
  4.9e-06；
- 4K 图模式冒烟 **0.432 s**，`captured_graphs=8`、`errors=0`、无 fallback；本轮只跑了 4K 图，C3 全矩阵仍未复测。

## 6. 下一步

- BMM 已 90% cube，不再作为主攻；剩余要做的是 **融合 elementwise + BMM + state
  更新**，减少 4M 中间量和剩余 transpose；
- `Cumsum` 目前 block=1，若后续 fusion 可顺带改善并行度；
- MoE 路由倾斜已量化，下一步用 msprof 测 grouped GEMM 的 HBM read/write，判断
  “读全量权重”还是“group 碎片化”；
- conv host 仍需时间线分析；C4 4K/8K×8 仍未解决。
