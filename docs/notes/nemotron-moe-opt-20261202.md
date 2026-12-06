# Nemotron MoE 优化（2026-12-02）

## 1. 为什么先做 MoE，而不是继续 scan fusion

scan 剩下的空间确实在 elementwise 链，但要做的是 **Ascend C 自定义融合 kernel / persistent
kernel**，不是 eager 里再改几行：

- `Sub + MaskedFill + Exp + Mul` 要融成一个 tile-wise kernel；
- 还要避免把 4 MB 的 `m` 写回 HBM；
- 如果进一步把 BMM 也融进去，会牵涉 cube/vector 两级调度，风险更高。

这轮先把 **不需要改数学、可以 A/B 验证** 的 MoE 路径优化落地，同时补齐路由观测；scan
fusion 仍是下一阶段。

## 2. MoE 设计

### 2.1 先看子阶段

128K 下 MoE 约 5.08 s，拆开是：

```text
gmm_gate_up   1.73 s
gmm_down      1.66 s
combine       0.84 s
gather        0.34 s
act           0.12 s
```

`gmm_gate_up` 约 55% BF16 峰值，`gmm_down` 约 28%；`combine`/`gather` 是明显的
memory/layout 开销。

### 2.2 两个安全优化

**A. 单次 gather**

旧路径先把 token 展开成 slot 顺序，再按 expert order 重排：

```python
x_slot = x.index_select(0, slot_tokens).index_select(0, order) * mask
```

这会生成两份 `[slots, hidden]` 中间缓冲。现在直接把 token 索引按 order 排序，只做一次
gather：

```python
sorted_tokens = slot_tokens.index_select(0, order)
x_slot = x.index_select(0, sorted_tokens) * mask
```

数学完全等价，省掉一份 66 MB 级中间拷贝（2048 tokens × top_k=6 × hidden=2688，bf16）。

**B. 去掉零初始化**

旧路径：

```python
out = torch.zeros((num_tokens, hidden), dtype=float32)
out = out + grouped_out
```

`grouped_out` 已经是 fp32 的 top-k 归约结果，没必要再分配/写一遍 22 MB 的零缓冲。现在直接：

```python
out = grouped_out
```

## 3. 结果

同口径，单请求 eager，`max_tokens=1`：

| 长度 | TTFT | MoE | gather | combine | gmm_gate_up | gmm_down |
|---|---:|---:|---:|---:|---:|---:|
| 4K | **0.403 s** | 119.3 ms | 6.7 ms | 33.4 ms | 33.6 ms | 33.5 ms |
| 8K | **0.752 s** | 216.1 ms | 12.2 ms | 60.0 ms | 61.0 ms | 59.6 ms |
| 32K | **3.427 s** | 1243.9 ms | 50.1 ms | 219.4 ms | 441.0 ms | 421.5 ms |
| 128K | **15.403 s** | 4867.3 ms | 194.9 ms | 839.8 ms | 1732.7 ms | 1658.0 ms |

相对优化前：

| 长度 | MoE 前 | MoE 后 | 降幅 | gather 前 | gather 后 | 降幅 |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 125.3 | 119.3 | 4.8% | 11.0 | 6.7 | 38.7% |
| 8K | 229.4 | 216.1 | 5.8% | 21.9 | 12.2 | 44.3% |
| 32K | 1300.3 | 1243.9 | 4.3% | 88.1 | 50.1 | 43.1% |
| 128K | 5084.6 | 4867.3 | 4.3% | 344.5 | 194.9 | 43.4% |

> 32K 的 gather 前值这轮没有单独留档，不填一个猜测数；4K/8K/128K 有完整前后值。

TTFT 从 0.435/0.786/3.534/15.919 s 降到 **0.403/0.752/3.427/15.403 s**；4K 受窗口
影响最大，8K/128K 更稳定。

## 4. 路由观测（通用）

`TILEINFER_MOE_STATS=1` 在通用 `fused_experts` 边界统计 `topk_ids`，不认模型名：

- 46 calls，94,208 tokens，565,248 slots，top_k=6；
- union active experts 128/128；
- active experts/call 均值 **59.3**，最大 **90**；
- top-6 share **11.2%**，group size CV **0.49**；
- max group/call **2048**。

结论：

- “top-6”不等于“只读 6 个专家权重”；一个 2048-token call 平均会碰 59 个专家；
- grouped GEMM 仍要为几十个 group 读权重，不能按 6 个专家估流量；
- 路由分布只是负载/分组依据，**HBM 字节仍要 msprof**。

## 5. 计算量 / 带宽

完整的 FLOPs、权重字节、activation 字节、arithmetic intensity 和 roofline 见
[`nemotron-moe-roofline-20261202.md`](nemotron-moe-roofline-20261202.md)。

关键结论：MoE 不是单纯“GMM 只有 28% 算力”，而是 AI 约 88–174 FLOP/byte，低于 BF16
ridge 305，属于 memory-bound 候选；权重 HBM 下限在 1405–3034 ms 之间（取决于 active
experts），而实测 GMM 3391 ms。

## 6. 下一步

1. `gmm_down` 只有约 28% BF16 峰值，优先看 group size/布局和 `npu_grouped_matmul` 参数；
2. `combine` 0.84 s，评估把 router weight 前移到 down 输入（需验证数值）或做确定性
   fused reduction；不能用非确定性的 `index_add`；
3. 用 msprof 测 grouped GEMM 的 HBM read/write，确认是否读全量权重；
4. scan 的 elementwise fusion 需要自定义 kernel，仍作为下一阶段；
5. C4 4K/8K×8 仍未复测，MoE 改动不能替代并发验收。
