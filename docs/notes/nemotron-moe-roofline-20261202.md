# Nemotron MoE 计算量 / 带宽 / Roofline（2026-12-02）

> 这是对上一轮 MoE 优化的补充：上一轮先用 phase 时间和 copy 大小做了两个安全优化，
> 但没有把 FLOPs、bytes、arithmetic intensity 摆出来。本文补上，并把“权重全读”与
> “只读 active experts”分开，避免把估算当成实测。

## 1. 几何

从 `/tmp/nemotron-shim/config.json`：

```text
hidden H        = 2688
moe_inter I     = 1856
experts E       = 128
top_k           = 6
MoE layers L    = 23
```

非 gated relu2 expert：

```text
w1: [E, I, H]
w2: [E, H, I]
```

每个 token-expert slot 的 FLOPs：

```text
w1: 2 * H * I
w2: 2 * H * I
合计: 4 * H * I = 4 * 2688 * 1856 = 19,955,712 FLOPs/slot
```

每个 token 选 `top_k=6`：

```text
每 token FLOPs = 6 * 19,955,712 = 119,734,272 ≈ 0.1197 GFLOP
```

## 2. 计算量

| 长度 | tokens | 每层 FLOPs | 23 层总 FLOPs | BF16 计算下限 @371.7T |
|---|---:|---:|---:|---:|
| 4K | 4,096 | 0.490 TFLOP | **11.28 TFLOP** | 30.3 ms |
| 8K | 8,192 | 0.981 TFLOP | **22.56 TFLOP** | 60.7 ms |
| 32K | 32,768 | 3.923 TFLOP | **90.23 TFLOP** | 242.7 ms |
| 128K | 128,000 | 15.33 TFLOP | **352.5 TFLOP** | 948.3 ms |

实测 MoE / GMM：

| 长度 | MoE 总时间 | GMM gate+down | MoE 算力利用率 | GMM 算力利用率 |
|---|---:|---:|---:|---:|
| 4K | 119.3 ms | 67.1 ms | 25.4% | 45.2% |
| 8K | 216.1 ms | 120.6 ms | 28.1% | 50.3% |
| 32K | 1243.9 ms | 862.5 ms | 19.5% | 28.1% |
| 128K | 4867.3 ms | 3390.7 ms | 19.5% | 28.0% |

> 计算下限 = FLOPs / 371.7 TFLOPS（实测 BF16 peak）。这不是承诺，只是 roofline 的左端。

## 3. 权重字节

每个 expert 的权重：

```text
w1 bytes = H * I * 2 = 2688 * 1856 * 2 = 9.98 MB
w2 bytes = I * H * 2 = 9.98 MB
合计     = 19.96 MB/expert
```

128 experts / layer：

```text
2.554 GB/layer
58.7 GB / 23 layers
```

如果 grouped GEMM 为每个 active expert 读全量权重：

```text
active=59.3 (4K 路由实测均值) -> 1.183 GB/call
active=128                      -> 2.554 GB/call
```

按 calls：

| 长度 | calls | active=59.3 权重流量 | @1.22TB/s 下限 | active=128 权重流量 | @1.22TB/s 下限 |
|---|---:|---:|---:|---:|---:|
| 4K | 46 | 54.4 GB | 44.6 ms | 117.5 GB | 96.3 ms |
| 8K | 92 | 108.8 GB | 89.2 ms | 235.0 GB | 192.6 ms |
| 32K | 368 | 435.3 GB | 356.8 ms | 940.0 GB | 770.5 ms |
| 128K | 1449 | 1714 GB | 1405 ms | 3701 GB | 3034 ms |

注意：

- 这是“权重全读”的上界估算；L2 可能吸收一部分，实际 HBM 字节要 msprof；
- 但 128K 下每层权重 2.554 GB，远大于 L2，跨 chunk 复用不现实；
- 如果实际 active 接近 128，128K 的 GMM 就已经接近 HBM 下限（3034 ms vs 实测 3391 ms）；
- 如果实际 active 约 59，HBM 下限约 1405 ms，实测 3391 ms，仍有 2.4× 空间。

## 4. 激活字节（每 call 2048 tokens）

| 张量 | bytes |
|---|---:|
| `x_slot` 12,288×2688 bf16 | 66.1 MB |
| gate/up 输出 12,288×1856 bf16 | 45.6 MB |
| act 12,288×1856 bf16 | 45.6 MB |
| down 输出 12,288×2688 bf16 | 66.1 MB |
| combine `slot_out` 12,288×2688 fp32 | 132.1 MB |
| 最终输出 2048×2688 fp32 | 22.0 MB |

GMM 自身激活约：

```text
66.1 + 45.6 + 45.6 + 66.1 = 223.4 MB/call
```

加上 59.3 active experts 的权重：

```text
1.183 GB + 0.223 GB = 1.406 GB/call
```

MoE 全链再加 combine 的 154 MB：

```text
约 1.56 GB/call
```

## 5. Arithmetic intensity 与 roofline

每 call FLOPs：

```text
12,288 slots * 19,955,712 = 245.2 GFLOP
```

GMM 的 AI（active=59.3）：

```text
245.2 GFLOP / 1.406 GB ≈ 174 FLOP/byte
```

BF16 的 ridge point：

```text
371.7 TFLOPS / 1.22 TB/s ≈ 305 FLOP/byte
```

结论：

```text
174 < 305 -> MoE GMM 在这组假设下是 memory-bound
```

如果 active=128：

```text
245.2 / (2.554 + 0.223) ≈ 88 FLOP/byte
```

更偏 memory-bound。

如果只读 6 个 expert（实际不可能）：

```text
245.2 / (0.120 + 0.223) ≈ 714 FLOP/byte
```

才会变成 compute-bound。

## 6. 实测利用率

128K：

```text
GMM 实测 3390.7 ms
- 算力下限 948.3 ms  -> 28.0% BF16
- 权重 HBM 下限：
    59.3 active: 1405 ms -> 41.4% HBM
    128 active:   3034 ms -> 89.5% HBM
```

所以不能只写“GMM 28% 算力，所以有空间”：

- 如果 active 接近 128，GMM 已经接近 HBM 下限，优化重点必须是**减少权重字节/复用权重**；
- 如果 active 约 59，HBM 也只有 41%，说明还有 group/launch/latency 开销；
- 两种情况的优化方案不同，必须用 msprof 的 HBM read/write 确认。

## 7. 这轮 gather 优化怎么确认

旧 gather：

```python
x.index_select(0, slot_tokens)      # 66 MB
 .index_select(0, order)            # 66 MB
 * mask
```

新 gather：

```python
sorted_tokens = slot_tokens.index_select(0, order)
x.index_select(0, sorted_tokens)    # 66 MB
 * mask
```

每 call 省 66 MB 逻辑拷贝。128K 共 1449 calls：

```text
66 MB * 1449 = 95.6 GB
```

实测 gather：

```text
344.5 ms -> 194.9 ms，省 149.6 ms
等效 95.6 GB / 0.1496 s ≈ 639 GB/s
```

这和 HBM/L2 混合搬运的量级一致。

`out = grouped_out` 省掉每 call 22 MB 零初始化：

```text
22 MB * 1449 = 31.9 GB
```

两项合计解释了 MoE 约 4.3% 的下降。

## 8. 基于 roofline 的下一轮方案

优先级按“能减少权重字节”排，而不是按子算子耗时排：

1. **先测 HBM**：确认 active experts 实际权重流量，以及 L2 命中；
2. **提高每 call token 数**：2048→4096/8192，权重按 call 摊销，权重流量按 token 减半/四分之一；
   代价是激活/中间量增大，需要测；
3. **若 HBM 接近下限**：做权重复用/量化，而不是继续调 group size；
4. **若 HBM 只有 40%**：查 group/launch/layout，调 `npu_grouped_matmul`，再考虑 combine fusion；
5. **combine**：0.84 s，先算它自己的 bytes（约 154 MB/call），再决定是否值得做确定性 fused reduction。

## 9. 结论

- 上一轮 gather 优化是“已知 66 MB copy，直接删掉一份”，不依赖完整 roofline；
- 但 MoE 整体方案必须看 FLOPs/bytes/AI：
  - 算力下限 948 ms，实测 GMM 3391 ms；
  - 权重 HBM 下限在 1405–3034 ms 之间，取决于 active experts；
  - AI 88–174 FLOP/byte，低于 BF16 ridge 305，**MoE 是 memory-bound 候选**；
- 因此下一轮最重要的是 **HBM 实测 + 权重复用/增大每 call token 数**，不是继续只改 gather。
