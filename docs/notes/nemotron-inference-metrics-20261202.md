# 推理通用指标与 scan 优化（2026-12-02）

这次不再按模型临时加 profiler。指标分两层：

- **常开层**：engine step、batch、host 时间、graph、路由、通信 API；
- **profile 层**：单算子 HBM/L2/pipe、每 step launch/busy/gap。

两层都输出 JSON，prefill 和 decode 共用。

## 1. 指标清单

| 维度 | 字段 | 采集位置 | decode 可用 |
|---|---|---|---|
| 阶段时间 | `phase.device` / `phase.host` | `tileinfer.observ.phase` | 是 |
| engine step host 时间 | `inference.steps.{prefill,decode}.host_ms` p50/p95/p99 | `inference.record_duration` | **是** |
| batch | tokens / seqs / tokens_per_step | `inference.record_batch` + `step_shape` | **是** |
| graph | hits / fallbacks | `inference.record_graph` + bridge counters | 是 |
| 单算子时间 | `ops[].duration_us` | `npu_metrics.profile_inference` | 是 |
| HBM read/write | `ops[].read_gb/write_gb/read_bw_gbs` | 同上 | 是 |
| HBM 分类 | `hbm.by_class` / profile `by_class` | 同上 | 是 |
| L2 hit | `ops[].l2_hit_rate` | 同上 | 是 |
| pipe | `ops[].pipe`（mte2/mte3/vector/cube） | 同上 | 是 |
| launch | `launch_count` / profile `steps[].kernels` | 同上 | 是 |
| 每 step launch/gap | `steps[].kernels/span_us/busy_us/gap_us/busy_ratio` | `read_kernel_steps` | 是 |
| active experts | moe stats | `moestats` | 是 |
| 通信 | `communication.{kind}` bytes/seconds/calls | `record_comm` / HCCL op | 是 |
| 每 token 字节 | `hbm.read_gb_per_token` | inference/profile | **decode 关键** |

### 常开 JSON

`phase.report()` 现在包含：

```json
{
  "steps": {"decode": 32, "prefill": 1},
  "device": {...},
  "host": {...},
  "inference": {
    "steps": {
      "decode": {
        "steps": 32,
        "tokens": 32,
        "seqs": 32,
        "tokens_per_step": 1.0,
        "host_ms": {"mean": 45.8, "p50": 43.9, "p95": 53.0, "p99": 60.9},
        "host_ms_per_token": 45.8
      }
    },
    "graph": {"hits": 0, "fallbacks": 0},
    "launches": 0,
    "hbm": {"by_class": {...}, "read_gb_per_token": ...},
    "communication": {},
    "experts": {"active_mean": ..., "active_max": ...}
  }
}
```

### profile JSON

```python
from tileinfer.observ.npu_metrics import profile_inference, write_json

r = profile_inference(fn, "/tmp/scan-profile", warmup=1, active=2, tokens=16384)
write_json(r, "/tmp/scan-profile/result.json")
```

包含：

```text
ops[]: duration_us, read_gb, write_gb, read_bw_gbs, l2_hit_rate, pipe
steps[]: kernels, span_us, busy_us, gap_us, busy_ratio, top_ops
by_class: matmul/gather/elementwise/reduce/conv/comm/other
launch_count
totals: read/write GB, GB/token, read BW
```

> `steps[].gap_us` 来自 profiler 时间轴，受采集同步影响，适合看 kernel 数和相对 busy，不适合当线上 host gap；线上 host step 用 `inference.steps.host_ms`。

## 2. decode 指标已实测

`profile_c4.py --scenario decode`，单序列 32 tokens：

```text
TTFT          0.114 s
TPOT          44.2 ms
decode steps  32
tokens/step   1.0
host step p50 43.9 ms
host step p99 60.9 ms
graph hits    0（eager 采集）
```

decode 路径的 phase：

```text
mamba2.conv_decode   0.220 ms/call
mamba2.state_update  0.259 ms/call
moe.fused_experts    0.785 ms/call
```

说明：

- `chunk_scan` 的优化不影响 decode；decode 走 `selective_state_update`；
- MoE 的 gather/zero-init/in-place 是共享的，但 decode slot 少，收益小；
- decode 的 host step 与 TPOT 已经能同口径比较。

## 3. scan profile：低利用率在哪

16K-token、目标几何（64 heads × 64 head_dim × 128 state，chunk 256）的 profile（warmup 1 + active 2，3 次调用汇总）：

| 类别 | 时间 | 占比 | 读 GB | 说明 |
|---|---:|---:|---:|---|
| matmul | 17.49 ms | 42.3% | 6.81 | BMM/cube 0.79 |
| elementwise | 20.67 ms | 49.9% | 7.43 | 主力是 Mul/Sub/Add/Exp/Cast |
| reduce | 1.11 ms | 2.7% | 0.15 | cumsum |
| other | 2.13 ms | 5.1% | 0.13 | 搬移/转置 |

关键单算子：

| 算子 | 时间 | 读 GB | 读 BW | pipe |
|---|---:|---:|---:|---|
| `BatchMatMulV3` | 14.97 ms | 6.08 | 406 GB/s | cube 0.791 / mte2 0.343 |
| `InplaceMul` | 3.51 ms | 2.11 | 600 GB/s | mte2 0.579 / vector 0.078 |
| `Mul` | 2.84 ms | 0.88 | 310 GB/s | mte2 0.644 / vector 0.113 |
| `Add` | 2.60 ms | 1.31 | 504 GB/s | mte2 0.548 / vector 0.120 |
| `Sub` | 2.43 ms | 0.12 | **47.9 GB/s** | mte2 0.350 / vector 0.061 |
| `Transpose` | 2.53 ms | 0.73 | 287 GB/s | mte2 0.724 |

结论：

1. **scan 不是 HBM 带宽瓶颈**：总读 14.5 GB / 41.4 ms ≈ 351 GB/s，远低于 1.22 TB/s；
2. **BMM cube 0.79，但 elementwise 占一半**，且 vector/MTE2 都低；
3. 每 16K call 约 **1750 个 kernel**（5252 / 3；64 chunks × 约 27 个），大量小算子和 launch 是主因；
4. 需要融合的是 `Sub + Mask + Exp + Mul`、`c_decay + y_off`、`state_weighted + state BMM`，不是继续加 in-place。

## 4. 本轮 scan 优化

### 已做

1. `g.mul_(diff)`：去掉 `m = g * diff` 的 1.07 GB/call 中间张量；
2. `cf.mul_(exp(da_cs))`：目标几何 groups != heads，可安全原地；groups==heads 时保留分配，避免改输入 C；
3. `y_diag.add_(y_off)`：去掉 `y_diag + y_off` 的 [T,H,P] 分配；
4. `xdt.mul_(weights)`：state 权重不另分配；
5. `y.mul_(silu(z))`：z gate 原地；
6. D skip 的 `xf * df` 仍保留临时：`xf` 在 fp32 输入时会 alias `x`，原地会违反“不修改输入”契约；
7. `TILEINFER_SCAN_MAX_CHUNK` 可调；实测 128/256/384 基本一致，512 明显变慢，**256 保留**。

### 结果

16K 单次 micro：

```text
优化前 21.37 ms
优化后 20.06 ms
-6.1%
```

完整 128K、batch 16384：

| 指标 | 优化前 | 优化后 | 降幅 |
|---|---:|---:|---:|
| TTFT | 13.829 s | **13.522 s** | -2.2% |
| `chunk_scan` | 5076.3 ms | **4922.0 ms** | -3.0% |
| MoE | 2693.7 ms | 2686.0 ms | 噪声 |
| conv | 585.6 ms | 616.1 ms | 噪声 |

32K：

| 指标 | 优化前 | 优化后 | 降幅 |
|---|---:|---:|---:|
| TTFT | 2.959 s | **2.915 s** | -1.5% |
| `chunk_scan` | 1299.8 ms | **1257.1 ms** | -3.3% |

4K、batch 2048：`chunk_scan` 170.8 → **164.1 ms**（-3.9%），TTFT 0.403 → 0.408 s（噪声）。

为什么只有 3%：

- BMM 占 42%，cube 已 0.79，in-place 改不到它；
- elementwise 占 50%，但每个算子本身很小，单独 in-place 只能省一部分中间写；
- 真正的大头是 **约 1750 launch/call + 未融合的 mask/exp/mul 链**。

## 5. 下一步融合方案

| 优先级 | 融合 | 现状 | 目标 |
|---|---|---|---|
| P0 | `Sub + MaskedFill + Exp + Mul` | 4 个 kernel，4M 元素 | 1 个 tile-wise kernel |
| P0 | persistent scan | 64 chunks × 23 层 Python/launch | 单 kernel 跨 chunk 保 state |
| P1 | `c_decay + y_off` | 先乘再 einsum | BMM epilogue 内乘 C |
| P1 | `state_weighted + state BMM` | 先乘再 einsum | BMM epilogue |
| P2 | `B/C repeat + transpose` | 每 chunk 重复 | 直接按 group 布局喂 BMM |
| P2 | combine | fp32 slot_out 1.06 GB | 确定性 fused reduction |

这些都需要 Ascend C / 自定义 kernel；eager 层的 in-place 已经接近上限。

### 4.4 分组 GEMM + 4D 广播

scan 的 B/C 在同一 group 内共享，对角 `C @ Bᵀ` 改按 group 只算 8 次；y_off/state
再用 4D 广播 matmul 去掉 C/B 的 `repeat_interleave` 和 4 MB 元素乘
（[`nemotron-scan-tilelang-20261202.md`](nemotron-scan-tilelang-20261202.md)）：

| 场景 | 旧实现 | group GEMM | + 4D 广播 |
|---|---:|---:|---:|
| 4K `chunk_scan` | 163.16 ms | 153.30 ms | **133.94 ms（-17.9%）** |
| 8K `chunk_scan` | 324.34 ms | 303.91 ms | **262.03 ms（-19.2%）** |

TTFT 4K 0.3857 → **0.3662 s**，8K 0.7377 → **0.6751 s**。

### 4.5 2026-12-03 整 chunk 融合：为什么端到端只有几个百分点

实际 Nemotron prefill 传 `z=None`，而 full 分支最初要求 `z is not None`，所以 4K 的
T=128 整 chunk kernel **从未在真实服务里执行**；之前看到的“提升”主要来自 diagonal-only
路径的波动。修掉 z 门槛后做无 instrumentation A/B（同卡相邻）：

| 场景 | torch | full（T=128） | 变化 |
|---|---:|---:|---:|
| 4K TTFT | 0.3674 s | **0.3516 s** | -4.3% |
| 4K `chunk_scan` host | 117.45 ms | 115.86 ms | -1.4% |
| 4K `chunk_scan` device | 132.74 ms | 128.85 ms | -2.9% |
| 8K TTFT | 0.6821 s | 0.6902 s | 噪声内 |

8K 的 chunk 是 256 token，整 chunk 单 head block 的 `[T,T]` fp32 暂存超过 UB；按 32 行
拆成 y/state 两个 launch 实测 280 ms，比 torch 还慢；diagonal-only 融合让 8K TTFT
变成 0.7048 s（+3.3%），已删除。现在 8K 直接走 torch。

**瓶颈分解**（8K device）：`chunk_scan` 258–264 ms、MoE 215 ms、conv 47 ms，TTFT
0.686 s；scan 约 38%，MoE 约 31%。scan 内部按 host 计时（736 chunks，当时 diag 路径）：intra kernel
0.052 ms/chunk、state 0.050、epilogue 0.030、group 0.029、y_off 0.025，合计
0.186 ms，而 `_chunk_output` 总耗时约 0.34 ms/chunk；**cube kernel 只占 scan 的
约 15%**。所以继续优化 kernel 的端到端上限约 5%，真正的大头是每 chunk 的 host
编排和 torch 尾巴。



### 4.6 2026-12-03 MoE combine + scan host 收尾

- MoE combine 旧实现把 gather 后的 slot 张量显式 `.to(float32)`，再乘权重求和；2048 tokens
  时中间 fp32 slot buffer 132 MB。改为保持 bf16 gather、`sum(dim=1, dtype=float32)` 后：
  - 单算子 0.499 → **0.286 ms/call（-43%）**；
  - 8K `moe.combine` 60.4 → **40.3 ms**，MoE 215.8 → **193.0 ms**；
  - C4 8K×8：33.3 → **38.9 tok/s**，TTFT 4.18 → **3.32 s**，TPOT 97.8 → **89.8 ms**。
- scan 的 x/z 已经是 bf16，host 不再经过 `xf` 的 fp32 再 cast 回来；直接
  `x.permute(1,0,2).contiguous()`。单 chunk host 0.228 → **0.220 ms（-3.5%）**；
  整模型 4K scan 在 112.6–125.9 ms 间波动，收益被外部负载噪声淹没。
- 尝试把 `xdt` 以 fp32 传进 kernel 在片上 cast、以及在 kernel 内算 `w/woff/sdec`：
  前者 UB 超限导致输出错误，后者 `dual_copy` shared→shared 路径不支持；均已回退，
  没有留在代码里。

**2026-12-03 续：combine 把 gather 也融进去。** TileLang kernel 直接读
`Y[inverse[slot], :]`，在 8×384 tile 内做加权 top-k 归约，不再 materialise 66 MB
bf16 gather，也不生成 132 MB fp32 乘积：
- 单算子 0.390 → **0.215 ms（-45%）**；
- 8K `moe.combine` 40.3 → **31.0 ms**，MoE 193.0 → **182.0 ms**；
- C4 8K×8 38.9 → **39.8 tok/s**，TTFT 3.32 → **3.21 s**，TPOT 89.8 → **89.6 ms**。
  decode token 数太小（<256）时走 torch，避免每步按 token 数重新编译 kernel
  （未加这条 gate 时 8K C4 TPOT 曾退化到 265 ms）。

### 4.7 2026-12-03 t256 full-fused 试探（未启用）

为 persistent 做前置验证：把 full kernel 扩到 256-token chunk，数值均对齐 torch
（out diff 0.0078），但 8K `mamba2.chunk_scan` 反而变慢：

- torch t256：**258.5 ms**
- full t256, bm=16：268.7 ms
- full t256, bm=32 + G 分 4 次 64 列加载：277.8 ms

原因：host 每 chunk 的 G/xdt/decay 仍在，bm 缩到 16 后 cube M 太小；bm=32 为了塞 UB
把 G 拆成多次 MTE2。已回退，生产仍 t128 full + t256 torch。结论：persistent 必须
把每 chunk 的 G/xdt/decay 一起搬进 kernel，单纯循环/加宽 kernel 不赚。
