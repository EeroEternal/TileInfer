# Mamba2 chunk-scan：分组 GEMM + 4D 广播（2026-12-03）

本文用实际数字说明 scan 这轮做了什么，以及为什么 TileLang 版本被删掉。
指标口径见 [`nemotron-inference-metrics-20261202.md`](nemotron-inference-metrics-20261202.md)。

## 1. 先看一个实际 chunk 长什么样

Nemotron 的 Mamba2 scan 每次处理一个 **chunk**。这个模型的 chunk 长度 `T=128`：
也就是一次 scan 调用吃 128 个 token。相关尺寸：

| 名字 | 含义 | 这个模型的值 |
|---|---|---:|
| `T` | 一个 chunk 里的 token 数 | 128 |
| `H` | Mamba2 的 head 数 | 64 |
| `P` | 每个 head 的输出维 | 64 |
| `N` | 每个 head 的 state 维 | 128 |
| `G` | B/C 的 group 数 | 8 |

`G=8` 的意思是：64 个 head 分成 8 组，每组 8 个 head **共用同一份 B 和 C**。
所以一个 chunk 的 B、C 形状是 `[128, 8, 128]`，不是 `[128, 64, 128]`。

## 2. 原来多算了 8 倍

scan 里有一项是“chunk 内两两 token 的相似度”：

```text
对每个 head h：G[h][i,j] = C[i, h] · B[j, h]
```

`i` 是当前 token，`j` 是 chunk 内更早的 token。结果是一个 `128×128` 矩阵，表示
“第 i 个 token 应该从第 j 个 token 吸收多少”。

旧代码先把 B/C 按 head 复制：

```text
B [128,8,128] --repeat_interleave--> [128,64,128]
C [128,8,128] --repeat_interleave--> [128,64,128]
再算 64 个 head 的 C[h] @ B[h]^T
```

但同一组里的 8 个 head 的 B/C 完全相同，这 8 次矩阵乘是**同一个结果**。
实际只算 8 个不同的 `128×128` 矩阵就够了。

现在：

```text
G_group = C_group @ B_group^T       # 8 个 128×128
然后每个 head 乘自己的 decay，得到 G_head[h]   # 64 个 128×128
```

这就是“按 group 共享”：**矩阵乘共享，decay 不共享**。第一层 GEMM 从 64 次降到 8 次，
未 decay 的中间矩阵从 64 份降到 8 份。

## 3. decay 是什么

Mamba2 是状态空间模型：每个 token 会往 state 里写东西，state 又会随时间衰减。
在一个 chunk 内，token j 对 token i 的贡献要乘一个衰减系数：

```text
decay(i,j) = exp(dA[i] - dA[j])     if j <= i
decay(i,j) = 0                       if j > i
```

`dA` 是“dt × A”的 chunk 内前缀和，A 是负数，所以 `dA` 一路变小，`decay` 在 0 到 1 之间。
`j > i` 置 0 是因果性：当前 token 不能看未来 token。

举个 3 个 token 的例子，假设 `dA = [-0.2, -0.5, -0.9]`：

| i\j | j=0 | j=1 | j=2 |
|---|---:|---:|---:|
| i=0 | exp(0)=1 | 0 | 0 |
| i=1 | exp(-0.5+0.2)=0.741 | 1 | 0 |
| i=2 | exp(-0.9+0.2)=0.497 | exp(-0.9+0.5)=0.670 | 1 |

然后把这个 `3×3` 的表和 `G_group` 逐元素相乘。每个 head 的 `dA` 不同，所以
**同一个 group 的 G 可以共享，decay 表必须每个 head 各算一份**。

“按 head 做 decay”就是这个意思：64 个 head 各自有一张 128×128 的衰减表，分别乘到
共享的 group 矩阵上。

## 4. 第二个优化：去掉两次大复制

除了 chunk 内的 `G`，scan 还要算 chunk 间的 `C @ state`，以及 state 更新里的
`xdt @ B`。旧代码同样把 B/C 复制成 64 份：

```text
C [128,8,128] --repeat_interleave--> [128,64,128]  # 4 MB
乘 exp(dA) 后再做 einsum
B [128,8,128] --repeat_interleave--> [128,64,128]  # 4 MB
再做 einsum
```

现在把 group 维放进 matmul 的 batch 维，让 matmul 自己广播共享的 B/C：

```text
C 看成 [8, 1, 128, 128]
state 看成 [8, 8, 128, 64]
一次 matmul 得到 [8, 8, 128, 64] -> [64, 128, 64]
```

不再物化 8 份 C/B，也去掉了中间的 4 MB 元素乘。微基准这两组操作从
`0.0479 ms/chunk` 降到 `0.0355 ms/chunk`。

## 5. 实测

条件：Ascend950PR 单卡，Nemotron-3.5-Lightning-30B-A3B，batch 2048，eager。

| 场景 | 旧实现 | 新实现 | 变化 |
|---|---:|---:|---:|
| 4K `chunk_scan` | 163.16 ms | **133.94 ms** | **-17.9%** |
| 4K TTFT | 0.3857 s | **0.3662 s** | **-5.1%** |
| 8K `chunk_scan` | 324.34 ms | **262.03 ms** | **-19.2%** |
| 8K TTFT | 0.7377 s | **0.6751 s** | **-8.5%** |

分解：

```text
4K: 163.16 ->（group GEMM）153.30 ->（4D 广播）133.94 ms
8K: 324.34 ->（group GEMM）303.91 ->（4D 广播）262.03 ms
```

## 6. TileLang 版本：先删小算子，再做整 chunk

第一版只把“每个 head 乘 decay”写成一个 Ascend kernel，数值正确，但**没有稳定收益**：

| 场景 | 默认 torch 路径 | 只融合 decay |
|---|---:|---:|
| 4K `chunk_scan`（device 计时） | 133.94 ms | 136.58 ms |
| 8K `chunk_scan`（device 计时） | 262.03 ms | 280.62 ms |
| 4K host 计时（scan 调用本身） | 106.16 ms | 131.97 ms |

原因：T=128 时这个 kernel 只干约 5 微秒的活，走 Python adapter 调一次 kernel 的净
host 开销约 60–70 微秒。单算子 profile 的 17% 是 L2 全热、固定开销被摊掉；真实
prefill 每 chunk 只调一次，摊不掉。所以这版代码按“无效就删”移除了。

**2026-12-03 重做：整 chunk + 修正 z=None。** 实际 prefill 传 `z=None`，最初 full
分支要求 `z is not None`，所以 T=128 整 chunk kernel 没有执行过。修好后无 instrumentation
A/B：4K TTFT 0.3674 → **0.3516 s（-4.3%）**，4K `chunk_scan` device 132.74 → 128.85 ms；
8K TTFT 0.6821 → 0.6902 s（噪声内）。8K 是 256-token chunk，整 chunk 放不进 UB；
拆两个 128 kernel 实测更慢，diagonal-only 融合让 8K TTFT 0.7048 s（+3.3%），已删除。

瓶颈不在 cube：8K scan 258–264 ms/turn，其中 intra kernel（当时 diag 路径）0.052 ms/chunk、state
0.050、epilogue 0.030、group 0.029、y_off 0.025，总 0.186 ms；`_chunk_output` 实际
约 0.34 ms/chunk，kernel 只占约 15%。剩余是 host 编排、transpose、torch 尾巴。

现在有效的代码（不再有 `tileinfer/kernels/`）：

- `providers/capability/state/scan_full.py`：T=128 整 chunk，z=None 和 z 两个变体。
- `tests/test_mamba2_scan_fused_device.py`：T=128 整 chunk（z / 无 z）对 torch 的数值检查。

## 7. 正确性

- `tests/test_mamba2_ops.py` 用**逐 token 标量递推**做参考，覆盖 `groups=2`、`heads=4`，
  即“B/C 组数少于 head 数”的路径；输出和最终 state 都在 `1e-5` 内。
- `tests/test_layer_deps.py` 守卫生产树不再出现顶层 `tileinfer/kernels/`。
- 真实 4K/8K 生成 token 与 baseline 一致（` the` / ` quick`）。

## 8. 下一步

1. **T=256 整 chunk**：当前受 UB 限制，拆成两个 launch 后收益消失。要真正吃到 256 的
   收益，需要把 state 累加留在片上跨 band，或者用 Ascend C 手工管理 L1 生命周期，
   避免 TileLang 的 L1 复用把 `x` tile 覆盖掉。
2. **persistent scan**：跨 chunk 保 state，减少 Python/launch 次数；这比继续抠单 chunk
   的逐元素更值得做。
3. **conv 同步**：host/device 17× 是独立问题，优先级高于继续抠 scan 的逐元素。
