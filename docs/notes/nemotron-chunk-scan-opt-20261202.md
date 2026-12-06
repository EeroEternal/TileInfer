# Nemotron Mamba2 chunk_scan 优化（2026-12-02）

> **后续更新（第二轮）**：head-major diag、in-place mask/exp、mask cache 已落地，scan 从
> 本轮 203/393/1594/6777 ms 进一步降到 **171.9/343.7/1360.1/5305.8 ms**；相对最初基线
> 分别降 46.4%/46.1%/45.9%/46.3%。同口径 TTFT 为 **0.435/0.786/3.534/15.919 s**。
> 详见 [`nemotron-chunk-scan-round2-20261202.md`](nemotron-chunk-scan-round2-20261202.md)。

## 结论

`chunk_scan` 的两个主因不是 HBM 带宽打满，而是：

1. `[H,T,T]` 布局下 `m = g * decay.permute(...)` 的非连续 1M 元素乘法；
2. 全头中间量 + 每 128-token 一次小 kernel/launch，state 更新也走低效广播。

用外部 `torch_npu.profiler` / `msprof` 定位，不改模型业务代码。已完成三项安全优化：

- `G` 改为 `[T,T,H]`，与 `decay` 同布局，去掉 permute 和非连续乘法；
- state 更新显式先算 `weights * xdt`，再做两操作数 einsum；
- 在 `return_intermediate_states=False` 时，把相邻 128-token chunk 合并为最多 256-token 块。

单请求、eager、`max_tokens=1`、默认 `max_num_batched_tokens=2048` 的同口径结果：

| 长度 | TTFT 前 | TTFT 后 | scan 前 | scan 后 | scan 降幅 |
|---|---:|---:|---:|---:|---:|
| 4K | 0.582 s | **0.440 s** | 321 ms | **203 ms** | 36.9% |
| 8K | 1.085 s | **0.828 s** | 638 ms | **393 ms** | 38.3% |
| 32K | 4.692 s | **3.847 s** | 2512 ms | **1594 ms** | 36.5% |
| 128K | 20.499 s | **18.028 s** | 9883 ms | **6777 ms** | 31.4% |

`scan_calls` 仍是 46/92/368/1449（外层 scheduler chunk × 23 层）；优化的是每次调用内部的
chunk 数和布局，不是改变层数或调用契约。

## 定位证据

### 1. 不是 HBM 带宽打满

`msprof` 的 `op_summary` 按“主存带宽 × 时长”聚合，128-token chunk 约：

```text
主存 read  ≈ 30 MB
主存 write ≈  8 MB
平均主存带宽 ≈ 45 GB/s
```

逻辑 I/O 下界 6.4 MB；实际中间量明显更多。但 45 GB/s 远低于实测 HBM copy 1.22 TB/s，
所以不是 HBM 峰值问题，而是小算子/向量核和非连续布局。

### 2. 最大单点是向量 Mul

`torch_npu.profiler` 的 baseline：

```text
Mul (AI_VECTOR_CORE)   2002 us / 3848 us = 52.0%
BatchMatMulV3           534 us / 3848 us = 13.9%
Transpose               209 us
```

其中单次 1M 元素的 `[H,T,T]` 乘法平均 **75.8 us**；改成 `[T,T,H]` 同布局后，同一乘法
约 **7.6 us**。这不是“少搬 6.4 MB”，而是消除了非连续 permute 乘法和它带来的布局开销。

### 3. state 更新的三操作数 einsum

`state_add = einsum("th,thp,thn->hpn", weights, xdt, bf)` 在该栈上会落成
`[H,P,1,N]` 的广播乘法；显式先算 `weights * xdt`，再做
`einsum("thp,thn->hpn", ...)`，数学等价，microbenchmark 明显更快。

### 4. 256-token 合并

chunk size sweep（同一批 1024 token）：

| T | us/token |
|---:|---:|
| 128 | 7.99 |
| **256** | **6.40** |
| 512 | 9.68 |
| 1024 | 17.71 |

所以合并到 256，而不是 512/1024。只在 `return_intermediate_states=False` 时合并；
需要每个原始 chunk 边界 state 的调用保持原样。

## 正确性

图模式冒烟（`--graph`，prefill4k）：TTFT **0.540 s**，未出现 capture/merge 崩溃；
这只是 4K 图检查，不等于 C3 全矩阵复测。

```text
tests/test_mamba2_ops.py                         15 passed
test_mamba2_ops + test_mamba2_dt_floor +
test_nemotron_offline + test_nemotron_c3_metrics  rc=0
```

合成 256-vs-128 对比（同输入、同 state）：

```text
y max abs diff    0.0078125   (bf16)
state max abs diff 4.89e-06
```

## 边界

- 这是 **chunk_scan 单点优化**；MoE、conv host、attention 没有动。
- 256 合并会改变 chunk 边界的浮点累加顺序；因此只在不需要 intermediate states 时启用。
- C4 8 路长上下文仍未达标（2K/4K/8K×8 = 79.2/48.7/27.2 tok/s），不能因为单流 TTFT
  改善就改 `servable`。
- 原始证据：`/tmp/chunk-scan-prof`、`/tmp/chunk-scan-prof-opt2`、
  `/tmp/chunk-scan-msprof`、`/tmp/nemotron-c4-4k-after`、`/tmp/nemotron-c4-8k-after`、
  `/tmp/nemotron-accept/phase-long/`；汇总见
  [`nemotron-chunk-scan-opt-20261202.json`](nemotron-chunk-scan-opt-20261202.json)。

## persistent scan 否决（2026-12-03）

尝试把整个 scan 做成一个跨 chunk 常驻的 kernel，实测否决，生产维持 t128 full + t256 torch。

**设计**：grid `2*h`（每 block = 一个 head × P 的一半），state 以双区 `[16,128]` 常驻 UB，
state 相关的 GM↔UB/L1 拷贝全部走 `dual_copy`（本后端非 dual 的 L0C→UB 只落一个 AIV，
见下），一次 launch 连续消费 K=8 个 t=256 chunk，chunk 之间 state 不出片。

**数值**（对照 `TILEINFER_SCAN_FULL=0` 的 torch 路径，阈值 y ≤8e-3/≤2e-4、state ≤5e-3/≤2e-4）：

```text
nc=1 t=128   y max 7.812e-03 mean 1.599e-04   state max 2.587e-03 mean 1.247e-04
nc=1 t=256   y max 7.812e-03 mean 1.649e-04   state max 2.631e-03 mean 1.260e-04
nc=2 t=256   y max 7.812e-03 mean 1.767e-04   state max 2.533e-03 mean 1.355e-04
nc=4 t=256   y max 7.812e-03 mean 1.651e-04   state max 2.892e-03 mean 1.301e-04
nc=8 t=256   y max 7.812e-03 mean 1.732e-04   state max 3.977e-03 mean 1.351e-04
```

全部 finite，y 的 7.81e-3 贴着界但成立（bf16 `xdt`/`G` 决定），nc=8 的逐 chunk y 与
prefix state 同样在界内。所以否决不是数值原因。

**性能**（单序列 8K = 32×256，独立进程各 3 次取中位）：

| 路径 | 8K 单序列 | 拆分 |
|---|---:|---|
| persistent（K=8/launch，4 launch） | **8.30 ms** | 内核 7.18 ms + host prep/post 1.33 ms |
| torch 扫描（32×256） | **7.50 ms** | — |

即 **慢 10.8%**；内核本身 1.80 ms/launch，也已经不比 32 个 torch chunk 快。

**原因**：persistent 只省掉 state 的 HBM 往返——每 layer 约 2 MB，折算 ~2 µs；而每个
chunk 仍是 8 band × 3 GEMM = 24 次 GEMM，计算量一字未减。scan 是 GEMM 计算主导，
不是发射/搬运主导，常驻 state 这条路上限就在这里。

**结论**：不保留。内核原型与基准脚本归档在 `/tmp/scan_persistent_v1_1_archive.py`、
`/tmp/test_persist2h.py`、`/tmp/bench_one.py`，仓库内无残留（`mamba2.py` 接线已回退）。

**两条可复用结论**：

1. 非 dual 的 `T.copy(acc L0C → UB)` 在本后端不可用：会 lower 成
   `asc_copy_l0c2ub(..., asc_dual_dst_mode(0))`，只写进一个 AIV 的 UB，读出来是随机
   NaN/inf。任何要把累加器搬回 UB 的 kernel 必须用 `dual_copy` + 双区布局。
2. 本机 UB 实际可用量高于此前 Z3 报错里的 **126,012 B**：生产 `scan_full`
   实测占用约 181 KB 仍正常。**不要把 126,012 当硬上限**写进预算判断。
   （2026-12-04 更正：181 KB 也不是上限，见文末「容量天花板」一节。）

## 多 chunk 批量化（2026-12-03，已落地）

### 动机

`_chunk_output` 是一次 host 编排 + 一串小 kernel：每次调用有约 **150 µs** 的固定开销，与
chunk 里的 token 数基本无关。8K prefill 是 32 个 256-token chunk × 23 层 = **736 次调用**，
每次调用内部约 **38 个 kernel** 且全部串行依赖（decay 矩阵 → 对角 GEMM → state → read-out）。
并发一上来（8 路 8K/4K），这批固定开销直接压在 scan 的墙钟上，而每次 chunk 的算术量是定的。

### 做法

- 把**同序列、物理相邻、等长**的 chunk 叠到前导 batch 维，一次 `_chunks_output` 消费 nc 个
  （nc ≤ 4，`_scan_batch_width` 按 `[h,nc,t,t]` fp32 与 600 MiB 预算做**纯形状算术**，不查 device）。
- G、decay、y_diag、epilogue 全部按 nc 批量：`einsum("btgn,bsgn->bgts")` 一次出 `[nc,G,T,T]`，
  对角 GEMM 变成 `[nc*h, t, t]` 的 `bmm`，y_off 的 `[nc,G,1,T,N] × [nc,G,rep,N,P]` 一次 matmul。
- state 是唯一跨 chunk 的依赖，用 **nc 步标量递推**：`s <- s * exp(dA_end) + b_k`，
  `prefix[k]` 必须是 chunk k **之前**的 state（取 chunk k 之后的 state 会把每个 off-diagonal
  块整体错一个 chunk，数值看起来"基本对"但语义全错）。不要用累计乘积相除：nc 个 chunk 的
  `exp(dA_end)` 连乘会下溢（e^-152），除法直接把 state 丢掉；nc ≤ 4 时这个循环就是四次 matmul，
  不是瓶颈。
- 回退：`z is not None`、`return_intermediate_states=True`、t < 192、相邻 chunk 长度不等，
  任一命中就走原串行路径；t = 128 仍走整 chunk 融合核（一发即一个 chunk，批量没有意义）。

### 实测

并发 8 路（card 3，device timing，**同日同机配对 A/B，n=3 交错**；机器上有
`dsv4-serve`/`dsv4-generate` 间歇占卡，绝对值不可与历史窗口的 4K×8 64.4 / 8K×8 39.8 比）：

| 场景 | off | on | delta | scan off → on | scan delta |
|---|---:|---:|---:|---:|---:|
| conc8 8K | 36.83 tok/s | **40.41 tok/s** | **+9.7%** | 2352 → 1845 ms | **−21.6%** |
| conc8 4K | 58.26 tok/s | **61.46 tok/s** | **+5.5%** | 1273 → 988 ms | **−22.3%** |

8K 的逐次区间 off 35.7–37.5 / on 39.7–40.8 不重叠，不是均值抬升；4K 的批量命中率 **78.9%**
（残 chunk 与不等长的尾部走串行，属预期）。

单请求长上下文（prefill，eager）：

| 场景 | TTFT off → on | delta | scan delta |
|---|---:|---:|---:|
| 32K, b2048 | 2.659 → **2.313 s** | **−13.0%** | −28~−29.5% |
| 32K, b16384 | 2.484 → **2.199 s** | **−11.5%** | −28~−29.5% |
| 128K, b2048 | 12.662 → **11.379 s** | **−10.1%** | −28~−29.5% |
| 128K, b16384 | 12.326 → **11.259 s** | **−8.7%** | −28~−29.5% |

长上下文命中率 **97–99%**：单个长序列几乎全是满 256-token chunk，未命中的只有首尾残 chunk；
峰值 HBM 不变。收益随批处理 chunk 数增大而衰减（128K b16384 只剩 −8.7%），因为此时 scan
占 TTFT 的比例被 MoE/attention 摊薄，且残 chunk 比例相对上升。

### 正确性

批量只是把同一批算子换到前导 batch 维，逐 chunk 算术与算子顺序都没变，因此要求**逐位一致**：
`tests/test_mamba2_scan_batch_device.py` 7 个用例，对 y 与 state 都断 `torch.equal`（不是
`allclose`），并显式钉住三个必须回退的条件（长度不等、z 门、`return_intermediate_states`）。
四文件 pytest **123 passed**。

### 开关与回退条件

- 开关：`TILEINFER_SCAN_BATCH`，**默认开**，`=0` 关闭；`TILEINFER_SCAN_BATCH_NC` 控制上限
  （默认 4；nc=8 实测带宽受限更慢，不建议放开）。每次调用读取，不在 import 时固化，
  便于服务和测试里随时切换。
- 回退条件：数值不再逐位一致、UB/HBM 预算变化（含其它模型改 `h/t` 后守卫把 nc 降到 1）、
  或者并发形态变成"大量短 chunk"（命中率低、固定开销本来就不占主导）。真出问题整条关掉
  `TILEINFER_SCAN_BATCH=0` 即回到串行，不需要改代码。

### 教训：第一版被自写守卫污染

第一版守卫用 `torch.npu.mem_get_info()` 查可用显存来决定 nc，单次约 **1.1 ms**，还与流同步，
比批量本身省下的时间还多；A/B 因此误判为 **−12.4%**，方向都反了。改成只按形状算字节数
（纯算术、不查 device、不同步）之后，同口径翻案为 **+9.7%**。结论：A/B harness 里任何
per-call 的 device 查询都可能把符号翻过来；守卫必须是纯算术，验证时也要先确认守卫本身
不在被测时间片里。

## 同日否决的七个方向（2026-12-03）

1. **persistent（state 常驻片上）**：数值成立（y max 7.8e-3，全部 finite），但 8K 单序列
   **8.30 vs 7.50 ms，慢 10.8%**；只省 state 的 HBM 往返（每 layer ~2 MB，折算 ~2 µs），
   每 chunk 仍是 8 band × 3 GEMM = 24 次 GEMM，计算量一字未减。否：scan 是 GEMM 主导，
   不是发射/搬运主导，这条路的上限就在这里。
2. **decay 因式分解**：fp32 等价误差 7.15e-6，但真实权重下 **7.9% 的头 range>76 溢出**
   （23 层只有 2 层全部头可用）；性能 0.218 vs 0.223 ms（≈1.00），因为向量算子耗时与元素数
   弱相关（0.52M 元素 mask 8.1 µs vs 4.2M 元素 mul 9.9 µs）。否：数值不安全且没有收益。
3. **t=256 全融合 kernel**：268.7 / 277.8 vs 258.5 ms（旧口径，A/B 同 harness），UB 容量
   迫使 band 缩到 16 行，融合省下的 launch 又被变差的 GEMM 形状吃掉。否。
4. **NPU graph 捕获**：逐位一致、命中 5014 次，但 8K **+0.90%**、4K **−1.2%**，scan 反升
   10.6%；replay 只省 host 入队（211 → 16 µs），**device 时间不变**（241.7 vs 239.8 µs），
   还多付一层 staging 拷贝。否：收益在 host 侧，而 scan 的墙钟在 device。
5. **多 chunk 批量第一版**：被自写的 `mem_get_info()` 守卫（1.1 ms/次）污染，误判 −12.4%。
   否掉的是那一版**实现**，不是方向——换成静态守卫后翻案 +9.7%，已落地（见上一节）。
6. **chunk 512（`TILEINFER_SCAN_MAX_CHUNK=512`）**：conc8 +2~5%，但 128K b16384 的 TTFT
   **+3%**，长上下文回退幅度大于并发收益。否：**默认保持 256**。
7. **t=256 整块融合（decay 链融进 GEMM 操作数）**：字节台账里每 256-chunk 搬 **274.6 MB**，
   其中 `[H,T,T]` fp32 的 decay 面 **170.0004 MB = 61.90%**（diff 16.9083 + mask 33.5544 +
   exp 33.5544 + mul_ 50.3316 + g_all 18.8744 + bmm 读 16.7772，MB；此桶按严格口径：含产生
   decayed 操作数的 `[H,T,T]` 流量与 bmm 的 A 操作数读，不含 `g_group` einsum 产生者
   （4.1943 MB）与 bmm 的 xdt 读 / y_diag 写（8.3886 MB）；宽口径为 182.5833 MB = 66.48%）；
   把这段留在 UB 后同一 chunk 只剩 **18.0 MB（15.2×）**。核本来就在仓库里，被 `supported()`
   的 `t == 128` 挡住；当时以为拦住它的是 UB 容量
   （bm=32 需 205.1 KB > 实测可用 181 KB）——**此判断已于 2026-12-04 被推翻，见文末
   「容量天花板」一节**，不是算法。三档 e2e（8×8192 = 5888 chunk，device
   event）：批量+torch **1.15 s**、关批量+torch **1.58 s**、关批量+融合 **1.24 s** → 融合
   **1.274×**、批量 **1.379×**，两者互斥，按替换落地**净亏 8%**。只快 1.27× 是掉进**延迟受限**
   （18.0 MB / 142.6 µs = **126 GB/s**）：`cube_core_num=28`，64 block / 28 core = 2.29 wave
   被量化成 3 wave，波效率 **76%**、杠杆上限 **1.31×**（per-wave 恒定 46.7–47.7 µs）。消融：
   向量链边际成本 ≈0（每行 4→2/1，109.4/109.3/109.3 µs 不变），删 3 个 GEMM −12%、三角跳过
   −5%；拟合 `T(bm) = nb·(3.9 + 0.303·bm)` → 每 band 约 **3.9 µs 串行环**（约 6 个 2 µs 级
   DMA/dual_copy/GEMM 无重叠）。band 并行算过即否（1024 block / 28 = 37 wave，加 prologue 与
   跨 block state 归约 ≥200 µs）。唯一实测改进 bm 16→32（一行常量）145.3 → **109.2 µs
   （1.331×，−24.8%）**，y 逐位相同、state 差 1 个 fp32 ulp，但叠加操作数构造（约 68 µs）后
   177 vs 195 µs/chunk 只有 **1.10×**，还要放弃逐位一致 —— 不落地。否：**融合路线到此为止**，
   剩余理论空间 1.5–1.7× 需要拆 head 维（GEMM 的 N 降到 32）或做异构 grid + 跨 block state
   归约，已不是手术级改动。

### 两个 TileLang 后端坑（2026-12-03 实测）

1. **`T.serial` 里套 `T.SimdVF`/`T.SimtVF` 做多子带暂存不可用**：`gsub=bm`（单子带）时 y/state 与
   基线逐位相同；`gsub < bm`（nsub≥2）y 立刻变成未初始化位型（如 **2.099e18**），而 state 仍
   逐位正确。疑似缺 barrier，而 `T.sync_threads` 在本后端不可用。凡是需要子带暂存的写法，都要
   先做 nsub=1 对照再谈性能。
2. **`T.dual_copy` 要求 2:1 的轴向比**，1:1 直接 check fail；GM↔UB 的普通 `T.copy` 是安全的
   （只有 L0C→UB 非 dual 才坏，见上文 persistent 一节）。

**顺带记（UB 预算口径）**：该 build 的 shared 上限实测 **145,404 B**，与生产 `scan_full` 能跑到
的约 181 KB 不是同一口径；做 UB 预算要按具体 build 实测，不要用单一常数。

## 更正：181 KB 不是容量天花板（2026-12-04 实测）

这一条推翻上文第 7 条里「bm=32 需 205.1 KB > 实测可用 181 KB，所以装不下」的判断。错因是
把一个**单次生产实测值**当成了硬件约束，然后它被三轮设计反复引用。

**实测（未改动的 t=256 基线，仅放宽 `supported()` 的 `t == 128`）**：

- 朴素 tile 和 **209,992 B = 205.07 KiB**，而它**编译通过**；
- 从生成的 CCE 源码读出的**最高 UB 偏移 220,608 B = 215.4 KiB**；该值为静态偏移上界，
  未验证运行时峰值；
- 已知失败档：`dyn_ubuf_bytes = 239,872 B` 时 `EE1017`。

→ 真实阈值区间为 **(220,608, 239,872] B**；物理值 `ub_size = 253,952 B`
（`Ascend950PR_9579.ini:58`）。

**两条编译器行为，决定了预算该怎么算**：

1. 会做**死区间复用**：`gbf` 的基址落在 `st` 的区间内（32,768–65,536），因为两者生命周期
   不交叠；
2. 会生成源码里**不存在的临时缓冲**：`ascend_nd2nz_scatter<32,256>` 等各带一对 staging。

所以**「把所有 tile 大小相加」不能作为容量判据**，必须按编译后的实测偏移来判。
`145,404 B` 仍作为**某个 build 的池上限**成立，但它不是硬件约束。

**连带影响**：既然 205.1 KB 从未撞到上限，"必须砍掉 `gf`（衰减与类型转换融合）/ 折半 `st`
才能腾出双缓冲空间"这个动机不成立；那两项是方案里数值风险最高的改造，应直接从方案中删除，
只保留零语义风险的改动（删死代码、拆别名、版本化）。

### 双缓冲真正撞的墙：Z3 调度池只有 71,676 B（同日实测）

四档编译探针（t=256，每档编译 + 一次最小 run）：

| 变体 | 朴素 tile 和 | 编译 | 启动 `dyn_ubuf_bytes` | 能跑 |
|---|---:|---|---:|---|
| P0 现基线 | 209,992 | OK | **220,736** | ✅ |
| + `cb` 拆别名 | 218,184 | OK | 229,888 | ❌ EE1017 |
| + 拆别名 + `gbf`×2 | 234,560 | OK | 229,888 | ❌ EE1017 |
| + `gf`×2 | 267,328 | ❌ Z3 失败 | — | — |

→ 启动上限落在 **(220,736, 229,888] B**，基线自己吃掉 220.7 KiB，**余量 ≤9,152 B**。
报错原文说的是"**动态 UB + 静态 kernel shared 之和**"超限，所以物理 `ub_size = 253,952 B`
不是判据。

**关键**：一旦启用 `T.Pipelined`/`T.Persistent` 多缓冲，Z3 接管调度，池预算从 220.7 KB
掉到 **71,676 B**：

> `Z3 loop scheduling failed: scope "shared" capacity 71676 is insufficient for minimum
> buffer usage 89280. Try using T.annotate_unlimit_memory("shared") or reduce buffer sizes.`

**这才是往年"双缓冲必崩""234 KB 超限"的真因**，与 181 KB 无关；`126,012` / `145,404` 也是
同一族的 build 池值。逃生口是报错自带的 `T.annotate_unlimit_memory("shared")`
（`annotations.py:165`），取消该 scope 的容量约束，之后由启动上限（≈220.7 KB）把关——但它撤掉了
编译期安全网，必须逐位验证数值，静默越界比 `EE1017` 危险。

**可用的容量探针**：dump 源码里的"最高偏移 + 128 B" = `dyn_ubuf_bytes`（229,760→229,888、
238,976→239,104 两档校准一致）。本 build 拿不到 `artifact`、也没有 `dyn_ubuf_bytes` 字段，
所以这是唯一不靠撞报错就能估容量的办法。

**加大行块（bm 32→64/128）在 t=256 上不可行**（同日实测，只改 `bm` 一行）：

| bm | 朴素和 | 编译后 | 结果 |
|---:|---:|---:|---|
| 32 | 209,992 | 220,672 | ✅ 127.4 µs |
| 64 | 285,832 | **306,752** | ❌ EE1017，超上限 33%（76,864 B） |
| 128 | — | 468,352 | ❌ 且 `shared.l0a` 需 114,688 > 硬件 65,536（1.75×）、L0B 81,920 > 65,536 |

注意：PLAN 里"bm=64 需 178,248 B"那一档含三处结构改动（消 `gf`、C/B 直落 L1、state 半块化），
**不是纯 bm 改动**。上线档 t=128 的 bm=64 只差 **10,048 B**（239,936 vs ~229,888），但
`scan_full` 只在 `t == 128` 生效（生产块长 256，仅尾部残块命中），收益面太窄，不做。

### 双缓冲路线终局：四档实测全负（2026-12-04）

干净窗口（三卡 `No running processes`、util 0%，5 轮 × 20 次交错取中位数，逐轮偏差 ≤0.5%）：

| 变体 | 逐位一致 | `dyn_ubuf_bytes` | 墙钟 | 相对基线 |
|---|---|---:|---:|---:|
| 基线（t=256，bm=32） | — | 220,672 | 127.0 µs | — |
| `xdt` 按 band 流式化 | ✅ | **192,000**（−28,672，与预测一致） | 129.0 µs | **+1.57%** |
| ＋`gbf` 双版本 ＋ `unlimit_memory` | ✅ | 198,144 | 126.7 µs | −0.08%（**惰性**） |
| ＋`T.Pipelined(num_stages=2)` | ✅ | 193,024 | 132.7 µs | **+4.12%** |

- **只加版本号、循环仍是 `T.serial` = 什么都没发生**：编译器只把缓冲加宽，不产生流水。
- 换成 `T.Pipelined` 后确实流水，但**更慢 4.12%**（逐轮 +3.59…+4.53%）。
- 三个变体数值全部逐位相同、无 race——**不是实现错误，是假设不成立**。

**归因**：关键路径不是"跨迭代等下一块 DMA"，而是**同一次迭代内部的串行链**：
`gbf → GEMM1 → yh`、`GEMM2 → oh`、`GEMM3 → sttmp → stadd +=`。三条 GEMM **共用同一对
L0C 缓冲 `acc` / `accs`**，被复用强制串行；`stadd` 是真正的跨迭代累加依赖，不可版本化。
跨迭代能隐藏的那点 DMA，补不上流水新引入的同步开销。

**副产品（重要）**：t=256 融合核的数值首次验证通过——走生产入口
`mamba_chunk_scan_combined_varlen(chunk_size=256)` 对 torch 链参照：
`max_abs y = 1.562e-02`（门 5e-2）、`max_abs state = 3.123e-03`（门 1e-2），全部 finite。
所以"t=256 能不能算对"不再是未知数；它只是**不比现状快**（127 µs ＋ 操作数构造约 68 µs ≈ 195 µs，
与"批量＋torch"持平）。

**判定：融合路线关闭。** 剩余唯一未试的是给 L0C 的 `acc`/`accs` 加版本，让三条独立 GEMM
真正重叠——但天花板仍是网格锁死的 1.31×，投入产出比不成立，不做。

## 并行扫描（重写结合律）否决：串行依赖成本 ≈ 2%（2026-12-04 实测）

跨块递推 `state_i = a_i ⊙ state_{i−1} + b_i` 理论可改为前缀合成（仿射扫描），但实测没有空间。
最干净的对照是**固定工作量、只改串行深度**（8192 token、chunk 256、总块数恒为 32，把序列切成
1/2/4/8 条 → 串行深度 32/16/8/4）：

| 序列数 | 串行深度 | 总时长 |
|---:|---:|---:|
| 1 | 32 | 6.384 ms |
| 2 | 16 | 6.371 ms |
| 4 | 8 | 6.348 ms |
| 8 | 4 | 6.367 ms |

散布 0.6%，且**链更浅并不更快**。配合 `batch=1` 时设备已 **97.7% 忙**（内核 6,161.9 µs
对 event 跨度 6,308.8 µs，全程空隙仅 147 µs）→ **串行链最多值 2%，即并行扫描的收益上限**。

**一处必须纠正的口径**：`nb·3.9 + 0.303·t` 里的 3.9 µs 是**核内每个 32-token band** 的串行环
拟合值，不是跨块成本；实测每块墙钟 193–251 µs，是它的 5–6 倍。拿它论证跨块结论是错的。

**另一条生产事实**：`scan_full.supported()` 只接受 `t == 128`，而 `_MAX_SCAN_CHUNK=256`
把生产的 128 合并成 256 → **融合核在生产路径上从未运行**；强制 `max_chunk=128` 让它生效，
端到端反而慢 1.55×（1512 vs 979 ns/token）。

**内核里真正的成本分布**（chunk 256、batch 1、32 块）：GEMM 仅 **31.3%**，逐元素/搬运占 **65%**
（`Mul` 1473 µs、`Sub` 457、`Add` 391、`RepeatInterleave` 364、`Transpose` 374、`Cast` 252…）。
所以这块 kernel 的空间在**减少 HBM 往返与 launch 数**，不在并行度：
`masked_fill → exp → mul_` 三趟合一可省约 24% 字节；`RepeatInterleave`（纯 `[G,T,T]→[H,T,T]`
广播，45 µs × 8）改成带 group stride 的 bmm 直读可省掉整块 16.8 MB 拷贝。两者都逐位一致。
但需注意量级：整个 scan 内核只占墙钟约 2%，即使 1.5× 也只省约 40 ms。

**三个容易混淆的 t=256 数字，各自是什么量**（引用前先对号）：

| 数字 | 含义 |
|---:|---|
| 108.8 µs | 拟合模型的**每 head 串行时间**（`nb·3.9 + 0.303·t`），不是墙钟 |
| 142.6 µs | 笔记里的 **per-chunk 墙钟**（47.5 µs/block × 3 wave；或 18.0 MB / 126 GB/s） |
| 127.0 µs | 2026-12-04 空卡窗口实测的 **per-chunk 墙钟**（含 host launch） |

后两者可比（127.0 比 142.6 低 11%，来自干净窗口与构建差异）；108.8 不能与墙钟直接比。
计时口径：5 轮 × 每轮每变体 20 次取中位数，轮内成块交替（A 连测 20 次再 B），正式计时前各预热 3 次。
