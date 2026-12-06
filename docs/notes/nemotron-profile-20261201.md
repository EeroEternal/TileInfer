# Nemotron 3.5：观测、归因与优化方案

日期：2026-12-01
状态：**优化 A′（load-time pretranspose）已实现；C2（2 prompt、48/48）、C3 图矩阵、
C4 单流/短输入 8 并发已复测；needle 修复后长上下文 9/9；C4 多并发长上下文仍有缺口，
已做 prefill phase 归因。**

范围：单卡、TP=1、bf16、真实权重、`servable=false` 的 candidate bring-up；本轮不涉及
TP>1、MTP 性能、262K 或生产验收转正。

---

## 1. 口径与边界（T0）

### 1.1 C4 走哪条分支

`docs/acceptance.md` §2.1 先问“有没有基线”：

- 本仓库已记录：厂商 Mamba2 prefill convolution 在目标几何返回全零，SSD Triton kernel
  在 Ascend 上构建失败；因此厂商路径不能作为正确基线。
- 当前 candidate 是唯一已跑通 C1/C2/C3 的路径，所以本轮按**无基线分支**：
  绝对 TTFT/TPOT/吞吐 + 与参考实现一致性，而不是硬拼一个厂商比值。
- 绝对参考沿用 C4 记录中的 A 口径：TPOT p50 ≤100 ms、8 并发 ≥80 tok/s、
  4K TTFT ≤1.5 s、8K TTFT ≤3 s、C3 fallback=0、C2 rank 通过。
- 这是 `§2.1` 的绝对口径，不新定通用 C4 相对门；[`docs/acceptance.md`](../acceptance.md)
  未改。
- 如果后续确认厂商存在“可跑但降级”的路径，C4 应改走“对降级路径 >1.00 且 fallback=0”的
  相对分支；本轮不预设。

> 8 并发 80 tok/s 与 TPOT 100 ms 是自洽的：8 / 0.100 = 80。旧记录里的 100 tok/s
> 在 100 ms TPOT 下不可能达到，已在本轮修正为 80。

### 1.2 配置层

不新增配置层，也不改 vLLM 源码。启动参数（`max-num-seqs`、`max-num-batched-tokens`、
`gpu-memory-utilization`、图开关、chunked prefill）属于 vLLM/vllm-ascend 的 launch
参数；TileInfer 只记录推荐值，不执行配置。若要落数据，放
`manifest.support.runtime` / `plan.instrumentation.runtime_profile`，不新增 provider/seam。

### 1.3 系统层与算子层

- **系统层**：图捕获、chunked prefill、PD、通信 overlap、调度。
- **算子层**：MoE/Mamba2/attention 的 layout、融合、kernel。
- 本轮归因和方案都落在**算子层 provider**；系统层只在 C3 验证时出现，不把融合算子
  误称为“系统层”。

### 1.4 candidate

candidate 允许显式 bring-up 测量，不允许 default/servable/对外声明。它不阻塞本轮
profile，只阻塞最终转正；本轮没有手改 `servable`。

---

## 2. 新增观测点（T1）

### 2.1 通用 phase timer

新增 [`tileinfer/observ/phase.py`](../../tileinfer/observ/phase.py)：

- `TILEINFER_PHASE_TIMING=host|device|both`，默认关闭；
- `TILEINFER_PHASE_PATH` 指定 JSON 输出，默认 `/tmp/tileinfer-phase.json`；
- `SIGUSR2` = **dump 当前窗口后 reset**。dump 在 daemon 线程里做，信号处理器只 set
  event，避免在信号上下文里 synchronize NPU；
- 记录 host 时间和 NPU event 时间，输出 `calls / total_ms / mean_ms / p50_ms / max_ms`；
- 还有 `steps.decode / steps.prefill` 计数；本轮在 eager 下由
  `Scheduler.schedule` 包装补充，decode 场景验证到 **32 个 decode step**，与 32 个
  output token 对齐；`prefill` 计数可能包含 scheduler-only step，不用于 per-step 除数。
- 名称是能力/阶段名（`moe.*`、`mamba2.*`），不是模型名；模型侧只决定“看哪些 scope”。

接线：

- [`tileinfer/bridge/install.py`](../../tileinfer/bridge/install.py) 读取 env 并
  `phase.configure()`；
- [`tileinfer/bridge/seams.py`](../../tileinfer/bridge/seams.py) 在 scheduler / runner
  上计 step；
- [`moe.py`](../../tileinfer/providers/capability/moe.py)：
  `moe.fused_experts`、`moe.weight_layout`、`moe.route`、`moe.gather`、
  `moe.gmm_gate_up`、`moe.act`、`moe.gmm_down`、`moe.combine`、`moe.shared`；
- [`mamba2.py`](../../tileinfer/providers/capability/state/mamba2.py)：
  `mamba2.conv_prefill`、`mamba2.conv_decode`、`mamba2.chunk_scan`、
  `mamba2.state_update`。

### 2.2 测量工具

新增 [`tools/nemotron/profile_c4.py`](../../tools/nemotron/profile_c4.py)：

- 启动一个 bring-up server，warmup 后发 `SIGUSR2` 清窗口，只跑一个场景；
- `decode`：1-token prompt、32 output；
- `prefill4k` / `prefill8k`：精确 token 数的 prompt、1 output；
- `conc8`：8 并发、32 output；
- 用 OpenAI `usage.completion_tokens` 计数，不再用 `text.split()` 估算；
- `--timing off` 是不插桩的 control，用来测插桩开销和拿干净 TTFT；
- profile 默认 `--enforce-eager`：device event 不能和图捕获混在一起；C3 另测。

### 2.3 插桩开销

4K prefill 的 control：**1.330 s**；同场景 device timing：**1.622 s**，约 **+0.292 s
（+22%）**。因此：

- decode TPOT 用插桩数据是安全的（见下，和旧 C4 差 1.2%）；
- prefill TTFT 的绝对值用 `--timing off` 的 1.330 s / 1.781 s，不用 1.622 s；
- 插桩只用于**相对归因**，不作为 C4 绝对值。

---

## 3. 基线有效性（T2）

旧 C4 记录：4K conc1 TPOT **167.4 ms**、吞吐 5.44 tok/s；8 并发 TPOT p50 **180.0 ms**、
聚合 41.9 tok/s。

本轮同机、同模型、同 candidate、同 32-token 输出：

| 场景 | 本轮 | 旧记录 | 判断 |
|---|---:|---:|---|
| 单流 TPOT | 165.45 ms | 167.4 ms | 差 1.2%，可复用 |
| 8 并发 TPOT p50 | 178.04 ms | 180.0 ms | 差 1.1%，可复用 |
| 8 并发聚合 | 39.93 tok/s | 41.9 tok/s | 差 4.7%，输出 token/停止条件不同，方向一致 |

结论：**旧 C4 的 TPOT 基线有效，不重跑基线。** 只有下面任一情况才重跑：

1. 发现 token 计数/停止条件/环境不一致；
2. 需要和某个改动做严格同窗口 A/B；
3. 共享机器状态明显变化。

本轮输出都由 `usage` 给出，没有早停；旧记录里的 decode counter 是 shutdown 快照，
不用于本轮。

---

## 4. 实测指标（T3）

### 4.1 端到端

| 场景 | TTFT | TPOT | 吞吐 | 备注 |
|---|---:|---:|---:|---|
| 单流 1-token prompt, 32 out | 0.254 s | **165.45 ms** | 5.94 tok/s | 插桩；32 步 |
| 8 并发 short prompt, 32 out | 0.889 s p50 | **178.04 ms p50** | **39.93 tok/s** | 插桩；墙钟 6.41 s |
| 4K prompt, 1 out | **1.330 s** | — | — | `--timing off` |
| 8K prompt, 1 out | **1.781 s** | — | — | `--timing off` |
| 4K prompt, 1 out（插桩） | 1.622 s | — | — | 仅用于归因 |

对 A 口径（**优化前**）：

- 4K TTFT 1.330 s ≤1.5 s：**通过**；
- 8K TTFT 1.781 s ≤3 s：**通过**；
- 单流 TPOT 165.45 ms >100 ms：**不通过**；
- 8 并发 TPOT 178.04 ms >100 ms，聚合 39.93 <80 tok/s：**不通过**。

所以优化前 C4 的阻塞项非常明确：**decode 的 MoE 权重布局**，不是 prefill，也不是
Mamba2 decode。

### 4.2 Decode 归因（单流，32 步）

| scope | 每步 | 占 TPOT |
|---|---:|---:|
| `moe.fused_experts` | 157.74 ms | 95.3% |
| `moe.weight_layout` | **153.80 ms** | **93.0%** |
| `moe.gmm_gate_up` | 1.19 ms | 0.7% |
| `moe.gmm_down` | 1.14 ms | 0.7% |
| `mamba2.state_update` | 1.63 ms | 1.0% |
| `mamba2.conv_decode` | 2.01 ms | 1.2% |
| 其余/未归因 | ~3.8 ms | ~2.3% |

`moe.weight_layout` 的调用次数是 `736 = 23 层 × 32 步`，每层每次 **6.687 ms**，
23 层就是 **153.8 ms/步**。这不是“MoE 计算慢”，而是**每步把全部专家权重转置并复制**。

### 4.3 8 并发归因（32 步 + 1 个 batch prefill）

| scope | 每步 | 占 TPOT |
|---|---:|---:|
| `moe.fused_experts` | 167.24 ms | 93.9% |
| `moe.weight_layout` | **154.75 ms** | **86.9%** |
| `moe.gmm_gate_up` + `moe.gmm_down` | 9.73 ms | 5.5% |
| Mamba2 decode | ~7.5 ms | 4.2% |
| 其余/未归因 | ~3.5 ms | ~2.0% |

结论相同：并发从 1 到 8，`weight_layout` 几乎不变，仍是每层全量转置。

### 4.4 4K Prefill 归因（插桩 1.622 s）

| scope | total | 占 TTFT |
|---|---:|---:|
| `mamba2.chunk_scan` | 896.4 ms | 55.3% |
| `moe.fused_experts` | 449.8 ms | 27.7% |
| `moe.weight_layout` | **316.8 ms** | **19.5%** |
| `mamba2.conv_prefill` | 149.2 ms | 9.2% |
| 其余/未归因 | ~127 ms | 7.8% |

4K prefill 是“Mamba2 chunk scan + MoE 全量转置”两座山；但 control TTFT 1.330 s 已经
过 A 的 1.5 s，8K 1.781 s 也过 3 s，所以本轮**不先动 Mamba2 kernel**。

### 4.5 权重搬运算术

单层：

- `w1`: `128 × 1856 × 2688 × 2 B = 1.189 GiB`
- `w2`: 同上
- 两层合计 `2.379 GiB`

23 层合计 **54.7 GiB**；一次 transpose+contiguous 还要读+写，所以每步搬运约
**109.4 GiB**。153.8 ms 对应约 **711 GiB/s ≈ 764 GB/s**，已经是带宽受限，不是
launch 受限。

### 4.6 关键 microbench

在真实形状 `E=128, I=1856, H=2688`、6 个 token、bf16 上：

| weight | 时间 | 输出 |
|---|---:|---|
| `w.transpose(1,2).contiguous()` | 0.030 ms | 基准 |
| `w.transpose(1,2)`（非连续 view） | **0.034 ms** | **与 contiguous 逐位相同** |

`npu_grouped_matmul` **接受非连续转置 view**，且没有变慢。这说明当前 provider 里的
`.contiguous()` 很可能是不必要的；它不是“厂商 op 的限制”，而是我们自己的布局选择。

> 这是组件 microbench，不等于整模型 A/B。整模型结果见 §5.2：eager 下 view 正确且快，
> 最终仍选择 **load 时一次性 pretranspose**，把布局转换移出稳态。早先看到的 ACL graph
> NaN/空输出不是 view 本身造成的，根因是图捕获后 Mamba2 state cache 未清零；见 §5.3。

---

## 5. 实现与复测（T4）

### 5.1 从每步 view 改为 load-time pretranspose

先按最小改动实现过“每步直接传转置 view”：eager 正确且快（见 §5.2 的 A/B 行）。
最终 A′ 把这次布局转换移到加载期，稳态不再读写全部 expert 权重：

1. bridge 在 `AscendUnquantizedFusedMoEMethod.process_weights_after_loading` 里，对
   non-gated expert 层做**一次性**布局转换：
   - `w13_weight`: `[E, I, H] -> [E, H, I]`（contiguous）
   - `w2_weight`: `[E, H, I] -> [E, I, H]`（contiguous）
2. 在 layer 上打 `_tileinfer_pretransposed`，`fused_experts` 收到
   `weights_transposed=True`，grouped 路径直接使用这两个矩阵，不再做任何 transpose/copy；
3. 旧存储逐层释放，稳态不增加 HBM；峰值只多一层的旧+新矩阵，远低于卡容量；
4. 不保留运行时 layout 开关：`pretranspose` 是唯一路径。非 pretranspose 的 checkpoint
   布局仍由 loop 路径和 grouped 路径的 stride view 兼容，只用于加载失败/CPU 测试。

改动文件：

- [`tileinfer/providers/capability/moe.py`](../../tileinfer/providers/capability/moe.py)：
  `fused_experts(..., weights_transposed=...)`、grouped/loop 两条路径的布局分支；
- [`tileinfer/bridge/nemotron_moe.py`](../../tileinfer/bridge/nemotron_moe.py)：
  load 后的一次性 pretranspose 与 flag 传递。

没有改 vLLM/vllm-ascend 源码，也没有新增配置层。

### 5.2 实测结果

单卡、TP=1、bf16、真实权重，同一台 950PR（86,016 MB HBM），`servable=false`。

| 场景 | 优化前 | A′ eager（默认） | view eager（仅对照） |
|---|---:|---:|---:|
| 单流 TPOT | 165.45 ms | **36.53 ms** | 36.62 ms |
| 单流吞吐 | 5.95 tok/s | **25.95 tok/s** | 25.98 tok/s |
| 8 并发 TPOT p50 | 178.04 ms | **40.32 ms** | 41.23 ms |
| 8 并发聚合 | 39.93 tok/s | **168.58 tok/s** | 168.10 tok/s |
| 8 并发 TTFT p50 | 0.889 s | **0.266 s** | 0.243 s |
| 4K TTFT | 1.330 s | **0.558 s** | 0.551 s |
| 8K TTFT | 1.781 s | **1.145 s** | — |

C3（graph）单独验证：

| 指标 | 结果 |
|---|---|
| `capture_calls` / `captured_graphs` | 1 / **8**（PIECEWISE 4 + FULL 4） |
| `decode_graph_hits` | **84/84**（最终轮） |
| `decode_fallbacks` | **0** |
| `errors` | **0** |
| 图路径非流式输出 | `The capital of France is` → ` Paris. \nThe capital of Germany is Berlin...`，正确 |

图路径的 8 并发非流式实测：256 tokens / 0.85 s ≈ **302 tok/s**（含 32 token/请求的
prefill，不含 TTFT 分解）；比 eager 的 168.6 tok/s 更快，符合 graph 预期。

**口径说明**：

- 上表的 TPOT/吞吐仍用 eager streaming 结果；graph + streaming 在 2026-12-02 复测
  已能正常返回 `text`（冷启动 1-token 也正常），不再有“有 usage 无 text”的现象。
- C3 的 8 图、0 fallback、非流式正确输出是独立证据；streaming harness 现在也检查
  `text` 非空。
- C2 teacher-forced rank 已跑：2 个 prompt、32+16 步，48/48 top-1；见 §5.5。

### 5.3 1-token prompt / ACL graph NaN 根因

冷启动后第一个 **1-token prompt** 在 graph 模式连续返回 HTTP 400（logprobs 含 NaN），
而 2-token prompt 正常；eager 下 1-token 也正常。根因不在 MoE layout 或路由实现：

- vLLM 把 1-token prompt 直接当作 decode step 调度，不经过 prefill；
- `NPUModelRunner.capture_model()` 的 dummy forward 会在 Mamba2 的 conv/SSM cache 里
  留下非零/无效状态；首个 decode replay 读到它，hidden state 变 NaN；
- 2-token prompt 先跑 prefill，`causal_conv1d_fn` 用零 head 覆盖了 cache，所以看起来
  “只有第一个短 prompt 坏”；一旦跑过任意长 prompt，后续 1-token prompt 也恢复。

修复在 bridge 的 [`impl_table.py`](../../tileinfer/bridge/impl_table.py)：
`_install_mamba_state_zeroing()` 包装 `NPUModelRunner.capture_model`，捕获完成后把
23 层 × (conv, ssm) 共 **46** 个 state tensor 清零；此时还没有任何请求写入过状态，
不会丢真实状态。修复后冷启动第一个 `The`（1 token）直接返回正确文本。

### 5.4 归因变化

A′ 后 `moe.weight_layout` 从 **153.80 ms/步** 降到 **0.26 ms/步**
（736 次 / 32 步 = 23 层/步，单层 0.011 ms），已不再是大头。剩余单流 TPOT 39.6 ms
主要是：

| scope | 每步 |
|---|---:|
| `moe.fused_experts` | 12.25 ms |
| `mamba2.state_update` | 5.96 ms |
| `mamba2.conv_decode` | 5.51 ms |
| 其余/未归因 | ~15.9 ms |

下一轮如果还要压 TPOT，应先拆这 ~15.9 ms 的未归因部分，而不是继续动权重布局。

### 5.5 结论

A 口径的**性能门已通过**：

- TPOT 36.53 / 40.32 ms ≤100 ms；
- 8 并发 168.58 tok/s ≥80 tok/s；
- 4K 0.558 s ≤1.5 s；
- 8K 1.145 s ≤3 s；
- C3 captured=8、fallback=0。

C2 teacher-forced rank 已通过（32/32 top-1；参考 top-1 在服务 top-5 内；
max logprob delta 0.607，mean 0.043，仅诊断；证据见
[`nemotron-c2-check-20261202.json`](nemotron-c2-check-20261202.json)）；所以性能与
C1/C2/C3 证据齐了。仍是 `servable=false` 的 candidate，不把它改成
`default`/`servable`，也不对外声明“已验收”。

## 6. 未采用的备选（B–E）

### B. 备选：只转置“热专家”（本轮未采用）

当前每步把 128 个专家全部转置；decode 实际只命中 `num_tokens × top_k` 个槽位
（单流 6 个，8 并发最多 48 个）。方案：

1. 只 gather 热专家的 `w1/w2` 行，组成 `[hot, I, H]`；
2. 转置成 `[hot, H, I]`；
3. 用 hot 的 `group_list` 调 grouped matmul，再把 slot 顺序映射回去。

预期：

- 单流：搬运从 109.4 GiB 降到 ~5.1 GiB，layout ~7 ms；
- 8 并发：按 48 个热专家算 ~41 GiB，layout ~54 ms；
- 需要固定 hot 上界/填充，避免动态 shape 破坏 C3；这是 B 的主要复杂度。

B 仍然不需要新 kernel，但代码量比 A′ 大；A′ 已满足当前门，B 只保留为旧
`torch_npu`/CANN 不支持 load-time pretranspose 时的回退。

### C. 如果 B 仍不够：TileLang fused gather-transpose-GEMM

把“gather 热专家 + 转置 + grouped GEMM”融合成一个 kernel，避免中间 `[hot,H,I]`
缓冲；目标是单流/8 并发都不再受 layout 带宽限制。只有在 A/B 的实测仍不达标时才做，
不在本轮预写 kernel。

### D. Prefill Mamba2：本轮不动

- 4K 1.330 s、8K 1.781 s 已经过 A 的 TTFT 门；
- `chunk_scan` 896 ms 是 4K 的大头，但它是 launch/小算子受限，需要融合 kernel，
  成本高；
- 如果后续 TTFT 门收紧，或 A 之后 MoE 变快导致 prefill 占比更突出，再单独立项：
  先做 `torch.compile`/chunk 调度试验，最后才考虑 TileLang SSD kernel。

### E. 明确不做

- 不加配置层，不改 vLLM 源码；
- 不做 PD/通信 overlap；
- 不做 MTP 性能、TP>1、262K；
- 不在没有 profile 证据时改 attention 或 Mamba2 decode。

---

## 7. 验收与回退

本轮完成 / 未完成：

| 项 | 状态 |
|---|---|
| provider / phase 单测 | 已复跑（见 §8） |
| C2 教师强制 top-1/top-5 rank | **通过**：2 prompt、32+16 步，48/48 top-1，参考 top-1 全在服务 top-5 |
| C3 图捕获 / fallback | **通过**：captured=8、decode hits 84/84、fallback=0、errors=0 |
| C3 1/4/8 并发 × 4K/8K/32K/128K | **通过**：14 个 context×concurrency cell，全部 hits>0、fallback=0、text 非空 |
| C4 单流 / 多并发 / 4K / 8K / 2K | **绝对门部分通过**：单流/短输入过；2K×8 79.2 tok/s（<80）、4K×8 48.7、8K×8 27.2，需按支持包络判定 |
| 长上下文正确性 | **修复 needle harness 后 9/9 通过**；原 8K depth=0.9 失败是 needle 被插进代码块，见 §7.1 |
| `servable` / default / 对外声明 | 未改；仍 candidate |

### 7.1 2026-12-02 复测矩阵（新增证据）

C3 图模式，所有 cell 都由 `TILEINFER_METRICS_PATH` 计数，`hits>0`、`fallbacks=0`、
`text` 非空：

| 上下文 | c=1 | c=4 | c=8 |
|---|---:|---:|---:|
| 4K | 0.572 s / 7 hits | 1.971 s / 7 hits | 3.06 s / 31 hits（32 tok） |
| 8K | 1.015 s / 7 hits | 2.965 s / 7 hits | 5.24 s / 31 hits（32 tok） |
| 32K | 4.118 s / 7 hits | 10.972 s / 7 hits | 19.394 s / 7 hits |
| 128K | 5.203 s / 3 hits | 13.622 s / 3 hits | 24.724 s / 3 hits |

> 表内是 TTFT p50；“hits”是 decode 图命中增量。每格 fallback 都是 0，错误都是 0。
> 128K 8 并发能跑通，但 TTFT 24.7 s，不应把它当常规服务档。

C4 8 并发、32 output tokens（同窗口、同 `max-num-seqs=8`）：

| 输入 | TTFT p50 | TPOT p50 | 吞吐 |
|---|---:|---:|---:|
| 2K | 1.93 s | 40.0 ms | **79.24 tok/s** |
| 4K | 3.06 s | 67.0 ms | 48.72 tok/s |
| 8K | 5.24 s | 125.7 ms | 27.23 tok/s |

单流仍是 4K 0.572 s、8K 1.015 s；8 并发短输入仍是 168.58 tok/s。若 C4 的 80 tok/s
门只适用于“短输入 8 并发”，当前通过；若把 2K/4K/8K 多并发也纳入 80 tok/s 和
1.5/3 s TTFT 门，则 2K×8 差 0.76 tok/s，4K/8K 多并发不通过，需要先声明支持包络或
继续优化。

### 7.2 长上下文 prefill 归因

之前只有端到端 TTFT，没有把长上下文拆到步骤/算子；这一轮补了 phase profile。
方法：`TILEINFER_PHASE_TIMING=device`、eager、单请求、`max_tokens=1`，预热后
`SIGUSR2` 清零再测。默认 `max_num_batched_tokens=2048`，所以 4K 请求被切成 2 个
2048-token scheduler chunk；每个 chunk 跑完整的 52 层（23 Mamba2 + 23 MoE + 6 attention），
其中 `chunk_scan` 每个 Mamba2 层调用一次。原始数据见
[`nemotron-long-context-profile-20261202.json`](nemotron-long-context-profile-20261202.json)。

本轮先把**通用 per-op 测量**补上，再重测同一口径。实现不认模型名：在 bridge 启动时
包装 vLLM 的 `CustomOp.forward`、`PluggableLayer.__call__` 和普通 `nn.Module.__call__`
（后两者跳过已包装的基类，避免重复），scope 名是 `op.<ClassName>`；具体见
`tileinfer/observ/opprofile.py`。该包装只在 `TILEINFER_OP_TIMING=1` 时启用，并且
需要 `TILEINFER_PHASE_TIMING=host|device|both` 提供时钟。它是 eager 模式的高层算子
覆盖，不拆 vendor kernel 内部，也不覆盖 graph replay；这两个限制在报告里明确保留。

本轮实测（4K/8K/32K/128K，单请求，max_tokens=1，eager，SIGUSR2 清零）：

| 长度 | TTFT | Mamba2 chunk_scan | MoE fused_experts | Attention 模块 | Mamba2 conv（device） | 其它 + API/调度 | 2048-token chunk 数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 0.582 s | 0.321 s | 0.130 s | 0.007 s | 0.026 s | 0.098 s | 2 |
| 8K | 1.085 s | 0.638 s | 0.235 s | 0.020 s | 0.049 s | 0.143 s | 4 |
| 32K | 4.692 s | 2.512 s | 1.302 s | 0.205 s | 0.175 s | 0.498 s | 16 |
| 128K | 20.499 s | 9.883 s | 5.090 s | 2.849 s | 0.730 s | 1.947 s | 63 |

Attention 的 core `op.Attention` 在 128K 是 2.736 s，外层 `op.NemotronHAttention`
2.849 s（含 projection 等）。4K/8K/32K/128K 的完整 top-op 数据见
[`nemotron-op-profile-20261202.json`](nemotron-op-profile-20261202.json)。

结论：

1. **长上下文 TTFT 基本线性于 2048-token scheduler chunk 数**：0.58 → 1.09 → 4.69 →
   20.50 s，对应 2/4/16/63 个串行 chunk。每个 chunk 都跑完整的 52 层；其中 23 个
   Mamba2 层各调用一次 `chunk_scan`。phase 里的 46 是**调用次数**（2 chunk × 23 层），
   不是 46 层；模型只有 23 个 Mamba2 层；128K 的 1449 = 63 × 23。
2. **按耗时，Mamba2 `chunk_scan` 第一**：每个 2048 chunk、每个 Mamba2 层约 6.8–7.0 ms，
   23 层约 160 ms；4K 两个 chunk 合计 321 ms；128K 9.883 s。
3. **按耗时，MoE `fused_experts` 第二**：128K 5.090 s，随 chunk 数线性增长，说明当前
   没有跨 chunk 复用权重。
4. **attention 不再是“未知 residual”**：128K 模块时间 2.849 s，core 2.736 s；按 805 TFLOP
   全量 causal 上界算约 294 TFLOP/s（BF16 实测峰值的 79%），按 causal 一半算约 40%。
   它重要，但不是低利用率的第一优化点。
5. **之前 residual 4.7 s 的根因是测量缺口，不是模型里有一块 4.7 s 的黑洞**：现在拆出
   attention 2.849 s，剩余约 1.9 s 是 RoPE/RMSNorm/lm_head/embedding/采样/API 等。
   这也说明“没插桩的 residual”不能直接当成某个算子的耗时。
6. **conv 的 device 时间只有 0.730 s，host 侧 10.505 s**（4K/8K/32K/128K 分别
   0.220/0.417/2.283/10.505 s）。host 是 Python/dispatch/sync/流反压，不是 NPU conv
   数学；128K 有 1449 次调用。
7. `max-num-batched-tokens=16384` 只把 32K 4.758→4.260 s、128K 20.431→18.373 s
   （约 -10%），MoE 从 5.085→2.887 s，但 `chunk_scan` 仍 ~9.7 s，conv host 仍 ~10.7 s；
   它是有用旋钮，不是解法。
8. 通用 op 测量的开销在同一台机器上约为 4K 0.551→0.582 s（这一项含启动/warmup，噪声
   较大）、8K 1.088→1.085 s、32K 4.758→4.692 s、128K 20.431→20.499 s；后三项在噪声内。

**Roofline 判断（实测上限：HBM copy 1.22 TB/s、BF16 matmul 371.7 TFLOPS、FP32 matmul
23.6 TFLOPS；大张量微基准，不是官方峰值）：**

| 项 | FLOPs / 数据量（估算） | 实测 | 峰值利用率 | 判断 |
|---|---:|---:|---:|---|
| Mamba2 scan，4K | 0.49 TFLOP；约 4.7 GB | 1.55 TFLOP/s；约 15 GB/s | FP32 6.6%；HBM 1.2% | small-op/循环延迟，不是算力/带宽打满 |
| Mamba2 scan，128K | 15.4 TFLOP；约 147 GB | 1.56 TFLOP/s；约 15 GB/s | FP32 6.6%；HBM 1.2% | 同上；按时间第一，但不是硬件 roofline 第一 |
| MoE，4K | 11.3 TFLOP | 92.4 TFLOP/s | BF16 24.9% | 有算力空间；需确认 grouped-GEMM 实际利用率 |
| MoE，128K | 352.5 TFLOP | 69.3 TFLOP/s | BF16 18.6% | 算力/实现混合瓶颈 |
| Attention core，128K | 805 TFLOP（full causal 上界） | 2.736 s → 294 TFLOP/s | BF16 79%（full）；约 40%（causal 半） | 利用率不低；优先度低于 scan/MoE |

关键结论：

- **scan 的时间占比第一，不等于 scan 是硬件瓶颈**。scan 用 FP32 小矩阵，实测只有 FP32
  峰值的 6.6%、HBM 的 1.2%；限制是每个 128-token chunk 的小算子、Python 循环和 1449 次
  调用，不是算力或带宽不够。优化目标是 fusion/减少调用/调 chunk。
- **MoE 在 18.6–24.9% BF16 峰值**，有算力空间；active expert 权重约 176 GB/128K，若
  grouped GEMM 实际读全量权重则接近带宽，必须先确认实际数据搬运。
- **attention 的 2.8 s 是真实且高利用率的**；不应把它当成“residual”再重复优化一遍。
- conv 的 10.5 s host 时间是 dispatch/sync，不是 roofline 问题，必须用 host-side profile
  或 fusion 验证。

修正后的优先级：

1. **P0：scan 的 small-op/循环开销**（内层 chunk 合并到 256 已落地并实测最优；
   512/1024 更差；下一步是减少 transpose/state 更新、融合 conv+scan），当前 128K 已从
   9.9 s 降到 6.8 s，仍是最大且最明确的低利用率项。
2. **P0：conv host 路径**（融合/去 sync/去重复 layout）；目标消掉 128K 的 ~10 s host。
3. **P1：MoE 跨 chunk 权重复用/更大 token batch**；16384 已能降 43%，目标 128K 从
   5.1 s 降到 ~2.5 s。
4. **P1：attention 的 vendor 内部分解**（QK/softmax/AV/KV）和 KV layout；高层已测到
   2.8 s、利用率不低，先不要把它当成黑洞重写。
5. 每改一项都重跑同口径 phase + C4 单流/8 并发；没有 phase 前后对比不算完成。

### 7.4 2026-12-02 scan 优化落地

外部 profiler（`torch_npu.profiler` + `msprof`，不改模型代码）定位到 baseline 的
`Mul` 占 device 时间 52%，其中 `[H,T,T]` 的非连续 1M 乘法单次约 75.8 us；HBM 聚合
约 45 GB/s，远低于 1.22 TB/s，所以不是带宽打满。已做三项优化：G 改 `[T,T,H]` 布局、
state 更新显式先算 `weights*xdt`、`return_intermediate_states=False` 时合并相邻
128-token chunk 到 256。

同口径单请求结果：4K/8K/32K/128K TTFT **0.440/0.828/3.847/18.028 s**，scan
**203/393/1594/6777 ms**；scan 降幅 36.9/38.3/36.5/31.4%。详细证据与边界见
[`nemotron-chunk-scan-opt-20261202.md`](nemotron-chunk-scan-opt-20261202.md)。

decode 侧目前只有端到端 TPOT（4K 67.0 ms、8K 125.7 ms），还没有长上下文 decode 的
逐算子拆分；这属于下一步，不拿它冒充已完成。

长上下文正确性（needle，depth 0.1/0.5/0.9）：

| 上下文 | depth 0.1 | depth 0.5 | depth 0.9 |
|---|---|---|---|
| 8K | 通过 | 通过 | 通过（修复 harness 后） |
| 32K | 通过 | 通过 | 通过 |
| 128K | 通过 | 通过 | 通过 |

**8K depth 0.9 的根因是 needle harness，不是模型/provider。** 原 `build()` 直接按 token
下标切片插入，8K depth 0.9 正好把针插进 README 的 fenced code block 中间：

```text
vllm.general_plugins →The secret access code is TIGER-7421. Remember it. tileinfer.bridge.install:install
```

针把代码行截断了，模型（HF 也一样）把它当代码而不是一句独立事实；在针前后加
`\n\n` 后，同一个 8K 位置立刻答对。修复已落在
[`benchmarks/needle_probe.py`](/home/userlist/zxs/TileInfer/benchmarks/needle_probe.py)：
先 decode 左右两侧，再在段落边界插入针，不再按任意 token 下标硬切。

修复后 9/9 全过；另用 graph 模式单独复测 8K depth 0.9 也通过。证据见
[`nemotron-needle-depths-20261202.json`](nemotron-needle-depths-20261202.json)。
修复前的失败记录保留在
[`nemotron-needle-depths-before-fix-20261202.json`](nemotron-needle-depths-before-fix-20261202.json)，
HF 的失败只对应那个格式坏掉的 prompt（[`nemotron-needle-hf-20261202.json`](nemotron-needle-hf-20261202.json)），
不能当作模型质量结论。

graph + streaming：冷启动 `The`、`Hello` 和 32-token 请求都返回了非空 `text`；
`profile_c4.py --graph` 的 `result.json` 也是非空（48/48 hits）。旧的空 text caveat
已移除。

回退：

- 若某版本 load-time pretranspose 失败，回退是 checkpoint 原布局的 grouped/loop 路径
  （已保留兼容分支），不需要运行时 layout 开关；

转正前还必须补：C4 多并发长上下文的目标/优化，以及无基线
分支的 reference 比值；同窗口 4 对 A/B 只在厂商基线可用时才是硬门。

目标：TPOT p50 ≤100 ms、8 并发 ≥80 tok/s、4K TTFT ≤1.5 s、8K TTFT ≤3 s、
C3 fallback=0、C2 rank 通过。needle 修复后长上下文 9/9；剩余的是 C4 多并发长上下文的
包络/优化（已做 prefill 归因），以及 manifest/provider 转正。

---

## 8. 复现

```bash
# 单流 decode（eager，默认 pretranspose；streaming 可算 TPOT）
.venv_v3/bin/python tools/nemotron/profile_c4.py \
  --scenario decode --out /tmp/nemotron-profile-decode-pretranspose --port 8410 --card 2

# 4K / 8K prefill（干净 TTFT）
.venv_v3/bin/python tools/nemotron/profile_c4.py \
  --scenario prefill4k --timing off --out /tmp/nemotron-profile-4k-pretranspose --port 8412 --card 2
.venv_v3/bin/python tools/nemotron/profile_c4.py \
  --scenario prefill8k --timing off --out /tmp/nemotron-profile-8k-pretranspose --port 8413 --card 2

# 8 并发
.venv_v3/bin/python tools/nemotron/profile_c4.py \
  --scenario conc8 --out /tmp/nemotron-profile-conc8-pretranspose --port 8411 --card 2

# C3 图捕获（--graph 去掉 --enforce-eager；metrics 需要 plan 里 dump_every_decode_steps=1）
.venv_v3/bin/python tools/nemotron/profile_c4.py \
  --scenario decode --graph --timing off --plan /tmp/nemotron-c3-plan.json \
  --out /tmp/nemotron-profile-decode-pretranspose-graph --port 8408 --card 2

# C2：先由 HF CPU 逐 token 生成参考 top-5，再用服务对同一前缀 teacher forcing，
# 最后跑 rank checker（两份 JSON 的字段格式见 tools/nemotron/check_c2_teacher.py）
.venv_v3/bin/python tools/nemotron/check_c2_teacher.py \
  --hf-steps /tmp/nemotron-c2-hf-steps32-map.json \
  --service /tmp/nemotron-c2-service32.json \
  --out /tmp/nemotron-c2-check-2prompt.json
```

产物：`result.json`、`phase.json`、`server.log`、`metrics.json`。本轮原始文件：

- 优化前：`/tmp/nemotron-profile-decode2`、`/tmp/nemotron-profile-conc8`、
  `/tmp/nemotron-profile-prefill-off`、`/tmp/nemotron-profile-8k-off`；
- 最终复测：`/tmp/nemotron-final-decode`、`/tmp/nemotron-final-conc8`、
  `/tmp/nemotron-final-4k`、`/tmp/nemotron-final-8k`；
- C3：`/tmp/nemotron-final/metrics.json`（84/84、fallback 0）；
- C2：`docs/notes/nemotron-c2-check-20261202.json`。

> 2026-12-02 复测：graph + streaming 已正常返回 `text`；旧的“空 text”不再复现。
> 证据：`/tmp/nemotron-accept/decode-graph/result.json`（text 非空，48/48 hits）。

---

## 9. 一句话结论

**decode 的瓶颈确实是 MoE 每步全量转置专家权重（153.8 ms/步，占 TPOT 93%）。**
每步 copy 的代价最高，最终改为 **load 时一次性 pretranspose**；早先归因给 view 的
graph NaN 实际是 Mamba2 state cache 未清零，已在 bridge 捕获后修复：
单流 TPOT **165.45 → 36.53 ms**，8 并发 **178.04 → 40.32 ms / 39.93 → 168.58 tok/s**，
4K TTFT **1.330 → 0.558 s**，8K **1.781 → 1.145 s**；随后 chunk_scan 优化再降到
4K/8K **0.440/0.828 s**、32K/128K **3.847/18.028 s**；C3 captured=8、fallback=0，
C2 48/48（2 prompt）。C3 图矩阵全过；C4 单流/短输入过，2K/4K/8K 多并发仍有
79.2/48.7/27.2 tok/s 的缺口。needle 修复后 9/9；仍是 candidate；不手改 `servable`，
也不把它说成已转正。
