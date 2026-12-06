# Nemotron 量化否决与全量内核普查（2026-12-04）

环境：Ascend 950PR_957c（A5）、卡 2 独占、torch_npu 2.10.0.post4、vLLM 0.23.0。普查采样：`/tmp/kernelcensus/census_8k.json`（conc8 8K、`mnbt=2048`、树 `2e7257a`）；A/B 记录 `git_head=2447008`。下文每个数字都标了来源文件或命令。

## 一句话

衰减链融合与 scan 预热今天落地，8×8K 的 device 时间压掉 202 ms（−3.9%）；同一天三条杠杆被实测否决——W8A16、W4A16、padding 96→128——根因是反量化跑在 load 通路上，省下的字节被同一个 MTE2 管道吃回去。普查显示 scan 的瓶颈已经不在核：胶水 1,111 ms 是 TileLang 核 120 ms 的 9.3 倍。

## 落地一：衰减链融合（第 3 项）

代码：新建 `tileinfer/providers/capability/state/scan_diag256.py`（296 行）；`mamba2.py` 只在 `_chunks_output` 加 21 行分支，其余不动。

把 `repeat_interleave + sub + masked_fill + exp + mul + 对角 bmm` 六步合成一个 TileLang 核：`[256,256]` 的中间量只存在于 32 KB UB band，**从不落 HBM**。

| 项 | 实测 | 来源 |
|---|---|---|
| 数值 | `max_abs(y)=4.883e-04`，相对 **0.24%** | `tests/test_mamba2_scan_diag256_device.py` |
| `state` | **逐位相同** | 同上 |
| 确定性 | 通过（重复调用逐位一致） | 同上 |
| 单 call | nc=4 **338.6 → 161.1 µs/call** | `/tmp/scan_ab/final.py`（`us_per_call=161.1`） |
| 默认 | `TILEINFER_SCAN_DECAY_FUSED=1`；`nc<2` 回原 torch | `scan_diag256.py:99-114` |

三轮交错 A/B（8×8K、conc8、`mnbt=2048`、同卡相邻）：

| 轮 | device off→on（ms） | Δ device | 墙钟 off→on（s） | Δ 墙钟 |
|---|---|---:|---|---:|
| 1 | 5,138.9 → 4,926.7 | −212.2 | 5.752 → 5.663 | −1.55% |
| 2 | 5,133.5 → 4,931.9 | −201.5 | 5.765 → 5.597 | −2.92% |
| 3 | 5,132.6 → 4,930.6 | −202.1 | 5.848 → 5.678 | −2.90% |
| **中位** | 5,133.5 → 4,930.6（配对差中位 **−202.1**；首轮即 5,138.9 → 4,926.7） | **−202.1** | **5.765 → 5.663** | **−2.90%** |

host 5,292 → 5,265 ms；device 侧省 202 ms 落在 5.7 s 窗口上即 3.5% 上限，与实测墙钟 2.9% 同量级（比值口径，见"记账修正"3）。数据源：`/tmp/scan_ab/{r1,r2,r3}_f{0,1}`、聚合脚本 `final.py` / `analyze.py`。

判据：`STATS.fallback_exc=0`，三轮 on 臂都是 **1403/1403** 全融合、无静默回退；off 臂 `fused=0`（`/tmp/scan_ab/runner.log`、各 `meta.json`）。

三条实现让步（都有实测依据，别再走一遍）：

| 让步 | 实测 | 结论 |
|---|---|---|
| 核内做 cast | 核内 cast **+49.7 µs** | 改成 torch 侧预转 dtype |
| 全 mask 列块清零 | `select` 版慢 **27 µs** | 用 zero-store |
| `bm=64` | 只 **−4%**（6.6 µs × 1311 ≈ 8.7 ms ≈ 0.14%） | **未采用**，`scan_diag256.py:111-114` 明确拒绝 |

## 落地二：scan 预热挂点（第 4 项）

问题：vLLM 的 `profile_run` **一个 nc 都没覆盖**。实测 `AFTER_INIT ... compiled=[]`、`STATS.fused=0`（`/tmp/scan_ab/probe_pr.log:79`），于是首个真实请求要依次 JIT nc=4→3→2（同文件 `:80-83` 三条 `[JIT] compile`）。

冷启动代价：空 TileLang 缓存 **+8.17 s**、热缓存 **+3.7 s**（同一路径的差值）；`init engine` 读数对照 2.15 s（热，`probe_pr.log:78`）vs 18.42 s（空缓存，`probe_cold.log:83`，该段包含 3 个核的首次编译与落盘）。

挂点：`tileinfer/bridge/autostart.py` 的 `create_engine_config` 里一行，调 `scan_diag256.warmup()`（`autostart.py:287` 起为 `TILEINFER_SCAN_DECAY_WARMUP` 与失败降级逻辑）。

| 项 | 实测 | 来源 |
|---|---|---|
| 启动日志 | `scan_diag256 warmup compiled 3 kernels in 4.9 s` | `/tmp/scan_ab/server_warm3.log:42` |
| 首请求 | **9.32 s → 0.489 s** | `probe_cold.log:96`（9.32 s，无预热）/ 挂点生效后同一探针（0.489 s） |
| `EngineCore` 子进程 | 仍剩 **+0.345 s**（磁盘缓存已填，只剩进程内加载） | 同上 |
| 开关 | `TILEINFER_SCAN_DECAY_WARMUP` 默认 1 | `autostart.py:287` |
| 失败语义 | 只 warning、不挡启动（退化为首请求 JIT） | `autostart.py:280-300` |

## 量化的否决证据

形状与 bf16 基线：slots=12,288、E=128、K=2688、N=1856（gate_up），20 次中位、3 次预热、卡 2 独占。

| 变体 | 时间 ms | 相对基线 | 判据 | 裁决 | PMU（dur µs / mac / mte2） |
|---|---:|---:|---:|---|---|
| bf16 基线 | 1.1472 | 1.00× | — | 基准 | 1118 / 0.33 / 1.00 |
| **int8 per-channel** | **0.7844** | **0.684×** | ≤0.55×（≤0.63 ms） | **否决** | 773 / 0.47 / **0.98** |
| **int4 per-channel** | **0.6657** | **0.580×** | ≤0.40×（≤0.46 ms） | **否决** | 605 / 0.61 / **0.98** |

**根因（本报告最值钱的一条）：MTE2 在 bf16 / int8 / int4 三种精度下全部钉在 0.98–1.00。** 反量化走的就是 load（MTE2）通路，权重省下的字节在**同一个管道**里被反量化吃回去；同时 MAC 从 0.33 抬到 0.61，负载从搬运转向计算，但墙钟只降到 0.58×。反量化本身的实测开销：int8 比同字节 bf16 对照慢 **40%**（+0.225 ms）、int4 慢 **145%**（+0.394 ms）。⇒ 在这个 split_item=3 的伪量化路径上，W8A16/W4A16 只会省 30–42% 时间，不会省 50–75%。

能力侧（A5 上首次验证）：

- bf16/int8/int4 三类精度、以及 int8/int4 各带 `antiquant_offset` 的变体**都能跑**、数值正确：int8 per-channel relerr 4.3e-3、int4 2.9e-3（有符号 nibble；按 `(nibble-8)` 解释 relerr 1.24，不成立）。
- **fp8 走不通**：meta 的 `is_fp8` 要求 `x` 与 `weight` **同为** fp8，本 build 没有 W8A16-fp8 这条路（fp8 只能 A8W8）。
- **int4 per-group32 被拒**：`antiquantScale` 必须 2 维（`[E,N]`），报 `NDim[84] of antiquantScale must be 2`；int4 权重只接受 `[E,K,N/8]` int32。
- 文档写 `antiquant_offset` "仅支持 None"，**实测非零 offset 可跑**（+1.2~1.5% 时间），与 vllm_ascend w4a16 生产代码一致。
- 生态现状：vllm_ascend 的 W4A16 MoE **已发货**（`ops/fused_moe/moe_mlp.py:231-256`）；W8A16 **只有 Linear**（`quantization/methods/w8a16.py:58-77`），MoE 零先例。

复现：`/tmp/moe_gemm/qbench.py`、`qprobe.py`、`qprobe2.py`、`qprof.py`；日志 `qprof.log`；汇总 `/tmp/moe_gemm/RESULT.md` §12。

### 顺带否决的两个形状杠杆

| 杠杆 | 实测 | 结论 |
|---|---|---|
| padding 96→128 行 | 1.1449 → 1.2189 ms（**−6.5%**） | 多算 33% 的行，"算力利用率"从 28.8% 抬到 36.1%，但同一份真实工作变慢 ⇒ 纯亏损 |
| `bm=64`（衰减核） | 只 −4%（≈8.7 ms ≈ 0.14%） | 未采用，见"落地一" |

## 全量内核普查

口径：`task_time.csv` 全量聚合（**不用** `op_statistic.csv`，见记账修正 1）。span 6,016.4 ms、busy **4,946.5 ms = 82.2%**。

**prefill 步数 = 32，不是 `census_8k.json` 里写的 125。** 那个 125 是产出该 JSON 的脚本自己按时间间隔切的步边界，`step_trace_time.csv` 的 `Step` 列是空的，无独立依据。可验证的推导有两条，互相印证：① 8 请求 × 8,000 token = 64,000 token，`max_num_batched_tokens=2048` → 31.25 → **32 步**；② `main_kernel`（scan，仅 prefill 跑，每 chunk 一次）736 次 ÷ 23 个 Mamba 层 = **32**。按 32 步折算：321,738 个内核 ÷ 32 = 10,054 个/步，÷ 52 层 = **193 个/层**（按 125 步会算成 44 个/层，错 4.4 倍）。

按类型：

| Core Type | 次数 | 时间 ms | 均值 µs |
|---|---:|---:|---:|
| AI_CORE | 21,218 | 2,267.5 | **106.9** |
| **AI_VECTOR_CORE** | **286,756** | **2,263.8** | **7.9** |
| MIX_AIC | 4,244 | 260.6 | 61.4 |
| MIX_AIV | 9,520 | 154.7 | 16.3 |

按阶段（`Input Shapes` 分类）：

| 阶段 | 时间 ms | 占比 |
|---|---:|---:|
| MoE grouped GEMM | 1,136.8 | 23.1% |
| **scan 胶水**（layout/cast/广播/state） | **1,111.4** | **22.6%** |
| 稠密 GEMM | 832.1 | 16.9% |
| 残余 layout/cast | ~1,170 | 23.7% |
| attention（FusedInferAttentionScore） | 126.2 | 2.6% |
| scan TileLang 核（`main_kernel`） | 120.1 | 2.4% |
| MoE act | 117.7 | 2.4% |
| MoE gather/combine | 109.8 | 2.2% |
| conv1d | 102.9 | 2.1% |
| routing | 58.5 | 1.2% |
| norm | 45.5 | 0.9% |

（十一项合计 ≈ 4,931 ms，与 busy 4,946.5 ms 相差 0.3%，说明分类已覆盖全部 busy 时间。同一 JSON 的 `by_stage` 是按算子名打标签、给的是 113.96 / 60.8 / 44.7，与上表差在标签口径，不是数据冲突。）

三条读数：

- **AI_VECTOR_CORE 次数是 AI_CORE 的 13.5 倍，时间几乎相等**（2,263.8 vs 2,267.5 ms，均值 7.9 µs）——layout/cast/广播这类胶水几乎全部由向量核承担，单个只有个位数微秒。
- **scan 路径真实成本 = 胶水 1,111 ms + 内核 120 ms**，胶水是内核的 **9.3 倍**。融合核已经把核压到 2.4%，下一个杠杆在胶水。
- 稠密 GEMM 已贴顶：`in_proj` 单次 113.45 GFLOP / 326.5 µs = **347.5 TFLOP/s = 93.5% 峰值** ⇒ 卡没问题，低利用率全部来自形状（M=96）而不是实现。

## 记账修正

1. **`op_statistic.csv` 会把自定义内核聚合进同名 `main_kernel`。** 两个臂都显示 736 次，真值在 `task_time.csv`：on 臂 **2,139 = 736 自带 + 1,403 融合**。**以后审计必须用 `task_time.csv`**（`/tmp/scan_ab/final.py` 就是按此写的）。
2. **HBM 带宽口径**：`copy_` 是 **1,227–1,243 GB/s**（读写合计），**纯读是 1,318–1,355 GB/s**（`sum()` 1,355 / 纯 MTE2 流式拷贝 1,318）。此前引用的 1,221.8 是 copy 口径，凡涉及"读带宽占比"的结论要用纯读重算。
3. **census 对多步串联链的 per-call 拆分略高估**：估 338.6 µs/call，实测被替换链 **305 µs/call**（差 10%）。用 census 做"单 call 节省 × 次数"的外推要打 0.9 折。
4. **"MoE 算力利用率 67–74%" 作废。** M=96 的算术强度只有 96 FLOP/byte，机器平衡点 = 371.71 TF / 1.355 TB/s = **274 FLOP/byte** ⇒ 这个形状的算力上限就是 **35%**；观测到的 ~48% MAC 占空不是浪费，是该形状的物理天花板。稠密基线 346.2 TFLOP/s = 93.1% 峰值已证明卡没问题。

## 未解矛盾

`GroupedMatmul` 单次 trace **720.3 µs** 搬 1.277 GB ⇒ 隐含 **1.77 TB/s**，高于实测物理上限 1.32 TB/s（纯读 1,318 GB/s、copy 1,243 GB/s）。

已排除的三条：

| 假设 | 排除依据 |
|---|---|
| 全局 Duration 低报 | 稠密核 93.5% 峰值完全自洽；任何 >1.07 的低报系数都会让稠密超过 100% |
| 空专家（少读字节） | `status.md:112` 已记 prefill 实测 **128/128**，不是 78 个非空 |
| 复现太慢、还有 1.6× 余量 | 复现 **1.143 ms = 纯拷贝下限 1.054 ms 的 92%**，已贴着搬运极限 |

**结论：未解。** 暂按"两臂同法测、只信比值"处理——所有 A/B 结论只用 Δ 和比值，不引用 720.3 µs 这类绝对 Duration 去算带宽。要结案还缺一个独立测量：同形状下用 msprof 的 `op_summary.csv` 直接读该调用的 `aic_mte2_ratio` 与搬运字节。

## 下一步候选（只记录，未执行）

1. **整 chunk 融合**：把 `y_off`、state matmul、epilogue 也吃进核。census 里 scan 胶水仍有约 **900 ms** 未覆盖；设计估 **−300 ms 级**，代价是 UB 需 **211 KB（96% 上限）**且要动 `state` 语义，风险高于已落地的衰减链融合。
2. **残余 layout/cast（约 1,170 ms）**：`Cast` 53,592 次、`Slice` 15,440、`Transpose` 20,815、`TensorMove` 7,490，`ZerosLike` 7,268 次 / 27.5 ms。次数极大、单次极小，适合按"整条链一次 cast"收口而不是逐算子优化。
3. **明确不做**：MoE 权重量化（本节已否决，MTE2 钉死）、padding 96→128、`bm=64`、增大 `mnbt`（8K TTFT 2.904 s 对 3.0 s 门无余量，放大 `mnbt` 会先撞墙）。
