# 集合通信：83 次/步、12.62 µs 分解、六族关闭与 R2-1 换引擎

> 合并自 `comm_round2` / `comm_overlap` / `hccl_expansion_ab` / `collective_count`（+ `radical-redesign` §1.3/§4、`model_path_levers` L4）。
> 口径：µs = `remon_1210_140311` rank0 decode 段 p50（600 次抽样；rank1 对称 12.426 / 7.179 / 10.330）。
> 每步预算用 **12.62**（registry §3.1）；α/载荷模型用 **12.39**（`decode1024_c8_r0` p50，差 1.9 %），每处写明用哪个。分母 c=1 TPOT **9.42 ms**（ledger #15）。
> `comm_overlap` 的 µs 全部是 **c=8**（步墙 12.196 ms）实测；c=1 的逐 op 时长**未测**。

## §1 每步 83 次：构成与字节

| # | 集合 | 次/步 | 位置 | B/步 |
|---|---|---:|---|---:|
| 1 | `all_reduce [1,2048] bf16 g2` | **81**（80 图内 + 1 eager） | 80 个 RowParallel 站点（40 层 × o_proj + down_proj）+ 图外 1 次 | 331,776 |
| 2 | `all_reduce [1,16,128] bf16 g2` | 1（图内） | attention TP | 4,096 |
| 3 | `all_gather [2,124160] bf16 g2` | 1（eager） | `LogitsProcessor._gather_logits` | 496,640 |
| | **合计** | **83** = 82 AR + 1 AG | | **832,512** |

- **两处口径不可混**：`83 × 12.62 = 1.0475 ms/步`（全部集合）对 `81 × 12.62 = 1.022`（只算图内 81 次，ledger #27 用的是这个）；差 2 次 ≈25 µs。
- **两支臂发的是同一个 83**：39 个反例只有"厂商 profile 行数 11"这一个 —— 原始 `op_summary` 两支臂都是 **21,156** 行 `hcom_allReduce`，
  是 `window_split2.py` + `tools/kernel_table.py` 把厂商侧 9,017 行"同 start/同 dur 的镜像行"去重掉了（**71.0 行/步 = 2.22 ms/步**），剩下的 11 行是**长尾样本**（均值 78.5 µs、最大 4.6 ms，含队列等待）⇒ 那条 +0.419 的 `hcom_allReduce` 行是记录假象，**已删除**。
- 计数器中立性（`TILEINFER_COLLECTIVE_COUNT=1`，默认关）：`ours_off` 9.4562±0.0567 ms、`ours_on` 9.4258±0.0282 / 9.4861±0.0717、`ours_tl` 9.4439±0.0332 ⇒ 全在 ±0.5 % 内且落在 run-to-run 噪声里；greedy token id 五窗 `torch.equal` 全等；稳态开销 = 2 次 eager 包装调用/步。
- **`capture_sessions` = 2,193**（51 个 FULL + 2,142 个 PIECEWISE）；51 个 FULL 形状全同（80×`[T,2048]` + 1×`[T,16,128]`，T = 1,2,4,…,512）。`calls_per_graph = 81` 一致；`eager_per_step` 直方图 `{2: 756}`；`replays {'FULL': 762}` ⇒ 83.000/步。

## §2 12.62 µs 的逐段分解（rank0，p50；任务计数是常量不是统计量）

| 段 | µs | 占比 | 取证 |
|---|---:|---:|---|
| 起点→首条 SQE 执行（AICPU 取门铃 + 建描述符） | 0.75 | 6.1 % | 首条 `SDMA_SQE` 偏移 |
| 本地 staging 拷贝（1 条 SDMA） | 0.64 | 5.2 % | `sd_durs p50` |
| **3 条跨卡 UBDMA（串行）** | **7.18** | 58.1 % | `ub_sum p50` = 7.183、`ub_span` = 7.313 |
| 尾部 4 条小 SDMA + 1 条 notify record（+10.0 → 收尾） | 2.39 | 19.3 % | 末条 SQE 结束 12.393；4 条尾 SDMA 起于 +10.0（互相重叠 ~0.1 µs，按并集记） |
| 任务间隙（3 段） | 1.41 | 11.4 % | 12.37 − 0.75 − 0.64 − 7.18 − 2.39 |
| **合计** | **12.37** | 100 % | `breakdown.json#…/dur/p50`（**窗外**另有队列等待 0.69 µs，不入本表） |

任务计数 **3 UBDMA / 5 SDMA / 6 NOTIFY_WAIT / 4 NOTIFY_RECORD，p10=p50=p90**（600 次全同）⇒ 链形状固定，12.62 是这条链的**长度**。
三条各自推翻一个隐含前提：① **不是排队**（队列等待 0.69 µs、p90 0.83；那条 125 µs 的 `NOTIFY_WAIT_SQE` 起于 +9.25、**属于下一个集合**，与计算重叠）；
② **不是带宽**（每跳搬 32 KiB）；③ **是"每集合 SQE 条数 × 单条延迟"**：2 rank one-shot 数学只需 **1 跳**，实测 **3 跳** ⇒ 至少 2 条跨卡事务是协议而非数据。
**AICPU 侧另有一笔（不在这 12.62 里，但决定天花板）**：`HcclLaunchAicpuKernel` p50 **31.0 µs**、与集合 1:1（30780:31980）、跑在流 6574 上并与计算重叠 ⇒ `83 × 31.0 = 2.57 ms（步的 27.3 %）`。改短集合不会撞到 AICPU（2.57 < 9.42）；换不用 AICPU 的引擎时这笔一起省（另一笔，不重复计）。

## §3 α 是"引擎常数"：每跳 2.059 µs，95.9 % 是延迟

| 量 | 值 | 与旧稿的差 |
|---|---|---|
| 每跳载荷 | **32,768 B**（`[8,2048]` bf16；不是 16 KiB） | 旧稿 16 KiB 是**错的分母** |
| 线时 | `32768 / 392 GB/s = 0.0836 µs` | 旧 0.042（16 KiB 的值）作废 |
| 每跳实测 | `ub_durs.p50 = 2.059 µs`（n=1800 = 600 集合 × 3） | — |
| 延迟占比 | `(2.059−0.0836)/2.059 = 95.9 %` | 旧 98 % 作废 |
| 等效带宽 | `32768 B / 2.059 µs = 15.9 GB/s` | 旧 7.8 作废 |
| 与线速的差 | `24.6×` | 旧 49× 作废 |
| 3 跳总量 | `ub_sum.p50 = 7.183 µs`；`3 × 2.059 = 6.18 ≠ 7.183` | **p50 之和不是和的 p50**；`3 × mean(2.401) = 7.20` 才对得上 |
| 2 跳超额（数学需 1 跳） | A `2×2.059 = 4.118`（lead 口径偏低）／B `(2/3)×7.183 = 4.789`（内部自洽）／C `2×2.401 = 4.802`（独立统计，与 B 互证） | — |
| 每步（×83） | A 0.342 / B **0.397** / C 0.399 ms/步 = 3.63 % / **4.22 %** | lead 的 **0.34 偏低 14 %** |

**"延迟主导"的结论不动，只动数字。** 载荷整体只值 0.97 µs（7.7 %）。`83 = 82 AR + 1 AG`（registry §2.7.7 / ledger #8），**不**取自 `steps.json`（那文件窗口 `n_ar p50=0`，撑不起"每步"）。

## §4 上界：0.70 是"1 跳地板"模型的**上界**，不是点估计

`83 × (12.62 − 4.20) = 698.9 µs = 0.70 ms/步 = 7.4 %`，其中 `4.20 = 0.60 空核往返（probe4c）+ 2.06 一跳 + 1.02 32 KiB bf16 加法核 + 0.52 事件/收尾`；若只落到 6.0 µs 则是 `83 × 6.62 = 0.55`。

- 一跳用实测均值 2.40 ⇒ 地板 4.54 ⇒ **0.671**；**AIV 仍发 3 跳（同口径地板 9.32）⇒ 0.274**。
- **塌掉的条件**：① AIV 仍发 3 跳（⇒ 0.274 甚至更低）；② AICPU 那 31.0 µs 没一起省（与计算重叠，省不到整步）；③ 12.62 里 0.75 取门铃 + 2.39 收尾不随引擎消失（不是跨卡事务，AIV 也要付）。
- **反向绝对天花板**（连一跳都不要）：`83 × (12.62 − 1.62) = 0.913` ms/步 ⇒ 0.70 是模型上界，不是物理上界。

## §5 R2-1：换展开引擎（唯一 ≥0.45 且不改模型/并行度/算子）

**离线核验（本机可复现，四条全成立）**：① 枚举 10 档 `AI_CPU=0 AIV=1 HOST=2 HOST_TS=3 CCU_MS=4 CCU_SCHED=5 AIV_ONLY=6 CCU_MS_ONLY=7 CCU_SCHED_ONLY=8 AIV_URMA=9`（`hccl_comm.h:443-454`；第 6 档名是 `HCCL_OP_EXPANSION_AIV_ONLY`，**没有 `_MODE_`**）；
② torch_npu 只在 C++ 侧透出 `hccl_config["hccl_op_expansion_mode"]`（`ProcessGroupHCCL.hpp:479`；该 build 共 14 个合法键，Python 侧无 .pyi/无键名常量）；
③ env `HCCL_OP_EXPANSION_MODE` 被本版读取（`libhccl.so` 有该串 + 日志 `…set by environment to [CCU_MS]` + 8 次 strcmp 链）；
④ 本芯片的 AIV 算子**已在包内**：`hccl_aiv_all_reduce_op_910_95.o`（1,071,672 B）、`hccl_ar_superkernel_mesh_1d_oneshot_bfloat16{,_v2}.o`（13,024 / 29,320 B）；三者 ELF `e_flags=0x990000`，同目录无后缀 `hccl_aiv_all_reduce_op.o` = `0x930000` ⇒ **0x99 是 950 代**；`lib64` 里 `_960.o` = **0** 个、`_910_95` = **12** 个。
当前实测走**默认 AICPU_TS(0)**（trace 里 `hcom_allReduce_AicpuKernel` + `HcclLaunchAicpuKernel` 31.0 µs + SDMA/UBDMA 链）。

**三个必须先纠正的陷阱（照原样用会测错）**：
1. **两套编号**：枚举里 **AIV=1**，`HcclCommConfig.hcclOpExpansionMode` **字段**编号是 `0:默认 1:host_ts 2:aicpu_ts 3:aiv 4:aiv_only 5:ccu_ms 6:ccu_sched 7:aicpu 8:ccu_ms_only 9:ccu_sched_only 10:aiv_urma` ⇒ **AIV=3**。
   torch_npu 的 `hccl_config` 走**字段**那套 ⇒ 把枚举值 `1` 填进去会**静默选中 HOSTCPU_TS**，不报错、r 仍是个漂亮数字。
2. **哪一棵树**：本机四棵，两棵合格（`/usr/local/Ascend/cann-9.3.0.P253` 与 `.work/qwen4/cann_image/…` 的 P253，头文件与算子 `.o` 逐字节相同，都 10 档）、两棵只有 7 档（`$ASCEND_HOME_PATH` 指向的 9 月周包、`/usr/local/Ascend/cann` → 9.1.1）⇒ **默认环境会挑到错的那棵**。坑：`…/P253/include` 是**软链**，`find` 不跟软链会误判"空"。
3. **`hccl_config` 的 getter 返回副本**（CPU 实测：`opts.hccl_config["k"]=v` 读回仍是 `{}`）⇒ **必须整字典赋值**。**A6 不可达**：`aclGraphZeroCopyEnable` 只是 `hccl_types.h:171` 的字段（capability `…_ACLGRAPH_ZEROCOPY_ENABLE=7`），14 个键里**没有**它；`TORCH_HCCL_ZERO_COPY` 是 PTA 的 expandable-segments，不是这个字段。

**七臂**（每臂 = `(env, hccl_config)`；`tools/hccl_expansion_ab.py --dry-run` 不 import torch、不碰设备，未知键/值/枚举不齐 **一律 exit 2**）：

| 臂 | env | `hccl_config` | 意图 |
|---|---|---|---|
| A0 | — | — | 基线（实测 AICPU_TS，31.0 µs） |
| A1 | `HCCL_OP_EXPANSION_MODE=AIV` | `hccl_op_expansion_mode=3` | 主臂 |
| A2 | `…=AIV_ONLY` | `=4` | 3 min 冒烟；`libhccl.so` 有 `Failed to select AIV algorithm while configured as AIV_ONLY` ⇒ 这臂必须**报错**而不是退化 |
| A3/A4 | `…=CCU_MS` / `…=CCU_SCHED` | `=5` / `=6` | 950 若有 CCU 引擎 |
| A5 | `HCOMM_AICPU_TASK_CACHE_ENABLE=1` | — | 打 AICPU 31.0 µs（R2-2） |
| A6 | — | **不可达** | 图内零拷贝 |

- **量什么**：`graph 81×` 的 µs/collective（复用 `.work/comm_v2_probe/bench_hccl.py` 第四种口径），每臂每轮一次，**交错 ≥11 轮**，A0 与臂同进程同窗口；另测 steady-state µs/call、逐位 `bf16(AR(x)) == bf16(x0+x1)` 随机 200 次。
- **防自欺**：每臂必须从 HCCL 日志 `algName[%s] … opExpansionMode[%s] …` 取到**真实算法名**；与 A0 相同 ⇒ 判"未生效"，不得计为收益。
- **判据（写在测量前）**：`r = p50_graph81(臂)/p50_graph81(A0)`；`r ≤ 0.50` ⇒ 立项（预测 ≥0.52 ms/步，env 进默认开候选、第三轮做整步 A/B）；`0.50 < r ≤ 0.75` ⇒ 条件立项（补整步交错 A/B，p50 收益 ≥0.25 ms/步才落）；`r > 0.75` **或** `algName` 未变 ⇒ 关该臂；任一 `vector core exception`/507035 ⇒ **立即停、不重试**；全臂关闭 ⇒ 本族关闭。
- 0.50 的含义 = "把 12.62 打到 6.3 µs"，正好落在 §2 测出的 1 跳 + 加法 + 空核地板（5.2–6.3）附近 ⇒ 达不到就说明引擎没换成功。
- **两种 "vector core exception" 不是同一种失败**：上一轮**手写跨卡 SDMA** 把卡打死（registry §2.5）；本次用厂商编译的 AIV 算子，风险形态不同，但**不能拿"这次是厂商的"当免死牌**。判别：`cmdType`（同一日志格式串里的字段）、`kernelName`（`aiv_allreduce_*` 只在 AIV 路径注册）、卡是否还能 `npu-smi` 建域、失败位置（对称内存注册失败属第三种形态）。
  runner 已写死：匹配 `vector core exception` / `507035` / `AIV_OPS_EXC` / `task exception` 任一 ⇒ 落 `ABORT_VECTOR_CORE.json`（抽 `cmdType[]`/`kernelName[]` + `npu-smi` 快照）、**exit 9、不重试、不跑后续臂**。
- **未测**：AIV 在 32 KiB / 2 rank 的真实延迟（算子存在 ≠ 这一格快；4.20 是可加性假设）；两套编号的实际生效点（只能靠 `opExpansionMode[%s]` 日志回读）；对称内存依赖（AIV 若要求 `hcclSymWinMaxMemSizePerRank` 默认 16 GB VA 而 torch_npu 不注册窗口 ⇒ 可能报错/退化）。
- **工具坑**：`strings(1)` 默认 `-n 4` **看不到 `AIV`（3 字符）** ⇒ 用默认值查"env 是否接受 AIV"会得出"不存在"的错结论。

## §6 六族已关闭（每条都有实测，不再重开）

| 族 | 判决 | 数 |
|---|---|---|
| 减次数（两层一个融合 AR） | **死** | 上界 `40×64 KiB` `40×(11.42+2×0.97) = 534.4 µs` 对 `80×32 KiB` `80×12.39 = 991.2` ⇒ 省 0.457 ms/步；实测 327 个相邻集合区间里**可合并对 0/327**（323 个直接夹数据相关归一化或 TopK），集合结束→消费者间隙 p50 **1.0 µs**、消费者 **98.8 %** 是 `_combine_final_kernel` |
| 放大载荷 | **死** | 载荷整体只值 0.97 µs（7.7 %） |
| 消费部分和（携带一层再折叠） | **死** | `AR_y` 的消费者 `_combine_final`（`x + c⊙y`，仿射，可吸收）**之后紧接** `_hc_stats_kernel`（8192 宽 RMS，非线性，不可吸收），trace 30349/30731 固定出现 ⇒ **不存在合法折叠点**（顺序问题，不是精度问题）；上界同 0.457，档 U |
| RS（reduce-scatter + all-gather） | **死** | 571 vs 511 µs（更慢）；且 32 KB 形状上 HCCL **本来就走** `AicpuAllReduceSoleMeshOneShot` = 双向交换 + 本地加 ⇒ RS+AG 是同一件事多一跳 |
| push-fused-add（AR→AG + 消费者融合加） | **死** | 上界 `0.62 = 83 × (12.62 − 5.18)`，`5.18 = 1.50 取门铃 + 2.06 一跳 + 1.02 加法 + 0.60 空核`；实测每步唯一 AG 是 **56.9 µs**（248 KiB，host-issued），是 AR 的 **4.59×** ⇒ AG 在本平台**不比 AR 便宜**（事务数更多），"1 跳形状"前提不成立 |
| 重叠（overlap） | **死** | 见下 |
| 换并行度（TP=1 / PP=2） | **死** | 见 §7 |

**重叠三类判决（`comm_overlap`，c=8 口径）**：
- **§1 现状**：步墙 **12.196**、计算并集 **10.526（86.31 %）**、集合 Σ **1.046（8.58 %）**、残差 **0.519（4.26 %）**；集合**暴露 = 1.045**，**暴露/占用 = 1.00**（0 重叠），r0/r1 = 12.39/12.41 µs 对称。
  残差形状：每步 >5 µs 的"洞"中位 **85 个 / 合计 1.39 ms**，其中 **82 个就是集合窗口本身**，其余间隙中位 **0.25 µs** ⇒ **不存在第三个 12 µs 级空窗可借**。
- **O1 层内重叠 = 0**：9 个候选独立工作**全部 0 µs**（下一层 attention 权重预热除外）；AR 结束→首个计算 op 间隙 p50 **1.0 µs**（p10 0.75 / p90 1.0，n=30349），消费者 `_combine_final` dur p50 **3.33 µs**。
  每层两区间：**A**（AR_attn→AR_moe）p50 **122.5 µs**（n=14256），**B**（AR_moe→AR_attn）**118.5 µs**（n=16093），每层合计 **265.8 µs** ×40 = 10.63 ms。
  TP=2 把 `o_proj` 与 MoE `down_proj`（含 shared expert）的 K 维都切开 ⇒ 两个部分和都必须在关键路径上，且已是该结构下**最少**的集合数（1 次/层）。
- **O2 侧流 + Event fork/join**：**唯一能活过 NPUGraph 的机制**（`async_op` / host memcpy / polling 在捕获里全死，后者已实测；跨卡 SDMA push 已实测判死）；但 HCCL **已经**在自己的内部流上执行（`hcom_allReduce` Stream ID = N/A、launch 在 175），且默认 `NoopOffloader` ⇒ 今天 decode FULL 图里没有第二条计算流。
- **O3 用 AR 窗口给下一层 attention 权重预热 L2**：**唯一非零上界 0.49 ms/步**（`40 窗 × 12.39 µs × 1.23 TB/s = 0.61 GB/步`），但 ① Ascend 无用户态预取，只能发"假读"核，15 MB / 1.23 TB/s = **12.2 µs ≈ 整个窗口**（12.39）；
  ② L2 112 MB，预热的 15 MB 要活到被用（之后 ~24 µs、10–15 MB 中间流量）；③ 只覆盖 40 个 AR_moe 窗口；④ 命中率未测。W 档门槛 0.50 ⇒ **擦线不过**。
- **O4 复制 shared expert 让 AR 藏在它后面**：`12.39 × 40 = 0.50` 毛，代价 +3.3 MB/layer 权重读 = −0.17 ⇒ **0.33 净**；U 档门槛 1.0 ⇒ **无资格**。
- **与 `radical-redesign` §4 的口径差**（两处都保留）：那边把上限记成 `min(hc 总时间 1.66, allReduce 暴露 1.391) = 1.391 ms/步`，并给出"藏掉 ≥54 % 才过 900 µs 项目线"；本文的 0.49 是**唯一非零的合法独立工作**上界。**两者不矛盾**：1.391 是"窗口有多大"，0.49 是"窗口里真能塞进去的字节值多少"。
- **E1 裁决实验（图内 pair 探针，25 min，1 lane，2 卡）**：两进程 `env://` 引导 HCCL，32 KiB bf16，200 迭代（预热 50），假核标定到 12.4 µs（扫 15 MB 的 mul，误差 <0.3 µs）。
  四臂：**A0** 只有 AR（图内 81 连发；V2 探针同形态量到 18.10 µs）；**A1** eager 双流（host 污染，只作参考）；**A2 判决臂** 图内 81 对 (假核 ‖ AR)；**A3** 图内恢复依赖边（≈A0+12.4，装置自检）。
  **判据**：A3 必须落 `[A0+10, A0+15] µs`，否则整轮 **INCONCLUSIVE**；`A2 ≤ 15 µs` ⇒ 机制可行（仍按 O1 判 0）；`A2 ≥ 23 µs` ⇒ **永久关闭**；A1−A2 = 捕获代价。时间预算：建链 6 + A0 2 + A1 5 + A2 8 + A3 2 ≈ 25 min。

## §7 换并行度与其他候选（全部判死）

- **R2-3 TP=1**：`9.42 ms × 797 GB/s = 7.51 GB/步/rank`（797 = 9.32 GB / 11.70 ms 的 c=8 标定；**7.51 是推导值**）。TP=1 ⇒ 每 rank 读全量 `2×7.51 = 15.02 GB`，增量 7.51 GB ⇒ `+9.42 ms`（按峰值 1.22 TB/s 为 +6.16）。省 `83 × 12.62 = 1.0475`。**净 −8.37…−5.11 ms/步**（比第一轮的 +2.7…+5.8 更差：那版只让稠密 2.16 GB 翻倍，但专家字节也按 128/128 切）。档 U。
- **R2-4 PP=2（20/20 层）**：每 rank 字节不变（层切分对字节中立，仍 7.51 GB）⇒ 不省计算，只换"谁读"。计数 81→2 ⇒ 上界 **1.022**。真实 `T_step = (m+P−1)×t_stage`，decode 的 `t_stage` 由权重读主导、对 micro-batch 不敏感（8 token 与 4 token 读同一批权重）⇒ `t_stage = 4.71 ms` 与 m 无关 ⇒ m=1 恰好打平（9.42），**m≥2 一律更慢**（m=2 → 14.1）；c=1 下一步依赖本步采样，跨步填不满流水。档 W（逐位）。
- **R2-5 两层一个融合 AR**：同 §6 第一行（0.457，死）。
- **R2-6 部分和携带一层**：同 §6（0.457，U，死）。
- **R2-7 AR→AG + 消费者融合加**：0.62，死（AG 4.59×）。
- **R2-8 HCCL P2P + 消费者前导加**：上界 `0.67 = 83 × (12.62 − 4.57)`，`4.57 = 1.50 + 2.06 + 0.50 flag/等待 + 0.51 融合加`（融合只贵 0.51 µs）。**不是第一轮那条死路**：`probe6/7/8` 钉死的是"被 `aclrtMemcpyAsync`(SDMA) 碰过的内存 AI 核读不了"，HCCL P2P 落点是它自己 UBDMA 写的缓冲，**这条属性没被测过**。**阻塞点**：NPUGraph 捕获未验（P2P 只在 C++ 后端，无 Python 守卫可读）。5 min 2 卡可判。
  - **2026-12-12 已判死，见 §10**：阻塞点解除 —— NPUGraph 捕获**通过**（480 次重放、逐位正确）；但单次实测
    **32.71 µs**（4 KiB，已剥离 19.67 µs 的图地板，两 rank 一致），是 AR（18.00）的 **1.82×**、
    是上面那个 4.57 µs 假设的 **7.2×** ⇒ 上界 0.67 作废，R2-8 关闭。
- **R2-9 复制 `lm_head`**：每步 1 次 `all_gather [2,124160]`（248 KiB），**390/390 从不出现在 `MODEL_EXECUTE` 窗内** ⇒ host 逐次发起，p50 **56.9 µs/步**（`comm_restructure` §2.5 按 12.4 µs 记 0.012 ⇒ **低估 4.6 倍**）。机制：两 rank 各算全量 logits（各 1.02 GB）、本地各采样一次（确定性、逐位一致）。上界 **0.057 ms/步**，W 档；+0.51 GB HBM ⇒ 3.2k ctx 可、32k 不可。低于 0.45 立项线 ⇒ 按落地判据（≥0.05）**搭车**。
- **R2-10 只把 `o_proj` 去 TP**：复制律毛赚 `Δread 8.4 MB / 797 GB/s = 10.54 µs` 对省 12.39 ⇒ +1.85 µs/层 × 40 = 0.074 ms/步；但 `o_proj` 的 K 维就是被切的 head 维 ⇒ 要复制权重得先拿 4096 宽输入 = **另一次集合**（64 KiB）⇒ 净 ≈0。U 档。
- **后续清单**：S1 = A5/A6（0.32）；S2 = `HCCL_ALG_MULTIPLE_DIMENSION_SPLIT_RATIO` + `…SoleMeshConcur/TwoShot/PipeLineMeshNHR`（0.34，把 3 条串行事务改并发/两跳流水）；S3 = ~~R2-8 捕获测试（0.67）~~ **已做完，判死（§10：32.71 µs）**；S4 = R2-9（0.057）；S5 = CCU 引擎下重测 TP=4 的 α（若 S1/S2 皆败）；S6 = 平台工单（3 条跨卡事务 vs 数学 1 条、取门铃 0.75 + 收尾 2.39）。

## §8 计数口径与仪器修正（`collective_count` 的四个结论）

1. **两支臂 83 次全同** ⇒ "厂商只发 11 次"是记录假象（§1）。
2. **修正后的核 Σ（同一集合计数）**：厂商 **14.3067** vs 我们 **12.6309** ⇒ **Δ = 1.6758 ms/步**（已发布表是 1.257）。等价做法（两边都删集合行）：13.0252 vs 11.3494，**Δ 同样 1.6758**（w0-only 表给 13.7371/12.5635 与 1.6868，0.011 的差是窗口漂移）。
3. **"hc 家族便宜 0.92 ms/步"成立**（作为 profiled 核时）：厂商 `aclnnTextGatedResidual` 81.0 + `_hc_combine_final` 80.0 = **2.4551**；我们 `_hc_down` 81.0 + `_hc_up` 81.0 + `_combine_final` 80.0 = **1.5323**；**Δ = −0.9228**。它占修正后核优势的 **55 %**（其余是 MoE 替换与被删的 elementwise）；**不可当"0.92 ms 墙钟"引用**（28 µs 单 op 与 10.6/5.9 µs 两 op 的 profiler 税不同）。
4. **核 Σ 不可换成墙钟**：每臂的 Σ 超出自己 unprofiled 墙的量不同（厂商 13.888 vs 12.623 = **+1.27**；我们 12.631 vs 9.409 = **+3.22**），因为表把两条流相加且税是逐核的 ⇒ **1.68 不是墙钟预测**。
   同会话 unprofiled TPOT：12:05 干净扫（V vs H2）**+0.40**（9.407/9.809）；12:31 **−3.21**；13:19 干净 **−1.61**（11.079 vs 9.456/9.481）；13:12–13:16 带计数 **−1.67**。ours 稳定 9.40–9.81，厂商最多移 3.2 ms/步（9.41→12.62）而代码未变 ⇒ **端到端差的符号依会话而定，不能用这些运行判定**。
   步内分解（`TILEINFER_STEP_TIMELINE`，762 replays）：ours 步拍 **9.4078**（`wk.exec` 4.4874 = 47.7 %、`wk.replay` 0.8679、`wk.sample` 0.7640、`wk.prep_inputs` 0.4070）vs 厂商 **11.0709**（5.8695 = 53.0 %、1.0564、0.6225、0.3621）⇒ 1.66 ms 差里 **1.38 是 `execute_model` 里的额外 host 时间**，不是请求间空转。
5. **token id 侧观察**：ours 各臂五窗 `torch.equal` 全等；两支厂商臂彼此全等，但与 ours 在窗口 3、位置 4 差 1 个 token（15 vs 23，1/640）⇒ **厂商算子与我们的 hc 核在本配置下不是逐位相同**，与"逐位 decode 缝"的预期相反；它是确定性的，不影响任何计时结论。

## §9 机器可核对数（8 条）

> 依据：DMA 任务（3 UBDMA + 5 SDMA）在集合窗内的并集占用 10.297 µs / 集合时长 12.365 µs = 0.83（`cov/p50` 与 `dur/p50`）。

```claim
id: comm2.dma_share
expr: 10.30 us / 12.37 us
equals: 0.83 x +/- 0.01
direction: neutral
artifact: .work/qwen4/comm_round2/breakdown.json#tp0_dcp0_ep0/cov/p50
source: docs/topics/comm.md:151
note: 分子 cov p50=10.297，分母 dur p50=12.365
```

> 依据：R2-1 上界 `83 × (12.62 − 4.20) = 0.70 ms/步`，4.20 = 0.60 空核 + 2.06 一跳 + 1.02 加法 + 0.52 尾；占 9.42 ms 的 7.4 %（**上界模型，不是点估计**：AIV 仍 3 跳则 0.274）。

```claim
id: comm2.aiv_bound
expr: 83 * (12.62 us - 4.20 us)
equals: 0.70 ms +/- 0.01
percent_of: {numerator: 83 * (12.62 us - 4.20 us), denominator: 9.42 ms} == 7.4% +/- 0.2
direction: lower_is_better
artifact: .work/qwen4/comm_round2/breakdown.json#tp0_dcp0_ep0/ub_durs/p50
source: docs/topics/comm.md:160
note: 4.20 = 0.60 空核 + 2.06 一跳 + 1.02 加法 + 0.52 尾
```

> 依据：TP=1 净额 = 省 `83 × 12.62 = 1.0475 ms` − 赔 `7510 ms / 797 GB/s` ⇒ −8.37 ms/步 = −88.9 % of 9.42。

```claim
id: comm2.tp1_net
expr: 83 * 12.62 us - 7510 ms / 797
equals: -8.37 ms +/- 0.05
percent_of: {numerator: 83 * 12.62 us - 7510 ms / 797, denominator: 9.42 ms} == -88.9% +/- 0.5
direction: higher_is_better
source: docs/topics/comm.md:173
note: 7510 MB/步/rank = 9.42 ms × 797 GB/s（推导值）；797 GB/s = 9.32 GB / 11.70 ms（c=8 标定）
```

> 依据：每步唯一 AG（248 KiB，host-issued）实测 56.9 µs ÷ AR 12.4 µs = 4.59×。

```claim
id: comm2.ag_vs_ar
expr: 56.9 us / 12.4 us
equals: 4.59 x +/- 0.05
direction: neutral
artifact: .work/qwen4/comm_round2/counts.json#ag_dur_p50
source: docs/topics/comm.md:185
note: AG 不比 AR 便宜 ⇒ push-fused-add 族判死的前提
```

> 依据：每跳 p50 2.059 µs 减 32 KiB @392 GB/s 的 0.0836 µs = 1.9754，÷ 2.059 = 0.96；n=1800 条 UBDMA SQE（16 KiB 会得 0.042，那是错的分母）。

```claim
id: hcclab.hop_latency_share
expr: (2.059 us - 0.0836 us) / 2.059 us
equals: 0.96 x +/- 0.01
direction: neutral
artifact: .work/qwen4/comm_round2/breakdown.json#tp0_dcp0_ep0/ub_durs/p50
source: docs/topics/comm.md:197
note: 分子 = 每跳 p50 减去 32 KiB 线时；分母 = 每跳 p50 2.059 µs
```

> 依据：`(2/3) × 7.183 µs × 83 = 0.397 ms/步`，7.183 = 3 跳 UBDMA 的集合内 p50；占 9.42 ms 的 4.22 %。

```claim
id: hcclab.excess_hop_ms
expr: (2 / 3) * 7.183 us * 83
equals: 0.397 ms +/- 0.003
percent_of: {numerator: (2 / 3) * 7.183 us * 83, denominator: 9.42 ms} == 4.22% +/- 0.05
direction: lower_is_better
artifact: .work/qwen4/comm_round2/breakdown.json#tp0_dcp0_ep0/ub_sum/p50
source: docs/topics/comm.md:209
note: 2/3 是"3 跳降到 1 跳"的份额；83 = 82 AR + 1 AG；分母 9.42 ms = c=1 TPOT
```

> 依据：与 `comm2.aiv_bound` 同一算式（同一上界模型的另一条 id），此处不重复给 percent（同一数 0.70，两个 id 是刻意保留的重复登记）。

```claim
id: hcclab.aiv_bound
expr: 83 * (12.62 us - 4.20 us)
equals: 0.70 ms +/- 0.01
direction: lower_is_better
source: docs/topics/comm.md:222
note: 上界模型；一跳按实测均值 2.401 则 0.671；AIV 仍发 3 跳（9.32 地板）则 0.274
```

> 依据：一次集合只搬 4096 B（`[1,16,128]` bf16），而 12.62 µs 内 1.22 TB/s 能搬 15.4 MB ⇒ 4096 / 12.62 µs / 1.22e6 = 0.000266（集合的"有效载荷占比"，即它是延迟而非带宽事件）。

```claim
id: audit.collective_is_latency
expr: 4096 / 12.62 / 1.22e6 x
equals: 0.000266 x +/- 0.00002
direction: lower_is_better
source: docs/topics/comm.md:233
artifact: .work/qwen4/fixed_cost_audit/ledger.json#families/12/bytes_call
```

## 6 判决：引擎族关闭（2026-12-11 上卡实测，非纸上）

### 6.1 A2（`HCCL_OP_EXPANSION_MODE=AIV_ONLY`）在 env 面**不可达**
- 实测：rank0 在 `hcclGetRootInfo` 之前死掉，`Config_Error_Invalid_Environment_Variable(EI0001)/05010001`，
  rank1 随后 `store->get('0')` 连接被关。**与无效值 `Zzz` 逐字同类** ⇒ 不是"识别了却选不出算法"，
  而是"**AIV_ONLY 不是这个 env 的合法值**"。plog 里 `[InitEnvConfig]`/`[InitCollComm]` 各 0 行。
- **运行时权威白名单恰好 6 个**：`AI_CPU / AICPU_TS / AICPU_CacheDisable / AIV / CCU_MS / CCU_SCHED`
  （比离线 `PROVEN_ENV_MODE_VALUES` 少 `HOST_TS`，且**不含** `AIV_ONLY`/`CCU_*_ONLY`/`AIV_URMA`）
  ⇒ **A3–A6 的所有 `*_ONLY` 档在 env 面全部不可达**，不必再花卡时。仅 `hccl_config=4` 那条面未测。
- 编号陷阱**仍在**：枚举 `AIV=1 / AIV_ONLY=6` vs `HcclCommConfig` 字段 `aiv=3 / aiv_only=4`；torch_npu 走字段那套。

### 6.2 但同链的合法臂 A1（`=AIV`）把"换引擎有没有用"答了：**更慢**
| | A0（基线 aicpu_ts） | A1（AIV） |
|---|---|---|
| `algName` | `AicpuAllReduceSoleMeshOneShot` | **`AivAllReduceSoleMeshTwoShot`** |
| UBDMA 条数 | 3（+5 SDMA） | **0**（无任何 DMA，换成 1 个 `AivKernel`） |
| `opExpansionMode` / `aivMode` | 2 / 0 | **3 / 1**（字段编号） |
| 设备时间/次（Σ UBDMA+SDMA） | **10.47 µs** | 无 DMA；`AivKernel` p50 **25.76 µs** |
| 干净计时（81 次图，INFO 关） | **18.27 µs/次** | **33.50 µs/次** ⇒ **r = 1.83** |

⇒ **链的形状真的换了（UBDMA 3→0），但换成一个更贵的核。** 按 83 次/步是 **+1.26 ms/步**，
不是 **−0.397**。**"一跳地板 4.20 µs"的模型在本形状不成立**（AIV 不是少两跳，是替换成更贵的核）。

**判决：引擎族关闭**（r=1.83 > 0.75 的预注册关门线）。0.397 / 0.699 / 0.274 三个数一律作废，
不得再作为候选出现在任何清单里。

### 6.3 未做，以及为什么不足以翻盘
裸循环无计算间隔（生产 AICPU 31 µs 与计算重叠，本次 A0 18.27 比生产 12.62 高 45%）、
只有 32 KiB 一个形状、**AIV 的对称内存窗未配置**、无整步 A/B。
翻盘点只剩"带 sym-win 的 AIV 复测"——但 AIV 臂**根本不再发 DMA**，成本在核本身（25.76 µs），
sym-win 省的是 staging 而非核时，所以**这条翻盘路径的先验很低**。若要钉死，需要真 decode c=1 交错 A/B。

**方法论副产品（可复用）**：`HCCL_ENTRY_LOG_ENABLE` 只影响计时不影响判据——同一个 A0 在 INFO 下
1189.5 µs、ERROR 下 18.27 µs，**差 65 倍**。任何 HCCL 计时实验必须先关 INFO。

---

## §10 换原语实测（2026-12-12，卡 0/1，TP=2）：P2P 交换 + 本地加 = **32.71 µs** ⇒ R2-8 关闭、EP 关闭

> 取证：`.work/qwen4/comm_p2p/`（`REPORT_comm_p2p.md` / `PRE_REGISTRATION.md` 预注册 10:51 早于数据 /
> `results/*.json` 逐次原始 µs / `logs/` 含 `npu-smi` 前后快照）。
> 装置：`batch_isend_irecv` + `P2POp(isend/irecv)`，rank 错序（r0 `[send,recv]` / r1 `[recv,send]`）；
> NPUGraph 背靠背重放，K=8 算子/图，480 次重放，4 次重放/Event 对（120 样本），末端单次 `synchronize()`。

### 10.1 必须先减掉图地板：空图重放就要 **19.67 µs**
空 Event 对 p50 **13.71 µs**（min 10.68，n=60）⇒ **逐次 Event 计时在本机不可用**（任务书给的 8.09 是另一窗口）。
空图重放（图内无算子）**19.67 µs/replay** ⇒ K=8 的 per-op 混着地板。用 K=8 与 K=1 差分剥离：
`a = (8·p50(K=8) − p50(K=1)) / 7`。

| 臂（4 KiB，两 rank 各自） | p50 K=8 (per op) | p50 K=1 (per replay) | **剥离地板后 a** | A/A 偏差 |
|---|---|---|---|---|
| `all_reduce`（基线） | 20.94 / 20.95 | 41.47 / 41.47 | **18.00 / 18.02** | 0.9 % |
| `send/recv` 交换（不含加） | 36.01 / 36.02 | 58.66 / 58.68 | **32.78 / 32.79** | 0.4 % |
| **`send/recv` 交换 + 本地加** | **36.12 / 36.13** | 60.02 / 60.04 | **32.71 / 32.71** | 0.0 % |
| `all_gather`（输入 4 KiB→输出 8 KiB） | 19.47 / 19.46 | 39.54 / 39.51 | **16.60 / 16.60** | 0.1 % |
| 本地加（4 KB bf16） | 2.46 / 2.47 | 18.89 / 19.55 | **0.11 / 0.03** | 1.9 % |

**三条硬结论**：
1. **本地加法免费**：`exchange` 32.78 vs `exchange+加` 32.71 ⇒ **−0.07 µs**（噪声内）；
   另一条独立链 `ar` 20.94 vs `ar_gap`（AR 后接一次加）21.00 ⇒ **+0.06 µs**。32.7 µs 全是协议。
2. **载荷无关**：4 KiB 与 32 KiB 的交换成本相同（32.71 vs 32.71；原始 36.12 vs 36.30，1.005×）⇒
   搬运量翻 8 倍成本不变 ⇒ 成本 = 过路费，不是数据。
3. **对 AR 的比例 1.82×**（32.71 / 18.00），对预注册 kill 线 8.0 µs 是 **4.1×**；
   对生产摊薄价 11.65 µs 是 **3.1×**。**换原语 DEAD。**

### 10.2 三条 API 事实（前两条与旧结论冲突，旧结论标注为已失效）

1. **`batch_isend_irecv` 现在接受 `tag`**（两侧 `tag=7` 成功、载荷逐位正确）。
   **R15（2026-12-09）报的 `EI0005`（"配对靠 post 顺序、tag 无效"）在本 build 不复现** ——
   **旧结论保留在 `design/R15_P2P_BENCH.md`，但已失效**，不得再作为"tag 帮不上忙"的依据。
   仍然成立的部分：**配对确实与提交顺序耦合**（见下条）。CANN 9.3.0.P253 / torch_npu 2.10.0.post7。
2. **错序不是异常，是静默死锁**：两侧都先 post `send`（`both_send_first`）⇒
   **挂死、150 s `timeout` 杀掉、无任何报错**。⇒ 任何 P2P 实现的护栏只能是
   **"捕获期计数校验 + 整图重捕回退"**，**不能靠 try/except**（decode 是捕获一次重放 N 次，
   死锁发生在捕获期之后的运行期就无从挽回）。
3. **AR 单价必须标口径**，两者可差 1.8 倍：
   | 口径 | 值 | 含义 |
   |---|---|---|
   | **摊薄**（生产，相邻 AR 之间有 ~13.5 µs 计算可藏尾部） | **11.65 µs** | profiler `hcom_allReduce` kernel duration p50 |
   | 摊薄·暴露流时间 | 15.97 µs | `1.2994 ms/步 ÷ 81.36` |
   | **背靠背**（微基准：图内 8 个 AR 无计算间隔） | **18.00 µs** | 本文表格，K=8 剥离地板 |
   > **规则**：微基准测的是背靠背成本，生产测的是摊薄成本，**报数必须标明是哪一种**。
   > 拿 18.00 当 11.65 用会把候选判轻 1.8 倍；反过来会把收益判重 1.8 倍。

### 10.3 EP（all-gather 次数）这一问：4 KiB AG = **16.60 µs** ⇒ EP 永久关闭
* 门槛 **6.2 µs**，实测 **16.60**（4 KiB 与 32 KiB **完全相同**，1.01×）⇒ **2.7×** 超线。
* EP 的 +40 次/步 × 16.6 µs = **+0.664 ms/步**（原按 11.65 记的是 +0.466），
  组扫描毛收益 0.500 ⇒ 净 **−0.164 ms/步**，比原判更负。
* AG 比 AR 便宜 1.4 µs（16.60 vs 18.00），但**"4 KB 与 32 KB 同价"对 AG 同样成立** ⇒
  "成本由次数决定"这条结论对 AG 也成立。

### 10.4 `delete_when`（三条之外永久关闭）
> (a) 有人把"两 rank 推一次 + 成对握手"压到**端到端 ≤6.8 µs**（比 AR 便宜 42%），并在同窗口同协议
> （NPUGraph 背靠背、K=8、480 次重放、A/A）复现；
> (b) 出现**绕开 HCCL 控制面**的通路（自定义 kernel 直写对端 UB，无 send/recv 配对、无 notify 握手）
> 且实测 ≤6.8 µs；
> (c) 集合通信**次数**从 82/步结构性下降，使 `次数 × 单价` 不再是主项 —— **属改调用图，不属换原语**。
>
> 同样的门槛对 EP： (a) 同窗口 `ag` 4 KiB ≤6.2 µs；(b) AG 次数从 +40/步结构性下降；(c) 组扫描收益重新测得 ≫0.500 ms/步。

**逐位性（U 类）**：`torch.add(收到, 自己)` 与 `all_reduce(SUM)` 用 `view(torch.int16)` 后 `torch.equal` 比较，
4 KiB / 32 KiB × 两 rank 全部 `bit_equal=True`、`bit_mismatch_elems=0`、`max|Δ|=0.0`，且重放跟随新输入
⇒ **换原语不改数值**，唯一的门是成本。

## §11 第三轮（2026-12-11）结论摘要 —— 原 `docs/design/round3_comm_20261211.md`（已归档）

> 本节只搬数字与判决，不搬过程。原文退役副本 `.work/qwen4/doc_prune/retired/round3_comm_20261211.md`
> （该文件从未入库，无 sha），四条 `comm3.*` claim 随迁到本节。口径不变：µs = `remon_1210_140311`
> rank0 p50（decode AR n=31731）；每步 83 次 × 12.62 µs = 1.0475 ms，分母 9.42 ms；该 trace 自身步长
> **13.585 ms**（AG 周期 p50）⇒ 只拿它判形状与关键路径，不拿它算 share。

| # | 机制 | 上界 ms/步（算术 + 基准） | 判决 |
|---|---|---:|---|
| R3-1 | 自建通信域 + 对称窗口：`HcclCommConfig`（mode=3 AIV、`aclGraphZeroCopyEnable=1`、symWin 16 GB）→ `HcclCommInitRootInfoConfig` → `HcclCommSymWinRegister(residual, 32 KiB, 1)` | 0.397 = 83 × 4.789；上沿 0.699 = 83 × (12.62 − 4.20)；仍 3 跳 0.274；零拷贝另 ≤0.10 | **仍活，但只在 R2-1 死时选它**。ABI 探针 `sizeof=2280`、offset 288/312/316/2232/320、符号在 `libhcomm.so`；语义只能上卡 |
| R3-2 | 其余 5 档展开引擎 + 算法 env（零代码） | 同族 ≤0.699 | 5 档可跑；`aicpuCacheEnable` 实测已 =1、`deterministic[0]`、算法 `deferred-to-costmodel` ⇒ 三条旋钮今天即死 |
| R3-3 | AICPU 2.57 ms 在不在关键路径 | 暴露 ≤0.031 = 1 × 31.044 µs；**实测 0** | **判死**（R2-2 的 0.32 归零） |
| R3-4 | AG 56.9 µs 的 4.6×（挪进图 / 删掉） | 挪进图 0.0014（1.4 µs/步）；删掉 0.0569（56.887 µs/步） | 挪进图判死；删掉转 R3-5 |
| R3-5 | 复制 `lm_head` | −0.262 = 56.887 µs − 254.3 MB / 797 GB/s（=319.05 µs） | **判死**（二轮只算省一次 AG，没算每步多读 254.3 MB） |
| R3-6 | `o_proj` 去 TP / attention 复制 | −0.679 = 40 × (6.9 µs + 65536 B/5.394 GB/s + 8.4 MB/797 GB/s − 12.62 µs) | **判死**（二轮把 64 KiB AG 按字节记成 ~11.8 µs 且写"净≈0"） |
| R3-7 | 两层一融合 AR（E1）/ 滞后一层（E2） | E1 0.457 = 80 × 12.39 − 40 × (11.42 + 2×0.97) | E1 死（327 对相邻集合里 323 对夹着数据相关 RMSNorm/TopK ⇒ **0/327**）；E2 死于一阶误差（残差增量 O(0.1–0.3)，不是 bf16 eps 0.4 %） |

**三笔零卡实测（护住 0.397 的前提）**：
- **AICPU**：32370 个 `HcclLaunchAicpuKernel` 与 32370 次集合严格 1:1，按 2 µs 间隙切成 **382 个 burst**，
  p50 **81 发/burst**、burst 全长 2601 µs、发间间隙 p50 0（96.3 % 背靠背）⇒ 它是每步开头连续 2.6 ms 的**序幕**。
  三条判据同时成立：① 97.4 %（n=32117）被计算核区间并集覆盖；② burst **首发**结束时它服务的集合还有
  **51.75 µs** 才开始（382 burst 只 2 个负余量）；③ 99.77 %（32043/32117）先于自己的集合结束、burst 末发比
  最后一个集合早 8703.75 µs ⇒ **暴露 0**（上界 31.044 µs/步）"2.57 ms 是通信地板"不成立，除非步时降到 <2.6 ms。
- **AG**：56.887 µs = 3 条 UBDMA（2.056 / 46.040 / 2.055）+ 4 条 SDMA（合计 5.5）+ notify；46.040 µs 搬 248 KiB
  = **5.39 GB/s**，AR 一跳 32 KiB / 2.059 = **15.9 GB/s**；AG 前空隙 **0.75 µs** 与 AR 完全同值 ⇒ **不是 eager**；
  那条跳是 AR 一跳的 22.4 ×（载荷 7.58 × × 每字节 2.96 ×），整次只有 4.6 × 是因为 AR 的 12.43 里另有 5.2 µs 非搬运固定项。
- **3 条 UBDMA 不是同一载荷的分片**：1540 个三元组里 **0/1540** 三跳等长（极差 1.371 µs）；4 KiB `[1,2048]` 与
  32 KiB `[8,2048]` AR **同价**（31731 个 decode AR 里 <11 µs 只有 1 个）⇒ 至少 2 跳是协议/控制，0.397 站得住。
- **R2-1 的死因不是对称窗口缺失**：comm init 时 HCCL 自己已调 `InitSymmetricMemory`（默认 16 GB VA）；缺的是把
  **数据缓冲**注册进窗口，失败签名 `symmetric direct access is disabled on this rank` 属**降级**（AIV 会跑但退回
  UBDMA，r≈1.0）不属失败。这正是 R3-1 与 R2-1 的差别：不是"再试一次"，是把 residual 窗口注册上。

**汇率**：一次集合 ⇔ 12.43 µs × 797 GB/s = **9.91 MB**（4 KiB 与 32 KiB 同价 ⇒ 与载荷无关；与 registry 的 9.3 MB
空机口径互证）。TP=1 的账是**流式账**（7.51 GB/步 ÷ 797 GB/s）不是延迟账 ⇒ 判死不变——"字节账不可靠"只适用于
**延迟**，不适用于贯穿整步的顺序读。

**未测（按影响排序）**：① 对称窗口能否注册普通 `aclrtMalloc` 缓冲（`HcclMemAlloc` 未导出，只验了符号与 ABI）；
② AIV 在 32 KiB / 2 rank 的真实延迟（0.397 是"2 跳超额"模型，不是点估计）；③ 3 条 UBDMA 没有语义标签
（只证"不是分片"，没证"哪条是协议"）；④ 全部计时来自单 trace / 单 rank（n=31731），未做第二窗口复核；
⑤ AG 的 5.39 GB/s 是否被 eager 路径限制，未做同 payload 的 in-graph AG 对照。

> 依据：32370 个 `HcclLaunchAicpuKernel` 按 2 µs 间隙切成 382 burst、p50 81 发/burst、burst 全长 2601 µs。

```claim
id: comm3.aicpu_burst
expr: 81 * 31.044 us
equals: 2.515 ms +/- 0.01
percent_of: {numerator: 81 * 31.044 us, denominator: 9.42 ms} == 26.7% +/- 0.2
direction: lower_is_better
artifact: .work/qwen4/comm_round3/aicpu_path.json#burst_head/n_burst
source: docs/topics/comm.md:392
note: 每 burst 81 发（图内 81 次）；83 口径 = 2.577 ms / 27.3%，两个都藏在计算下
```

> 依据：burst 首发结束时，它服务的那次集合还有 51.75 µs 才开始（p50，382 个 burst 只 2 个负余量）。

```claim
id: comm3.aicpu_lead
expr: 51.75 us / 31.044 us
equals: 1.667 x +/- 0.01
direction: higher_is_better
artifact: .work/qwen4/comm_round3/aicpu_path.json#burst_head/pos0_lead_p50
source: docs/topics/comm.md:405
```

> 依据：46.040 µs 搬 248320 B（124160 × 2 B）= 5.39 GB/s；对照 AR 32768 B / 2.059 µs = 15.9 GB/s。

```claim
id: comm3.ag_bw
expr: 248320 B / 46.04 us
equals: 5.39 GB/s +/- 0.05
direction: higher_is_better
artifact: .work/qwen4/comm_round3/ag_decomp.json#ag/ub_sum/p50
source: docs/topics/comm.md:416
note: 248320 B = 124160 × 2 B；46.04 µs 是 AG 三条 UBDMA 里最长的一条
```

> 依据：省一次 AG 56.887 µs 减"复制 `lm_head` 每步多读 254.3 MB（124160×2048×2÷2）@797 GB/s = 319.05 µs"。

```claim
id: comm3.lmhead_net
expr: 56.887 us - 254.3 MB / 797 GB/s
equals: -0.262 ms +/- 0.005
direction: higher_is_better
artifact: .work/qwen4/comm_round3/ag_decomp.json#ag/dur/p50
source: docs/topics/comm.md:428
```

> 依据：一次集合的延迟 12.43 µs × 797 GB/s = 9.91 MB（空机口径互证：18.10 µs × 515 GB/s = 9.3 MB）。

```claim
id: comm3.exchange_rate
expr: 12.43 us * 797 GB/s
equals: 9.91 MB +/- 0.02
direction: neutral
source: docs/topics/comm.md:439
note: 一次集合的延迟换成顺序读的字节数；4 KiB 与 32 KiB 同价 ⇒ 与载荷无关
```
