# 决策日志（decision log）

> **一句话**：本仓所有**判决**的一行摘要——试过什么、判了什么、数是多少、怎么才能翻案、全文在哪。
>
> **它和 [`optimization-registry.md`](optimization-registry.md) 的分工**：登记表是**活的门禁**
> （"再做一次"的提案必须先推翻 §2 的证据）；本文是**判决的完整索引**——包括登记表没收录的
> 历史 sprint、模型 bring-up、以及**被撤回的数字**。两者冲突时以登记表为准（它是唯一判死依据）。
>
> **怎么用**：
> - 想重开一项 → 读该行的"证伪 / 重开条件"列；条件不成立就不要再提。
> - 章节锚点：`#go`（已采纳）、`#no-go`（判死）、`#retracted`（撤回）、`#untested`（未测/预注册）、
>   `#method`（口径纪律）。引用某条判决时用 `docs/decision-log.md#<锚点>`。
> - 想找一个数 → 末列的 `sha:path` 是**全文位置**，`git show <sha>:<path>` 逐字取回（这些文档已
>   从工作树退役，见 [`archive-index.md`](archive-index.md)）。
> - 想引用一个数 → 必须连**基准**一起抄（分子/分母、哪个 kernel、哪个窗口、哪个并发）；
>   只抄数字的引用一律视为无效（`development-rules.md` §0.3.1）。
>
> **口径**：`P_peak = 371.71 TFLOPS`（cube）、HBM 冷态 1.22 TB/s、UB 248 KiB、L1/cbuf 512 KiB、
> 28 cube / 56 vector 核。trace 绝对值偏高约 30 %，**只做同进程/同窗口比值**；**禁止跨 rank 求和**；
> 跨窗口折算禁止（契约 §2.7/§5）。日期取该判决首次成文的文档日期。
>
> 规模：171 篇 tracked 文档 → 18 篇 + 本文 + 归档索引；本文收 **89 条判决**（GO 11 / NO-GO 58 /
> RETRACTED 15 / 未测 5）+ 6 条口径纪律。

---

<a id="go"></a>

## §1 GO —— 已采纳（默认开，或作为 opt-in 能力在树里）

| 日期 | 试了什么 | 判决 | 数字（带基准） | 证伪 / 重开条件 | 全文 |
|---|---|---|---|---|---|
| 2026-12-10 | 超连接三算子替换：入口混合 + 最终注入 + 分组统计，换出 `aclnnTextGatedResidual` | GO（默认开，`hc_mix`） | 设备侧 3150.6 → 1651.0 ms（**−53 %**）；步墙钟 20.64 → 18.78 ms（−9.0 %）；c=16 吞吐 **+11.1 %**、TPOT −9.1 %、TTFT p99 −16.4 %（同机配对） | 跨实现**不要求逐位**；任一形状若与厂商算子逐位不同，只是精度档问题（见本文 §3 的精度口径）。回退：`TILEINFER_DISABLE_HC_MIX=1` | `99beea9 docs/optimization-registry.md` §1（R37/R41/R42） |
| 2026-12-10 | 统计量融合进合并算子（不再单发一次读 62.92 MB 的核） | GO | 调用 81 → **2 次/步**；**−4.33 ms/rank** | 若 stats 与 `down` 的归约顺序必须改 ⇒ 变 U 档，须重开精度案 | 同上 §1（P7） |
| 2026-12-10 | 上投影权重常驻（GM→L1 流量） | GO | 270.3 → **154.1 MB**；282.6 → **216.8 µs**（同核 A/B） | 常驻受 UB/L1 容量约束，改 tiling 需重测 | 同上 §1（P0c） |
| 2026-12-10 | 下投影 BM 32 → 96 | GO | 166.85 → **98.87 µs（−40.7 %）** | BM 合法上限 96（112 爆 UB） | 同上 §1（C1） |
| 2026-12-10 | 下投影分档发射（28×96 满波 + BM=64 尾档） | GO | down **0.9575×**、整条 `hc_mix` 0.986–0.989×；逐位 **68/68 组** | 与 split-K 是同一杠杆，不要再单独提 | 同上 §1（R43/R45/R47） |
| 2026-12-10 | 压缩算子按行分派（rows ≤ 256 走厂商） | GO | 设备侧 **3.54× @3840 行**；decode 亏损消失 | 阈值随形状漂移，需同窗口复测 | 同上 §1（R34/R38） |
| 2026-12-10 | 起服 bring-up 收敛进 `install()` + 弱计划 fail-closed | GO | 起服 **5/5 通过**；弱计划不再静默降级 | 新模型接入必须重跑 5/5 | 同上 §1（R29/R31） |
| 2026-12-11 | QSA 步前链融合 W1（`step.prep.qsa`）**默认开** | GO（默认开）；**INCONCLUSIVE**（不计收益） | host 侧中位 **−210 µs/步**（6/6 同号、p=0.0156，门槛 200 µs）；端到端 **−238 µs/步 = 2.0 %**，**低于 900 µs/步 计收益线** ⇒ 不得写进"快 X %" | 计收益门槛 900 µs/步不变；重开需给出 ≥900 µs 的端到端配对证据 | `10d4d3a docs/optimization-registry.md` §1（R84/R103） |
| 2026-12-11 | 端到端四臂交替：纯厂商臂 vs 我们默认臂 | GO（−2.8 %） | c=1 **10.25 vs 10.57 ms**、c=8 **13.44 vs 13.86 ms**（同负载窗口）；**先前 −6.7 % / −8.8 % 作废** | 换窗口必须重新配对；跨窗口折算禁止 | 同上 §1（8b，R110/R112） |
| 2026-12-11 | `spec.mtp` 投机解码（plan 驱动 opt-in，U 档） | GO（opt-in，默认关） | TPOT **10.29 → 6.72 ms（−34.7 %，c=1）**、吞吐 **92.8 → 133.7 tok/s**；代价 TTFT 36 → 51 ms、HBM +536 MB；接受率 93.8 % | 默认开的判据见 §4 P7；U 档 ⇒ "逐字节相同"不能当门禁 | `7b04de4 docs/notes/mtp-trial.md` §8–§12 |
| 2026-12-11 | `hc_combine` 扁平 grid TileLang 核 | GO（decode 带） | decode 带快 **24–38 %**（同进程交替） | 形状/并发越出 decode 带需重测 | `10d4d3a docs/optimization-registry.md` §2.7.5 |

<a id="no-go"></a>

## §2 NO-GO —— 已判死（**不要再提**，除非推翻该行证据）

| 日期 | 试了什么 | 判决 | 数字（带基准） | 证伪 / 重开条件 | 全文 |
|---|---|---|---|---|---|
| 2026-12-10 | 通信按行切块 + 双流重叠 | NO-GO | 切块本身 **+12.2 %**（N=2）；收益上限 0.8 %；ACL graph 下集合通信被**静默丢弃**（buffer 全 1 仍返回 1.0） | 需要平台先修 graph 下的集合通信可见性 | `99beea9 docs/optimization-registry.md` §2（R44） |
| 2026-12-10 | 下投影 split-K | NO-GO | 与"分档"同一杠杆（KS2+tiered ≈ tiered 单独）；块内两累加器在 BM=96 **爆 UB**（288 > 248 KB） | 只有换累加策略（改算术 ⇒ U 档）才可能重开 | 同上 §2（R43） |
| 2026-12-10 | BM 取 68/69/70/72（凑满波） | NO-GO | M 必须 `%16==0` 且 cube 分形 32 对齐；68–72 能编译但**算错**（cos vs fp64 = **0.311**） | 不可重开（硬件分形约束） | 同上 §2（R43） |
| 2026-12-10 | BM = 112 / 120 | NO-GO | 112 爆 UB（2483712 > 2031616 bits）、120 爆 MLIR ⇒ 合法上限 **96** | 不可重开（容量） | 同上 §2（R43） |
| 2026-12-10 | 用 prefill 的 `E_hit` 代替 decode | NO-GO | prefill `E_hit` ≈ 256（近全命中），decode 是 8–32 token ⇒ 不是同一分布 | 无（分布不同） | 同上 §2（推理） |
| 2026-12-10 | hc 三核合并（stats + down + up 合一） | NO-GO | `part[8,8,256]` 是结构性 GM 中转；`up` 每 program 需全量 `lr` ⇒ 要 grid barrier，Triton-ascend 没有；即使 down+up 合也只省 **160 KiB/call = 1.6 %**；发射项 **162 × 1.1 µs = 178 µs**，而**图内实测跳间隙合计仅 3.6 µs/步** | 只有 TileLang 的 grid barrier（0.150 µs/次）可用时才重议，且仍要过 300 µs 立项线 | `10d4d3a docs/design/hc_fuse3.md` §0 |
| 2026-12-10 | 把 `aic_mte2` 0.65–0.75 读成"带宽受限" | NO-GO（口径判决） | 真因是**占用受限**：down grid **8/28**、up **16/28**；同批 kernel 在 prefill（grid=28）上 mte2 达 0.924/0.897 | 读 mte2 前必须先看 grid 占核数 | 同上 §2（R60 更正） |
| 2026-12-10 | 用错分母算 hc 三核"占比 15 %" | NO-GO（口径判决） | 该块暴露 1.438 ms 的正确份额是 **7.08 %**（分母 20.307 ms 步时）；15 % 需要 9.59 ms 的分母（另一窗口） | 契约 §2.7 禁止跨窗口折算 | 同上 §2（R60 自我更正） |
| 2026-12-10 | `up` kernel 的带宽口径 | NO-GO（口径判决） | trace 漏算 `part` 被 16 program 重读的 1 MiB/call ⇒ 该核被**低估 25.7 %**；真实 GM→L1 **713 GB/s = HBM 58 %**（非 46.5 %）；`exposure.py` 把 MiB 标 MB ⇒ 全表 GB/s 偏低 4.6 % | 修工具后重算全表 | 同上 §2（R60 更正） |
| 2026-12-10 | 把"chunk 间隔中位数"当 TPOT、`len(stamps)` 当 token 数 | NO-GO（工具 bug，最贵一次） | 投机一步吐 1–2 token 时中位数报**半步时**、token 数少算 ⇒ 同一份服务被读成 "TPOT +20 %、吞吐 −21 %"；改用 `usage.completion_tokens` 与 `(last−first)/(tokens−1)` 后 **10.29 → 6.72 ms（−34.7 %）** | 任何投机/合批改动必须同时报"每步"与"每 token"，token 数只认 `usage` | 同上 §2（R138/R140/R141） |
| 2026-12-10 | 让张量常驻 L1 以减少搬运 | NO-GO | 本芯片**无 L1→UB 通路**；常驻 UB 受 248 KiB 限制（BT0 ≥ 8 放不下） | 硬件事实，不可重开 | 同上 §2（R48） |
| 2026-12-10 | 上投影"换驻留操作数"（x 常驻） | NO-GO | `x` 本来只读一次；换后 GM→L1 **332.1 vs 154.1 MB**、同进程 A/B **1.103×** | 不可重开 | 同上 §2（R48） |
| 2026-12-10 | 让厂商 `GroupedMatmulV5` 省字节（跳空专家 / 稀疏 GMM / 少读权重） | NO-GO | gate_up **27.2 µs**、down **20.1 µs**；若真读 256 专家需 **420 µs**（快 15×）⇒ kernel 只读命中专家；反推字节 gate_up ≤33 MB、down ≤24 MB，**均已贴 HBM 峰值** | 除非 `aic_mte2_ratio` 实测 > 0.9（现在 0.207/0.184） | 同上 §2（R89） |
| 2026-12-10 | 用「耗时 × 峰值带宽」反推 `E_hit` / 判定带宽受限 | NO-GO（方法） | 27 µs × 1.22 TB/s = 33 MB，实测 **6.7 MB**（差 5 倍）；必须读 `aic_mte2_ratio` | ratio < 0.5 一律不许称"贴峰值" | 同上 §2（R97） |
| 2026-12-10 | 用 Python 插桩测 `E_hit`（6 个候选入口） | NO-GO | 真机 eager 下**十一处全冷**（`hits_total=0`、`unresolved=0`、`errors=0`）⇒ MoE 派发不在这些 Python 入口 | 结论已由寄存器读数替代 | 同上 §2（R85–R88） |
| 2026-12-10 | 图模式下用 Python wrapper 采 `E_hit` | NO-GO | 图重放不过 Python，wrapper **`calls=0`**（不是 `skipped_capture`） | 不可重开 | 同上 §2（R85） |
| 2026-12-10 | 「batch 1→32 步时只涨 1.66 倍 ⇒ 权重全读主导」 | NO-GO（自我更正） | 增长来自激活/计算；权重读取量由 trace 直接证否（27 µs ≪ 420 µs） | 不可重开 | 同上 §2（R88） |
| 2026-12-10 | MoE 稠密化（gather 命中专家 + 一次 GEMM 取代 256 组 GMM） | NO-GO | `E_hit=4`：gate_up 24.4 → 13.3 µs、down 18.6 → 10.0 µs，但只有固定 `E_max=8` 能落地 ⇒ 实际 **0.24 ms/步**（占 exposed 7 %）；`E_hit ≳ 12–16` 时翻负 | 低于 300 µs 立项线 ⇒ 不做 | 同上 §2（R55） |
| 2026-12-10 | P2P 替代 allReduce | NO-GO | **525 vs 402 µs**（更慢） | 不可重开 | 同上 §2（R6） |
| 2026-12-10 | reduce-scatter + all-gather | NO-GO | **571 vs 511 µs**（更慢） | 不可重开 | 同上 §2（R6） |
| 2026-12-10 | 代数消除通信 | NO-GO | bf16 边界不成立；精确版 **+28.8 %** | 不可重开 | 同上 §2（R6） |
| 2026-12-10 | 压缩算子端到端收益 | NO-GO | 占比仅 2.24 %、上限 1.4 %；实测 TPOT **+1.1 %（变慢）** | 不可重开 | 同上 §2（R35） |
| 2026-12-10 | QsaUnion 中间缓冲直传 | NO-GO | 整趟只值 **15.0 µs = 4.8 %** | 不可重开 | 同上 §2（R30） |
| 2026-12-10 | 下投影权重流量压缩（160×） | NO-GO | 时间只 **−1.08 %**（L2 兜住；阈值 16 %） | 不可重开 | 同上 §2（R25） |
| 2026-12-10 | 上投影重定块 v2 / 解耦 GEMM | NO-GO | **1.397× 更慢**且结果不一致 | 不可重开 | 同上 §2（C1） |
| 2026-12-10 | DeepEP 式跨机 all-to-all 重叠 | NO-GO | 本机**无 URMA**（无 `ubcore`、无 `/dev/ub*`），只有 `ubdevshm` | 换机器才可能重开 | 同上 §2（R20） |
| 2026-12-10 | DeepInfer 异步调度 | NO-GO | 需 850E 超节点 + torch 2.13；当前不满足 | 同左 | 同上 §2（R20） |
| 2026-12-10 | FlashMLA 类注意力替换 | NO-GO | 形状写死，ROI **1.6–1.8 %** | 不可重开 | 同上 §2（R20） |
| 2026-12-10 | 把自定义算子 C++ 化以降发射开销 | NO-GO | 只对 prefill 有意义（解码在图内）；prefill 占 c=8 负载的 **1.5 %** | 不可重开 | 同上 §2（R46） |
| 2026-12-10 | 换集合通信原语（allReduce → 双向交换 / P2P） | NO-GO | 32 KB decode 形状下 HCCL 本来就选 `AicpuAllReduceSoleMeshOneShot`（= 双向交换 + 本地加，42/42）；手写 P2P 输 **1.37–1.45×**（eager 0.66×、图 0.69×） | 不可重开 | 同上 §2（R15/R50/R54） |
| 2026-12-10 | 合并每层两次集合通信 | NO-GO | 省 0.44 ms/步（2.3 %），但相邻集合间距 p10 128 µs、中位 176 µs、`<50 µs` 的对数为 **0** ⇒ 每层净 −117 µs ⇒ **每步 −4.7 ms（负收益）** | 不可重开 | 同上 §2（R50） |
| 2026-12-10 | 降 `HcclLaunchAicpuKernel` 提交成本 | NO-GO | 31.7 µs 与 payload 弱相关（480× 只升 1.9×），**86 % 已与计算重叠**，边际暴露 0.077 ms/步 ⇒ 上限 0.4–2.1 % | 不可重开 | 同上 §2（R50） |
| 2026-12-10 | 跨层权重预取进 L2 | NO-GO | 一层权重 = MoE 78.7 MB + 稠密 36.8 MB = **115.5 MB > L2 112 MB**；L2 命中只比冷读便宜 10 %，全命中也只 **−0.74 %** | 不可重开 | 同上 §2（R52） |
| 2026-12-10 | 合并每层 2 次 `GroupedMatmul` | NO-GO | `gate_up → SwiGLU → down` **串行依赖**；厂商在逐字节相同 shapes 上也是 2 次 | 不可重开 | 同上 §2（R52） |
| 2026-12-10 | 把 6 个小核并进 `GroupedMatmul` | NO-GO | 6 个里**只有 2 个能并**；天花板 **−1.02 %**，扣 prologue 后现实 0.2–0.8 % | 不可重开 | 同上 §2（R55） |
| 2026-12-10 | 平衡两 rank 的计算相位差 | NO-GO | 慢侧等待**完全被对端计算遮住**、不进步墙钟（墙钟 = max(两 rank)） | 不可重开 | 同上 §2（R54） |
| 2026-12-10 | 把 allReduce 放到第二条流做重叠（D-A） | NO-GO | decode allReduce union **582.48 ms = 9.03 % decode 墙 / 7.18 % 总墙**；与计算流重叠 **0.0 ms**、暴露/占用 1.00 ⇒ **合法重叠 ≈ 0**（数据依赖） | 除非 row-parallel 结果能在下一层 GEMM 前到齐（结构性） | `7b04de4 docs/design/overlap_and_metadata.md` §D-A |
| 2026-12-10 | metadata 整数链融合（106 op/步）（D-B） | NO-GO（先验） | device 0.776 + 间隙 0.689 = **1.465 ms/步（8.70 % 步墙）**，但每次发射只值 1.13 µs ⇒ 全融上限 **~0.12 ms/步（1.2 %）**，低于 3 % 线 | 间隙 6.5 µs/op 的成因仍未知；先解释它才可能重开 | 同上 §D-B |
| 2026-12-10 | 微批流水（把 batch=8 切成 M 片造独立工作） | NO-GO（实测，非推断） | b∈[4,8] 是**平台**：`TPOT(8)/TPOT(4) = 0.9993`；`S′ = 2·TPOT(4) − TPOT(8) − T_prep = +11.384 ms` vs 预算 0.379 ms ⇒ **超 30×**；可藏 reduce 仅 1.052 ms/步 | 除非 b∈[4,8] 不再是平台（需重新测 TPOT 曲线） | `7b04de4 docs/design/microbatch_pipeline.md` §4.6 |
| 2026-12-10 | MC2 融合开关 A（`enable_fused_mc2`） | NO-GO（现状） | TP=2 且 **无 EP** 时 `select_moe_comm_method` 直接返回 ALLGATHER（`ascend_forward_context.py:434-435`）⇒ 开关只剩"把 MoE 权重 cast 成 NZ"这一个副作用；上界 0.4175 ms/步拿不到 | 只有先立 EP 基线才可能重开（那是第二个变量） | `99beea9 docs/design/mc2_shared_overlap.md` §0 |
| 2026-12-10 | 「空转 19.75 % / 12.91 %」两个数 | NO-GO（不可引用） | 分母是 **profiled 墙钟**；同进程六臂定标 profiler 税 **+13.6 % p50 / +24 % mean**（11.626 → 13.20 ms），税全落在窗口外的间隙 ⇒ 那两个数不可用于结论 | 引用必须换成 `idle-truth` 的区间：真空转 **[0 %, 5.9 %]** | `99beea9 docs/notes/idle-truth-20261210.md` §2 |
| 2026-12-10 | 用图模式消空转 | NO-GO | decode 图内覆盖已 **98.15 %**；383 个 `MODEL_EXECUTE→WAIT` 窗口内空转仅 88.8 ms（5.5 %）；确定可覆盖 90.3 ms（1.11 % 墙 / 5.6 % 空转），**不可覆盖 71.6 %** | 不可重开 | `99beea9 docs/notes/idle-split-20261210.md` |
| 2026-12-10 | 把 `mix.hc` 的 band 扩到 24..512 | NO-GO | 图内"只有 9.8 % 调用走 ours"是 band `[17,1023]` 判定；46 个尺寸上 `vendor/ours` = 1.026…0.948，**全在 1.15 门以下**（P6 复测 32–256 慢 1.26–1.63×） | 除非某个尺寸的 vendor/ours ≥ 1.15 | `10d4d3a docs/design/textgated_residual.md` §7.5 |
| 2026-12-10 | 冷启动 P2（DSV4.1，H2D 下界） | NO-GO | H2D 下界 **5.38 s** ⇒ 判死，需多卡/更大 HBM | 换硬件才可能重开 | `f211bf3 docs/notes/dsv41-final-report.md` |
| 2026-12-10 | MoE 稠密路径微基准（绕开 256 组） | NO-GO（MARGINAL 也不够） | `E_hit=4`：gate_up 24.4 → 13.3 µs、down 18.6 → **10.0 µs**，而 GO 要求 down **≤ 8 µs** ⇒ **结构性不可达**（差 1.3 µs + 2.0 µs 两笔） | 只有 down 侧"gather + 一次 mm"的结构被改掉 | `7b04de4 docs/notes/moe-dense-probe.md` |
| 2026-12-11 | HC decode 占用扫描 E1（`_dot_config` 的 KS/CB/只切 N） | NO-GO | 合计 **1.286 ms/步，比基线多 0.216**；三档判据里落在"省 < 0.10 ms/步" | 现网 KS=8/CB=128 已在最优点；改 tiling 需重测 | `7b04de4 docs/notes/hc-dot-occupancy.md` |
| 2026-12-11 | V2 探针：手写两卡交换 + 融合归约（per-collective ≤ 6.2 µs 的目标） | NO-GO | **B/C 两臂在本平台不可实现**：接收侧 AI 核读对端写过的内存会读到旧值（不是慢，是不能） | 需要平台提供跨卡内存可见性原语 | `99beea9 docs/notes/comm_v2_probe.md` |
| 2026-12-11 | Host 侧自旋（`VLLM_USE_SPINLOOP_EXT` / `busy_loop_s=0`）拿回 12.5 % 空转 | NO-GO | 三证合一：`spinloop.abi3.so` 的 ELF `NEEDED` 含 CUDA 库而服务 venv 是 torch 2.10.0+cpu ⇒ `import` 必抛；`busy_loop_s` 1→0 的 TPOT 是 **+0.23 % / −0.01 %**；1211 trace 有 **2.59 ms/步**固定量且 `enqueue_output` 在空隙 **97–99 %** 才启动 | 动它必须改 vLLM 源码 = 硬约束禁止 | `10d4d3a docs/notes/host-spin-dead-end-20261211.md` |
| 2026-12-11 | EngineCore 主线程 1 核当优化对象 | NO-GO（对 TPOT） | **88–90 %** 是 `spin_until_readable` 的 `sched_yield()` 等待循环、与 worker 前向完全重叠；真正属 EngineCore 的工作只 **0.90 ms/步（c=1）/ 1.46 ms/步（c=8）** | 对 CPU/功耗/共置密度仍是真方向（W 档），对 TPOT 不成立 | `99beea9 docs/notes/enginecore-hotspot.md` |
| 2026-12-11 | prefill 侧 `TextGatedResidual`（服务形状 T=640） | NO-GO（服务形状） | T=640 实测 **154.5 vs 156.60 µs = −1.3 %**；设计里 `2.26× @ T≈7681`、`1.700× @ 3840` **不能外推**到 640；整窗省 90.9 ms = 窗口的 **2.2 %** | 除非服务形状变成 T≈3840 以上 | `10d4d3a docs/design/prefill_textgated_20261211.md` §0.0 |
| 2026-12-11 | 把 MTP 权重摊薄到 k 个 token（2.03 GB/步） | NO-GO（默认开） | MTP 把 FULL 图从 51 → **50** 张（PIECEWISE 仍 51/51）；摊薄净收益要接受率与 k 同时成立，实测收益只体现在 TPOT（−34.6 %）而 TTFT 变差 ⇒ 保持 opt-in | 默认开判据见 §4 P7 | `10d4d3a docs/design/mtp_weight_amortization.md` |
| 2026-12-11 | 把 MoE 的 pad 折进 dispatch（30 行提案） | NO-GO（钩子内） | 钩子内最优 **0.27 ms/步**（< 0.45 立项判据）；核本身赢 2–3 倍（gate_up 7.87 vs 24.3 µs、down 5.88 vs 18.6 µs），但建表 5.65–6.8 µs/次 × 2/层吃掉收益 | 需要改 dispatch 层（= 越过钩子边界）才可能重开 | `99beea9 docs/design/moe_compact_dispatch_proposal.md` |
| 2026-12-11 | 反方评审：`moe_compact_ub_gather` 的 c=16 论证 | NO-GO（论证错误，结论保留） | "M=128 有 ≈101 个专家" ⇒ 需读 318 MB，实测该层只 **53.55 µs** ⇒ 要 **5.9 TB/s**（峰值 4.8×，不可能）⇒ 真实 `E_hit ≈ 14–22`；方向对、量级差 **5–6 倍**（实际只差 1.15×：61.8 vs 53.55） | 引用该设计时只准用 `E_hit ≈ 14–22` | `10d4d3a docs/notes/review_moe_ub_gather_20261210.md` §0.3 |
| 2026-12-11 | `causal_conv1d_update_npu` 缺失的 warning 当阻塞 | NO-GO（误判） | Qwen4 decode conv 走 `fla_npu` 的 `aclnnCausalConv1d`（每层每步 1 核、**7.6 µs**）；同窗 decode FULL 图 **51/51** 捕获成功且 replay 在用 | 不可重开 | `99beea9 docs/notes/causal-conv1d-fallback.md` |
| 2026-11-12 | Qwen3.6 长上下文 L5（262K） | NO-GO | L1–L4 + G2(32K 图) 通过；**L5 262K 判不过** ⇒ 全仓验收上限统一降为 **128K**，L5 数据不作任何模型验收结论 | 换模型/换卡才可能重开 | `dfebf33 docs/notes/m1-long-context.md` |
| 2026-12-02 | Nemotron chunk_scan persistent 内核 | NO-GO（不保留） | 归档到 `/tmp`；同口径 A/B 翻案为 **+9.7 %**；拟合值跨块成本被实测墙钟 **193–251 µs/块**（5–6 倍）否证 | 不可重开 | `5d0d684 docs/notes/nemotron-chunk-scan-opt-20261202.md` |
| 2026-12-04 | Nemotron 4K×8 的 **1.5 s TTFT 门** | NO-GO（结构性不可达） | 与 8K×8 的 3 s 门（**2.851 s 通过，余量 5.0 %**）必须并列读；五项落地、四项主动放弃 | 只有换并行/换卡 | `5d0d684 docs/notes/nemotron-4k-gate-20261204.md` |
| 2026-12-04 | Nemotron 量化（fp8/int8） | NO-GO（硬约束） | 用户级禁令：任何以精度换吞吐的手段不做 | 不可重开 | `5d0d684 docs/notes/nemotron-quant-and-census-20261204.md` |

<a id="retracted"></a>

## §3 RETRACTED —— 撤回与更正（数字错了；结论或保留或改判）

| 日期 | 撤回了什么 | 判决 | 更正后的数字（带基准） | 为什么会错 / 重开条件 | 全文 |
|---|---|---|---|---|---|
| 2026-12-10 | "空转 19.75 %（prefill 19.75 % / decode 82 %）" | RETRACTED（数） | 真空转 **≤0.4 ms/步**；区间 **[0 %, 5.9 %]**（无 profiler 步墙钟 11.59–11.73 ms） | 分母用了 profiled 墙钟（税 +13.6 %；税落在**窗口外**的间隙） | `99beea9 docs/notes/idle-truth-20261210.md` §1.4/§2 |
| 2026-12-10 | "主机忙轮询吃掉 25.5 %（2097.4 ms / 8.11 s）" | RETRACTED（数） | 机制成立（`multiproc_executor.py:1188→:1193`、`shm_broadcast.py:844→:209`），但 **25.5 % 不可引用**（py-spy + tracer 放大了 GIL 竞争）；无 profiler 稳态下设备每步并集 11.94–12.02 ms ≈ `TPOT_off` 11.63 ms | 采集方式本身改变被测量 | `7b04de4 docs/notes/host-stall-investigation.md`；更正见 `idle-truth` §3.2 |
| 2026-12-10 | "hc 三核占 15 %" | RETRACTED（分母） | **7.08 %**（1.438 ms / 步时 20.307 ms） | 15 % 需要 9.59 ms 的分母 = 另一个窗口 | `10d4d3a docs/design/hc_fuse3.md` V6 |
| 2026-12-10 | "Matmul 有 255 ms headroom" | RETRACTED（上界） | 真正的约束是 `aic_mte2` **80.4 %** ⇒ 只能压 **19.6 % = 139.1 ms**；而 552.75 GB / 709.6 ms = 63.8 % 峰值 | 用峰值带宽减出来的 headroom 不是可达量 | `99beea9 docs/notes/bottleneck-20261210.md` §Q4 |
| 2026-12-10 | "MoE 字节优化判死" | RETRACTED（结论作废） | `aic_mte2_ratio` 实测 gate_up **0.207**、down **0.184**、`aic_mac_ratio` 0.095 ⇒ **不是带宽受限**；27.1 µs 里只有 5.5 µs 在搬数据（≈6.7 MB，`E_hit≈3–4`），有效带宽 247 GB/s（峰值 20 %） | 原结论建立在"DMA 全时段满速"假设上 | `99beea9 docs/optimization-registry.md` §2（R96–R97） |
| 2026-12-10 | "历史纯厂商基线 TPOT 10.55 ms" | RETRACTED（不可用） | 现行可用基线 **V = 10.92 ms（c=1）/ 14.86（c=8）**，与历史 +3.5 % | `plan_vendor.json` 同一次运行里 worker 计划不同（fork bug），今天 fingerprint 已变 ⇒ 无法复现 | 同上 §2（R110/R112 复核） |
| 2026-12-10 | "W1 设计预测 0.84–1.05 ms/步" | RETRACTED（高估） | 实测端到端 **−238 µs/步（2.0 %）**，设计预测高了 **3.5–4.4 倍** | "链的暴露时延" ≠ "融合能消掉的时延"；融合后 3 次发射仍要等 metadata 就绪 | 同上 §2 |
| 2026-12-10 | "温度=0 时投机输出与贪心逐 token 相同" | RETRACTED | 不成立：MTP 真跑起来后 8 条 prompt 只有 **1/8**（n=1）、**2/8**（n=2）逐字节相同；分歧处 top1/top2 只差 0.125–0.375（精确并列） | target 在 verify 前向与纯 decode 前向不逐位相等 | 同上 §2（R61/R62） |
| 2026-12-10 | "两轮 kernel 表的绝对毫秒可直接比" | RETRACTED（口径） | 18:21 轮 **被扰**（空转 5.98 %/10.01 % 含仪表税），只有 18:33 安静轮的数字可引用；两轮排序/瓶颈类型一致、绝对值差 **2.5–4.4 %** | 探针重量不同（0.61 vs 1.135 ρ） | `99beea9 docs/notes/kernel-table-20261210-mon1833.md` |
| 2026-12-10 | "scan 占 Nemotron prefill 30 %+ / scan 是 HBM 瓶颈" | RETRACTED | scan 的真实 HBM 流量**没有可信计数** ⇒ 两个结论都不再成立 | 计数器缺失 | `5d0d684 docs/notes/nemotron-phase-tables-20261204.md` |
| 2026-11-16 | "DSV4.1 层 16 的发散是环境噪声" | RETRACTED | 差异是 **1–2 个 bf16 ULP**（设备 matmul/归约 lowering vs CPU，fp32 在 Ascend 非原生） | 噪声假设不成立 | `f211bf3 docs/notes/dsv41-facts.md` §25.11 |
| 2026-12-10 | "压缩后重测 0.5 % 都不到 ⇒ 省了 0.5 %" 类小幅结论 | RETRACTED（方法） | 同进程 op 级 A/B 的噪声地板 0.5 %；**<10 % 的改动必须同进程 A/B 才能下结论** | 跨起服/跨窗口的差不可用于 <10 % 的效应 | `c8ce5c2 docs/notes/perf-comparison-rules.md` |
| 2026-12-10 | "profile 捕获的墙钟可以直接算 TPOT" | RETRACTED（方法） | profiled TPOT **不是**性能数字；py-spy 期间更不是（A 比 C 慢 1.78×） | 只有无 profiler 的 p50 11.61 ms / mean 11.60 ms 可用 | `99beea9 docs/notes/remonitor-20261210.md` |
| 2026-12-10 | "c=16 的 13 % 离散是机器噪声" | RETRACTED（归因） | 13 % 的离散**主要来自"每起服只测一个窗口"**；同进程连续 5 窗 vs 跨起服 2 进程分开量后才定界 | 采样设计问题，不是硬件 | `10d4d3a docs/notes/c16-repeat-20261211.md` |
| 2026-12-10 | "MTP 的 −6.7 % / −8.8 %（两次跨窗口）" | RETRACTED（作废） | 纯厂商臂重测：c=1 **10.57 / 10.54**、c=8 **13.86 / 13.80**；我们 c=1 **10.25**、c=8 **13.44** ⇒ **−2.8 %** | 跨了负载窗口，且"vendor plan"因接缝与 plan 解耦而并非纯厂商 | `99beea9 docs/optimization-registry.md` §1（8b） |

<a id="untested"></a>

## §4 未测 / 预注册（判据已写死，卡时未花）

| 日期 | 准备试什么 | 判决 | 判据（写死） | 证伪 / 重开条件 | 全文 |
|---|---|---|---|---|---|
| 2026-12-11 | MTP（`spec.mtp`）是否应**默认开启**（P7 协议） | 未测 | 24 条自然文本 prompt、≥10 个有效轮；M1 的 TPOT 改善 **≥20 %** 且 R3/R4/R5 全过 ⇒ 默认开 | **FALSIFIER**：改善 <20 % 或 R3/R4/R5 任一失败 ⇒ 判"按负载 opt-in"，保留全部原始 JSON。CPU 只能验证 schema/分词/判据算术，**不能**证明无损 | `96c22f9 docs/design/mtp_p7_decision_20261211.md` §4 |
| 2026-12-11 | Qwen4 QSA 元数据融合 A0（元数据发射 110 → 11） | 未测（默认关） | device `hits>0`、命中率 ≥0.85、`fallbacks==0`、端到端 **≥900 µs/步**；CPU 侧逐位已全绿 | 四项设备判据一项不过 ⇒ 不计收益 | `7b04de4 docs/design/qwen4_meta_fuse.md` §8 |
| 2026-12-10 | `hc_mix` 用 TileLang 单核（grid barrier）取代两核 | 未测（原型已测，未接线） | 成本：mask 重建 + `lr` 落 GM + barrier（实测 0.150 µs/次）；收益：少一次发射 | 若净收益 <300 µs 立项线 ⇒ 不做；T=8 实测已有 25.53（厂商）/ 60.46（两核）/ 32.86 µs（TL 融合） | `99beea9 docs/notes/tilelang_barrier_price.md` §0 |
| 2026-12-10 | MC2 的 B 臂（`multistream_overlap_shared_expert`） | 未测（conditional-go，先做） | 上界 **0.456 ms/步**（vs A 的 0.4175）；精度档 **W（逐位）**，附 3 条反例风险 | 多流 + FULL graph 的捕获风险需先验；图捕获报错即停 | `99beea9 docs/design/mc2_shared_overlap.md` §0 |
| 2026-12-11 | `moe_compact_ub_gather` 在 c=1 的落地（R=8、`E_hit` 3–8） | 未测（条件 go） | 每层 **28.83–29.84 µs**、省 0.52–0.56 ms/步（下界口径），c=1 TPOT −4.7 %…−5.0 %；动态基址 ≤0.1 µs/次 | 掉到 >42 µs（不比厂商 42.59 好）⇒ 判死；R=16 打平、R=32 判死、M=128 判死且不接线 | `10d4d3a docs/design/moe_compact_ub_gather.md` §0.1 |

<a id="method"></a>

## §5 口径纪律（不是判决，但重开时必须遵守）

| 日期 | 规则 | 由来 | 违反它的后果 |
|---|---|---|---|
| 2026-12-10 | **一个数必须带基准**：`Δ = A_after − A_before`、`ratio = X / Y`、`share = a / total`，且 `Y`/`total`/`A_before` 要点名到某个 kernel 或某次测量 | 2026-12-11 一天里四笔同型错（算术全对、基准全错） | 引用失效（`development-rules.md` §0.3.1） |
| 2026-12-10 | **禁止跨 rank 求 kernel 和**；Σdur 与 union 分开；占用与暴露同时给；跨相位不合并 | 两 rank 各自 21580 AI_CPU + 21580 COMMUNICATION，按 rank 求和会凭空翻倍 | 结论直接错（`bottleneck-20261210.md` §Q2） |
| 2026-12-10 | **禁止跨窗口折算**（占比只在同一窗口内成立） | hc 三核 15 % vs 7.08 % 就是拿两个窗口相除 | 份额错 2 倍（`hc_fuse3.md` V6） |
| 2026-12-10 | **<10 % 的改动只认同进程 op 级 A/B**；跨起服的绝对值不可比 | 微基准跨运行漂移 **40–49 %**（同配置 22.2 → 31.0 µs），重复性却是 0.5 % | 只能做运行内排序，不能交叉验证（`optimization-registry.md` §0.0） |
| 2026-12-10 | **立项判据 0.45 ms/步只与"上界"比较**；计收益门槛是 **900 µs/步** | 两者不是同一件事："上界都到不了 0.45"才不立项；"没到 900"只是不计收益 | 把 0.45 写成物理门槛或测量敏度（`development-rules.md` §0.3） |
| 2026-12-11 | **精度不要求跨实现逐位**：L1/L2/D 三口径 + C2 教师强制 top-1（含 near-tie 带） | 默认组合 vs 纯厂商四臂实测：3/4 prompt 序列不同，但定位到单一接缝 `hc_mix` | 把"逐位"当门禁会否掉所有换载波（`accuracy-campaign-20261210.md`、`hc_mix_precision_standard_20261210.md`） |
