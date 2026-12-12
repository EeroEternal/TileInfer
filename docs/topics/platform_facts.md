# 平台与语言事实：机器常量、Triton→TileLang→AscendC 的判决与硬约束

> 合并自 `kernel_language_audit` / `tl_slow_shapes_rootcause`（除 G2 前缀节，见 `moe.md` §7）/ `grid_parallel_probe` /
> `stage_kernels_tilelang_port` / `codegen_width_probe` / `ascendc_spike` / `moe_combine_tilelang_port`（见 `decisions.md`）。
> 规则来源：`docs/development-rules.md:53-66`——**只 TileLang，性能不足才 AscendC，禁 Triton**。方向约定：一律写 **TL/Triton 比值，>1 = TL 更慢**；
> 旧文档用 `+` 表示"更慢的百分比"（`+3.0 %` = 1.030×），引用时已换算，凡百分号正号一律是"更慢"。

## §1 机器常量（全部为实测或仓库实数，引用时不再推导）

| 量 | 值 | 出处 |
|---|---|---|
| 芯片 / 并行 | Ascend 950PR（`NpuArch=3510`）/ **TP=2**（106 GB 权重 > 86 GB 单卡也强制 TP≥2） | `Ascend950PR_*.ini` |
| HBM | **86 GB/卡**，checkpoint 106 GB ⇒ ≈**53 GB 权重/rank**，余量 ≈33 GB | 仓库实数 |
| L2 | **112 MB** | trace |
| 计算核 | **AIC = 28**、**AIV = 56**（`aiv_time ≈ 0.97×dur` ⇒ 无排队；32 块全驻留给 **31.65** 等效核，56 块的核给 **49.45**） | `fixed_cost_audit` §0.3 |
| UB | **221,184 B**（216 KiB）；`cb=256` 需 2,297,852 / 有 2,031,616 ⇒ 溢出 | 编译期预算 |
| 峰值算力 | **371.71 TFLOPS**（bf16） | vendor 表 |
| 带宽（名义） | **1,364 GB/s**；c=1 实测 **764.5**；c≥2 **1,092**；拷贝峰值 **1.227 TB/s**；16 块探针 **994**、单块 **107**、lm_head **1.356 TB/s** | 多份 trace |
| 字节/算力平衡点 | **305 FLOP/byte**（c=8 decode 的 AI 只有 15.7） | 推导 |
| 集合展开 | 每集合 8 条串行 SQE（3 跨卡 UBDMA + 5 SDMA）；`HcclLaunchAicpuKernel` **31.0 µs**/次 | `comm.md` §2 |
| barrier 单价 | **0.150 µs/道**（`0.1502×N + 82.391`） | registry:381 |

## §2 Triton 存量与四个判决桶（`@triton.jit` 函数 **23** = 16 可启动 + 7 helper；加工具 2 个共 25）

四桶：`开启`（TL ≥ Triton + 逐位 + 可捕获 ⇒ TL 唯一实现、**删 Triton 核**）／`修正到开启`（今天更慢但能点名分解 ⇒ 写清 gate 与期限，Triton 只留到兑现）／
`删除 TL`（更慢且无 parity 路径 ⇒ 删 `*_tl*.py`）／`改 AscendC`（TL 按构造达不到）。桶计数：**开启 2 / 修正到开启 7 / 改 AscendC 2 / 删除 TL 5**（其中 `_hc_stats_kernel` 已**悬置** ⇒ 可执行 4 项）。

| # | 核（module:line） | 默认路径 | TL 对口 | TL/Triton | 判决 |
|---|---|---|---|---|---|
| 1–6 | `_hc_down`/`_hc_up`/`_hc_stats`/`_hc_down_dot`/`_hc_up_dot`/`_hc_up_dot_resident`（`hc_mix.py`） | **是** | `hc_mix_tl.py`（融合单核） | T=8 **1.796×**、T=16 **1.467×**、T=64 **0.915×** | 1–2/4–6 `修正到开启`；#3 `删除 TL（本核直接删）`→**悬置** |
| 7 | `_combine_final_kernel`（`hc_combine.py:270`） | **是** | `hc_combine_tl.py`（legacy，仅 A/B 臂）／`_tl_grid.py`（**已接线、默认关**） | 被 gate 版 decode **+101…+250 %**；grid 版 plain T≤16 **0.62–0.76×**、prefill **1.27–2.78×**；stats **1.47–2.09×**；stats+inj T=2..16 **1.11–1.15×**（T=1 **2.04×**） | `修正到开启` |
| 8 | `_decode_init`（`moe_init.py:187`） | **是**（40/步） | `moe_init_tl.py` | T=1 **0.883×**、T=2 **0.947×**、T=16 **1.548×** | `改 AscendC` |
| 9 | `_decode_finalize`（`moe_finalize.py:204`） | **是**（40/步） | `_tl.py`（legacy，仅 A/B 臂）／`_tl_grid.py`（**已接线，仅 T=2 默认开**） | 被 gate 版 **+174…+324 %**；grid 版 T=2 **0.971×（唯一赢点）**、T=4 1.019×、T=8 1.030×、T=16 1.088× | `修正到开启` |
| 10–11 | `_moe_down_main`/`_moe_down_wide`（`moe_down.py`） | 否 / **不可达** | `moe_down_tl.py` / 无 | S=4 **15.7×**、S=8 **16.7×** | `改 AscendC` / `删除 TL（本核直接删）` |
| 12–13 | `_build_qsa_metadata_kernel` :241 / `_tileinfer_visible_counts_kernel` :378 | **是** | `qwen4_step_prep_tl.py` | decode **0.694 / 0.716**、prefill **0.699 / 1.100** | **`开启`** |
| 14–16 | `_compress_qsa_groups_g2` :168 / `_prefix_kernel` :216 / `_store_rows_pair_kernel`（字符串核） | 否 | `gbsa_qsa_tl.py` / 无 | **1.433 / 2.274 / 未测** | 全 `删除 TL` |

**三处必须记住的口径更正**：① `moe_finalize` 的 `+3.0 %/+8.8 %` 属**当时未接线的 `_tl_grid` 载体**（现已接线，见 ④），被 gate 的 `moe_finalize_tl.py` 是 **+174…+324 %**——两个数差 20–40 倍，判决因此完全不同（前者"接线 + 三个 codegen 修正"，后者"重写"）；`hc_combine` 同构。
② **默认关的是 TL 变体，Triton 存量大多在默认路径上**：`hc_mix` 未设 env ⇒ `auto` ⇒ decode 带走**我们自己的 Triton 核**；`hc_combine` `_DEFAULT_ON=True`（docstring 与 `candidates.py:156` 的"默认关"**已过期**）；`moe_init`/`moe_finalize` `_DEFAULT_MODE="auto"`；真正默认关的只有 `moe.down`、GBSA 与全部 `*_tl*`。
③ **`gbsa_store.py` 没有 `@triton.jit` 核**：它是字符串 `MERGED_KERNEL_SOURCE`，在 `paired_kernel()` 里 `triton.jit(...)` ⇒ **没有可移植对象**（`import triton` 是编译该源所需、且已惰性）。
**测量专用核 = 0**：`moe_expert_hit.py` / `moe_probe.py` / `state/` 全是 torch。

④ **"未接线"这一档在今天已经不存在**（18:1x 快照，行号会漂，按符号名 grep 复核）：

| 端口模块 | 状态 | 接法 | 默认 |
|---|---|---|---|
| `qwen4_step_prep_tl.py` | 已落地、已接线 | `qwen4_step_prep.py` 的 `TL_ENV` 判据是 `not in _FALSE`（`:161`，不设即开） | **开** |
| `moe_finalize_tl_grid.py` | 已落地、已接线 | `moe_finalize.py` 的 `_carrier("grid")`（`:361`），`TL_WIN_TOKENS=(2,)`（`:335`） | 开（T=2）／关（T=4/8/16） |
| `hc_combine_tl_grid.py` | 已落地、已接线 | `hc_combine.py` 的 `_carrier("grid")`（`:777`），`TL_DEFAULT_ON=False`（`:727`） | **关**（`..._HC_COMBINE_TL=1` 才是 A/B 臂） |
| `hc_combine_tl.py` / `moe_finalize_tl.py`（legacy 载体） | 已落地、仅 A/B 臂 | 须同时 `..._TL_CARRIER=legacy` | 关 |
| `gbsa_qsa_tl.py`（G2 + **prefix 融合**） | 已落地、已接线 | `gbsa_qsa.py` 的 `tl_module()`（`:116`）＋ `TL_ENV`（`:96`）；prefix 已并进 G2 序言 | 关 |
| `hc_mix_tl.py` + `hc_mix_tl_phases.py` | 已落地、已接线、opt-in | `hc_mix.py` 的 `_HC_TL_OPT_IN`（`:230`），`TILEINFER_QWEN4_HC_TL=1` | 关 |

**与 ②的调和**：`qwen4_hc_combine.py:114` 的 `_DEFAULT_ON=True` 是**bridge 那一侧的 legacy 闸**（只有先 `TILEINFER_QWEN4_HC_COMBINE_TL=1` 才被读到），**provider 侧 `hc_combine` 的 grid 载体默认关**——两个开关不是同一个，写"默认开/关"时必须点名是哪一个。

## §3 慢形状逐案根因（10 个仍慢的 case；已达标者不进表）

已达标：`visible.decode.rows16` **0.716**、`metadata.decode.16.cr4` **0.694**、`metadata.prefill.7681` **0.699**；`hc_combine` decode plain **0.62–0.76**；`moe_finalize` T=2/4/8 **0.971/1.018/1.030**；`moe_init` T=1/2 **0.883/0.947**；`hc_mix` T=64 **0.915**。

| # | case / 形状 | TL/Triton | 根因一句话 | 路线 | 预期 | 退役 Triton 的门 |
|---|---|---|---|---|---|---|
| 1 | `visible.prefill.rows7681` | **1.100** | 每 block 256 行、每线程 2 行 ⇒ 依赖的 `SEQ[safe]` gather 分两轮；Triton 的 256 lane 是一轮 | TL 修复 | ≤1.05 | `within_5pct` 且 decode 0.716 不退 |
| 2 | `prefix.16req` | **2.274** | 单 block 单 lane 重算自己的前缀（`for j in T.serial(r+1)`）= O(n) 依赖链；Triton 是 O(log n) `tl.cumsum` | TL 修复（删发射） | case 消失 | TL 路径无 `_prefix_kernel` 调用点 |
| 3 | `g2.decode.rows16` | **1.433** | 其中 **+1.36 µs 是 #2 的前缀核**（两臂都打在这一次调用里），余 +2.2 µs 是每 program 4 个 VF 相位区 + 纯标量区 | TL 修复 | 1.05…1.27 | `within_5pct`；不收敛 ⇒ AscendC |
| 4 | `g2.prefill.rows7681` | **1.382** | `g2_cfg` 给 1937 program 选 `(grid=256, ppb=8)`：8 个 program 在同一 block 内串行，把每 program 4 个相位区放大 8× | TL 修复 | 1.05…1.15 | `within_5pct` |
| 5 | `hc_combine` plain prefill（640/1165/6529/7681） | **2.70 / 2.78 / 1.32 / 1.27** | 字节路径已差 3–8 %、0 barrier；残差全在混合段——TL 只能走 `SimtVF`，Triton 走 `parallel_mode="simd"` | **AscendC** | 1.0…1.1 | 7681 行 ≤1.05 且逐位 |
| 6 | `hc_combine` stats（640/1165/6529/7681；stats+inj T=1） | **3.54 / 4.00 / 1.97 / 1.95**（T=1 **2.04**） | 同 #5，再加"平方要读混合后的输出 tile"，继承同一 SIMT 速率 | **AscendC** | 1.1…1.3 | 同上，`rstd` 的 ≤2 ULP 分布不变差 |
| 7 | `moe_finalize` T=16 | **1.088** | 三条 codegen 修正已做完；最后 ~120 ns 是首个 DMA 前的 IDX 往返 + 每行 64 位地址 | TL 修复 | 1.00…1.04（需上游 `oob_ok`） | T=1…16 全 ≤1.00 且 `n_diff=0`；提示被拒 ⇒ AscendC |
| 8 | `hc_mix`（down+up 融合）T=1/8/16/1024/3840 | **1.98 / 1.80 / 1.47 / 2.82 / 8.04** | 一个核把 program 的全部相位串起来，时间对 T 是平的（36–39 µs）；Triton 每相位一核、40+ block | TL 修复 | T≤16 ≤1.00、T≥1024 ≤1.2 | T=1/8/16 `torch.equal` 且 ≤1.00 |
| 9 | `moe_init` T=16 | **1.548** | 排名是 `for j in T.serial(slots)` = 128 步依赖标量；Triton 是 128 lane 比较 + 一次 `tl.sum` | TL 修复 | 1.00…1.10 | `torch.equal`（含 `ERI`）且 ≤1.00；屏障不生效 ⇒ AscendC |
| 10 | `moe_down` S=8 / S=4 | **15.72 / 16.70** | 换了算术载体：TL 是 vector GEMV，Triton 是 `tl.dot` cube；**不是 tiling** | **AscendC** | ≤1.0 | S=4/8 ≤1.00 且 ULP 不差于今天 |

**路线规则**（先声明，免得逐案反复）：残差在**我们自己的核代码**（分解、bucket、相位区数、线程数、扫描形状、发射次数）⇒ `TL 修复`；残差在 **TileLang lowering 本身**（`SimdVF` 拒绝 cast）或需**换算术载体**（cube + ND→NZ）⇒ `AscendC`。
**两个改变排序的口径问题**：① **#2/#3 不独立**——两臂的 G2 调用都自带前缀，两行 µs/步相加会重复计一次；② **#5–#10 没有 #1–#4 的边际成本协议**（`bench_stage_kernels.py:253-254` 只覆盖 4 模块 7 case），其余来自各自 `port.json`/`probe.md`；`moe_finalize` 的 2.74× 与 1.088× 差 20 倍就是"哪个载体"没写清。

**按"Δµs/call × 次数/步"排出的每步账（c=1 decode，排序用）**：`hc_mix` T=1 **+19.23 × 81 = +1.557 ms/步（TPOT 16.6 %）**是唯一 >0.1 的项，也是"删 Triton 前必须先有替代品"的全部理由；`g2.decode` **+3.56 × 10 = +0.036 ms/步**（**已含**前缀的 +1.36 × 10 = +0.014，两者**不可相加**；前缀融进 G2 序言后行 2 的**净**变化是 **−1.9…−2.1 µs/call = −0.019…−0.021 ms/步**）；`moe_init` T=1 已赢 **−0.19 × 40 = −0.007**；`moe_finalize` T=1（grid 版 1.044）+0.05 × 40 = +0.002；`visible.prefill` +0.15 × 9 = +0.001/步（drift 10 %，置信度低）；`hc_combine` decode 已赢 **−0.5 × 81 = −0.04（接线即可）**；prefill-only 的 `g2.prefill` / `hc_combine` 是 **+2.9 / +5.0 ms/块 TTFT**。

## §4 阶段核移植：逐位是真的，快慢分半

`qwen4_step_prep` / `gbsa_qsa` 的 TL 端口与 Triton 在同一输入上 buffer-by-buffer `torch.equal`（**要求 0 个不同元素**）：
visible/counts（rows 8/16/7681/8192、requests 1..256、含负数 `token_to_req`）、group prefix（1/4/16/255 requests、ratio 1/4）、metadata（decode 16 三种布局、48 mixed、1024 chunk、7681 prefill、raw ring）、G2（4×1/4×4/5-length/64/257/7681、ratio 1/2/4）**全部逐位相等**。
两条"本来会被报成 kernel bug"的记录：① `T.reduce_sum` 与 `tl.sum` **没有**差异（同树、只经 `rsqrt` 使用方差，九个 case 无一处差 1 ULP）；② 第一次 prefill 对比失败**是测试错**（`compressed_slots` 让两请求撞同一槽 ⇒ 写序决定胜者，256-block/8-program 与 1937-block/1-program 写序不同），真实分页缓存逐请求独占槽位后全等。

协议：一进程、11 交替轮、每测量 100 replays、轮中位数；每图含 N 次同 launch，逐 launch 价取**边际** `(T(64)−T(16))/48`（~4.6 µs 固定重放开销被消掉）。

| case | Triton µs | TileLang µs | ratio | 每步次数 |
|---|---:|---:|---:|---|
| visible/counts, decode（16 行） | 1.176 | **0.842** | **0.72** | 9× |
| visible/counts, prefill（7681） | 1.470 | 1.617 | 1.10 | 仅 prefill |
| metadata, decode（16 + k-work） | 9.029 | **6.263** | **0.69** | 2× |
| metadata, prefill（7681） | 14.104 | **9.859** | **0.70** | 仅 prefill |
| prefix（16 req） | 1.066 | 2.424 | 2.27 | 1×/G2 |
| G2, decode（16 行，20 program） | 8.227 | 11.791 | 1.43 | 10× |
| G2, prefill（7681 行，1937 program） | 189.761 | 262.251 | 1.38 | prefill |

**预注册门**"每个生产形状在 5 % 内" ⇒ **7 个里过 4 个，且包含每步都跑的 2 个**；miss 三个（visible/prefill 10 %、prefix 2.3×、G2 1.4×）。这些核占整帧 0.1–1.6 %。
- **metadata builder 明确赢**：request 向量每 block 只 stage 一次，比 Triton（每 program 一 128 行 tile、每行重读向量）快 31 % decode / 30 % prefill ⇒ **decode 上 2.8 µs/步**（两次调用 18.1 → 12.5 µs）。
- **visible/counts** decode 快 28 %、prefill 慢 10 %（+0.15 µs/call、+1.4 µs/prefill 步）⇒ 净赢。
- **G2 慢 43 %/38 %**：每 program 三次向量 pass + 一个标量相位，对厂商一次融合 program body ⇒ 主导是**每 program 成本**（两臂都 1–4 µs/program，是 dispatch 与依赖 load 延迟，不是算术）。两次"看起来对"的优化：把 pooling 折进累加 pass 让 prefill **更差**（265 → 292 µs，调度器把 barrier 提到展开的 4-group 循环里，省一次 dispatch 多四个 barrier）⇒ 已回退；真正有用的是前缀（G2 的**调用** 14.8 → 11.8 µs，1.79× → 1.43×）。
- **prefix** 从 5.45 µs（5.1×）降到 2.42 µs：串行 cumsum 逐元素读 `query_start_loc` = 64 个**依赖**全局 load + 每迭代一个 barrier；把向量 stage 进 UB、每输出 lane 自带 running sum 后改善，仍差 1.36 µs。
- **结论**：`TILEINFER_STEP_PREP_TL=1` 可武装（两核逐位、decode 形状都更快）；`TILEINFER_QWEN4_GBSA_TL` 保持不设，直到 G2 端口的每 program 成本降下来（需要**换表述**：一 program 一次向量 pass、标量相位折进去，不是继续微调）。

## §5 grid-parallel 探针：损失的主因是分解，不是语言

假设：九个 Triton 核里三个赢、六个输，输的都有同一形状（每 program 一行、相位 program 内串行、单缓冲 UB、每行 8 组 notify/wait），而 Triton 是 40+ 块的平铺 grid、每相位一核 ⇒ **损失是分解而非语言**。
在 `moe_finalize`（最小 Triton 原文 + 逐位契约）上按 Triton 风格重写（平铺 grid、每块一个输出 tile、无逐行循环、无块内每相位 notify/wait）。预注册门（不动）：每个 T=1/2/4/8/16 都在 +5 % 内 ⇒ confirmed；+5–20 % ⇒ partial；decode 形状 >+20 % ⇒ rejected。

| T | Triton（min/max） | 旧 TL | grid TL | 旧/Triton | **grid/Triton** | 逐位 |
|---:|---|---:|---|---:|---:|---|
| 1 | 1.087（1.082/1.093） | 2.963 | 1.135 | 2.73× | **1.04×（+4.4 %）** | 是 |
| 2 | 1.109 | 2.974 | 1.202 | 2.68× | **1.08×** | 是 |
| 4 | 1.187 | 3.119 | 1.298 | 2.63× | **1.09×** | 是 |
| 8 | 1.292 | 3.159 | 1.491 | 2.44× | **1.15×** | 是 |
| 16 | 1.364 | 3.976 | 1.627 | 2.92× | **1.19×** | 是 |
| 32 | 1.604 | 5.300 | 2.345 | 3.30× | **1.46×** | 是 |
| 64 | 2.393 | 10.225 | 4.127 | 4.27× | **1.72×** | 是 |
| 1024 | 15.477 | 95.287 | 37.234 | 6.16× | **2.41×** | 是 |

⇒ **partial**：分解是主因（T=1..16 消掉 70–90 % 缺口，2.5–4.3× → 1.05–1.19×），但不是唯一原因（T=1 在 5 % 内，T=2..16 +9…+19 %，T=32/64 +44/+73 %）。残差随字节而非 barrier（0 `syncthreads`、2 notify/wait、同样 8 次 DMA）⇒ 怀疑 codegen 的每线程向量宽度与每块 prologue，**由 `codegen_width_probe` 当日两套 dump 回答**（见 §6）。
**不可作为替代品发布**：它逐位且 T=1 在 5 % 内，但**从不比在位者快**，T=1024 慢 2.4× ⇒ 保持 opt-in（`…_MOE_FINALIZE_TL_GRID`，默认关），不接入 `moe_finalize.launch`。
**对另外五个输家的推断**：`hc_combine` plain/stats 同病、很可能同药（stats 变体的成本是每行 `T.reduce_sum` = `syncthreads` + `AscendAllReduce`，**必须换归约形状**，不是只换相位结构）；`moe_down` **不能**照搬（15.7× 是 DMA 发射受限：每列块 8×64 KiB @61 GB/s，grid 并行抬不高发射率，解法是 cube `T.gemm` + ND→NZ 权重变换 = 另一个核）；`G2`/`prefix` 不能直接迁移（相位有跨块依赖，展平 grid 正是 TL 端口已做的，解药是多核相位切分 + GM 中间体，要付 launch + HBM 往返）；`moe_init` 别动（T=16 的 +54.8 % 是 128 步依赖标量，平铺 grid 缩短不了串行依赖）。

## §6 codegen 宽度探针：宽度故事是死的，剩下三处

- `max_vector_bits` 是 target attribute（`src/ascend/target.cc:48`，默认 64，被 `MaxVectorLoadBits` 消费）⇒ 可按编译设。`64/128`（默认）每 lane 8 B（`uint2`）；`128/64` 给 **16 B（`uint4`）**；`256/128`、`512/128` 无变化；`256/64|32` 直接 `InternalError: SimtVF cannot convert float32x8`。
  128 位是 SIMT 路径的硬顶（超过 8 元素/线程，codegen 没有对应的 Ascend 向量类型）；而 16 B 版本**实测更差**：T=8 三臂 Triton 1.231（1.000）/ TL 8 B·lane 1.463（+18.8 %）/ TL 16 B·lane + probs 在 UB 1.921（+56 %）⇒ 该块是延迟受限、不是发射受限 ⇒ **不要在本算子上追每线程宽度**。
- **消融梯**（11×100 协议，一进程一臂；Triton 基线 1.27–1.37 µs 跨小时漂移 ⇒ 只比比值）：

| 臂 | T=2 | T=4 | T=8 | T=16 |
|---|---|---|---|---|
| 按原样写的 flat-grid 载体（`base`） | +5.6 % | +9.3 % | +10.8 % | +18.0 % |
| + probs 用一次 16 B DMA stage 进 UB（`pr_ub`） | −2.8 % | +1.1 % | +4.0 % | +20.2 % |
| + `threads = max(128, w/4)`（`final`） | +2.5 % | +6.4 % | +4.1 % | +8.6 % |
| + 无守卫的平铺 gather（`flat`） | **−2.9 %** | **+1.8 %** | **+3.0 %** | **+8.8 %** |

  三处按价值排序：① **在向量区内从 GM 读 probs**——T=8 时 8 个标量 GM load 在 `__simt_vf__` 内（T=16 时 16 个，因为该区跑两个 i 迭代）值 ~9 个点；一次 `T.copy(PR[t0:t0+1, 0:kk], pr)` 全部消除（Triton 早就这么做：`hivm.hir.load` + 标量写 UB 缓冲）；T=16 时**没用**（那里被守卫与索引路径主导）。
  ② **线程数 vs tile 宽度**：`threads=128` + `w=1024` = 8 元素/线程、两次 `uint2` 迭代；256 线程一次。T=16 靠线程数从 +20.2 % → +8.6 %。规则：`threads = max(128, w/4)`（每线程永不超 4 个 bf16，线程永不小于 128）。
  ③ **越界守卫**：8 个 `if (src < rows)` 包住 8 次 DMA，值 ~130 ns（T=8 与 T=16 都相同，与字节无关）；在同时去掉索引 load 的诊断臂 `guardfree` 里，TL 在 T=8 **领先** Triton（0.954×）。
  在第一次 copy 前把索引读成标量（`preload`）**没有差别**（T=8 +3.4 % vs +4.0 %，T=16 +19.8 % vs +18.9 %）——branch 消失后 load 本来就流水。**那不是杠杆。**
- **结果**：T=2 **−2.9 %**、T=4 +1.8 %、T=8 +3.0 %、T=16 +8.8 %。剩余 T=16 缺口 = 首个 DMA 前的索引往返；最小可行外部杠杆是 codegen 改动（让调用方断言动态行索引在界内，`T.assume` 风格提示）。
- 试过未采用：`T.SimdVF()`（寄存器级 SIMD，Triton 用的形态）——该区编译成对 `buf_dyn_shmem` 的普通标量 C 循环，`bisheng` 随后**设备编译失败**；`max_vector_bits` 128/256/512；线程数 32/64/128/256/512 × w 256/512/1024（唯一赢点是②）。
- **给其它核的配方（全部核侧，无 target attribute、无 patch）**：① 小的每行/每 tile 参数向量用一次 DMA stage 进 UB，不在向量区内从 GM 读（`pr_ub`）；② 让每线程 ≤4 个 bf16 且至少 128 线程（`threads = max(128, w/4)`）；③ 用 **1-D clamp-then-copy** 使 codegen 的 `has_data` 守卫可证并消失（`flat`）。

## §7 TileLang 方言硬约束（每条都有一次失败的编译或一次 30× 的计时）

| 约束 | 现象 | 绕过 |
|---|---|---|
| `T.SimdVF` 拒绝 dtype cast | 该区退化成标量 C 循环，`bisheng` 设备编译失败 ⇒ 只能 `T.SimtVF`（~**1.8 ns/元素**） | 用 `SimtVF`；宽 1024 B/load 已经比 Triton 的 256 B 宽 4× |
| `T.reduce_sum` 永远发 `AscendAllReduce` | 没有 `vreduce` 等价物；每行 = 一次 `syncthreads` + 一次 all-reduce ⇒ `hc_combine` stats 变体 **+497…+533 %** 的死因 | 改归约形状（不是改相位结构） |
| `l2_cache_ctrl=0` | 无用户态 L2 常驻/预取原语 ⇒ "预热 L2"只能是假读核（15 MB / 1.23 TB/s = 12.2 µs ≈ 整个窗口） | 无（平台缺口） |
| UB 预算 221,184 B | 溢出**能编译**，在 launch 时 `EE1017` 失败 | 编译期预算断言，不靠运行时崩 |
| `T.copy` 基址必须编译期可算 | 基址来自显存读出的值 ⇒ **慢 30 倍且结果错**（**234.36 vs 8.37 µs**） | 槽位表必须设备侧写；运行期基址这条路在 TL 里不通 |
| grid barrier **有**（Triton 没有） | `ascend_sync_inter_arrive/wait` 可用，但"不同相位不同块数"的协议**未定位**（16 块里 12 块会翻转） | 先用 §5 的两相位探针验证（`moe.md` §6 B-0） |
| 静态形状 | 段内不能有数据相关的 trip count（`E_hit`、`len`），否则 replay 失效 | 按形状分流 |
| 编译时延 | 冷编 2 次约 **8.55 s + 9.68 s**；新 bucket 各多一个编译实例 | 起服前预烧 `scripts/prewarm-tileinfer-kernels.py`，否则首请求 TTFT 多出秒级 |

**AscendC 比 TL 多要什么**：`aot/` 侧的 op_project 布局 + `asc-devkit` 全量通道 + fatbin 打包（`merge_aiv_obj_text` 卡住）+ 旧 ABI（`_GLIBCXX_USE_CXX11_ABI=0`）与 torch 冲突必须显式处理；好处是能拿 cube/ND→NZ 与真正的寄存器级 SIMD。

## §8 AscendC spike：CPU 调试台是真的，设备路径只到"编译成功"

| 能力 | 状态 | 证据 |
|---|---|---|
| 内核正确性（f32 混合 + 单次 bf16 舍入） | **已验证、逐位相等** | `tools/ascendc_blend_cpudebug.py`：7 例 / 147,456 元素 `n_diff=0`、`max_abs=0.000e+00`（`--strided` 8 例 / 180,224 元素同样全等） |
| CPU 调试台跑真实 AscendC 源码 | **是** | 每例 0.50–0.90 s，`[SUCCESS][CORE_0/1/2]` |
| 为真卡编译（dav-3510 / Ascend950PR_9599） | **是（仅编译）** | `hc_combine_blend_aiv.o` 38,920 B |
| host 侧启动代码 | **编译通过，从未运行** | 官方 cmake 通道生成 `aclrtlaunch_hc_combine_blend.h` |
| 真卡运行 / NPUGraph / 每次调用成本 | **未验证** | `tools/ascendc_blend_device_check.py` 已写好，等卡即跑 |
| 进入 `import tileinfer` 默认路径 | **没有**，构造上不可能 | code 在 research overlay，绑定模块只在被显式 import 时 touch torch |

**三个不显然的坑**：① `tools/cpudebug/include/stub_def.h` 的 `InitSocVersion()` 只认 `__NPU_ARCH__` 1001/2002/2201/3102/5102，**没有 3510 分支** ⇒ `g_socVersion = VER_MAX`，后果不是报错而是**任何向量指令**在 `pv_reg_write → SetArchiRegister` 里 SIGSEGV（只有纯 DMA 核能活）；绕过 = 入口在 `#if ASCENDC_CPU_DEBUG` 下写 `::g_socVersion = SocVersion::VER_310;`（全局作用域）。
② AIC 子进程会因向量指令崩（每 block fork AIC + 2×AIV，同一段 kernel 在 AIC 再跑一遍）⇒ 加 `if ASCEND_IS_NOT_AIV { return; }`。③ harness **每进程一次性**（同一进程第二次 `ICPU_RUN_KF` 会卡在子进程 `pipe_read`）⇒ 每 case 派生全新解释器。
**工作量**：本切片 1.5（实际 ~3 h，含三次误判）＋补齐 stats/rstd + tiling key 3 ＋设备构建系统 4 ＋CI/打包（旧 ABI）6 ＋有卡后调试 3–5 = **17–20 人日**（不含模型侧接入）。
**捕获风险（决定 AscendC 能不能用在 decode 带）**：今天所有 TL 载体都在 `NPUGraph` 下验证（本文全部数字都是重放口径），而自定义 `.o` 在捕获里的注册方式**未知**；若只能 eager 发射，按 0.97 µs 地板与 registry:294 的判死，`hc_combine`/`moe_down` 的 AscendC 版在 decode 带**会输给今天的 TL**，只能用于 prefill 形状。缓解：第一份 AscendC 交付必须是"捕获 + 重放 + 逐位"三件套。
**与 `hc_combine.launch` 的契约差**：只做 blend（`out = f32(residual) + f32(block)·f32(injection)` 单次 bf16 舍入），没有 stats 变体与 `rstd`；只有一个 tiling key（`hc=4, gd=2048`，rows 走 grid-stride）；形状契约 `[rows, D]` 扁平、内层 stride 必须 1、`stride(0) != D` 允许（`2D` 已逐位验）、不做 `.contiguous()`。

## §9 四条风险（会静默毁掉结论的）

1. **U 档在删 Triton 后失去对照**：torch 参考对 `hc_mix`/`moe_down` 是**不同算术载体**（fp32 求和 vs cube 归约树），U 档分布会从"两实现之差"变成"与数学定义之差"（推断：变大）⇒ 必须在 #8 立项时把"U 档基线换人"写进 gate。
2. **测量分辨率**：`visible.prefill` 的 1.100 与该 case 自己的 10.0 % drift 同量级，`prefix.16req` 的 drift 是 **127.4 %** ⇒ 判据只能是**同进程交替比值**，任何跨进程/跨小时对比都不算；`hc_combine`/`moe_init`/`hc_mix` 缺的正是这套协议，补测应排在改动**之前**。
3. **锚点漂移**：`install()` 走源码 `exec` 替换，厂商升版后锚点会变 ⇒ 两处都 fail-closed（锚点计数 ≠ 1、缓冲区尺寸来源变了、调用前一行不再是 `num_tokens = ...` 都直接不补），并逐站点在 `metrics()` 里报 `installed/reason`；编译/图模式下计数器恒 0 **不是**"没触发"的证据，只能看 trace 计数。

4. **删掉 Triton 后没有正确性参考**：今天是 **1.5 个** torch 参考（`visible_counts_torch` 在 `qwen4_step_prep.py:516-535`、`group_prefix` 的 torch 分支在 `gbsa_qsa.py:262-266`），而设备 parity 探针 `.work/qwen4/tl_port/parity_device.py:29-45` **正拿 Triton 臂当 `want`** —— Triton 一删即失效。必须先补 6 个 `*_torch`（`build_qsa_metadata_torch`、`combine_torch`、`mix_torch`、`finalize_torch`、`init_torch`、`down_torch`；位置沿用先例：同 capability 模块内的 `*_torch` + 一个设备探针），门槛按 `development-rules.md:64` = **逐位（`torch.equal`）或标 U 档并给 ULP/ΔPPL**，只 `allclose` 不够。

---

## 附录 P7：`docs/design/stage_kernels_tilelang_port.md` 原文存档（逐字，未改写）

> **来源**：`docs/design/stage_kernels_tilelang_port.md`，2026-12-11 文档收缩时从工作树删除。该文件当时**未被 git 跟踪**
> （`git log --all -- docs/design/stage_kernels_tilelang_port.md` 无记录，`docs/archive-index.md` 的墓碑表里也没有它——那 153 行只收
> `git rm` 的 tracked 文件），所以它**没有墓碑 sha**。
> 恢复自删除前的工作树快照 `/tmp/flip_baseline_20261211/docs/design/stage_kernels_tilelang_port.md`，
> 全文 **sha256 = `758f8d721a64e5e960f4b88b291e6ba31d7d931798069a8756d27d29933fb104`**（274 行 / 18199 字节）。
> git 对象库里唯一的同源副本是 P7 产物 `data/prompts/p7_natural_20261211.jsonl`
> （commit `96c22f9`，blob `527a284c712a025674ee48a077f3b79afa293456`）：本附录重建出的 7 条 prompt 的 `text` 与
> 旧产物**逐字节一致**（`text_sha256` 全部相同），可据此复核“粘进来的是不是原文”。
>
> **说明**：为不改变 P7 固定语料（精度验收的输入），下面用 4 个反引号的围栏**逐字**存档；
> 原文自身含 3 反引号代码块，所以围栏必须更长。**正文一个字符都没有改**，也没有做 `> ` 前缀
> —— 前缀会进入 prompt 文本并改变 token 数，使已有精度实验的语料无法复现。
> 用途：`tools/build_p7_prompts.py` 的语料重建，以及本文件正文的引用核对。

````text
# Stage-prep kernels: Triton -> TileLang

Status: **ported, measured, wired behind a switch that is off by default.** Code:
`tileinfer/providers/capability/qwen4_step_prep_tl.py` and
`tileinfer/providers/capability/gbsa_qsa_tl.py`; the switch lives in the two shipped modules
(`qwen4_step_prep.py`, `gbsa_qsa.py`). Tests: `tests/test_stage_kernels_tilelang.py`. Bench:
`.work/qwen4/tl_port/bench_stage_kernels.py` (raw JSON `bench_stage_kernels.json` next to it).

Reason: the project rule is that every self-written kernel is TileLang; see
`docs/notes/kernel-table-20261211.md` for why only these three files needed the port (the decoder
calls into `hc_*` / `moe_*` are already TileLang or out of scope).

---

## 1. What is actually Triton today

| file | Triton kernels | production shape | calls / decode step | device time |
|---|---|---|---|---|
| `qwen4_step_prep.py` | `_build_qsa_metadata_kernel` (vendor source, re-`jit`-ed after the PDL strip), `_tileinfer_visible_counts_kernel` | 16 tokens, 4 requests (decode); 7681 tokens (prefill chunk) | 2 metadata + 9 visible | 8.7 us/call metadata |
| `gbsa_qsa.py` | `_compress_qsa_groups_kernel` (vendor source + G2 locator), `_prefix_kernel` | 20 programs (decode), 1921 (prefill) | 10 G2 + 10 prefix | 9.6 us/call decode, 291 us/call prefill |
| `gbsa_store.py` | **none** (see §7) | - | - | - |

Visible/counts and the prefix are too small to appear in the kernel table at all; at decode the
whole step-prep chain is ~0.1 % of the kernels and ~5 % of the *host* launch count.

## 2. Shape of the port

Both modules follow `state/scan_full.py`'s conventions: `import tilelang` / `import
tilelang.ascend.language as T` at module import, `available()`, a `_CACHE` keyed on the build
constants, `T.prim_func` with `T.Kernel(...)`, one `tilelang.compile(..., out_idx=None,
compile_flags=COMPILE_FLAGS)` per variant.

The four kernels are **scalar** work, not tile work, so they are SIMT kernels
(`T.SimtVF(threads=N)`): one lane per token row for the row-wise phases, one thread for the
sequential phases (the work prefix, the G2 locator). `T.copy` / `T.gemm` / `T.alloc_l1` never
appear: nothing here is a matmul or a tiled stream.

**Every kernel is compiled once per (build constants) and accepts *all* runtime shapes.** The
token count, the request count, the ring width, the page size and the cache strides arrive as
symbolic extents (`T.symbolic`) or runtime scalar arguments. That is deliberate: `rows` takes a
new value for every prefill chunk (7681 / 6529 / 1165 / 640 / 384 / 16 in one measured window),
and a per-shape compile costs 2-4 s of host time - which would be *worse* than the Triton kernel
it replaces. Only the grid is bucketed (`visible_cfg`, `metadata_cfg`, `g2_cfg`), so one serving
run compiles a handful of instances and they are disk-cached under `~/.tilelang/cache`.

### 2.1 `qwen4_step_prep_tl.py`

* `visible_cfg(rows)` -> `(grid, 256)`; `launch_visible_counts_tl` is the drop-in for
  `launch_visible_counts`. One block covers 256 rows, up to 32 blocks (8192 rows = the largest
  prefill chunk); beyond that the arm declines and the seam falls back.
* `metadata_cfg(num_tokens, max_num_work)` -> `(grid, token_tiles, work_tiles, req_cap)`. A
  decode step gets `grid=1` (the smallest possible launch), a prefill chunk `grid=32` with two
  128-row token tiles each. The request vector (`query_start_loc`, `seq_lens`) is staged into UB
  once per block, so the per-row binary search does not issue a dependent global read per step.
* `build_qsa_metadata_tl` is the drop-in for `make_build_qsa_metadata`'s callable: same argument
  list, same four written buffers, same `slot_mapping` pass-through when neither the circular nor
  the compressed rule applies.

The two metadata variants that production actually runs are **both** covered, and they are
compile-time variants exactly as they are constexpr variants in Triton:

| variant | build flags | written cache |
|---|---|---|
| raw QSA cache | `circular=True`, `compressed=False` | `slot = block * ring + pos % ring` |
| compressed QSA cache | `compressed=True`, `has_work=True` | `slot = block * page + cp % page`, plus the k-work prefix |

### 2.2 `gbsa_qsa_tl.py`

* `group_prefix_tl` - the inclusive cumsum of `ceil(L_r / ratio)`, one thread, one block. Same
  integer arithmetic (`(end - start + ratio - 1) // ratio`) as the Triton arm.
* `launch_g2_tl` - the compressor. Per program: a scalar phase that runs G2's own locator (the
  same 12-step bisection over the request prefix, same `phase`/`row` formula, same early return)
  and resolves every row-dependent scalar once; then three vector phases over 128 lanes
  (pooling, normalisation, rotation+store).
* The four ring rows are accumulated in the vendor's order (`group_offset` 0..3, raw row if
  `position >= chunk_start` else the state ring), the pooled value is rounded to bf16 *once*, and
  the RMS scale, both rotary products and the final add round at the same four points as the
  vendor body - the bf16 boundaries are the part of this kernel that is not commutative.
* Build constants: `head_dim`, `rotary_dim`, `ratio`, the two MRoPE section counts, `norm_eps`.
  Runtime: `rows`, `num_requests`, `num_state_blocks`, `num_slots`, `rotary_rows`, `nprog`, plus
  symbolic `SS` / `PG` / `RC` / `NB`.
* `supported()` declines anything outside the fused ABI (`bf16 x 128` keys, 64-wide rotary,
  `(11, 10)` MRoPE sections, `ratio` a power of two <= 8, contiguous inputs, int32 state block
  table, a ring at least `ratio` wide), so the seam falls back to Triton instead of guessing.

## 3. Semantics: the differences that are deliberate

Byte-identical output is claimed only inside the contract the Triton arms already assume. Three
places where the TileLang arm is *deliberately* stricter, all of them fail-safe:

1. **Out-of-contract `token_to_req`.** Triton forms `seq_lens_ptr + req` and reads it; the
   TileLang arm clamps `req` (after the negative-index wrap) into `[0, num_reqs)`. In contract
   - `token_to_req` in `[-num_reqs, num_reqs)`, which every production caller satisfies
   (`_token_request_mapping_kernel` only emits non-negative indices, values >= `num_reqs` only on
   the padding rows) - the clamp is a no-op and the values are identical. Outside it, Torch raises
   `IndexError`, Triton reads out of bounds, and the port reads a defined (wrong) value.
2. **The G2 slot is clamped before the cache address is formed** (`min(max(slot, 0), nslots-1)`
   then masked by `valid_slot`), which is what the vendor body already does; the port keeps it.
3. **A `None` k-work buffer is a compile-time variant** (`has_work=False`) rather than a runtime
   branch; the Triton arm compiles it out of the kernel the same way.

Nothing else is allowed to differ: no reordered adds, no fused multiply-add, no change of an
integer division, no relaxed mask.

## 4. Parity: measured, not assumed

`tests/test_stage_kernels_tilelang.py` (device cases, `npu` marker) compares the TileLang arm with
the shipped Triton arm on the **same inputs**, buffer for buffer, with `torch.equal` - i.e. it
requests *zero* differing elements, not a tolerance.

| kernel | cases | verdict |
|---|---|---|
| visible / counts | rows 8, 16, 7681, 8192; requests 1..256; with and without negative `token_to_req` | **bitwise equal** (also equal to `visible_counts_torch`) |
| group prefix | 1, 4, 16, 255 requests; ratio 1 and 4 | **bitwise equal** |
| metadata | decode 16 (compressed + k-work, raw ring, compressed without k-work), 48 mixed, 1024 chunk, 7681 prefill, 7681 prefill with the raw ring | **bitwise equal**, all four outputs + k-work |
| G2 | 4x1 decode, 4x4 decode, 5-length partial groups, 64- and 257-row chunks, 7681-row prefill, ratio 1 / 2 / 4 | **bitwise equal** (65536-262144 elements per case) |

Two findings worth recording, because both would have been reported as a kernel bug:

* **`T.reduce_sum` vs `tl.sum` did *not* differ.** Both reduce the 128-lane fp32 sum with a tree
  and the result rounds identically here; the variance is used only through `rsqrt`, so a
  single-ULP difference in the tree would have shown up as a bf16 difference in the output. None
  did, across nine cases including a full 7681-row prefill.
* **The first prefill comparison failed, and the kernel was right.** The test built
  `compressed_slots` from a page table that let two requests collide on one slot. With colliding
  slots the winner is decided by write order, which is not the same for a 256-block/8-program grid
  and a 1937-block/1-program grid - so the *test* was non-deterministic, not the port. With
  distinct slots per request (which the real paged cache always has) every case is bitwise equal.

## 5. Performance (replay under `NPUGraph`)

Protocol: one process, 11 alternating rounds, 100 replays per measurement, median of the rounds.
Each graph contains `N` repeats of the same launch and the per-launch cost is the *marginal*
`(T(64) - T(16)) / 48`, so the ~4.6 us fixed per-replay cost cancels instead of being counted as
kernel time; the plain `T(16)/16` is reported next to it. Measured on card 3, 2026-12-11,
`bench_stage_kernels.json`.

| case | Triton (us) | TileLang (us) | ratio | reads |
|---|---|---|---|---|
| visible / counts, decode (16 rows) | 1.176 | **0.842** | 0.72 | 9x per step |
| visible / counts, prefill (7681 rows) | 1.470 | 1.617 | 1.10 | prefill chunk only |
| metadata, decode (16 tokens, + k-work) | 9.029 | **6.263** | 0.69 | 2x per step |
| metadata, prefill (7681 tokens, + k-work) | 14.104 | **9.859** | 0.70 | prefill chunk only |
| prefix (16 requests) | 1.066 | 2.424 | 2.27 | 1x per G2 call |
| G2, decode (16 rows, 20 programs) | 8.227 | 11.791 | 1.43 | 10x per step |
| G2, prefill (7681 rows, 1937 programs) | 189.761 | 262.251 | 1.38 | prefill |

Pre-registered bar: within 5 % of Triton at every production shape. **Result: met on 4 of 7 cases
- and they include the two that run on every decode step - missed on three (visible/prefill by
10 %, prefix by 2.3x, G2 by 1.4x).** The port is not a performance project and was not expected to
be one: these kernels are 0.1-1.6 % of the frame. The honest summary is that **the metadata builder
is clearly faster, visible/counts is faster on the shape that is hot, and the G2 path (prefix and
compressor) is slower.**

What the numbers say per kernel:

* **metadata builder** - the clear win, and it is the kernel that runs twice every step: the
  fused tile loop with the request vector staged once per block beats the Triton shape (one
  128-row tile per program, request vector re-read per row) by 31 % at decode and 30 % at
  prefill. This one is **2.8 us/step
  cheaper at decode** (18.1 -> 12.5 us for the two calls).
* **visible / counts** - 28 % faster at decode, 10 % slower at the 7681-row prefill chunk (0.15 us
  per call, 1.4 us per prefill step). Net win; the shape that matters is the decode one, where the
  kernel runs 9x per step.
* **G2 compressor** - 43 % slower at decode, 38 % slower at prefill. Three vector passes and a
  scalar phase per program, against the vendor's one fused program body: the per-program cost is
  what dominates (both arms are ~1-4 us per program, so this is dispatch and dependent-load
  latency, not arithmetic). Two optimisations were tried and are recorded here because both
  *looked* right: folding the pooling into the accumulation pass made prefill **worse**
  (265 -> 292 us: the scheduler hoists a barrier into the unrolled 4-group loop, so the merge cost
  four barriers per program instead of saving a dispatch), and it was reverted. What did help was
  the prefix (below): the G2 *call* went from 14.8 to 11.8 us, i.e. 1.79x to 1.43x.
* **prefix** - started at 5.45 us (5.1x) for 16 int32s: the serial cumsum read
  `query_start_loc` one element at a time, i.e. 64 *dependent* global loads plus a barrier per
  iteration. Staging the vector in UB and giving each output lane its own running sum brought it
  to 2.42 us. Still 2.3x the Triton arm, whose 256-wide `tl.cumsum` does it in one pass; the
  remaining gap is 1.36 us on a kernel that only exists to feed G2.

## 6. The switch

One environment variable per module, **unset = off**:

| variable | module | arms |
|---|---|---|
| `TILEINFER_STEP_PREP_TL` | `qwen4_step_prep.py` | metadata builder + visible/counts |
| `TILEINFER_QWEN4_GBSA_TL` | `gbsa_qsa.py` | G2 compressor + group prefix |

* Read **per call** (`1|true|yes|on`, anything else is off), so a run can flip an arm without a
  restart and a misspelled value can never arm an unvalidated kernel.
* `tl=None` keyword on the shipped entry points overrides the environment; the tests and the bench
  use it to measure both arms in one process.
* The off path is the pre-existing code: with the variable unset the module does not import the
  TileLang arm at all (`test_default_off_does_not_import_the_tilelang_arms` runs that in a fresh
  interpreter), the Triton kernel is launched with the same arguments
  (`test_*_seam_off_path_*`, spy kernels), and the added work per call is one `os.environ.get`
  plus two dict increments in a module-level counter.
* Any rejection - unsupported dtype, out-of-contract `num_reqs`, a tilelang that suddenly fails -
  is a **fallback**, recorded in `tl_state()["fallback_reason"]`, never an exception in a step.
* The host launch *count* is unchanged in both directions (one launch per call), which is the
  number that matters for these seams: they are called out of graph, so in production the host
  launch cost dominates. Nothing here removes a launch.

`tl_state()` is the reporting surface: `calls`, `tl_calls`, `fallbacks`, `fallback_reason`,
`error`, the module name and the resolved switch. It is what the `tileinfer plan:` line and any
later A/B run should read instead of inferring from logs.

## 7. `gbsa_store.py`: no port, and the import stays

`gbsa_store.py` has **no `@triton.jit` kernel**. The kernel it runs is a *string*
(`MERGED_KERNEL_SOURCE`) that is `triton.jit`-ed inside `paired_kernel()`, and `import triton`
appears only inside `paired_kernel()` and `store_rows_pair()` - i.e. lazily, on purpose, so that a
CPU box can import the module.

So there is nothing to port and nothing to move out: the `import triton` is *required* by the
current design (it is what compiles the merged source), it is already lazy, and deleting it would
break `paired_kernel()`. The kernel is a fused strided row copy (`_store_rows_pair_kernel`, two
sources into two destinations with a stride-0 broadcast form) - it has no arithmetic to re-express,
and a TileLang version would be a `T.copy` pair whose value over the Triton string is that the
pair could be described instead of string-manipulated. Recommendation: **leave it**. If the
"everything is TileLang" rule is read strictly, the cheapest compliant change is a
`store_rows_pair_tl.py` holding two `T.copy`s behind the same switch, and it should be its own
task: the file's contract (a 3-D row with a stride-0 broadcast axis) is subtler than its 141 lines
suggest, and it is not on the step-prep hot path.

## 8. Reproducing

```bash
source scripts/env-ascend102.sh
# CPU only (switch plumbing, config coverage, the off path) -- on a box with an NPU the
# device cases would otherwise run outside the lane
.work/qwen4/venv/bin/python -m pytest tests/test_stage_kernels_tilelang.py -q \
    -k "switch or seam or cfg or declines or import or parsing or override"
# device: parity at the production shapes (skipped without an NPU)
.work/qwen4/venv/bin/python tools/device_lane.py --cards 1 --wait-min 60 -- \
    .work/qwen4/venv/bin/python -m pytest tests/test_stage_kernels_tilelang.py -q
# replay A/B, both arms in one process
.work/qwen4/venv/bin/python tools/device_lane.py --cards 1 --wait-min 60 -- \
    .work/qwen4/venv/bin/python .work/qwen4/tl_port/bench_stage_kernels.py
```

Every number in §5 comes from that last command (`bench_stage_kernels.json`, written next to it).
Every parity claim in §4 comes from the second one.

## 9. Risks and limits

* The G2 prefill arm is 256 blocks x 8 program slots: a program slot whose index is beyond
  `nprog` is skipped by a block-uniform `if`, so idle slots cost a compare; the buckets
  (`g2_cfg`) are tight enough that at most one bucket boundary's worth of slots is idle.
  Above 4096 programs the arm declines (`ValueError` from `g2_cfg`) and the seam falls back -
  production decode is 20 and the largest measured prefill chunk is 1937.
* The metadata kernel keeps the request capacity at 256 (`_REQ_CAP_MIN`); beyond that it declines.
  `max_num_seqs` is 16-64 in every measured window.
* `rows > 8192` (visible/counts) declines; `max_num_batched_tokens` is 8192.
* The port is not a performance project. If someone wants the 0.5-1.6 % back, the lever is the
  launch count (folding the prefix into the G2 kernel, or the visible/counts block into the
  metadata builder), not the carrier.

## 10. Recommendation

| kernel | parity | replay vs Triton | enable? |
|---|---|---|---|
| QSA metadata builder | bitwise | **0.69x** both shapes | **yes** - the only kernel that is both hot (2x/step) and clearly faster |
| visible / counts | bitwise | **0.72x** decode, 1.10x prefill | **yes** - 28 % faster on the shape that runs 9x/step; the prefill penalty is 1.4 us/step |
| group prefix | bitwise | 2.27x | **no** - it only exists to feed G2; if G2 stays on Triton this switch is moot |
| G2 compressor | bitwise | 1.43x decode, 1.38x prefill | **no** - +3.6 us/step at decode and +38 % of the prefill kernel time, for a kernel that is already 0.5-1.6 % of the frame |

So: `TILEINFER_STEP_PREP_TL=1` is ready to arm (both kernels bitwise, both faster on the decode
shape). `TILEINFER_QWEN4_GBSA_TL` should stay unset until the per-program cost of the G2 port is
brought down - which needs a different formulation (one vector pass per program with the scalar
phase folded in), not more micro-tuning of the current one.

The G2 port is kept, tested and switchable anyway: it is bitwise equal, it is the only way the
"every kernel is TileLang" rule can be satisfied for that kernel, and the day the per-program cost
matters the work above is the starting point.
````

## §10 第三轮「平台开销」族（2026-12-11）—— 原 `docs/design/round3_platform_20261211.md`（已归档）

> 只搬数字与判决，不搬过程。退役副本 `.work/qwen4/doc_prune/retired/round3_platform_20261211.md`
> （该文件从未入库，无 sha），三条 `plat3.*` claim 随迁到本节。43 % 标定的字节账全文（4.239 / 1.652 /
> 1.587 三处）已并入 `step_ledger.md`；本节只补该文**未被任何活文档覆盖**的两块：attention 族建账，
> 以及 P1/P3 的实现记录。基准记号：kt0 = `.work/qwen4/vs_vendor/json/kt_ours_c1_decode_w0.json#rows/i`，
> csv0 = 同目录 `dedup_ours_w0_decode.csv`，lg = `.work/qwen4/fixed_cost_audit/ledger.json`；口径
> c=1 / TP=2 / ISL 1024 / OSL 128 / 127 步窗，TPOT 9.420 ms，Σdur 12.563 ms。

### 10.1 "4.239 ms / 45 %" 是**残差**，不是测量量

`4.239 = 9.636 − 2.626(unique/R) − 0.271(结构重读) − 2.501(未建账族)`，而 `9.636 = Σdur 12.563 − 集合原始行 3.975 + 集合预算 1.047`。两个软假设都不在测量里：① `R = 1.22 TB/s` 只是 `tools/kernel_table.py` 的名义峰值，`lm_head` 实测 **1.356 TB/s = 111 %** ⇒ 分母偏保守、残差被系统性高估；② Σdur 12.563 **大于** TPOT 9.420（计算流与 HCCL/AICPU 流重叠）⇒ 本族所有 ms 都是**独占设备时间**，折墙钟必须 P10 实测、**不得相加**。

| 字节口径（同一残差定义） | 字节地板 | 残差 ms | /9.420 | /9.636 |
|---|---:|---:|---:|---:|
| R=1.22，issued（原口径） | 2.895 | **4.240** | 45.0 % | 44.0 % |
| R=1.356，issued（lm_head 实测） | 2.604 | 4.531 | 48.1 % | 47.0 % |
| R=1.356，unique（再去结构重读） | 2.362 | 4.773 | 50.7 % | 49.5 % |

⇒ **"45 %" 是下界，可靠区间 45.0–50.7 %**；45.0→48.1 的差额全部来自 R，**与 attention 无关**（它没有字节项）。去重后的平台总池 `6.741 = 9.636 − 2.895`：83 次集合 1.047（属 R2-1，不是"平台"）｜MoE 2.420（GMM 1.514 + 路由/shared 0.408 + init/final/topk 0.319 + SwiGlu 0.179）｜元素级碎片 333 次 0.593｜`hc_mix` down/up + `hc_combine` 0.692｜GEMM 残差 + lm_head 0.261｜sampling/mamba 尾 0.077｜**attention/linear-attention 17 名 1.652（唯一无主）**。

四处口径更正：① **4.239 里没有 attention**——它在 2.501 那个"未建账"桶里，把 1.831 加进去会**重复计数**；② 4.239 的每一微秒都已分派（1.047+2.241+0.692+0.303−0.042 = 4.241）；③ `SwiGlu`（0.179 ms、80 次/步、shape `8,512→8,256`）是 **MoE 专家激活**，被 `ledger.py` 的 `ATT` 名字表误分进 attention；`hc_mix stats(c=16)` 的 0.383 在 c=1 **发射 0 次**、不属于 4.239；④ `decisions.md` 的 L10 行已覆盖 GDN 三核 0.49 + state 63 MB + 发射 564 发 + lm_head 并判"固定开销/无对象"，本文件的新增部分是 **L10 未覆盖的 1.159 ms**（GBSA 0.249 + 索引器 0.143 + AI_CPU 元数据 0.145 + compress 0.098 + 其余单块核 0.524）。

### 10.2 attention 族：79.6 MB/步，1.587 ms 没有字节解释

17 名合计 **304 次/步、79,577,796 B、字节地板 65.2 µs（家族 1.652 ms 的 3.9 %）**；R=1.356 时 58.7 µs。逐核（次/步 × µs/次 = ms/步）：GBSA 10×24.90 = 0.249｜LightningIndexerV2 10×14.30 = 0.143｜fused_gdn_gating 30×5.89 = 0.177｜RecurrentGatedDeltaRule 30×5.62 = 0.169（state 2×1 MiB 往返）｜CausalConv1d 30×4.90 = 0.147｜l2norm 60×1.98 = 0.119｜layer_norm 30×3.64 = 0.109｜`_compress_qsa_groups` 10×9.79 = 0.098｜LI metadata 1×89.23 = 0.089｜`_store_qsa_rows` 40×2.01 = 0.080｜split_qkv_rmsnorm_mrope 10×6.01 = 0.060｜GBSA metadata 1×55.51 = 0.056｜`_qsa_rmsnorm_mrope` 10×4.41 = 0.044｜`_prepare_qsa_gbsa_rows` 10×4.19 = 0.042｜prepare_lightning+pack 20×2.95 = 0.059｜`_build_qsa_metadata`（**本仓自研**）2×5.58 = 0.011。

① issued/unique ≤ 1.11（GBSA 的 Q 被 28 块各读一次 = 110 KB）⇒ **字节账干净**，1.831 不是被少算的字节撑起来的；② 地板只占 3.9 %，字节的 **79 % 是 GDN 的 state 往返 60 MiB/步**（fp32 必搬；bf16 省 0.045 = L10③ 已记的 U 档），全注意力 KV 只有 11.1 MB（10 层 × 1088 × 1 kv head × 256 × 2 × 2 B）；③ 计数器上界也不改写结论：全族 `aic+aiv_mte2` 忙 246 µs/步、按峰值折 300 MB ⇒ 地板上界 246 µs（14.9 %），仍有 **1.41 ms（85 %）无字节解释**（MTE2 仅 26 % 效率，小粒度分页 gather）；④ **18/18 与厂商臂逐核同值**（比值 0.96–1.05、族合计 0.994）⇒ 这**不是我们的回归**，是厂商 attention 栈自身的平台成本，唯一自研项 `_build_qsa_metadata` 只有 11 µs；⑤ 机制：**192/304 次是单块核（1/56 AIV）**共 0.622 ms（37.7 %）、载荷 <2 MB；2 次 AI_CPU 元数据 0.145 ms；GBSA 的 cube 忙 24.55 µs 但 **MAC 只忙 0.477 µs（1.9 %）**，LI 的 MAC 0.031 µs；RGDR/conv 只占 16/56、8/56 个 AIV（mte2 比 27.6 % ≈ 16/56）；gdn gating 用 56 块跑 **1 行**（`batch=1`、`BLK_BATCHES=64`，55 块全掩码）。**单块核时长地板**（设备端，≠ L10④ 的 0.034 µs 宿主发射单价）：本 trace 36,670 个低工作单块核 p5 **1.08 µs** / p50 1.69 µs。

### 10.3 六个候选（全按立项线 0.45 ms/步判）

P1 **L≤2048 时旁路索引器** 0.291（W，**选它**）｜P2 两个 AI_CPU 元数据核去重/常量化 0.089–0.145（W，与 A0 `qwen4_meta_fuse` 部分重叠须 owner 认领）｜P3 **无压缩组的步不发射 compress** 0.073（W，逐位）｜P4 RGDR 按 dv 切 16→64 块 0.084（U，厂商 aclnn 无 tiling 入口 ⇒ 必须换核 + ULP）｜P5 **gdn gating 按 batch 定 grid** 0.132（W，可降到 ~1.5 µs；L10① 视 GDN 为"固定 5 µs 无对象"，P5 是反例）｜P6 GBSA 换稠密短上下文路 0.238 / 用现成 FIA-short 臂 0.209 ⇒ **单独立项不成立（<0.45）**，只能并入 P1 附带。pick = P1+P3+P4+P5 捆绑 **0.580** > 0.45。

**摊薄与消除分开定价**：本族 1.652 ms 是**每-forward 常量**（`decisions.md` 的 A≈9.04 ms 的一部分，c=1 时占步时 91 %）。消除降每一次 TPOT（全 c 受益），摊薄只涨吞吐 ⇒ 不可相加，也不可把 c=8 的摊薄写进 c=1。**最可能落空：host-bound，不是算错**——1.652 ms 全是设备独占时间且几乎全是厂商核（18/18 同值），删掉只缩短图、不缩短"图后的宿主空隙"，一旦步尾 2.03 ms 空转不变，墙钟收益趋近 0。

### 10.4 P1/P3 实现记录（代码在树里，默认关）

开关 `TILEINFER_QWEN4_INDEXER_BYPASS`（P1）、`TILEINFER_QWEN4_COMPRESS_SKIP`（P3），默认 `0`；回滚 `TILEINFER_DISABLE_QWEN4_INDEXER_BYPASS` / `TILEINFER_DISABLE_QWEN4_COMPRESS_SKIP`。代码 `tileinfer/providers/capability/qwen4_indexer_bypass.py`（判定 + 参考算术）与 `tileinfer/bridge/qwen4_indexer_bypass.py`（三个厂商 call site + 计数器）；plan id `9126628fda14f7e5` 未动（两条都是 bring-up hook，不进 plan 选择）。测试 **61 例**（`tests/test_qwen4_indexer_bypass.py`）；metrics 两块 `indexer_bypass{calls,bypassed,bypassed_chain,bypassed_metadata,filled_rows,skipped_reason,reason_hist,errors}` / `compress_skip{calls,skipped,skipped_reason,reason_hist,rows_skipped,errors}`，`selfreport` 两行（`installed && calls>0 && bypassed==0` 直接打 `GATE-NEVER-FIRED`）。

- **"全集选择"逐位成立**：GBSA 稀疏块循环按 `kvBlockIdx` 升序且入参声明为"升序有效前缀"（`generic_block_sparse_attention_kernel_arch35.h:345`、`gbsa_sparse_kv_geometry.hpp:20-21`）；**有**跨 tile online-softmax 缩放（`block_epilogue_online_softmax.hpp:576` 的 `hm = vmax(lm, gm)` + `epilogueRescaleO`），所以"无缩放"这半条不成立；但全集时 LI-v2 输出**逐元素等于 `arange(n)`** ⇒ tile 序列、running max、rescale 因子、累加顺序与"稠密/无选择"完全一致 ⇒ 浮点**逐位相同**。条件：`ceil(L/compress_ratio) ≤ block_topk`，`block_topk = token_topk // compress_ratio = 2048//4 = 512` ⇒ **L ≤ 2048**（精确界 `floor(L/4) ≤ 512` 即 L ≤ 2051，实现故意取 `ceil`，这样"2049 不回退"按设计回落；`compress_ratio` 变大或 `token_topk` 变小会自己失效）。
- **两处必须同时跳**：P1-`chain`（`qsa_select_paged_tokens_lightning_v2`，消 LI + `prepare_qsa_lightning_v2_inputs` + pack）与 P1-`metadata`（`_prepare_lightning`，消 `lightning_indexer_metadata` 89.23 µs/步）——metadata 张量是 LI 的实参，单跳 metadata 会让 LI 读到上一步的张量。P3 返回的是**同一批字节**（`torch.zeros` 的 `(rows,1,head_dim)` + `(rows,3)`；对 `valid_row=False` 的行厂商核累加器本来就是 0、`first_positions` 写 0），不是占位符。P3 额外包 `QSAIndexerMetadataBuilder.build`（`seq_lens_cpu_upper_bound`/`query_start_loc_cpu`）与 `AscendQSAIndexer._update_and_compress`；async spec decode 下该界是乐观界 ⇒ "有 speculative 配置 ⇒ 不跳"。
- **图捕获闸门（本次实现最重要的发现，可复用到任何"每步量"分支）**：ACL 图里的 Python 分支在**捕获时求值一次**，之后每次 replay 不再求值。若按每步判在图里分支，就会把"捕获时（warmup，L 很小）成立"固化下来 ⇒ 任何 `L>2048` 的 replay 都静默用错块集——这是**错答案，不是慢**。所以：eager 服务（`enforce_eager`/`cudagraph_mode=NONE`）每步可判；图 + prefill/混合步（`num_prefills>0`）每步可判；图 + uniform decode 只认**图不变量** `ceil(max_model_len/compress_ratio) ≤ block_topk`（本配置 `MAX_MODEL_LEN=32768` ⇒ **fail-closed**、计 `max_model_len_over_budget`）；图 + compress "本步无完成组"每次 replay 都会推进 ⇒ **恒 fail-closed**、计 `graph_frozen`。`graph_mode()` 读 `enforce_eager`/`cudagraph_mode`（配置整数，不读设备）并叠 `torch.npu.is_current_stream_capturing()`，读不到配置按"图服务"处理；`TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH=0|1` 只用于 A/B。
- **关闸逐位**：两开关全关 ⇒ 与"未安装"逐位相同（子进程 + `MetaPathFinder` 屏蔽 `tileinfer.bridge.qwen4_indexer_bypass`，比对输出缓冲 sha256；unset 与 `0` 两臂都比）。
- **兑现率**：生产 `start_qwen4.sh` 默认 ACL 图 + `MAX_MODEL_LEN=32768` ⇒ decode 步只兑现 `metadata` 点的 **89.23 µs/步**，`chain` 点（10×(14.30+2.98+2.95) ≈ 0.203 ms/步）在图上必须 fail-closed，P3 在图上**一次都不可能跳**（0.073 同样落空）⇒ 0.291 / 0.073 应读作"eager 或 prefill 步的上界"，图上 decode 实际可兑现上限 ≈ **0.089 ms/步**（约 P1 的 31 %），且要先在 `metrics` 里看到 `bypassed_metadata>0`。第二风险：MTP/prefix 复用的 `skip_topk` 步根本不调 `_select`，包装器不改那条路。

> 依据：`9.636 ms − 3531532805 B / 1.22 TB/s − 2.501 ms`（3531532805 B 是 issued 总量，2.501 = attention 1.831 + 碎片 0.593 + 尾 0.077）。

```claim
id: plat3.residual_r122
expr: 9.636 ms - 3531532805 B / 1.22 TB/s - 2.501 ms
equals: 4.240 ms +/- 0.005
percent_of: {numerator: 9.636 ms - 3531532805 B / 1.22 TB/s - 2.501 ms, denominator: 9.42 ms} == 45.0% +/- 0.2
direction: lower_is_better
source: docs/topics/platform_facts.md:524
note: 3531532805 B 是 issued 总量（lg total_bytes_step）
```

> 依据：同上残差换分母 `1.356 TB/s`（`lm_head` 实测，lg `#lm_head_check/implied_tbs`）。

```claim
id: plat3.residual_r1356
expr: 9.636 ms - 3531532805 B / 1.356 TB/s - 2.501 ms
equals: 4.531 ms +/- 0.005
percent_of: {numerator: 9.636 ms - 3531532805 B / 1.356 TB/s - 2.501 ms, denominator: 9.42 ms} == 48.1% +/- 0.2
direction: lower_is_better
source: docs/topics/platform_facts.md:536
note: unique 口径再得 4.773 / 50.7%
```

> 依据：attention 族 1651.7 µs 减其字节地板 79577796 B / 1.22 TB/s = 65.2 µs（家族 1651.7 µs 的 3.9 %）。

```claim
id: plat3.attn_no_byte_account
expr: 1651.7 us - 79577796 B / 1.22 TB/s
equals: 1.587 ms +/- 0.005
percent_of: {numerator: 1651.7 us - 79577796 B / 1.22 TB/s, denominator: 9.42 ms} == 16.8% +/- 0.2
direction: lower_is_better
source: docs/topics/platform_facts.md:548
note: 17 名合计，不含属 MoE 的 SwiGlu
```
