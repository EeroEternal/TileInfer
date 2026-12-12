# textgated_residual — 接管 `HC.mix`（`aclnnTextGatedResidual`）设计

> **状态**：设计（未实现、**未占卡**、未起服务、未改 vLLM / vllm-ascend / CANN 源码、未 commit、未动 `.work/` 原始数据）。
> **本文的数字只来自三处**：`op_summary` CSV（§1）、vendor 源码行号（§1.4 / §3）、以及本仓已落盘的实测 JSON（引用到文件）。
> **契约偏差声明**：`docs/perf_design_contract.md` §1 要求下界臂在评审前上卡实测。本轮无卡。替代做法是——
> 本设计要证的**下界臂 A0 已经在既有实测里存在**（§1.4，`P1_sweep_T.json` 18 点 + `hc-dot-occupancy.md` 的 81-site 冷权重体制），
> 剩下三个臂（A1/A2/A3）写成**一次 lane 能跑完**的预注册实验（§4.3），不需要新设计上卡。

---

## 0 判决摘要（先给死，再给证据）

| # | 结论 | 强度 / 证据位置 |
|---|---|---|
| **V0** | **前提纠正 1：token 数不是 576。** 96.5% 的调用是 **T=8**（30,480 / 31,590），占本核时间 **77.6%**；T=3641 占 15.5%，T=2560 占 3.1%，T=520 占 2.6%，T=1 占 0.4%。`Input Shapes` 首槽 = `1,8,8192` | CSV 直方图，§1.1 |
| **V1** | **前提纠正 2：9.44 MB/call 里 98.1% 是权重。** 权重（down 4 MiB + up 4 MiB + gate 64 KiB + gamma 32 KiB）= **8.487 MB**；激活（x 128 KiB + mixed 32 KiB + inj 64 B）= **0.164 MB**。这个算子本质是「8 张小激活流过 8.4 MB 冷权重」 | §1.2 |
| **V2** | **前提纠正 3：`Block Num` 不缺。** 31,590/31,590 行都是 `Block Num=28`、`Mix Block Num=56`，即 **28 AIC + 56 AIV、单 wave 满核**；CSV 的 `cube_utilization(%)=85.07` 是**块驻留率**不是 MAC 忙率。`cube 10.2% / dma 25.3% / vec 8.1%` 的成因是**相位串行**（V0→C0→V1→C1 四段 + C0 内的 gate 子相位）+ **相位内空核**（C1 只用 22/28 核、gate 只用 14/28），不是「块数过少」 | §1.4 + 源码行号 |
| **V3** | **前提纠正 4：这颗核的接管已经实现，且本次采集没打开它。** `tileinfer/providers/capability/hc_mix.py`（1,059 行，commit `6c5d399`）+ `tileinfer/bridge/qwen4_hc.py`（1,019 行）就是 mix 的接管；**1210 这次 run 的 plan 没有选它**：`features hc_mix=not-requested(mode=auto; hc.mix not selected by this plan)` | `.work/qwen4/logs/cap_1210_085155.log:374`（rank0 pid 2436329）；同一日志 `:11` 的另一个进程 `selections=10 (... tileinfer.qwen4_hc_mix=1 ...)` |
| **V4** | **契约 §7 的口径纠正**：接管 `combine` 的是 `hc_combine`（trace 里 `_combine_final_kernel` 31,200 次 / 132.8 ms / 1.75% 正在跑，实现 `providers/capability/hc_combine.py:231`），不是 `hc_mix`。`hc_mix` 是 **mix 那一半**，本次 trace 里它**一次都没跑**（CSV 中不存在 `_hc_*` 核） | §7.1 |

**三档判决（判据见 §5，写死在看到任何新数据之前）**

| 臂 | 内容 | 收益 | 档 |
|---|---|---:|---|
| **D1** | 把 plan 选上 `tileinfer.qwen4_hc_mix=1`（**不改一行代码**） | 本核 **−33.6%** = **0.52–1.34 ms/步**（区间见 §1.6，中位 1.20）= 墙钟 2.3–6.0% | **进交付**（成本 = 一个 plan 字段） |
| **D2** | v2：3 发射 → 1 发射（跨 block barrier，TileLang）＋ 相位内 28 核铺满 | 预测 **≈17%**，区间 **[5, 37]%**（由 A1 的 `t_copy` 6.9–12.3 µs 决定），**跨 X 线** | **只做最小验证**：先跑 A1/A2/A3 三个测量臂（§4.3），不写核 |
| **D3** | U 档微调（KS 8→16、只切 N、CB 128→64 等） | 最好 3.7%（KS=16，实测 −7.8% × 权重） | **判死** |

一句话：**这颗核当前值 17% 的原因 100% 是「没打开」，不是「没实现」；把 33.6% 拿到手之后，剩下的那 17% 还要先花一次 lane 证明它真有 17%。**

---

## 1 §1 契约：现状、构成假设、证伪下界臂

### 1.1 取证 1 —— 真实 token 形状（任务书问题 1）

口径：`tools/kernel_table.py` 同一份 CSV
（`.../PROF_000001_20261210085441264_02436329KMGGRHLD/mindstudio_profiler_output/op_summary_20261210085803.csv`，
688,194 行，md5 `82daaa4941e540dcdca45307ed40e11b`，227,141,792 B），过滤 `Op Name` 含 `TextGatedResidual` ⇒ 31,590 行，与 kernel 表的 `calls` 一致。

| 形状 `Input Shapes` 首槽 | 送不送 gate | calls | 占比 | 总 ms | 时间占比 | µs/call（mean / p50 / min / max） | 有效带宽 |
|---|---:|---:|---:|---:|---:|---|---:|
| **`1,8,8192`** | 是（5 入参） | **30,480** | **96.5%** | 1,003.8 | **77.6%** | **32.93 / 32.84 / 31.3 / 44.6** | **262.7 GB/s** |
| `1,8,8192` | 否（4 入参） | 381 | 1.2% | 10.7 | 0.8% | 28.08 / 28.02 / 27.2 / 30.8 | 305.8 GB/s |
| `1,520,8192` | 是/否 | 243 | 0.8% | 33.4 | 2.6% | 137.45 / 137.70 / 125.6 / 142.6 | 139.2 GB/s |
| `1,3641,8192` | 是/否 | 243 | 0.8% | 199.9 | 15.5% | 822.63 / 821.84 / 817.6 / 887.6 | 101.0 GB/s |
| `1,2560,8192` | 是/否 | 81 | 0.3% | 40.4 | 3.1% | 498.77 / 496.23 / 485.8 / 541.5 | 122.2 GB/s |
| `1,1,8192` | 是/否 | 162 | 0.5% | 4.6 | 0.4% | 28.40 / 28.15 / 27.0 / 34.4 | 300.4 GB/s |

- **形状只有 6 个（10 个含 dtype 变体），全部 `env × 8192`**，`env ∈ {1,8,520,2560,3641}`。`1×T×8192` = `B×S×hyper_hidden`，与 `hc_fused.py:65-73` 的 `hidden_states.ndim != 2 or shape[-1] != hyper_hidden_size` 检查一致（`unsqueeze(0)` 后是 `[1,T,8192]`）。
- `T=8` 的分布极紧（31.3–44.6，p50 32.84，mean 32.93，**mean−p50 只有 0.09 µs**）⇒ 这是**单一稳定成本**，不是冷/热混合。
- **`mean=40.92 µs` 是混合数**：77.6% 的 T=8（32.9）与 15.5% 的 T=3641（822.6）混出来的。**任何成本模型都必须按 shape 分层，禁止用 40.9 当输入**（契约 §2.7 的同类口径错误）。
- 调用数/步：31,590 / 364 = **86.8**；其中 T=8 = **83.7 次/步**。与 `hc_fuse3.md` 实测的 **81 site/步**（40 层 × 2 + 1）差 2.7，量级上由 MTP 层解释（`mtp.py:228` 也调 `combine`，同一个 `AscendTextGatedResidual` 类），**此项未逐 site 核实，标"推断"**。
- 输出形状：`mixed` `1,T,2048` bf16（32,768 B @T=8）、`injection` `1,T,4`（bf16，64 B）。**注意 `Output Data Types` 是 `DT_BF16;DT_BF16;FLOAT;DT_BF16;DT_BF16`，第 3 个 dtype 对应空 shape 槽** ⇒ 按槽位配对时 injection 记 bf16（64 B），不是 fp32。

### 1.2 取证 2 —— 权重 / 激活字节拆分（任务书问题 2）

T=8 主形状（`hidden=2048, hc_count=4, hc_lowrank=256, hyper=8192`），逐张量：

| 张量 | 形状 | dtype | 字节 | 类别 |
|---|---|---|---:|---|
| `x` | `1,8,8192` | bf16 | 131,072 | 激活 |
| `_textgr_down` | `256,8192` | bf16 | **4,194,304** | 权重 |
| `_textgr_up` | `8192,256` | bf16 | **4,194,304** | 权重 |
| `w_gate` | `4,8192` | bf16 | **65,536** | 权重 |
| `gamma` | `8192` | **fp32** | **32,768** | 权重（fp32，不可省） |
| `mixed` | `1,8,2048` | bf16 | 32,768 | 激活 |
| `injection` | `1,8,4` | bf16 | 64 | 激活 |
| **合计** | | | **8,650,816 B = 8.651 MB** | 注：298.10 GB / 31,590 = **9.437 MB 是被大 shape 拉高的全 shape 均值**，不是 T=8 的每调字节 |

- **权重 8,486,912 B = 98.11%；激活 163,904 B = 1.89%。** 每步按 83.7 次计：**724 MB/步**只有约 13.7 MB 是激活。
- 与 `docs/archive-index.md`（原 `kernel-table-20261210.md`） 的 298.10 GB 完全闭合（我按同一 `_slots` 配对规则重算，逐形状求和 = 298.10 GB / 1292.8 ms）。
- **这直接杀掉了两类方案**：(a) 任何「减少激活搬运」的优化上限是 1.9%；(b) 任何「提高激活复用」的说法在本核上没有对象（每个 token 只过一遍）。

### 1.3 取证 3 —— L2 能不能装下（任务书问题 3）

- **CSV 里没有任何 L2 列。** 48 列中只有 `aic_icache_miss_rate` / `aiv_icache_miss_rate`（`head -1 | tr ',' '\n' | grep -i cache` 只命中这两条），这两个是**指令 cache**，与数据 L2 无关。⇒ **无法从本 CSV 判定**，不给代理量。
- 判别实验**已经做过等价版**，不必重跑：`docs/notes/hc-dot-occupancy.md` §1.1 用「同一份权重连发 30 次」（`--sites 1`，L2 热）vs「81 个 site 轮转」（`--sites 81`，冷）测同一批核：

| 体制 | down µs | up µs | 与 trace 之比 |
|---|---:|---:|---|
| `--sites 1`（L2 热） | 6.18 | 6.72 | 0.74 / 0.88 |
| `--sites 81`（冷，现网） | **8.00** | **7.58** | **0.96 / 0.99** |
| trace R54（同窗口 n=40,824） | 8.311 | 7.633 | 1.00 |

- 结论：**L2 命中只值 −23% / −13%，而且现网体制（81 site × 8.42 MB = 724 MB/步 ≫ L2 112 MB）已经是冷的，无处可留。** 「把权重钉在 L2」这条路的可得收益 = **0**（这与契约 §2.1 的 R25 结论同向：权重字节占比高 ≠ 有权重延迟可省）。
- 任务书要求的「同一层连续调 N 次测时间是否随 N 下降」在这个实验里就是 `sites 1 vs 81`，**已经给出符号**：会下降 −23%，但**真实负载拿不到**（因为 81 个 site 的权重不同，L2 装不下 724 MB）。**⇒ L2 假设不是"死"，是"不可达"**，两者都通向同一个处置：不立项。

### 1.4 取证 4 —— `Block Num` 与占用（任务书问题 4）

**`Block Num` 的分布是常量**：31,590 行全部 `28`；`Mix Block Num` 全部 `56`；`Task Type` 全部 `MIX_AIC`；`OP State` = static 31,023 / dynamic 567。⇒ **grid = 28 AIC + 56 AIV = 28 个 cube 核一次铺满、单 wave。**

于是「block 数过少导致占用不足」这个读法**是错的**，而 `cube 10.2% / dma 25.3% / vec 8.1%` 必须另找成因。源码给出两个真成因（我们的 shape：`D=8192, R=256, C=4, H=2048, M=8`，tiling 走 `fusedSmall` 分支：`text_gated_residual_tiling.cpp:330-340`，`usedAic=aicNum=28`、`mTask=M`、`splitkFactor=14`、`SetBlockDim(28)` 在 `:438`）：

1. **相位串行**：`hc_small_fused_kernel.hpp:376-448` 是 V0 → AIC C0 → AIV V1 → AIC C1 四段，中间两个全 grid 屏障（`:409-413` 的 `HcAivSyncAll/HcAicWait(FLAG_V0)`、`:434-438` 的 `FLAG_V1`）。每个相位都要「等全体」，所以任一相位不满核时，全核一起等。
2. **相位内空核**（这是我说的"占用不足"的正确形态，与"block 数少"不同）：
   * **C1（up，4 MiB，占 48.5% 字节）只用 22/28 核**：`nTiles = (H + NH-1)/NH`，`NH=96`（`:441` 实例化 `HcC1TileEpilogue<Element,96,128,128,32,false>`），`2048/96 = 21.33 → 22`，循环 `for (hb = id; hb < 22; hb += 28)`（`:345`）⇒ **id 22..27 六个核整段空闲 = 21.4% 的机器**。
   * **gate（64 KiB）串在 down 之后、只用 14/28 核**：`gateTasks = gateMn*gateSplit = 1*14`（`:241`），`for (rank = id; rank < 14; rank += 28)`（`:274`）⇒ 只有 id 0..13 参与，另外 14 核在等；而 down 已经把 28 核占满（`downTasks = mn*sk = 2*14 = 28`，`:231-239`）。
   * **C0（down，4 MiB）虽然 28/28，但每核 190 KiB 串在 2 深流水上**：`sk=14` ⇒ `ak = (18 或 19)*32 = 576/608`，`an = 160 或 96`；最重的核搬 `608*160*2 = 190 KiB`，用 `MmadPingpongPreLoad<ArchTag,false,false,1,false,2,2,2,2>`（`:110`）即 **L1A/L1B 各 2 深、L0C 1 深**（模板参数名见 `arch35/catlass_ext/hc_dispatch_policy.hpp:25-31`）。

**自洽性检查**：28 核单 wave 是无法"再加块"的，所以 cube 10.2% 只能由「相位之间互相等」+「相位内 6/14 核空」解释；这两条都对着源码行号，不是从计数器反推。

### 1.5 40.9 µs/call 的构成假设（分层，不给单一模型）

只用**同一代码路径**的两个点（T=1 与 T=8 在 tiling 上完全同构：`mTask=M`、`TM=128`、`nTiles=2`、`mn=2`、`sk=14`、C1 走 `M<=128` 分支 ⇒ **唯一变化的量是 M**）：

```
T=1 : 28.32 µs, 8.507 MB
T=8 : 32.93 µs, 8.651 MB
⇒ 固定项 a = 27.66 µs/次，边际项 b = 0.659 µs/token
```

- 固定项 27.66 µs 里 = **8.487 MB 权重流过 + 5 个相位的固定开销**，等效 **306.8 GB/s = 25.1% 峰值**。
- 边际项 0.659 µs/token 对应 20.5 KB/token 的激活 ⇒ 31 GB/s 的边际速率，**不是带宽行为**，是 rms_norm/epilogue 的向量工作（4 stream × 2048）。
- 与峰值下界比：8.487 MB / 1.22 TB/s = **6.9 µs**。现状 27.66 ⇒ **4.0× 差距全在"怎么把冷权重喂给 cube"**。

### 1.6 证伪下界臂（契约 §1 的硬要求）

**A0（已测，无需卡）——「v1 存在」臂：只改"谁实现"，其余（形状、权重、dtype、进程、窗口）全同。**
`P1_sweep_T.json`（同进程、真权重、每点 3 次、`kernel_details` 求和）在 18 个 T 上同时测 vendor 与 ours：

| T | vendor µs | ours µs | ratio | 备注 |
|---:|---:|---:|---:|---|
| 1 | 20.26 | 10.70 | **1.894** | 向量路径 |
| **8** | **25.30** | **16.89** | **1.498** | **主形状** |
| 16 | 26.08 | 21.17 | 1.232 | |
| 24 | 27.17 | 26.50 | 1.026 | 交叉点 |
| 32 | 26.28 | 34.08 | 0.771 | **我们更慢** |
| 512 | 117.57 | 124.01 | 0.948 | **我们更慢** |
| 1024 | 275.78 | 203.62 | 1.354 | |
| 3840 | 855.22 | 503.02 | **1.700** | |

- **A0 的判据已达成**：T=8 ratio 1.498 = **−33.2%**，是 X（25.3%，§5）的 **1.33 倍**。
- A0 的**弱点必须写清**：它只改了一个"变量"——整个实现；因此它证明的是**收益存在**，不是**机制**。机制要靠 A1/A2/A3。
- A0 的**体制可迁移性**：`P1_sweep_T` 的绝对 µs 与 `hc-dot-occupancy.md` §1.1 的 81-site 冷权重体制一致（down+up+stats = 8.00+7.58+1.3 = 16.9 vs P1 的 16.89，差 0.06%），而该体制把 trace 的时长/`aic_mte2`/`cube_utilization` 三个量复现到 ±5% ⇒ **ratio 可以往 trace 上折**。
- 折出来的每步收益是**一个区间，不是一个数**（§2 的纪律）。三个端点，全部只用 ratio（绝不跨口径混绝对值）：
  * **上端 1.34 ms/步**：ratio 用实测 1.498 ⇒ `32.93/1.498 = 21.98 µs` ⇒ 省 10.95 µs/call × 83.7 = **1.34**。
  * **中位 1.20 ms/步**：把 trace 的 1292.8 ms 整体按 1.498 折 ⇒ 864.4 ms ⇒ **1.18**（与按形状分组算出的 1.195 一致，§1.1 的分组给了 T=3641 的 1.68 与 T=1 的 1.894，正好抵掉 T=520 不服务那部分）。
  * **下端 0.52 ms/步**：ratio 压到 18 点里**最差的可迁移点** 1.232（T=16 那一行）⇒ `32.93/1.232 = 26.73 µs` ⇒ 省 6.2 µs × 83.7 = **0.52**。
  * ⇒ **区间 [0.52, 1.34]，中位 ≈1.20 ms/步 = 墙钟 5.4%。** 立项看区间**下界**是否仍 ≥0.5 ms（是），交付验收仍必须走契约 §2.5 的 ABBA 十臂五对（§8 第 4 行）。

**A1（待测，一次 lane）——「纯搬运」下界：只改"有没有 GEMM/归一化"，字节数、块数、L2 体制、dtype 全不变。**
一个 `copy2` kernel 把 8.42 MB（down 4 MiB + up 4 MiB 顺次）从 GM 搬到 GM，`grid=28`、`BM×BK` 与现网同。它给出**这台机器在这个尺寸上能做到的搬运上限**。
判据：`t_copy(8.42 MB, 28 blocks)`。

**A2（待测，一次 lane）——「发射 floor」：只改"核里做多少事"。**
空 Triton kernel（只 `tl.store` 一个字节）与 `1/2/4/8` 个 K-chunk 的 down（Kcut 探针）⇒ 线性拟合 `t = t0 + c·iters`。`hc-dot-occupancy.md` §3 已有一份：`t0 = 2.69 µs, c = 0.654 µs/iter`（4 点，残差 ≤4%，见 §2.2）。**A2 只需补一个空核点**，用来把 `t0` 拆成「发射 + prologue」。

**A3（待测，一次 lane）——「barrier」臂：只改"有没有跨 block 同步"。**
TileLang 核，`grid=28`，做一次 `ascend_sync_inter_arrive/wait`（`hc_fuse3.md` §4.3 已确认 TileLang-ascend 有该原语，Triton-ascend 没有）⇒ 给出一次 grid barrier 的价格。

**为什么 A1/A2/A3 就能判死/判活 v2**：v2 的预测式是 `t_v2 = t_launch + t_copy + t_barrier + t_vec`，三个未知量正好由 A2/A1/A3 给出，**不需要先写核**。判据在 §5.3 预注册。

**X 的定义与"为什么不更低"**：见 §5.1。

---

## 2 §2 成本模型（数据点、参数个数、变量隔离）

### 2.1 模型 M-I：`t = a + b·T`（**只对 fusedSmall 路径、T∈[1,8] 有效**）

| 数据点 | 值 | 来源 |
|---|---:|---|
| `t(T=1)` | 28.32 µs | CSV，162 次，p50 28.15 |
| `t(T=8)` | 32.93 µs | CSV，30,480 次，p50 32.84 |
| 拟合 | `a = 27.66 µs`, `b = 0.6586 µs/token` | 2 点 2 参数 |

- **自由系数 2 个、数据点 2 个 ⇒ 按契约 §2.2 第 3 条（系数个数必须 < 点数−1）本模型"未验证"**，只允许用来**排序**（"固定项占 84%"），**不允许**用来定判据。若要升格，需补 T=2/4 两点（已有 162 次 T=1 与 30,480 次 T=8，缺 2/4 两档的线上样本；A2 的 lane 里顺手就测了）。
- **变量是否隔离：是。** T=1 与 T=8 的 tiling 完全同构（`mTask=M`、`TM=128`、`nTiles=2`、`mn=2`、`sk=14`、`downTasks=28`、`gateSplit=14`、C1 走 `M<=128` 分支），只差 M。
- **不许外推到 T≥520**：`M>256` 时 `TM` 从 128 变 256（`:416/418`），`sk = 28/mn` 从 14 变 7，且 `M≥896` 走大路径（`smallN=0`，ring slot）。T=520 的实测 137.45 µs 与模型预测 27.66+0.659×520 = 370 µs **差 2.7 倍**，这就是"跨 regime 混用"的现场反例。

### 2.2 模型 M-II：`t_down = t0 + c·(kchunk/128)`（v1 的 down 核，grid=8，BK=128，冷权重）

来自 `docs/notes/hc-dot-occupancy.md` §3 的 Kcut 探针（真机、T=8、81-site 冷权重、30 次 profiler 中位）：

| `iters`（K 循环长度） | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 实测 µs | 3.34 | 4.22 | 5.48 | 7.92 |
| 拟合 µs | 3.34 | 4.00 | 5.31 | 7.92 |

- `t0 = 2.69 µs`、`c = 0.654 µs/iter`；**4 个数据点、2 个自由系数**（满足 §2.2 第 3 条），残差 ≤ 4%。
- **变量隔离：是。** 只截断 K 循环次数；grid(8)、BK(128)、每 iter 字节(64 KiB)、dtype、dummy 权重全部不变。
- 由它读出的两个**硬件事实**（这是后面 §4 判定的基础，不是猜想）：
  * 每 iter 64 KiB / 0.654 µs ⇒ **单核稳态 100 GB/s**，8 核聚合 **801 GB/s = 66% 峰值**；
  * 每发射固定 **2.69 µs**，占 v1 的 3 次发射 = **8.1 µs / 16.9 µs = 48%**。
- **模型的边界**：这只对 down 核成立。up 核一次搬运是 `[CB,RANK]=[128,256]=64 KiB`，4 个 stream ⇒ 4 次；按本模型 `2.69 + 4×0.654 = 5.31 µs`，实测 **7.58**，**差 43%**，因为 up 还有 4 stream 的 epilogue 与 `part` 归约（`hc_mix.py:602-610` 归约 + `:615-630` 累加）。**禁止把 M-II 套到 up 上。**

### 2.3 每个假设对应的 CSV 实测值（契约 §2 第 1 条）

| 假设 | 对应的 CSV 量 | 值 | 变量隔离 | 结论 |
|---|---|---:|---|---|
| H1 带宽受限 | `bytes/总ms/1.22TB/s` | 18.9%（全 shape）/ **21.5%**（T=8） | 只读 | **否** |
| H1' 带宽受限（去掉激活后） | 权重 8.487 MB / 27.66 µs | 25.1% 峰值 | T=1 vs T=8 | **否** |
| H2 占用受限（块数） | `Block Num` 分布 | 28/28 恒定 | 只读 | **否（块已满）** |
| H2' 占用受限（相位内空核） | `cube_utilization` 85.07 + 源码 22/28、14/28 | 6/28 与 14/28 | 源码 | **是（局部）** |
| H3 延迟受限（相位串行） | `cube 10.2 / dma 25.3 / vec 8.1` 全低 + 4 个全 grid 屏障 | — | 源码 + 计数器 | **是（主因）** |
| H3' 延迟受限（每发射 floor） | M-II 的 `t0 = 2.69 µs` × 3 发射 = 8.1 µs | 48% of v1 | 是（Kcut） | **是（可攻）** |

### 2.4 禁止用字节账外推（契约 §2.1 的自查）

本核**权重占 98.1%**，按字节账"能把权重流量压掉就等于能省 98%"——**这个推论在本设计里被明确禁止**，理由有三条本仓已发生的反例：
1. `R25`：`_hc_down_dot_kernel` 权重占 71%，把权重流量压 160 倍，时间只 −1.08%（L2 兜住了）。
2. `R48`：形状写反（`[T,2048]` vs `[T,8192]`），整个成本模型反向。
3. 本核的 L2 实测（§1.3）：L2 全命中只值 −23%，**字节与时间是两个量**。
⇒ 本文所有收益结论都不来自字节账，而来自 **A0 的 ratio** 与 **A1 的纯搬运实测**。

---

## 3 §3 内部量边界：UB 248 KiB / cube 28 / vector 56

### 3.1 硬件锚点（先钉死，后面全部按它算）

| 量 | 值 | 出处 |
|---|---|---|
| UB | **248 KiB = 253,952 B = 2,031,616 bits** | 编译器实测报文：`ub overflow, requires 2822144 bits while 2031616 bits available`（`hc-dot-occupancy.md` §2）；2031616/8 = 253,952 = 248×1024 ✓ |
| cube 核 | **28** | `Block Num=28`（CSV，31,590/31,590）；`usedAic=aicNum=28`（`tiling.cpp:337-340,438`） |
| vector 核 | **56** | `Mix Block Num=56`（CSV）；`HcSubBlockNum()` = 2（`hc_small_fused_kernel.hpp:36,48` 的 `GetBlockIdx()/HcSubBlockNum()`） |
| L1 | 512 KiB（本文不用它做常驻，见 §3.5） | 本仓已固化事实：**本芯片没有 L1→UB 通路**，`perf_design_contract.md` §2.2 末条 |

### 3.2 我要用的 tile：v1 现网（必须先算通，它是 A0 的基线）

`_dot_config(8)` = `BM=16, BK=128, KS=8, BT=16, CB=128, n_cb=16`（`hc_mix.py:715-741`），`NARROW=False`。

**UB 占用算式**（每个 program，bf16 输入 / fp32 累加器；`s` = 流水倍数）：

```
UB = s · (BM·BK + B_tile) · 2B  +  BM·BN·4B  +  ~4 KiB(掩码/gamma/rstd)
```

| 核 | `B_tile` 的真实形状 | `s=2` | `s=3` | `s=4` | ≤248 KiB? |
|---|---|---:|---:|---:|---|
| down（`BN=RANK=256`，B 是 `[BK,256]`） | 128×256×2 = 64 KiB | 2·(4+64)+16 = **152 KiB** | **220 KiB** | 288 KiB | s≤3 ✓，s=4 ✗ |
| up（每 stream 一张 `[CB,RANK]=[128,256]`，`hc_mix.py:617` 逐 stream 载入） | 128×256×2 = 64 KiB | 2·(4+64)+8 = **144 KiB** | 208 KiB | 272 KiB | s≤3 ✓，s=4 ✗ |

- 两个已知可编译的配置都 ≤248：**down 152 / up 144**，算式与实测一致。反证：若把 up 的 4 个 stream 权重记成"同时活在 UB"（每 stage 4+256 = 260 KiB），算式会给 `2·260+32 = 552 KiB ≫ 248` 而实际能编译 ⇒ 证明 B 是**逐 stream 单张**，这是 `:617` 的循环结构决定的，不是猜。
- **推论（后面 §5 要用）**：在 `BN=256 / CB×4` 这组 tile 下，**UB 把流水深度封在 3**。想更深必须把 N 切小（`BN=128` ⇒ 每 stage 36 KiB ⇒ s=6 时 224 KiB ✓），而 N 切分已被 E1 实测为 **+1.6%（grid 16）/ +85%（grid 32）** ⇒ "深流水"和"多块"在 UB 与实测两侧互相打架。

### 3.3 v2 候选的 tile 与 UB（单发射、两相位，§5.2 的 D2）

| 相位 | tile | 每 stage | `s` | UB | 断面 |
|---|---|---|---:|---:|---|
| P1 = down+gate（28 核，`an=160/96`，`ak=576/608`） | `BM=16, BK=128, BN=160` | 4+40 = 44 KiB | 4 | 4·44+10 = **186 KiB** | s=5 → 230 ✓，s=6 → 274 ✗ |
| P2 = up+epilogue（28 核，`an=320`） | `BT=16, BK=128, BN=320` | 4+80 = 84 KiB | 2 | 2·84+20 = **188 KiB** | s=3 → 272 ✗ |
| （备选 P2'） | `BT=16, BK=128, BN=224` | 4+56 = 60 KiB | 3 | 3·60+14 = **194 KiB** | ✓ |
| （备选 P2''） | `BT=16, BK=64, BN=320` | 2+40 = 42 KiB | 4 | 4·42+20 = **188 KiB** | ✓（K 只 256，4 chunk 足够） |

**P2 的满波条件**：块数 `ceil(8192/BN)` 必须 ≤28（单 wave）且尽量接近 28。`8192 = 28×292.57`，而 `BN` 只能是 16 的倍数 ⇒ **块数永远不可能是 28**（8192 只有 2 的幂因子）。**这是本设计的硬约束，必须写在纸面上**：28 核满波在 `8192` 上**做不到**，能做到的是
- `BN=320` ⇒ `ceil(8192/320)=26` 块（26/28 = 92.9%，**比现在的 22/28 = 78.6% 好，且 26 < 28 ⇒ 单 wave 无尾**）；
- `BN=288` ⇒ 29 块（29 > 28 ⇒ 一轮半，**最差**，禁止）；
- `BN=256` ⇒ 32 块（32/28 = 1.14 波 ⇒ 4 核做两块；同类变体实测 **down grid-32 +85%**（`down KS8 NR64`）、**up grid-32 +24.5%**（`up CB64`），两条都在 `hc-dot-occupancy.md` §3），禁止。
⇒ **选 `BN=320`（26 块）**，这是"满波"与"不产生尾波"之间唯一可用的点。

### 3.4 MTE2 与 cube 的流水倍数（每个数字给算式）

- 单 K-chunk（`BK=128`、`BN=160`）搬运量 = `128×160×2 = 40 KiB`；按单核稳态 100 GB/s（§2.2 实测）⇒ **MTE2 0.40 µs**。
- 同一 chunk 的 cube 工作 = `16×160×128 = 327,680 MAC`；单核 cube 峰值 = 4096 MAC/cycle（16³/cycle）× 1.8 GHz = 7.37 TMAC/s ⇒ **0.044 µs**。
- ⇒ **MTE2 : cube = 9.0 : 1**。这是"权重流"算子的必然形状，也说明**cube% 低不是缺陷**（cube 只需 11% 的时间就能喂完）。
- 流水倍数取 `s=4`（UB 允许 5）：4 个 chunk 在飞 = 160 KiB/核 outstanding；26 核 ⇒ 4.06 MiB 在飞，**一次性把 P2 的全部权重（4.19 MB）几乎全部挂起**，理论上限 = 4.06 MiB / 延迟。**延迟未测**，这正是 A1 要给的量，本文不编。

### 3.5 不用 L1 常驻（已证伪，不重复踩）

契约 §2.2 末条已固化：**本芯片没有 L1→UB 通路**，把权重钉在 L1 后向量收尾仍要从 GM 重搬。本设计的所有 tile 都在 UB 里，不提出任何"常驻 L1"的方案。

---

## 4 §4 区间判定：带宽受限 / 延迟受限 / 占用受限

### 4.1 三个区间的数字（逐条给证据）

| 区间 | 判据 | 本核实测 | 成立？ |
|---|---|---|---|
| **带宽受限** | `bytes/1.22TB/s ≥ 60%` 或某条 MTE ≥ 60% | 18.9%（全 shape）、**21.5%**（T=8）、25.1%（固定项）、v1 的 down 66%（**只有这一项接近**） | **否**（vendor 侧）；v1 的 down 是"接近但不满" |
| **延迟受限** | 各 pipe 都低 + 单次时长 ≫ 任一资源忙时 | cube 10.2 / dma 25.3 / vec 8.1；T=8 的 32.93 µs 里**最忙的一条（dma 25.3%）只忙 8.33 µs**；4 个全 grid 屏障（`:409,420,434,445`） | **是（主因）** |
| **占用受限** | grid < 核数，或相位内空核 | grid 28/28（块满）；但 C1 **22/28**、gate **14/28** | **局部是**（相位内空核） |

### 4.2 判定

**主判定：延迟受限（相位串行 + 每发射 floor）。** 副判定：**相位内占用不足**（C1 只用 22/28、gate 只用 14/28），但它单独最多值 C1 相位的 21% 与 gate 子相位的 50%；而给 C1 提高占用必须改 N 切分，N 切分在 E1 上实测为 **+85%（grid 32）/ +1.6%（grid 16）** ⇒ **副判定不可单独立项**。

三选一的答案：**延迟受限**。并且这不是"猜"：
- 若是带宽受限，8.42 MB 在 1.22 TB/s 下应 6.9 µs，实测 27.66（4×）；
- 若是占用受限（块数），`Block Num` 已经是 28/28，无处可加；
- 只剩"相位之间互相等"+"每次发射有 2.69 µs 的固定价"，两者都在 §2.2 被实测标定。

### 4.3 判别实验（一次 lane 跑完，预注册符号表）

**装置**：单卡单进程、`torch_npu.profiler` 取 `kernel_details` 的 `Task Duration` 之和（与 `P1_sweep_T.py` 同口径）、81-site 轮转（冷权重复现 trace，`hc-dot-occupancy.md` §1.1）、每点 30 次取中位。**ETA ≈ 90 s 设备时间**。

| 支 | 只改什么 | 观测量 | 预注册符号 / 判决 |
|---|---|---|---|
| **A1** | 有无 GEMM（换成 copy2，字节/块数/体制不动） | `t_copy(8.42 MB, grid=28)` | 判决式 `t_v2_pred = t_copy + 3.69`（= `t0 2.69` + barrier 0.5 + 向量收尾 0.5）：`t_copy ≤ 9.0 µs`（≥935 GB/s）⇒ v2_pred ≤12.7 ⇒ **延迟假设成立、D2 立项**；`9.0 < t_copy ≤ 12.3` ⇒ **只做最小验证**；`t_copy > 12.3 µs`（<685 GB/s）⇒ **D2 判死** |
| **A2** | 核里做多少事（空核 / 1 / 2 / 4 / 8 chunk） | `t0`（空核）与斜率 `c` | `t0 ≥ 2.0 µs` ⇒ "每发射 2.69 µs 主要是发射不是 prologue" ⇒ 3→1 的收益上界 5.4 µs（≈32%）成立；`t0 < 1.0 µs` ⇒ 3→1 只值 <2 µs ⇒ **D2 判死** |
| **A3** | 有无一次 grid barrier（TileLang，`grid=28`） | `t_barrier` | `t_barrier ≤ 0.5 µs` ⇒ 3→1 可行；`> 1.5 µs` ⇒ 屏障吃掉大半收益 ⇒ **D2 降级为"只做 3→2"**（−16%，只够最小验证） |

**判决式（写死）**：`t_v2_pred = t_copy + 3.69 µs`。`≤ 12.7 µs` = v1 的 0.75× ⇒ 立项；`(12.7, 16.0]` ⇒ 最小验证；`> 16.0` ⇒ 判死。（12.7 = 16.9×0.75 见 §5.2；16.0 = v1 的 −5% 边界。）

---

## 5 §5 三档判据（写死数字）

### 5.1 X 的推导（为什么是 25.3%）

- **机器分辨率**：`perf_design_contract.md` §2.5 的判决器预注册 `--effect-us 900`：n=5 对、σ≈1 ms 时，**< 0.90 ms/步的效应拿不到 PASS**。所以任何 <0.90 ms/步 的收益在本机**不可判定**，不能作为立项依据。
- **本核的量**：3.552 ms/步（1292.8 ms / 364 步），墙钟 22.29 ms/步。
- ⇒ **X = 0.90 ms/步 = 本核的 25.3% = 墙钟的 4.04%**。
- **为什么不更低**：(a) 低于 0.90 ms/步在本机数学上不可判（契约 §2.5），立项了也验收不了；(b) **免费的 D1 已经给 33.6%**，任何 <25.3% 的 v2 都被"直接开开关"支配，不该占一轮实现；(c) 4.04% 的墙钟已经是"单个算子能影响端到端"的合理上限量级——本核 17% 的份额决定了它的 25% 就是整机的 4.2%。

### 5.2 三档

| 档 | 判据（相对**现网 vendor**） | 判据（相对**已可用的 v1**） | 处置 |
|---|---|---|---|
| **进实现** | 收益 **≥ 0.90 ms/步（≥25.3%）** | 再省 **≥0.90 ms/步**（16.9 → ≤12.7 µs/call） | 排实现轮次，走 §6 的验收 |
| **只做最小验证** | 0.18–0.90 ms/步（5–25.3%） | 0.18–0.90 ms/步 | 一次 lane、不接服务、不改默认、不出交付 |
| **判死** | < 0.18 ms/步（<5%） | 同 | 归档，写进 `optimization-registry.md` |

已就位的三个判决：**D1 = 33.6% ⇒ 进交付（实际是改 plan）**；**D2 预测 ≈17%（区间 5–37%，由 A1 的 `t_copy` 决定）⇒ 跨线，只做最小验证**；**D3 = 3.7% ⇒ 判死**。

### 5.3 预注册的 kill rule（在看到 A1/A2/A3 之前写死）

1. A1 的 `t_copy > 12.3 µs` ⇒ **D2 判死**，不再讨论。
2. A2 的 `t0 < 1.0 µs` ⇒ **D2 判死**（3→1 的收益上界 <2 µs < 0.18 ms/步）。
3. `t_v2_pred > 16.0 µs` ⇒ **D2 判死**。
4. 任何一档的验收若需要改 `KS`（split-K 深度）⇒ **自动降为 U 档**并重新过 §6.3 的门（这堵死了"用 KS=16 蒙 7.8%"的路）。

---

## 6 §6 逐位验收（W 档 vs aclnn）

### 6.1 结论先行：**W 档（与 aclnn `torch.equal`）不可达**，必须在动手前写死

与 aclnn 逐位一致要求**每一个 fp32 中间量的加法顺序都相同**。本算子有四处顺序不可复现，且**都是结构性的，不是实现水平问题**：

| # | 位置 | aclnn 的顺序 | 我们能拿到的顺序 | 证据 |
|---|---|---|---|---|
| 1 | grouped rms_norm 的归约 | 厂商的树形 + 它自己改过的 `Rsqrt`（本树有未提交改动把 `Sqrt`+`Div` 换成 `Rsqrt`；**该改动是否进了线上 .so 未核实**） | Triton 的 `sum` 归约树 | `op_kernel/arch35/tiles/hc_forward_tiles.hpp` 的 `git diff`（该树三处未提交改动之一） |
| 2 | down 的 split-K 归约 | 14 路 fp32 部分和，`SplitkReduceAdd` 定序 | 我们 KS=8 的 8 路定序 | `hc_small_fused_kernel.hpp:231-239` + `hc_mix.py:844` |
| 3 | cube 的 K 累加粒度 | C0: `L1=<TM,160,256>`、`L0=<TM,160,64>`；C1: `LK=128, L0K=32` | Triton `tl.dot` 的 BK=128 内序 | `hc_small_fused_kernel.hpp:111-112`（C0）、`:441`（C1 模板实参） |
| 4 | 输出的收尾 | `(sum/4) → bf16` 一次舍入，但 4 个 stream 的累加序由 `MmadPingpong` 定 | 我们的 `static_range(4)` 顺序 | `hc_mix.py:615-630`（4 stream 循环）、`:631-633`（`/4 → bf16`） |

**⇒ 这不是"没做到"，是"不可能做到"**（除非把厂商 kernel 的每一条指令顺序抄一遍，那就等于不换实现）。所以本文按任务书要求**提前降级为 U 档**，并给出量化方案（§6.3）。**这一条在实现前定死，不留到实现后。**

### 6.2 能达到的最强档：**W（相对 v1）**，仅对"只改发射结构"的 D2-M1 成立

D2 的主机制是「3 发射 → 1 发射 + 一次 grid barrier」。它**只搬动代码位置，不改任何归约顺序**：split-K 的部分和仍按 `ks` 升序加、仍先 `(acc/4)` 再 `silu` 再 `.to(bf16)`、cube 的 `BK=128` 序列不变。因此 **D2-M1 应当与 v1 逐位相同**（`torch.equal`）。
- 判据：`torch.equal(out_v2, out_v1)` 在 `T ∈ {1,8,520,2560,3641}` × `{有/无 gate}` = 10 个 case 上全 True。
- 这条**不需要**与 aclnn 比，所以它是一个**比 U 档更强、比 W 档更弱**的档；它的价值是：**D2 不需要重新过 ULP 门**，只需要过一次"v1 vs aclnn"的 U 门（已在 §6.4）。

### 6.3 降级 U 档的量化方案（可执行，不自创指标）

复用已落盘的 `P1_ulp_l1.json` 口径（**不重新发明**）：

1. **参考链**：fp64 + 5 个指定窄化点（`exact5`，主口径）；`exact_plan`（只末端窄化）作为披露用副口径。
2. **主指标** `ulp_S`：以 `S[row] = max_{s,h} |sigmoid(g_s[h])·xn_s[h]|`（该行最大项）为单位，逐元素算 ULP。
3. **四个门（绝对值）**：`p99.9 ulp_S ≤ 1`、`max ulp_S ≤ 2`、`near-zero max_abs ≤ 2 ulp_S`、`injection max ulp_S ≤ 2`。
4. **四个门（相对 vendor）**：以上四项也**必须 ≤ vendor 的数**（这才是"不劣化"的真实判据）。
5. **形状覆盖面**：`T ∈ {1, 8, 1024, 3840}`（4 个独立形状；T=8 是主形状，T=1 是向量路径，T=1024/3840 是 prefill）+ `T=128` 仅作诊断。
6. **额外两项**：`cosine ≥ 0.9999`；**ΔPPL**（服务级，见 §6.5）。

### 6.4 已知的 U 档实测（`P1_ulp_l1.json`，可直接引用，不用重测）

| T | 臂 | p99.9 ulp_S | max ulp_S | near-zero max | injection max | 四项 ≤ vendor？ | absolute 全过？ |
|---|---|---:|---:|---:|---:|---|---|
| **8** | ours(`narrow_false`，现网) | **0.0996** | 0.1986 | 0.0245 | 3.474 | **是** | **否**（injection 3.47 > 2） |
| 8 | vendor | 0.1014 | 0.2447 | 0.0345 | 3.474 | — | 否（同一个数） |
| 1 | ours | 0.1336 | 0.2138 | 0.0035 | 0.424 | 是 | 是 |
| 1024 | ours(`narrow_true`) | 0.0781 | 0.5233 | 0.0243 | 3.969 | 是 | 否（injection） |
| 3840 | ours(`narrow_true`) | 0.0808 | 0.5110 | 0.0318 | 3.993 | 是 | 否（injection） |

- **关键读法**：T=8 上 `injection` 的 3.474 ULP **与 vendor 完全相同**（同一个数），说明这是 `injection` 这一路的**固有条件数**，不是我们的误差；把"绝对门 injection ≤ 2"当失败会误杀 vendor 自己。**⇒ 验收用第 4 条（相对 vendor）为主，第 3 条的 injection 项需按 vendor 值重新标定**（这是一条对既有门禁的修正建议，写在这里以免实现后才发现）。
- ~~`narrow` 的取值是**形状的函数**（`qwen4_hc.narrow_for(T)`：T<128 为 False）~~ **2026-12-10 更正**：
  这条「按形状切换口径」的规则已被删除。`narrow` 现在恒为 `True`，只由 `TILEINFER_QWEN4_HC_MIX_NARROW`
  显式关闭；而**接缝本身默认关闭**（`TILEINFER_QWEN4_HC_MIX_MODE=vendor`）——因为「`narrow=True`
  就能对厂商逐位」的假设已被实测证伪（短 prompt 4 条里 2 条不同、`max|Δlogprob|=1.82`），见
  `docs/archive-index.md`（原 `hc_mix_bitwise_fix_20261210.md`）。

### 6.5 ΔPPL 方案（一次 lane，不占卡的部分先写好）

- 装置：同一进程、同一 checkpoint、两臂（vendor / ours），**固定 200 条 prompt × greedy、`max_tokens=256`、`temperature=0`**，取每 token 的 logprob。
- 判据：`|ΔPPL| ≤ 0.3%` **且** top-1 token 一致率 `≥ 99.5%`；任一不达标 ⇒ 该 T 档不进服务。
- **为什么需要它而 ULP 不够**：ULP 是"与 fp64 的距离"，ΔPPL 是"与 vendor 的行为距离"。本算子的 `mixed` 直接进残差流，跨 40 层会累积；`P1_ulp_l1` 只能证明单算子不劣于 vendor，**不能**证明 40 层之后不漂移。

---

## 7 §7 与既有接线的关系

### 7.1 现状交接（先纠正任务书的一处口径）

| 半边 | 谁接管 | 实现 | 本次 trace 里在跑吗 | 证据 |
|---|---|---|---|---|
| `combine`（最终注入） | **`hc_combine`** | `providers/capability/hc_combine.py:231` `_combine_final_kernel` | **在跑**：31,200 次 / 132.8 ms / 1.75% | kernel 表第 8 行；`bridge/qwen4_hc_combine.py:392-438` |
| `mix`（入口混合，本算子） | **`hc_mix`** | `providers/capability/hc_mix.py:460/506/572` 三个 Triton 核 | **没跑**（CSV 里 0 个 `_hc_*`） | `.work/qwen4/logs/cap_1210_085155.log:374` |

⇒ **本设计要接的是 mix 那一半；而 mix 的接管代码已经存在（1,059 + 1,019 行），差的是 plan 里一个字段。** 本设计的交付因此是「**D1 一行配置 + D2 的判据**」，不是「从零写一个算子」。

### 7.2 挂法（函数级 hook，不改 vendor 文件）—— 已实现，此处固化契约

- **挂点**：`vllm_ascend.models.qwen4_exp.hc_fused.AscendTextGatedResidual.mix`（`hc_fused.py:65`）。声明在 `tileinfer/bridge/compat_hooks.py:92-108`（`kind="monkeypatch"`，`disable_env="TILEINFER_DISABLE_QWEN4_HC_MIX"`）。
- **机制**：`qwen4_hc.install()`（`qwen4_hc.py:920-975`）保存 `cls.mix` 原函数后替换为包装器；包装器把 Triton 启动器藏在 `torch.library.custom_op` + `register_fake` 后面（`torch.compiler.allow_in_graph` 曾一并写过，但对 `torch.ops.*` 调用约定无效，已在 `qwen4_hc.py:438-440` 删除），dynamo 只看到一个节点（`qwen4_hc.py` 头注释 §"Why an opaque custom op"）。**这是被 `HC_COMBINE_RETRACTION.md` 实验 1 逼出来的：纯 python wrapper 会让 decode 图报 `Unsupported method call`。**
- **不改 vendor**：`hc_fused.py` 一个字节都不动；失败路径返回 `False`，`compat_hooks.install_compat_hook`（`:403-460`）记一条 failed，服务按 vendor 继续跑。

### 7.3 默认关闭与回滚（三级，全部 fail-closed 到原方法）

| 开关 | 效果 | 证据 |
|---|---|---|
| **plan 不选** `tileinfer.qwen4_hc_mix` | **连装都不装**（effective 默认 = 关） | 日志 `:374` 的 `not-requested(... not selected by this plan)` |
| `TILEINFER_DISABLE_QWEN4_HC_MIX=1` | `install()` 立即返回 `False`，类不被碰 | `compat_hooks.py:91`；`qwen4_hc.py:853-855` |
| `TILEINFER_QWEN4_HC_MIX_MODE=vendor` | 装上但每次调用 `orig(self, x)` | `qwen4_hc.py:26`、`:920` |
| `TILEINFER_QWEN4_HC_MIX_MODE=auto`（**默认**） | 按 `T ≤ T_MAX=16 or T ≥ T_MIN=1024` 分派；`[17,1023]` **不服务** | `qwen4_hc.py:92-93`；`P1_sweep_T.json.derivation` |

- `[17,1023]` 不服务这条正好避开了 T=512 的 ratio 0.948（我们更慢）⇒ **分派带是被实测数据选出来的，不是拍的**（`P1_sweep_T.json` 的 `T_MAX_rule`/`T_MIN_rule`/`ratio_floor=1.15`）。
- 本设计**新增要求**：把 `TILEINFER_QWEN4_HC_MIX_MODE` / `..._T_MAX` / `..._T_MIN` 也加进 `start_qwen4.sh` 的 `TI_EXPORTS` 列表（`start_qwen4.sh:120-131` 现在只导出了 `..._HC_COMBINE*`，没有 `..._HC_MIX*`）——否则命令行给的 mode 进不了引擎子进程，回滚只能改 plan。**这是一处真实的接线缺口，属"产品代码"，本轮不动，只登记。**

### 7.4 liveness / 生效性（契约 §2.5 要求）

三条同时成立才算"在跑"（P1-C 判据）：
1. `metrics` 里 `hc_mix.mode == "ours"`（`qwen4_hc.py:1005-1020`，dump 在 `/tmp/tileinfer-v3-metrics.json`）；
2. profiler 里 `_hc_down_dot_kernel` 次数 ≈ 84 × 步数、`_hc_up_dot_kernel` 同量级（**不是** 0，也不是 31590）；
3. `aclnnTextGatedResidual_*` 在 CSV 里的次数 = **0**（T=8 档）。

第 3 条是本设计特有的：**这个算子的"生效性"可以用一个负数证明**——表里第 1 名的 31,590 次必须消失。

**第 4 条（R35 之后补，§7.5）：`metrics.hc_mix.capture_ours_share`。** 上面三条只证明"eager 调用里是我们"；
服务真正执行的是**捕获进 ACL graph 的那份拷贝**，它的分派在 capture 时就冻结了，replay 时不跑 Python。
所以"在跑"必须再加一条：捕获期冻结给我们的比例。R35 的 c=1 臂上这条只有 **9.8%**（`capture_ours_calls=811`
vs `capture_vendor_calls=7452`），而前三条**全部成立**——这正是它必须单列的原因。

### 7.5 ACL graph 捕获期的 90%：不是 hook 漏了，是 band（R35，2026-12-09）

**现象（已确证，勿重新推翻）**：R35 c=1 臂 `mode=ours` / `capture_safe=true` / 自检
`cosine 0.9999978` / 抓取探针 passed / 5/5 进程 `hc_mix=installed`，但捕获期计数是
`capture_ours_calls=811`、`capture_vendor_calls=7452`（9.8%）——**冻结进图的那部分 mix 有 90% 是厂商
`aclnnTextGatedResidual`**（`.work/qwen4/raw/R35_metrics_B_on.json`）。

**归因：100% 是 band，0% 是 hook。** 同一份 dump 里 `fallback_shape=0`、`capture_before_probe=0`、
`fallback_exception=0`、`probe_status=ok`，而 `fallback_mode=14985 == vendor_calls`、
`fallback_capture=7452 == capture_vendor_calls`——即**每一次**捕获期退回厂商都走了
`dispatch_decision` 的 `in_band` 那条分支（`qwen4_hc.py:299` 的 `in_band` → `_serve` 的 `why != "ours"`，`qwen4_hc.py:803-809`）。
R35 的 **8 份 dump 全部是 811/7452（9.81%）**，五因里除 band 外全 0（`.work/qwen4/raw/R35_metrics_*.json`）：
这不是抖动，是可复现的确定性分派。算术可以逐项对上：

| 项 | 值 | 解释 |
|---|---:|---|
| 捕获的图尺寸 | 51 个（1,2,4,8,16,24,…,512） | `cudagraph_capture_sizes`，`R35_serve_B_on.log:357` |
| 每尺寸的捕获相位 | 2（PIECEWISE + FULL） | 同日志 `Capturing CUDA graphs (PIECEWISE): 51/51` / `(FULL): 51/51` |
| 每 forward 的 mix 调用点 | **81** = 40 层 × 2 + final mixer | `P6_DECODE_RESIDUAL_DESIGN.md` §1.2（profile 逐条核对） |
| 捕获期总调用 | 2×51×81 = **8262** | +1 = 抓取探针自己录进图的那一次（`_PROBE_ACTIVE`） ⇒ 8263 |
| 带内尺寸（T≤16） | 5（1,2,4,8,16） | 5×2×81 = **810**，+1 探针 = **811** ✅ |
| 带外尺寸（24…512） | 46 | 46×2×81 = **7452** ✅ |

**为什么不是 hook 漏抓（逐条排除，均有一手证据）**：

| 可能原因 | 判据 | 结论 |
|---|---|---|
| 挂错符号（模块函数/实例属性/缓存 bound method） | 挂的是**类属性** `cls.mix`（`qwen4_hc.py:958-961`），vendor 侧调用全是 `self.mix(...)`：`amd/hyperconnection.py:18` 与 `hc_fused.py:91` 的 `combine_and_mix` | 排除；捕获期 8262 次调用**全部**进了 `_serve`（否则总数会小于 2×51×81） |
| 另一条 `_fused_*` / 直接 op 调用点绕过 `mix` | `grep -rn text_gated_residual` 在 `site-packages/{vllm,vllm_ascend}` 只命中 `hc_fused.py:73` 的调用 + `:36` 的注册 import | 排除；没有第二个入口 |
| vendor 类在实例化后被换回 | `model.py:63,85` 在**类导入时**把 `upstream_hc.GatedResidual` / `upstream_model.GatedResidual` 换成 `AscendTextGatedResidual`，实例都在其后创建 | 排除；81 个点同一类 |
| 抓取探针没通过 → 记录 vendor | `capture_safe=true`、`probe_status=ok`、`capture_before_probe=0` | 排除；探针 passed 且 811 里含它自己录进图的 1 次 |
| 形状/精度/连续性被 `_check_args` 拒 | `fallback_shape=0` | 排除 |
| kernel 异常回退 | `fallback_exception=0` | 排除 |
| band（T∈[17,1023]） | `fallback_capture == capture_vendor_calls == 7452`，且 5 个带内尺寸 ×2×81 恰好等于 810（+1 探针 = 811） | **唯一成立** |

**为什么带外这些图本来就不该给我们**（不是"未测量"，是"测了并输了"）：`P1_sweep_T.json` 在
24/32/48/64/96/128/192/256/512 九个点上的 `vendor/ours` 比是 1.026 / 0.771 / 0.581 / 0.630 / 0.478 /
0.623 / 0.708 / 0.786 / 0.948——只有 24 勉强 >1，全部低于 `ratio_floor=1.15`。P6 的独立复测同向
（32…256 上我们慢 1.26–1.63×）。所以把这 46 个尺寸的图换成我们，**c≥24 的 decode 会变慢**，方向是负的。

**结论与边界**：

- 捕获期 T **就是图的请求数**（decode 每请求 1 token，所以 `T = graph batch`）。c≤16 时 replay 的是
  T≤16 的图，早就是我们（P6 §1.1：T=1 的 567 次 567/567 是我们）；这 90% 只影响 **batch ≥ 24 的 replay**。
  ⇒ **现有 `bench_sweep --concurrency 1,8` 的 O 臂（9.25–9.49 / 12.18–12.62）不可能因为"接住这 90%"
  而变快**：c=1 是 T=1 图、c=8 是 T=8 图，两支在捕获时就已冻结给我们；要看到差别必须跑到 c≥24，
  而那一段正是我们慢的地方。
  因此任何"c=1 decode 窗口里 25.8% 是厂商 mix"的读法都不成立，除非该窗口混入了尾块 prefill
  （T∈[17,1023]）或 batch≥24 的步——先按形状切段再谈占比（P6 §1.1 的同一个坑）。
- 要真正把 90% 拿过来，前置条件是**先有一个在 T∈[24,512] 赢的核**：单趟、traffic ≤ 厂商的 17.9 MB。
  triton-ascend 无跨核 barrier/atomic，做不到（P6 §3.2/§6.4）；判据写死 **T=256 单次 ≤ 60 µs**（现 92.9 µs）。
  按本条，本轮**不动 band、不动判据**（`dispatch_reason` 语义与 `dispatch_decision` 逐值相同，有 CPU 测试锁住）。
- 本轮只做两件不改变默认行为的事（`qwen4_hc.py`）：
  1. **归因可读**：`capture_vendor_calls` 原先是一个不透明的数，现在由 `_vendor_call` 按
     `out_of_band / probe_gate / shape / exception / mode` 五因之一计数（**五者之和恒等于
     `capture_vendor_calls`**），并加 `capture_vendor_t`（捕获期退回厂商的 T 直方图）与
     `capture_ours_share`（一个数就是本条判据）。单测：`tests/test_qwen4_hc_capture_attribution.py`
     ——它把 2×51×81 重放一遍，断言的正是 811/7452 这两个历史数字。
  2. **修一个真 bug**：`capture_before_probe` 在 `qwen4_hc.py:784` 自增却从未在 `_COUNTERS` 里声明，
     于是"探针之前就开始捕获"这条路径会抛 `KeyError`——抛在 custom-op body 里，等于把这个计数器要
     解释的那次捕获本身搞挂。现在已声明并在单测里覆盖。
  另：kernel 抛异常而退回厂商时，`capture_ours_calls` 现在会一并回退（原先只回退 `ours_calls`），
  否则计数会把一个从未产出图的核算成 ours。

**设备复核（一次 metrics 读，不需要 profiler）**：起服后读 `hc_mix` 块，
`capture_vendor_out_of_band == capture_vendor_calls`（应为 7452）、`capture_vendor_t` 恰为
46 个尺寸 × 162、`capture_ours_share ≈ 0.098`。若 `capture_vendor_shape`/`_probe_gate` 非 0，才说明
问题不在 band。

---

## 8 交付前的空白（逐条：谁测、判什么）

| # | 空白 | 怎么补 | 判什么 |
|---|---|---|---|
| 1 | A1 纯搬运下界 | 一次 lane（90 s） | `t_copy` vs 9.0 / 12.3 µs 两条线 ⇒ D2 生死 |
| 2 | A2 空核 floor | 同上 | `t0` ⇒ 3→1 的收益上界 |
| 3 | A3 barrier 价 | 同上（TileLang） | `t_barrier` ⇒ 3→1 可行否 |
| 4 | D1 的服务内 A/B | 按契约 §2.5 的 ABBA 十臂五对 | 中位 ≤ −900 µs 且双指标同号 ⇒ 交付 |
| 5 | ΔPPL | 一次 lane，200 prompt | §6.5 的两个数 |
| 6 | `T=2/4` 两点 | A2 的 lane 顺手 | 把模型 M-I 升格为"已验证"（3 点 2 参数） |
| 7 | `start_qwen4.sh` 的 `HC_MIX*` 导出缺失 | 改 1 行（属产品代码） | 回滚路径可用 |
| 8 | `injection` 绝对门的标定（§6.4） | 改 `P1_ulp_l1` 的门禁 | vendor 自身也过不了的绝对门必须改成相对门 |
| 9 | T∈[24,512] 的核（§7.5 那 90% 的唯一正解） | 新写单趟小 T 核（AscendC，Triton 做不到） | **T=256 单次 ≤ 60 µs** 才值得扩 band；现 92.9 µs |

---

### 附：本文所有引用的坐标

- CSV：`.work/qwen4/profile/raw/1210_085155/dp0_pp0_tp0_dcp0_ep0_rank0_2436329_20261210085441225_ascend_pt/PROF_000001_20261210085441264_02436329KMGGRHLD/mindstudio_profiler_output/op_summary_20261210085803.csv`（688,194 行 / 48 列 / md5 `82daaa49…`）
- 日志：`.work/qwen4/logs/cap_1210_085155.log:11`（选了 hc_mix 的进程）、`:374`（本次采集的 rank0，没选）
- vendor 源码（只读）：`/tmp/kilo/ops-transformer/mhc/text_gated_residual/op_host/text_gated_residual_tiling.cpp`、`op_kernel/arch35/kernel/hc_small_fused_kernel.hpp`、`op_kernel/catlass_hc_forward_mul_sum_tiling_data.h`
- 我们的实现：`tileinfer/providers/capability/hc_mix.py`、`tileinfer/bridge/qwen4_hc.py`、`tileinfer/bridge/compat_hooks.py:92`
- 捕获期归因（§7.5）：`.work/qwen4/raw/R35_metrics_B_on.json`（811/7452）、`.work/qwen4/raw/R35_serve_B_on.log:357`（51 个 capture size + 两相位）、`.work/qwen4/design/P6_DECODE_RESIDUAL_DESIGN.md`（81 = 40×2+1、以及"不是 hook 是 band"的独立结论）、单测 `tests/test_qwen4_hc_capture_attribution.py`
- 实测 JSON：`.work/qwen4/design/raw/P1_sweep_T.json`（18 点 vendor/ours）、`.work/qwen4/design/raw/P1_ulp_l1.json`（ULP 门）
- 既有判决：`docs/notes/hc-dot-occupancy.md`（KS/CB/N-split 全扫，NO-GO）、`docs/archive-index.md`（原 `hc_fuse3.md`）（三合一融合，NO-GO）
