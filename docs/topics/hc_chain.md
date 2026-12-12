# hc 链（`hc_mix` / `hc_combine`）：成本模型、字节账、九个候选与死案

> 合并自 11 篇 2026-12-11 文档（见 `decisions.md` 末表）。口径：**【实测】**= 已落盘设备读数（给 file:line）；
> **【推导】**= 由实测系数做的算术（操作数写全）；**【模型】**= 依赖未测假设。
> 本文不 pin `code:`（`hc_mix.py` / `hc_combine.py` 正被并发改动，sha 几分钟就漂），只 pin `source:` + `artifact:`。

## §1 口径（混用即错，先钉住）

| 量 | 值 | 基准 / 出处 |
|---|---|---|
| c=1 TPOT | **9.420 ms** | `.work/qwen4/exec_decomp/1211_134655/summary.json#1`（四臂 11.083953/9.420174/11.063133/9.478075） |
| c=16 交错 TPOT | **14.953 ms** | `inj_hint` H2 臂实测；融合天花板用它做分母 |
| `hc_mix` 每步调用 | **81** = 2×40+1（末层 mixer 只调 mix，`:467/:580`） | registry §2.16；与集合数 **83** 无关，两者不可互换 |
| `hc_combine` 每步发射 | **80**（=81−1；`model.py:583` 该处应也发 combine，1 次缺口未查清，用 P9 计数结清） | `kernel-table:77` 20160/252；`tagged_calls` 16929:16720 = 1.0125 |
| 集合通信每步 | **83**（82 AR + 1 AG） | registry §2.7.7 |
| bench 仪器（registry/任务书用） | 19.65 µs/site ⇒ 81×19.65 = **1.59 ms = 16.9 %** | registry:1296 |
| profile 仪器（唯一有逐核分解） | **18.94 µs/site** = down 10.64 + up 5.89 + combine 2.41 ⇒ 81×18.94 = **1.534 ms = 16.3 %** | `vs_vendor_profile:80-81` |
| 两仪器差 | 3.8 %（不解释、不混用；本文算术一律用 profile 列） | `hc_chain_round2` §1 |
| 核数分母 | **AIV 池 = 56**（向量核用）；**28 = AIC/cube**，只用于 `t>=2` 的 dot 分级（`hc_mix.py:121` 自注 "Cube cores"） | `fixed_cost_audit:21-23` |
| 速率基准 | 名义峰值 **1,364 GB/s**（=1.22 TB/s 标称 → 实测 1.36 TB/s）；c=1 实得 **764.5 GB/s** = 12,636,680 B / 16.53 µs；c≥2 实得 **1,092 GB/s**；16 块探针饱和 **994**；单块 107 | `fixed_cost_audit:18-19` |

**AIV=56 vs AIC=28 的教训**：第一轮把 28 套在向量核上，得出"32 块/28 核 = 1.14 波"的假机制（C3），
**当场撤回**；32 块占 56 AIV 的 57 %，**无波量化**。28/56 只影响"占用"这个解释，不影响任何字节/速率数字。

## §2 每-forward 成本模型（本文所有判决的基础）

`cost/token = A/(1+a·n) + B`，拟合 **A ≈ 9.04 ms**、**B ≈ 0.38 ms/token** ⇒ c=1（n=1）时约 **91 % 的步时是每-forward 固定成本**
（8.6–9.0 / 9.42 ms）。同算子、只改 T 的差分实测（`model_path_levers` §1.1）：

| 算子 | T=1 | T=8 | 增量 |
|---|---:|---:|---|
| `TextGatedResidual` | 29.32 µs | 33.35 µs | **+13.7 %**（8× token） |
| `_hc_combine_final` | 2.12 µs | 2.42 µs | +14 % |
| `hcom_allReduce` | 11.54 µs | 12.39 µs | +7.4 % |

**推断纪律**：A、B 两点分别取 ours c=1（9.42）与由 −18.7 % 反推的 c=8（≈12.08），**不是同一臂扫 T** ⇒ 只可用于排序与"能否掉一类改动"，
**不可当预测值**。汇率：空机图内口径下**一次集合 ⇔ 9.3 MB 权重流**（早先 5.89 MB 是旧口径）。
**判决规则（#28）**：*"多付每-forward 固定项、换每-token 收益"的交易，在 c=1 上恒亏* —— 收益侧结构性为 0，成本侧实测 80×9.45 ≈ 0.76 ms/forward。

## §3 c=1 的每 site 字节账（形状 `pick_blocks(1,32)=(32,1,1,8,2048,32,64,1)`，分母 56 AIV）

| 发射 | grid | 字节 | 其中权重 | 其中激活重读 | µs【实测】 |
|---|---:|---:|---:|---:|---:|
| `_combine_final_kernel` | 1 | 36,892 | 0 | 0 | 2.41 |
| `_hc_down_kernel` | 32/56 | 8,405,512 | 4,194,304 | **4,194,304**（x 两遍 1,048,576 + γ 1,048,576 + gate 2,097,152） | 10.64 |
| `_hc_up_kernel` | 32/56 | 4,231,168 | 4,194,304 | 32,768（lr+xn） | 5.89 |
| **合计** | | **12,673,572** | 8,388,608（**66.2 %**） | 4,194,304（**33.1 %**） | **18.94** |

**重读是结构性的**：down 按**输出行**切 32 program（每块 8 行），而 `ssq` 要整条 2048 宽 stream（`hc_mix.py:492`）⇒ 每 program 读整行
x 两遍（`:481`/`:491`）+ γ（`:536`）+ gate（`:543`）。与 stats 核的病（grid=16 各读全量 γ+gate）不同，也**不是** T=16 的 `part` 重读（T=1 `KS=1` 不产 `part`）。
**up 没这个病**：4.23 MB 里 99.1 % 是权重。

**两条缝与联合天花板**（`hc_chain_round2` §1.2）：
- **字节缝** = 4,194,304 ÷ 764.5 = **5.49 µs/site = 0.445 ms/步**（C1 扣掉 combine 新增 0.74 µs 后 3.94 ⇒ **0.319**）；C1/C2/C7/C8 共用这一笔（C7 是子集）。
- **速率缝**（把 789/718 GB/s 抬到 R）= 8,405,512×(1/789−1/R) + 4,231,168×(1/718−1/R)：R=1,364 ⇒ **7.28 µs/site = 0.590 ms/步**；R=994 ⇒ 0.310。
  **16 块就到 994、我们 32 块只有 789 ⇒ 差的不是占用，是 pass 结构。**
- **联合天花板** = 18.94 − 8,478,748/1,364 = **12.72 µs/site = 1.031 ms/步**（改 1,092 ⇒ 11.18 µs ⇒ **0.905**，保守）
  ⇒ **0.905–1.031 ms/步 = 9.6–10.9 % TPOT**，比第一轮融合天花板（0.62–0.73 ms = 4.1–4.9 %）更大，且不需融合/barrier/换语言。

**关键事实：c=1 不走 T≥2 的那条路。** 实测核名是 `_hc_down_kernel`（向量）81.0 次/步；`_hc_down_dot_kernel` 只在 `t >= 2` 选（`hc_mix.py:1212`）。
第一轮只分析 dot 路径，因此没看见这 11.18–12.72 µs。

## §4 T=16 的每 site 字节账（`_dot_config(16)=(16,128,8,16,128,16)`）

| kernel | 字节 | 构成 |
|---|---:|---|
| combine | 590,212 | res 262,144 + blk 65,536 + inj 128 + out 262,144 + rstd 256 + stamp 4 |
| stats | **1,835,392** | x 262,144（一遍）+ **γ 32,768×16** + **gate 65,536×16** + rstd 256 + inj 128 |
| down | 4,624,384 | x 262,144 + w_down 4,194,304 + γ 32,768 + rstd 512 B/program×8 = 4,096 + part 写 131,072 |
| up | 6,656,000 | x 262,144 + w_up 4,194,304 + γ 32,768 + rstd 4,096 + **part 重读 2,097,152** + out 65,536 |
| **合计** | **13,705,988（13.71 MB）** | 第一稿写 12.23 MB，**少算 1.48 MB（+12.1 %）**；stats 一行差 5.1 倍 |

**绝对下界 9,142,400 B = 9.14 MB**（γ/gate 各读一遍、part/rstd/lr/xn 全留 UB）；9.81 MB = 8 program 各读一遍 γ+gate 的 9,830,528 B。
两侧口径本来不一致：基线按"共享张量只算一遍"、地板按"每 program 一遍"。

**驻留边界（融合的唯一真依赖是 256 B）**：`o`/`xn`/`ab`/`gate`/`acc` 32–64 KiB 留 UB；`rstd[T,4]` fp32 **256 B**（T=8 是 128 B）与 `inj[T,4]` bf16 128 B
**必须过 GM 但可带外**；`part[KS,T,256]` fp32 131,072 B **结构性落 GM**（无跨 block 共享内存）；`out[T,8192]` 262,144 B、`mixed[T,2048]` 65,536 B 必落 GM。

## §5 融合变体（T=16，第一轮；判决 NO-GO，靠实测不靠天花板）

| 变体 | 字节 MB | 发射 | µs/site | ms/步 | 逐位 |
|---|---:|---:|---:|---:|:--:|
| 今天（ours，4 发射） | 13.71 | 4 | **26.97** = 24.73 + 2.235 | **2.182**（=14.6 %） | — |
| 今天（产线，vendor mix） | 9.41 | 4 | 37.5 = 34.1+3.4 | **3.034**（=20.3 %） | — |
| (a) 只并"mix 尾 + combine 头" | 13.71 | 3 | 26.95 / 26.68（假设） | 2.180 / 2.159 | 是，**收益≈0** |
| (b) 真·单核 combine→norm→down→up | **9.5–10.0** | **1** | **35–37**（按实测载体 278 GB/s 反推） | **+0.64…+0.83** | 否 |
| (b′) combine+stats 折进 down 序言 | **12.86** | **2** | **22.96** | **1.859（−0.32）**，带 [−0.20,−0.52] | 否（U） |
| (c) rstd-only（T≥128 才合法） | 11.87 | 3 | 21.51（−5.46 实测） | −0.44（T=16 不合法） | 是（0/15360） |
| (c+) rstd+inj | 11.87 | 3 | 32.5（+9.45 换 −5.46） | **+0.44（c=8 实测）** | 是（0/544） |
| (c0) 删 decode 带死掉的 rstd 写 | 13.71 | 4 | 26.38（−0.59） | **−0.043…−0.047** | 是 |
| **(d) inj 折进 down**（最优已知） | **11.94** | **3** | **21.61** | **1.748（−0.434 = 2.90 %）** | 否（U，需 ΔPPL） |

- **(b) 被判死靠同构实测替身**：TL 单核把 mix 三相位塞 16 block，T=16 **36.29 vs Triton 24.73（+46.7 %）**，时间对 T 是平的（36–39 µs）；
  字节上界确实更好（9.5–10.0 MB），但实测把 2 MB 变成 **+11.6 µs**；`36.29×?`：要打平融合核须 ≤26.97 µs（相对未融合 24.73 **≤+9.1 %**），实测替身需 **1.35× 总时长加速**。
- **(c0) 已落地**：`stats_write_is_dead(T, has_gate)`（`hc_combine.py:212-232`）逐 site 判，不是"T<128 一律不写"；
  decode 里 **79/80** 个写是死的，唯一活 site 是 final mixer（`model.py:467-470` `use_combine=False` ⇒ gate=None，`fused_hits=16` = 1 site × {2,4,8,16} × 4 遍）。
- **(d) 字节**：down 每 program 多读 gate 8,192 B×8 = 65,536 + 部分和写 2,048 + 下一 combine 读 2,048 ⇒ +67,840 B/site；删 stats −1,835,392 ⇒ **净 −1.77 MB/site（−12.9 %）**。
- **天花板**：融合完全免费时 13.71→9.81 MB = 3.90 MB ÷ 508 GB/s ⇒ **7.67 µs/site = 0.62 ms/步 = 4.1 %**；用 9.14 MB ⇒ **4.9 %**（0.727 ms）；
  把 combine 固定开销（2.235−0.48=1.75 µs）也白拿 ⇒ 最宽 **5.8 %**。5 % 门 = **0.748 ms/步**，所以天花板**贴着门**，不是远低于门。
  **速率取产线实测 259 GB/s 时同一减法 = 1.22 ms/步（8.2 %），直接过门** ⇒ "不依赖模型系数"不成立。
- **NO-GO 的两条独立理由**（任一条单独成立）：① (b) 同构实测 **+46.7 %**；② (c+) 端到端实测 **+3.4–7.0 %**。最强未考虑变体 (d) 只有 2.90 % < 5 %。
- **计数核对（若错全文作废，故先验）**：20412/252=81.0、20160/252=80.0、16929/81=209.0=16720/80、decode 1620/20=1600/20、prefill 15309/189=15120/189 ⇒ 两计数除以各自每步数得**同一整数步数 209**。方向：`combine_and_mix` 先 combine 再 mix，`mix` 的 `x` 就是 combine 输出（`hc_fused.py:90-91`）。
- **每步发射数**：今天 80×4+3 = **323**；(a) 243；(b′) 163；(c) 242；(b) 81。图内 gap **0.022 µs/发射** ⇒ 162 次发射只值 3.6 µs/步，**不能**用"发射数×1.1 µs"（1.1 是 host 侧标定）。

## §6 c=1 的九个候选（第二轮；上界 = 把该机制自身代价当零时可删的设备时间）

| # | 机制 | 档 | Δ 字节 → Δ µs | 上界 ms/步 | 风险 | 上界/风险 | 最便宜的判决 |
|---|---|---|---:|---:|---:|---:|---|
| **C1** | T=1 把 `xn`/`inj` 前移进 combine，down 退化为纯权重流；combine grid 1→4 | **W\*** | −3,571,712 → 4.672−0.74 | **0.319** | 2 | 0.160 | A1（`gate=None`）+ 设备 `torch.equal` |
| C2 | C1 之上再把 down 切 K×out 二维（复用 `part` 归约） | U | −475,656 → 0.62 | 0.050（增量） | 3 | 0.017 | CPU 归约树 ULP 探针 |
| ~~C3~~ | ~~32 块/28 核 → 28 均衡 tile~~ **撤回**：用 AIC 的 28 套向量核；AIV 池 56，32 块 = 57 %、无波量化。机制由 C3′ 承接 | — | — | 撤回 | — | — | A3 仍测，方向反转 |
| **C3′** | T=1 split-K（把 `part[KS,T,RANK]` 扩到 T=1，K 切片让每 program 只读自己那段 γ/gate/x，grid 抬到 ≥56） | U | −2,654,256（−21.0 %） | **0.84** | 4 | 0.21 | 已在飞（另一位 owner），§7 单列 |
| C5 | hc 两层权重 fp8（8,388,608→4,194,304 B） | U（**被 rules §0-1 绝对禁令**） | −4,194,304 → 8.14 @515 | 0.659（@764 为 0.444） | 5 | 0.132 | L8 的 CPU 15 min（162 矩阵 e4m3 相对误差） |
| C7 | `inj`（gate 那 2.10 MB）挪侧流、与 attention 重叠 | W | −2,097,152 → 2.74 | 0.222 | 4 | 0.056 | 与 C1 抢同一块字节，被支配 |
| C9 | fold 的 pass2 重算 res/blk（655,360 B）改为复用 pass1 的 UB tile | W | −655,360 → 0.86 | 0.069（**仅 fold 落地后**） | 1 | 0.069 | fold 臂内一次 `torch.equal` |
| C8 | `(1+γ)` 存 bf16（γ 1,048,576→524,288 B） | U | −524,288 → 0.69 | 0.056 | 2 | 0.028 | 2⁻⁹ vs bf16 ulp 2⁻⁸ ⇒ 约一半 xn 翻 1 ulp |
| C4′ | up 的 gemv（2.097 M MAC）从向量引擎挪 cube，**保留** 32 程序布局 | U | 0 → 0.70 | 0.057 | 3 | 0.019 | 先测向量 MAC 速率（3 T-MAC/s 是**假设**） |
| **C0** | **已在码**的 fold（`TILEINFER_QWEN4_HC_COMBINE_FOLD=1`，默认关） | W | −36,892 + 净 225,252 → 2.41−0.30 | 0.171（毛 0.193） | 1 | （0.171） | A2（已在码，只缺一次 A/B） |

**基准逐条点名**：Δ µs 一律 = 被删字节 ÷ **764.5 GB/s**；C1 再减 combine 新增 114,688 B 在 4 程序 grid 上的 **0.74 µs**（114,688÷4÷39.0 GB/s，39.0=1,092/28）。
C1：3.94 µs × 81 = **0.319 ms**；C5：8.14 µs = 4,194,304 ÷ 515.4 GB/s；C0：2.41−0.30 = 2.115 µs。
C1 相对 C0 的**增量** = 3.94−2.115 = 1.82 µs = **0.148 ms/步**。**W\*** = 算术逐字未变、执行核换了 ⇒ 仍需一次设备 `torch.equal`，失败即降 U。

**不许相加**：C1/C2/C7/C8 花同一笔 5.49 µs，只报最大者 + 明确增量；**C1 与 C0 互斥**（fold 让 combine 不发射，C1 要它发射并加宽）；
C9 与 C0 同生共死；字节缝 + 速率缝可相加但以 1.031 封顶；C3′ 0.84 已含字节那半 ⇒ `min(0.84+0.319, 1.031)` **取 0.84**。

**四个被算术当场杀死**（不需卡）：
- **K1 两 site 共享权重读**：两 site 的 `W_d`/`W_up` 是**不相交张量**（`model.py:265/269`）⇒ 共享 **0 B**；唯一可共享的是 combine 一次发射。**死**。
- **K2 近似 gate（sigmoid）**：每 site 只有 8,192 个 σ，按 20 个向量算子/个、28 核×128 lane×1.8 GHz = **0.0021 ms/步** ⇒ 不到噪声底 0.05 的 4 %。**死**。
- **K3 把一次 mix 推/并进下一层 prologue**：`mixed` 的消费者是 attention/MLP（`model.py:315-321`），DAG 不可推迟；可推迟的只有 `inj`（=C7）。**死**。
- **K4 T=1 直接走 cube（不配 split-K）**：`_dot_config(1)` 强制 `KS=8`、`n_m=1` ⇒ down 只 8 program = 28 AIC 的 28.6 %；T=1 dot 无任何读数（只有 T=8 24.3 µs > T=1 向量 19.65）。**无定价基础，不作候选**；要 cube 必须配 split-K ⇒ 即 C3′。

**排序**（上界/风险）：**C1 0.160 > C5 0.132 > C9 0.069 > C7 0.056 > C8 0.028 > C4′ 0.019 > C2 0.017**；C0（0.171）不进候选序——
它是**已在码、从未测过**的一笔，排**动作第一位**。选 C1 的三条理由：① 上界最大且是**删除**；② W 档（一次 `torch.equal`，不需 ΔPPL）；
③ 与 C3′ 同一条字节账但 W 档、不新增发射 ⇒ 先做 C1 等于用最低风险兑现这条账并给 C3′ 定价。
**门槛的诚实交代**：C1 单独**不过立项判据**（0.319 < 0.45），**过落地判据**（W + ≥0.05 + 触发计数）；组合（C1 或 C3′，联合 0.84–1.031）才够立项。
**C5 不是被物理挡住，是被规则挡住**（`development-rules.md:10` 量化绝对禁令）；要动先要 owner 明文修订。
**精度合同（U 档通用，W 档免）**：ΔPPL ≤1 %（rules §12.3.2）+ `xn`/`inj` 的 bf16 ULP 直方图（`torch.equal` 命中率 + `max_ulp`）+ 仓内定答集 diff；
产物 `.work/qwen4/hc_round2/ulp_*.json` + 答案集 diff；签字 = capability owner + 一次端到端交错 A/B（P10）。

## §7 `hc` 链上仍活着的三笔（C0 / C3′ / C1）与已死的载体

**C3′ = T=1 split-K down（KS=64）+ 64 通道 up —— 已实现、默认关、零设备读数**（`TILEINFER_QWEN4_HC_T1_SPLITK`，import 时冻结，未识别值 fail-closed）：

| 发射 | grid | B/次 issued | unique | µs/次 | 结构性 | 平台性 |
|---|---:|---:|---:|---:|---:|---:|
| `_hc_down_kernel` | 32/56 | 8,405,512 | 4,325,896 | **10.65** | 3.34 | **3.76** |
| `_hc_up_kernel` | 32/56 | 4,227,200 | 4,215,296 | **5.89** | 0.01 | 2.43 |
| 合计 | | **12,632,712** | 8,541,192 | **16.54** | 3.34 | **6.18** |

- 本臂：stats 131,096 + down(KS=64) 5,537,792 + reduce 66,048 + up(64cb) 4,243,520 = **9,978,456** ⇒ **Δ = −2,654,256 B = −21.0 %**
  （gate −2,031,616、γ −983,040、x −770,048，**新增** part store +1,048,576、part read +65,536、lr +16,384、rstd +16）；part 按元素精确记 ⇒ −3,637,296 = **−28.8 %**。
- **四个预测（先写，互不覆盖）**：P1 同速率 0.176（元素精确 0.242）；P2 audit 模型 0.745（0.80）；P3 = P2 − 2×发射 = 0.36…0.58；P0 只拿结构性 + 发射 2.4 µs ⇒ **−0.21…+0.02**。
  **点估计 0.25、区间 [−0.21,0.58]**，门槛 0.30 落在区间中部 ⇒ 预测"临界偏不过"。
- **唯一能让 0.59–0.84 塌的事：平台项**。down 的 3.76 µs/次（gap 的 45 %）是发射/prologue/**4 段串行 K**，不是字节；
  本臂删 3.34 里的 2.18–2.98，却**加 2 次发射**（空核 ≈1.0，grid 1/36 KB 的 `hc_combine` 实测 2.41）。4 发已是下限（stats 并进 down ⇒ 64×整行 x = 1 MiB；reduce 并进 up ⇒ 4 MiB）。
- **精度 = 类 U**：CPU 2000 case/臂（`tools/hc_t1_splitk_ulp.py`），3 树模型 `pair`/`tl128`/`exact` + 零对照。`xn` 0/16,384,000；`lr` **79/82/81** of 512,000（max 12 ULP）；
  `inj` 0；`gate` 14,979/18,146/11,156（max 33,682 ULP）；`out` **271/304/132** of 4,096,000（max 54 ULP）。收窄前 fp32 `v0` 82/512,000 max 12 ULP ⇒ **bf16 收窄吃掉 99.98 % 的差**。
  与 registry §2.16 "6 seed 零交叉"不矛盾：那个样本量下 `out` 期望交叉数 ≈0.8。**up 的逐位是构造性的、必须过；down 侧必须过精度门**（|Δ| 不大于被替换路径 + 五项容差 + ΔPPL ≤1 % + 20 题 |Δacc| ≤1 pp，缺一 FAIL）。
- **与 fold 的关系**：两者删同一簇字节（γ 983,040 + gate 2,031,616 + x 净 770,048 = 3,784,704 = 本臂收益的 143 %；共享部分 3,014,656 = 114 %）；fold 住在 `_hc_down_kernel` 的 prologue，本臂**根本不进那个核** ⇒ **互斥**。
  **fold 先落地则本开关字节上等于零**（C1 臂 10,126,208 vs 9,978,456 ⇒ 只再省 147,752 B = 0.010 ms/步）。

**C0 = combine→down 尾声折叠（L1）**：`combine_and_mix` 中间**没有读者** ⇒ combine 只分配输出并返回未写张量，T=1 的 `_hc_down` 序言用
`_hc_blend`（同一函数，同一 import）形成 `bf16(residual + injection*block_output)` 并从 `ob==0` 写回；**bf16 栅栏必须原位保留**。
- **0.193 ms/步 = 80 × 2.41 µs** 是**立项判据口径**（全部设备时间可删的上界），**不是**落地预测；判据故意取物理上界的一半 **0.10 ms/步（1.25 µs/处）**。
- 字节（P10）：删 **36,892 B/site**，但 down 序言新增 **262,144 B/site**（32 program 各重算整行混合），**净 +225,252 B/site 是"多发"** —— 买的是**一次启动**，不是字节。4.19 MB 激活重读一块都没删（归 C3′/C1）。
- CPU 等价性（`tools/combine_down_fold_parity.py`，12000 例 = 6 T × 2000，族 normal/cancel/tie/extreme/signed_zero/zeros）：folded 与 pass2 **n_diff 全 0**；
  无栅栏对照 7,544,960 / 15,080,551 / 30,091,291 / 60,195,097 / 120,270,839 / 180,483,581（T=1/2/4/8/16/24）⇒ 用例确实打在舍入上。
  这张表**证不了**内核内联后 bishengir 是否把 `r + c*b` 收缩成 FMA —— 那是设备 `torch.equal` 的活，也是本实验最不确定处。
- 落地范围：T=1（`stats_is_rstd_only(1,*)==False`，扰动不到 P7 通道）；2≤T<128 结构性排除（stats 要读 x，defer 会交出未写缓冲，计 `fold_rejected_band`）；T≥128 另行预注册。

**已死载体（资产，不再做）**：
- **T=16 整链单核**（旧 TL 单 kernel，620 行 / 3 grid barrier / grid 固定 16）：T=1/8/16 慢 1.47–1.98×，T=1024/3840 慢 2.8–8×，延迟对 T 是平的（36–39 µs）。
- **stats 折进 combine（`inj_hint`）**：核级下界臂 −3.17 µs/call（T=8，22.24→19.07）、**−5.46 µs/call（T=16，24.61→19.15）**、T=1 负控 0.5 %（本无独立 stats 核）；
  但端到端**净回退**：c=8 **+0.442/+0.453 ms（+3.42/+3.53 %）**、c=16 **+1.051/+0.646 ms（+7.03/+4.28 %）**，两轮同向、是 H2-vs-H2 噪声的 4–8 倍。
  根因：combine 每次多读 64 KB gate + 多写 inj/rstd ⇒ **每调用贵 ≈5.5 µs（+0.44/80）**，大于被删的 stats。机制已删除（`TILEINFER_QWEN4_HC_INJ_HINT` 与 `inj_hint` 均不在树里；删除补丁 `/home/userlist/zxs/inj_hint_delete.patch`）。
  **教训（写死）**：折叠加法必须两边都测 —— 下界臂只测了"删 stats"那一半。
- **注**：`stats_fold` 文档 §3 的端到端折算（0.257/0.442 ms、"2–3 %"）**不得再引用**，它与 ledger #23 的同名数字符号相反。

## §8 `hc_mix` 的 TileLang 载体（四相位重写）

- **四相位**：`stats`(grid ceil(T/bts)) / `down`(n_m×nks) / `reduce`(n_m×nrc，仅 T<128) / `up`(ceil(T/(bt·L))×n_cb)；彼此**无任何同步**。T=1 grid = 1/8/4/16，T=3840 = 480/40/–/96。
  T≥128 `nks=1` ⇒ 3 次 launch（与 Triton incumbent 同）。`reduce` 单独 launch 换来省 1.9 MiB partial 重读（T=1 时 16 程序×128 KiB=2 MiB 只为拼 512 B `lr`）。
- **位一致**：split-K 宽度 / K 块序 / L0C fp32 / partial 升序 / 窄化点 / sigmoid 形式逐点照抄；生成 CCE 里**无** `ascend_sync_inter`/`CrossCoreSetFlag`/`ascend_pipe_barrier`。
  **唯一未知** = 2048 宽归约的**树形**（TL `AscendAllReduce<SumOp,128,1,0>` vs Triton `tl.sum`→`linalg.reduce`）⇒ `rstd` 可能 ≤1 fp32 ULP，再以约 2⁻¹⁶ 概率穿 `bf16(xn)`（T=16 期望 0.5/32768 个）。
- **已实测的单载体（默认关）**：T=1 38.88 vs Triton 19.65（+97.8 %）；T=8 **39.64 vs 22.07（+79.6 %）**；T=16 **36.29 vs 24.73（+46.7 %）**；
  T=64 **55.90 vs 61.08（−8.5 %，唯一胜点）**；T=128 +23.0 %；T=1024 +181.7 %；T=3840 **2969.67 vs 369.36（+704 %）**（60 tile × 49.5 µs = 每 tile 一条 ~52 步依赖链）。
  decode 带 pad 成本 2.3–2.7 µs（T=1 36.57 vs 38.88 的差）≈ 小形状损失的 7 %。每 token：T=3840 0.773 µs（TL）vs 0.096（Triton）vs 0.229（vendor）。
- **重编译**：13 形状 TL **2** 次（每 bucket 1 次，~9 s/次冷）vs Triton **14** 次；T≥1536 Triton 的 up 把 `L=ceil(ceil(t/64)/3)` 当 constexpr ⇒ **每个新 prompt 长度多一次编译**（L=14@2688、20@3840，L 跑 8..22），TL 恒 2 次 —— 这是唯一无保留的移植收益。
- **UB 预算**：上限 221,184 B = 248 KiB − 32 KiB（含 `T.SimtVF` 时 `merge_ub_allocations` 扣 `kAscendSimtContextBytes`）；实测 `bm=16` 72,196 B（余 148,988）、`bm=64` **212,484 B（余 8,700 = 3.9 %）** ⇒ 再加缓冲必须先减。超预算**能编译**、**在 launch 失败**（`EE1017`）。
- **四个移植陷阱**：① `T.copy` 的 bf16/fp32 转换只能在 `T.SimtVF` 内；② `@T.prim_func` 里 `for` 是 TIR 循环、名字重绑定会逃出作用域 ⇒ 定长求和必须内联；
  ③ `T.dual_copy` 两区域必须同维数且 dst 恰为 src 一半；④ **GM→L1 填充由 cube 发、cube 不参与 AIV 跨核 barrier** ⇒ 跨相位缓冲必须 `GM→UB→L1`（否则单 tile 形状非确定性 NaN：`T=17` NaN=1408、`T=64` 516/131072 差、`replay_bw=False`）；权重在顶部一次装入的不受影响。
- **第四相位前的四臂 E-HC2 判据**见 §11（预注册）；**G-T1 退休判据**（T=1 向量路径）：实测回收 **≥1.5 % TPOT**（=0.14 ms/步 = 1.75 µs/次）或 实测 U 类（≤1 ULP、差异元素 ≤4/2048）对 ΔPPL 影响为 0，才退休这条 Triton 残留。

**T=1 向量路径的 TL 移植（`hc_mix_tl_vec.py`，576 行，已实现、CPU 已验、未接线，`MIN_T` 保持 2）**：阻塞项是原语——Triton 四个归约全落 `hivm.hir.vreduce<sum>`（树由 bishengir 闭源 pass 挑），
TL 的 `T.reduce_sum` **永远**发 `AscendAllReduce`（`reduce.cc` 只构造这一条，`grep -r vreduce tilelang/` = 0）⇒ **结构上不可能证明逐位**，只能设备实测，而设备没有。
（`bishengir-compile` 本机段错误：9.1.1 `dyn_cast on a non-existent value`、9.3.0 过 `PreMarkStrideAlign` 后 rc=139 ⇒ 连看 Triton 的 CCE 树都做不到，只能 `bishengir-opt` 看 hivm。）
TL 实际树：128 线程，线程 t 拥有列 `{2t,2t+1}+256k`（16 元素），**先偶列 k=0..7 再奇列**，再 `AscendAllReduce<SumOp,128,1,0>`（每 warp 32 lane `asc_reduce_add`，4 warp 偏置补零凑 32 槽）；
`[64,256]` 瓦片 lane t 只有相邻 `2t,2t+1`。UB：down ≈176 KiB / 192 KiB。CPU 6 seed 交叉表（`pair`/`laneasc`/`dot8` vs 负对照 `seq`）：

| 臂 | `out` | `injection` | `lr` | `gate` | `xn` | `v0` | min_margin(out) |
|---|---|---|---|---|---|---|---|
| `pair` | 0/12288 | 0/24 | 0/1536 | 2/49152（1 ULP） | 0/49152 | 0/1536 | 74.98 |
| `laneasc` | 0/12288 | 0/24 | 0/1536 | 0/49152 | 0/49152 | 0/1536 | ∞ |
| `dot8` | 0/12288 | 0/24 | 0/1536 | 2/49152（1 ULP） | 0/49152 | 0/1536 | 74.98 |
| `seq`（负对照） | **178**/12288（≤122 ULP） | 0/24 | **65**/1536（≤19 ULP） | **7774**/49152 | 14/49152 | 67/1536 | 0.00 |

正确说法是"在这 6 个 seed 上**没观测到传播到输出**"，**不是**"不可能传播"；`min_margin(out)=74.98` 可引用（要翻 bf16，树间差得再放大 75 倍）。
**CPU 上不能定的**：`expf` 两侧 libm 不同 ⇒ 绝对比特无意义，只有同 CPU 下两棵树之差有意义；若 `T.exp` 与 `math.exp` 落不同实现，`lr`/`out` 会有 ~1 ULP 系统差（`--mode check` 的 `down.lr` 一行会立刻暴露）。
**G1–G6（写死，跑后不改）**：G1 `out` 且 `injection` 在 `has_gate=True,narrow=True`×3 seed `torch.equal`；G2 `xn`/`lr`/`inj` ULP 直方图**不作门槛**；
G3 `tl_vec/triton_vec ≤ 0.92` **且** 每次省 ≥1.75 µs（两个都要，只有比值会在低基数上骗人）；G4 任一相位 >**1.25×** incumbent **整次调用**即中止；G5 若 `tl_dot` 在 T=1 本来就逐位 ⇒ `MIN_T=1`、删本移植，**优先于 G1–G4**；G6 只许 G1 全过 + G4 不中止 + G3 过线才翻 `MIN_T`（速度不能盖过逐位）。
编译实测（CPU 冷）：`down`(gate,narrow) 3.7 s/247 行、`down`(无 gate) 4.1 s/177 行、`down`(narrow=0) 6.5 s/247 行、`up` 4.3 s/285 行；`forbidden=[]`（无跨核同步/barrier），`AscendAllReduce` 命中 down=3（ssq+点积+门控）/无门控=2/up=4。

## §9 `hc_combine` 的 flat-grid TL 载体（decode 带唯一赢家，但未接线）

`hc_combine_tl_grid.py`，`TILEINFER_QWEN4_HC_COMBINE_TL_GRID=1`，**默认关、未接进 `hc_combine.launch`**。三个动作（flat grid / 批式 gather 一次 wait / 单向量区）从 `moe_finalize` 搬来。

| T | plain Triton | plain grid | grid/Triton | stats/Triton | stats+inj/Triton |
|---|---:|---:|---:|---:|---:|
| 1 | 1.110 | 0.847 | **0.76x** | 2.09x | 2.04x |
| 2 | 1.347 | 0.838 | **0.62x** | 1.62x | **1.11x** |
| 4 | 1.467 | 0.935 | **0.64x** | 1.63x | **1.12x** |
| 8 | 1.630 | 1.005 | **0.62x** | 1.47x | **1.12x** |
| 16 | 1.641 | 1.235 | **0.75x** | 1.58x | **1.15x** |
| 640 | 5.773 | 15.577 | 2.70x | 3.54x | — |
| 1165 | 10.605 | 29.497 | 2.78x | 4.00x | — |
| 6529 | 190.361 | 251.900 | 1.32x | 1.97x | — |
| 7681 | 234.090 | 296.692 | 1.27x | 1.95x | — |

- **decode 带 plain 0.62–0.76x**（最快臂，含对 vendor 0.68–0.88x），+5 % 门有余；**prefill 1.27–2.78x**，stats 1.47–4.00x（旧载体 3.2–6.0x ⇒ 减了 1.5–2.9x）。
- **残余不是字节、不是 barrier，是逐元素 blend**：`T.SimdVF` 在 0.1.16 里**拒绝一切 dtype cast**（`AscendSimdVFLowerParallel: unsupported expr: T.Cast(...)`，form 2/3/6 能编、4/5/0 报错），
  而契约要求 `bf16→fp32` 累加 + 一次 `fp32→bf16` 舍入 ⇒ 只能走 `T.SimtVF`，**~1.8 ns/元素**（56 核），Triton SIMD 把它吸收进 DMA。
  实测 blend 在 640 是 **8.7 µs / 16.1 µs = 54 %**，约为 Triton 5.77 µs 全核的 5.5×；字节路径修好后与 Triton 差 3–8 %（`br8_l0_s0` 7.01 vs 6.45–6.81）。
- **L2 store 策略**（意外发现，价值最大）：TL 的 UB→GM 默认 `NOTALLOC_CLEAN`(4)，Triton 在 L2 分配。纯 16 KiB 拷入拷出：T=640 **9.23 vs 4.75 µs**（mode 0）、T=1165 **16.39 vs 7.01** ⇒ **1.9–2.3×**，输出逐字节不变，load 策略无关（0/2/8 差 2–3 %）。
  `asc_store_l2_cache_mode` **没有 mode 3**（只有 0,1,2,4）；早期探针要 3 结果测到默认值，才注意到这件事。载体因此在每个 copy 上传 `l2_cache_ctrl=0`。
- **tiling 规则**（实测）：`T≤16` 延迟受限（一波 16–32 program，取**最窄**够用的 chunk：T=1 `WB=128` 0.77x vs 整行 1.26x）；`T≥128` 吞吐受限（整行、每行一次连续 DMA、rows 偶数时 2 行/program）。
  `BR` 必须整除 rows（无尾掩码）；6529/7681 是素数 ⇒ `BR=1`；1165 `BR=5` 比 `BR=1` 差 1.3 %，不值得不规则规则。`supported()` 拒绝破坏整除或超 192 KiB 预算的 tile（278,560 B 动态 UB 会在 launch 失败）。
- **指令级**：plain = `[copy,wait,VF]` 一次 + 一 wait，**零 barrier**、零 `asc_syncthreads`；`BR>1` 把多行 DMA 批进同一次 wait；stats 需 3 VF（blend+squares, reduce, rsqrt）+1 allreduce；stats+inj 沿用旧载体 4 次 stream 循环（10 notify/10 wait/9 VF/2 allreduce）。
- **parity**：`out` **每个形状每个变体都与 Triton 逐位相等**；`inj` 逐位；`rstd` 在 T≤2 逐位、其余差 **2.4–14.4 %** 条目（**max 2 ULP**），且**与旧载体 rstd 逐位相同** ⇒ 不比被替换者差（原因是归约树，不是算术）。
  **口径修正**：早先写"2.4–14.4 %、max 2 ULP 全对上"是错的——该表 T=8 是 5/32 = **15.6 %**。
- **三条被检查过的规则**：① 向量区内不读 GM 标量（已满足，injection/gamma/gate 先 `T.copy` 进 UB、rstd 读 `rst2`）；② `threads = max(128,width/4)` **在本核中性**（640 / BR=1：2048 线程 17.211 vs 128 线程 17.289 µs，+0.5 %；BR=2 15.558 vs 15.579；T=16 1.637 vs 1.639）⇒ 这是**发射受限**核的规则，本核是 UB/吞吐受限；③ 无守卫 DMA（行号对 `block_idx` 仿射，生成核里**零** `if (src < rows)`）。

## §10 机器可核对数（12 条，claim_check 的 `source:` 一律指本文件）

> 依据：81 × 19.65 µs = 1.59 ms，分母 c=1 TPOT 9.42 ms【实测】⇒ 16.9 %；19.65 见 registry:1296。

```claim
id: hc_mix.t1_cost
expr: 81 * 19.65 us
equals: 1.59 ms +/- 0.02
percent_of: {numerator: 81 * 19.65 us, denominator: 9.42 ms} == 16.9% +/- 0.2
direction: lower_is_better
source: docs/topics/hc_chain.md:245
artifact: .work/qwen4/exec_decomp/1211_134655/summary.json#1/period_ms
note: TPOT 分母 c=1 实测 9.420 ms（summary.json#1）；19.65 µs 见 registry:541。code 指纹已删（该 sha 因 fold 并发改动漂移，算术不依赖代码内容）
```

> 依据：81 = 2×40+1（`hc_mix` 内核调用/步），83 = 集合通信次数/步；81/83 = 97.6 %，两者不可互换（ledger #8）。

```claim
id: hc_mix.calls_per_step
expr: 2 * 40 + 1
equals: 81 count +/- 0
percent_of: {numerator: 81 count, denominator: 83 count} == 97.6% +/- 0.1
direction: neutral
source: docs/topics/hc_chain.md:258
note: 81 = hc_mix 内核调用/步；83 = 集合通信次数/步；两者不可互换（ledger #8）
```

> 依据：估算 15.4 µs ÷ 实测 19.65 µs = 0.7837 ≈ 0.78（原表 0.84 是比值侧算错）。

```claim
id: hc_mix.t1_estimate_ratio
expr: 15.4 us / 19.65 us
equals: 0.78 x +/- 0.01
direction: lower_is_better
reading: faster
source: docs/topics/hc_chain.md:270
note: 15.4/19.65 = 0.7837；§5.2 的债务 81 × (19.65−15.4) = 0.344 ms/步 ≈ 3.7 % TPOT 不依赖比值，仍成立
```

> 依据（T=1 每 site 12,673,572 B）：x 两遍 1,048,576 + γ 1,048,576 + gate 2,097,152 = 4,194,304 B = 33.1 %；权重 8,388,608 = 66.2 %。

```claim
id: hc2.t1_site_bytes
expr: 12673572 count
equals: 12673572 count +/- 0
percent_of: {numerator: 4194304 count, denominator: 12673572 count} == 33.1% +/- 0.1
direction: lower_is_better
source: docs/topics/hc_chain.md:282
artifact: .work/qwen4/hc_round2/t1_ledger.json#site_bytes
note: 逐 program 复算；4,194,304 = x 两遍 1,048,576 + γ 1,048,576 + gate 2,097,152；权重 8,388,608 = 66.2%
```

> 依据（缝）：18.94 = down 10.64 + up 5.89 + combine 2.41；7.76 = 8,478,748 B / 1,092 GB/s；18.94 − 7.76 = 11.18 µs ⇒ 11.18 × 81 / 9.42 ms = 9.6 %；名义峰值 1,364 ⇒ 6.22 ⇒ 缝 12.72 µs（1.031 ms/步）。

```claim
id: hc2.t1_gap
expr: 18.94 us - 7.76 us
equals: 11.18 us +/- 0.02
percent_of: {numerator: 11.18 us * 81, denominator: 9.42 ms} == 9.6% +/- 0.1
direction: lower_is_better
source: docs/topics/hc_chain.md:295
artifact: .work/qwen4/hc_round2/t1_ledger.json#gap_site_us
artifact: .work/qwen4/exec_decomp/1211_134655/summary.json#1/period_ms
note: 18.94 = down 10.64 + up 5.89 + combine 2.41【实测】；7.76 = 8,478,748 B / 1,092 GB/s【推导，保守】；9.42 ms 是 c=1 TPOT
```

> 依据（C1 字节）：down 8,405,512 → 4,719,112（−3,686,400）、combine 36,892 → 151,580（+114,688）⇒ 净 −3,571,712 B = 28.2 % of 12,673,572。

```claim
id: hc2.c1_bytes
expr: 3571712 count
equals: 3571712 count +/- 0
percent_of: {numerator: 3571712 count, denominator: 12673572 count} == 28.2% +/- 0.1
direction: lower_is_better
source: docs/topics/hc_chain.md:309
artifact: .work/qwen4/hc_round2/t1_ledger.json#c1_delta_bytes
note: down 8,405,512 -> 4,719,112（−3,686,400），combine 36,892 -> 151,580（+114,688）
```

> 依据（C1 上界）：3,571,712 ÷ 764.5 GB/s = 4.672 µs，减 combine 新增 0.74 µs = 3.94 µs；3.94 × 81 = 0.319 ms = 3.4 % of 9.42 ms；764.5 = 12,636,680 B / 16.53 µs。

```claim
id: hc2.c1_bound
expr: 3.94 us * 81
equals: 0.319 ms +/- 0.002
percent_of: {numerator: 3.94 us * 81, denominator: 9.42 ms} == 3.4% +/- 0.05
direction: lower_is_better
source: docs/topics/hc_chain.md:322
artifact: .work/qwen4/hc_round2/t1_ledger.json#c1_ms
note: 3.94 = 3,571,712 B / 764.5 GB/s = 4.672，再减 combine 新增 0.74 µs
```

> 依据（C3′）：(12,632,712 − 9,978,456) B × 81 ÷ 1.22 TB/s = 0.176 ms/步。

```claim
id: hc_t1_splitk.issued_saving
expr: (12632712 - 9978456) * 81 / 1220e9 * 1000 ms
equals: 0.176 ms +/- 0.005
direction: lower_is_better
source: docs/topics/hc_chain.md:335
artifact: .work/qwen4/hc_t1_splitk/ledger_t1.json#delta/A1_minus_A0_ms_step
```

> 依据（C3′ vs fold 的净额）：(10,126,208 − 9,978,456) B × 81 ÷ 1.22 TB/s = 0.010 ms/步。

```claim
id: hc_t1_splitk.net_of_fold
expr: (10126208 - 9978456) / 1220e9 * 81 * 1000 ms
equals: 0.010 ms +/- 0.001
direction: lower_is_better
source: docs/topics/hc_chain.md:346
artifact: .work/qwen4/hc_t1_splitk/ledger_t1.json#fold_overlap/a1_below_a3_ms_step
```

> 依据（C3′ 精度）：`lr` 在 `pair` 树模型下 79 个 bf16 交叉 / 512,000 个 = 0.0154 %。

```claim
id: hc_t1_splitk.ulp_lr_cross_rate
expr: 79 / 512000 * 100 %
equals: 0.0154% +/- 0.0005
direction: lower_is_better
source: docs/topics/hc_chain.md:357
artifact: .work/qwen4/hc_t1_splitk/ulp.json#totals/pair/lr/n_diff
```

> 依据（`hc_combine` flat grid）：T=1..16 的 grid/Triton 比值为 0.7631/0.6221/0.6374/0.6166/0.7526（T=8 最低），区间 0.62..0.76；0.6166/0.7526 = 81.9 %。

```claim
id: hc_combine.decode_range
expr: 0.7526 x
equals: 0.62..0.76 x +/- 0.004
percent_of: {numerator: 0.6166 x, denominator: 0.7526 x} == 81.9% +/- 0.1
direction: lower_is_better
reading: faster
le: 1.00 x
artifact: .work/port_tl/hc_combine_grid.json#shapes/16/flags/plain/perf/grid/over_triton
code: tileinfer/providers/capability/hc_combine_tl_grid.py@27f2500e
source: docs/topics/hc_chain.md:368
note: ratio_tl_over_triton <1 = TL 更快；T=1..16 实测 0.7631/0.6221/0.6374/0.6166/0.7526（T=8 最低 0.6166）
```

> 依据（T=16 down 重读）：(8,405,512 − 4,325,896) B × 81 ÷ 1.22 TB/s = 0.271 ms/步。

```claim
id: audit.hc_down_reread_per_step
expr: (8405512 - 4325896) * 81 / 1220e9 * 1000 ms
equals: 0.271 ms +/- 0.002
direction: lower_is_better
source: docs/topics/hc_chain.md:384
artifact: .work/qwen4/fixed_cost_audit/ledger.json#ledgers/hc_down_t1/issued
```

---

## 附录 P7：`docs/design/hc_mix_tilelang_port.md` 原文存档（逐字，未改写）

> **来源**：`docs/design/hc_mix_tilelang_port.md`，2026-12-11 文档收缩时从工作树删除。该文件当时**未被 git 跟踪**
> （`git log --all -- docs/design/hc_mix_tilelang_port.md` 无记录，`docs/archive-index.md` 的墓碑表里也没有它——那 153 行只收
> `git rm` 的 tracked 文件），所以它**没有墓碑 sha**。
> 恢复自删除前的工作树快照 `/tmp/flip_baseline_20261211/docs/design/hc_mix_tilelang_port.md`，
> 全文 **sha256 = `fd0909ed1b4f9018b4988036bbe3477ace6110d127dc9398ca5f84434724b34d`**（453 行 / 30085 字节）。
> git 对象库里唯一的同源副本是 P7 产物 `data/prompts/p7_natural_20261211.jsonl`
> （commit `96c22f9`，blob `527a284c712a025674ee48a077f3b79afa293456`）：本附录重建出的 7 条 prompt 的 `text` 与
> 旧产物**逐字节一致**（`text_sha256` 全部相同），可据此复核“粘进来的是不是原文”。
>
> **说明**：为不改变 P7 固定语料（精度验收的输入），下面用 4 个反引号的围栏**逐字**存档；
> 原文自身含 3 反引号代码块，所以围栏必须更长。**正文一个字符都没有改**，也没有做 `> ` 前缀
> —— 前缀会进入 prompt 文本并改变 token 数，使已有精度实验的语料无法复现。
> 用途：`tools/build_p7_prompts.py` 的语料重建，以及本文件正文的引用核对。

````text
# hc_mix: Triton -> TileLang port (runtime-T kernel, env-gated, measured)

Status: **ported, measured, and slower than the shipped Triton path -- default OFF**
(`TILEINFER_QWEN4_HC_TL=1` turns it on). Verdict and the three headline numbers are the table
directly below; the keep-porting decision is the reader's, not this note's.
Code: `tileinfer/providers/capability/hc_mix_tl.py` (kernel + host wrapper),
dispatch: `tileinfer/providers/capability/hc_mix.py` (`_ENV_HC_TL` / `_hc_mix_tl_dispatch`),
harness: `benchmarks/probes/hc_mix_tl_port.py`,
raw JSON: `artifacts/hc_mix_tl_port/port.json`.

## Verdict (three numbers)

| | result | pre-registered bar |
|---|---|---|
| **parity** | bit-exact at `T = 1, 3, 4, 8`; 1 element off at `T=2`, 3 at `T=16`; above `T=16` 99.2-99.8 % of elements are bit-identical and the worst absolute delta is 0.0625 (1 bf16 ULP at `|x|` in [16,32)) | bitwise if possible, else report the distribution (no parity claim) |
| **replay, T=8** | TileLang **39.64 us** vs Triton **22.07 us** (**+79.6 %**) vs vendor 28.86 us | within 5 % of Triton |
| **replay, T=16** | TileLang **36.29 us** vs Triton **24.73 us** (**+46.7 %**) vs vendor 29.76 us | within 5 % of Triton |
| **recompiles** | TileLang **2** for all 13 shapes (one per token-block bucket); Triton **14** | -- |

**The port fails the pre-registered bar on both gate shapes and does not beat the 19-20 us
vendor operator anywhere.** It is faster than the shipped Triton path at exactly one measured
point (`T=64`: 55.90 vs 61.08 us, -8.5 %) and 1.5-8x slower at every other, so on this
evidence it should **not** be turned on by default. §6 says what would have to change.
The correctness side is fine: three outputs reproduced, poison-clean at all 13 shapes, graph
capture bitwise at all 13.

Predecessor: `docs/design/hc_mix_tilelang.md` (the T<=96 prototype this port generalises --
same barrier protocol, same phase split, same poison test). That note's caveat still applies:
changing the arithmetic carrier is a **Gate U** result.

Every number below names the file or command that produced it. The one-line provenance for all
of them:

```bash
source scripts/env-ascend102.sh && source run_env_cannimage.sh
.work/qwen4/venv/bin/python tools/device_lane.py --cards 2 --wait-min 180 -- \
  timeout 3000 .work/qwen4/venv/bin/python benchmarks/probes/hc_mix_tl_port.py \
  --mode all --ts 1,2,3,4,8,16,17,64,128,640,1024,2688,3840 \
  --replay-ts 1,8,16,64,128,1024,3840 --json artifacts/hc_mix_tl_port/port.json
```

`run_env_cannimage.sh` is sourced *after* `env-ascend102.sh` because the vendor
`aclnnTextGatedResidual` arm only exists in the P253 CANN tree (`.work/qwen4/cann_image`);
`env-ascend102.sh` alone has no `cann_ops_transformer.ops.mhc.text_gated_residual` (confirmed:
`python -c "import cann_ops_transformer.ops.mhc.text_gated_residual"` ->
`ModuleNotFoundError` under `env-ascend102.sh`, `OK` after `run_env_cannimage.sh`). The
TileLang side is unaffected: both trees compile the same kernel (cache
`$TILELANG_CACHE_DIR=/home/userlist/zxs/tl_cache_213`).

---

## 1. Inventory: what the 8 `@triton.jit` objects are, and which are reachable

`grep -c '@triton.jit' tileinfer/providers/capability/hc_mix.py` = 8, but **two of them are
inlined device functions, not kernels**:

| # | object | kind | reachable from `hc_mix()`? |
|---|---|---|---|
| 1 | `_bf16_rne` | device function (no launch) | yes, inlined into 3,5,6,7,8 |
| 2 | `_injection_from_gate_dot` | device function (no launch) | yes, inlined into 3,6,7 |
| 3 | `_hc_down_kernel` | kernel (vector path) | **only at `T == 1`** (`hc_mix`: `if t >= 2: ... else vector`) |
| 4 | `_hc_up_kernel` | kernel (vector path) | **only at `T == 1`** |
| 5 | `_hc_stats_kernel` | kernel | `T >= 2`, unless the bridge's `rstd`/`inj` hint lets `_launch_dot` skip it (that channel is itself opt-in: `TILEINFER_QWEN4_HC_COMBINE_TL` / `..._INJ_HINT`) |
| 6 | `_hc_down_dot_kernel` | kernel | `T >= 2`, always |
| 7 | `_hc_up_dot_kernel` | kernel | `2 <= T < 1536` always; `T >= 1536` **only via env** (`TILEINFER_DISABLE_QWEN4_HC_UP_RESIDENT=1` or `TILEINFER_QWEN4_HC_UP_RESIDENT=0`) |
| 8 | `_hc_up_dot_resident_kernel` | kernel | `T >= 1536` when the resident arm is on (**default on**) |

So: **4 kernels on the default path** (3/4 at `T==1`, 5/6/8 at `T>=2`, 7 for `2<=T<1536`),
**1 more only through an env escape** (7 at `T>=1536`), and **2 objects that are not kernels**.

Arms that no environment variable can reach (verified by reading `_dot_config`, `_launch_dot`,
`_down_tiers`, and `_up_resident_config`):

| dead arm | why |
|---|---|
| `_hc_down_kernel` / `_hc_up_kernel` at `T >= 2` | `hc_mix` gates them on `t >= 2` |
| `_hc_down_dot_kernel` `KS > 1` at `T >= 128` | `_dot_config` returns `KS=1` for every `t >= 128` |
| `_hc_down_dot_kernel` `HAS_GATE` at `T < 128` | `down_gate = has_gate and ks == 1`, and `ks == 8` there -- injection comes from `_hc_stats_kernel` instead |
| `_hc_up_dot_kernel` `KS > 1` at `T >= 1536` | `KS=1` there |
| `_hc_up_dot_resident_kernel` at `T < 1536` | `_UP_RESIDENT_MIN_T` band guard |
| `pick_blocks` / `num_programs` / `TILEINFER_HC_PROGRAMS` at `T >= 2` | vector-path-only arguments |

Environment-gated schedule variants (not dead, but not the default): `TILEINFER_DISABLE_QWEN4_HC_DOWN_TILING`
(`BM=32` instead of `96` above 2688), `TILEINFER_QWEN4_DOWN_TIERED=0` (one down launch above
2688 instead of two), `TILEINFER_DISABLE_QWEN4_HC_UP_RESIDENT` (kernel 8 -> kernel 7),
`TILEINFER_HC_PROGRAMS` (`T==1` grid).

### 1.1 What the port does with them

The TileLang module is **one kernel that subsumes kernels 3-8**, not six transliterations.
That is a deliberate choice with a measured reason: the two-launch structure exists *only*
because triton-ascend has no grid barrier and no atomics (module docstring of `hc_mix.py`,
lines 23-28). TileLang-ascend has one (`T.ascend_sync_inter_arrive/wait`, 0.15-0.25 us,
`docs/notes/tilelang_barrier_price.md` §0), so a 1:1 port would import a limitation the target
language does not have and would keep the `lr`/`part` GM round trip between the two launches.

| Triton kernel | TileLang equivalent | note |
|---|---|---|
| 3/4 `_hc_down_kernel` / `_hc_up_kernel` | the fused kernel at `bm=16`, `T=1` (padded to 16 rows) | different carrier for the same arithmetic: the vector path's per-token loop becomes the `M` dimension of the same GEMMs |
| 5 `_hc_stats_kernel` | P0 (+ the `rstd` rebroadcast in P2) | `rstd` is published by the kernel, and returned on request (`rstd_out=`) |
| 6 `_hc_down_dot_kernel` | P1 (+ P2's split-K reduce) | split-K stays 16-way, but inside one kernel |
| 7 `_hc_up_dot_kernel` | P3 | |
| 8 `_hc_up_dot_resident_kernel` | P3 (one tile at a time) | the resident weight hoist is *not* ported; see §6 |
| 1 `_bf16_rne` | `T.Cast("bfloat16", ...)` + back | the codegen emits `__float2bfloat16_rn` / `__bfloat162float`, i.e. a real RNE round that arithmetic cannot fold away -- which is exactly why `_bf16_rne` exists |
| 2 `_injection_from_gate_dot` | `2/(1+exp(-bf16(g/HC)))` in P2 | same operand (bf16 `x_norm`), same `/HC`, same pre-sigmoid bf16 round |

---

## 2. Kernel design (what is new relative to the prototype)

The prototype in `docs/design/hc_mix_tilelang.md` handles `T <= 96` because one launch was one
token block. This port makes **`T` a runtime dimension**:

```
for tb in range(nblk):  P0(tb)          nblk = Tn // bm   (Tn = a runtime kernel argument)
barrier 0
for tb in range(nblk):  P1(tb)
barrier 1
for tb in range(nblk):  P2(tb)
barrier 2
for tb in range(nblk):  P3(tb)
```

* `Tn` is a symbolic tensor dimension (`T.symbolic("Tn")`); the generated kernel signature is
  `main_kernel(..., int32_t Tn)` and the tile loop is `for (int32_t tb = 0; tb < (Tn >> 6); ++tb)`
  (verified in the emitted CCE: the loop bound is an argument, not a literal).
* The loop is **per phase**, not around the whole kernel: a tile-major loop would re-stream the
  8 MiB of weights once per token tile.
* `nblk` is uniform across blocks (it is a function of the shape), so the barriers inside the
  loops are legal; the **barrier count is 3 for any T** (the prototype's 3 barriers, not
  `3 x nblk`).
* No `if bx < N` anywhere (the prototype's hard-won rule, `docs/design/hc_mix_tilelang.md` §1.2):
  every phase is cut into exactly `grid = 16` equal shares.
* Phase-major also means the phases are statically identical for every tile, so the flag
  protocol does not depend on `nblk`.

Token-block buckets (`cfg_for`): `bm = 16` for `T <= 16`, else `bm = 64`; `bk = 128` / `64`
(`bk=128` at `bm=64` dies with an aicore timeout, not a compile error -- prototype §2). The
bucket table is the *only* place where `T` reaches the compiler, so the compiled kernel is a
function of `(bm, bk, narrow, has_gate, eps)` alone.

Host contract (`hc_mix_tl.hc_mix_tl`):

* accepts `x` with `T <= nblk*bm` rows and zero-pads to `nblk*bm` (pad rows are discarded);
* returns `mixed [T, H] bf16` (a view of a `nblk*bm`-row buffer when padding was needed),
  `injection [T, HC] bf16`, and -- on request via `rstd_out` -- `rstd [T, HC] fp32`;
* `out=` / `injection=` buffers are written into when supplied, like the Triton path;
* `narrow` defaults to **True** (the production口径, `bridge/qwen4_hc.py::narrow_for`);
* `poison=True` fills every cross-phase temporary with NaN first (the visibility test).

---

## 3. Parity

What is compared, at every `T` in `1,2,3,4,8,16,17,64,128,640,1024,2688,3840`
(`benchmarks/probes/hc_mix_tl_port.py --mode check`):

* `mixed` and `injection` -- TileLang vs the shipped Triton path, same inputs, same process:
  elementwise max abs delta, count of differing elements, `torch.equal`, and a bf16 ULP
  histogram (computed by reinterpreting the sign-magnitude bf16 bit patterns as ordered ints,
  so +-0 and NaN are not special-cased);
* `rstd` -- TileLang (`rstd_out=`) vs **Triton's own `_hc_stats_kernel`** (not a torch
  recomputation) and vs an fp64 definition;
* the NaN poison run: every cross-phase temporary is filled with NaN before the launch, so any
  read that is not ordered behind its producer shows up as NaN in the output (`poison=0` in the
  table below means 0 NaN elements **and** a bit-identical result to the clean run);
* the capture-replay run: 100 `NPUGraph` replays compared against the eager result, which is
  the only cheap evidence that the flag protocol is deterministic (a race usually shows up
  here before it shows up in the poison run: `replay_bw` at `T=64` was `False` for the buggy
  build in §5.1 with only 516 of 131,072 elements differing).

The comparison is deliberately *not* "bitwise or bust". The two paths sum the same products in
different places -- Triton above `T=128` accumulates the whole 8192-deep K reduction in one
L0C accumulator (`KS=1`), while this kernel always splits K 16 ways and reduces the 16
partials in fp32 -- so ULP-level disagreement is expected, and the honest question is how much
and where. `bit-exact` is reported only when `torch.equal` says so.

| T | bm | mix max abs d | differing / n | `torch.equal` | ULP mean/max/exact | inj differing | rstd max rel vs Triton | rstd `equal` | poison NaN | replay bitwise |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 0 | 0 / 2,048 | **True** | 0.00 / 0 / 100 % | 0 | (vector path, no stats kernel) | -- | 0 | True |
| 2 | 16 | 3.05e-5 | 1 / 4,096 | False | 0.00 / 1 / 99.976 % | 0 | 1.20e-7 | False | 0 | True |
| 3 | 16 | 0 | 0 / 6,144 | **True** | 0.00 / 0 / 100 % | 1 | **0** | **True** | 0 | True |
| 4 | 16 | 0 | 0 / 8,192 | **True** | 0.00 / 0 / 100 % | 0 | 1.20e-7 | False | 0 | True |
| 8 | 16 | 0 | 0 / 16,384 | **True** | 0.00 / 0 / 100 % | 4 | 1.23e-7 | False | 0 | True |
| 16 | 16 | 9.77e-4 | 3 / 32,768 | False | 0.00 / 1 / 99.991 % | 8 | 1.20e-7 | False | 0 | True |
| 17 | 64 | 3.91e-3 | 140 / 34,816 | False | 0.01 / 46 / 99.598 % | 12 | 1.21e-7 | False | 0 | True |
| 64 | 64 | 1.56e-2 | 262 / 131,072 | False | 0.01 / 202 / 99.800 % | 46 | 1.24e-7 | False | 0 | True |
| 128 | 64 | 3.91e-3 | 1,207 / 262,144 | False | 0.01 / 393 / 99.540 % | 105 | 1.23e-7 | False | 0 | True |
| 640 | 64 | 2.34e-2 | 10,103 / 1,310,720 | False | 0.44 / 38,479 / 99.229 % | 510 | 1.25e-7 | False | 0 | True |
| 1024 | 64 | 6.25e-2 | 14,247 / 2,097,152 | False | 0.24 / 36,816 / 99.321 % | 786 | 1.27e-7 | False | 0 | True |
| 2688 | 64 | 3.13e-2 | 21,317 / 5,505,024 | False | 0.10 / 42,563 / 99.613 % | 2,085 | 1.26e-7 | False | 0 | True |
| 3840 | 64 | 3.13e-2 | 34,319 / 7,864,320 | False | 0.14 / 37,579 / 99.564 % | 2,970 | 1.26e-7 | False | 0 | True |

### 3.1 Reading it

* **Bit-exact at four of the six small shapes** (`T = 1, 3, 4, 8`, both outputs at `T = 1`).
  `T=2` and `T=16` are off by 1 ULP on 1 and 3 of 4,096 / 32,768 elements -- a rounding tie
  decided by a different split-K order, not a different formula.
* Above `T=16` the two implementations no longer agree bit-for-bit: **0.2-0.8 % of elements
  differ, and the largest absolute delta is 0.0625**, which is one bf16 ULP for a value in
  `[16, 32)`; the mean absolute delta is 3-5e-6. Triton switches to `KS=1` at `T>=128` (one
  8,192-deep fp32 accumulation), this kernel always reduces K through 16 fp32 partials, so the
  pre-rounding values differ in the last fp32 bits and the bf16 round lands on the other side
  of a tie for a fraction of a percent of elements. **This is not claimed as parity.**
* The `ULP max` column (up to 42,563) must be read next to `max abs`: those elements are
  outputs that cancel to near zero, where a few 1e-6 absolute error is thousands of ULPs.
  The value-weighted view is `n_diff/n` (0.2-0.8 %) and `mean_abs` (3-5e-6); the 99.9th
  percentile of the *relative* delta is 7.4e-3..1.5e-2, which is that same near-zero tail.
* `rstd` (the third output) is **not** bitwise: 1.2-1.3e-7 relative (about one fp32 ULP) from
  Triton's `_hc_stats_kernel`. Both are equally close to the fp64 definition (TileLang
  1.2-3.0e-7, Triton 1.2-2.4e-7), so this is the reduction tree (4 quarter sums of 512 vs one
  2,048-wide `tl.sum`), not a loss of accuracy. At `T=3` the two happen to agree exactly.
* `injection` differs on 0-0.4 % of its 4 columns per token -- same story, one bf16 ULP, larger
  relative weight because it is a 4-wide sigmoid of a small dot product.
* **The poison test passes at every shape** (0 NaN, bit-identical to the clean run) and
  **every capture-replay is bitwise**. Those two are the visibility proof for the barrier
  protocol; they are what caught the one real bug in this port (§5.1).

---

## 4. Replay timing

Method (the only one that is allowed to be compared across arms): one process, one device,
all three arms graph-captured with `torch_npu.npu.graphs.NPUGraph`, then
`rounds = 11` alternating A/B rounds of `iters = 100` replays each, and the **median of the 11
rounds**. Round `r` runs the arms in the opposite order for odd `r`, so a slow drift in the
shared machine lands on all three arms. Nothing here is a single-launch number: an isolated
launch on this part pays a 6.5-7 us launch floor (`docs/notes/tilelang_barrier_price.md`), and
the bridge captures this operator into a graph, so the graph is the honest unit.

The vendor arm is `torch.ops.cann_ops_transformer.text_gated_residual` called exactly as
`tileinfer/bridge/qwen4_hc.py::_vendor_mix_op` calls it -- the same call the 19-20 us bar was
taken from. On this shared machine it measures 24-30 us at the small shapes; both statements
are true of the same code path, so the bar is quoted at its original 19-20 us and the vendor
column below is what *this* run saw. Judge TileLang against the bar, and against the other two
arms in the same column.

| T | vendor us | Triton us | TileLang us | TL vs Triton | TL vs vendor | TileLang's 11 rounds (us) |
|---|---|---|---|---|---|---|
| 1 | 24.30 | **19.65** | 38.88 | +97.8 % | +60.0 % | 39.1 38.8 38.9 38.8 38.8 38.9 38.9 39.0 39.1 38.8 38.9 |
| 8 | 28.86 | **22.07** | 39.64 | **+79.6 %** | +37.3 % | 39.6 39.6 41.4 40.6 39.9 39.7 39.6 39.6 39.7 39.6 39.6 |
| 16 | 29.76 | **24.73** | 36.29 | **+46.7 %** | +22.0 % | 36.2 36.2 36.3 36.3 50.9 36.2 36.9 36.7 36.2 36.2 36.3 |
| 64 | 37.75 | 61.08 | **55.90** | **-8.5 %** | +48.1 % | 57.8 55.9 55.9 55.8 64.2 55.9 55.9 55.9 55.8 64.6 55.9 |
| 128 | 48.88 | 79.56 | 97.86 | +23.0 % | +100.2 % | 97.8 104.9 97.8 97.9 113.1 97.9 97.8 97.9 97.8 97.8 112.8 |
| 1024 | 274.91 | 240.12 | 676.29 | +181.7 % | +146.0 % | 680.8 684.2 675.9 675.9 676.0 796.9 676.0 676.0 676.3 678.1 678.7 |
| 3840 | 880.31 | 369.36 | 2969.67 | +704.0 % | +237.3 % | 2969.8 2968.9 2969.7 2969.2 2969.9 2969.1 2970.3 2969.9 2969.6 2969.1 2970.2 |

The pad-free arm (the same kernel, fed an `x` whose row count is already a multiple of `bm`)
isolates the wrapper's zero-pad: 36.57 vs 38.88 us at `T=1` and 36.97 vs 39.64 at `T=8`, i.e.
the pad costs **2.3-2.7 us** (two extra launches inside the graph, a fill and a strided copy);
from `T=16` up the two arms are within 2 % and above `T=64` they are within 0.5 %, because the
pad is amortised over the tiles. So roughly 7 % of the small-shape loss is the pad and the
other 93 % is the kernel.

### 4.1 Reading it

* **The gate fails by a wide margin**, not by noise: +79.6 % at `T=8` and +46.7 % at `T=16`
  against a 5 % bar. The 11 rounds are tight (spread <2 % except three outliers at 41.4/50.9/
  ~796.9 us), and the direction is the same in both orders of the alternating sequence, so
  this is not contention.
* The vendor op is 28.86 us at `T=8` and 29.76 us at `T=16`; TileLang is 1.4x/1.2x that, so
  the 19-20 us bar is missed by ~2x. (The vendor arm is the one the bridge calls; the
  *vendor* number here is higher than the 19-20 us in the task text because that bar was
  measured on a quieter machine -- same code path, same call.)
* **TileLang's cost is almost flat from `T=1` to `T=16`** (36-40 us) while Triton's grows
  19.6 -> 24.7 us. The kernel is latency-bound, not token-bound: it streams the same 8 MiB of
  down/up weights either way and pays a fixed chain of per-phase DMA/GEMM/VF steps.
* Above `T=128` it degrades instead of amortising: **2969 us at `T=3840` is 8x Triton**. With
  `bm=64` that is 60 token tiles, i.e. **~49.5 us per tile** -- the per-tile fixed chain, not
  bandwidth. Each tile runs ~52 strictly dependent steps (P0 8, P1 8x(copy+gemm), P2 16+16
  reduce steps, P3 4x(copy+gemm+epilogue)); at ~1 us of dependency latency per step that is
  the whole budget. Triton never pays it: it launches one kernel per phase with 40+ blocks,
  each block doing one big tile with no cross-phase round trip.
* Per token the picture is: `T=3840` 0.773 us/token (TileLang) vs 0.096 (Triton) vs 0.229
  (vendor).

---

## 5. Recompile analysis

Measured two ways in one process (`--mode recompile` runs first, on cold JIT caches):
`JITFunction._do_compile` is monkeypatched to count Triton specialisations and record the
kernel names, and `hc_mix_tl.metrics()` reports the TileLang kernels built. The first call at
each shape is timed with `time.perf_counter`.

| T | Triton dot cfg (bm,bk,ks,bt,cb,n_cb) | stats bt_s | up-resident | down tiers | Triton compiles (kernels) | first call ms | TL bm | TL compiles | TL first ms |
|---|---|---|---|---|---|---|---|---|---|
| 1 | (16,128,8,16,128,16) | 8 | -- | 1 | 2 (`_hc_down_kernel`, `_hc_up_kernel`) | 349.3 | 16 | **1** | **8552.6** |
| 2 | (16,128,8,16,128,16) | 1 | -- | 1 | 3 (stats, down_dot, up_dot) | 17.6 | 16 | 0 | 0.3 |
| 3 | same | 1 | -- | 1 | 0 | 0.2 | 16 | 0 | 0.1 |
| 4 | same | 1 | -- | 1 | 0 | 0.1 | 16 | 0 | 0.1 |
| 8 | same | 1 | -- | 1 | 0 | 0.1 | 16 | 0 | 0.1 |
| 16 | same | 1 | -- | 1 | 0 | 0.1 | 16 | 0 | 0.1 |
| 17 | same | 1 | -- | 1 | 0 | 0.1 | 64 | **1** | **9684.2** |
| 64 | (32,128,8,32,64,32) | 1 | -- | 1 | 2 (down_dot, up_dot) | 5.9 | 64 | 0 | 0.2 |
| 128 | (32,128,1,128,64,32) | 8 | -- | 2 | 3 (stats, down_dot, up_dot) | 7.1 | 64 | 0 | 0.2 |
| 640 | same | 8 | -- | 2 | 0 | 0.3 | 64 | 0 | 2.2 |
| 1024 | same | 8 | -- | 2 | 0 | 0.3 | 64 | 0 | 1.0 |
| 2688 | (96,128,1,128,64,32) | 8 | (3,14,64) | 2 | 2 (down_dot, up_dot_resident) | 8.1 | 64 | 0 | 15.2 |
| 3840 | (96,128,1,128,64,32) | 8 | (3,20,64) | 3 | 2 (down_dot, up_dot_resident) | 5.0 | 64 | 0 | 3.6 |

("down tiers" is the count of tiered down launches: 1 = single launch, 2/3 = the `T>=2688`
wave split; the `2688` row is 1 because `r = 0` collapses to the single wave.)

**Totals over the 13 shapes: TileLang 2 compiles, Triton 14.**

* TileLang's kernel count is a function of the **bucket** only: 1 for `T<=16` (`bm=16`,
  `bk=128`) and 1 for `T>16` (`bm=64`, `bk=64`). Every shape after the first in a bucket costs
  0 compiles and 0.1-15 ms of first-call latency (the 15.2 ms at `T=2688` is first-call
  allocator/warmup, not a compile).
* The two compiles are ~9 s each (8.55 s and 9.68 s cold). That is the per-process price of
  the runtime-`T` kernel: the same ~9 s is paid by the prototype for its single shape.
* Triton's 14 compiles come from four `_dot_config` buckets, two `_stats_kernel` `BT_S`
  values, the vector pair at `T=1` and the `T>=2688` down tiling.
* **The structural difference is not those 14**: above `T=1536` Triton's up kernel takes
  `L = ceil(ceil(t/64)/3)` as a `tl.constexpr`, so **every new prompt length in the band
  adds a compile** (`L=14` at 2688, `L=20` at 3840; `L` runs 8..22 over [1536, 4096)). A
  serving deployment with variable prompt lengths therefore recompiles far more than 14 times
  on the Triton side and exactly twice on the TileLang side. That part of the port is a real
  win and it is the one thing the measurements support without qualification.

---

## 5.1 The UB budget: why the first build could not launch at `bm=64`

The first version of this kernel **compiled** at `bm=64` and then died on the launch:

```
RuntimeError: aclrtLaunchKernelWithHostArgs failed for main_kernel with ACL error 107000,
grid=16, dyn_ubuf_bytes=221824: Invalid_Argument(EE1017): ... the sum of dynamic shared
memory and kernel shared memory exceeds the maximum limit.
```

The limit is not documented in one place, so: `tilelang/src/ascend/target_utils.h` has
`kAscendUBMemoryBytes = 248 * 1024` and `kAscendSimtContextBytes = 32 * 1024`, and
`merge_ub_allocations.cc` subtracts the latter from the UB capacity whenever the kernel
contains a `T.SimtVF` (this one contains ten). So the allowance is

```
221,184 B = 248 KiB - 32 KiB        (kernel has SimtVF)
221,824 B = the first build's footprint -> 640 B over, and the compile-time capacity
            check does not fire because it lives on the address-annotated path
```

The first cut was to fold the gate partial's landing buffer onto `rtmp` (-4,096 B). The
second cut -- `lrub`, the `LR -> UB -> L1` hop, replaced by a direct `T.copy(LR[...], lr_l1)`
(-32,768 B, footprint down to 159,748 B) -- **was wrong, and the poison test caught it**:

```
[T=17] POISON NaN=1408 ... [T=64] POISON NaN=73728 inj=0 ...
[T=64] mix vs triton: max_abs=1.1705e+00 n_diff=516/131072 ... replay_bw=False
```

Both failing shapes are the ones whose row count is exactly one `bm=64` tile, and the failure
was non-deterministic (the two runs disagreed on which columns were NaN; capture-replay was
not bitwise). Root cause: **a GM->L1 fill is issued by the cube core, and the cube does not
participate in the AIV cross-core barrier.** For a weight (`wd_l1`, `wu_l1`, `gw_l1`) that is
harmless -- the data is there from the start. For `LR`, which P2 writes on the *vector* side
and P3's GEMM loads, the load has to be ordered *after* barrier 2, and only a load on the
AIV's own `MTE2` queue gets that ordering from `ascend_sync_inter_wait("PIPE_MTE2", 2)`.
Restoring the UB hop puts the load back on MTE2 and the race is gone (poison-clean and
bitwise replay at all 13 shapes, `T=17` and `T=64` included).

The publish of `rstd` moved from P2 to P1 in the same pass: P1 already computes exactly that
value, so P2 no longer has to re-read `SSQ` for all `HC` streams. That removes the `[HC,nq,bm]`
`ssqall16` buffer, four copies per tile and one VF (-5,120 B, and cheaper).

Final footprint, measured host side, no device (`--mode ub`, part of
`benchmarks/probes/hc_mix_tl_port.py`):

| bucket | bk | p0_ch | dyn UB | allowance | margin |
|---|---|---|---|---|---|
| `bm=16` (`T<=16`) | 128 | 128 | 72,196 B | 221,184 B | 148,988 B |
| `bm=64` (`T>16`) | 64 | 64 | 212,484 B | 221,184 B | 8,700 B |

The `bm=64` bucket is within 3.9 % of the allowance. That is static (the allocator is
deterministic given the code) and `--mode ub` checks it without a device, but any further
buffer in that bucket needs a matching cut -- which is exactly why §6 lists the `bm=128`
variant as blocked rather than pending.

The footprint is the max `((__ubuf__ T*)buf_dyn_shmem)[i]` byte offset in the generated CCE;
`ub_report()` recomputes it from `get_kernel_source()`, so a UB regression is caught before it
costs a device run.

---

## 6. What is left / what was deliberately not done

**Where the time actually goes** (measured, §4). Small `T` is a *fixed* ~37 us: the 8 MiB of
down/up weights plus one pass of the phase chain, with `T=1` and `T=16` costing the same. Large
`T` is *per tile*: `2969 us / 60 tiles = 49.5 us` at `T=3840`, i.e. every 64-token tile costs
about what a whole small-`T` launch costs. That is a latency chain (~52 strictly dependent
DMA/GEMM/VF steps per tile, ~1 us each), not a bandwidth wall -- which is why the fixes below
are ordered by "remove steps per tile" rather than "move fewer bytes".

1. **The up-weight resident hoist (kernel 8) is not ported.** P3 re-reads its four
   `[cb, RANK]` weight slabs once per token tile (`nblk` times). At `T <= 16` that is one
   tile, i.e. free; at `T = 3840` it is 60 tile-passes of 4 MiB. The Triton resident kernel
   exists precisely to amortise this at `T >= 1536` (0.767x measured at 3840). Doing it here
   means hoisting `UP[c0u + s*H : +cb, :]` for the four streams into L1 before the tile loop
   (4 x 64 KiB at `cb=64` = 256 KiB of the 512 KiB cbuf) -- the mechanism is already used by
   P3's per-tile `wu_l1` load, so it is a loop-invariant hoist, not a redesign. Worth an
   estimated 4 of the ~52 steps per tile plus 4 MiB of traffic -- real, but on its own it
   does not close an 8x gap.
2. **`nks` does not adapt to T.** The split-K factor is 16 (`grid = 4 streams x 4 quarters`)
   for every T, which is what the small-T gate wants (at `T=8` the down projection has no
   token parallelism at all) and what the large-T shapes pay for: `PART` is
   `16 x T x 256` fp32 of GM traffic that Triton does not write at all above `T=128`
   (`KS=1` there). A second bucket with `nks=4` (stream-aligned, `PART = 4 x T x 256`) would
   cut that 4x at the cost of one more compile; it was not done because it needs its own
   measurement round, not because it is hard.
3. **`T==1` is served by the fused dot path, not by the Triton vector path.** Same arithmetic
   (both narrow `lr`/`xn` at the same points), different carrier; §3 reports the actual
   distance. The vector path is the one Triton uses for decode, so this is the arm whose
   `T=1` numbers a serving deployment would care about most.
4. **No PPL / end-to-end run.** Wiring `TILEINFER_QWEN4_HC_TL` into a served engine and
   measuring PPL is out of scope for an isolated operator port, and `docs/development-rules.md`
   §12.3.0 says a cross-implementation acceptance needs PPL (token-level equality is not the
   criterion there). This note therefore reports an operator-level Gate U result only.
5. **The poisoning test is the only visibility evidence** (inherited from the prototype,
   `docs/design/hc_mix_tilelang.md` §1.3): the probe cannot separate "the barrier ordered the
   hand-off" from "the hand-off happened to be ordered by the intra-core waits". The poison
   test is strong but end-to-end.
6. **`ascend_pipe_barrier("PIPE_ALL")` is elided from the emitted C** by design (it is a
   schedule boundary). One compiler change could remove the ordering it buys; re-check the
   emitted flag order whenever the tilelang version changes (the prototype's rule, unchanged).

---

## 7. Porting traps (each one cost a build or a run)

1. `T.copy(dst_bf16, src_fp32)` outside a VF block is rejected by the semantic check
   (`T.copy() from dtype 'float32' to dtype 'bfloat16' outside a VF block is not allowed`).
   Cast inside `with T.SimtVF():` and copy the already-bf16 buffer.
2. A Python name rebound inside `for x in range(n)` inside `@T.prim_func` is **not** unrolled:
   `range` is a TIR loop, so the rebinding becomes a `let` whose uses escape the loop and the
   build fails with `Immutable variable 'acc0' is used outside its defining region`. Write the
   fixed-arity sums inline (the 4-term `ssq`/`rsall` sums are inline for this reason).
3. `T.dual_copy` requires both regions to be 1-D or both >= 2-D, and the destination must be
   exactly half the source extent (the two AIVs split M). A `(half,)` destination against
   `RSTD[s, t0:t0+bm]` fails; `rsh3 = alloc_shared((1, half))` with source
   `RSTD[s:s+1, t0:t0+bm]` works.
4. The UB budget above: over-budget **compiles** and fails at launch, and the failure mode is
   not a compile error. Check `--mode ub` before a device run.
5. **A GM->L1 fill of a cross-phase buffer is not ordered by the cross-core barrier.** It is
   issued by the cube core, and the cube does not take part in `ascend_sync_inter_*`; only a
   load on the AIV's `MTE2` queue is ordered by `ascend_sync_inter_wait("PIPE_MTE2", id)`.
   `LR` must therefore go `GM -> UB -> L1` (§5.1); the direct fill passed every shape except
   the single-tile ones and failed non-deterministically. Weights loaded once at the top
   (`wd_l1`, `wu_l1`, `gw_l1`) are fine, because nothing produces them at run time.
6. The runtime warns `AM_CTRL_...`/`ACL_OP_INIT_MODE=1 ... automatically switched to 2
   (aclops disabled)` under this image; it is harmless for both arms here (the vendor op is
   an op_api registration, not an aclop) but it does mean acop-based paths would not run.
````

## §11 落地记录（追加于文末，2026-12-11）：P1/P2 权重预取**默认开**

> **为什么追加在文末**：§10 的 12 条 `source: docs/topics/hc_chain.md:NNN` 是**行号锚点**，
> 在 §10 之前插字会让 `tools/claim_check.py` 全部失配。§10 的算术一个字没动。

**改了什么**（`tileinfer/providers/capability/hc_mix.py`，工作树未提交）：

| 臂 | 机制 | 位置 |
|---|---|---|
| P1 down | 每个 32-program 的输出块在 `sumsq` 归约**之前**就把 `w_down` 那一行（8×2048 bf16）取进寄存器/UB | `_hc_down_kernel` 的 `wv_pf` |
| P2 up | 4 个 stream 的 `w_up` 列片按**两深**流水：`wv0/wv1` 在循环前、`wv2/wv3` 各提前一个归约发出（`s == 1` / `s == 2`） | `_hc_up_kernel` |

**开关**：`TILEINFER_QWEN4_HC_PREFETCH` 默认 **on（两臂都开，2 深）**；`0/off/none` 关；
`down/p1` 只 P1；`up/p2` 只 P2；`all/both/1/on` 两臂；未识别词 ⇒ 关 + `bad_word`（不猜）。
回滚：**`TILEINFER_DISABLE_QWEN4_HC_PREFETCH=1` 压过一切开臂**（与 `element_waste` 同约定）。

**为什么判 GO（设备时间口径；两臂打不同核，分开报，只有 `all` 臂允许合计）**：

| 臂 | 设备时间 `mean_us × 81 / 1000` | Δ | 相对上界 | 预注册分级 |
|---|---|---|---|---|
| P1 down | 10.6709 → **9.9316 µs/次** = 0.8643 → **0.8045 ms/步** | **−0.0599 ms/步** | 0.190 的 **31.5 %** | 弱（10–50 %）⇒「部分生效」 |
| P2 up | 5.9012 → **5.7409 µs/次** = 0.4780 → **0.4650 ms/步** | **−0.0130 ms/步** | 0.197 的 **6.6 %** | 死（<10 %） |
| `all` | down 9.9133、up 5.7509 | **−0.0614 / −0.0122** | 32.3 % / 6.2 % | 合计 **−0.0736 ms/步** |

- **"死"指按这条判据不够线，不指机制被否**：Stage 2 的 IR 排序证明重排真实发生（见下），
  P7 逐位、329/329 触发。所以它是"上界被高估"，不是"改动无效"。
- P2 仍落地的依据是 `development-rules.md` §0.3.1 的**例外条**：小收益只有在"没有更灵敏的
  量法"时才可拒绝；设备 trace 就是更灵敏的量法，且它为正、逐位、可触发。留着并默认关才是
  §0.3 点名的最蠢做法。
- **墙钟不作结论**：只有 2 个 burst（p50 9.337 / 9.280 / 9.325 / 9.261 ms），与 A/A 噪声同量级；
  计入对外"快 X %"的门槛是 900 µs/步（registry §1 记法），这里差一个量级。
- **合计只在设备时间口径下说**：`all` 臂 down+up = 0.0614+0.0122 = **0.0736 ms/步**。P1、P2 打
  **不同核**，本例可加；不得推广成"预取总收益"，也不得与别的候选相加。

**0.387 退役**：0.190 + 0.197 是**假定零基线重叠**的算术和。基线本来就被后端自动流水了一级
（TTIR 1 tile → HIR/final 2），实测边际只有 0.060 + 0.013。**0.387 只保留为"零重叠"的算术上界，
不得再出现在任何候选清单里**——它在候选表里会假装成 19 % 的 TPOT。

**P2 的 UB 事故（已修，写下来防复发）**：4 深版本（`wv0..wv3` 全在循环前）在**服务侧 JIT**
直接失败：`ub overflow, requires 2637824 bits while 2031616 bits available!`
（322 KiB 需求 vs 248 KiB 可用），随后 `hc_mix` 整进程回退厂商。离线 `bishengir-compile`
不加 `--enable-preload=true` 时**能过**，所以"离线编译通过"不能当作可服务性的证据。
现在源码门 `check_up_source` 只接受 2 深，四深按名字拒绝（`UP_FOUR_DEEP_UB`，reason 里带上面
那句原文）。c>1/预填不走这条核（`*_dot_kernel` 无 `PREFETCH`），没有 UB 路径。

**逐位（Stage 1）**：同 prompt id、同 seed、greedy；token-logprob 序列 sha `22ec0197…` 四臂全同；
8256 个 logprob 探针 `max|Δ| = 0`、**0 ULP**；`down_applied = up_applied = 329`。
**P7 定答**：`off` vs `all`(2 深) 与 **`off` vs 默认臂（无任何 env）** 两次都 20/20 逐条一致、
`|Δacc| = 0.00 pp`、token id 与 top-20 logprob 全同；默认臂 `effective = 3`（两位都亮）、
`hc_prefetch_calls = 1628`、`down_applied = up_applied = 329`。

**入口**：`.work/qwen4/hc_prefetch_card/REPORT.md`（全文）、`stage1/`（逐位）、`stage2/`（IR 排序）、
`stage3/`（四臂设备时间）、`p7/`（定答三臂 + compare）。

## §12 第三轮（2026-12-11）平台项 0.694 ms/步 —— 原 `docs/design/round3_hc_20261211.md`（已归档）

> 只搬数字与判决，不搬过程。退役副本 `.work/qwen4/doc_prune/retired/round3_hc_20261211.md`（从未入库，
> 无 sha），四条 `hc_round3.*` claim 随迁到本节。单位：**c=1 / T=1 / 每 site**，分母 9.42 ms。
> 【实测】= 仓内落盘设备读数；【推导】= 由实测系数的算术；【模型】= 依赖未测假设。

### 12.1 把 18.95 µs 拆成三列（三列相加 = 实测，闭合 0.00 µs）

| 列 | µs/site | ms/步（×81） | 占 9.42 ms | 由什么构成 |
|---|---:|---:|---:|---|
| 必搬唯一字节（unique @1.22 TB/s） | 7.03 | 0.570 | 6.05 % | 权重 8,388,608 B（issued 的 66.2 %）+ 激活 189,456 B |
| 结构性重读（issued − unique） | 3.35 | 0.272 | 2.88 % | down 的 32 个 program 各读一遍 γ+gate+x = 4,194,304 B |
| **平台性**（实测 − issued/R） | **8.57** | **0.694** | **7.37 %** | down 3.76 + up 2.43 + combine 2.38 |
| 合计 | 18.95 | 1.535 | 16.3 % | |

C0/C1/C3′ **全部**落在第二列（上限 0.84；三者互打、永不相加；第二列无第四种重读，3.35 ≡ (issued−unique)/R）。
第三轮的钱在第一、三列：平台项是结构项的 **2.6×**（8.57/3.35），且与那 4,194,304 B 一字节不重叠。

### 12.2 平台项不是"开销"，是三次每块固定成本

`probe Kcut*`（grid=8、只改每块 K 迭代数、4 点、**R²=0.997**）：**t ≈ 2.83 µs + 0.642 µs × n_iter** ⇒ 每块固定
**2.83 µs**（等第一个 w tile 的冷 HBM 延迟 + normalize 依赖链 + drain/store），×81 = **229 µs 核时 / 190 µs 暴露**。
2.83（down）+ ~2.8（up，同类项未单测）+ 2.41（combine：37 KB 却 79.8× 下界）≈ **8.0 ≈ 实测 8.57** ⇒ 主体就是这三笔。
`aiv_time ≈ 0.97×dur`、31.65 等效核 ⇒ **核没闲着**，时间在 IPC/归约上；发射也不是钱（图内 gap 0.022 µs、242 发/步）
⇒ **钱在核内序言，不在 host**。

### 12.3 八个候选的上界（把该机制自身代价当零时可删的设备时间）

| # | 机制 | 上界 | ms/步 | 档 | 今天（无卡）判决 |
|---|---|---:|---:|---|---|
| P1 | down 首个 w_down tile 预取到 sumsq 之前 | 2.83 µs × 81 = 229 µs 核时 / 190 µs 暴露 | **0.190** | W* | TTIR：首个 wv load 在 reduce 后 40 行 ⇒ **活** |
| P2 | up 四段 stream 的 w 载入提到归约前（保 s 累加序） | up 平台项 2.43 µs × 81 | **0.197** | W* | TTIR：4 个 wv 在 L54/89/119/149 ⇒ 串行，**活** |
| P2′ | up `n_cb` 32→16（CB 64→128，反向调块） | 5.89 µs × 0.245 × 81 | 0.117 | W | T=8 CB128→64 实测 +24.5 %；与 P2 同轴、**不相加** |
| P3 | 去 bf16→fp32 上转（bf16 乘 + fp32 累加） | down 平台 3.76 µs × ½ × 81（占比 =【模型】） | 0.152 | U | TTIR 有 13 个 `extf`；乘积精确但 Triton 按 bf16 舍入 |
| W1 | hc 两层权重秩 256→128 | 4,194,304 B ÷ 764.5 GB/s × 81 | 0.444 | U | 谱探针 tail128 误差 0.459/0.365 ⇒ **死** |
| W2 | fp8 e4m3 weight-only | 4,194,304 B ÷ 515.4 GB/s × 81 | 0.659 | U+规则 | e4m3 误差 2.64 %/2.54 % ⇒ 唯一活、须联签 |
| W3 | 跨层 hc 权重捆绑（重训） | 8,388,608 B × 78 ÷ 1.22 TB/s | 0.536 | U | cos 0.049/0.091 ⇒ 免训版**死** |
| P6 | combine 换 flat-grid TL 载体 | 2.41 × (1−0.7631) × 80 | 0.046 | W | <0.05 噪声底，只在 C0 设备 equal 失败时接替 |

**P1/P2 的"活"是代码级证据**：编译元数据 `add_auto_scheduling=false`、`simt_reorder_instruction=false`
（后端不重排）；incumbent TTIR 里 down 的 sumsq reduce 在 **L74**、首个 `tensor<8x2048>` 权重 load 在 **L114**；
up 四个 `tensor<64x256>` 权重 load 在 **L54/89/119/149**，每段夹着自己的 reduce + xn load
（TTIR 取自 `/root/.triton/cache/*/_hc_{down,up}_kernel.ttir`）。**UB 预算**：up 的 `shared_mem_dynamic_size=221,184 B`，
P2 要驻留 4×32 KiB 权重 + 64 KiB 乘积 tile ≈ 193 KiB < 216 KiB ⇒ 放得下但只剩 23 KiB，这是 P2 的主风险
（退 2 级流水或 EE1017）。

### 12.4 三个权重族今天就能结案（CPU，9.4 s）

- **W1 秩截断：死。** 162 个真实矩阵的 Gram 谱：rank-128 相对 Frobenius 误差 down **0.459**（0.284–0.532）、
  up **0.365**（0.223–0.507）；rank-192 仍有 0.272/0.216（稳定秩 31.6/9.3 ⇒ "能量集中" ≠ "可截断"）。
- **W3 捆绑：免训版死。** 同层 attn-vs-mlp 余弦 max **0.049**、相邻层同类 max **0.091**（均值 0.003/0.013）
  ⇒ 权重近似正交，直接借用等于换模型；只剩重训。
- **W2 fp8：唯一活的权重杠杆，先过制度。** e4m3 相对误差 **2.64 %**（per-tensor）/ **2.54 %**（per-channel）；
  e4m3 的误差由 3-bit 尾数决定，per-row scale 几乎不改善（0.01–0.12 pp）。**这是权重误差，不是 logits 误差，
  不得当 ΔPPL 引。** 签字：`development-rules.md:10` 的"禁量化"只有 owner 能改，capability owner 与精度 owner
  联签；验收 ① 固定语料 ΔPPL ≤1.0 %（`corpus.sha256` + 同轮 A/A）② 20 题定答集 top-1 ≥99 % ③ 每矩阵 ULP
  直方图 + 逐层复合误差上界 ④ 回退开关 + `delete_when`。

### 12.5 其他判决与约束

- **K1=0 B 只否掉"共享权重"，没否掉"共享读取批次"**；批次也救不了：① 张量不相交 ⇒ 0 B；② site-2 的输入 =
  site-1 的 combine 输出 ⇒ 两 site **不可同发**，"相邻 down 合成一次多 site 发射"同样被判死。
- **T=8 同核 CB128→64（grid 16→32）实测 +24.5 % 且逐位**，方向与"32→64 更快"相反 ⇒
  `TILEINFER_QWEN4_HC_T1_SPLITK=down` 与 `=all` 必须分开测。
- **不再做**：两 site 合并/共享（DAG + 0 B）、跨 site 增量 `sumsq`（x 不同）、site 数 81→80
  （1 site = 18.94 µs = 0.019 ms < 0.05）、C3′ 的 up 半（T=8 同核反证 +24.5 %）。
- **若 P1–P6 全死**：缺的不是机制，是**指令级信息**——(a) 两颗 T=1 向量核的 `vec/mte2/scalar` 指令占比
  （今天只有聚合 `aiv_time`）(b) γ/gate/x 的 L2 命中率 (c) 16/32/56 块速率曲线 (d) up 核 UB 分配图。
- **落地状态见 §11**：P1/P2 已默认开、合计 **−0.0736 ms/步**；`0.190 + 0.197 = 0.387` 已退役为"零重叠"的
  算术上界，**不得再出现在任何候选清单里**。

> 依据：18.95 µs/site 三列拆分（7.03 + 3.35 + 8.57）= (8405512 B + 4227200 B + 36872 B)/1.22 TB/s 与实测之差。

```claim
id: hc_round3.platform
expr: (10.647 us + 5.893 us + 2.412 us) - (8405512 B + 4227200 B + 36872 B) / (1.22 TB/s)
equals: 8.57 us +/- 0.03
percent_of: {numerator: 8.567 us * 81, denominator: 9.42 ms} == 7.37% +/- 0.05
direction: lower_is_better
source: docs/topics/hc_chain.md:994
artifact: .work/qwen4/hc_round3/ledger3.json#columns_us_per_site/platform
```

> 依据：Kcut 扫描 R²=0.997 得每块固定 2.83 µs，×81 = 229 µs 核时。

```claim
id: hc_round3.p1_fixed_cost
expr: 2.83 us * 81
equals: 0.229 ms +/- 0.001
percent_of: {numerator: 2.83 us * 81, denominator: 9.42 ms} == 2.43% +/- 0.02
direction: lower_is_better
source: docs/notes/hc-dot-occupancy.md:166
artifact: .work/qwen4/hc_round3/ledger3.json#candidates/P1_prefetch_down/ms
```

> 依据：rank-128 截断的字节账 4,194,304 B ÷ 764.5 GB/s × 81（真实矩阵谱证明这 0.444 没有可容许误差）。

```claim
id: hc_round3.w1_rank128_bound
expr: 4194304 B / 764.5 GB/s * 81
equals: 0.444 ms +/- 0.002
percent_of: {numerator: 4194304 B / 764.5 GB/s * 81, denominator: 9.42 ms} == 4.72% +/- 0.03
direction: lower_is_better
source: docs/topics/hc_chain.md:1018
artifact: .work/qwen4/hc_round3/ledger3.json#candidates/W1_rank128/ms
```

> 依据：fp8 e4m3 weight-only 的字节账 4,194,304 B ÷ 515.4 GB/s × 81（515.4 = 实测权重读带宽，非峰值）。

```claim
id: hc_round3.w2_fp8_bound
expr: 4194304 B / 515.4 GB/s * 81
equals: 0.659 ms +/- 0.002
percent_of: {numerator: 4194304 B / 515.4 GB/s * 81, denominator: 9.42 ms} == 7.00% +/- 0.03
direction: lower_is_better
source: docs/topics/hc_chain.md:1030
artifact: .work/qwen4/hc_round3/ledger3.json#candidates/W2_fp8/ms
```
