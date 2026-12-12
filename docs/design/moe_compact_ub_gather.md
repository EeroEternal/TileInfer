# moe_compact_ub_gather — 免 pad 的 compact 双 GEMM：把"运行期基址"这条方言禁令拆成两条、UB 常驻 gather 的价、与三档判据

> **状态**：设计 + **离线 codegen 证据**（`--lower`，无卡）+ **两个设备探针**（§6，全是走独占 lane 的
> 30 秒级小实验，共 51 秒：19:53 与 19:58 各一次，卡片由 lane 判定为 free 后才用）。
> 本轮**不改 vendor 源码**、**不 git commit**、`.work/` 只增不删。
> 判据先写死（§0.1），实测只改结论、不改判据。
> **一处自我更正**：我原来推荐的 scan 形态（单 VF 块、无屏障）实测 **20.34 µs**，判否（§3.4）；
> `compact1` 的预测也错了（§6.1 的盲预测对照表）。
> **第二轮（全离线，未碰设备）**：§4.4 把"路径内开销"拆到 **X ≤ 1.5 µs/层**（点估计 0.07）；
> §7 给出接线设计（缝/plan_id/成对回退/图捕获/G0–G6），**§7 是设计，不是实现**。
> **G0 已跑（无卡），但只到"归因 + 划区间"**：`.work/qwen4/probes/moe_path_overhead_g0.py` 的
> closure 臂是**恒等式**（两点解两未知数，残差恒 0），**不能**证明"无固定项"——该说法已撤回；
> census 臂有效（老路径 6=6、新路径 3 节点）。⇒ **X ∈ [0, 5.8] µs/层，未测**，总账 **28.83–35.64**。
> **G1–G3 探针已写好并离线 lower 通过**（`.work/qwen4/probes/moe_pair_probe.py`），**未上卡**。
>
> **被测前提**（题目给的，`docs/design/moe_compact.md` §3.9.4 实测）：
> `row0 = tile*block_m`（纯算术）8.37 µs / 逐位过；`row0 = RowStart[tile]`（来自显存）**234.36 µs 且结果错**。
> 全文档把前者叫"表模式"，后者叫"动态基址"。

## 0.0 工作点（必读）：go 只在 c=1 成立

> 本设计在 c=16 生产工作点上没有收益：band 门把 M=128 直接退回厂商。它只在 c=1 单流上有效（TPOT −6.5%～−6.8%）。

**这张表比本文任何一节都重要**：同一个设计在不同工作点上分别是 go、打平、判死三种结论，
所以"每层多少 µs"这种单点数字**不足以支撑裁决**。

| 工作点 | 厂商 µs/层 | 本仓最好变体 µs/层 | 本设计代入 µs/层 | 判读 |
|---|---:|---:|---:|---|
| **R=8 / c=1**（1 token, `E_hit` 3–8） | 42.76–47.83 | 35.9 | **28.83–29.84** | **c=1 条件 go**（余量 1.21–1.25×） |
| R=16（2 token, `E_hit` 8） | 49.75–50.51 | 30.38 | **35.7–37.7** | **打平**（过不了 36 线；仍胜厂商 12–13 µs） |
| R=32（4 token, `E_hit` 17） | 70.98 | 54.48 | **59.8–61.8** | **判死**（>42） |
| **M=128 / c=16**（16 token, `E_hit`≈101） | **53.55**（实测） | 未测（band 外） | **≫53** | **判死，且按设计不接线** |

出处：R=8 的厂商/B 见 `moe_compact.md` §3.11/§3.13/§3.17；R=16/R=32 见同文件 §3.15、§3.17 的两张
"工作点"表；M=128 的 53.55 见 `docs/archive-index.md`（原 `review_moe_ub_gather_20261210.md`） §0.1（20800 次调用按
`Input Shapes` 聚合，`128,2048` 占 254/260 步）。**本设计代入** = 该行的 B 值减掉本方案不再需要的
pad/pos 胶水（R=8 约 −2、R=16/32 约 −2）+ in-kernel scan 5.82–6.83 + 动态基址 1.22 + 跳间 0.25。

### 0.0.1 为什么 c=16 结构性无收益（两条独立的理由，第二条是决定性的）

1. **权重流量与 M 无关，M 增大只摊薄它**（评审订正了我原来的"101 专家 / 16× M 浪费"）：
   gate_up 每专家权重 2048×1024×2 B = 4 MiB、down 每专家 256×2048×2 B = 1 MiB。
   若真有 101 个专家命中，gate_up 要搬 ~404 MiB / 53.55 µs ⇒ **≈7.5 TB/s**，而本机实测拷贝峰值
   只有 **1.227 TB/s** ⇒ **物理上不可能**。反解得到的 `E_hit` 是 **≈14–22 个**，
   与我自己 R=32 那一点的 `E_hit=17` 吻合。
   真机制是：**厂商的重权流量被"一次 launch + 固定项"摊到 256 组上，M 越大小摊得越薄**；
   而本方案的**每 tile 固定成本不随 M 摊薄**（tile 数随命中专家数涨，不随 M 摊薄）。
   ⇒ 量级差是 **61.8 vs 53.55 = 1.15×**，不是 5–6×。**结论（c=16 判死）不变，论证换成这一条。**
2. **band 门按设计就拦**：`tileinfer/providers/capability/moe_down.py:284`
   `if s <= 0 or s > BAND_WIDE_S(=8): return None` ⇒ 生产 c=16 的每一步（rows=128）**都被判回厂商**，
   `ours_calls` 必然是 0。所以 c=16 不是"慢"，是**永不生效**——
   c=16 的端到端臂会跑出"logprobs 逐位相同 + `GroupedMatmulV5` 桶几乎不动"的**假通过**。

### 0.0.3 四条口径事实（评审给，写死以免再被误读）

| # | 事实 | 影响 |
|---:|---|---|
| 1 | `42.59 = 23.47 + 19.12`（gmm1 + gmm2，`moe_compact.md:971`）⇒ **×40 正确** | 基线口径站得住 |
| 2 | `628.0 ms` **含 prefill**（13.4%）⇒ decode-only = `544.1/254 = **2.142 ms/步**` | 不是 2.46；"占 X%"类说法一律按 2.142 |
| 3 | "profiled 偏高 30%" **不适用本轮**：本轮实测 +4.37%（`kernel-table-…:55` 明写 30% 属于别的负载） | 不得引用 30% 当修正 |
| 4 | `21.54` 是**单发**口径（含 2×6.6 µs 发射地板），不是图内 | 偏差方向**对设计不利**，如实标；不与图内数混算 |

### 0.0.2 因果结论

* **唯一可验收的窗口是 c=1**（rows=8，band 内）：厂商 47.83 → 本设计 28.83–29.84
  ⇒ **每层省 12.9–13.7 µs × 40 = 0.52–0.56 ms/步（下界，同协议 42.76）**，上端（47.83 含冷缓存）×40 = 0.72–0.76 ⇒ **区间 0.52–0.76 ms/步（c=1 口径）**，c=1 TPOT **−4.7%～−5.0%（下界）**、−6.5%～−6.8%（上界）。**判据用下界：0.52 > 0.45 ⇒ 过。**（0.45 = **立项判据**、只比上界（`development-rules.md` §0.3.1）；此处拿**下界**去比，比判据更保守。）
* **c=16 不跑验收臂，改跑阴性对照臂**（§7.5 的 G6N）：断言 `ours_calls == 0` 且
  `fallback_shape == 40/步`。这条证明的是"band 门真的在拦"，不是 kernel 好坏。
* 要覆盖 c=16 必须换 tiling（一个 tile 内跨专家打包 = 回到 `pos` 表那条路），
  **那是另一个项目，不是本设计的延展**。

## 0 结论表

### 0.1 判据（先写死，来自任务书）

| 档 | 每层（两投影、含全部胶水） | 判读 |
|---|---|---|
| **c=1 条件 go** | **≤ 36 µs**（≥0.6 ms/步，仅 c=1 口径） | 支点（免 pad）成立；收益 −4.7%～−5.0%（下界口径） |
| 打平 | 36–42 µs | 记"打平"，不投 |
| 判死 | > 42 µs（= 不比厂商 42.59 好） | 保持 §3.17.4 的 no-go |

### 0.2 四个问题的答案（一句一条，证据在后文）

| # | 问题 | 答案 | 一句话证据 |
|---:|---|---|---|
| 1 | UB→L1 的 `T.copy` 允许运行期基址吗？ | **允许**，而且这不是"UB 特权"：**GM→L1 也允许**。§3.9.4 那条禁令的真因是 **①切片区间必须"可证在界内"**（否则 `AscendInsertOOBPadding` 改 extent + 补 `asc_fill_l1` + 套 `if`）；**②AIC 发出的 DMA 不能拿 UB 里的标量当地址**（`assign_core.cc:379` 硬报错） | 把 clamp **内联进切片**后，CCE **逐指令相同**、只换指针表达式（§1.2）；**设备实测 +0.038 µs（+0.8%）且与 pad 对照逐位相同（24,576/24,576）**（§6.2） |
| 2 | UB 预算够吗 | **问题问错了**：设计形态的 A **根本不进 UB**（gmm2），gmm1 才常驻。要点是 UB 只用 **6 KiB**（gmm2 收尾）/ **80.5 KiB**（gmm1 down 常驻）/ **157 KiB**（gmm1 gate_up，BK=512），都 ≤ 248 KiB | §2 逐字节账 + 编译产物里的实测偏移 |
| 3 | 每组行数从哪来 | `group_list` 在 `type=1` 下是**每组行数**（官方文档原文，§3.0）⇒ **前缀和必需**，且**不能**用 `group_list[e-1]` 冒充行首（`moe_compact.md` §3.9.1 的写法与 §3.9.3 的"未通过"大概率就是这条）。前缀和**能在**同一 kernel 内做，但价是 **5.82–6.83 µs**（Hillis-Steele，实测）；我原来推的"单 VF 块无屏障"形态实测 **20.34 µs**，**判否**（§3.4） | §3.0 语义原文 + §3.2/§3.4 实测 |
| 4 | 每层总账 | **28.83–29.84 µs/层 ⇒ c=1 条件 go**（1.153–1.194 ms/步（c=1 口径）；vs 厂商 **42.76**（同协议）省 **0.52–0.56**、vs 47.83（冷缓存）省 0.72–0.76 ⇒ **区间 0.52–0.76 ms/步**）。**X 未定界，总账 28.83–35.64**。动态基址实测 **≤0.1 µs/次（噪声内；点值 +0.038 < 单次极差 0.54 µs）** / **+1.182（+24%，可信）**；路径内开销拆开后 **X ≤ 1.5**（§4.4） | §6.2 实测 + §4.2/§4.3 + §4.4 |

### 0.3 与旧结论的关系（不要误读）

- **不是**"§3.9.4 测错了"。它测的是**未 clamp、未内联**的写法，那个写法确实慢 30 倍且算错；
  机制在 §1.2 里逐行对上（多出来的正是 1 次 `asc_fill_l1` + 1 个 `if` + 运行期 row count）。
- **不是**"只要 clamp 就免费"。clamp 只换来"可证界"；**AIC/UB 的那条约束（②）仍然在**，
  它决定了"in-kernel 前缀和"能不能直接喂给 AIC 的 A 拷贝（答案：不能，见 §3.1）。
- **pad 不再需要**：省掉的不是 pad 的搬运（那只有 0.66 µs），而是**建表 5.82–6.83 ×2/层**
  （现在只留一次 in-kernel scan）与**串链间隙 3.8 ×2**。
- **一处语义纠错（可能解释旧悬案）**：`group_list` 在 `group_list_type=1` 下是**每组行数**，
  不是 cumsum ⇒ `moe_compact.md` §3.9.1 的 `RowStart[e] = group_list[e-1]` 不成立。
  这大概率就是 §3.9.3 里"稠密模式逐位未通过（原因未定位）"的根因（§3.0）。

---

## 1 Q1：UB→L1（以及 GM→L1）到底能不能用运行期基址

### 1.1 把"来自显存"拆成两个独立约束

题目给的实测把两件事混在了一起。用 `--lower` 逐个分离后是两条**互不相干**的方言约束：

| 约束 | 原文 / 触发点 | 后果 | 能不能绕 |
|---|---|---|---|
| **① 可证界**（provable bounds） | `src/ascend/op/oob_padding.cc:143-172`（`ClampDMACopyTail` 的 `needs_clamp`）+ `src/ascend/transform/insert_nd2nz.cc:181`（`ValidateRegionInBounds` 的 ICHECK） | `extent` 被改写成 `min(extent, shape-min)`；L1 目标再补一次 `asc_fill_l1`（`oob_padding.cc:243` `MakeL1Fill`）；DMA 被包进 `if (min < shape)` | **能**：把 `min(max(idx,0), R-BM)` **内联进切片表达式**（不要先赋给 Python 变量），`ConstIntBound` 就证得出来 |
| **② 标量所在核**（core availability） | `src/ascend/transform/assign_core.cc:379`：`Cannot assign task because its scalar/register inputs are unavailable on every legal execution core` | 编译期直接失败（不是慢，是编不过） | **不能**：AIC 发的 GM→L1 不能读 UB 标量。要么把索引放 GM，要么让 **AIV** 发这次拷贝（UB→L1） |

### 1.2 约束 ① 的机制与修法（离线可复现，不需要卡）

同一份代码、只换 A 拷贝的写法（几何：`R=256`、8 块、`BM=32`、`BK=256`；脚本 `.work/ub_gather/t11.py`，
`.work/qwen4/probes/moe_ub_gather_probe.py --lower` 给的是同一现象）：

| 写法 | 发出的 A 拷贝 | `asc_fill_l1` | `if (…)` | CCE 行数 |
|---|---|---:|---:|---:|
| `A[bx*BM : bx*BM+BM]`（表模式，纯算术） | `asc_copy_gm2l1_nd2nz(…+16384, &A[(block_idx*8192)], 512, …, 32, 256, 0, 0)` | 0 | 0 | **34** |
| `r0 = Idx[bx]`（先赋 Python 变量） | `…, &A[((int64_t)r0*256)], 512, …, min(32, 256-r0), 256, 0, 0)` | **1** | **1** | **38** |
| `A[min(max(Idx[bx],0),224) : …]`（**内联 clamp**） | `…, &A[(min(max(Idx[block_idx],0),224)*256)], 512, …, 32, 256, 0, 0)` | 0 | 0 | **34** |

第三行与第一行的 CCE **逐指令相同，只差一个指针表达式**（34 行 = 34 行，`fill_l1=0`、`guards=0`）。
这就是"运行期基址"的真实成本（指令级）：A 的 row count 保持在编译期（`32`），
因此 nd2nz 的 `nz_para` 是常量、`asc_fill_l1` 不出现、`if` 不出现。

**第二行就是 §3.9.4 测到 234 µs 的那个写法**——注意它多出来的不是"地址算术"，
而是 **1 次 `asc_fill_l1` + 1 个 `if` + 运行期 row count**。

**为什么加上 fill 就慢 24–30 倍（而不是 +30%）**：`MakeL1RowPadding`（`oob_padding.cc:311-349`）自己写明
"ND2NZ does not initialize missing rows inside a row16 fractal"，所以 fill 是**语义必需**、不能删；
而它的 `blk_num` 是运行期标量 ⇒ 每次 A 拷贝前都要在标量 pipe 上写一次 fill 参数、MTE2 要等这个写，
于是 **A 的 load→gemm→store 被拉成串行**（自动调度器的软件流水失效）。这解释了
`docs/design/moe_compact.md` §3.9.4 里 gate_up 234.36 vs 8.37 的量级，不需要别的假设。

### 1.3 约束 ② 的机制（它才是"必须 UB 常驻"的真正原因）

想把**同一个 kernel 内算出来的** `start[e]` 直接当 A 拷贝的基址，只有两条路：

```
# (a) 索引留在 UB —— AIC 发 DMA：编不过
T.copy(X[p_ub[tile] : p_ub[tile]+BM, 0:BK], a_l1)
  => InternalError: Cannot assign task because its scalar/register inputs are
     unavailable on every legal execution core   [assign_core.cc:379]

# (b) 索引留在 UB + A 也在 UB —— AIV 发 UB->L1：过
T.copy(a_ub[p_ub[tile] : p_ub[tile]+BM, 0:BK], a_l1)
  => ascend_nd2nz_scatter<16, 256, 17, bfloat16_t, bfloat16_t>(
         (__ubuf__ bfloat16_t*)(buf + min(max(p_ub[…],0),112)*256), (__ubuf__ …))
     asc_copy_ub2l1(l1+16384, buf+32768, 16, 16, 1, 0)
```

UB→L1 这条路的代价写在 `tilelang/ascend/language/copy_op.py:78-79`（`dual_copy` 文档）：
"GM→UB, UB→GM, and UB→L1: lowered as an ordinary **per-AIV** copy indexed by the `cthread` sid"。
实测产物里 **两个 AIV 各发一遍**（`if (sid == 0)` / `else`，见 `ub_gath.cce:122,157`）⇒ scatter 与 ub2l1 **各 2 份**。

### 1.4 三条通路的最终对照（Q1 的答案表）

| 通路 | 谁发 DMA | 运行期基址可以来自 | 代价形态 | 本轮判定 |
|---|---|---|---|---|
| **GM→L1**（`asc_copy_gm2l1_nd2nz`） | AIC ×1 | **GM**（标量 load，编译器发 `read_gm_bypass_dcache`） | 与静态基址**同指令序列**（§1.2） | **首选**（需把 `start` 放 GM） |
| **UB→L1**（`nd2nz_scatter` + `asc_copy_ub2l1`） | **AIV ×2** | **UB**（任何 AIV 侧标量） | +2×(一次 16×256 bf16 的 vsstb 重排) +2×DMA | **退路**（唯一能吃 UB 索引的路） |
| 标量循环搬 UB→L1 | AIV | 任意 | 每元素一次标量 load/store（8 KiB/块） | **不用**：见 §1.5 |

### 1.5 三条退路的评估（题目问的 ①②③，逐条给结论）

1. **标量循环把 UB 元素搬到 L1**：**不是"太慢"，是写不出来**。整个 C 方言里 `__cbuf__`（L1）
   只作为 `asc_copy_*` / `ascend_gemm_l1` 的**函数参数**出现（`src/tl_templates/ascend/*.h` 里
   共 6 处 `__cbuf__`，全是形参：`gemm.h:42,43,138,139`、`nd2nz_copy.h` 的 copy 声明），
   没有任何标量 load/store 落在 L1 上 ⇒ L1 只能经 DMA 写。
   而"行重排"由编译器自动插的 `nd2nz_scatter` 完成（`nd2nz_copy.h:52-80`：`COLS/VL_T` 趟 × `ROWS` 次
   `vlds_norm`+`vsstb`，16 行×256 列 = 32 条向量指令），且该头文件 `:20` 明写
   "the caller must issue `asc_copy_ub2l1()` separately after this returns" ⇒ **两步结构是强制的**。
2. **`T.Parallel`/`SimtVF` 在 UB 内 gather 后一次性 `T.copy` 到 L1**：这就是编译器对 UB→L1 的**默认 lowering**
   （`nd2nz_scatter` 本身是 `__simd_callee__`，在 VF 里跑）。手写不会更快，只会重复 §1.3(b)。
3. **只在 UB 内完成行重排再整块 DMA**：同上，且已有实现（`nd2nz_copy.h` 的 `ascend_nd2nz_scatter`）。
   **与 (b) 是同一件事**。

⇒ **Q1 结论**：UB→L1 允许运行期基址，代价是"2×(重排+一次 DMA)"（AIV 双发）；
但**最优路径是 GM→L1 + 索引放 GM**，它和静态基址同价。这两条都由 §6 的探针给绝对值。

---

## 2 Q2：UB 字节账（精确到字节）

平台常数（都是实测/编译期报文，不引二手）：

| 项 | 值 | 来源 |
|---|---:|---|
| UB（每 AIV） | **253,952 B = 248 KiB** | `docs/design/textgated_residual.md:215`（编译器报文 `2031616 bits available`） |
| L1 / cbuf | **512 KiB** | `docs/archive-index.md`（原 `hc_fuse3.md:332`）（`hc_mix.py:664` 的硬报错上界） |
| SS（AIC 与两 AIV 共享标量池） | 3,072 B | `tilelang/ascend/language/allocate.py:53,68`（`alloc_ss` 的 ICHECK） |

### 2.1 赢的形态（`compact1`：A 不进 UB）

| 缓冲 | 形状 | 字节 | 实测偏移（`cce2/compact1.cce`） |
|---|---|---:|---|
| `o_ub`（L0C→UB，**全 M**，`dual_dst_mode=0`） | 16×64 fp32 | 4,096 | `[0]`（float）= 0 B |
| `o_cast` | 16×64 bf16 | 2,048 | `[2048]`（bf16）= 4,096 B |
| **合计** | | **6,144 B = 6.0 KiB（2.4%）** | 末尾 6,144 B |

（`o_ub` 全 M 是**要点**：`dual_copy` 只给每个 AIV 半张 M，两个 AIV 的行集不同 ⇒ 带行数的 store 会被写两遍、
且两边数据不同；`dual_dst_mode=0` 让两个 AIV 各持**完整 16 行**，store 因此**幂等**、可以带运行期行数。
代价是 UB 从 3 KiB 涨到 6 KiB，可以忽略。）

L1：`a_l1` 16×256×2 = 8,192 B + `w_l1` 64×256×2 = 32,768 B = **40 KiB / 512 KiB（7.8%）**。

### 2.2 UB 常驻退路（`ub_gath`）

| 缓冲 | 形状 | 字节 | 实测偏移（`cce2/ub_gath.cce`） |
|---|---|---:|---|
| `a_ub`（整个 compact A 常驻） | 128×256 bf16 | 65,536 | `[0, 65536)` |
| nd2nz scatter scratch（编译器插，pitch=rows+1） | 17×256 bf16 | 8,704 | `buf+32768`（元素）= 65,536 B |
| `o_ub`（`dual_copy` 半 M） | 8×64 fp32 | 2,048 | `[18560]`（float）= 74,240 B |
| `o_cast` | 8×64 bf16 | 1,024 | `[38144]`（bf16）= 76,288 B |
| **实测合计** | | **77,312 B = 75.5 KiB（30.4%）** | 末尾 77,312 B |
| 换成全 M 存（`compact1` 需要） | +16×64 fp32/bf16 | +3,072 | — |
| 索引（`g_ub` 256 + `p_ub` 256） | 2×256 int32 | +2,048 | — |
| **设计形态合计** | | **82,432 B = 80.5 KiB（32.5%）** | |

### 2.3 gate_up 的 K 分块（题目里"512 KiB 放不下"的那一档）

| K 块 | `a_ub` | scratch | gate/up fp32 + cast | 合计 | ≤248 KiB |
|---:|---:|---:|---:|---:|---|
| BK=128 | 32,768 | 4,352 | 12,288 | **49,408 B = 48.3 KiB** | ✅ |
| BK=256 | 65,536 | 8,704 | 12,288 | **86,528 B = 84.5 KiB** | ✅ |
| BK=512 | 131,072 | 17,408 | 12,288 | **160,768 B = 157.0 KiB** | ✅ |
| BK=1024 | 262,144 | 34,816 | 12,288 | **309,248 B = 302 KiB** | ❌ 超 |

（`12,288` = 两个 16×64 fp32 累加缓冲 8,192 + 两个 16×64 bf16 cast 4,096；4 块 BK=512 累加到 fp32 L0C，
L0C 16×64 fp32 = 4,096 B/累加器，2 个 = 8 KiB，与 UB 无关。）

⇒ **Q2 结论**：两档都够，而且**赢的形态只要 6 KiB**。UB 从来不是本方案的约束——
"128×2048 放不下"只在"必须 UB 常驻"的前提下才成立，而那个前提是约束 ② 逼出来的**退化选择**。

---

## 3 Q3：每组的行数从哪来（group_list，type=1，全部在一个 kernel 内）

### 3.0 先纠一个会直接算错的语义（顺带解释了 §3.9.3 的"未通过（原因未定位）"）

`npu_grouped_matmul` 的官方语义（本机可复现：`.work/qwen4/venv/bin/python -c "import torch_npu;print(torch_npu.npu_grouped_matmul.__doc__)"`）：

> `group_list_type`：可取值 0 或 1，**0 代表 group_list 中数值为分组轴大小的 cumsum 结果（累积和），
> 1 代表 group_list 中数值为分组轴上每组大小**。
> …当 `group_list_type` 为 1 时，**数值的总和**与 `x` 中 tensor 的第一维相等。

本仓装的是 **1 = 每组行数**（`token_dispatcher.py:446` `group_list_type = 1  # 'count' mode`，
`moe_comm_method.py:89` 默认 1，`routed_experts.py:236` 原样转给 GMM）⇒ **前缀和是必需的**，
题目的前提成立。**但** `docs/design/moe_compact.md` §3.9.1 写的是
"`RowStart[e] = group_list[e-1]`，`group_list` 是现成的 cumsum"——**这在 type=1 下不成立**：
`group_list[e-1]` 是"上一个专家的行数"，不是"本专家的行首"。
`§3.9.3` 里 `row0 = gl[tile]-nrows` 那一行实测"逐位未通过（原因未定位）"、以及 15.19 µs，
**最可能就是这条语义错的直接后果**（4 个专家各 1 行的场景下每专家都会读到第 1 行起的窗口）。
本轮不做断言、只记因果：§6 的探针喂的是**真正的 start 数组**（host cumsum），因此它同时
把这个疑点判掉（逐位对 padded 对照）。

### 3.1 硬事实：UB 里的前缀和**不能**直接喂 AIC 的 A 拷贝

§1.3(a) 的编译期报错就是这条。因此"256 元、1 个 block、8 轮 shift-add"这个设想必须选边：

| 形态 | 索引放哪 | 谁发 A 拷贝 | 离线 lower | 备注 |
|---|---|---|---|---|
| **S1** scan→UB，AIV gather | UB | AIV（UB→L1） | ✅ `aiv_ub_index` | 不需要发布、不需要 barrier；A 必须常驻 UB |
| **S2** scan→UB→**GM**，AIC 读 GM | GM | AIC（GM→L1） | ✅ `publish_gm`（编译器自动把标量读写成 `tl::read_gm_bypass_dcache(...)`） | 同块内 AIV 写→AIC 读要**可见性**（`docs/design/moe_compact.md` §0 路线 D：裸 `mte3` 757/784 不过，`mte3_drain` 784/784 过 ⇒ 必须带 drain） |
| **S3** scan 单独一个 kernel | GM | AIC | ✅（= 现有的 `pos-only` 1.01 µs + `torch.cumsum` 2.81） | 任务书禁止（"不许用外部 cumsum 核"），只作为价格上界 |

### 3.2 代价：四条已实测的锚（其中一条否掉了我原来的乐观界）

| 项 | µs | 来源 | 性质 |
|---|---:|---|---|
| 一次 grid barrier（28 核，边际） | **0.150** | `docs/archive-index.md`（原 `hc_fuse3.md:207`）（首道 0.23–0.25、N=1..12 线性） | 实测 |
| 8 轮 Hillis-Steele（2 个 VF 块/轮 = 16 块）+ pos 散写，整核 | **6.83**（单发 7.32、图内 7.73） | `moe_compact.md` §3.17.1/§3.17.5 | 实测 |
| 去掉 pos 散写后的纯前缀和（上一行 − pos-only 1.01） | **5.82** | 同上两处相减 | 实测相减 |
| 每个 VF 块的固定开销 | **≈0.45** | 同上（16×0.45 ≈ 7.2 对上 7.73） | 实测拟合 |
| **"单 VF 块、每 lane 累加 256 次带谓词"形态**（我上一版的推荐） | **20.34** | **本轮实测**，§3.4 | 实测，**否** |
| `torch.cumsum` 单独一个核 | **2.81** | §3.17.2 | 实测（S3 上界） |

**我先写错了一次，如实记**：上一版我推"用 1 个 VF 块换掉 8 道屏障，界 1.20–2.81 µs"。
§3.4 的实测是 **20.34 µs**：那个形态每个输出要串行累加 256 次带谓词的 UB 读，
256 × 256 = 65,536 次**有依赖链**的标量操作（load-use 延迟互相串住），
而 Hillis-Steele 只要 8 × 256 = 2,048 次向量操作——**多 32 倍工作量**。
⇒ **Q3 的账必须按 5.82–6.83 记，不能用 1.2。**

### 3.3 结论：能做，按 5.8–6.8 记，且**每层只准做一次**（这是 go 的必要条件）

可行形态是 Hillis-Steele（`group_list` 256 元、8 轮、每轮 1 个 VF 块 + 1 道屏障、
双缓冲 ping-pong），实测整核 **6.83**、纯前缀和 **5.82**。由此得到一条**设计硬约束**：

> **`start[]` 每层只算一次**：gmm1 的每个 block 各自冗余算一遍（并行，不额外进关键路径），
> gmm1 的 block 0 同时把 `start[]` 写回 GM；**gmm2 直接读 GM 的 `start[]`**
> （§1.4 的首选通路，实测 **+0.038 µs 且逐位相同**）。
> 两次发射之间是 **kernel 边界**，可见性由 stream 顺序保证 ⇒ 不需要 drain、不需要 grid barrier。
>
> 若两个 kernel 各算一次：每层 **35.79–37.81 µs**，高端越线（= 打平）——所以"一次扫描 + GM 发布"不是优化，是 go 的必要条件。

顺带一条**没解决**的：为什么 8 轮（16 个 VF 块）要 5.8–6.8 µs？"每块 0.45 µs 固定开销"是拟合值，
不是机制（`moe_compact.md` 只给了拟合）。若将来把 8 轮压进 1–2 个 VF 块，这项能从 5.8 降到 2.8 以下，
每层再省 3–4 µs；本轮**没有**可用的更低形态的实测，不写进账。

### 3.4 那次 20.34 µs 的实测（本轮第二个设备产物，22 秒）

`.work/qwen4/probes/moe_scan_probe.py`（跑的时候在 `benchmarks/probes/`，已迁走）两个变体、同 28 块：

| 变体 | µs/次（`(T20−T1)/19`） | T(1)/T(20) | 说明 |
|---|---:|---|---|
| `copy` | **3.741** | 19.64 / 90.72 | `group_list` 1 KiB → UB → GM，只有 2 个 DMA（核地板） |
| `scan` | **24.083** | 28.90 / 486.48 | 再加 1 个 VF 块做 §3.2 那个"无屏障"形态 |
| **边际** | **+20.342** | | 那个形态的真价 |
| 正确性 | **exact = True**（`first_bad = -1`） | | 与 host 不含自身前缀和**逐位相同** ⇒ 只是**慢**，不是算错 |

---

## 4 Q4：每层总账（含全部胶水）vs 现状 vs 厂商

### 4.1 锚点（全部实测，rows=8；**`21.54` 是单发口径，其余为图内 `(T20−T1)/19`**）

| 项 | µs/层 | 来源 |
|---|---:|---|
| 厂商 `gmm1+gmm2` | **42.59**（23.47+19.12） | `moe_compact.md:971` |
| 现状 B（真实路径、合并建表） | **44.6** | `moe_compact.md:1051`（§3.17.2 表） |
| 现状 B（`cumsum+pos` 每层两次） | 40.4 | 同上 |
| 现状 B（`cumsum+pos` 每层一次） | 35.9 | 同上 |
| B 的两个 GEMM 段（**专家散落**，生产真实） | **21.54**（14.46+7.08） | `moe_compact.md` §3.11 |
| B 的两个 GEMM 段（专家连续，非生产） | 13.41（8.22+5.19） | §0 结论表（作废的乐观数） |
| 建表核（`moe_table_pos`） | 7.73–8.98 /次 | §3.17.1 |
| `index_copy_`（pad）/ `index_select`（unpad） | 0.66+0.53 / 0.29+0.53 | §3.17.1 |
| 六算子串链间隙 | +3.8 /次 | §3.17.1 |

### 4.2 逐项账（按 §3 的**实测** scan 价重算，S1/S2 各付什么已分开）

约束 ② 决定"scan 结果怎么用"：

* **S1**：scan 在 UB → **AIV** 自己拿 UB 索引做 gather（A 常驻 UB）。无发布、无同步，实测 **+1.182 µs/次**。
* **S2**：scan 在 UB → 发布 GM → **AIC** 读 GM。读的价钱实测 **+0.038 µs/次**，
  但**同块内 AIV 写→AIC 读的可见性没测**（`moe_compact.md` 路线 D：裸 `mte3` 757/784 不过、
  `mte3_drain` 784/784 过）⇒ 这是**正确性**风险，不是 µs 风险。

| 项 | 现状（B 接管） | **设计形态**（gmm1=S1 + 一次扫描 + 发布；gmm2=GM 读） | 若两个 kernel 各扫一次 | 参考：外部 cumsum（题目禁止） |
|---|---:|---:|---:|---:|
| GEMM 段（两投影，专家散落，实测锚） | 21.54 | **21.54** | 21.54 | 21.54 |
| 建表（`moe_table_pos`） | 7.73/8.98 **×2** | **0** | 0 | 0 |
| in-kernel scan（5.82–6.83，§3.3） | — | **5.82–6.83 ×1** | 11.64–13.66 ×2 | — |
| 外部 cumsum 核 | — | 0 | 0 | 2.81 ×1 |
| 动态基址溢价（实测） | — | **1.182（gmm1，S1）+ 0.038（gmm2）** | 1.182 + 1.182 | 0.038 ×2 |
| pad `index_copy_`（A 进 padded 槽） | 0.66 + 0.53 | **0** | 0 | 0 |
| unpad `index_select`（回 compact） | 0.29 + 0.53 | **0** | 0 | 0 |
| 串链间隙 | 3.8 ×2 | **0.25**（只隔一跳；`hc_fuse3.md:20`：图内跳间中位 0、p90 0.25） | 0.25 | 0.25 + 一跳 |
| 路径内开销（真实入口 vs 纯算子） | 2.9 ×2 | 未接线，按 0 记（**待接线验证，最大风险项**） | 同 | 同 |
| **合计 µs/层** | **44.6**（实测） | **28.83–29.84** | 35.79–37.81 | 24.71–25.21 |
| 折算 ms/步（40 层，c=1 口径） | 1.784 | **1.153–1.194** | 1.43–1.51 | 0.99–1.01 |
| 比现状 44.6 省 | — | **0.590–0.631 ms/步（c=1 口径）** | 0.27–0.35 | 0.77–0.79 |
| 比厂商 42.59 省 | — | **0.510–0.551 ms/步（c=1 口径）** | 0.19–0.27 | 0.69–0.71 |

三点要如实说：

1. **in-kernel scan 是真花的钱**（5.82–6.83/层），比外部 cumsum（2.81）贵约 3 µs。
   题目的"不许外部 cumsum 核"这条约束的代价就是 **≈3 µs/层（0.12 ms/步，c=1 口径）**——不是零，但可承受。
2. **gmm1 必须用 S1**（A 进 UB）才能吃自己算出来的 `start`，因此付 +1.182；gmm2 用 GM 读付 +0.038。
   若将来把 S2 的发布+drain 做对（drain 一次 ≈0.25），gmm1 能退回 +0.038，每层再省 1.14。
3. **免 pad 的 count-guarded store 不是唯一出路**（这条让裁决不依赖它）：
   若 §5.3 那个 AIV 竞争最后没解（`sids=1` 走不通），就退回"写 padded 槽 + 事后 `index_select` 还原"，
   即现状那一步 **0.29 + 0.53 = 0.82 µs/层** ⇒ 每层 29.65–30.66，**仍是 go（余量 1.17–1.21×）**。
   pad 的**输入**侧（`index_copy_` 0.66+0.53）仍然省掉，因为动态基址读 compact 行已被实测证成。
4. **"路径内开销 2.9×2"这一格已在 §4.4 拆开**：它是**设备量**（图内口径，host Python 不进 replay），
   老路径与新形态都是 6→3 个设备节点，且**图内每次发射的固定项实测 <0.01 µs**（四个变体的闭合表）
   ⇒ 新形态剩余的 X **≤1.5 µs/层**（点估计 0.07），按 X=0.14 代入即上表。
   只有把它整格按 5.8 补回来（§4.4 的 H3）才会到 34.6–35.6，而 H3 与闭合表矛盾。

**交叉校验（两条独立路径闭合在 0.6 µs 内）**：`moe_compact.md` §3.13 有一个**整链实测**的
**24.06 µs/层**（`pos核 + index_copy_ + gate_up + down`，`E_hit=4`、`start` 由外部给）。
本设计相对它的增减是精确的：**删** pos 1.01 + `index_copy_` 0.66 + unpad 0.32 = **−1.99**；
**加** in-kernel scan 5.82–6.83 + 动态基址 1.22 = **+7.04–8.05**
⇒ 反推 **29.11–30.12 µs/层**，与本账 **28.83–29.84** 差 **0.28–0.56 µs（≤2%）**。
两条路径（"逐项加锚" vs "整链实测做增减"）独立算到同一个数，账是自洽的。

### 4.3 判据对照（三档，先写死）

| 情形 | 每层 | 折算 ms/步（c=1 口径） | 判读 |
|---|---:|---:|---|
| 设计形态，scan 取低端 5.82 | **28.83** | 1.153 | **go**（余量 1.25×） |
| 设计形态，scan 取高端 6.83 | **29.84** | 1.194 | **go**（余量 1.21×） |
| 上面 + 路径内开销整格回来（+5.8） | 34.6–35.6 | 1.38–1.42 | go，但 **§4.4 已把这个假设判为低可信**（图内固定项实测 <0.01 µs） |
| 两个 kernel 各扫一次（各付 S1 的 1.182） | 35.79–37.81 | 1.43–1.51 | 低端 35.79 **过线**（36/35.79=1.006×）、高端 37.81 **越线** ⇒ 打平/不行 |
| 若动态基址没被证成（用 §3.9.4 的 234 µs） | ≫ | ≫ | 判死（已被 §6.2 实测否决） |

⇒ **裁决：`c=1` 条件 go（不写"翻案成功"）。** 每层 28.8–29.8 µs vs 厂商 42.76（同协议）/ 47.83（冷缓存），
≤36 的判据线有 **1.21–1.25×** 余量。"路径内开销"那一格 **X ∈ [0, 5.8] µs/层，未测**
（§4.4 只做到"归因 + 划区间"；原来说的"结构性上界"是恒等式，已撤回）。
X 取 5.8 时总账 **34.63–35.64**，余量只剩 1.01–1.04×。**所以余量不厚，§5.2 的下界臂必须先跑、门槛写死。**

---

### 4.4 「路径内开销 2.9 µs/次」的拆解（全离线，不新增设备实验）

这一格是唯一可能翻盘的项（§4.3 第 3 行）。先把它的**性质**定死，再逐项归因，最后给上界。

#### 4.4.1 性质一：它是**设备量**，不是 host 量

产出 2.9 那次用的口径是 `_per_call_graph`：把 `f()` 捕获进 `NPUGraph` 再 `replay()`，
取 `(T(20)−T(1))/19`（`tools/moe_compact_takeover_check.py:113-131`）。**replay 不执行 Python**
⇒ `_per_call_guard` 的属性/dtype 检查、`_state["calls"] += 1`、`_kernels.get(key)`、
`_log` 全部不进这个数。所以"Python dispatch 慢"这一类解释**可以整体排除**，
2.9 µs 只能来自三处：①设备节点数不同；②某个节点内部更贵；③两次测量不在同一窗口。

#### 4.4.2 节点数：一样多，所以 ① 不成立

老路径每次 `apply_gmm1` 的设备节点恰好 6 个，逐个对得上（`research/src/tileinfer/integrations/moe_compact.py:326-336`）：

| # | 节点 | 来源行 |
|---:|---|---|
| 1 | `group_list.to(torch.int32)`（1 KiB cast） | `:328`（经 `_fill_table`） |
| 2 | `moe_table_pos` 核 | `:328` |
| 3 | `xp.index_copy_` | `:329` |
| 4 | `gate_up` 核 | `:334` |
| 5 | `src[:rows].copy_(pos[:rows])` | `:352`（经 `_unpad`） |
| 6 | `padded.index_select` | `:353` |

"六算子串成链 = 20.39"与"真实 23.29"**是同一批 6 个节点** ⇒ 节点数不是原因，
只能是 ②（某节点更贵）或 ③（窗口差）。

#### 4.4.3 这一张是**恒等式**，不是测量（我原来叫它"结构性上界"，是错的）

用今天四个变体的原始 T(1)/T(20) 反解"地板 F + 每次 p"：`T(1) = F + p`、`T(20) = F + 20p`。

| 变体 | T(1) | T(20) | `p`（=per_call） | 反解 `F` | `F + 20p` | 残差 |
|---|---:|---:|---:|---:|---:|---:|
| `padded` | 19.77 | 111.70 | 4.839 | 14.93 | 111.71 | **+0.01** |
| `dyn_read` | 19.30 | 111.97 | 4.877 | 14.42 | 111.96 | **−0.01** |
| `compact1` | 19.84 | 116.26 | 5.075 | 14.77 | 116.27 | **+0.01** |
| `ub_gath` | 19.80 | 134.20 | 6.021 | 13.78 | 134.20 | **0.00** |

**这张表证明不了任何东西（评审订正，我接受）。** `T(1)=F+p`、`T(20)=F+20p` 是两点解两个未知数，
`F+20p ≡ T(20)` **恒成立**，残差必然 0——不管存不存在固定项。所以它**不能**否掉"每次调用付 2.9"，
也不能支撑"结构性上界"这个说法（该说法已撤回）。

要让它从恒等式变成测量，唯一做法是**加点做共线检验**：N=5、N=10 与 (1,20) 三点若不共线，
偏离量才是固定项的证据。本轮 bench 只有 T(1)/T(20) 两点，**没有 N=5/10 ⇒ 这一步没做**。

⇒ **X ∈ [0, 5.8] µs/层，G0 未测。** 这是全文唯一可能翻盘的一格。
（唯一还能说的是：那 6.5–7 µs 的"发射地板"是 **eager/单发**口径的量，不进入图内差分——
但这也只是提示，不是证明。）

#### 4.4.4 于是 2.9 只能绑在**被删掉的 5 个胶水算子**上（或窗口差）

新形态每层/每投影的设备节点只剩 **3 个**：1 次 cast（`group_list` 256→int32，实测 **0.017 µs**，
`moe_compact.md` §3.17.1）+ gmm1（含 scan）+ gmm2；外加 gmm1 里 1 次 **256 int32 = 1 KiB 的 UB→GM 发布**，
与同尺寸 cast 同量级 ⇒ **≤0.05 µs**（按 §2 的 DMA 账，1 KiB 搬运在 0.02–0.05 区间）。

| 归因假设 | 每层多付 | 依据 | 可信度 |
|---|---:|---|---|
| H1 绑在 5 个胶水算子上（已删） | **≈0** | §4.4.2/§4.4.3；新形态没有这些节点 | 高 |
| H2 按胶水节点数线性外推 | 2.9 × 2/6 = **0.97** | 6→2 个胶水节点 | 中（无机制支撑，只是比例） |
| H3 是"每次 hook 调用"的固定成本 | 2.9 × 2 = **5.80** | 与 §4.4.3 的"图内固定项=0"**矛盾** | **低**（若无其他机制，应判不成立） |

⇒ **X（每层）= 0.07–1.0 µs，点估计 0.07**；H3 的 5.8 只在"存在一个我在源码里没找到的图内固定项"时成立，
而 §4.4.3 的闭合表已经把这种固定项压在 0.01 µs。

#### 4.4.5 按父代理的三档判据代入

| X（每层） | 每层合计 | ms/步（c=1 口径） | 余量 | 判读 |
|---:|---:|---:|---:|---|
| 0.14（点估计 ×2） | 28.97–29.98 | 1.159–1.199 | **1.20–1.24×** | **维持 go** |
| 2.0（H2 悲观） | 30.83–31.84 | 1.233–1.274 | **1.13×** | **维持 go** |
| 3.0（H2 × 最坏） | 31.83–32.84 | 1.273–1.314 | 1.10× | 维持 go（贴线） |
| 5.8（H3） | 34.63–35.64 | 1.385–1.426 | 1.01–1.04× | 仍 go，但脆弱 |

⇒ **X 未定界，区间 [0, 5.8] µs/层**：X≤1.5 时 28.97–29.98（余量 1.20–1.24×）；X=5.8 时 34.63–35.64（1.01–1.04×）。
按父代理判据：X≤1.5 ⇒ 维持 go；**(1.5,2.9] ⇒ 条件 go；无法定界 ⇒ 接线臂先测这一个数**。
**本轮属于第三种：未测** ⇒ 总账区间写 **28.83–35.64**，不写 28.83–29.84。

#### 4.4.6 仓内查不到的部分（如实写）

- 产出 20.39/23.29 的**六算子对照脚本没有留档**：`grep -rln "index_copy_" .work/ tools/ benchmarks/`
  只命中 vendor 树与无关文件，命中不到那支脚本 ⇒ **2.9 无法再拆到具体算子上**，
  上面只能是"结构性归因 + 上界"，不是"逐算子实测归因"。
- "每 VF 块 0.45 µs"仍是拟合而非机制（§3.3 末），所以 H2 的比例外推也只是外推。
- ⇒ **G0 门（§7.5）必须先把 X 实测出来**，判据 X ≤ 1.5；测出来 >1.5 则本方案降级为
  "条件 go：先消掉 X 的一半再谈"。

---

## 5 实现骨架（若 go）与证伪下界臂

### 5.1 两个 kernel：一次扫描（gmm1）+ 一次 GM 读（gmm2）

两个投影的 S1 骨架**都离线 lower 过了**（`down`: `.work/ub_gather/skel2.py` 的 `aiv_ub_index`，147 行；
`gate_up`: `.work/ub_gather/skel_gate_up.py`，191 行、`nd2nz_scatter` ×1、`asc_copy_ub2l1` ×1、
`asc_copy_gm2l1_nd2nz` ×2（只有权重）、`fill_l1 = 0`、`inter-sync = 0`）。

```
# gmm1 (gate_up + SwiGLU, 输出 [R, 2I]) —— A 常驻 UB（§2.3：BK=512 ⇒ 157 KiB）
T.Kernel(28) as bx:
  # 段 0  AIV/PIPE_V：1 DMA + 8 轮 Hillis-Steele（1 VF 块/轮 + 1 屏障/轮，双缓冲 ping-pong）
  T.copy(GroupList[0:E], g_ub)                      # PIPE_MTE2, 1 KiB
  scan -> p_ub                                       # 实测 5.82–6.83 µs（§3.2）
  if bx == 0: T.copy(p_ub[0:E], StartGM[0:E])        # 发布给 gmm2（跨 kernel，安全）
  # 段 1  AIV 发 UB->L1（S1，+1.182）；AIC 发 L0/GEMM/FIX
  for it in serial(ROUNDS):
      T.copy(a_ub[clamp(p_ub[t],0,R-BM) : +BM, k0:k0+BK], a_l1)   # nd2nz_scatter + ub2l1（2×AIV）
      T.copy(W1[t, n0:n0+BN, k0:k0+BK], wg_l1)                     # MTE2（AIC）
      ... gemm x2（gate/up，BK 累积到 fp32 L0C）...
      T.copy(acc, o_ub_full)                          # FIX，全 M（DUAL_DST_DISABLE）
      VF: cast bf16                                   # PIPE_V
      T.copy(o_cast[0:min(cnt,BM)], Y[clamp(p_ub[t]):+min(cnt,BM), n0:n0+BN])   # MTE3

# gmm2 (down, 输出 [R, 2048]) —— A 不进 UB，索引直接读 GM（实测 +0.038）
T.Kernel(28) as bx:
  for it in serial(ROUNDS):
      T.copy(X[clamp(StartGM[t],0,R-BM) : +BM, 0:BK], a_l1)   # MTE2（AIC），1 条 nd2nz
      ... 同上 GEMM/store ...
```

**barrier 数量**：段 0 内 8 道（scan 的每轮 1 道，实测已含在 5.82–6.83 里）；
**grid barrier 0 道**；两次发射之间只有 kernel 边界。
**pipe 分工**：`PIPE_MTE2`（权重 / A 的 GM→UB 或 GM→L1）、`PIPE_V`（scan + cast + scatter）、
`PIPE_MTE1`（L1→L0）、`PIPE_M`（cube）、`PIPE_FIX`（L0C→UB）、`PIPE_MTE3`（UB→GM）。

**为什么 gmm1 不能也用 GM 索引**：它自己的 `start[]` 是**同 kernel 内**算出来的，
要放进 GM 就得走 S2 的"发布 + drain"，而那条的可见性**没测**（§4.2 第 2 点）。
所以 gmm1 付 S1 的 +1.182，gmm2 吃 +0.038。若将来把 S2 的 drain 做对，gmm1 可退回 +0.038（每层省 1.14）。

### 5.2 证伪下界臂（先做最便宜的退化版，门槛写死）

**只做 `down`（gmm2）+ 一次外部 host cumsum 喂 `start`**（这样第一臂不需要 scan，纯测几何与接线），
rows=8、BM=16、BN=64、8 专家、1 个 wave：

| 门 | 判据 | 若不过 |
|---|---:|---|
| G1 逐位 | 与厂商 `npu_grouped_matmul`（同输入、`group_list_type=1`）**`max|d| = 0`** | 停（§3.16 已证过该性质，不过就是接线错） |
| G2 单核耗时 | `(T20−T1)/19 ≤ 6 µs`（现状 down 7.08，§3.11） | 停 |
| G3 图捕获 | 整层 2 次发射在单片 `NPUGraph` 里捕获、replay 无 host 回读 | 停（§3.12.1 老坑） |
| G4 scan 正确 | 第二臂：`p_ub` 与 host 不含自身前缀和**逐位相同** | 停（scan 错 = 静默算错） |
| G5 scan 价格 | 第二臂：scan 段 ≤ 7 µs（实测 Hillis-Steele 5.82–6.83） | 停；>7 就先做更便宜的 scan 再谈 |

G2 的 6 µs = "比现状 7.08 还快一点"：A tile 从 32 行缩到 16 行、store 从 2 次 dual 合成 1 次，
这一档不该是勉强通过。G5 是我这轮新加的：scan 已实测 5.82–6.83，若实现里超过 7 µs，
说明形态退化了（比如退化成 §3.4 那个 20.34 µs 的写法）。

### 5.3 顺手解掉的三条集成坑（`moe_compact.md` §3.10.1 记的）

| 坑 | 旧形态为什么踩 | 新形态为什么不会 |
|---|---|---|
| 输出缓冲要比 `R` 多留 `block_m-1` 行（否则越界写别人的内存，静默错） | `dual_copy` 一次恒定写 `block_m` 行 | store 是**一次 DMA、burst 数 = `min(cnt,BM)`、首行 = `start`**，不多写一行 |
| `T.If` 包在 tile body 里 ⇒ `dual_copy requires a subcore-uniform control path` | 控制流随 AIV 分化 | 新形态的 guard 只依赖 `block_idx`/`it`（**subcore-uniform**，探针里四个变体都 lower 过）；store 不用 `dual_copy` |
| NZ 权重的 `T.copy` 会读错（安装条件 `enable_fused_mc2=false`） | 与 pad 无关 | **不变** |

**但这一条没解掉（本轮实测发现）**：上面那个 count-guarded store 需要**单 AIV 收尾**。
`asc_copy_l0c2ub(..., DUAL_DST_DISABLE)` 只写**一个** AIV 的 UB（`enum.h:129`），
而 AIV 段里两个 sub-core 跑同一段收尾代码 ⇒ 另一个 AIV 拿**上一轮**的 UB 去 store，两个 AIV 抢同一段 GM。
`sub_blockid=0` **不改变产物**（改前改后都是 134 行、AIV 段无 sid 分支）。正解是
`T.MixedKernel(GRID, sids=1)`（`tilelang/ascend/language/kernel.py:191`：
"`sids=1` restricts the vector body to sub-core 0"），要把 tile 体写成显式 `T.Cube()`/`T.Vector()` 两段。
**本轮没做**（不影响判据，§6.2 只对它记"未通过"）。

## 6 设备实验（唯一一个）：动态基址的价

### 6.1 探针与协议

`.work/qwen4/probes/moe_ub_gather_probe.py`（跑的时候在 `benchmarks/probes/`），四个变体同 grid / 同 payload / 同 GEMM，只动地址：

| 变体 | A 的来源 | 输出目标 | 问的是 |
|---|---|---|---|
| `padded` | padded 行，`tile*BM` | padded 槽 | 对照（= 今天的核） |
| `dyn_read` | compact 行，`clamp(RowStart[tile])` | padded 槽 | **读**的动态价 |
| `compact1` | compact 行，同上 | compact 行，**count-guarded** | 免 pad 的完整形态 |
| `ub_gath` | **UB 常驻** + UB→L1 动态 | padded 槽 | 题目问的那条路 |

计时用图内协议 `(T(20)−T(1))/19`：每个 graph 里只有 1 个 kernel 节点，所以
6.5–7 µs 的发射地板与 ~19 µs 的单节点 replay 开销一起被差分掉
（`tools/moe_compact_takeover_check.py:113` 的同一口径）。
正确性：非均匀行数 `cnt=[1,2,1,3,1,1,2,1]`（既能抓"基址错位"，也能抓"stale"），
逐 tile 与 padded 对照做 **bitwise** 比较（`torch.equal` + int16 位比较）。

**盲预测（跑之前写死，便于事后对照）**，由 §1.2 的指令级同一性推出：

| 变体 | 预测（相对 `padded`） | 理由 | 实测 | 中/否 |
|---|---|---|---|---|
| `dyn_read` | **±0.15 µs**（同价） | CCE 逐指令相同，只多 2 条标量 op/项 | **+0.038** | **中** |
| `compact1` | **−0.3 到 −1.0 µs**（更便宜） | store 1 次 DMA 而非 2 次；A tile 16 行而非 32 行 | +0.236 且**数据错** | **否** |
| `ub_gath` | **±2 µs**（互相抵消） | 省 2 MiB HBM 读（A 已在 UB），但 scatter 与 ub2l1 各 2 份 | **+1.182** | **中** |

`compact1` 预测错的教训：我以为"少一次 DMA ⇒ 更便宜"，但 `DUAL_DST_DISABLE` 让收尾只能落在
一个 AIV 上，两个 AIV 又都在跑同一段收尾代码 ⇒ 它既没省下 DMA，还多了一次全 AIV 的竞争写。
**"指令更少"不等于"更快"，尤其当正确性已经破了的时候。**

### 6.2 结果（2026-12-10 19:53 与 19:58 两次，cards [0,1] 独占，共 51 秒）

`artifacts/ub_gather_1210/{bench,check2,scan}.json`。`(T20−T1)/19`，µs/kernel-launch；
payload = `down` 形状（256 个工作项 / 28 块 / 10 轮）：

| 变体 | µs/次 | vs `padded` | 对 host fp32 参考 | **对 `padded` 逐位** |
|---|---:|---:|---|---|
| `padded`（对照 = 今天的核） | **4.839** | — | ✅ 8/8 tile | — |
| `dyn_read`（GM 索引 + 内联 clamp） | **4.877** | **+0.038（+0.8%）** | ✅ 8/8 | ✅ **24,576/24,576 全对** |
| `compact1`（compact 进/出 + count-guarded store） | 5.075 | +0.236 | ❌ | ❌（6144/24576） |
| `ub_gath`（A 常驻 UB + AIV 侧 gather） | **6.021** | **+1.182（+24%）** | ✅ 8/8 | ✅ **24,576/24,576 全对** |

原始 T(1)/T(20)：19.77/111.70、19.30/111.97、19.84/116.26、19.80/134.20。
**T(1) 四个变体都是 ~19.8 µs**——单次发射（含 replay）的地板远大于核本身，
差值协议才把这 0.038 µs 显出来，这正是 §3.18 讲的"三种计时谎言"里最贵的一种。
（第一次跑时我把逐位对照的切片下标写错了：padded 槽的变体应当取 `t*BM`，我取了 `s`。
第二次跑修正后才是上表的 ✅；这也说明"逐位相同"这个结论是**修正后重测**得到的，不是一次就中。）

**三条结论**

1. **动态基址是免费的：+0.038 µs/次（+0.8%），并且逐位相同。** 与 §1.2 的指令级预测
   （CCE 逐指令相同、只换指针表达式）完全一致。§3.9.4 的 234 µs 因此可以确定地归因到
   **`asc_fill_l1` + `if` + 运行期 row count**，不是"来自显存"本身。
   ⇒ **Δ_gm = 0.038**，这是整个判据的唯一未知量，现在有了实测值。
2. **UB 常驻 + AIV gather = +1.182 µs/次（+24%），也逐位相同。** 能吃 UB 里的索引，
   但比 GM 索引贵 **31 倍**；绝对值仍可承受（每层 +2.36 µs），所以它是"in-kernel scan
   想直接喂 DMA"时的合法退路——§4.2 的设计形态就是"gmm1 用这条、gmm2 用 GM 读"。
3. **`compact1`（免 pad 的 count-guarded store）没做对，根因已定位**：
   `asc_copy_l0c2ub(..., DUAL_DST_DISABLE)`（`asc_dual_dst_mode` 0，`enum.h:129`）只写**一个** AIV 的 UB；
   而 AIV 段里两个 sub-core 跑**同一段**收尾代码（`compact1.cce` 的 AIV 段无 `if (sid == 0)`）
   ⇒ 另一个 AIV 拿**上一轮**的 UB 转 bf16 再 store，两个 AIV 抢同一段 GM。
   `sub_blockid=0` 不改变产物（改前改后都是 134 行、AIV 段无 sid 分支）。
   正解是 `T.MixedKernel(GRID, sids=1)`（`kernel.py:191`），要把 tile 体写成显式
   `T.Cube()`/`T.Vector()` 两段——**本轮没做**。所以本轮**不宣称**该 store 有实测性能：
   5.075 µs 是"数据错的那一版"的耗时，不作结论；§5.2 的 G 门用 S1 形态（A 常驻 + 发布）绕过它。

### 6.3 裁决（把实测代进 §4.2）

| 情形 | 每层 µs | ms/步（c=1 口径） | 判读 |
|---|---:|---:|---|
| 设计形态，scan 低端 5.82 | **28.83** | 1.153 | **go**（余量 1.25×） |
| 设计形态，scan 高端 6.83 | **29.84** | 1.194 | **go**（余量 1.21×） |
| 再加"路径内开销"整格悲观回来（+5.8） | 34.6–35.6 | 1.38–1.42 | go（1.01–1.04×，脆弱）；§4.4 已判此假设低可信 |
| 参照：两个 kernel 各扫一次（各付 S1 的 1.182） | 35.79–37.81 | 1.43–1.51 | 低端 35.79 **过线**、高端 37.81 **越线** ⇒ 打平/不行 |
| 兜底：count-guarded store 做不出来，退回 padded 输出 + `index_select`（+0.82） | 29.65–30.66 | 1.19–1.23 | **go**（1.17–1.21×） |

**对比口径要说清**：题目给的"现状 44.6"是**合并建表（每层两次）**那个变体；本仓 §3.17.2 里
已经测到的**最好**变体是 **35.9**（`cumsum+pos` 每层一次）。所以两个参照都给：

| 参照 | 每层 | 新方案省 | 省（ms/步，40 层，c=1 口径） |
|---|---:|---:|---:|
| 厂商 42.59 | 42.59 | 12.75–13.76 | 0.510–0.551 |
| 现状（合并建表）44.6 | 44.6 | 14.76–15.77 | 0.590–0.631 |
| 本仓最好变体 35.9 | 35.9 | **6.06–7.07** | **0.242–0.283** |

⇒ **裁决：`R=8 / c=1` 条件 go**（**"翻案成功"这四个字撤销**），每层 28.83–29.84 µs vs 厂商 **42.76**（图内同协议，`moe_compact.md:854`）。

**收益按区间两端各算一次**（不取上端）：
`(42.76−29.84)×40 = 0.517` ~ `(47.83−28.83)×40 = 0.760`
⇒ **0.52–0.76 ms/步（c=1 口径）**；TPOT **−4.7%～−5.0%（下界口径）**、−6.5%～−6.8%（含冷缓存的上界）。
**判据用下界 0.52，0.52 > 0.45 ⇒ 过。**（0.45 = 立项判据，见 `development-rules.md` §0.3.1；下界比较是保守用法。）

**翻案的支点（免 pad 的 compact 双 GEMM）成立，但收益幅度从 −6.5% 修正为 −4.7%～5.0%，
且 X 未被证明，总账 28.83–35.64。**
判据线 ≤36 有 **1.21–1.25×** 余量（相对本仓最好的 35.9 也有 1.20–1.24×）。

**为什么这个 go 在 c=16 上无效（两条理由，第二条是决定性的）**：

1. **每 tile 固定成本摊不动**。本方案的工作项是 `(命中专家, n-tile)`，一个 tile 固定 `BM=16` 行；
   M=128（16 token × top_k 8）时有 **≈101 个不同专家、平均 1.27 行/专家** ⇒ 约 `101×32` 个 tile，
   每个 tile 的 GEMM 只有 **~1.5 µs**，而每 tile 的固定成本是 21 µs 级（`MIN`/地址/同步/流水填充），
   **16× 的 M 浪费**。厂商相反：**一个 launch 摊 256 组**，`M=8 → M=128` 只涨 12%
   （47.83 → 53.55 µs），正是 `bottleneck-20261210.md` §3.2 的"97% 固定项"结构。
2. **band 门按设计就拦**：`moe_down.py:284` `if s <= 0 or s > BAND_WIDE_S(=8): return None`
   ⇒ 生产 c=16 的每一步（rows=128）都判回厂商，`ours_calls` 必为 0。c=16 不是"慢"，是**永不生效**。

工作点从 R=8 一挪到 R=16 就是打平、R=32 起判死（**§0.0 的四行表，必读**）。
剩下的三件事**都不是性能假设**：①"路径内开销"已拆到 X ≤ 1.5（§4.4），但要 **G0 门实测确认**；
②count-guarded store 要用 `sids=1` 才正确（§5.3）；③还没接线（§7 是设计，不是实现）。

---

## 7 接线设计（只设计，不实现、不碰设备）

### 7.1 接哪个缝：复用 `qwen4_moe_down`，把语句替换从 1 处扩到 2 处

现有 `P3` 的做法是**语句级源码替换**，不是 monkeypatch 整个方法：在
`AscendUnquantizedFusedMoEMethod.apply_gmm2` 里把 `torch_npu.npu_grouped_matmul(...)[0]`
那一句换成 `hidden_states = _tileinfer_moe_down_gmm2(...)`，锚点出现次数必须恰好 1，
否则 `install()` 报错不装（`tileinfer/bridge/qwen4_moe_down.py:39-42`、`:66-101`、`:107-125`）。
外面再包一层 `torch.library.custom_op` + `register_fake`，让 dynamo 只看到一个不透明节点
（`tileinfer/bridge/qwen4_moe_down.py:169-176`）。

新形态**照抄这套**，只把锚点从 1 个扩到 2 个：

| 投影 | vendor 调用点 | 替换成 | 备注 |
|---|---|---|---|
| gate_up | `routed_experts.py:231`（`apply_gmm1`） | `_tileinfer_moe_gate_up(x, w1, group_list)` | **新增**；今天没被接管（`docs/archive-index.md`（原 `bottleneck-20261210.md:206`）） |
| down | `routed_experts.py:294`（`apply_gmm2`） | `_tileinfer_moe_down(x, w2, group_list)` | 已有 |

**为什么仍放在一个 provider 里**（而不是新开一个 `moe_gate_up`）：两个 GEMM 共享**同一份 workspace**
和**同一张 `start[]`**（§3.3 的硬约束：gmm1 算一次、gmm2 读）。拆成两个 provider 就会出现
"一个装上、一个没装"的半接管状态，而那正是 **数值错误**（§7.3）。同一个模块才能保证成对。

**为什么不用整方法 monkeypatch**（`research/.../moe_compact.py` 的老做法）：
`apply_gmm1/2` 的尾部带着 MoE-LoRA 记账（`self._lora_routing = None`），整方法复制会在 vendor 升级时静默漂移；
语句替换 + 锚点唯一性断言是"升级就报错"而不是"升错就错算"。

### 7.2 plan / `plan_id`：**不动 manifest**，用测试 plan JSON 注入

今天的事实链：

1. `Capability.MOE_DOWN = "moe.down"`（`tileinfer/contracts/capabilities.py:53`），
   candidate `tileinfer.qwen4_moe_down` 声明齐全（`tileinfer/providers/candidates.py:112-140`，
   `graph_safe=True`、`install_actions=(InstallAction("vendor_patch", hook="qwen4_moe_down"),)`）。
2. 但 `manifests/qwen4.py:86-100` 的 `required_capabilities` **没有 `MOE_DOWN`**
   （10 项：ATTENTION_FULL/ATTENTION_LINEAR/MOE_ROUTED/NORM_RMS/ROTARY/SAMPLING_TOPK/
   STATE_LINEAR/QUANT_VERIFY/HC_MIX/STEP_PREP_QSA）⇒ **plan builder 产生不了这条选择**
   ⇒ `impl_table` 的 `vendor_patch` 永不触发 ⇒ `TILEINFER_QWEN4_MOE_DOWN=1` 在服务里是**死的**
   （已实测过：起服务 51/51、请求正常，但 `moe_down` 块是空的，`.work/qwen4/design/CAMPAIGN_final.md:15`）。
3. 有效的先例是**测试 plan**（本轮把两份 plan 都读了，数字是现成的）：

| plan 文件 | `plan_id` | 选择数 | 多出来的那条 | 实测效果 |
|---|---|---:|---|---|
| `.work/qwen4/raw/C2_serve.plan.json`（默认） | **`56d941de3af8102f`** | 9 | — | 基线 |
| `.work/qwen4/design/raw/CAMPAIGN_final_moedown.plan.json`（测试） | **`d32a156a8c65d1ec`** | **10** | `moe.down → tileinfer.qwen4_moe_down` | `ours_calls=159`、P3 TPOT **11.1164 → 10.8996 ms（−0.2168，−1.95%）**、图 **51/51 + 51/51**（`CAMPAIGN_final.md` §0） |

那份测试 plan 的 `selections[moe.down].reason` 自己就把缺口写清楚了（原文）：
"*explicit bring-up for the final campaign: the CLI cannot emit a moe.down selection
(moe.down is not a required capability of the qwen4 manifest), so this test-only plan adds it
to reach the vendor_patch hook*"。两份 plan 都是 `servable: False`（测试用途，不进生产决策）。

⇒ **决定：接线臂走测试 plan JSON，不改 manifest。**

| 选项 | 默认 plan | `plan_id` | c=1 端到端表影响 | 判定 |
|---|---|---|---|---|
| **A（采用）** `TILEINFER_PLAN=<测试 plan>`，多一条 `moe.down` | 不动（仍 9 选择） | 生产仍 `56d941de3af8102f`；**该臂是 `d32a156a8c65d1ec`** | 表里给该臂**单列 plan_id + 文件路径**；与基线同表相比必须注明"plan 不同" | ✅ 先做 |
| B 把 `MOE_DOWN` 加进 `required_capabilities` | 9 → 10 | **默认 plan 的 id 必变**（上面两张表就是证据：多一条选择 ⇒ 换 id） | 所有历史臂不可比，FULL 51/51 基线要重钉 | ❌ 裁决之后再单独一步 |

**表注（表名不改，口径由行首承担）**：

```
端到端表
说明：本表同时含 c=1 验收行（预期的收益）与 c=16 阴性对照行（预期 ours_calls=0）
```

⇒ **c=1 端到端表要记的口径**：基线行 `plan=56d941de3af8102f`；试验行
`plan=d32a156a8c65d1ec（+moe.down）`。**两行的 plan_id 不同是设计如此**，不是污染；
但因此**不能用"同 plan_id"去校验两行同源**，要改用"同镜像 + 同卡 + 同 prompt 集 + 同 `max_cudagraph_capture_size`"
（`CAMPAIGN_final.md:5-6`）。

### 7.3 零配置回退：**成对 fail-closed**，单调用内 fail-open

分两层，各自由现有机制承担：

* **安装层（静态）**：env 不置 ⇒ 一个方法对象都不换 ⇒ 与厂商逐位相同（构造性，不是测出来的）。
  `moe_down.available()` 失败、锚点不是恰好 1 个、vendor 升级改了源码 ⇒ `install()` 返回
  `{"installed": False, ...}`，vendor 原样（`tileinfer/bridge/qwen4_moe_down.py:186-210`）。
* **调用层（动态）**：`plan()` 是纯静态判据（shape/dtype/contiguity/device，**不读任何设备值**），
  返回 `None` 就 `_delegate()` 给厂商（`tileinfer/providers/capability/moe_down.py:275-303`、`:437-500`）。

**新形态引入的一条新约束（必须写进实现）**：因为 gmm2 要读 gmm1 发布的 `start[]`，
所以**两个 hook 必须"一起接管或一起退回"**：

| 情形 | 允许吗 | 原因 |
|---|---|---|
| gmm1 接管、gmm2 接管 | ✅ | 正常 |
| gmm1 接管、gmm2 退回 vendor | ✅ | vendor gmm2 不需要 `start[]`；下一层 gmm1 会重写 |
| **gmm1 退回、gmm2 接管** | ❌ **静默算错** | gmm2 会读到上一层的 `start[]`（stale），且形状对得上、不报错 |

实现方式：`_state["pair_active"]` 由**每层的第一个调用（gmm1）**置位/清位，gmm2 只认这个标志
（不看自己的 `plan()` 结果）；一旦 gmm1 因任何理由退回，gmm2 必须同步退回。
`retire()`（`moe_down.py:521`）一旦触发就是**进程级成对退休**，不是单投影退休。
⇒ 这是 **fail-closed（成对）**，因为"错算不报错"比"慢"贵得多；单次调用内的异常仍是 fail-open
（当场退回 vendor，输出仍是厂商语义）。

### 7.4 图捕获：捕获期与重放期各自怎么满足"每层只算一次"

硬约束回顾：`start[]` 每层只算一次（§3.3），gmm1 算、gmm2 读。

**先把"上一轮为什么死"记准**（两件事常被混成一件，其实不是）：
①**它根本没进服务**——开关 `TILEINFER_QWEN4_MOE_DOWN` 在 plan 里没有选择，所以
`install()` 从未被调用（`CAMPAIGN_final.md:15`，与 §7.2 同一条）；②**图捕获的硬阻塞**是
`pos` 的构造方式会把 repeats 读回主机（`LocalScalarDenseNpu … stream is captured`，
`moe_compact.md:829`）。本设计两条都不碰：`start[]` 由**图内设备节点**产出（不是 host 常量），
而接线走已有的测试 plan（§7.2 选项 A）。

| 阶段 | 要求 | 本设计怎么满足 | 反例（上一轮为什么死） |
|---|---|---|---|
| **捕获期** | 图里只能有**设备**节点；不许 host 读回、不许 `.item()`、不许数据相关分支 | scan 与发布都是设备节点；`plan()` 的判据全是静态 Python 属性（`moe_down.py:275-303` 的写法），不进图 | route B 用 `repeat_interleave(arange(E), cnt)` 造 `pos` ⇒ **捕获直接报错** `LocalScalarDenseNpu … stream is captured`（它把 repeats 读回主机，`moe_compact.md:829`） |
| **捕获期** | workspace 必须在**捕获前**分配好 | `prewarm()` 在模型 warmup 里就建好 workspace 与所有 buffer（老代码已有此约定，`moe_compact.py:377-400`） | 若第一次分配发生在捕获里，图会把那块指针钉住，回放时与后续分配冲突 |
| **捕获期** | 捕获前必须已经**证明**过我们自己 | `probe()` 会做"eager vs kernel"、"capture vs eager"、"replay == eager"三连，失败就 `_CAPTURE_SAFE=False`，此后任何捕获中的调用一律 `fallback_capture` 退回 vendor（`moe_down.py:390-425`、`:489-493`） | — |
| **重放期** | `start[]` 必须跟着**每次回放**的 `group_list` 变，不能是捕获时的常量 | scan 是 gmm1 图内的一个节点，每次 replay 都重新读 `group_list` 重算；发布是一次 UB→GM DMA，也在图内 | 若把 `start` 在 host 侧算好当常量喂进去 ⇒ 换一批 token 就错，且**不报错** |
| **重放期** | 两个 kernel 的顺序必须由**同一 stream** 保证 | gmm1 → gmm2 在同一 stream 上顺序发射；`start[]` 的可见性由 stream 顺序保证，不需要 `mbarrier`/drain | — |
| **整层** | 图数不能变 | 节点数从 12 降到 3（§4.4.4），只会减少；51 bucket 的捕获逻辑不变 | — |

`FULL 51/51 + 51/51`（`enforce_eager=False`、`cudagraph_mode=FULL_AND_PIECEWISE`、
`max_cudagraph_capture_size=512`，`CAMPAIGN_final.md:5-6`）是**必须保持**的验收指标：
新 kernel 不能引进第二个 stream、不能引入捕获失败（`docs/optimization-registry.md:52` 的 51/51 口径）。

### 7.5 G0–G6：命令与门槛（G0/G6 是新增的两层）

| 门 | 命令（离线可跑的标 `[无卡]`） | 判据 | 不过则 |
|---|---|---|---|
| **G0 路径开销 X** | `[无卡]` 复刻 `_per_call_graph`（`tools/moe_compact_takeover_check.py:113`）测新 op 对，与它内部 3 个设备节点之和相比 | **X ≤ 1.5 µs/层** | 降级"条件 go"，先消 X（§4.4） |
| **G1 逐位（单核）** | `moe_compact_takeover_check.py` 同口径，rows=8/16/32 | 与厂商 `npu_grouped_matmul` **`max|d| = 0`** | 停（接线错） |
| **G2 单核耗时** | 同上探针的 `(T20−T1)/19` | `down ≤ 6 µs`；`gate_up ≤ 13 µs`（现状 14.46 含 pad 胶水） | 停 |
| **G3 图捕获** | 同上探针的 capture 段 | capture 成功 **且** replay == eager | 停（§7.4） |
| **G4 scan 逐位** | `.work/qwen4/probes/moe_scan_probe.py --check`（已过的那个变体） | `start[]` 与 host 不含自身前缀和**逐位相同** | 停 |
| **G5 scan 价格** | 同上 `--bench` | scan 段 **≤7 µs**（实测 Hillis-Steele 5.82–6.83） | 停，先做更便宜的 scan |
| **G6 端到端（c=1 验收臂）** | 见下 | **`GroupedMatmulV5` 桶的 ms/步下降（c=1 口径） ≥0.4**，且 logprobs **51/51 逐位**，且 ④ 两项计数 | 停（回退到 §4.3 的兜底形态） |
| **G6N 端到端（c=16 阴性对照）** | 同一套命令但 `--concurrency 16` | **`ours_calls == 0` 且 `fallback_shape == 40/步`**（证明 band 门真的在拦） | 若 `ours_calls > 0` 则是 **band 门失效**（严重 bug，立即停） |

G6 的三条命令（**验收臂 c=1**；c=16 只跑**阴性对照** G6N，断言 `ours_calls==0`）：

```
# 1) 基线臂（与表里既有的 FULL 51/51 同一 plan_id：56d941de3af8102f）
TILEINFER_OPS= TILEINFER_QWEN4_MOE_DOWN=0 TILEINFER_PLAN=<既有 .work/qwen4/raw/C2_serve.plan.json> \
  ./start_qwen4.sh        # 记录 `GroupedMatmulV5` 桶的 ms/步（c=1 口径）+ logprobs 指纹

# 1b) 阴性对照（c=16）：预期 ours_calls==0、fallback_shape==40/步 —— 这不是失败，是 band 门在拦
TILEINFER_QWEN4_MOE_DOWN=1 TILEINFER_PLAN=.work/qwen4/design/raw/CAMPAIGN_final_moedown.plan.json \
  ./start_qwen4.sh --concurrency 16   # 只看 metrics，不看收益

# 2) 试验臂（c=1；测试 plan 里多一条 moe.down，见 §7.2 选项 A；沿用已有的那份即可）
TILEINFER_QWEN4_MOE_DOWN=1 \
  TILEINFER_PLAN=.work/qwen4/design/raw/CAMPAIGN_final_moedown.plan.json \
  ./start_qwen4.sh        # 同一 c、同一 prompt 集；plan_id 记 d32a156a8c65d1ec

# 3) 取数：op_summary 的 `GroupedMatmulV5` 行（不是 `Matmul`）（与 `docs/archive-index.md`（原 `bottleneck-20261210.md`） §4.1 同一算法）
#    先采一个 profiling 窗口（自带 lane 校验与独立时间戳目录）
tools/device_lane.py --cards 2 --wait-min 60 -- bash tools/capture_profile.sh ours
#    再按 op 类型取总时间与被调用次数，除以步数得 ms/步（c=1 口径）
.work/qwen4/venv/bin/python tools/kernel_table.py --trace .work/qwen4/profile/raw/<STAMP> --rank 0 --top 40
```

判据的**四条**硬要求（缺一条就不算过）：

1. **`GroupedMatmulV5` 桶的 ms/步（c=1 口径）下降 ≥0.4**：按 §4.2，整层省 14.8–15.8 µs × 40 层 = 0.59–0.63 ms/步（c=1 口径），
   `GroupedMatmulV5` 桶应当看到同量级的下降；若只降 <0.4，说明胶水没删干净（最可能是 §4.4 的 X）。
   （**`Matmul` ≠ GMM**：709.6 vs 628.0 ms；按 `Matmul` 取数会把一个正确实现判成失败。）
2. **logprobs 51/51 `torch.equal`**：与基线臂逐位相同（口径同 `docs/optimization-registry.md:52`）。
3. **`moe_down`/`moe_gate_up` 两块计数非零**：`ours_calls > 0` 且 `fallback_shape == 0`
   （c=1/c=16 都在 band 内），否则"过了"是假过（P3 那次就是这么被抓出来的，
   `CAMPAIGN_final.md:15`）。
4. **上面两个数必须从 `RUN.json` 的 metrics 实读，不许从"我设了 env"推**（父代理追加）。
   命令：`jq '.providers.moe_down | {ours_calls, fallback_shape, fallback_capture, retired}' RUN.json`
   —— 这是个机械检查，不是判断；`ours_calls == 0` 一律判"开关不可达"而不是"kernel 慢"。
   这一条的来历：`MOE_DOWN` 不在 `required_capabilities` ⇒ CLI 产生不了选择 ⇒
   **声明 ≠ 生效**（§7.2 第 2 条），过去"接了线没效果"就是这么来的。

---

### 7.6 本轮离线已跑到哪（G0 已过；G1–G3 脚本就绪、未上卡）

**G0（无卡，已跑）**：`.work/qwen4/probes/moe_path_overhead_g0.py`，产物
`artifacts/ub_gather_1210/g0.json`。两个离线臂：

| 臂 | 做什么 | 结果 |
|---|---|---|
| `--closure` | 从原始 T(1)/T(20) 反解 `F + 20p` | 残差 **0.00 µs × 4 行**——但这是**恒等式**（两点两未知数），**不构成"无固定项"的证据**；缺 N=5/10 共线检验 |
| `--census` | 静态数老路径的设备节点，新路径按声明列 | 老路径 **6 = 6**（仪器对得上文档 §4.4.2）；新路径 **3**（cast + gmm1 + gmm2，publish 在 gmm1 内） |
| `--time` | 图内差分（新 op 对 − 各节点之和） | **未跑**：需要卡；脚本已实现且**门控**（`TILEINFER_LANE_CARDS` 未设直接跳过，防止误占窗口） |

三条 X 一起给（评审可攻击 H3）：

```
X 点估计          = 0.067 µs/层   (cast 0.017 + publish ≤0.05)
X H2（比例外推）  = 0.967 µs/层   (2.9 × 2/6)
X H3（每次调用固定）= 5.8   µs/层   [**未被否掉**：closure 是恒等式]
⇒ verdict: **X 未定界 ∈ [0, 5.8]**；总账 28.83–35.64；判据要 X≤1.5，**必须由 --time（含 N=5/10 共线检验）实测**
```

**G1–G3（脚本写好了，`--lower` 已过，未上卡）**：`.work/qwen4/probes/moe_pair_probe.py`。
两个 kernel（`gmm1` 发布 `start[]`、`gmm2` 从 GM 读），`--lower` 的 CCE 事实：

| 断言 | CCE 证据（`.work/ub_gather/pair_cce/`） |
|---|---|
| gmm1 的基址来自 UB 且夹在边界内 | `ascend_nd2nz_scatter<16,256,17>` 的源是 `min(max(((__ubuf__ int32_t*)buf_dyn_shmem)[…],0),112)` |
| gmm1 的 publish 只在 block 0 发一次 32 B | `if (block_idx == 0) asc_copy_ub2gm_align(&StartOut[0], …, 1, 32, …)`（两个 AIV 各发一次，幂等） |
| gmm2 的基址由 AIC 直接读 GM | `asc_copy_gm2l1_nd2nz(…, &Xc[(min(max(Start[…],0),112) * 256)], …)`，且 **`fill_l1 = 0`**（没有落进 OOB 补齐） |

G1 的两条断言（**都是逐位**）：①`torch.equal(StartOut, StartIn)`；②用发布表跑 gmm2 与用
host 表跑 gmm2 **逐位相同**（这条抓的就是"stale `start[]` 静默算错"）。G3 = 两次发射捕获进
**同一个** `NPUGraph`、replay 后与 eager 逐位相同。G2 的时间由 `--bench` 报，但**门槛沿用单核探针**
（`down` ≤6 µs / `gate_up` ≤13 µs，已实测 4.877/6.021），不在这里重定。

**没做的**：`--time`、`--check`、`--bench` 三个设备臂全部没跑（父代理把窗口排在 c=1 端到端四窗口
之后）。所以本节**没有**任何新的设备数字。

## 8 复现与产物

探针按口径放在 **`.work/qwen4/probes/`**（跑的时候在 `benchmarks/probes/`，之后按指示迁出）：

| 命令 | 作用 | 要不要卡 |
|---|---|---|
| `.work/qwen4/venv/bin/python .work/qwen4/probes/moe_ub_gather_probe.py --lower` | 四个变体的 CCE 逐指令对照（§1.2 的表就是它的输出） | 不要 |
| `.work/qwen4/venv/bin/python .work/ub_gather/skel2.py` | `aic_ub_index` 报错 / `aiv_ub_index` 通过（§3.1） | 不要 |
| `.work/qwen4/venv/bin/python .work/ub_gather/t11.py` | §1.2 三写法的行数/fill/guard 计数 | 不要 |
| `.work/qwen4/venv/bin/python .work/ub_gather/skel_gate_up.py` | gate_up 的 compact 骨架 lower（§5.1） | 不要 |
| `tools/device_lane.py --cards 2 --exclusive --wait-min 30 -- bash -c '…'` | §6（两次共 51 秒） | 要 |

产物：

- `.work/qwen4/probes/moe_ub_gather_probe.py`、`.work/qwen4/probes/moe_scan_probe.py`（探针）
- `.work/ub_gather/cce2/*.cce` + `lower_facts.json`（四份 CCE，§1.2/§2 的偏移就是它们）
- `.work/ub_gather/cce3/compact1.cce`（`sub_blockid=0` 无效的对照）
- `.work/ub_gather/skel2_aiv.cce`（`nd2nz_scatter` + scan 的实体）
- `artifacts/ub_gather_1210/bench.json`、`check2.json`、`scan.json`（设备实测）

## 9 本轮**没做**的（如实列，避免被当成已做）

1. **count-guarded compact store（免 pad 的"挨着写"）没跑对**：根因已定位到
   `DUAL_DST_DISABLE` 只写一个 AIV，正解 `T.MixedKernel(sids=1)` 需要重写 tile 体，没做（§5.3/§6.2）。
2. **S2 的"发布 + drain"可见性没测**：只在源码层看到编译器会发 `tl::read_gm_bypass_dcache`；
   同块内 AIV 写→AIC 读是否可见**没有设备证据**；而设计形态**并没有绕开这条链**——§5.1 里 gmm2 的 A 拷贝基址正是 gmm1 发布的 `StartGM` ⇒ **跨 kernel 发布-消费是必需条件，且未测**。
3. **路径内开销（2.9 µs/次）只拆到"结构性归因 + 上界"**（§4.4）：性质（设备量）、节点数（一样 6 个）、
   图内固定项（<0.01 µs）三项都定了，但**产出 20.39/23.29 的六算子对照脚本没留档**，
   所以拆不到"具体是哪个算子贵"。新方案按 X ≤ 1.5 记（点估计 0.07），**必须由 G0 门实测确认**。
4. **没有接线**：没改 `routed_experts.py` 的 `apply_gmm1/apply_gmm2`，没有 c=1 端到端图捕获，
   所以"每层 28.8–29.8 µs"是**按实测锚相加**，不是 c=1 端到端实测。
5. **没 git commit**（按纪律，只在阶段结果时提交）；vendor 源码只读、未改。
6. **scan 的"更低形态"没找到**：8 轮/16 VF 块的 0.45 µs/块只是拟合，机制未定位；
   若将来压到 1–2 个 VF 块，每层可再省 3–4 µs（§3.3）。
