# 步账：9.42 ms 里谁在花钱（字节账、平台账、元素级碎片、默认开生效性）

> 合并自 `fixed_cost_audit` / `exec_decomp` / `vs_vendor_profile` / `gate_effectiveness` / `tl_default_on` /
> `element_kernel_waste`（design + notes）/ `radical-redesign` §0（见 `decisions.md` 末表）。
> 口径：c=1 / TP=2 / ISL 1024 / OSL 128 的 O 臂 decode 窗口；**Σdur(12.563) > TPOT(9.420)** 是**两条流**（计算 + HCCL/AICPU）重叠所致
> ⇒ 本文所有 ms/步都是**独占设备时间**，折墙钟须 P10 实测，**不得直接相加**。

## §1 三条必须先钉住的口径

1. **分母**：**9.420 ms** = `summary.json#1/period_ms`（O 臂）；同会话 A/A 差 0.19 % ⇒ 不确定度 ±0.03 ms。
2. **速率 1.22 TB/s 的复核（先算 lm_head）**：权重 `124160×2048×2 B = 508,559,360 B`（+ x 4 KiB + 输出 242.5 KiB = 计账 508,811,776 B）/ 实测 **375.3 µs** = **1.356 TB/s = 名义峰值 1.22 的 1.111×**。
   算术没错，**错的是分母**（registry:829 已记"lm_head 已达名义峰值 108.9 % ⇒ 1.22 偏保守"）⇒ 下界一律用 R=1.22 对各族都保守（真实可达 0.99–1.36）⇒ **gap 是"浪费"的下界**；唯一例外 lm_head（gap 0.90 < 1）。
3. **逐 program 账 ≠ 唯一字节**：单 block MTE2 流率 ≈ **107 GB/s**（68.6 KiB / 0.642 µs）、8 块 874、16 块 **994** ⇒ **L2 命中不改变计价**（限制在 MTE2 发行率）。
   所以"每 program 重读 γ/gate"必须按 issued 计（这就是 stats bug 的物理依据），但 unique 也要报。
   **占用是 56 不是 28**：`aiv_time ≈ 0.97×dur`（无排队）、`aiv_total_cycles/aiv_time ÷ 1.496 GHz = 31.65` 等效核（32 块全驻留）；同一步 56 块的核给 **49.45** ⇒ **AIV 池 ≥56 = 2×28 cube**。`hc_fuse3:22` 的"grid 8/28"只在 c≥2 的 cube 路成立。
4. **三条判据**：**结构性** = issued − unique（重读/多遍/零填，可按 R 折成时间）；**平台性** = 实测 − issued/R（发射、尾波、prologue、标量遍历、占用）；**未建账** = trace 不落 shape 的族，只给 µs/次。

## §2 一步的四个桶（按主表相加；真算术不参与相加，它被搬运遮住）

| 桶 | ms/步 | 占 9.420 | 算式 |
|---|---:|---:|---|
| 必须搬的字节（unique，@1.22 TB/s） | **2.626** | **27.9 %** | 3,203,508,005 B ÷ 1.22e12 × 1e3 |
| 结构性重读（issued − unique） | **0.271** | **2.9 %** | 4,079,616 B × 81 ÷ 1.22e12 × 1e3 |
| 平台性（发射/尾波/prologue/标量） | **4.239** | **45.0 %** | Σ(实测 − issued/R) |
| 未建账（注意力核 + 碎片 + 尾） | **2.501** | **26.6 %** | 1.831 + 0.593 + 0.077 |
| 合计 | **9.635** | 102.3 % | 与 TPOT 差 2.3 %（lm_head 跑在名义峰值之上） |
| （真算术 0.009 ms = 0.1 %） | — | — | （2×566,760×2048 + 1.01e9）÷ 371.71e12 |

**账闭合**：表内 Σ 9.635 = kernel Σ 12.563 − 集合原始行 3.975（`HcclLaunch` 2.731 + body 1.228）**+ 预算口径 1.047**。
把 82 个核名全部点名后，一步的设备时间**不再有缺口**；`vs_vendor_profile` §7 的 1.38 ms 缺口来自"只对了 8 行 + 把已重叠 97.9 % 的 `HcclLaunch` 计入"。

## §3 主表（c=1 一步，127 步/窗）

| 族 | 次/步 | µs/次 | 字节/次（逐 program） | 下界 µs | gap × | 结构/平台 µs/次 |
|---|---:|---:|---:|---:|---|---|
| `hc_mix` down（T=1 向量路，32 program） | 81.0 | 10.65 | **8,405,512**（unique 4,325,896） | 6.89 | **1.55** | 3.34 / 3.76 |
| `hc_mix` up（T=1，32 program） | 81.0 | 5.89 | 4,227,200（unique 4,215,296） | 3.47 | 1.70 | 0.01 / 2.43 |
| `hc_mix` stats（**c≥2 才发射**，T=16） | 79.9 | 6.30 | **1,835,392**（unique 360,832） | 1.50 | **4.19** | 1.20 / 0.30 |
| `hc_combine`（T=1，**1** program） | 80.0 | 2.41 | 36,872 | 0.030 | **80** | 0 / 2.38 |
| MoE GMM `gate_up` | 40.0 | 27.13 | 7,884,308（E_hit 3.74 × 2 MiB） | 6.46 | **4.20** | 0 / 20.7（标量） |
| MoE GMM `down` | 40.0 | 20.43 | 3,958,538（E_hit 3.74 × 1 MiB） | 3.24 | **6.30** | 0 / 17.2（标量） |
| MoE 路由 + shared expert（4 个 dense mm） | 40.0 | 13.65 | 4,216,834 | 3.46 | 3.95 | 0 / 10.2 |
| MoE `init`+`finalize`+`topk` | 40.0 | 7.99 | 19,852 | 0.018 | **491** | 0 / 7.97 |
| qkv GEMM（6144/4608/640，50 次） | 50.0 | 18.22 | 19,412,224 | 15.91 | 1.14 | 0 / 2.31 |
| o_proj GEMM | 40.0 | 9.27 | 8,396,800 | 6.88 | 1.35 | 0 / 2.39 |
| **lm_head** | 1.0 | 375.30 | 508,811,776 | 417.1 | **0.90** | 0 / 0（**超名义峰值**） |
| 其余 dense（10240/32 行） | 31.0 | 4.19 | 1,484,664 | 1.22 | 3.44 | 0 / 2.97 |
| **83 次集合** | 83.0 | 12.62 | **4,096**（AR；c=8 时 32 KiB） | 0.0034 | **3700** | 0 / 12.62（纯延迟） |
| 注意力/线性注意力（18 名） | 384.0 | 4.77 | 未建账 | — | — | 1.831 ms/步 |
| 元素级碎片（33 名） | 332.9 | 1.78 | ≈4 KB（33 个里 4 个有 shape，1.35 MB/步） | — | — | 0.593 |
| mamba/sampling 尾（19 名） | 18.9 | 4.08 | 未建账 | — | — | 0.077 |

**次数出处**：`81` = 10287/127；`80` = 10160/127；`40` = 5080/127；`50` = 30+10+10；`83` = 81 图内 + 2 eager；`242` = 30734/127。
**E_hit=3.74** 来自 `moe_overhead` §N2/N5 与 `moe-dense-probe` §0；校验：mte2 忙 5.72 µs × 1.22 = 6.98 MB ⇒ E_hit ≤ 3.3（差 12 %）。

## §4 逐族判决与可回收量（效率侧，不融合/不重叠/不改结构）

| 族 | 判决 | 数 |
|---|---|---|
| `hc_mix` down | **有 0.36–0.61 ms/步空间** | 789 GB/s = 天花板 1.36 的 58 %（32/56 AIV）；4.08 MB 是 γ/gate/x 复制 |
| `hc_mix` up | **有 0.23 ms/步** | 718 GB/s = 53 %；字节 1:1 无复制，纯速率 |
| `hc_mix` stats | c=1 **0 次发射**；c=16 上**最远（4.19×）** | 5.1× 账已由复核改正；效率侧 1.20×79.9 = 0.096 ms/步（c=16） |
| `hc_combine` | **贴平台地板** | 1 program / 37 KB / 2.41 µs；空核地板 ≈1.0 µs |
| MoE GMM | **离字节下界最远（4.20/6.30×，合计 1.51 ms/步）** | 但 76–84 % 是 256 组**标量遍历**，不是字节 |
| MoE 路由+shared | 3.95× | 其中 40×2.58 µs 是 `[1,2048]→[1,1]` 的标量门（8 KB 载荷）⇒ 平台性 |
| MoE init/final/topk | **贴地板** | 68 K/37 K/2 K，2.41–2.82 µs；**491× 是比值假象** |
| qkv / o_proj | **贴天花板** | 1066 / 905 GB/s；gap 1.14/1.35 与 1.10–1.36 可达带宽同量级 |
| lm_head | **在名义峰值之上**（1.356 TB/s = 111 %）⇒ 0 空间 | "减半"只值 0.19 ms |
| 83 次集合 | **纯延迟** | 4 KiB / 12.62 µs = **0.32 GB/s = 峰值 0.027 %**；字节下界 3.4 ns 无意义 |
| 注意力核 / 碎片 | 未建账 | 碎片 333 次×1.78 µs 里可查的 4 个名字只搬 1.35 MB/步 ⇒ **≥99.8 % 是发射成本** |

**排名（效率可回收）**：① `hc_mix` down/up 在 T=1 走非 split-K 向量路，grid = n_out = 32、只占 56 AIV 的 57 %，每 program 读全量 γ(32 KiB)+gate(64 KiB)+x(16 KiB)；
  改法 = 把 c≥2 已有的 `part[KS,T,RANK]` 扩到 T=1（K 切片让每 program 只读自己那段，消掉 4.08 MB，grid 抬到 ≥56）。上界：只换速率 **0.59**；连复制一起去掉 **0.84 ms/步**。**这是 tiling 不是融合**，一次 KS 常量 A/B 可判。
② 元素级碎片 333 次/步 = **0.593 ms/步**：`aclnnInplaceZero` 42 次（0.081 ms/步，零填后即被全覆写 = 死写）、`InplaceCopy/Cast` 43 次（0.050，同 dtype 拷贝可消）⇒ 上界 0.59，**可机械验证 ≥0.13**。
③ stats 的 γ/gate 重读只在 c≥2（0.096 ms/步），真正值钱的是删核（−5.46 µs/次 = 0.44 @c=16），已判 NO-GO。
④ o_proj 905 GB/s 与 32 行 GEMM 44.6 GB/s：合计 ≤0.19 ms/步，但都是厂商 aclnn、无 tiling 入口 ⇒ **0 杠杆**。
**要大改才拿得到的（不计入效率）**：MoE 256 组标量遍历 **1.51 ms/步**（44.3 µs/层 = 256×(95+78) ns，与行数几乎无关）；`combine+init+finalize+topk` **0.51 ms/步**（只能删核，已判过）。

**对三条既有判决的回答**：① "fusion can't win"（`hc_fuse3` NO-GO）**结论站得住、理由是错的**——它的 V2 用**唯一字节**算"down+up 共享输入只值 160 KiB = 1.6 %"，
  而按 issued 账**光 down 一个核每次调用就重读 4.08 MB**（= 它 issued 的 48 %），是 160 KiB 的 **25 倍**；但那 4 MB 不是"down 与 up 之间共享"，是"down 自己 32 个 program 之间重复" ⇒ **融合救不了、重定 tiling 能救**。
② "overlap has no work to hide"（`comm_overlap` O1）**不受影响**（那是依赖论证，与核效率无关）。
③ "MoE is overhead-bound"**成立**，且是"字节账会给完全错答案"的唯一一族：按字节 floor 0.388 vs 实测 1.902 ⇒ 像有 1.51 ms 可省；按机制 mte2 只忙 9.66 µs/层且已贴峰值，时间在标量 ⇒ **任何用字节账做的 MoE 计划都会把它误判成"带宽浪费 1.5 ms"**（stats bug 的镜像：那次字节被少算 5.1×，这次字节被当成瓶颈而其实无关）。

## §5 元素级浪费：85 次 Zero/Copy 逐站点复核 → 只有 40 次站得住

8 组、Σ = **134.78 µs/步**（任务书的 0.081+0.050 = 0.131 是 8 组里 7 组之和，另加 1 组 transpose）：

| # | kernel | shape | dtype | 次/步 | µs/次 | µs/步 | 调用点 | 判定 |
|---|---|---|---|---:|---:|---:|---|---|
| Z1 | `ZerosLike` | `[1,16,128]` | BF16 | 30.00 | 1.990 | **59.69** | `gdn.py:586` | **可删** |
| Z2 | `ZerosLike` | `[1,8,256]` | BF16 | 10.00 | 1.703 | **17.03** | `qsa.py:555` | **可删** |
| C1 | `Cast` | `[1,8]` | F32→BF16 | 40.00 | 1.187 | 47.48 | `token_dispatcher.py:461` | 可并（需改 ABI） |
| C4 | `Transpose` | `[8192,4]` | BF16 | 1.00 | 3.623 | 3.62 | `triton_ple.py:657` | 可删（需预捕获缓存） |
| Z4 | `ZerosLike` | `[1]` | INT32 | 0.99 | 2.207 | 2.19 | **未定位**（采样器/MTP 段） | 未证 |
| Z3 | `ZerosLike` | `[1,1,512]` | INT32 | 1.00 | 1.713 | 1.71 | `input_adapter.py:369` | 未证（可能被读） |
| C2 | `Cast` | `[1,1]` | I32→I64 | 1.00 | 1.642 | 1.64 | 未逐行定位 | 必需 |
| C3 | `Cast` | `[1]` | I32→I64 | 1.00 | 1.418 | 1.42 | `input_adapter.py:338` | 必需 |

- **合计**：可删已实现 **76.72 µs**（Z1+Z2 = 40 次）＋可删待落地 3.62（C4）＋可并需改 ABI 47.48（C1）＋必需 3.06（C2+C3）＋未证 3.90（Z3+Z4）= 134.78。
  任务书的"机械可验证 ≥0.13 ms"是**85 次全部可删**的和，逐一落点后只有 **0.077 ms（57 %）** 站得住；差的 0.058 里 0.048 是 C1、0.004 是 C4、0.004 是 Z3+Z4。
- **Z1 判据只有一条**：`num_actual_tokens == num_tokens`（trace `[1,16,128]` ⇒ 都是 1）；`_forward_core` 三条合并分支都写 `core_attn_out[:num_actual_tokens]`，`forward:606` 却 reshape 消费**整块**。
  查不到本步 metadata（`attn_metadata is None` 的 V1 profile / PCP 缺元数据）⇒ **保留 zero**。初稿另加"无 prefill、无 spec"两个门已删（本 trace 开着 MTP 采样器 126 次/窗，那两条会让开关**永不触发**）。
- **Z2**：`output.zero_()` 早于分支选择；两条后端都写满（GBSA 路整块新张量 / `dispatch_qsa_attention(..., output[:num_tokens])`；短上下文 FIA 路 `output[_rows] = ...` 而 `_rows` 非空）；
  缓冲区由上游 `qkv.new_empty(num_tokens, ...)` 按**本步**行数分配 ⇒ `output.shape[0] == num_tokens` 就是"没有 padding 行"。**必需**的场合正是 padding（捕获按 1 行建图、回放 batch 更小）。
- **C1 今天不做**：`probs=topk_weights.to(hidden_states.dtype)` 要**把 `probs` 的 ABI 从 bf16 放宽到 fp32** 再在 kernel 内做一次 RNE，且"舍入后逐位一致"只能在卡上验。
- **C4 不实现**：它是**捕获时**录进图里的，纯 Python 源码替换无法保证"捕获前已 warm"，一旦 miss 照旧进图；要真删必须在层构造/加载阶段预置转置权重。
- **A/B 臂（预注册；已测，见本节末「落地记录」）**：A = 显式关（`TILEINFER_QWEN4_ELEMENT_WASTE=0`，40 个 `ZerosLike`/步）；B = `TILEINFER_QWEN4_ELEMENT_WASTE=1`（两站点改 `torch.empty`/跳过 zero，仅当本步整块被覆盖）；回滚 `TILEINFER_DISABLE_QWEN4_ELEMENT_WASTE=1`（压过一切并卸补丁）。
  两个 shim 都是**纯 Python 静态判定**（shape 与 metadata 整数，不读设备值、不做 D2H）⇒ 任何不确定就保留 zero（失败模式只能是"没有收益"，不能是"读了没写的行"）。
- **交错**：单轮 = 稳态 30 s 窗、`max_num_seqs=1`、greedy、同 prompt 集、同 warmup（丢前 2 轮）；**不许 A…AB…B**：`A B A A B A B B A B A B`（12 轮 = 6A+6B，3 对**相邻 A/A** 在第 3/4、7/8、11/12 轮）。
- **P1 身份三条**：① 12 prompt × 128 token 两臂逐 token id 完全相同（sha256）；② 缓冲区等价（CPU 已做：NaN 哨兵灌 `torch.empty`，驱动厂商 `core_attn_out[:actual] = src` 再走真实消费者链，断言每次读到的缓冲区与 off 臂逐位相同；反例测试证明断言会红）；
  ③ `plan_id == 9126628fda14f7e5`。
- **判据（测量前写死）**：接受 ⇔ ① `period_ms` 的 B−A ≤ **−0.10 ms/步**；② 相邻 A/A |差| ≤ **0.02 ms**；③ 三条身份全过。任何一条不成立 ⇒ 拒绝并按 `delete_when` 删模块。
  **这条门不是走过场**：臂的全部 payload 只有 **0.0767 ms** < 0.10 ⇒ 门实际在问"删一个 kernel 的边际价格是否 ≥ 2.5 µs（= 0.10/40）"，即剖面均值的 1.26–1.47 倍。
  同一 trace 的 task 间隔中位 **0.00 µs**、均值 6.49 µs ⇒ 队列里常有可前移的空洞，删核省下的墙钟**可以大于**它自己的 dur。**若 Δ 落在 0.077 附近** ⇒ "边际价格 ≈ 剖面均值"，则剩下的 42 次 Zero 与 43 次 Copy 的 0.47 ms 上限**都不可能靠删发射拿到**，必须改写 kernel 本身。
- **两门不许混用**：任务门 0.10；落地判据（rules §0.3.1）= 逐位 + ≥0.05（≈2.5× c=1 的 A/A 噪声）+ 触发计数 + 不新增形状门。`Δ ≥ 0.10` ⇒ 过任务门走默认开；`0.05 ≤ Δ < 0.10` ⇒ 任务门未过但落地判据已过，**不得宣称"无收益"、也不得私自翻转**，交 owner；`Δ < 0.05` ⇒ 低于噪声底，按"不可测"处理。
- **Falsifier（先查这个再谈毫秒）**：开臂 trace 里 `ZerosLike` 总数 **42 → 2**（`[1,16,128]` 30→0、`[1,8,256]` 10→0，剩 `[1,1,512]` 与 `[1]`），`InplaceCopy_*` 仍 **43**。掉的不是 40 ⇒ 站点映射错了或补丁没打上，**停并报告**。

- **落地记录（2026-12-11，iteration 2；默认已翻转为开）**：
  - **机制**：图内 `torch.empty` + `vllm::qwen_gdn_attention_core`（splitting op）的 eager `_forward_core` 序言补零（`core_attn_out[actual:]`，在 merge 之前）；两条 early return（`attn_metadata is None` 的 V1 profile、PCP 缺元数据）传 `actual=0` 整块补零。`_GDN_CORE_OK` 未证明时退回 vendor `torch.zeros`（`gdn_zeros_kept` 计数）。falsifier 实测 **42 → 1.99/步**（GDN `[1,16,128]` 30→0、QSA `[1,8,256]` 10→0，剩 `[1,1,512]` 0.99/步 与 `[1]` 0.99/步；**无新增形状**），两臂 plan 均 `9126628fda14f7e5`。
  - **收益（设备时间，已测）**：`Δ = A_payload − B_payload = 76.48 / 75.71 µs/步`（w0/w1），pooled **76.10 µs/步 = 0.0761 ms/步**。**基准 = A 臂 40 个核 × 1.9025 µs（= 76.10/40）的设备时间之和**：GDN 30 核 × 56.16/55.84 µs + QSA 10 核 × 20.32/19.88 µs；trace `raw/A_1211_204143` vs `raw/B_1211_204743`，逐 shape 见 `.work/qwen4/element_ab/it2/zeros_{A,B}.json`。整窗 Σ kernel 时长差为 766.13 µs/步，其中约 690 µs 是非零核的运行方差（每步核数只少 39.45≈40、非零核种类与数量不变），**不计入收益**。
  - **墙钟未测（不得把 0.0761 写成端到端墙钟）**：相邻 A/A 噪声 0.0169–0.0385 ms（最大 **43 µs**，见 `.work/qwen4/element_ab/REPORT.md` §3），与 76 µs 载荷同量级；且删核落进 task 间隔中位 0.00 µs 的队列空洞，墙钟可分辨部分预计低于 43 µs ⇒ 本 trace 不是能测它的仪器。
  - **翻转依据（`docs/development-rules.md` §0.3.1）**：设备时间口径（同图重复 + 触发计数 + 不新增形状门）是 §0.3.1 允许的"**敏度更高的测量方法**"；76.10 µs/步 ≥ 0.05 ms 落地线，故可合、默认开，不要求过 0.10 ms 任务门。
  - **正确性门（P7 定答，已过）**：语料 `data/prompts/p7_natural_20261211.jsonl`，起服前 `tools/build_p7_prompts.py --check` **rc 0**，冻结 **content_sha256 = `b76a45366b886e8d3e805652e9d7e14a65e11697260e5f88796b26082f69c76c`**；A（关；翻转前不设变量即关，翻转后等价于 `TILEINFER_QWEN4_ELEMENT_WASTE=0`）与 B（`=1`）各一次冷启动、同 tokenizer（`/home/models/Qwen4-35B-A3B`）：20 条定答 **逐条一致 20/20**、`|Δacc| = 0.00 pp`（0.15 vs 0.15）；209 个生成位置 token id 全同、top-20 logprob **max|Δ| = 0.0**（`p7/compare_1211_2110.json`）。
  - **回滚**：`TILEINFER_DISABLE_QWEN4_ELEMENT_WASTE=1`（压过开臂，并卸补丁），或 `TILEINFER_QWEN4_ELEMENT_WASTE=0`。
  - **唯一的错答案路径**：带 padding 的图被 capture 后以更小的 actual 重放（`DynamicShapesType.BACKED` 丢 shape guard ⇒ `[actual:capture_actual)` 留残值）。**检测信号** = GDN `ZerosLike` 重新以 30/步出现，或 `gdn_tail_zeroed` 与真实 padding 不符；`delete_when` 即此条（当该段 Python 判定被移进整图 capture 且 guard 被丢弃时重评）。

## §6 默认开的生效性（51 档捕捉梯，c=1→T=1、c=8→T=8、c=16→T=16，零补齐）

padding 规则：捕捉梯 = `[1,2,4] + range(8,256,8) + range(256,max+1,16)`（再并入 `max_num_tokens`）⇒ 本机 **51 档、max 512**；`q = 1 + num_speculative_tokens = 1`（`speculative_config=None`）；
uniform decode 查 `_decode_descs[(q,…)][n]`（档位 n = "num_reqs ≥ n 的最小图"）；kernel 看到的 `num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)`。**c=3→4、c=5..7→8、c=17..23→24、c=25..31→32**；"最小捕捉档 = 24"的假设**不成立，最小档是 1**。
**eager decode 在生产配置里根本不存在**（`decode_calls=1500 / decode_graph_hits=1500 / decode_fallbacks=0`；另一轮 260/260/0）⇒ "eager T=c" 只是回滚口径。

| 载体 | 算子（次/步） | 带 | T(c=1/8/16) | 触发率 | 裁决 |
|---|---|---|---|---|---|
| `hc_combine` | `hc.combine_final`（**80**） | plain 且 `1≤T≤16`（`hc_combine.py:448`） | 1/8/16 全在带内 | **0 %（c=1/8/16）** | **INERT** ⇒ **收回默认开**（`TL_DEFAULT_ON=False`，`…_TL=1` 为 A/B 臂） |
| `moe_finalize` | `npu_moe_token_unpermute`（**40**） | `T==2`（`:322,:343`） | 1/8/16 全不在 | c=1/8/16 **0 %**；**c=2 时 40/40 = 100 %**（51 档里 1 档 ≈1 % decode 调用） | **PARTIALLY ACTIVE** ⇒ 保留（T=2 实测 0.9705× 且逐位），措辞改为"仅 c=2 的 decode 步" |
| `qwen4_step_prep` visible | `_prepare_gbsa` 整数块（**1**） | `0<rows≤128`（`:95,:126`） | 全在 | **3/3 = 100 %** | **ACTIVE** ⇒ 保留 |
| `qwen4_step_prep` metadata | `build_qsa_metadata`（**2**） | `num_reqs+1≤256`（`qwen4_step_prep_tl.py:398-415`） | 全过 | 同上 | 保留 |

- **`hc_combine` 为什么 0 %**：不是 padding 杀的，是 **P7 stage-2 stats 通道**杀的且是构造性的：`_DEFAULT_ON=True`（`qwen4_hc_combine.py:108`，这是 bridge/Triton 开关）+ `_FUSE_DEFAULT_ON=True`（`:156`）；
  `serve()` 每次调用挂 `p["stats"]`，而 `tilelang_wins()` 第一条就是 `if p.get("stats") is not None: return False` ⇒ plain 变体在生产里是**空集**。
  实测 `stats_written == ours_calls`（17840/17840、16640/16640、18240/18240、26080/26080，100+ 份 metrics 无一例外）。**不要**改成 `1≤T≤24`——带边界不是问题，`stats` 才是。
- **口径已变（`c1045d6e`，(c0) 落地后）**：有 gate 的 `2≤T<128` site 不再写 stats ⇒ 这些 site 的 `p["stats"]` 变成 `None`，c=8/16 的 plain 调用**可能重新进入** TL 带；c=1 的 T=1 仍 <2、仍写 stats、仍 0 %。
  ⇒ "任意 c 都是 0 %"严格说只适用于 c0 之前的代码与 c=1；**重新默认开之前必须用 `tl_calls`/`tl_fired` 在 c=1/8/16 的真实 dump 上证明带非空**。
- **三个 16 是三个不同的东西**：`hc_mix.t_max=16` 是配置常量 `DEFAULT_T_MAX`；`tag_decode_t_max=16` 是**定义**（`qwen4_hc_site.py:93` `DECODE_T_MAX=16`，T>16 一律记 prefill ⇒ 循环定义）；`hc_combine.tl.win_max_t=16` 是测量带边界。`capture_ours_calls=810`（5 档×162）、`capture_vendor_calls=7452`（46 档×162）、合计 8262 = 51×162（每图 1 次 warmup + 1 次 capture，每次前向 81 call）——**不是 decode T 的证据**。
- **`gbsa_qsa` 不翻转**：两个核每个实测形状都输（`prefix.16req` **2.274×**、`g2.decode.rows16` **1.433×**、`g2.prefill.rows7681` **1.382×**）⇒ 保持 opt-in（`TILEINFER_QWEN4_GBSA_TL=1` 仅 A/B）。
- **残留 Triton 的终止门**（有日期，不是开放式回退；到期未达 ⇒ 转 AscendC，AscendC 落地后删对应 Triton 核）：`hc_combine` plain `T>16` 1.27–2.78×（2026-12-18）；`hc_combine` stats 1.47–2.09×（12-18）；`moe_finalize` T=4/8/16 1.0185/1.0301/1.0879（12-18）；
  `visible.prefill` rows>128 1.100×（12-18）；`gbsa prefix` 2.274×、`g2` 1.433/1.382×（12-25）；`hc_mix` 单核 +47…+98 %（12-25）。
- **plan 身份未动**：`plan_id = 9126628fda14f7e5`，10 selections、5 access_points、fallback=forbid；`as_dict()` 去 `created_at` 后与 `tests/fixtures/qwen4_serve_plan.json` 全等。

## §7 `wk.exec` 分解：1.38 ms 是**列被写反**，不是残差

- `wk.exec` = `perf_counter_ns()` 包住整个 `NPUModelRunner.execute_model`（`qwen4_step_timeline.py:67`，`:197`/`:212`）：**无显式同步**，但**含所有设备等待**（今天 73–82 % host CPU + 18–27 % 图发射背压）。
- **臂标签写反了**：`9.4078 / exec 4.4874` 那一行是**我们**（`ours_tl/1211_131248/identity.txt`：`hc_mix=installed`、16 行 `[tileinfer]`），`11.0709 / 5.8695` 是**厂商**（`vendor_tl/1211_131600`：`TILEINFER_V3=0`、0 行 bridge）。所以"+1.38 ms 在 `wk.exec`"是**厂商的** exec 罚时（5.8695−4.4874 = 1.382），我们便宜 1.38 ms。
- **同会话五臂交错复测**（127 步窗）：`Δ O−V` period **−1.624 ms**、exec wall −1.604、**exec cpu −1.501**、blocked −0.101、`prepare_attn` cpu **−1.211**、rest −0.376、sample +0.074、**device span −1,634 µs**。
  逐臂：V 11.084（exec 7.035/cpu 5.747/blocked 1.288/prepare_attn 2.649/device 10,645 µs）、O 9.420（4.970/4.094/0.876/**1.445**/8,992）、V 11.063、O 9.478。
- **主机 delta 不是我们的 bridge**：是**厂商臂**在 `prepare_attn` 多跑 1.21 ms/步——它每步多发 **~137** 个小 aclnn 元数据发射（窗口 +17,372 task：`aclnnFloorDivides` +2005、`ClampMin` +1890、`Adds` +1890、`Index` +1638、`Minimum` +1512、`Minimum_Cast` +1512、`ClampMax` +1376、`InplaceFillScalar` +1259…），
  而我们的 `qwen4_step_prep` 用 `_tileinfer_visible_counts_kernel` ×1 + `_build_qsa_metadata_kernel` ×2 顶替（"219 host launches per decode step → 2-3"）。137 × ~8.8 µs ≈ **1.21 ms/步** = 实测 delta。
- **步是设备受限的**：host CPU 4.14（我们）/5.64（厂商）vs device span 8.99/10.63；`period − dev_exec` 两臂都 **+0.46 ms**；两臂都在发射处阻塞 ⇒ **周期由设备设定，host 的 1.5 ms CPU 优势是松弛（被等待吃掉）**。
  ⇒ 主机侧改动**没有**墙钟收益；唯一值得留的 host 数字是 `xrest = exec − gpu = 0.115 vs 0.077 ms → +38 µs/步`（bridge `timed_execute` + 时间线两次 emit），删掉 per-step 钩子只能回收这 38 µs。
- **hc_mix 自定义 op 对每步主机时间贡献 0**：`_site` 标记、参数校验、计数、`inj` 提示全在**捕获时**跑——`ours_calls=1620`、`capture_ours_calls=810`、`probe_calls=4`、`inj_hint_calls=0`、`tagged_calls=16929`（若每 replay 跑一次应是 762×81 ≈ 61,700）。
- **被排除的三条设备侧嫌疑**：图节点数（我们多 81 节点/步却设备跨度**更短**）、每步额外同步（唯一 `Event.synchronize()` 只在有 speculator 时跑，0 次）、eager 集合（两臂都 83/步，在 delta 里抵消）。
- **风险**：无默认变更；`exec_decomp` 只在 `TILEINFER_EXEC_DECOMP` 设了才装，无每步同步，事件对成本 ~0.05–0.1 ms/步 host CPU（开它的那一臂）。

## §8 两支臂的核表与 c=8 的账

| | 厂商（`TILEINFER_V3=0`） | 我们（`hc_mix=decode`） |
|---|---:|---:|
| kernel Σ | **13.888 ms/步** | **12.631 ms/步** |
| busy-union | 11.14 ms/步 | 9.89 ms/步 |
| 步数标尺 | TG 10287/81 = 127 | `_hc_down_kernel` 10287/81 = 127 |
| 真实发射/步 | 1691.7（去 71.0 镜像行后） | 1625.9 |
| `HcclLaunchAicpuKernel` | 83.0 × 33.10 µs = 2.7471 | 83.0 × 32.92 = 2.7327 |
| hc 家族 | `aclnnTextGatedResidual` 81×28.17 = **2.2820** + combine 80×2.16 = 0.1732 = **2.4551** | `_hc_down` 81×10.64 = 0.8621 + `_hc_up` 81×5.89 = 0.4773 + combine 80×2.41 = 0.1929 = **1.5323** |

- **hc 家族 Δ = −0.9228 ms/步**（−37.6 %）；per site **厂商 28.17 vs 我们 16.53 µs**，即每 site 便宜 **11.64 µs**（不是 7 µs）；两臂 union 都等于 Σdur ⇒ 没有被流重叠藏掉。
- **发射价实测**：步内间隔中位 **0.00 µs**、**68.9 %/66.6 % 的间隔恰为 0**、p90 2.5/13.25 µs、`Task Wait Time` 中位 **0.032/0.034 µs**。
  ⇒ 按 0.03 µs 定价 −65.8 次发射 = **−2 µs/步**，按 p90 定价 = 我们**省 0.9 ms/步** ⇒ **"发射更多"不是机制，而且我们的发射更少**（hc 站点 +81，共享名 −90.2，其他 −56.6）。
- **c=8 的账**（第一张 c=8 核表，Σkernel **2124.3 ms** / 墙钟 **2202.0 ms** / 125 步 ⇒ 16.99 / 17.62 ms/步，空转 19.1 %）：

| 桶 | ms/步 | 核内占比 | 峰值利用率（自报） |
|---|---:|---:|---|
| `aclnnGroupedMatmulV5`（MoE） | **3.323** | 19.55 % | cube 9.3 % / dma 72.3 % / 带宽 n/a（真实 ~23 %） |
| `HcclLaunchAicpuKernel` | 2.757 | 16.22 % | AI_CPU |
| `aclnnTextGatedResidual`（hc） | **2.683** | 15.79 % | cube 7.9 / dma 24.9 / vec 2.5 / 带宽 21.4 |
| `aclnnMatMulV3`（稠密） | 2.371 | 13.95 % | cube 9.7 / dma 79.4 / 带宽 69.3 |
| `hcom_allReduce` | 1.391 | 8.19 % | 无 shape |
| 9 个"小核" | 2.262 | 13.3 % | vec 2.5–58.9，blk 1–26 |
| **Σkernel / 墙钟** | **16.99 / 17.62** | 96.5 % | 空转 19.1 % |

  - **事实 1**：`Σ−∪` = `17.62×(1−0.191) = 14.25` ⇒ 2.74 vs `HcclLaunch` **2.757**（差 0.6 %）⇒ **c=8 上 AI_CPU 侧集合发射已 100 % 与计算并发**（与 registry §0.0 的"86 % 已重叠"同向）⇒ **发射侧没有肉**。
  - **事实 2**：空转 19.1 % **不能直接当可回收量**：profiled 单核绝对值偏高约 **30 %**，而 `16.99/1.30 = 13.07` 与同负载 unprofiled TPOT **13.078** 差 0.06 % ⇒ c=8 的 3.37 ms/步空转量级上就是**重探针的税**；无 profiler 稳态真空转 **0–0.4 ms/步**。`×1.3` **不得逐核套用**。
  - **事实 3**：整步 HBM 平均只有 **~21 %**（每步 ≈3.3 GB ÷ 13.078 ms = **252 GB/s**；registry 给 2.03 GB 下限口径），而 `MatMulV3` 的 8.52 MB/次 ÷ 9.78 µs = **871 GB/s = 71 %** ⇒ **机器人不是整体带宽受限，是少数几类核各自用不同方式没跑满**。
  - **结构性约束**：cube 最小分形 16 行而 c=8 decode 只有 M=8 行 ⇒ **任何 kernel 在 c=8 都用不满 cube 的 M 方向**；AI = 15.7 FLOP/byte vs 机器平衡点 **305 FLOP/byte**，差 20× ⇒ 稠密 matmul 锁死在"带宽差不多、算力只有 10 %"。

## §9 机器可核对数（5 条）

> 依据：c=1 O 臂 `period_ms` = 9.420 ms（同会话 A/A 差 0.19 % ⇒ ±0.03）。

```claim
id: audit.c1_tpot
expr: 9.420 ms
equals: 9.420 ms +/- 0.03
direction: lower_is_better
source: docs/topics/step_ledger.md:189
artifact: .work/qwen4/exec_decomp/1211_134655/summary.json#1/period_ms
```

> 依据：字节下界 = 3,531,532,805 B ÷ 1.22e12 × 1e3 = 2.895 ms/步（issued 总量、按名义峰值定价）。

```claim
id: audit.byte_floor_per_step
expr: 3531532805 / 1220e9 * 1000 ms
equals: 2.895 ms +/- 0.01
direction: lower_is_better
source: docs/topics/step_ledger.md:200
artifact: .work/qwen4/fixed_cost_audit/ledger.json#total_floor_ms
```

> 依据：unique 字节 3,203,508,005 B ÷ 1.22e12 × 1e3 = 2.626 ms，占 9.420 ms 的 27.9 %。

```claim
id: audit.unique_share_of_step
expr: 3203508005 / 1220e9 * 1000 ms / 9.420 ms * 100 %
equals: 27.9% +/- 0.2
direction: lower_is_better
source: docs/topics/step_ledger.md:211
artifact: .work/qwen4/fixed_cost_audit/ledger.json#total_unique_floor_ms
```

> 依据：lm_head 508,811,776 B ÷ 375.3 µs = 1.356 TB/s = 名义峰值 1.22 TB/s 的 1.111 倍（`×1.22e6` 把 TB/s 换成 µs 口径下的比值）。

```claim
id: audit.lm_head_over_nominal_peak
expr: 508811776 / 375.3 / 1.22e6 x
equals: 1.111 x +/- 0.005
direction: higher_is_better
reading: faster
source: docs/topics/step_ledger.md:222
artifact: .work/qwen4/fixed_cost_audit/ledger.json#lm_head_check/implied_tbs
```

> 依据：MoE 两投影实测 1902.4 µs/步 ÷ ((7,884,308 + 3,958,538) B × 40 层 ÷ 1.22e12 × 1e6) = 4.90×（与字节下界的比值；>1 = 比下界慢）。

```claim
id: audit.moe_gmm_gap
expr: 1902.4 us / ((7884308 + 3958538) * 40 / 1220e9 * 1e6 us)
equals: 4.90 x +/- 0.05
direction: lower_is_better
reading: slower
source: docs/topics/step_ledger.md:234
artifact: .work/qwen4/fixed_cost_audit/ledger.json#families/4/gap
```

---

## 附录 P7：`docs/notes/exec_decomp_20261211.md` 原文存档（逐字，未改写）

> **来源**：`docs/notes/exec_decomp_20261211.md`，2026-12-11 文档收缩时从工作树删除。该文件当时**未被 git 跟踪**
> （`git log --all -- docs/notes/exec_decomp_20261211.md` 无记录，`docs/archive-index.md` 的墓碑表里也没有它——那 153 行只收
> `git rm` 的 tracked 文件），所以它**没有墓碑 sha**。
> 恢复自删除前的工作树快照 `/tmp/flip_baseline_20261211/docs/notes/exec_decomp_20261211.md`，
> 全文 **sha256 = `3c5564a9fc11194b54363901568c99712dead6a21b98412a3f40847ba8ccd062`**（240 行 / 17846 字节）。
> git 对象库里唯一的同源副本是 P7 产物 `data/prompts/p7_natural_20261211.jsonl`
> （commit `96c22f9`，blob `527a284c712a025674ee48a077f3b79afa293456`）：本附录重建出的 7 条 prompt 的 `text` 与
> 旧产物**逐字节一致**（`text_sha256` 全部相同），可据此复核“粘进来的是不是原文”。
>
> **说明**：为不改变 P7 固定语料（精度验收的输入），下面用 4 个反引号的围栏**逐字**存档；
> 原文自身含 3 反引号代码块，所以围栏必须更长。**正文一个字符都没有改**，也没有做 `> ` 前缀
> —— 前缀会进入 prompt 文本并改变 token 数，使已有精度实验的语料无法复现。
> 用途：`tools/build_p7_prompts.py` 的语料重建，以及本文件正文的引用核对。

````text
# 2026-12-11 — what `wk.exec` actually measures, and where the “+1.38 ms” went

**Bottom line**

1. `wk.exec` is a plain `perf_counter_ns()` bracket around the whole of
   `NPUModelRunner.execute_model` (`tileinfer/bridge/qwen4_step_timeline.py:67`, opened `:197`,
   closed `:212`). It adds **no** device synchronisation, but it **includes every device wait the
   call performs** — today that is 73–82 % host CPU and 18–27 % graph-launch backpressure.
2. The arm labels in `docs/notes/vs_vendor_profile_20261211.md` §7 are **swapped**: the
   `9.4078 ms / exec 4.4874` row is **ours**, the `11.0709 / 5.8695` row is **vendor** (proof in
   §2). The “+1.38 ms in `wk.exec`” is therefore the **vendor’s** exec penalty
   (`5.8695 − 4.4874 = 1.382`); ours is 1.38 ms *cheaper*.
3. A same-session, 5-arm, interleaved re-measurement with a host-CPU / device-span probe
   (§3–§4) reproduces that: on 127-step windows ours is **−1.60 ms** in `exec`, and **−1.50 ms of
   that is host CPU** (`thread_time_ns`), not device wait. The blocked part is +0.10 ms (noise).
4. The host delta is **not our bridge**: it is the *vendor* arm running 1.21 ms/step more CPU in
   `prepare_attn`, because it issues ~137–205 extra small aclnn metadata launches per step where
   ours runs three fused kernels (the `qwen4_step_prep` seam; proved from the op tables, §6).
   Our bridge’s own per-step Python is `exec − gpu = 0.11 ms` vs 0.08 ms → **+38 µs/step**.
5. The step is device-bound in both arms (host busy 65 % / 69 % of the period, host blocks at
   graph launch in both), so the wall improvement is the *device* improvement:
   **Δ period −1.624 ms vs Δ device span −1.634 ms**. Nothing cancels; there is no residual to
   chase and **no host-side change is indicated**.

---

## 1. What each bucket covers (file:line), and whether it includes device time

| label | wrapper site | code span it measures | device sync inside? |
|---|---|---|---|
| `wk.exec` | `qwen4_step_timeline.py:67`, `t0` `:197`, `e` `:212` | **all** of `NPUModelRunner.execute_model` (`vllm_ascend/worker/v2/model_runner.py:787`) including `super().execute_model` (`vllm/v1/worker/gpu/model_runner.py:1826`): `prepare_inputs`, `prepare_attn`, `kv_connector.pre_forward`, `run_fullgraph`/`graph.replay()`, `finish_execution`, plus the bridge’s `timed_execute` (`tileinfer/bridge/seams.py:98-113`) | **no explicit sync**, but it *does* contain the waits: 0.88–1.56 ms/step of blocked time in ours, 1.29–1.36 in vendor (§4) |
| `wk.exec.gpu` | `:68` | the `GPUModelRunner.execute_model` body: everything after `prepare_inputs` | same as `exec` minus the pre-input prep |
| `wk.prep_inputs` | `:69` | `NPUModelRunner.prepare_inputs` (`model_runner.py` v2) | no device work; measured 92–100 % CPU |
| `wk.prepare_attn` | `:76` | `AscendMambaHybridModelState.prepare_attn` (attention-metadata build; launches the QSA/GBSA integer kernels) | launches only; measured 99–100 % CPU in both arms |
| `wk.replay` | `:86` | `ModelAclGraphManager.run_fullgraph` (`vllm_ascend/worker/v2/aclgraph_utils.py:126`, `super().run_fullgraph` `:163`) → `get_offloader().sync_prev_onload()` + `self.graphs[desc].replay()` (`vllm/v1/worker/gpu/cudagraph_utils.py:604-616`) | **yes, implicitly**: `aclrtGraphLaunch` blocks when the device queue is full. Measured: wall 1.10 / cpu 0.30 (ours), wall 1.22 / cpu 0.30 (vendor) |
| `wk.sample` | `:88` | separate `sample_tokens` RPC (`model_runner.py:411`) | **outside** `exec`; runs after it returns |
| `wk.async.get_output` | `:94` | async output thread `AsyncOutput.get_output` (its internal `Event.synchronize` is where the old `ev.sync` ≥100 µs samples came from) | **outside** `exec`, **not on the main thread** (774 calls in ours; the label never fired in the vendor arm of that session) |

So: `exec` = host CPU of the step **plus** the backpressure the host eats inside the launch calls.
It excludes post-return device execution and the sampler. That is exactly why it can move with the
device *or* with the host, and why it needs a CPU-time discriminator to say which.

## 2. The 1.38 ms is a column swap, not a residual

Artifact-level proof (all from `.work/qwen4/coll_count/`):

* `ours_tl/1211_131248/identity.txt` — env `TILEINFER_QWEN4_HC_MIX_MODE=decode`,
  `features … hc_mix=installed`, 16 `[tileinfer]` bridge lines, `step=9.4078 ms`, `exec=4.4874`.
* `vendor_tl/1211_131600/identity.txt` — env `TILEINFER_V3=0`, **0** bridge lines,
  `step=11.0709`, `exec=5.8695`.
* Today’s interleaved session (`1211_134655`) reproduces the same ordering with the same
  identities: O arms 9.42/9.48 ms, V arms 11.08/11.06 ms (§4).

The §7 table header “ours | vendor” therefore has the two columns reversed. The number the task
calls “+1.38 ms sitting in `wk.exec`” is the vendor-minus-ours difference of the *old* timeline
(5.8695 − 4.4874 = 1.382). Ours is 1.38 ms **better**, consistent with the −1.676 ms kernel delta
and the −1.66 ms wall delta of that session.

## 3. The decisive experiment (no profiler)

Instrument: `tileinfer/bridge/exec_decomp.py`, env-gated by `TILEINFER_EXEC_DECOMP=<dir>`,
default off, disabled by `TILEINFER_DISABLE_EXEC_DECOMP`; `TILEINFER_EXEC_DECOMP_DEV=0` turns the
NPU events off while keeping the host timers. It wraps the same seven labels as the timeline
(`exec, gpu, prep_inputs, prep_impl, prepare_attn, replay, sample`) and, per step, records:

* `wall` = `perf_counter_ns()` around the segment (same clock as the timeline),
* `cpu` = `time.thread_time_ns()` around the same segment — **host CPU actually consumed**,
  so `blocked = wall − cpu` is time the thread spent off-CPU inside that call,
* `dev_us` for `exec`, `prepare_attn`, `replay`: a `torch.npu.Event(enable_timing=True)` pair
  recorded on the current stream, elapsed read **once per window** after a single
  `torch.npu.synchronize()` (so the probe adds no per-step sync). Events are skipped while
  `torch.npu.is_current_stream_capturing()` (illegal during graph capture).

Discriminator, decided before the run: if `host ≈ device` the step is device-bound and `exec` is
the device’s shadow; if `host > device` the gap is genuinely host work. The second, sharper
signal is the sign of `replay.blocked`: a positive block at `graph.replay()` means the device
queue was full when the host launched, i.e. the host is *ahead* of the device.

Session: `tools/device_lane.py --cards 2 --wait-min 180 -- bash …/run_seq.sh V O V O d` —
every arm a fresh server, same lane, ABAB order, 6 windows of c=1 / ISL 1024 / OSL 128 / same
session (first window warm, five measured, 127 decode steps each). `d` = ours with NPU events
off (event-cost control). Raw: `.work/qwen4/exec_decomp/1211_134655/{00_V,01_O,02_V,03_O,04_d}/`
(`exec/exec_decomp.*.jsonl`, `summary.json`, client JSON, identity, logs).

## 4. Results — 127-step window medians, per arm

| arm | period | exec wall | exec cpu | blocked | prep_in | **prepare_attn cpu** | rest cpu | replay wall/cpu | xrest cpu | sample cpu | device span | client TPOT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 00_V | 11.084 | 7.035 | 5.747 | 1.288 | 0.405 | **2.649** | 2.301 | 1.224 / 0.295 | 0.081 | 0.709 | 10645 µs | 11.115 |
| 01_O | 9.420 | 4.970 | 4.094 | 0.876 | 0.417 | **1.445** | 1.843 | 1.100 / 0.297 | 0.114 | 0.744 | 8992 µs | 9.438 |
| 02_V | 11.063 | 6.892 | 5.537 | 1.355 | 0.386 | **2.645** | 2.166 | 1.013 / 0.273 | 0.073 | 0.667 | 10609 µs | 11.037 |
| 03_O | 9.478 | 5.751 | 4.187 | 1.564 | 0.427 | **1.426** | 1.871 | 1.774 / 0.333 | 0.115 | 0.781 | 8994 µs | 9.643 |
| **Δ O−V** | **−1.624** | −1.604 | **−1.501** | −0.101 | −0.026 | **−1.211** | −0.376 | +0.318/+0.031 | +0.038 | +0.074 | **−1634 µs** | −1.535 |

(`04_d`, events off, ran under loadavg 9–10: period 10.160, exec 7.597, cpu 4.748, blocked 2.849,
replay 2.978/0.384, client 10.66–11.42. Its value is one control: with **zero** event records the
replay still blocks 2.6 ms, so the probe’s events are not what produces the blocking.)

Answer to the two questions the task poses:

* **Host or device?** Both numbers exist for the same steps: host CPU 4.14 ms (ours) / 5.64 ms
  (vendor) vs device span 8.99 ms / 10.63 ms. Host < device and host blocks at launch ⇒
  **the step is device-bound**; `exec` (5.36 / 6.96) sits *between* host CPU and device span.
* **Does `exec` include the sync?** It includes no `synchronize()` call of its own, but it does
  include the launch backpressure: `replay` alone contributes 0.80 ms (ours) / 0.93 ms (vendor)
  of wall−cpu; it is the largest single blocked component of `exec` in every arm (55–92 % of it).

The device span and the period move together, and the host does not: the `period − dev_exec` gap
is **+0.46 ms in both arms** even though their host CPU differs by 1.5 ms; and both arms block at
launch, which only happens when the device queue is full. So the period is set by the device, and
the host’s 1.5 ms CPU advantage is slack (it is consumed by waiting, not by the wall).

## 5. Where the host delta comes from

`Δexec` = host CPU, essentially all of it in two places:

* **`prepare_attn` −1.21 ms/step** (2.647 → 1.436, stable to ±0.02 ms across four arms and two
  sessions; the 13:12 session shows the same 2.31 → 1.27). This is the *vendor* arm doing the
  unfused integer metadata chain: `qwen4_step_prep` replaces
  `qsa_indexer.build_qsa_metadata` (2 calls/step, ~40–50 launches each) and
  `Qwen4ExpPreparedInputAdapter._prepare_gbsa` (9 × 12 launches) — “219 host launches per decode
  step -> 2-3” per that provider’s own docstring — and it is **not installed** under
  `TILEINFER_V3=0` (`features … step_prep=not-requested` is what the vendor arm prints).
  Isolation arms are in §6.
* **unlabelled rest −0.38 ms/step** (2.233 → 1.857): the part of `execute_model` outside the four
  child labels (batch-state gather, slot mapping, EPLB, connector, `preprocess_state`). Same
  direction, smaller; not chased further because it does not change the verdict.

Both are *vendor-arm* work that our arm already avoids. Conversely our arm pays:

* `xrest` (= `exec − gpu`, the bridge’s `timed_execute` + the timeline’s own two emits)
  **0.115 ms vs 0.077 ms → +38 µs/step**; and
* `sample` +0.074 ms (outside `exec`, in the separate `sample_tokens` RPC; not attributed here).

The hc_mix custom op itself contributes **zero** to the per-step host time: its `_site` tagging,
arg validation, counters and `inj` hints all run at **capture time only** — measured call counts
from `03_O/metrics.json`: `hc_mix.ours_calls=1620`, `capture_ours_calls=810`, `probe_calls=4`,
`inj_hint_calls=0`, `tagged_calls=16929` for the whole run. Had the op run per replay, 762
replays × 81 sites ≈ 61 700 calls. It ran 1 620, all before serving. (Same for `hc_combine`:
`ours_calls=16720`, `decode=1600`.)

**Does any of it run on the replay path?** No: `_site`/`_check_args`/counters/`inj` are on the
eager dispatch path (capture and prefill); the decode step is a FULL graph replay with no Python
per op. The only per-step bridge work is `timed_execute` (+38 µs including the measurement
wrapper) and the dispatcher hook’s counters, both inside `xrest`.

## 6. Isolation of the `prepare_attn` delta (which provider, not which arm)

The same-lane follow-up session `1211_140656` tried to isolate the seam by restarting from the
other side: `Q` = ours with `TILEINFER_DISABLE_QWEN4_STEP_PREP=1` (hc_mix on, step_prep off),
`R` = ours with `TILEINFER_QWEN4_HC_MIX_MODE=vendor` (step_prep on, hc_mix vendor), `N` = ours
with the probe env unset (inertness). **Q and R both died before serving** (Q twice, R once) at the
same point: `determine_available_memory` → `Worker proc VllmWorker-0 died unexpectedly (exit
code: None)` (a native death, no Python traceback; logs `1211_140402/00_Q`, `1211_140656/{00_Q,01_R}`).
Both rollback arms are therefore unmeasured today and the disable paths should be treated as
**broken in this stack** until fixed — the failure is in the rollback arm, not in the probe (the
O/V arms of §4 run the same probe and are stable, and `N`, which has no probe, served fine).

The seam is instead identified from the **op tables of the two-arm profiler session**
(`.work/qwen4/vs_vendor/windows/{ours_1211_123840,vendor_1211_123125}`), which cover identical
work (prefill 1024 + 128 decode tokens) and are read here for *counts only* (their timings are
profiler-inflated):

* vendor decode window: 223,858 device tasks; ours: 206,486 → **+17,372 tasks per window
  (+137/step)** in the vendor arm.
* the extra tasks are exactly the integer metadata chain: `aclnnFloorDivides` +2005,
  `aclnnClampMin` +1890, `aclnnAdds` +1890, `aclnnIndex` +1638, `aclnnMinimum` +1512 and
  `aclnnMinimum_Cast` +1512, `aclnnClampMax` +1376, `aclnnInplaceFillScalar` +1259,
  `aclnnBitwiseAndTensor` +1259, `aclnnSub` +1256, `aclnnIndexSelect` +1134, `aclnnSWhere` +882,
  `aclnnGeScalar` +881, `aclnnLtScalar` +629, `aclnnClamp` +503 …; their summed device duration
  is only ~0.28 ms/step, so the cost is dispatch, not execution.
* ours runs, in their place, `_tileinfer_visible_counts_kernel` ×1/step and
  `_build_qsa_metadata_kernel` ×2/step — the `qwen4_step_prep` seam.

137 launches/step at ~8.8 µs of host dispatch each ≈ **1.21 ms/step**, which is exactly the
measured `prepare_attn` delta. The number of launches is consistent with the seam’s own
docstring (“219 host launches per decode step -> 2-3”, the vendor path being a Torch transcription
of the same arithmetic). So the vendor’s extra `exec` time is *its* unfused
metadata launch storm, not our bridge and not a device wait.

`N` (probe env unset) started and served normally with **no** `exec_decomp` files written and no
`TILEINFER_EXEC_DECOMP` in any engine process env: `.work/qwen4/exec_decomp/1211_140656/01_N/`
has an empty `exec/` and the engine env dump lists none of the probe variables. Its TPOT
(12.83–15.21 ms) is not comparable to §4 — it ran under host loadavg 5.9–11.8 with another agent’s
server on cards 2/3 — but it establishes inertness: unset ⇒ nothing installed, nothing written.


## 7. Rejected device-side candidates

Because the step is device-bound, the obvious “extra device work” suspects were checked and are
not needed to explain anything:

* **graph node count / per-node replay cost** — ours has *more* nodes per hc site: the op tables
  show 10,287 `aclnnTextGatedResidual` (=81/step) in the vendor arm replaced by 10,287
  `_hc_down_kernel` + 10,287 `_hc_up_kernel` (=162/step) in ours, i.e. **+81 nodes/step**, yet a
  *shorter* device span (8.99 vs 10.63 ms). Node count cannot produce the vendor’s larger device
  time; the kernel table already prices it (−1.676 ms/step), and the +81 nodes cost ours nothing
  measurable at replay.
* **extra per-step synchronisation** — the only per-step `Event.synchronize()` in this stack is
  `_update_seq_lens_cpu`, which runs only with a speculator (`spec.mtp` not selected; 0 calls
  observed), and the probe’s own sync is once per window, not per step.
* **eager collectives** — 83 collectives/step on both arms (established), including the two that
  run outside the graph; they cancel in the delta.

## 8. Verdict / what to change

* **`wk.exec` is a wall bracket**: host CPU + graph-launch backpressure. Using it as “host cost”
  overstates the host by 0.9–1.6 ms/step; using its arm-to-arm delta as “host work that cancels
  the kernel win” is wrong twice over (sign, and attribution).
* **Proving numbers**: Δ period −1.624 ms ≈ Δ device span −1.634 ms (99.4 %); Δ exec −1.604 ms of
  which host CPU −1.501 ms, blocked −0.101 ms; per-arm `period − dev_exec` = +0.46 ms in both
  arms.
* **Expected saving from host work**: none in wall time while the device is the limiter — the
  host already has 3.3 ms (ours) / 3.4 ms (vendor) of slack per 9.45 / 11.07 ms step. The only
  host figure worth keeping is `xrest` = 38 µs/step of bridge overhead; deleting the per-step
  hook would recover that and nothing else, because nothing else in our bridge touches the replay
  path. `exec` cannot be made to “show” the 1.38 ms by any legitimate change — the 1.38 ms belongs
  to the vendor arm, and the honest way to report it is the wall/device number, not `exec`.
  Chasing it with a synchronise() inside `exec` would *add* wall time and is the risk to avoid.
* **Risk**: none of this is a default change. The probe is off unless `TILEINFER_EXEC_DECOMP` is
  set (`install.py` imports the module only under the env var; `install()` itself is a no-op when
  unset — `tests/test_bridge_exec_decomp.py`, 6/6 pass), adds no per-step sync, and the event
  pair costs ~0.05–0.1 ms/step of host CPU in the arm that enables it (§4, `event_cost.py`).

## 9. Reproduction

```bash
source scripts/env-ascend102.sh
.work/qwen4/venv/bin/python tools/device_lane.py --cards 2 --wait-min 180 -- \
  bash .work/qwen4/exec_decomp/run_seq.sh V O V O d      # main, interleaved
.work/qwen4/venv/bin/python .work/qwen4/exec_decomp/analyze.py \
  .work/qwen4/exec_decomp/1211_134655                  # -> summary.json + table above
```

Artifacts: `.work/qwen4/exec_decomp/1211_134655/` (main), `1211_140656/` (isolation attempt +
inertness), `1211_140402/` (first, also-failed isolation attempt), `1211_134052/` (single-arm
smoke), `analyze.py`, `run_seq.sh`, `event_cost.py`. Op tables:
`.work/qwen4/vs_vendor/windows/{ours_1211_123840,vendor_1211_123125}/op_summary_w*_decode.csv`. Instrument:
`tileinfer/bridge/exec_decomp.py` (new, measurement-only), gated in
`tileinfer/bridge/install.py` before the V3 gate, tests in `tests/test_bridge_exec_decomp.py`.
````

## 6 口径更正：平台账的归属（2026-12-11）

三个错都在**归属**，不在数值。数据源是 `.work/qwen4/fixed_cost_audit/ledger.py`（已修）。

1. **attention 是 17 个核名 / 304 次/步 / 1.652 ms**，不是 18 名 / 1.831 ms。
   `SwiGlu`（80 次/步、shape `8,512→8,256`）是 **MoE 专家激活**，被名字表误分进 attention；
   现单列 `moe activation (SwiGlu) 0.179 ms`。按 79.58 MB/步的语义字节算，地板 65.2 µs @1.22
   ⇒ **3.9 %**，其余 **1.587 ms 无字节解释**；issued/unique ≤ 1.11 ⇒ 不是 per-program 重读。
2. **4.239 ms 里没有 attention**。它在"未建账 2.501"桶里。4.239 的每一微秒都已有归属：
   `1.047 集合 + 2.241 MoE + 0.692 hc + 0.303 GEMM − 0.042 lm_head = 4.241`。
3. **45.0 % 是下界**。同一批字节在 R=1.356 TB/s（`lm_head` 实测值）下 ⇒ **48.1 %**；
   再换 unique 口径 ⇒ **50.7 %**。45.0→48.1 的差额**全部来自 R**，与 attention 无关。
   引用时写区间 `45.0–48.1 %`，不要写单点"45 %"。
4. `hc_mix stats (c=16)` 的 0.383 ms **不在 c=1 的 4.239 里**（c=1 发射 0 次）。
5. 机制（attention 族，厂商栈自身、18/18 核与厂商臂同值 0.994）：**192/304 次是单块核**
   （1/56 AIV）共 0.622 ms；GBSA cube 忙 24.55 µs 而 **MAC 只忙 0.477 µs（1.9 %）**；
   gdn gating 用 **56 块算 1 行**。字节的 79 % 是 GDN state 往返 60 MiB/步（fp32 必搬）。
