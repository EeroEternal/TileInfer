# 借鉴 DeepSeek 昇腾栈得到的优化思路

> 这份文档只讲**思路**，不讲具体实现。目的是把 2026-12-09 那轮调研（DeepInfer / DeepEP-Ascend /
> DeepGEMM-Ascend / DeepSelect / FlashMLA / TileKernels 六个仓库）里**与我们既有做法相反**的判断
> 沉淀下来，供后续每一轮方案设计时对照。
>
> 每条都标了证据来源（我们自己的实测数 + 对方仓库的文件行号）。**不是"他们这样做所以我们也要这样做"**，
> 而是"他们的做法揭示了我们某个假设是错的"。

---

## 一、六条被证伪的旧思路

### 1.1 「cube 和 vector 要叠起来」

| | 内容 |
|---|---|
| 我们原来的想法 | 向量核里的 dot 和 x 搬运可以重叠，试了 4 种核内重叠机制，全部更慢 |
| 为什么错 | 那 4 种机制都在"同一份 UB 里塞 cube 活和 vector 活"，两者抢同一份资源。我们的实测 `C_dot_x ≈ A_base`（dot 的代价与 x 段等待的代价相加而不是取大），已经把这一点证明了 |
| 他们的做法 | `TileKernels/tile_kernels/mhc/pre_big_fuse_asc.py`：**核内没有 cube**。GEMM 被推到核外，由 DeepGEMM 先算出 `(n_splits=16, T, 24)` 的 split-K 部分和，核内只有向量 + 标量两条流水 |
| 迁移到我们 | **把 gate dot 移出 `_hc_up_dot_resident_kernel`**。不是"把重叠做得更好"，而是"这个 cube 活本来就不该在向量核里" |
| 反例警示 | 我们连续判死了 4 种重叠机制（R8），当时归因为"重叠机制不够好"，实际是"边界画错了" |

### 1.2 「加长段长 = 加大 tile」

| | 内容 |
|---|---|
| 我们原来的想法 | 128 B 跨步段暴露 536 ns/步，想把段长翻倍；一翻就必须把 CB 从 64 抬到 128/256 |
| 为什么错 | 我们把"段长"绑死在"tile 总字节"上，于是 `cbuf = 4096 B·CB + 64 KiB`（CB ≤ 111.4）直接把这条路封死。**但段长与 tile 字节数是解耦的** |
| 他们的做法 | 同样 32 KiB/step 的预算，`tb=16 × h_blk=256` ⇒ **64 段 × 512 B**；我们是 `BT0=64 × CB=64` ⇒ **256 段 × 128 B**。`tb` 就是那个自由度：减小 tb、加大连续内维 h_blk，段变长而 tile 不变 |
| 迁移到我们 | 先回答"`h_blk` 是否必须等于 CB"（R22 的第一问），再谈 retile。**不要一上来就抬 CB** |
| 证据 | `R20_TILEKERNELS_MHC.md` §3；我们的 `R16_A1.md`、`R8_UPDOT_OVERLAP.md` |

### 1.3 「流水不够深，加 num_stages」

| | 内容 |
|---|---|
| 我们原来的想法 | 单步 793.6 ns 打不下去，认为是流水深度不够；试过 num_stages 2/3，0 µs |
| 为什么错 | 我们的结构是 **274 个串行步**，不是"流水不够深"。每步的 536 ns 是**暴露的等待**，加深度只会让等待排队更长 |
| 他们的做法 | 先**减 pass 数**（4 个纯向量 pass → 1 个 persistent 核），把"步数"本身去掉，再谈流水；融合核内用 `T.Persistent` 做静态轮转 |
| 迁移到我们 | **减发射/减步数优先于加深流水**。decode 侧同理：我们 122 颗小核 vs 他们 81 颗，先减核数 |
| 证据 | `R20_TILEKERNELS_MHC.md` §2、§6；`R12_C8.md`（c=8 时 322 颗小核 vs 厂商 161 颗） |

### 1.4 「融合 = 把更多算子塞进一个核」

| | 内容 |
|---|---|
| 我们原来的想法 | 把 combine + stats + down/up 尽量合到一个核里（E1 的 3→1） |
| 为什么错 | 3→1 被一个 grid-wide 的 rank-256 依赖挡住（无 barrier/atomic），只能 3→2，收益落进灰区 |
| 他们的做法 | 边界画在"**向量全融、GEMM 在外**"：4 个向量 pass 合成 1 个核，GEMM 一个都不进。省掉的不是 FLOPs，而是 **3 次核边界 + 中间张量留在 UB 里直接消费** |
| 迁移到我们 | decode 侧：把 combine 的 40 次 launch 归零、122 → 81 颗小核（乐观 −60~120 µs/步）。**判断标准不是"能不能合"，而是"合了以后谁还留在 UB"** |
| 证据 | `R16_A1.md`（3→1 不可行）、`R20_TILEKERNELS_MHC.md` §6 |

### 1.5 「融合必然改位，所以只能 ULP 级」

| | 内容 |
|---|---|
| 我们原来的想法 | 融合要重排归约顺序，必然改位，所以 E1 只能给"ULP 级 + 风险量化" |
| 为什么错 | 只要**不动算术顺序**（op-for-op，每个中间值仍按原顺序算出），融合是逐位的 |
| 他们的做法 | `TileKernels/tests/mhc/test_pre_big_fuse.py:209-211` 对 4-pass 融合核直接 `torch.equal` 对比分链，docstring 明写 "op-for-op so the fused result is bitwise identical" |
| 迁移到我们 | 融合方案的验收**从"允许 ULP"改成"必须 torch.equal"**；做不到时，说明动了算术顺序，要单独论证 |
| 证据 | `R20_TILEKERNELS_MHC.md` §4 |

### 1.6 「通信可以换原语 / 换传输层」

| | 内容 |
|---|---|
| 我们原来的想法 | allReduce 慢是因为 RS+AG 两个阶段；换成 P2P 直接交换能省掉中间的 notify 等待（173.8 µs） |
| 为什么错 | 过线字节完全相同（15.73 MB/方向），P2P 省下的 notify 被它自己的控制面开销吃掉。**HCCL 数据面就是 62–63 GB/s**，与 op 类型无关 |
| 他们的做法 | DeepEP-Ascend **绕开 HCCL**，用 HCOMM + UBMEM + URMA 直写对端内存，EP8 dispatch 373 GB/s。但那要求：950DT 超节点 + `/sys/class/ubcore` + torch_npu 2.13 + CANN 的 HCOMM host API |
| 迁移到我们 | **本机做不到**（无 `/sys/class/ubcore`、无 urma/hcom 库、无 ubcore 内核模块，torch_npu 2.10）。通信线在换机器/升级栈之前是关闭的，收益上界也只有 10–14% 墙钟 |
| 证据 | `R15_P2P_BENCH.md`（三窗实测）、`R18_DEEPSTACK.md`、`R20_DEEPINFER.md` |

---

## 一·补：TileLang 在**我们现有栈**上的可用性（2026-12-09 实测）

DeepSeek 用的是 torch 2.13 + torch_npu 2.13 + tilelang 0.1.15 + tvm-ffi 0.1.11；我们是 torch 2.10。
实测结论：**只有两处需要修，都与 torch 版本无关**。

| 修什么 | 怎么做 | 不修的症状 |
|---|---|---|
| `apache-tvm-ffi` 版本 | 装 `0.1.11`（**vLLM 0.34 自己声明的就是 0.1.11**；`tilelang 0.1.16` 要求 `<0.1.13`，而 venv 里是 0.1.16） | `RuntimeError: 'tl.SwizzleMode' has no enum at string index 'NONE'` |
| C++ 标准库头 | 编译时加 `--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr`（主机 g++ 10.3 的 libstdc++ 没有 `std::bit_cast`） | `numeric_limits.h: no member named 'bit_cast' in namespace 'std'`（18 个错） |

修完后实测（卡 2，torch 2.10.0+cpu / torch_npu 2.10.0.post7）：一个用
`T.Kernel(num_vec_cores)` + `T.Persistent` + `T.annotate_buffer_versions` + `T.SimdVF`/`simd.vld`/`vsts`
写的最小 copy 核，编译 4 秒、执行成功、`torch.equal=True`、0/131072 不一致。

> 也就是说：**"换 TileLang"不需要换 torch 栈**。DeepInfer 的 `requirements-ascend.txt` 里
> `torch==2.13.0+cpu` 是**那个框架**的依赖，不是 TileLang 的要求。

---

## 二、三条可迁移的验收/工程判据

1. **逐位验收模板**：融合核 → 与未融合的分链逐算子对比 → `torch.equal`。做不到就说明动了算术顺序，
   必须单独论证（我们已有 `docs/perf_design_contract.md` §8 的独立校验要求，可直接复用）。
2. **UB/cbuf 预算要"先记 fixed 再反推"**：`pre_big_fuse_asc.py:_partial_chunk()` 的做法是
   `max_chunk = (可用 UB − fixed_ub) // bytes_per_split`，再在 16/8/4/2/1 里挑能整除的最大块。
   我们现在的做法是"先定 CB，再让它撞 cbuf 上限"，顺序反了。
3. **确定性/batch-invariant 验收**：同一 prompt 在"批量 vs 单条"下 token_ids/logprobs 全等。
   这条比我们现在的"两跑相同"更强，能自动抓出 batch 敏感的 kernel。

---

## 三、什么情况下适用 / 不适用

**适用**：

- 向量核里塞了 cube 活（up_dot 的 gate dot）
- 发射次数 / program 数 bound（`_compress_qsa_groups` 73 MB 只跑 0.75% 带宽；c=8 的 322 颗小核）
- 多个小核串行、中间张量本可以留在 UB 里（combine → down → up）

**不适用**：

- 通信（本机硬件栈封死，见 1.6）
- 已经打到高利用率的 GEMM 本体（`MatMulV3` cube 85.8%，DeepGEMM 再好也就几个点）
- 需要 FP8/FP4 的路径（Mega MoE / Mega Gate / FlashMLA decode / DeepSelect 的大 vocab 场景）——
  我们不量化，这些一律不可用

---

## 四、本轮由此得出的"下一个该试什么"

按性价比排序，每条都对应上面某条思路：

1. ~~**up_dot retile v2**（对应 1.1 + 1.2）：`tb` 减小、`h_blk` 加大、gate dot 移出核。~~
   **已实测判死（R22）**：`4096 B·CB` 是 4 个驻留的 `[CB,RANK]` bf16 `wv` slab（`hc_mix.py:603-606`，双缓冲），
   `H=2048` 要求 CB 取 2 的幂 ⇒ CB≤112 只能取 64，**融合形态零余量**；解耦形态（h_blk=256/tb=16）虽能编译，
   但 `torch.equal=False`（39.64%，且差异绑在具体编译产物上），性能 **294.03 µs = 1.397×（更慢）**。
   段等待 128 B→512 B 只降 14.4%（767.6→657.1 ns/步），说明那 536 ns 里大部分是**字节流量**而非固定暴露。
   **教训：他们的 gate 是核外 DeepGEMM 的产物（已在 GM），我们的 gate 在核内被 cube 隐藏；把"别人核外的产物"当成"我们核内的步骤"算账，是 −50% 预测失真的根因。**
2. **decode 融合边界**（对应 1.4）：combine 的 launch 归零、122 → 81 颗小核。
3. **`_compress_qsa_groups` 减 program 数**（对应 1.3）：73 MB 却只 0.75% 带宽，是发射 bound；
   已有结论"砍 grid 2.8–3.1×"。
4. **两个零代码 env A/B**（对应 2.3）：`PYTORCH_NPU_ALLOC_CONF=...,page_size:1g`、`TASK_QUEUE_ENABLE=0`。

---

## 五、一句话总结

> 我们过去几轮一直在问"**怎么把这颗核算得更快**"；
> DeepSeek 的栈给出的答案是"**这颗核里本来就不该有 cube 活**"、"**段长不必等于 tile 字节**"、
> "**先减步数再谈流水**"、"**融合的边界画在向量和 GEMM 之间**"。
>
> 换的不是实现，是问题的提法。
