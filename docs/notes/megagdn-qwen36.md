# MegaGDN × Qwen3.6（Ascend 950PR / A5）—— 优化说明

> 单位：**µs = 微秒，ms = 毫秒**（1 ms = 1000 µs）。除特别说明外，时间都是 **device 侧 kernel 时间**，不含 host。
> 模型：Qwen3.6-35B-A3B；hidden 2048；40 层（30 层 GDN + 10 层 full-attention）；GDN 32 个 value head / 16 个 key head，head_dim 128。
> 硬件实测峰值：**HBM 1.21 TB/s，FP16 Cube 371.8 TFLOP/s**，roofline 拐点约 306 FLOP/B。

## 1. 一页结论

| 问题 | 答案 |
|---|---|
| **stage 和 mega 是什么区别？** | stage = 6 个算子**分别 launch**；mega = 6 个算子**融进 1 次 launch**，中间用 7 次全局 barrier 同步。两者用**同一套 kernel**，数值完全一致。 |
| **哪个快？** | **mega 端到端明显更快**。纯 kernel 时间 stage 略低；但 stage 每层约 0.7 ms 的 Python/ctypes/6 次 launch 开销，mega 把这部分消掉。 |
| **哪个准？** | 两者**完全一致**（同一套 kernel）。与 vendor 的差异来自 fp16（PTO）对 bf16（vendor）的舍入，见 §5。 |
| **端到端（非重复 prompt、同卡）** | baseline 100% → mega：2K **−2.1%**、4K **−3.7%**、8K **−3.5%**；stage：2K/4K/8K 都慢约 **14%**。1K 通过长度门控回退 vendor，基本持平。 |
| **最大遗留** | KKT 比 vendor 慢 3.1x，但只占端到端约 0.8%；T≥4096 **单 chunk** 为正确性用 bd=16，慢 27–34%。 |

## 2. 端到端测试条件（先看这一节）

下面的数字只在下列条件下成立，跨条件不能直接比较：

| 项 | 值 |
|---|---|
| 模型 | `/home/models/Qwen3.6-35B-A3B`，bf16，40 层（30 GDN + 10 full） |
| 硬件 | 单张 Ascend 950PR（A5），CANN 9.3.0 |
| 软件 | vLLM 0.23.0 / vllm-ascend 0.23 / torch_npu 2.10.0.post4 |
| 启动参数 | `max_model_len=9216`、`max_num_seqs=16`、`gpu_memory_utilization=0.94`、`kv_cache_memory_bytes=5368709120`（5 GiB） |
| 执行模式 | graph 模式（`enforce_eager=False`，PIECEWISE + FULL 各 4 张图）；chunked prefill 开启 |
| prompt | 非重复文本，由 README 和 docs 的不同段落拼成；长度 1K/2K/4K/8K |
| 采样 | 同卡顺序跑 baseline → mega → stage；每个场景 5 次取中位数 |

**关键条件：端到端里每次前向只处理 2048 个 token。** 本次运行没有显式设置 `--max-num-batched-tokens`，日志显示编译范围是 `(1, 2048)`、`compile_ranges_endpoints=[2048]`，实际调用计数也证实每次前向只装 2048 个 token。所以：

- 4096 的 prompt 会被拆成 2 次前向；日志里 4096 对应 **60 次 GDN 调用**（30 层 × 2 个 chunk），8192 对应 **120 次**（×4）。
- 每次 GDN 调用看到的 T 都是 2048，不是 4096/8192。
- 因此本节的 4K/8K 结果**没有走**“单 chunk T≥4096”的路径；那条路径只有显式设置 `max_num_batched_tokens >= T` 时才出现。
- 1K 在 wrapper 里被长度门控（`TILEINFER_MEGAGDN_MIN_TOKENS=2048`）直接送回 vendor，所以 1K 的 mega 数字实际是 vendor。

端到端结果（ms，5 次中位数）：

| T | baseline | mega | stage | mega/base | stage/base |
|---:|---:|---:|---:|---:|---:|
| 1024 | 100.47 | 100.74 | 100.55 | 1.003x（门控→vendor） | 1.001x |
| 2048 | 147.59 | 144.50 | 168.75 | **0.979x** | 1.143x |
| 4096 | 293.18 | 282.40 | 336.45 | **0.963x** | 1.148x |
| 8192 | 590.49 | 569.95 | 672.57 | **0.965x** | 1.139x |

> 之前出现过 2K −9%、4K −5.8% 等数字，那是重复 prompt 或 baseline 单次抖动造成的；本表是非重复 prompt 的复测口径。

### 2.1 vendored 包闭环验证（2026-12-07）

把 `vendor/megagdn-pto` 以 editable 方式装进 serving venv 后，确认：

- `megagdn_pto.__file__` 指向 `vendor/megagdn-pto/...`，不是 `.work`；
- 冷启动第一次 2K 请求触发编译，约 **5.05 s**，生成
  `~/.cache/tileinfer/megagdn/compiled/mega_kernel_D128_C128_REGISTER_BASE.so`；
- 重启 server 后同一 2K 请求 **0.209 s**，没有重复编译；
- 两个进程同时首次编译时，只有一个执行 `bisheng`，另一个等待并复用；
- graph 模式 PIECEWISE/FULL 各 4 张图正常捕获，无 fallback。

同卡、同条件、5 轮中位数的复测：

| T | baseline | candidate | 变化 |
|---:|---:|---:|---:|
| 1024 | 103.12 ms | 102.95 ms | −0.2%（长度门控，等同 vendor） |
| 2048 | 150.35 ms | 147.52 ms | **−1.9%** |
| 4096 | 294.72 ms | 286.31 ms | **−2.9%** |
| 8192 | 592.28 ms | 571.97 ms | **−3.4%** |

首 token 在 2K/4K/8K 均与 baseline 相同。直接比较 prompt 最后 256 个位置的 logprob：
top-1 一致率 **96.9% / 94.9% / 97.6%**，`mean|Δlogp|` = **0.0595 / 0.0954 / 0.0691**。
另外用 baseline 生成 256 token 再 teacher-forced 对拍时，结果会随文本波动（2K 97.2%、
4K 84.0%、8K 100%），所以单条 continuation 不能作为结论；正式 lm-eval 仍然必须做。

证据：`.work/deepseek/megagdn-pto/extra-info/vendored_ab2.json`、
`vendored_parity.json`。

### 2.2 TP>1 与 lm-eval 快速验证（2026-12-07）

TP2（`tensor_parallel_size=2`）的快速验证：

- 环境：2 张 950PR，`--enforce-eager --text-only`（等价于
  `--limit-mm-per-prompt '{"image":0,"video":0}'`）。**注意**：TP2 下如果不禁用多模态，
  profile run 会在 HCCL 上挂住；这是本机/vLLM 组合的问题，不是 MegaGDN 的问题。
- 两个 TP worker 都装上 `megagdn` hook，plan `parallel=tp`；
- 冷启动 2K 请求 5.37 s（首次编译），两个 worker 只有一个执行 `bisheng`，另一个
  等待并复用（`GDN_COMPILED_DIR=/tmp/mgd-tp2`）；
- 2K 首 token 与 baseline 相同（都是 `-`），`|Δlogp| = 0.0038`；
- 调用计数 30，说明每个 TP rank 都走了 PTO。

lm-eval（完整 GSM8K test 1319 条，5-shot，本地 S3 数据，`max_gen_toks=1024`，
并发 8，TP2 + text-only）：

| 臂 | flexible exact_match | strict exact_match |
|---|---:|---:|
| baseline TP2 | 0.5239 ± 0.0138 | 0.5603 ± 0.0137 |
| MegaGDN TP2 | 0.5231 ± 0.0138 | 0.5595 ± 0.0137 |

- 差异 **−0.0008**（约 1 条样本），远小于 stderr，判定为持平；
- 2638 条 filter-row 里 2636 条逐条正确性一致；
- 2624/2638 条模型回复逐字相同，差异来自思维链文本，不改变判分；
- 单臂耗时约 27 分钟（12:15 / 12:42 完成）。

> 之前还跑过 50 条 sanity（baseline/candidate 都是 0.54），完整集结果与之一致。

lm-eval 环境：独立 venv，`lm_eval==0.4.13` + `datasets==2.21.0` +
`huggingface_hub==0.36.2` + `transformers==4.57.6`，避免和 vLLM 的 `hub<1.0` 冲突。

证据：`.work/deepseek/megagdn-pto/extra-info/tp2_validation.json`、
`lm_eval_{base,cand}_tp2_full_*.json`、`lm_eval_full_summary.json`。

## 3. stage 和 mega 到底差在哪

### 3.1 一句话

- **stage**：6 个算子分别 launch，每个算子之间有同步和 Python/ctypes 开销。
- **mega**：6 个算子融进 1 个 kernel，1 次 launch，内部用 7 次全局 barrier 保证顺序。

两者用的是**同一套 kernel 实现**，所以单算子数值完全一致；差别只在“怎么组织这 6 个算子”。

### 3.2 为什么 pure kernel 时间 mega 反而略慢

2K 的 kernel-only 基准（每层）：

| 形态 | 纯 kernel 时间 | 说明 |
|---|---:|---|
| stage | 0.879 ms | 6 次 launch，kernel 之间没有全局 barrier |
| mega | 0.900 ms | 1 次 launch，但多 7 次全局 barrier（约 0.02 ms/层） |

mega 在纯 kernel 上略慢，但端到端快，因为 stage 每层约 **0.7 ms** 的 host 开销被消掉了。这就是“kernel 更快 ≠ 端到端更快”的典型例子。

### 3.3 端到端差距

见 §2 的表：mega 在 2K/4K/8K 快 2–4%，stage 慢约 14%。所以 **mega 是唯一值得保留的形态**；stage 只作为调试和对照。

## 4. 六个算子：干什么、PTO 怎么改、为什么

### 4.1 GDN 在算什么

GDN 是线性注意力：它不保存每个 token 的 KV，而是维护一个 `[K,V]` 状态 `S`，逐 token 用 delta 规则更新，查询 `q` 从状态读出输出：

```text
S_t = exp(g_t) * S_{t-1} + beta_t * k_t * (v_t - exp(g_t) * (k_t^T S_{t-1}))
o_t = q_t^T S_t
```

- `g_t` 是 log 衰减（越负表示历史衰减越快），`beta_t` 是新信息的写入强度。
- 逐 token 算太慢，所以 prefill 把 128 个 token 看成一个 chunk，用矩阵运算一次算完。
- 下面 6 个算子就是“把逐 token 递推改写成 chunk 矩阵运算”的 6 步。

### 4.2 六个算子在 GDN 里的角色

| 算子 | 在 GDN 里扮演什么角色 | 输入 → 输出 | PTO 怎么改 | 为什么这么改 |
|---|---|---|---|---|
| **cumsum** | 把每个 token 的 log 衰减 `g_t` 在 128-token chunk 内累加，得到 `g_i`；后面所有 `exp(g_i)`、`exp(g_i−g_j)` 都依赖它。 | `g [B,T,H]` → `g_sum [B,T,H]`（fp32） | 用一个 Vec kernel 按 chunk 做前缀和。 | 纯前缀和，不需要 Cube；比走 Triton dispatch 更直接。 |
| **KKT** | 构造 chunk 内的 **delta 修正矩阵** `A[i,j] = (k_i·k_j) * beta_i * exp(min(g_i−g_j, 0))`（只保留下三角 `j<i`）。它回答：“token i 的更新要减掉多少 token j 已经写进状态的部分。” | `k, beta, g_sum` → `A [B,T,H,C]`（严格下三角） | Cube 算 `K·Kᵀ`，Vec 再乘 `beta`、门控和 mask，写回 `A`。 | 一个 Cube GEMM 算完整个 C×C；但 PTO 的 tiling/流水不如 Triton，所以这是唯一变慢的算子。 |
| **solve_tril** | 求 `A_inv = (I + A)^{-1}`。它把“token 1 影响 token 2、token 2 影响 token 3……”的链式修正**一次性解掉**，chunk 内不再需要顺序递推。 | `A` → `A_inv` | 用递归 doubling 的三角求逆 kernel；真实 Qwen 的 `A` 最大约 0.97，所以 doubling block 用 **16**。 | 128 时 fp16 的中间幂会溢出，`solve_tril` 直接出 NaN；16 能把幂控制在 fp16 范围内，和 float64 参考的 relRMSE 约 3.5e-4。 |
| **wy_fast** | 用 `A_inv` 把原始 `v/k` 变成 `u/w`：`u = A_inv @ (v·beta)`，`w = A_inv @ (k·beta·exp(g))`。`u` 是“修正后的写入值”，`w` 是“修正后的写入方向”；`chunk_h` 只要做矩阵乘法就能应用它们。 | `k, v, beta, g_sum, A_inv` → `w, u` | 两个 GEMM，把 `A_inv` 乘法、门控和 beta 缩放融合进去。 | Cube 做 GEMM 效率高；比逐 token 递推快约 2.7x。 |
| **chunk_h** | 带入上一个 chunk 的状态 `S_in`：`v_new = u − w @ S_in` 是去掉旧状态贡献后的残差；`S_out = exp(g_last)·S_in + k^T @ (v_new·exp(g_last−g))` 是新的 chunk 状态。它负责**跨 chunk 的状态传递**，并保存每个 chunk 的 `S_in` 快照。 | `k, w, u, g_sum, S_in` → `v_new, S_out` | Cube/Vec 流水：Cube 算 `w@S` 和 `kᵀ@v`，Vec 算 `v_new`、门控缩放和状态更新；状态按核放在 UB/GM 工作区。 | 厂商 AscendC 这条路径利用率只有约 14%，PTO 把 Cube/Vec 并行起来，约 1.95x。 |
| **chunk_o** | 算输出：`o_i = exp(g_i)·(q_i^T S_in) + Σ_{j≤i}(q_i·k_j)·exp(min(g_i−g_j,0))·v_new_j`。前一项是“从历史状态读”，后一项是“本 chunk 内的 delta 修正”，合起来就是 `o_t = q_t^T S_t`。 | `q, k, v_new, S_in, g_sum` → `o` | 复用 `chunk_h` 保存的 `S_in` 快照，把 C×C 门控和 QK/QS 两个 GEMM 融合。 | 少一次状态读取和一次 elementwise；约 1.05x，主要是省搬运。 |

### 4.3 单算子时间对比（同一工作量）

为了能直接比较，下面两边都是**一次处理 2048 个 token 的 GDN 调用**：

- vendor 列：从 8K profile 的 120 次调用（30 层 × 4 个 2048-token chunk）里按算子求平均，得到“一次 2048-token 调用”的 kernel 时间。
- PTO 列：`.work/deepseek/megagdn-pto/extra-info/kernel_bench_2k.json` 中 `L_seg=2048` 的单层结果。
- 两者都是 device kernel 时间，不含 host；30 层合计就是每层 ×30。

| 算子 | vendor（µs/次） | PTO（µs/次） | vendor/PTO | 说明 |
|---|---:|---:|---:|---|
| cumsum | 4.96 | 1.27 | **3.9x 更快** | vendor 是 fp32 前缀和；PTO 用 Vec |
| KKT | 18.56 | 57.36 | **0.32x（3.1x 更慢）** | 唯一负项；PTO tiling 不如 Triton |
| solve_tril（solve + merge） | 246.70 | 228.05 | **1.08x 更快** | vendor 是两个 kernel，PTO 一个 |
| wy_fast | 251.75 | 91.91 | **2.74x 更快** | 两个 GEMM 融合 |
| chunk_h | 326.64 | 167.71 | **1.95x 更快** | Cube/Vec 流水 |
| chunk_o | 155.27 | 147.93 | **1.05x 更快** | 复用 S 快照 |
| **合计** | **1003.88** | **694.23** | **1.45x** | 30 层：**30.1 ms → 20.8 ms** |

> 旧版表格把 cumsum 的 vendor 时间写成了 18.6 µs，那是 KKT 的值；实际 cumsum 约 5 µs。上表已修正。

**怎么读这张表：**

- 30 层 × 一次 2048-token 调用：vendor 约 30.1 ms，PTO 约 20.8 ms，和端到端 2K 的 GDN 部分对得上。
- 4K/8K 只是把“一次 2048-token 调用”重复 2/4 次，所以每个算子的比例基本不变。
- stage 和 mega 用的是同一套 kernel，单算子时间相同；差别只在 §3 的 launch 组织。

## 5. 精度：为什么 vendor 是 bf16，PTO 是 fp16

### 5.1 先给结论

模型本身一直是 **bf16**。变成 fp16 的是 **PTO 这条路径**，而且是 wrapper 主动转的；上游 `megagdn-pto` 也没有实现 bf16 版 GDN，它的 kernel 就是按 `half` 写的。

### 5.2 vendor 与 PTO 的 dtype 对照

| 阶段 | vendor 实际 dtype | PTO 实际 dtype |
|---|---|---|
| 输入 q/k/v/beta | bf16（模型原生） | wrapper 转成 **fp16** |
| cumsum / `g_sum` | 输入 float，输出 float | 输入 float，输出 **fp32** |
| KKT 的 `A` | 输入 bf16，输出 **float** | 输入 fp16，输出 **fp16** |
| solve_tril 的 `A_inv` | **float** | **fp16**（内部有 fp32 中间量，最后转 fp16） |
| wy 的 `w/u` | bf16 | fp16 |
| chunk_h 的状态 `S` / `FS` | 状态 bf16，最终状态 float | **fp16** |
| chunk_o 的 `o` | bf16 | fp16 |

vendor profile 里的 dtype 证据：

- `chunk_scaled_dot_kkt_fwd_kernel`：`DT_BF16;DT_BF16;FLOAT;INT32 → FLOAT`
- `recompute_w_u_fwd_kernel`：`DT_BF16;DT_BF16;DT_BF16 → DT_BF16;DT_BF16`
- `ChunkGatedDeltaRuleFwdH`：输入 bf16，状态输出 bf16 + 最终状态 float
- `ChunkFwdO`：`DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT → DT_BF16`

所以准确的说法不是“vendor 全程 bf16”，而是：**vendor 的主体用 bf16，但把最敏感的 KKT/solve 中间量放在 fp32；PTO 把 A、A_inv、S、w/u 都放在 fp16，只有 g_sum 是 fp32。** 这就是为什么同样的 gate 范围下，PTO 更容易先出问题。

### 5.3 上游仓库是怎么处理的

看 `https://github.com/huawei-csl/megagdn-pto`（仓库内已固化为 `vendor/megagdn-pto`，pinned `bd0c112`；`.work/deepseek/megagdn-pto` 只保留为实验证据）：

1. **它没有做 bf16 GDN。** `vllm_patch/chunk_gated_delta_rule.py` 在入口把 `q/k/v/beta` 转成 `float16`；`A`、`s`、`fs` 也直接按 `float16` 分配。`kernels/pto/chunk_h.cpp`、`chunk_o.cpp`、`wy_fast.cpp` 的参数类型都是 `__gm__ half*` / `TileMatL1<half, ...>`。只有 `tri_inverse.cpp` 是模板，支持 fp16 和 bf16。
2. **它把累计门放在 fp32。** `g_sum` 是 `float32`，测试注释明确写“cumulative gate reaches ~-64; fp16 there corrupts exp(g_cs)”。
3. **它把指数重基成非正值。** `chunk_h` 里是 `coeff = exp(g_last − g_i)`（因为 `g_last` 更负，指数 ≤ 0）；`chunk_o` 里是 `exp(min(g_i − g_j, 0))`。这样不会出现 `exp(+很大的数)`。
4. **它在 KDA 路径上把 gated GEMM 也放到了 fp32。** `tests/test_kda_single_kernels.py` 的注释写得很直接：`g_cs` 和 gated GEMM 用 fp32（max 3.4e38），所以 `exp(-g_cs)≈e^64` 不再溢出，并把这组输入保留成 NaN 回归测试。
5. **`tri_inverse` 支持 bf16，但默认不用于 GDN。** 我们实测 Qwen3.6 的 `A` 最大约 0.97，而上游默认 `TRI_INV_DOUBLING_BLOCK=128` 是按更小的 `A` 调的；128 时 fp16 的 Phase-1 幂溢出，`A_inv` 出现 344,064 个 NaN。改成 16 后和 float64 参考的 relRMSE 约 3.5e-4。

**所以上游的“解法”不是把整条链换成 bf16，而是：**

- 累计门和（KDA 的）gated GEMM 用 fp32；
- 指数只算非正值；
- 三角求逆用更小的 doubling block（或 bf16/fp32 输入输出）；
- 其余矩阵乘法继续用 fp16，换吞吐。

### 5.4 我们踩过的坑对应哪一条

| 现象 | 直接原因 | 修法 | 属于精度问题吗 |
|---|---|---|---|
| `solve_tril` 出 344,064 个 NaN | `A≈0.97`，block=128 时 fp16 中间幂溢出 | `TRI_INV_DOUBLING_BLOCK=16` | 是，范围问题 |
| KKT 的 `A` 上三角非零 → `solve_tril` NaN | wrapper 没把上三角清零 | `torch.tril(A, diagonal=-1)` | 否，mask 问题 |
| cumsum 每个 chunk 最后 16 行错 | 32 个 chunk 分给 28 个核，第二轮复用 UB 覆盖第一轮尾部 | `_pick_block_dim` 选能整除的 bd（如 16/32） | 否，调度问题 |
| `chunk_h` 的 `s/v_new` 出现 inf/NaN | 早期公式用了正指数 `exp(g_i − g_last)` | 改成 `exp(g_last − g_i)`、`exp(g_last)`；`g_sum` 保持 fp32 | 是，公式 + 范围 |
| 输出与 vendor 有 top-1 差异 | PTO fp16 对 vendor bf16/fp32 的舍入 | 目前接受；要严格对齐需把 A/A_inv/S 放 fp32 或 bf16 | 是，舍入问题 |

结论：**你的直觉对了一半。** 早期 NaN/溢出确实和精度有关，但单纯“换成 bf16”并不能解决所有问题：fp16 的指数范围要靠“非正指数 + fp32 累计门”解决；三角求逆的溢出要靠 block 大小或 bf16/fp32 中间量解决。当前 fp16 路径已经能跑对，代价是和 vendor 有约 1.6–6.2% 的 top-1 差异；要完全对齐，正确方向是把 `A/A_inv/S` 放到 fp32（或 bf16 + 稳定公式），而不是只改输入 dtype。

## 6. KKT 慢 3x，放在总时间里到底有多大

先算账（一次 2048-token 调用）：

- vendor KKT：18.56 µs；PTO KKT：57.36 µs；**多 38.8 µs/次**。
- 30 层，每层一次：38.8 × 30 = **1.16 ms**。
- 2K 端到端 147.59 ms：1.16 / 147.59 ≈ **0.8%**。
- 如果 KKT 做到 vendor 速度，2K 的收益会从 −2.1% 变成约 **−2.9%**；4K/8K 的比例基本相同。

所以：

- **“3x”是相对 KKT 自己的小基数（18.6 µs）说的，不是相对整个 prefill。** KKT 在 vendor GDN 里只占约 1.8%。
- 放在端到端里，它只值约 **0.8 个百分点**，确实不是优先项。
- 但也不是“完全无所谓”：如果正好在改 KKT，或者要把 mega 的收益再抠 1%，它值得做；单独为它重写 tiling 不划算。

补充一个容易混淆的点：`kernel_bench_8k.json` 里 PTO KKT 287 µs vs Triton 178 µs（1.6x 慢），那是“整段 8192 一次调用”的 microbench；实际引擎路径是 4 次 2048-token 调用，比例仍是约 0.8%。两套数字不要混着引用。

## 7. 正确性

- **单算子 vs float64 参考**：2K/4K/8K relRMSE **3.73 / 3.76 / 3.80e-4**，无 NaN。
- **首 token（prefill-only）**：2K/4K/8K 与 baseline **同 token**，`|Δlogprob|` = 0.0016 / 0.0012 / 0.0002。
- **后 256 位置 top-1 一致率**（非重复 prompt）：1K 100%（门控，vendor）；2K 98.4%、4K 93.8%、8K 96.5%；同位置 `mean|Δlogprob|` = 0.028 / 0.050 / 0.027。
- mega 与 stage 的数值**完全相同**（同一套 kernel）。
- 8K 4 次调用逐位一致；早期 teacher-forced 的 0.2 差异是“两臂各自生成不同 continuation”的口径错误，已用首 token 检查澄清。

> **完整 lm-eval 已补**：GSM8K test 1319 条、5-shot、`max_gen_toks=1024`，baseline 0.5239 vs MegaGDN 0.5231，差异在 stderr 内；逐条正确性 2636/2638 一致。详见 §2.2。

## 8. 剩余问题与路线

| 优先级 | 事项 | 说明 |
|---|---|---|
| 高 | **提交** | 代码、vendor 包、文档都还是工作区改动；完整 lm-eval 已完成 |
| 中 | **KKT** | 唯一 3.1x 的 kernel 损失；e2e 上限约 0.8 个百分点。要么按 Triton BT=64 重写 tiling，要么 hybrid 保留 vendor KKT（但 hybrid 会丢掉 mega 的单 launch，需重评） |
| 中 | **T≥4096 单 chunk** | 为正确性用 bd=16，慢 27–34%；只在 `max_num_batched_tokens >= T` 时相关。要提速需 cumsum 边界的细粒度 drain |
| 低 | **h+o / KKT→solve→wy 融合** | 按带宽算 e2e 上限都 <1%，不做 |

## 9. 复现

```bash
# 生产包（提供 vllm.general_plugins 入口）+ 可选 MegaGDN 包（pinned bd0c112）
python -m pip install -e .
python -m pip install -e vendor/megagdn-pto

# 单算子（一次 2048-token 调用，vendor vs PTO；上游 benchmark 在实验检出里）
python .work/deepseek/megagdn-pto/benchmarks/kernel/bench_gdn_kernels.py --l-seg 2048 --H-list 32
# 结果参考：.work/deepseek/megagdn-pto/extra-info/kernel_bench_2k.json

# 端到端：baseline
ASCEND_RT_VISIBLE_DEVICES=0 python tools/perf/serve_qwen36.py --patch bringup \
    --bringup-plan <vendor-plan> --kv-cache-memory 5368709120 --port 8366

# 端到端：mega
ASCEND_RT_VISIBLE_DEVICES=0 PTO_MEMORY_MODEL=REGISTER_BASE VLLM_PTO_MEGAKERNEL=1 \
    TILEINFER_MEGAGDN_MIN_TOKENS=2048 python tools/perf/serve_qwen36.py --patch bringup \
    --bringup-plan <mega-plan> --kv-cache-memory 5368709120 --port 8364

# TP>1：必须加 --text-only，否则多模态 profile 会在 HCCL 上挂住
ASCEND_RT_VISIBLE_DEVICES=0,3 ... python tools/perf/serve_qwen36.py --patch bringup \
    --bringup-plan <mega-tp2-plan> --tp 2 --text-only --enforce-eager --port 8364

# lm-eval（独立 venv，GSM8K 完整 1319 条）
/tmp/lm_eval_env/bin/lm_eval run --model local-completions \
    --model_args base_url=http://127.0.0.1:8364/v1/completions,model=qwen36,\
tokenizer=/home/models/Qwen3.6-35B-A3B,num_concurrent=8,max_retries=3 \
    --tasks gsm8k_local --include_path /tmp/lm_tasks --num_fewshot 5 \
    --gen_kwargs max_gen_toks=1024 --output_path /tmp/lm_eval_full.json

# stage：把 VLLM_PTO_MEGAKERNEL=0
```

- 首次使用会在 `~/.cache/tileinfer/megagdn/compiled` 编译内核（可用 `GDN_COMPILED_DIR` 覆盖）；之后命中缓存。
- 本次运行的 API server 实际按 2048 token/次前向切 prefill（未显式设置 `--max-num-batched-tokens`）；4K/8K prompt 因此不会进入“单 chunk T≥4096”路径。
- 要复现单 chunk 的大 T 行为，需显式加 `--max-num-batched-tokens 4096`（或 8192），并注意这时会走 bd=16 的正确性路径。
- 单算子数据：`.work/deepseek/megagdn-pto/extra-info/kernel_bench_{1k,2k,8k}.json`。
- vendor device time：`.work/deepseek/megagdn-pto/extra-info/prof_vendor_{1k,8k}/**/kernel_details.csv`。
- 非重复 prompt e2e：`/tmp/kilo/nr_eval.py`（prompt 由 README+docs 的不同段落拼成）。
- 验证脚本：`tools/megagdn/verify/{ref64,stages,stages_partial,varlen,determinism,upstream_shapes,mega_test,roofline}.py`。
- profiler hook：`tools/megagdn/verify/profiling/sitecustomize.py`。

## 10. 三个不要再踩的坑

1. **不要对 `[B,T,H,C]` 做 `torch.tril`**：它掩的是 `[H,C]`，会破坏 C×C 的 `A`；原始 KKT 输出本来就是严格下三角，只需要在 wrapper 里清上三角。
2. **不要用带 per-layer sync 的 baseline 做 A/B**：会把 baseline 拖慢，曾把 mega 伪造成快 3–4%。
3. **不要把 Triton 的 wall time 当 device time**：cumsum 的“158x”主要是 Python dispatch；要用 profiler 的 kernel duration。
