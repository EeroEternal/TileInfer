> **2026-12-11 状态**：本文已合并到 `docs/notes/qwen4-sparse-attention.md`。compress + raw/rope store 融合已实现并有单算子数据（新文档 §3.4）；旧文中的“未实现/估算”不再是最新结论。

# Qwen4 稀疏注意力（GBSA/QSA）优化与耗时归因总报告

> 日期：2026-12-10
> 环境：Ascend 950PR（84 GB HBM/卡，vLLM 可见 79.6 GiB）、CANN 9.3.0.P253、torch 2.10、vLLM 0.34、vllm-ascend 0.34rc1
> 模型：Qwen4-35B-A3B，40 层 = 30 GDN + 10 GBSA，TP2，bf16
> 口径：除非注明，时间均为**单卡、每层**；`ms/步` 为 decode c1，`ms/块` 为 4K prefill（176.9 ms 设备侧）

---

## 0. 结论

1. **G2 压缩网格切分已落地，默认 off（`TILEINFER_QWEN4_GBSA_COMPRESS=1` 开）**：`_compress_qsa_groups` 从 367–399 µs/层降到 104–135 µs/层，**2.9–3.4×**，逐位相等；decode 从 9.93 µs/层降到约 3.5 µs/层。**2026-12-09 有端到端 A/B**：干净 rep 下 A 219.6 ms → B 214.6 ms（**−2.3% TTFT**），配对中位 −9.6 ms（6/7 B 更快）；原始数据有 co-tenant 尖峰，所以默认仍 off。另有 **store 4→2** 和 **prefill pack + QsaUnionInputs**（raw groups 直拷）已验证、默认关。
2. G2 后 GBSA 专属（不含 o_proj）约 **95.8 µs/层 decode → 0.96 ms/步（约 8.5% TPOT）**；**1431–1462 µs/层 prefill → 14.3–14.6 ms/块（约 8.1–8.3% TTFT）**。
3. GBSA 内部瓶颈已经转移：
   - **decode**：attention（25.5%）> qkv（18.8%）> indexer（15.4%）> store/pack/prepare（约 17.6%）；compress 只剩 3.7%。
   - **prefill**：attention（21.8%）> prepare（14.9%）> qkv（14.5%）> split norm+rope（12.6%）；compress 降到 7.3%。
4. **GBSA 已经不是端到端主瓶颈**：decode 大头是 HC/MoE/dense/HCCL；prefill 大头是 HC。GBSA 后续只值得做 prepare 多行、compress+store、④ epilogue、attention gather 等，且收益都在 1–2% 端到端量级。
5. 已试但**不采纳**：pack+prepare decode 融合（持平）、prepare 多行（更慢）、2D/3D/group-major compress（更慢）、②+④/⑤+⑥（不可行/不安全）、自定义 score+DeepSelect（score 端慢 5×）。prefill 的 pack + QsaUnionInputs 是另一项，已实现且逐位相等，见 §7。

---

## 1. 测量方法（zxs 口径）

### 1.1 两个臂：份额与绝对时间分开

| 臂 | 用途 | 注意 |
|---|---|---|
| 客户端臂（不开 profiler） | **绝对时间唯一权威**：TTFT、TPOT、步墙 | 包含 host/采样/通信等待 |
| 追踪臂（msprof） | op 份额、pipe 利用率、kernel 次数 | profiler 会放大 kernel 时长 |

profiler 自身开销（必须随结论引用）：

| 场景 | 不开 | 开 | 倍率 |
|---|---:|---:|---:|
| decode c1 TPOT | 11.58 ms | 14.3 ms | **1.24×** |
| 4K prefill TTFT | 272.8 ms | 671–877 ms | **2.5–3.2×** |
| decode c8 TPOT | 15.9 ms | 30.4–33.6 ms | 1.9–2.1× |
| decode c128 TPOT | 56.5 ms | 216.6 ms | 3.8× |

**规则**：份额来自追踪臂，绝对时间来自客户端臂；不要把追踪臂的 `ms/step` 当客户端墙钟。

### 1.2 decode 单步预算（追踪臂 c1，8 步，单卡）

| 组成 | ms/步 | 占 11.1 ms | 说明 |
|---|---:|---:|---|
| 设备 kernel 合计 | 10.06 | 90.6% | `op_summary` 中 AI_CORE/AI_VECTOR/MIX |
| ├ MoE | 2.74 | 24.7% | grouped GEMM + routing + finalize |
| ├ HC 门控残差 | 2.45 | 22.1% | TextGatedResidual + hc_combine |
| ├ 稠密 GEMM | 2.36 | 21.3% | 242 次/步/卡 |
| ├ full attention（GBSA/indexer/qsa 辅助） | 0.80 | 7.2% | GBSA 1.7% + compress 2.2% + QsaUnion 1.2% + indexer 其余 |
| ├ GDN | 0.62 | 5.6% | Recurrent/Conv1d/gating/l2norm |
| └ elementwise/cast/norm/embed/sampler | 1.09 | 9.8% | |
| TP 通信（AI_CPU 侧 HCCL 下发，83 次/步） | 1.63 | 14.7% | `HcclLaunchAicpuKernel` |
| 派发间隙 + 采样 + 图回放外壳 | 1.6–2.4 | 14–22% | 追踪臂 14.1 − 10.06 − 1.63 |
| **步墙（追踪臂）** | **14.1** | | `MODEL_WAIT_COMPLETE` ×8 |
| **步墙（客户端，权威）** | **11.1–11.6** | | 客户端 TPOT |

> 陷阱：`op_summary` 里 `Task Type=COMMUNICATION` 的 `hcom_allReduce_*` 是**整窗聚合行**（单行 24,904 µs），不能求和；通信只能用 AI_CPU 侧的 83 次/步 HCCL 下发 + 步墙残差界定。

### 1.3 算力/带宽/AI 与 pipe 利用率

- 峰值：HBM **1.21 TB/s**、Cube **371.8 TF/s**（bf16）。
- 每个 op 同时看：
  - **mte2_ratio**：HBM→片上搬运占比；
  - **vec_ratio**：Vector 单元占比；
  - **cube_ratio**：Cube 占比；
  - **AI = FLOPs / Bytes**：判断计算/带宽/延迟受限。
- 判断规则：
  - `cube` 接近峰值且 AI 高 → 计算受限；
  - `mte2` 接近峰值且 AI 低 → 带宽受限；
  - 两者都不高、vec 高但 BW 低 → **延迟/指令/向量受限**；
  - 两者都低、时间却长 → **gather/索引/启动受限**。

---

## 2. GBSA 链路

```text
HC mix
 ├─ qkv+gate 投影 [T,4608]                ①
 ├─ split_qkv_rmsnorm_mrope                ③
 ├─ indexer qk 投影 [T,640]                ②
 │   ├─ qsa_rmsnorm_mrope(q) [T,4,128]     ④
 │   └─ compress 4→1 group                 ⑤
 ├─ store raw key / rope position          ⑥
 ├─ store main K/V                         ⑥
 ├─ LightningIndexerV2 top-512             ⑩
 ├─ pack group indices [T,515]             ⑦
 ├─ prepare_qsa_gbsa_inputs / QsaUnion      ⑨
 └─ GenericBlockSparseAttention            ⑪
 └─ o_proj                                 ⑫
```

常量：

```text
token_topk = 2048, compress_ratio = 4 → block_topk = 512 groups
indexer: 4 heads × 128, kv_heads=1
GBSA: page=128, residual_block_mode=1
```

---

## 3. 已采纳：G2 压缩网格切分

### 3.1 问题

厂商 `_compress_qsa_groups_kernel` 一行一个 program，prefill 3840 行启动 3840 个；只有 `(pos+1)%4==0` 且 `compressed_slot>=0` 的行是活行（约 1/4），死行仍执行 4 次 load、RMSNorm、2 次 `tl.gather`、MRoPE，最后 mask 丢弃。

### 3.2 做法

- 只改 `row = tl.program_id(0)` 为 G2 定位器：`group_prefix`、二分 request、`phase`、`row`；
- grid = `ceil(rows/4)+num_requests`；
- vendor body 一字不改 → 逐位相等；
- prefix 每次现算（小 Triton kernel），不缓存，保证图 replay 跟随 `query_start_loc`；
- 非 fused/PCP 自动回退。

### 3.3 结果

| 场景 | vendor | G2 | 倍率 | 逐位 |
|---|---:|---:|---:|---|
| 8×480 | 366.9 µs | 107.7 | 3.41× | ✅ |
| 1×3840 | 392.9 µs | 134.8 | 2.91× | ✅ |
| 120×32 | 373.8 µs | 124.3 | 3.01× | ✅ |

后续 `static_range` 展开（VEC=1）在 1×3840 到 104.1 µs（3.55×），但代码已回退；G2 主收益不依赖它。

### 3.4 端到端 A/B（2026-12-09，此前未写入本文）

原始数据：`.work/qwen4/g2_e2e/g2_{A,A2,A3,A4}.json`、`g2_{B,B2,B3,B4}.json`、`g2_arm_{A,B}.log`、`g2stats_B.*`。

- 配置：TP2、4K 输入 / 128 输出、8 prompts/rep、3 rep/臂、`FULL_DECODE_ONLY`、关 prefix cache；A=vendor，B=G2（B 日志 `gbsa_compress=installed(ok)`，stats `mode=g2`、`ours_calls=320`、`vendor_calls=0`）。
- 数据清理：TTFT>250 ms 或 TPOT>13 ms 视为 co-tenant 尖峰。A 12 rep 中 11 个干净，B 12 中 8 个干净。

| 指标（干净 rep） | A vendor | B G2 | B−A |
|---|---:|---:|---:|
| TTFT mean | 219.58 ms | 214.56 ms | **−5.01 ms（−2.28%）** |
| TTFT median | 218.93 ms | 212.61 ms | −6.32 ms |
| TPOT mean | 11.59 ms | 11.35 ms | −0.25 ms（−2.1%） |
| 同序配对 | 7 对 | 6/7 B 更快 | 中位 −9.58 ms、均值 −7.01 ms |

注意：B 的尖峰比 A 多（4/12 vs 1/12），直接把所有 rep 平均会得到 B 更慢（234.9 vs 227.1 ms），所以只能看干净 rep 和配对；样本也只有 7 对。这个结果足以支持“G2 端到端为正”，但不足以把默认翻 on。2026-12-11 的 union E2E 也遇到同一 co-tenant 问题。

---

## 4. 优化后的算子账

### 4.1 Decode c1（单卡、每层、µs）

> `mte2%`/`vec%`/`cube%` 是 msprof 的 **per-program pipe 占比**；`cube_utilization` 是“cube 被 allocated 的时间”，不等于 `aic_mac_ratio`（真正做乘加）。`AI` 来自 `TABLES_decode_prefill_1360.md`；`—` 表示该次 profile 没给出可靠值。

| # | op | 基线 | G2 后 | 占 GBSA | mte2% | vec% | cube% | AI | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ① | qkv+gate | 17.96 | 17.96 | 18.8% | 86.2 | — | — | 1.0 | 带宽受限，已到顶 |
| ② | indexer qk proj | 4.93 | 4.93 | 5.1% | —（BW 43.7） | — | 11.45 | 1.0 | N=640 窄，权重太小 |
| ③ | split norm+rope | 6.03 | 6.03 | 6.3% | 1.0 | 99 | — | 0.1 | 向量/超越函数 |
| ④ | qsa norm+rope | 4.42 | 4.42 | 4.6% | 0.1 | 98 | — | 0.7 | 启动 + sin/cos |
| ⑤ | compress | 9.93 | **3.5** | 3.7% | 0.0 | 31 | — | 0.2 | 串行分组；G2 后已改善 |
| ⑥ | store ×4 | 8.80 | 8.80（4→2 可到 5.5） | 9.2% | 0.0 | — | — | 0.0 | 派发/index 税 |
| ⑦ | pack | 3.31 | 3.31 | 3.5% | 0.1 | — | — | 0.0 | 纯 index/padding |
| ⑧ | prep LI | 2.86 | 2.86 | 3.0% | 0.0 | — | — | 0.0 | 请求级元数据 |
| ⑨ | prepare GBSA | 4.72 | 4.72 | 4.9% | 0.0 | — | — | 0.0 | per-row 控制 |
| ⑩ | LightningIndexerV2 | 14.78 | 14.78 | 15.4% | 0.1 | — | 30 | 359.7 | M=4/串行 slot |
| ⑪ | GBSA attention | 24.47 | 24.47 | 25.5% | 10.1 | 44 | 21 | 260.0 | gather/延迟，L2 命中 |
| | **GBSA 专属合计（不含 ⑫）** | **102.2** | **95.8** | 100% | | | | | |
| ⑫ | o_proj | 9.34 | 9.34 | — | 73.7 | — | — | 1.0 | 带宽受限 |

- G2 后 GBSA 专属 **0.958 ms/步**（8.5% × 11.3 ms）；
- 若打开 store 4→2：**0.925 ms/步**（8.2%）；
- 若把 ⑫ 算进来：**1.05 ms/步**（9.3%）。

### 4.2 Prefill 4K（单卡、每层、µs）

| # | op | 基线 | G2 后 | 占 GBSA | mte2/BW% | vec% | cube% | AI | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ① | qkv+gate | 207.2 | 207.2 | 14.5% | 24.9 | — | 94.1 | 1035.5 | 计算 roofline |
| ② | indexer qk proj | 40.4 | 40.4 | 2.8% | 42.4 | — | 67.0 | 432.7 | N 窄，权重太小 |
| ③ | split norm+rope | 181.0 | 181.0 | 12.6% | 20.8 | 97.9 | — | 0.6 | 向量/超越函数 |
| ④ | qsa norm+rope | 106.3 | 106.3 | 7.4% | 2.7 | 97.5 | — | 2.0 | 启动/sin-cos |
| ⑤ | compress | 399.1 | **104–135** | 7.3–9.4% | 0.8 | 31 | — | 0.5 | 串行分组；G2 后已改善 |
| ⑥ | store ×4 | 88.4 | 88.4（4→2 可到 ~74） | 6.2% | 0.1 | — | — | 0.0 | 派发/index |
| ⑦ | pack | 48.4 | 48.4 | 3.4% | 12.0 | — | — | 0.0 | 索引/写回 |
| ⑧ | prep LI | 22.0 | 22.0 | 1.5% | 13.2 | — | — | 0.0 | 请求级 |
| ⑨ | prepare GBSA | 212.7 | 212.7 | 14.9% | 2.7 | — | — | 0.0 | per-row 控制 |
| ⑩ | LightningIndexerV2 | 109.3 | 109.3 | 7.6% | 2.6 | — | 27.85 | 2877.5 | M=4/串行 slot |
| ⑪ | GBSA attention | 312.3 | 312.3 | 21.8% | 8.3 | 46.8 | 13.1 | 426.6 | gather/延迟，L2 命中 |
| | **GBSA 专属合计（不含 ⑫）** | **1726.1** | **1431–1462** | 100% | | | | | |
| ⑫ | o_proj | 95.1 | 95.1 | — | 30.8 | — | 91.1 | 808.4 | 计算 roofline |

- G2 后 GBSA 专属 **14.3–14.6 ms/块**（8.1–8.3% × 176.9 ms）；
- store 4→2：约 **14.2 ms/块**；
- prefill 的 **pack + QsaUnionInputs** 已融合（prefill-only，raw groups 直拷，6 个形状逐位相等，默认关，`TILEINFER_QWEN4_GBSA_UNION_FUSE=1` 开启）：pack 40.4→约 7 µs/kernel，selection+union 737→675 µs/层，10 层约 **0.6 ms/块**；此前 1.6–1.9 ms 的估算作废（Union 仍要读 groups）。
- pack+prepare **decode** 融合重建后 kernel 1.24×，但服务 capture rows=3840、0 take（真实 prefill 不调 prepare），关闭；这与上面的 native Union 融合不是同一项。
- 若把 ⑫ 算进来：约 **15.3–15.6 ms/块**（8.6–8.8%）。


### 4.3 算力/带宽：关键 op 的量化

| op | 口径 | 计算 | 带宽 | 结论 |
|---|---|---:|---:|---|
| qkv ① decode | T=1，权重 18.9 MB | 18.9 MFLOP / 17.96 µs ≈ **1.05 TF/s** | 18.9 MB / 17.96 µs ≈ **1.05 TB/s（87%）** | 带宽受限，已到顶 |
| qkv ① prefill | T=3840 | 72.5 GFLOP / 207 µs ≈ **350 TF/s（94%）** | — | 计算受限，已到顶 |
| o_proj ⑫ decode | 8.39 MB | 8.39 MFLOP / 9.34 µs ≈ **0.90 TF/s** | **899 GB/s（74%）** | 带宽受限 |
| o_proj ⑫ prefill | T=3840 | 32.2 GFLOP / 95.1 µs ≈ **339 TF/s（91%）** | — | 计算受限 |
| indexer proj ② decode | N=640 | 2.62 MFLOP / 4.93 µs ≈ **0.53 TF/s** | **533 GB/s（44%）** | N 窄，cube 11.45% |
| indexer proj ② prefill | T=3840 | 10.07 GFLOP / 40.4 µs ≈ **249 TF/s（67%）** | — | cube 未满 |
| compress ⑤ prefill | G2 后 | 向量/标量为主 | ~4.9 MB / 104 µs ≈ **47 GB/s** | 远低于峰值；vec 31%，串行分组/控制受限 |
| split ③ prefill | 4608×T | 向量/超越 | ~35 MB / 181 µs ≈ **193 GB/s** | vec 97.9%，向量受限 |
| qsa norm ④ prefill | 4×128×T | 向量/超越 | ~3.9 MB / 106 µs ≈ **37 GB/s** | vec 97.5%，启动/sin-cos |
| prepare ⑨ prefill | 3840 行 | 控制/索引 | 7.9 MB / 212.7 µs ≈ **37 GB/s** | 表大小不敏感；per-row program |
| indexer ⑩ prefill | 4×128×960×T | 3.77 GFLOP / 109.3 µs ≈ **34.5 TF/s（9.3%）** | — | cube 27.85%，串行 slot |
| attention ⑪ decode | KV ~1–2 MiB | — | 40–80 GB/s（3–7%） | mte2 10.1%，gather 延迟 |
| attention ⑪ prefill | — | — | mte2 8.6% | cube 13.1%，gather/延迟 |

> 注意：`mte2_ratio`/`vec_ratio`/`cube_ratio` 是**单 program 的 pipe 占比**；G2 去掉死 program 后，活跃 program 的占比不变，但聚合有效带宽提高。不能把 per-program 占比直接当整卡利用率。

### 4.4 为什么这些利用率没拉满，分别怎么改

#### ② indexer qk projection：N=640 太窄，权重太小（②+① 融合已试，模型级无收益）

- decode：2.62 MFLOP / 4.93 µs = **0.53 TF/s**，533 GB/s（44%），cube 11.45%；
- prefill：10.07 GFLOP / 40.4 µs = **249 TF/s（67%）**，cube 67%；
- 根因：640 宽权重只有 2.5 MiB，28 个 block 每块 96 kB，**权重太小，摊不薄派发/流水启动成本**。

**②+① 融合已实现并实测，结论是模型级没有收益**：

- 纯 `F.linear` 原型：

  | T | 分开 | 融合 | 节省 |
  |---:|---:|---:|---:|
  | 1 | 26.33 µs | 13.65 | 12.68 |
  | 8 | 25.63 | 21.05 | 4.58 |
  | 3840 | 252.61 | 240.51 | 12.09 |

  逐位相等；看起来很有希望。
- 但接进模型（加载后拼接权重、indexer 取 fused 尾切片）后：
  - FUSE0 基线：TTFT 207.85 / 226.84 ms，TPOT 11.09 / 11.11 ms；
  - FUSE1：TTFT 211.74 ms（另一 rep 319 为 co-tenant 噪声），TPOT 11.24 / 11.29 ms；
  - **TPOT 反而慢 ~1.5%，TTFT 没有可归因收益**；服务第三个 rep 因同机作业 engine dead，未继续。
- 根因（已定位，不是“融合方向错”）：
  1. **线性方法被绕过**：Ascend 的 `AscendUnquantizedLinearMethod` 在加载后把权重转成 **NZ 布局**，`apply` 调 `torch.ops.vllm.unquantized_gemm`；我们却用 `F.linear` + 拼接后的权重，既不是 NZ 的合法合并，也绕过了 vendor GEMM。
  2. **并行 op 被绕过**：`AscendQKVParallelLinear.forward` 优先走 `self.custom_op.apply(input_)`（列并行/通信融合）；替换成普通 `F.linear` 后，这部分优化丢失。
  3. **输出布局不满足下游**：融合输出 `[T,5248]`，主 qkv 切片 `[T,4608]` 的 row stride=5248，**非连续**；`_main_fused_norm_rope_eligible` 要求 `qkv.is_contiguous()`，于是主 qkv 的 fused norm+rope 快路径回退。indexer 尾切片也要 reshape/copy。
  4. **权重拼接时机**：在 `process_weights_after_loading` 之后拼接，拿到的是 NZ 权重，直接 `cat` 不保证是合法的融合 NZ 布局。
- 正确做法：实现 vendor 级 `AscendFusedQKVIndexerLinear`（类似 NVIDIA `Qwen4ExpQSAQKVIndexerLinear`）：
  - 继承/复用 `AscendMergedColumnParallelLinear`，`output_sizes=[q,k,v,index*TP]`；
  - 权重 loader 把 `indexer.index_qk_proj.weight` 映射到第 4 个 shard（replicated）；
  - 走 `AscendUnquantizedLinearMethod` + `unquantized_gemm` + `custom_op`，保留 NZ 和通信融合；
  - 输出侧要么让下游接受 strided qkv，要么在 AscendC epilogue 里直接写两个连续 buffer；
  - 仅此才可能拿到原型里的 12 µs；用 Python `F.linear` 拼权重是错误路径。
- 第二版（更正确的 decode-only 实现）：
  - 在 `AscendUnquantizedLinearMethod.process_weights_after_loading` 之前捕获 ND 权重；
  - `fused_nz = maybe_trans_nz(cat([qkv_nd, index_nd], 0))`；
  - decode（T≤16）走融合 GEMM，主 qkv/index 尾切片各自 `.contiguous()`；prefill 回退原双投影；
  - 服务实测：FUSE2 TPOT **11.12 / 11.15 / 11.13 ms** vs 基线 **11.09 / 11.10 / 11.11 ms**，TTFT 也没有可归因收益；日志确认 `decode fused projection first layer`。
  - 结论：即使走 NZ + decode-only，**模型级仍然没有收益**；融合后的 5248 宽 GEMM 不如 vendor 两个专用 linear 的 tiling/custom path，copy/branch 也吃掉了原型里的 12 µs。
- 第三版（vendor 模块）：在 `process_weights_after_loading` 里构造 `AscendMergedColumnParallelLinear(output_sizes=[q,k,v,index*TP])`，复制 ND 权重并让它做 NZ/custom forward。结果：融合第一层后 worker 在 KV cache 初始化阶段报 `ERR02005 DIST internal error` 退出——**在加载完成后临时构造 vendor 并行模块会扰动 TP/分布式状态**，不能这样接。
- 最终结论：②+① 的正确实现必须在**模型 init 阶段**就替换成带 weight-loader 映射的 fused 模块，而不是加载后拼权重/临时建模块；这个工作量已经超过 0.1–0.3 ms/块的收益，**暂不做**。

#### ⑩ LightningIndexerV2：不是 GEMM 不饱和，是串行块遍历

- prefill：11.31 GFLOP / 109.3 µs = **103.5 TF/s（27.85%）**，`cube_utilization=27.85`；
- decode：14.78 µs，`cube_utilization=30`，算力只有 0.05%；
- 根因：`indexer_n_heads=4` → M=4；每个候选块的索引要查表、逐块算点积；**瓶颈是块索引/串行遍历，不是矩阵乘**。

**改法**：

- 不能靠“把循环改成批量矩阵乘”——vendor 已经按 L1 block 批量做（见 §8.2 的源码审计）；
- 可行方向：
  1. **减少候选块**：分层/粗到细选择，先只对一部分候选打分；
  2. **降精度**：indexer score 用 fp8，减少数据/提高吞吐（需精度评估）；
  3. **自定义 fused score+topk**：把打分和选择在一个 kernel 里完成，不落 score（我们试的 Triton score-only 慢 5×，只有 CANN/AscendC 级重写才可能赢）；
- 收益：decode 0.15 ms/步、prefill 1.09 ms/块；风险高，优先级低于 TopK 预算/选择刷新。

#### ⑪ GBSA attention：不是带宽没拉满，是 L2/流水掩盖了 gather

- decode 24.47 µs，`mte2=10.1%`、`vec=44%`、`cube_utilization=21`；
- 如果按 32 MB 估，32 MB / 24.47 µs ≈ 1.31 TB/s，已经超过峰值——说明大量 KV 命中 L2；
- 我们做了局部性实验：连续/stride-2/随机 sparse_idx 的时间几乎一样（139.8/139.65/138.32 µs），**gather 局部性不敏感**；
- vendor kernel 已经有 `PRE_LAUNCH=2`、`KV_OFFSET_PRE_LAUNCH=2`、`KV_OFFSET_STAGES=4`、多级 L1/UB 流水（见 §8.2）。

**改法**：

- 加 prefetch/page 合并**不会**再降低时间（已经验证）；
- 能降的只有：
  1. **减少选中 group 数**：TopK 预算 512→384/256，或 selection refresh；
  2. **降精度**：KV fp8（长上下文更有意义，需精度评估）；
  3. **融合**：把 softmax/PV/输出重排进一步合并（vendor 已经做了很多）；
- 收益：attention 2× 也只有 prefill ~1.5 ms/块、decode ~0.12 ms/步。

#### ③/④ 向量/超越函数受限：vec 98–99%，但带宽只有 1–20%

- `split_qkv_rmsnorm_mrope`：84 kB / 6.03 µs = 14 GB/s，vec 99%；
- `_qsa_rmsnorm_mrope`：3 kB / 4.42 µs = 1 GB/s，vec 98%；
- 根因：RMSNorm + MRoPE 的 **sin/cos 查表、超越函数、标量地址**，不是搬数。

**改法**：

1. **融进 ①/② 的 GEMM epilogue**：投影输出直接做 norm+rope，省一次 launch 和中间读写；需要自定义 GEMM，风险中；
2. **预计算 rope 表**：cos/sin 放在 L2/UB，减少每次查表；
3. **多 token/多 head 批处理**：一个 program 处理多个 token，摊薄启动和 sin/cos；
4. 收益：prefill 约 0.5–1.0 ms/块，decode 约 0.02–0.04 ms/步。

#### ⑥/⑦/⑨ 启动/索引受限：少字节、多 kernel

- store ×4：512 B / 8.8 µs，纯派发税；
- pack：2 kB / 3.31 µs，纯 index；
- prepare：4.72 µs，per-row 控制；
- 根因：**kernel 数量多、每个都小**，不是带宽。

**改法**：

1. **合并 kernel**：store 4→2 已实现；prefill 的 pack + QsaUnionInputs 已融合（跳过 pack，默认关，约 0.6 ms/块）；decode pack+prepare 重建 kernel 1.24× 但 0 take，关闭；compress+store 需要 staging 解决 ring 竞争；
2. **图捕获/静态 kernel/SuperKernel**：减少 launch 间隙；
3. **把 index 生成与消费者融合**：pack 的 515 宽中间缓冲、prepare 的 row_table 复制都可以省；
4. 收益：单项 0.1–0.6 ms/块，但风险/复杂度不同。

> 通用提醒：`mte2_ratio` 是 block 平均、`cube_utilization` 是 allocated 时间、`AI` 对非 GEMM 是名义值；判断瓶颈要同时看时间、带宽%、算力%、pipe 占比和源码/实验，不能只看一个指标。


---

## 5. 通信与派发

### 5.1 Decode

- **83 次 HCCL 下发/步**，约 **1.63 ms/步** 的 AI_CPU 下发时间；
- 结构上约每层 2 次 row-parallel all-reduce（40×2+3）；
- GBSA 10 层约占 20 次，即 **~0.39 ms/步** 的下发量级；但通信与 kernel 可重叠，**不能直接加到 0.96 ms GBSA 上**；
- 1596 个计算 kernel/步，中位 2.6 µs，40% <5 µs；派发间隙（追踪臂）1.6–2.4 ms，客户端残差 1.0–1.5 ms；
- GBSA 的 11 个 op/层 ×10 层 ≈ 110 次 launch；store 4→2 可减 20 次，compress+store 融合可再减。

### 5.2 Prefill

- profile 的通信归因主要来自 decode c1；prefill 没有同口径的 AI_CPU 下发数据；
- 结构上每层仍有 2 次 row-parallel all-reduce，4K prefill 的通信通常被长 GEMM 覆盖；
- 不建议把 decode 的 1.63 ms 直接外推到 prefill。

---

## 6. 瓶颈分析

### 6.1 Decode

GBSA 专属 95.8 µs/层：

- **attention 24.5 µs（25.5%）**：mte2 10.1%、vec 44%、cube_utilization 21%，gather/延迟受限；
- **qkv 18.0 µs（18.8%）**：mte2 86.2%，带宽到顶，不可压；
- **indexer 14.8 µs（15.4%）**：M=4、cube_utilization 30%、串行 slot；
- **store/pack/prepare 17.6%**：4+1 次 launch，派发/index 税；
- **compress 3.5 µs（3.7%）**：G2 后已不是瓶颈；
- **o_proj 9.3 µs（另计）**：mte2 73.7%，带宽到顶。

端到端：GBSA 0.96 ms/步（8.5%）；**HCCL 1.63 ms + 间隙 1.6–2.4 ms + HC/MoE/dense ~7.5 ms** 才是主矛盾。

### 6.2 Prefill

GBSA 专属 1431–1462 µs/层：

- **attention 312 µs（21.8%）**：cube 13.1%、mte2 8.6%，gather/延迟受限；
- **prepare 213 µs（14.9%）**：37 GB/s 但表大小 1–31 MB 时间几乎不变，per-row program 控制流受限；
- **qkv 207 µs（14.5%）**：cube 94.1%，计算 roofline，不可压；
- **split 181 µs（12.6%）**：vec 97.9%，向量/超越函数受限；
- **indexer 109 µs（7.6%）**：cube 27.85%，M=4/串行；
- **qsa norm 106 µs（7.4%）**：vec 97.5%，启动/sin-cos；
- **compress 104–135 µs（7.3–9.4%）**：G2 后已大幅下降；
- **store 88 µs（6.2%）**：4 次 launch，派发/index；
- **pack 48 µs（3.4%）**：索引/写回；
- **o_proj 95 µs（另计）**：cube 91.1%，计算 roofline。

端到端：GBSA 14.3–14.6 ms/块（8.1–8.3%）；prefill 大头仍是 **HC ~38%、MoE ~19%、dense GEMM ~13%**。

### 6.3 一句话

- **GBSA 内部**：decode 是“attention 延迟 + qkv 带宽 + indexer/store 派发”；prefill 是“attention gather + prepare 控制流 + qkv/split 向量与计算”；
- **GBSA 外部**：decode 是 HC/MoE/dense/HCCL；prefill 是 HC。GBSA 已从 9.7% 降到 ~8.1%，继续抠的端到端收益有限。

---

## 7. 已试但未采纳（证据保留）

| 项 | 结果 | 原因 |
|---|---|---|
| compress 多组/program（A） | 2/4/8 组均更慢；G=1 最优 | 减少 program 并行度；960 program 已足够 |
| compress 2D `[4,128]` | v2/v3 更慢；v1 static_range 1×3840 +7% | 4 行本来连续；tile/掩码/归约成本高 |
| producer group-major | 主路径本来就 4×128 连续；跨 chunk 才分裂 | 无访存事务减少；改 cache/ring/store 风险大 |
| 3D `[G,4,128]` | pool 21.24/21.15/22.01/21.07 µs，完全持平 | 960 program 已打满；pool 仅占 compress ~20% |
| pack+prepare 融合（decode） | 重建 kernel 188.6→152.2 µs（1.24×）；服务 capture rows=3840 但 0 take | 真实 prefill 不调 prepare；关闭 |
| pack + QsaUnionInputs 融合（prefill） | **已实现**；raw groups 直拷，6 个形状 `union_idx/count/exact` 逐位相等；pack 40.4→约 7 µs/kernel，selection+union 737→675 µs/层 | 默认关；10 层约 0.6 ms/块；clean E2E A/B 待空闲窗口 |
| prepare 多行 | 2D R=1 209.77…；串行 R=4 203 vs vendor 183–186 | per-row 512 宽工作是主项；减少 program 反而降并行 |
| ②+④ epilogue | 未做 | ④ 已是 `triton_qsa_rmsnorm_mrope`；② 是 `ReplicatedLinear`，无 epilogue 钩子；真融合要自定义 GEMM |
| ⑤+⑥ compress+store | 未做 | raw/rope store 必须在 compress 之后（ring 读写竞争）；compressed store 已融合；4→2 已有 |
| ④ 调参 | bh=4/warps=1 最优 115.16 µs（raw） | bh=8/16 更慢；raw 省的是 host 派发，不是 kernel |
| attention page/warps 扫描 | 无安全旋钮 | page 128 有硬校验；layout/residual 是语义参数；op 不暴露 warps |
| 自定义 radix topk | 正确；N=2048/8 行 51.4 vs torch 27.8；N=8192 92.7 vs 16.5 | 16 遍扫描太慢 |
| 直接调用 DeepSelect | 正确；N=8192 8 行 18.1 µs vs torch 21.9 | 原生算子快；应直接复用 |
| score-only + DeepSelect | score 端：手动 63.9/164.9/285.2/1037.9 µs；dot 55.6/120.2/194.9/689.7；大 M R=32 434.5 + DeepSelect 115.4 = 549.9 vs vendor 109.3 | score 计算/gather 慢 5×；score 物化不是瓶颈 |
| TopK 预算/vendor flag 服务 A/B | 未完成 | 同机 co-tenant，无干净双卡窗口 |

---

## 8. 后续建议（修正版）

你说得对：上一版“后续建议”里的大部分其实已经做过，而且效果不好。GBSA 内部已经没有高 ROI 的新点，修正后的结论如下。

### 8.1 已经做过、明确不要再做

| 项 | 结果 |
|---|---|
| prepare 多行/2D/串行 | 2D R=1 209.77 µs；串行 R=4 203 µs vs vendor 183–186；**更慢** |
| compress 多组/program（A） | G=2/4/8 全部更慢；G=1 最优 |
| compress 2D/3D/group-major | 2D/3D 更慢；group-major 主路径本来就连续；3D pool 完全持平 |
| pack+prepare decode 融合 | 21.5 µs 持平；decode 无收益 |
| ④ kernel 调参 | `BLOCK_HEADS=4, num_warps=1` 已最优；bh=8/16 更慢 |
| ②+① qkv/indexer 投影融合 | 原型 1.9×；模型 FUSE1 TPOT 11.24/11.29、FUSE2 decode-only 11.12/11.15 vs 基线 11.09/11.10，**均无收益**；FUSE3 vendor 模块在 KV 初始化阶段 DIST error；已回退 |
| ②+④ epilogue | ④ 已是融合算子，② 是 `ReplicatedLinear`；真融合要自定义 GEMM，不做 |
| ⑤+⑥ compress+store | raw/rope store 必须在 compress 之后（ring 竞争）；compressed store 已融合；4→2 已有 |
| 自定义 radix topk | 正确但比 torch/DeepSelect 慢 3–5× |
| score-only + DeepSelect | 大 M R=32 仍是 434.5 + 115.4 = 549.9 µs vs vendor 109.3；慢 5× |

### 8.2 真正还没做、但需要接受高风险/低收益的

1. **TopK 预算 512→384/256 / selection refresh**：这是唯一还能同时影响 indexer+pack+prepare+attention 的杠杆，但属于**精度换性能**，不是 kernel 优化；必须先做质量评估。当前服务 A/B 因 co-tenant 未完成。
2. **attention gather 的自定义 CANN/AscendC 预取/page 合并**：源码审计 + 局部性实验表明，**这个方向已经在 vendor kernel 里做了，继续改没有空间**。
   - **源码证据**：`generic_block_sparse_attention_kernel_arch35.h` 里已经有：
     - `PRE_LAUNCH = 2`：QK/PV 提前 2 个 tile 发射；
     - `KV_OFFSET_PRE_LAUNCH = 2`、`KV_OFFSET_STAGES = 4`：下一批 KV offset 提前准备，4 级环形缓冲；
     - `UB_S_OTMP_BUF_STAGES = 2`、`pL1BufNum_`/`vL1BufNum_` 多级 L1/UB 缓冲；
     - 主循环在算当前 tile 的同时准备 `kvBlockIdx + KV_OFFSET_PRE_LAUNCH` 的 offset，QK/softmax/PV 交错执行。
   - **局部性实验**（合成 q=1、8 heads、256 dim、512 groups、seq=4096；wrapper 含 prepare/metadata，只看相对值）：

     | sparse_idx 形态 | attention 时间 |
     |---|---:|
     | 连续 group 0..511 | 139.80 µs |
     | stride-2 group 0,2,...,1022 | 139.65 µs |
     | 随机排序 512 个 group | 138.32 µs |

     **三种局部性完全一样**。如果 gather 延迟是瓶颈，随机/跨页应该明显变慢；实际不变，说明现有 `PRE_LAUNCH`/多级缓冲已经把 gather 藏住了。
   - **结论**：再加一层“预取”只会增加 traffic，不会减少 attention 时间；`PRE_LAUNCH` 是编译期常量，改它要重编 CANN built-in op，而局部性实验显示没有收益，**不做**。
   - **attention 剩余时间**：decode 是 vec 44%、cube_utilization 21%、mte2 10.1%；prefill 是 vec 46.8%、cube_utilization 13.1%、mte2 8.6%。瓶颈是 softmax/vector/cube 和 metadata，不是 gather 带宽。
3. **compress+raw store 的 staging 方案**：不是简单融合；需要中间 staging 或 barrier 解决 ring 覆盖，复杂度高、收益 ~0.4–0.5 ms/块，暂不优先。
4. **pack+prepare prefill（decode prepare）**：重建 kernel 1.24×，但真实 prefill 不调 prepare，0 take；关闭。另见 §7 的 **pack + QsaUnionInputs**：prefill-only raw-group 路径已实现，默认关（E2E 后再翻默认）。
5. **out.fill 缩窄 / cu_query 复用**：<0.1 ms/块，只算清理；raw-group 融合已经去掉 pack，剩下的 fill/contiguous 约 16 µs/层。

### 8.3 真正的下一步在 GBSA 外

- decode：HC ~24%、MoE ~27%、dense ~24%、HCCL 1.63 ms + 间隙 1.6–2.4 ms；
- prefill：HC ~38%、MoE ~19%、dense ~13%；GBSA 只有 ~8%。

**结论：GBSA 内部继续投入大概率是负结果；要么做 TopK 预算/精度这类算法变更，要么转 HC/MoE/HCCL。**

---

## 9. 数据来源

- 基线 profile：`PROFILE_qwen4_native.md`、`PROFILE_qwen4_walkthrough.md`、`TABLES_decode_prefill_1360.md`（zxs/qwen4）
- 基线热点表：`docs/notes/qwen4-op-profile.md`
- G2：`docs/notes/qwen4-op-profile.md` 中的 P0 行；单算子 366.9→107.7、392.9→134.8、373.8→124.3 µs；端到端原始数据与汇总：`.work/qwen4/g2_e2e/`（2026-12-09）
- 未采纳实验：本报告 §7（原 `qwen4-gbsa-compress-g2.md`、`qwen4-gbsa-pack-prepare-fusion.md`、`qwen4-gbsa-prepare-multirow.md`、`qwen4-gbsa-attention-experiments.md` 已合并到此）
- prefill pack + QsaUnionInputs 融合：`docs/notes/qwen4-gbsa-union-fuse.md`；测试 `tests/test_qwen4_gbsa_union_fuse.py`
