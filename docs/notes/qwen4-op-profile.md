# Qwen4-35B-A3B 热点总表、Roofline 与优化状态（TP2 / Ascend 950PR）

> 日期：2026-12-10
> 范围：Qwen4-35B-A3B，40 层 = 30 GDN + 10 GBSA；TP2；decode c1 + prefill 4K。
> 峰值：Cube **371.8 TFLOP/s**（bf16）、HBM **1.21 TB/s**、ridge point **305 FLOP/B**。
> 绝对时间取**未开 profiler 的客户端臂**；份额/pipe 取追踪臂（profiler 会放大 1.2–3.2×）。
> 相关深挖：
> - HC：`docs/notes/qwen4-hc.md`、`docs/notes/archive/qwen4-hc/`
> - GBSA：`docs/notes/qwen4-sparse-attention.md`

---

## 0. 结论速览

| 结论 | 数字 |
|---|---|
| decode 设备 kernel | **10.06 ms/步**；客户端 TPOT **11.1–11.6 ms** |
| decode 三大头 | **MoE 27.2% + HC 24.4% + 稠密 GEMM 23.5%**，合计约 75% |
| decode GBSA | full attention 类别 **0.795 ms/步（7.9%）**；GBSA 专属（含 qkv、不含 o_proj）约 **0.96 ms/步（8.5%）** |
| prefill 4K | **176.9 ms/块**；HC **47.5%**、MoE **23.2%**、dense **10.7%**、full attention **8.3%** |
| 已落地优化 | GBSA compress G2：2.9–3.4×，端到端 −2.3% TTFT（**默认 on**）；HC combine+mix：prefill TTFT **−10~12%**（默认 off） |
| 最大瓶颈 | decode：HC/MoE/dense/HCCL；prefill：HC（84 ms/块） |
| GBSA 判断 | kernel 级基本做完；只剩 TopK 预算/selection refresh 这类精度换性能的方向 |

---

## 1. 测量方法（先看口径，否则结论会错）

### 1.1 两个臂

| 臂 | 用途 |
|---|---|
| 客户端臂（不开 profiler） | **绝对时间唯一权威**：TTFT、TPOT、步墙 |
| 追踪臂（msprof） | op 份额、kernel 次数、pipe 利用率；时长被放大 |

profiler 开销（必须随结论引用）：

| 场景 | 不开 | 开 | 倍率 |
|---|---:|---:|---:|
| decode c1 TPOT | 11.58 ms | 14.3 ms | **1.24×** |
| 4K prefill TTFT | 272.8 ms | 671–877 ms | **2.5–3.2×** |
| decode c128 TPOT | 56.5 ms | 216.6 ms | 3.8× |

### 1.2 指标定义：pipe 占比不是整卡利用率

msprof 对每个 kernel 记录的是“**各个硬件 pipe 在这段时间里有多忙**”，不是“整张卡用了百分之几”。

| 指标 | 直观含义 | 高了说明 |
|---|---|---|
| `mte2_ratio` | HBM→片上搬运 pipe 的忙碌时间占比 | 在等数据/搬数据；高 + AI 低 = 带宽受限 |
| `vec_ratio` | Vector 单元忙碌时间占比 | 在做 elementwise/norm/sigmoid/sin-cos/gather；高 = 向量/指令受限 |
| `cube_ratio` | Cube（矩阵乘）忙碌时间占比 | 在算 GEMM；高 + AI 高 = 计算受限 |
| `scalar`/index | 标量地址、循环、index 指令 | 高 = 控制/索引受限（profile 不一定单独列） |
| `AI = FLOPs/Bytes` | 每搬 1 byte 做多少 FLOP | 和 ridge 305 比：高→计算型，低→带宽/延迟型 |

关键区别：

- **pipe 占比是“单个 program 的时间分数”**；多个 program 可以同时跑，pipe 可以重叠，所以 `mte2+vec+cube` 可以 >100%，不能当整卡利用率相加；
- `cube_utilization` 是 “cube 被 allocated 的时间”，不等于 `aic_mac_ratio`（真正做乘加的比例）；
- `BW%`/`compute%` 是**整卡达成率**（bytes/time ÷ 1.21 TB/s、FLOPs/time ÷ 371.8 TF/s），和 per-program 的 pipe 占比不是一回事；
- 对 Vector/Scalar 为主的算子，`cube` 天然接近 0，**不能拿 cube 算力利用率评价它**；应看 `vec_ratio`、指令/超越函数成本、`bytes/time` 和启动/索引开销。

一个类比：kernel 像一家厨房，MTE2 是传菜员、Vector 是切配、Cube 是烤箱。pipe 占比是“每个岗位有多忙”，不是“餐厅翻台率”；传菜员 90% 忙不代表烤箱也在工作。

**判断规则**：

| 现象 | 结论 | 改法 |
|---|---|---|
| cube 高 + AI 高 | 计算受限 | 提高 tiling/降精度/融合，别加带宽优化 |
| mte2 高 + AI 低 | 带宽受限 | 减字节/量化/融合，别加算力优化 |
| vec 高 + BW 低 | 向量/指令/超越函数受限 | 融合 epilogue、预计算 rope、批 token、少 sin/cos |
| mte2/vec/cube 都低、时间却长 | gather/索引/启动受限 | 合并 kernel、图捕获、减少 program、向量化 index |

**对 Vector/Scalar 算子怎么算“利用率”**：

- 用 `vec_ratio` 当 Vector pipe 占用率；
- 用 `bytes/time ÷ 1.21 TB/s` 当有效带宽；
- 用“时间 / 有效工作量”看启动/索引税；
- 不要用 FLOPs/371.8 TF/s 去评价 split/norm/store/pack：它们的 FLOPs 很少，峰值是 Cube 的，不是 Vector 的。

### 1.3 通信口径

- `op_summary` 里 `Task Type=COMMUNICATION` 的 `hcom_allReduce_*` 是**整窗聚合行**，不能求和；
- decode 用 **AI_CPU 侧 HCCL 下发次数/时间 + 步墙残差** 界定通信；
- 通信和 kernel 可重叠，不能把 HCCL 下发直接加到 kernel 合计上。

### 1.4 测试陷阱（HC/GBSA 都踩过）

1. **必须关 prefix caching**，否则 4K prompt 命中缓存，TTFT 假低；
2. Triton/custom op 首次跑形状会 JIT，前 1–2 轮偏慢，要预热；
3. 同机 co-tenant 会漂移，必须 **ABBA + 中位数**；
4. profiler 会放大 kernel，绝对时间只信客户端臂。

---

## 2. 模型结构

### 2.1 40 层排列

```text
Layer 0..2   : GDN（linear attention）
Layer 3      : GBSA（block sparse / full attention）
Layer 4..6   : GDN
Layer 7      : GBSA
... 重复 10 次 ...
Layer 36..38 : GDN
Layer 39     : GBSA
```

`full_attention_interval=4`：**30 GDN + 10 GBSA**；40 层都有 MoE。
op_summary 计数验证：`RecurrentGatedDeltaRule` 30 次/步、`GenericBlockSparseAttention` 10 次/步、`MoeInitRoutingV3` 40 次/步。

### 2.2 一层骨架：HC 把残差流变成 4 条

```text
[T,8192] 4 条流
  ├─ HC(attn).combine  _hc_combine_final_kernel
  ├─ HC(attn).mix      TextGatedResidual  [T,8192] → [T,2048]   ★ 8.49 MB 权重
  ├─ 注意力 block（GDN 或 GBSA）                [T,2048] → [T,2048]
  ├─ HC(mlp).combine
  ├─ HC(mlp).mix       TextGatedResidual  [T,8192] → [T,2048]
  ├─ MoE block（40 层都有）
  └─ [T,8192] 交给下一层
```

- 每层 **2 次 mix + 2 次 combine**；模型末尾再 +1 次 mix；
- HC 是 checkpoint 的训练结构，不是可选优化；
- 只有 block 内部是 2048 宽，进出都是 8192 宽。

### 2.3 一次 decode step 的调用次数（单卡）

| 算子 | 次数/步 | 作用 |
|---|---:|---|
| `TextGatedResidual` | 81 | 每层 2 次 HC mix + 末尾 1 次 |
| `_hc_combine_final_kernel` | 80 | 每层 2 次 HC combine |
| `MatMul_MatMulV3` | 242 | qkvz/qkv/o_proj/router/shared/β 等 dense GEMM |
| `GroupedMatmulV5` | 80 | MoE gate_up + down，各 40 次 |
| `MoeInitRoutingV3` | 40 | MoE token 重排 |
| `SwiGlu` | 80 | routed + shared expert |
| `MoeGatingTopK` | 40 | 路由打分 + top-8 |
| `MoeFinalizeRoutingV2` | 40 | MoE 归并 |
| `RecurrentGatedDeltaRule` | 30 | GDN 递推 |
| `CausalConv1d` | 30 | GDN 短卷积 |
| `fused_gdn_gating_kernel` | 30 | β/decay 门控 |
| `l2norm_fwd_kernel2` | 60 | GDN 的 q、k 各一次 |
| `GenericBlockSparseAttention` | 10 | GBSA 注意力 |
| `LightningIndexerV2` | 10 | GBSA 选块打分 |
| **计算 kernel 合计** | **1596** | 中位约 2.6 µs |

---

## 3. 类别汇总

### 3.1 Decode c1（单卡）

设备 kernel **10.06 ms/步**；客户端 **11.1–11.6 ms**。

| 类别 | ms/步 | 占设备 kernel | 主要算子 | 瓶颈 |
|---|---:|---:|---|---|
| **MoE** | **2.741** | **27.2%** | GMM gate_up/down + routing + SwiGLU + finalize | decode 只读 8 专家，权重流 43.5% 带宽 |
| **HC 门控残差** | **2.454** | **24.4%** | TextGatedResidual ×81 + combine ×80 | 延迟受限；8.49 MB 只有 302 GB/s |
| **稠密 GEMM** | **2.363** | **23.5%** | MatMul/Mm 242 次/步 | M=1 GEMV，好的已 73–89% |
| full attention | 0.795 | 7.9% | GBSA + indexer + QSA 辅助 | 准备链 > 注意力 |
| GDN | 0.619 | 6.2% | Recurrent + Conv1d + gating + l2norm | 几微秒小 kernel |
| elementwise | 0.632 | 6.3% | Add/Mul/SwiGLU/Cast | launch/带宽 |
| cast/copy | 0.266 | 2.6% | Transpose/TensorMove | 布局 |
| norm | 0.111 | 1.1% | LayerNorm/RMSNorm | 向量 |
| embed/sampler | 0.083 | 0.8% | Embedding/TopK | 小算子 |
| **合计** | **10.06** | | | |

另有 **HCCL 下发 1.63 ms/步（83 次/步）** 和 **派发间隙 1.6–2.4 ms/步**；客户端残差约 1.0–1.5 ms。

> G2 后 GBSA 专属（含 qkv、不含 o_proj）约 **0.96 ms/步**；full attention 类别约 **0.73 ms/步**。

### 3.2 Prefill 4K（1 块 3840 token，单卡）

| 类别 | ms/块 | 占比 | 主要算子 | 瓶颈 |
|---|---:|---:|---|---|
| **HC 门控残差** | **84.02** | **47.5%** | TextGatedResidual ×162 + combine ×160 | 延迟/小算子；8.49 MB 权重重读 |
| **MoE** | **41.04** | **23.2%** | GMM gate_up/down + routing + finalize | 32.2 GB 权重，95% 带宽，已到顶 |
| **稠密 GEMM** | **18.89** | **10.7%** | qkv/o/in_proj/shared/lm_head | 不少已 90%+ 算力 |
| full attention | 14.64 | 8.3% | GBSA + 8 个准备 kernel | 准备链是注意力的 4.5× |
| GDN | 9.43 | 5.3% | ChunkGatedDeltaRuleFwd + conv/gating | 不是主矛盾 |
| elementwise + cast/copy | 7.85 | 4.4% | Add/Mul/Cast/Slice | launch/带宽 |
| norm / embed | 1.04 | 0.6% | LayerNorm/Embedding | 小算子 |
| **合计** | **176.9** | | | |

对应 **41.8–43.4 µs/token**；TTFT 固定项约 `a=36.2 ms/请求 + b=60.9 ms/块`。
> HC combine+mix 融合打开后，真实 3840 prefill 的 TTFT 约 **176–186 ms**（基线 ~208 ms，**−10~12%**）；decode 不走该门控。

---

## 4. 逐算子

### 4.1 HC：combine 与 mix

#### combine（`_hc_combine_final_kernel`）

```text
output = residual_4streams + block_output[:, None, :] * injection_weight[:, None]
```

- 输入 `[T,8192] + [T,2048] + [T,4]`，输出 `[T,8192]`；
- decode 只搬 **36.9 kB**，实测 **2.13 µs**；
- 只有 4 个 block 工作，纯延迟/派发项。

#### mix（`TextGatedResidual`）

内部相位：

```text
8192 → 4×2048
  → 每条流 GroupedGemmaRMSNorm
  → down 8192→256
  → SiLU(/4)
  → up 256→8192
  → sigmoid 门
  → 门 × 归一化流，4 流平均 → 2048
  → 同时算 injection
```

- 权重：down 4 MiB + up 4 MiB + gate 64 KiB + gamma 32 KiB ≈ **8.49 MB**；
- decode 实测 **28.19 µs/次**，302 GB/s（24.8%），AI≈1.0；
- 4 个串行相位之间等依赖，T=1 没有别的 token 填洞；
- 每层 2 次，decode 81 次/步、prefill 81 次/块。

**判定**：延迟受限；优化方向是融合相位/合并 combine+mix，而不是“提高带宽”。

### 4.2 GDN：18 个步骤（decode 单层 183.75 µs）

| # | 步骤 | 算子 | decode µs | 说明 |
|---:|---|---|---:|---|
| 1 | HC(attn).combine | `_hc_combine_final_kernel` | 2.13 | 派发税 |
| 2 | HC(attn).mix | `TextGatedResidual` | 28.19 | 延迟受限 |
| 3 | qkvz 投影 | `MatMulV3 [1,2048]×[6144,2048]` | 23.11 | 1090 GB/s（89.3%），到顶 |
| 4 | causal conv1d | `CausalConv1d` | 4.78 | gather/小算子 |
| 5 | l2norm(q) | `l2norm_fwd_kernel2` | 1.96 | 1 block，派发 |
| 6 | l2norm(k) | `l2norm_fwd_kernel2` | 1.96 | 同上 |
| 7 | β/decay | `fused_gdn_gating_kernel` | 6.30 | 向量 |
| 8 | delta 递推 | `RecurrentGatedDeltaRule` | 5.63 | 188 GB/s，15.4% |
| 9 | gated out norm | `_layer_norm_fwd_1pass` | 3.70 | 向量 |
| 10 | o_proj | `MatMulV3` | 9.34 | 899 GB/s（73.7%） |
| 11 | HC(mlp).combine | 同 1 | 2.13 | 派发 |
| 12 | HC(mlp).mix | 同 2 | 28.19 | 延迟 |
| 13 | MoE gate | `MoeGatingTopK` | 2.78 | 名义 AI 254，不是 GEMM |
| 14 | MoE 重排 | `MoeInitRoutingV3` | 10.62 | index/派发 |
| 15 | GMM gate_up | `GroupedMatmulV5` | 20.31 | 826 GB/s（67.7%） |
| 16 | SwiGLU | `SwiGlu` | 2.19 | 小算子 |
| 17 | GMM down | `GroupedMatmulV5` | 27.10 | 310 GB/s（25.4%） |
| 18 | MoE 归并 | `MoeTokenUnpermute` | 3.33 | 小算子 |

GDN 单层合计 **183.75 µs**，×30 = **5.51 ms/步**；真正的小算子（4–9）合计 0.62 ms/步（5.6%）。

### 4.3 GBSA：选块链路 + 注意力

GBSA 专属（含 qkv、不含 o_proj）decode **约 95.8 µs/层**，prefill **1431–1462 µs/层**（G2 后）。

| # | 算子 | decode µs | prefill µs | mte2% | vec% | cube% | AI | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ① | qkv+gate | 17.96 | 207.2 | 86.2 | — | — | 1.0 | 带宽到顶 |
| ② | indexer qk proj `[T,640]` | 4.93 | 40.4 | BW 43.7 | — | 11.45 | 1.0 | N=640 窄 |
| ③ | split norm+rope | 6.03 | 181.0 | 1.0 | 99 | — | 0.1 | 向量/超越函数 |
| ④ | qsa norm+rope | 4.42 | 106.3 | 0.1 | 98 | — | 0.7 | 启动/sin-cos |
| ⑤ | compress | 3.5（G2） | 104–135（G2） | 0.0 | 31 | — | 0.2 | 串行分组；G2 后已改善 |
| ⑥ | store ×4 | 8.80 | 88.4 | 0.0 | — | — | 0.0 | 派发/index |
| ⑦ | pack | 3.31 | 48.4 | 0.1 | — | — | 0.0 | 索引/padding |
| ⑧ | prep LI | 2.86 | 22.0 | 0.0 | — | — | 0.0 | 请求级 |
| ⑨ | prepare GBSA | 4.72 | 212.7 | 0.0 | — | — | 0.0 | per-row 控制 |
| ⑩ | LightningIndexerV2 | 14.78 | 109.3 | 0.1 | — | 30 | 359.7 | M=4/串行 slot |
| ⑪ | GBSA attention | 24.47 | 312.3 | 10.1 | 44 | 21 | 260.0 | L2/流水掩盖 gather |
| ⑫ | o_proj | 9.34 | 95.1 | 73.7 | — | — | 1.0 | 带宽到顶 |

关键结论：

- decode 下准备链（③–⑩）**55.3 µs/层**，是注意力 24.47 µs 的 **2.26×**；
- prefill 下准备链 **1412.6 µs/层**，是注意力 312.3 µs 的 **4.5×**；
- **选块成本 > 注意力成本**，是 Qwen4 最反直觉的一笔开销；
- `GenericBlockSparseAttention` 的 32 MB/1.31 TB/s 估算已作废：主 KV 读取约 1–4 MiB，局部性实验连续/跨步/随机时间一致（139.8/139.65/138.32 µs），说明 **L2/流水已掩盖 gather，不是带宽瓶颈**；
- G2 后 compress 从 399 µs/层降到 104–135 µs/层（2.9–3.4×），**compress 不再是首位**；剩余大头是 attention、prepare、split、qkv。

### 4.4 MoE：6 个 kernel

> MoE 的算子表、发射、通信和优化优先级见 `docs/notes/qwen4-moe-analysis.md`。

```text
gate 路由 → 重排 → gate_up GMM → SwiGLU → down GMM → 归并
```

| 阶段 | decode 每层每卡 | prefill 4K | 判定 |
|---|---:|---:|---|
| decode（8 专家） | 权重 24 MiB，47.4 µs，531 GB/s（43.5%） | — | 带宽未满，可优化 |
| prefill（256 专家） | — | 768 MiB，693.8 µs，1160 GB/s（95%） | 已到顶，只能减字节 |
| prefill 8K | — | 768 MiB，~1390 µs（估），95% | 同上 |

decode 1 token 只读 8/256 专家：**1.007 GB/步/卡**，权重流下界 0.826 ms；实测两组合计 1.896 ms → 531 GB/s。
prefill 3840×top-8=30720 槽位，256 专家全活跃，32.2 GB/块，95% 带宽，kernel 无空间。
**方向：量化/减少字节，或提高 decode 每专家 token 数。**

### 4.5 其他

| 算子 | 作用 | 判定 |
|---|---|---|
| dense `MatMulV3` | qkv/o/in_proj/shared/lm_head | 242 次/步，M=1 GEMV；好的 73–89% |
| `SwiGLU` | gate×up | 2.2 µs，单独优化无意义 |
| `Cast/Slice/ZerosLike` | dtype/layout/清零 | elementwise/launch |
| `CausalConv1d` | GDN 短卷积 | 4.7 µs，gather |
| `fused_gdn_gating` | β/decay | 6.3 µs，向量 |
| `l2norm` | q/k 归一化 | 2 µs，1 block，派发 |
| `RecurrentGatedDeltaRule` | GDN 状态 | 5.6 µs，15% 带宽 |
| `LightningIndexerV2` | GBSA 选块 | 14.8 µs，cube 30%，串行 |
| `GenericBlockSparseAttention` | 块稀疏注意力 | 24.5 µs，L2/流水掩盖 gather |

---

## 5. 利用率与 Roofline

### 5.1 单算子利用率（decode c1）

| 算子 | 达成带宽 | 峰值% | 达成算力 | 算力% | AI | 判定 |
|---|---:|---:|---:|---:|---:|---|
| qkvz 投影 | 1090 GB/s | **89.3%** | 1.09 TF/s | 0.29% | 1.0 | 带宽到顶 |
| GBSA qkv | 1052 GB/s | **86.2%** | 1.05 TF/s | 0.28% | 1.0 | 带宽到顶 |
| o_proj | 899 GB/s | **73.7%** | 0.90 TF/s | 0.24% | 1.0 | 带宽 |
| GMM gate_up | 826 GB/s | 67.7% | 0.83 TF/s | 0.22% | 1.0 | 带宽 |
| GMM down | 310 GB/s | 25.4% | 0.31 TF/s | 0.08% | 1.0 | 带宽未满 |
| HC mix | 302 GB/s | 24.8% | 0.30 TF/s | 0.08% | 1.0 | 延迟（串行相位） |
| HC combine | 17 GB/s | 1.4% | 0 | 0% | 0 | 派发税 |
| l2norm | 4 GB/s | 0.3% | 0 | 0% | 0.8 | 1 block，纯派发 |
| CausalConv1d | 15 GB/s | 1.3% | 0 | 0% | 0.4 | gather |
| RecurrentGDN | 188 GB/s | 15.4% | 0.09 TF/s | 0.03% | 0.5 | 小 kernel |
| LightningIndexer | 1 GB/s* | 0% | 0.199 TF/s | 0.05% | 359 | 串行块遍历 |
| GBSA attention | 40–80 GB/s | 3–7% | — | — | 260 | L2/流水掩盖 gather |

\* 显式字节不含 KV cache/块表；GBSA 不再用 32 MB/107% 的错误估算。

### 5.2 三个例子

1. **qkvz 投影**：25 MB 权重 / 23.1 µs = 1090 GB/s（89.3%），AI=1，带宽到顶；优化只能减字节/融合，不能“提高利用率”。
2. **HC mix**：8.49 MB / 28.2 µs = 302 GB/s（24.8%），AI=1；4 个串行相位在等依赖，是**延迟受限**；应融合相位/合并调用。
3. **GBSA attention**：显式字节很小，mte2 10.1%、vec 44%、cube 21；连续/随机 sparse_idx 时间一样，是**L2/流水掩盖后的延迟/向量受限**，不是带宽。

### 5.3 为什么单算子达不到 100%

- M=1 GEMV：权重流可以贴峰值，但算力利用率天然低；
- 小算子：只有 1–4 个 block 工作，派发/启动占主导；
- 串行相位：norm→down→silu→up→sigmoid 之间等依赖；
- gather/索引：地址生成和 L2 命中决定，不是 HBM 带宽；
- profiler 放大：追踪臂的时长不能当客户端墙钟。

---

## 6. 当前优化状态

### 6.1 HC（代码已有较多改动，默认仍 gated）

| 项 | 状态 |
|---|---|
| Python 重组 HC（`hc_mix_opt.py`） | 单算子 T≥1024 快 15–23%，**端到端持平**，不采用 |
| 自建 CANN custom op（Phase A） | 可构建、数值一致、性能对齐；不是主线 |
| **Triton combine+mix 融合** | **主线正收益**：单算子 T=3840 **460–464 µs vs CANN 1072–1081 µs（0.43×）**；真实 4K prefill TTFT **208→176–186 ms（−10~12%）**；TPOT 持平/略好（10.8–10.9 vs 11.4） |
| 默认/门控 | `TILEINFER_QWEN4_HC_COMBINE_MIX=1` 开启（默认 off）；`..._MIN_T=1024`；仅 prefill；capture/异常回退 |
| 数值 | 与两步路径 bitwise；与 CANN `mixed_rel≈0.0026`；`torch.compile(fullgraph=True)` 通过 |
| 代码 | `bridge/qwen4_hc.py`（runtime_gate 改 fp32/cosine 手算）、`qwen4_hc_combine_mix.py`（单 op）、`qwen4_hc_combine.py`、`qwen4_hc_stats_channel.py`、`tools/qwen4_hc/` |
| 测法 | 必须关 prefix cache、ABBA、丢首轮、中位数；冷启动要预热 |

> 结论：HC 的 **prefill** 有真实 −10~12% TTFT；decode 不走融合，HC 仍占 decode 24.4%。上线前还需多窗口 A/B + 数值门。

### 6.2 GBSA（G2/store/union 默认 on；其余多为负结果）

| 项 | 状态 |
|---|---|
| **G2 compress 网格切分** | **已落地，默认 on**：2.9–3.4×（367–393→104–135 µs/层），逐位相等；decode 9.93→3.5 µs/层；端到端见 `qwen4-sparse-attention.md` §3.1；`=0` 关闭 |
| compress 多组/2D/3D/group-major | 全部更慢或持平；G=1 最优 |
| pack+prepare **decode** 融合 | decode 21.5 µs 持平；prefill 不调 prepare（0 take）；关闭 |
| compress + raw/rope ring store 融合 | 单算子 358.6 vs 380.1 µs/层（−21.5），6 形状 bitwise；**G2 安装时自动 off，G2 关时默认 on**；E2E 未测 |
| pack + QsaUnionInputs **prefill** 融合 | 单算子有效：pack 40.4→约 7 µs，selection+union 737→675 µs/层，逐位相等；**默认 on**（叠加 E2E 为正；单独 E2E 在噪声内） |
| store 4→2 | 墙钟 3840 行 59.11→33.61 µs、decode 45.14→33.36；bitwise；**默认 on** |
| prepare 多行 | 2D/串行都更慢；vendor 单行最好 |
| ②+① 投影融合 | 原型 1.9×；模型 FUSE1/FUSE2 均无收益；已回退 |
| ④ 调参 | `BLOCK_HEADS=4, warps=1` 已最优 |
| ②+④ / ⑤+⑥ | 接口/ring 竞争，不可行/不安全 |
| attention gather 预取/page 合并 | vendor 已有 `PRE_LAUNCH=2`、`KV_OFFSET_STAGES=4`；局部性实验不敏感，无空间 |
| 自定义 radix topk / score-only + DeepSelect | radix 慢 3–5×；score 端慢 5×；只有 sampler 适合 DeepSelect |
| 剩余方向 | TopK 预算 512→384/256 / selection refresh（精度换性能）；pack+prepare prefill（约 0.37% TTFT） |

> 详细数据、方法、未采纳实验：`docs/notes/qwen4-sparse-attention.md`。

### 6.3 通信与派发

- decode：**83 次 HCCL 下发/步，1.63 ms/步**；GBSA 10 层约 20 次，约 0.39 ms 量级，可重叠；
- 1596 个计算 kernel/步，中位 2.6 µs，40% <5 µs；派发间隙 1.6–2.4 ms（追踪臂），客户端残差 1.0–1.5 ms；
- prefill 没有同口径 AI_CPU 下发数据；结构上每层 2 次 row-parallel all-reduce，通常被长 GEMM 覆盖。

---

## 7. 瓶颈排序与建议

### Decode

1. **MoE 27.2%**：decode 只读 8 专家，43.5% 带宽；量化/提高每专家 token 数；
2. **HC 24.4%**：延迟受限；combine+mix 融合主要帮 prefill，decode 仍 vendor；
3. **稠密 GEMM 23.5%**：好的已 73–89%，只能减字节/融合；
4. **HCCL 1.63 ms + 间隙 1.6–2.4 ms**：比 GBSA 剩余空间大；
5. GBSA ~8.5%：只剩 TopK 预算/selection refresh，且是精度换性能。

### Prefill

1. **HC 47.5%**：combine+mix 融合已证明 −10~12% TTFT；继续做 up-epilogue/单遍 RMSNorm；
2. **MoE 23.2%**：95% 带宽到顶，只能量化/减字节；
3. **稠密 GEMM 10.7%**：多数 90%+ 算力；
4. **GBSA 8.3%**：prepare/prefill 融合、TopK 预算；kernel 级基本结束。

### 一句话

**decode 的战场是 HC/MoE/dense/HCCL；prefill 的战场是 HC；GBSA 已经从 9.7% 降到约 8%，剩余只值得做 TopK 预算和 pack+prepare prefill，不值得继续抠 compress/prepare/②+①。**

---

## 8. 数据与复现

- 基线 profile：`/home/userlist/zxs/TileInfer/.work/qwen4/profile/PROFILE_qwen4_native.md`、`PROFILE_qwen4_walkthrough.md`、`TABLES_decode_prefill_1360.md`
- HC：`docs/notes/qwen4-hc.md`；A/B：`tools/qwen4_hc/ab_e2e.py`；数据：`docs/notes/archive/qwen4-hc/data/`
- GBSA：`docs/notes/qwen4-sparse-attention.md`
- 服务启动：`tools/qwen4_hc/serve_qwen4.py`；测试必须 `--no-enable-prefix-caching`、ABBA、每轮换 seed、预热 Triton。
