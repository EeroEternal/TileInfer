# Qwen4 稀疏注意力（GBSA/QSA）优化总表

> 2026-12-11。本文是 Qwen4 稀疏注意力的**唯一入口**，合并并取代：
>
> - `qwen4-gbsa-optimization-final.md`
> - `qwen4-indexer-attention-baseline.md`
> - `qwen4-gbsa-union-fuse.md`
>
> 旧文已移到 `docs/notes/archive/qwen4-sparse-attention/`，保留原始 profile、源码审计和
> 实验细节。本文只回答三件事：**哪些改动有效、数据是什么；哪些无效、为什么；哪些还没做完**。
>
> 范围：Qwen4-35B-A3B 的 10 层 GBSA/QSA（LightningIndexerV2 → compress → store →
> pack → prepare → Union → GBSA attention → o_proj）。HC/MTP 是模型级工作，不在本文范围，
> 见 §7 的链接；DeepSeek-V4.1 的稀疏注意力是另一模型族，不合并。

## 0. 一页结论

### 0.1 有效改动（单算子实测为正，且已落地/可落地）

| # | 改动 | 作用域 | 单算子实测 | 端到端实测 | 正确性 | 状态 |
|---|---|---|---|---|---|---|
| 1 | **G2 compress 网格切分** | prefill + decode | 366.9→107.7 µs（3.41×）、392.9→134.8 µs（2.91×）、373.8→124.3 µs（3.01×）；decode 9.93→3.5 µs/层 | 4K/128：干净 rep A 219.58→B 214.56 ms，**−2.28% TTFT**；配对 7 对中位 −9.58 ms（6/7 B 更快）；TPOT 11.59→11.35 ms | 逐位相等 | 已落地，**默认 on** |
| 2 | **pack + QsaUnionInputs prefill 融合** | prefill-only | pack 40.4→约 7 µs；selection+union 737→675 µs/层；连续窄 buffer 再省 12.05 µs/层；10 层约 0.6–0.72 ms/块 | 4K/128 interleaved：A 221.22 vs B 222.22 ms，配对中位 −0.80 ms，4/8 B 更快 | 6 个形状逐位相等 | 已落地，**默认 on**（叠加 E2E 为正；单独 E2E 在噪声内） |
| 3 | **`static_range` VEC=1** | prefill compress | 1×3840 134.8→104.1 µs（3.55×） | 未测（代码已回退） | 与 G2 同一 kernel body | **未落地** |
| 4 | **compress + raw/rope ring store 融合** | prefill compress+store | 8×480：base3 387.8 / base2 380.1 → fused **358.6 µs/层**（省 21.5–29.2 µs）；6 个形状逐位相等 | 未测（按要求先做单算子） | ring/rope/compressed cache 全部 bitwise | 已落地，**G2 安装时自动 off；G2 关时默认 on** |
| 5 | **连续 515 Union buffer（去 `.contiguous()`）** | prefill-only | Union build 177.63→**165.58 µs**，省 12.05 µs/层；10 层约 0.12 ms/块 | 真实 4K prefill 冒烟成功（rows=3411, width=515） | `packed.contiguous() is packed`；Union 输出与宽 buffer 一致 | 已落地，随 union，**默认 on** |
| 6 | **store 4→2（raw/rope + K/V）** | decode/prefill | 墙钟 3840 行 59.11→33.61 µs（−25.5）；32 行 45.14→33.36（−11.8）；bitwise | 未单独做 E2E；叠加 E2E 含它 | 两段各自保留 mask，逐位相等 | 已落地，**默认 on** |

> 口径：只要**单算子或原型 kernel** 实测为正就进本表；“状态”列说明是否落地、是否命中、
> 模型/端到端是否有收益。**原型有效 ≠ 可上线优化**；0 take、模型路径绕过、vendor 已覆盖的
> 条目单独列在 0.1.1，不放进本表。叠加 E2E 见 §3.5（TTFT 中位 −5.36 ms，6/8；TPOT 单次持平）。

#### 0.1.1 原型正收益但不可落地 / 无新增（不算有效改动）

| 项 | 单算子/原型 | 为什么不能算有效改动 |
|---|---|---|
| pack+prepare decode 融合 | 188.6→152.2 µs（1.24×） | 服务 **0 take**；真实 prefill 不调 prepare，实际 decode pack+prepare 仍 21.5 µs 持平 |
| ②+① qkv/index 投影融合 | T=1 26.33→13.65 µs；T=3840 252.61→240.51 µs | 模型路径走 NZ/custom path/strided 输出，原型 F.linear 不在 dispatch 上；FUSE1/FUSE2 无收益；FUSE3 `ERR02005 DIST internal error` |
| M=4 query-row batching | 纯 matmul 19.23→14.18 µs（1.36×） | prefill vendor 已按 4×rows 批处理；decode 跨 request 无法共享 K；没有新增可落地改动 |

这三项只证明“原型 kernel 本身快”，不证明能在模型里落地；因此不算有效改动，也不算
“单算子无收益”，单独列在这里。


#### 0.1.1a 详情

> 这三项的原型 kernel 有正收益，但不能落地/没有新增；因此**不计入 §0.1 有效改动**，
> 也不放进“单算子无收益”的 §0.2，单独记录在这里。

**pack+prepare decode 融合**

- 原型：把 pack 与 decode 的 `prepare_qsa_gbsa_inputs` 合成一个重建 kernel，
  188.6→152.2 µs（1.24×）；
- 真实服务：capture rows=3840，但融合 kernel **0 take**；真实 prefill 不调 prepare，
  decode 的 pack+prepare 仍是 21.5 µs 持平；
- 结论：原型 kernel 有效，实际路径未命中，**未落地**。详见
  `docs/notes/archive/qwen4-sparse-attention/qwen4-gbsa-optimization-final.md` §7/§8。

**②+① qkv/index 投影融合**

- 原型：`qkv_proj` 与 `indexer qk proj` 合成一个 F.linear：
  T=1 26.33→13.65 µs，T=3840 252.61→240.51 µs；
- 模型：FUSE1 TTFT 207.85/226.84→211.74 ms、TPOT 11.09/11.11→11.24/11.29 ms；
  FUSE2 TPOT 11.12/11.15/11.13 vs 基线 11.09/11.10/11.11 ms，均无收益；
- 原因：模型路径走 NZ/custom path/strided 输出，原型 F.linear 不在实际 dispatch 上；
  FUSE3 在 KV cache 初始化报 `ERR02005 DIST internal error`；
- 结论：原型有效，模型未落地。**未落地**。

**M=4 query-row batching**

- 原型：纯 matmul M=4→16 19.23→14.18 µs（1.36×）；
- 但 prefill vendor 已按 4×rows 批处理，decode 跨 request 无法共享 K；
- 结论：没有新增可落地改动，**vendor 已覆盖**。

**附：直接调用 vendor DeepSelect**

- N=8192、8 行：vendor DeepSelect 18.1 µs vs torch 21.9 µs；
- 结论：原生算子本身更快，应直接用 vendor；这不是新增融合/改动，所以不列“优化项”。

### 0.2 没有效果 / 已关闭（单算子中性或负收益）

| 项 | 关键数据 | 结论 |
|---|---|---|
| prepare 多行 | 2D R=1 209.77 µs；串行 R=4 203 µs vs vendor 183–186 µs | 更慢，关闭 |
| compress 多组/2D/3D/group-major | 2/4/8 组更慢；2D 1×3840 +7%；3D pool 21.07–22.01 µs 持平 | 关闭，G=1 最优 |
| 自定义 radix topk | N=2048/8 行 51.4 vs torch 27.8 µs；N=8192 92.7 vs 16.5 µs | 慢 3–5×，关闭 |
| score-only + DeepSelect | 大 M 434.5+115.4=549.9 µs vs vendor 109.3 µs | 慢 5×，关闭 |
| TopK 预算 512→384/256 | 4K TTFT 228.9/231.0/229.3 ms，TPOT 11.21/11.21/11.17 ms；16K/32K 也无稳定收益 | 关闭 |
| sorted prepare | 4K 185.8→218.2 µs；32K TPOT 65.05→72.73 ms（慢 12%） | 关闭（128K 无干净 baseline） |
| aux stream | 微基准 248.4→267.6 µs（更慢）；MTP M=2 21.23→39.37 µs；图捕获三版全失败 | 关闭 |
| int8/fp8 indexer | recall 0.9957/0.9893；140.14/135.89 µs vs bf16 128.76 µs | 性能负，关闭 |
| group packing | QK 17.10/18.61/19.17/19.09 µs；PV 19.86/13.77/17.23/14.14 µs，无稳定收益 | 关闭 |
| attention 预取/page 合并 | vendor 已有 `PRE_LAUNCH=2`、`KV_OFFSET_STAGES=4`；局部性实验不敏感 | 关闭 |

### 0.3 已实现但未测 / 阻塞

| 项 | 状态 | 原因 |
|---|---|---|
| KV fp8 / KV int8 | 不可用 | `QSA GBSA requires matching Q/K/V dtypes` |
| selection refresh | 不可用（图模式） | `skip_topk` 是 Python bool，`FULL_DECODE_ONLY` 捕获固定行为 |
| ①+③ GEMM epilogue | 未落地 | vendor GEMM 没有 epilogue 钩子；自写 Triton GEMM 最好 1.08× vendor（BM=128/BN=256/BK=64，maxerr 0）。qkv 35.4 MB 写+读约 47 µs + 1 launch 约 15 µs，扣掉 GEMM 慢的约 17 µs，净上限约 45 µs/层≈0.45 ms/块；完整 MRoPE epilogue 复杂，**不是快做项** |
| ②+④ epilogue | 未做 | ② 是 `ReplicatedLinear`，无 epilogue 钩子 |
| ②+① FUSE3 | 失败 | `ERR02005 DIST internal error`（KV cache 初始化阶段） |
| sparse_idx int16 | 不可用 | CANN GBSA ABI 是 int32 |
| MTP n=3 / IndexShare | n=2 inconclusive（8.30 vs 8.34 ms，抖动 1.45 ms）；n=3 启动失败 | 需 10+ rep 或 kernel 计数 |
| 128K sorted | 不能下结论 | vendor out=64 的干净 baseline 被 co-tenant 打断 |
| prefill 图捕获 | 已试，**收益不明确** | `FULL_AND_PIECEWISE` 捕获 PIECEWISE 4/4 + FULL 4/4，输出一致；4K TTFT 210.88→209.72 ms（−0.5%，配对中位 −0.52、均值 −1.16、stdev 2.00、4/8 B 更快）。默认仍 `FULL_DECODE_ONLY`，可用 CLI opt-in |


### 0.4 当前默认

| 功能 | 开关 | 默认 | 说明 |
|---|---|---|---|
| G2 compress | `TILEINFER_QWEN4_GBSA_COMPRESS=1` | **on** | 单算子/叠加 E2E 均为正；`=0` 关闭 |
| store 4→2 | `TILEINFER_QWEN4_GBSA_STORE=1` | **on** | 墙钟实测；`=0` 关闭 |
| compress+store | `TILEINFER_QWEN4_GBSA_COMPRESS_STORE=1` | **off**（G2 装时自动关；G2 关时默认 on） | 与 G2 互斥；单算子 358.6 vs 380.1 |
| pack+Union | `TILEINFER_QWEN4_GBSA_UNION_FUSE=1` | **on** | 逐位相等；叠加 E2E 为正；`=0` 关闭 |
| union A/B 文件开关 | `TILEINFER_QWEN4_GBSA_UNION_FUSE_FILE` | 未设置 | 仅测试用：`0` vendor，`1` fused |
| MTP / HC | 各自文档 | 见 §7 | 不在本文范围 |

---

## 1. 术语与链路

GBSA 每层（10 层）实际链路：

```text
qkv+gate ①
  └─ indexer qk projection ②
  └─ split norm+rope ③
  └─ qsa norm+rope ④
  └─ compress ⑤        # 每 4 个 token 压成 1 个 compressed key
  └─ store ⑥ ×4        # raw key / rope / main K/V 等
  └─ pack ⑦            # 选中 group 写入 [rows, 515]
  └─ prepare LI ⑧
  └─ prepare GBSA ⑨
  └─ LightningIndexerV2 ⑩  # 打分 + topk，vendor fused
  └─ GBSA attention ⑪
  └─ o_proj ⑫
```

- **prefill**：`rows` 是 token 数；4K prefill 的客户端 TTFT 约 220 ms（本机）。
- **decode c1**：`rows` 是请求数；TPOT 约 11.2 ms。
- **单算子**：msprof / Triton microbench 的 kernel 时间，通常是每层。
- **端到端**：客户端 `vllm bench serve` 的 TTFT/TPOT，含 host、采样、通信和调度。
- **逐位相等**：与 vendor 路径的输出张量 bitwise 相同。

---

## 2. 测量口径（先看这一节再看数字）

### 2.1 单算子

**单算子测试** = 把某一个 kernel / op 单独拿出来，用固定输入在 NPU 上重复 launch，测它的
耗时和正确性。它不跑模型，不含请求调度、HCCL、采样、host 同步、co-tenant 噪声。

- 它回答：“这个 kernel 本身快不快、结果对不对？”
- 它**不**回答：“模型会不会变快？”
- 三个层次：**单算子** → **模型内实际命中/调用** → **端到端 TTFT/TPOT A/B**。
  单算子正收益是必要条件，不是充分条件；如果 kernel 在真实路径里 0 take、被 vendor
  路径绕过、或 vendor 已经做了同样的事，模型不会变快。

- 来源：`docs/notes/qwen4-op-profile.md`、`.work/qwen4/` 原始 profile；
- 时间单位 µs/层，除非另注；
- pipe 占比是 **per-program** 占比，不是整卡利用率；
- 单算子收益不能直接加到端到端，必须看 §2.2。

### 2.2 端到端

- 客户端 `vllm bench serve`，TP2，4K 输入 / 128 输出（除注明）；
- `--no-enable-prefix-caching`，`FULL_DECODE_ONLY`，8 prompts/rep，c1；
- 记录 TTFT、TPOT；G2 的 E2E 使用 2026-12-09 的 4 组 A/B 原始 JSON；
- **clean rep**：TTFT > 250 ms 或 TPOT > 13 ms 视为 co-tenant 尖峰；
- 同臂不同启动之间可能有 10–15 ms 漂移，因此优先看**同序配对**，不要只看全量均值。

### 2.3 证据等级

每个数字都标注：

- **实测-单算子**：有原始 profile/microbench；
- **实测-端到端**：有客户端 JSON/日志；
- **估算**：由 profile 占比、launch 数或层数推算，不是实测；
- **未测**：没有数据。

本文 §0.1 只放实测；估算只在 §4 出现并明确标注。

---

## 3. 有效改动（单算子实测为正）

### 3.1 G2 compress 网格切分

#### 问题

vendor `_compress_qsa_groups_kernel` 一行一个 program，prefill 3840 行启动 3840 个；只有
`(pos+1)%4==0` 且 `compressed_slot>=0` 的行是活行（约 1/4），死行仍执行 4 次 load、
RMSNorm、2 次 gather、MRoPE，最后 mask 丢弃。

#### 做法

- `row = tl.program_id(0)` 改为 G2 定位器：`group_prefix`、二分 request、`phase`、`row`；
- grid = `ceil(rows/4) + num_requests`；
- vendor body 一字不改 → 逐位相等；
- prefix 每次现算（小 Triton kernel），不缓存，保证图 replay 跟随 `query_start_loc`；
- 非 fused/PCP 自动回退。

#### 单算子（实测）

| 场景 | vendor | G2 | 倍率 | 逐位 |
|---|---:|---:|---:|---|
| 8×480 | 366.9 µs | 107.7 | 3.41× | ✅ |
| 1×3840 | 392.9 µs | 134.8 | 2.91× | ✅ |
| 120×32 | 373.8 µs | 124.3 | 3.01× | ✅ |

decode compress：9.93 → **3.5 µs/层**（实测）。

`static_range` 展开（VEC=1）在 1×3840 到 104.1 µs（3.55×），但代码已回退，**未落地**。

#### 端到端 A/B（实测，2026-12-09）

配置：TP2、4K 输入 / 128 输出、8 prompts/rep、3 rep/臂、`FULL_DECODE_ONLY`、关 prefix
cache。A=vendor，B=G2；B 日志确认 `gbsa_compress=installed(ok)`，stats 为
`mode=g2`、`ours_calls=320`、`vendor_calls=0`。

原始数据：`.work/qwen4/g2_e2e/`（`g2_{A,A2,A3,A4}.json`、`g2_{B,B2,B3,B4}.json`、
`g2_arm_{A,B}.log`、`g2stats_B.*`）。

| 指标（clean rep） | A vendor | B G2 | B−A |
|---|---:|---:|---:|
| TTFT mean | 219.58 ms | 214.56 ms | **−5.01 ms（−2.28%）** |
| TTFT median | 218.93 ms | 212.61 ms | −6.32 ms |
| TPOT mean | 11.59 ms | 11.35 ms | −0.25 ms（−2.1%） |
| 同序配对 | 7 对 | 6/7 B 更快 | 中位 −9.58 ms、均值 −7.01 ms |

另有 **B-only 复跑**：209.69 / 203.71 / 216.93 ms，TPOT 11.27 / 11.09 / 11.27 ms；没有同窗口 A，
只作旁证，不并入上表。

**必须带上的限制**：

- A 12 rep 中 11 个干净，B 12 中 8 个干净；B 的 co-tenant 尖峰更多（TTFT 256–300 ms），
  直接全量平均会得到 B 更慢（234.9 vs 227.1 ms）；
- 只有 7 对同序样本；
- 单算子预测约 2.6–2.9 ms/块（约 1.2–1.3% TTFT），实测 clean 均值 −2.28% 偏大，不能把
  2.28% 当作稳定常数；
- 叠加 interleaved E2E 中位 −5.36 ms（6/8）支持它；G2 **默认 on**。

证据等级：单算子实测 + 端到端实测（样本有限）。

pack+union 的组件级收益与 E2E null 结果见 §3.2。

### 3.2 pack + QsaUnionInputs prefill（单算子正收益，E2E 未见收益）

#### 问题

vendor prefill 链路是：

```text
LightningIndexerV2 -> pack_qsa_group_indices_npu -> qsa_union_inputs
```

`pack` 把选中的 group ID 写入 `compact_indices` 前 `block_topk` 列，后 3 列写当前不完整
group 的 token tail。Union 的 kernel **只读前 `block_topk` 列**，尾部由
`visible_lengths` 自行推导；尾部只服务 decode/MTP 的 `prepare_qsa_gbsa_inputs` 和
`fia_short`。因此 prefill-only 步可以跳过 pack。

#### 为什么逐位相等

- 3840 行 prefill，complete group 槽位 1,441,280 个；
- LightningIndexerV2 在这些槽位内全部有效，槽位外全部 `-1`；
- Union 过滤负 ID，并按 `visible_lengths // 4` 过滤；
- 把 raw groups 拷进同一缓冲前 512 列，tail 留 `-1`，Union 输出与 pack 路径 bitwise 相同。

设备测试：`tests/test_qwen4_gbsa_union_fuse.py`，6 个形状的
`union_idx / union_count / exact_mask` 全部相等：

| 形状（requests × rows） | 结果 |
|---|---|
| 1×3840 | equal |
| 1×1024 | equal |
| 3×480 = 1440 | equal |
| 33+32+32 = 97（非 4 对齐、非 8 对齐） | equal |
| 4×256 = 1024 | equal |
| 2×2048 = 4096（额外手工） | equal |

#### 单算子（实测）

| 组件 | vendor | 融合 | 说明 |
|---|---:|---:|---|
| pack kernel，3840 行 | 40.4 µs | 约 7 µs（copy） | launch 1→1；去掉 pack 的 per-row 标量 |
| selection+union，3840 行 | 736.7 µs | 675.1 µs | 每层约 −62 µs |
| 10 层折算 | — | — | 约 0.6 ms/块（约 0.3% TTFT） |

早先“1.6–1.9 ms/块”的估算作废：Union 仍然要读 groups，融合省的是 pack 的读改写和一次
launch，不是整条中间缓冲往返。

#### 连续窄 buffer：去掉 Union 前的 `.contiguous()`

- 问题：`selected_indices` 是 2051 宽，Union 只读前 515；`selected_indices[:, :515]` 跨行
  stride=2051，`build_qsa_union_inputs_from_compact` 里的 `.contiguous()` 会 launch 一次 copy；
- 做法：prefill-only（`qsa_skip_pack`）时，每层用一个 persistent `[rows, 515]` int32
  连续 buffer；selection 直接写它，Union 直接读它；`packed.contiguous() is packed`，**没有 copy**；
- 实测（3840 行，per-call sync，ABBA 6 轮）：
  - strided 2051 输入：**177.63 µs**
  - 连续 515 输入：**165.58 µs**
  - 省 **12.05 µs/层**，10 层约 **0.12 ms/块**（约 0.05% TTFT），少一次 copy launch；
  真实 4K prefill 冒烟：`rows=3411 width=515`，日志 `gbsa_union narrow buffer active`，请求成功；
- 只在 prefill-only/Union raw-group 路径使用；decode/MTP 仍用 2051 宽 buffer；
- 测试：`tests/test_qwen4_gbsa_union_fuse.py::test_narrow_union_buffer_is_contiguous_and_reused`；
  数据：`.work/qwen4/union_fuse_ab/narrow_bench.json`。

#### 集成与门控

- provider：`tileinfer/providers/capability/gbsa_union.py`；
- bridge：`tileinfer/bridge/qwen4_gbsa_union.py`；
- 只用于 prefill-only 且非 MTP `skip_topk`；混合 prefill/decode 保留 vendor pack；
- `compact_indices` 保持 `[rows, 515]`，Union ABI 不变，不需要改 CANN；
- 默认 on；`TILEINFER_QWEN4_GBSA_UNION_FUSE=0` 关；
- 连续窄 buffer 随 Union 一并安装（patch `_run_qsa`/`_dispatch_qsa`），没有独立开关；
- prefill-only 的 launch：pack→copy 是 1→1（没有净减）；narrow 去掉 Union 前的 contiguous copy，净 **−1 次/层**。device 时间：pack 48.4→约 7 µs，narrow −12.05 µs。
- 测试用 per-step 文件开关 `TILEINFER_QWEN4_GBSA_UNION_FUSE_FILE`（`0`/`1`），生产不设置。

#### 端到端 interleaved ABBA（实测，2026-12-11）

单服务、同卡、同 seed：8 个 seed × `A,B,B,A`，每个 rep 16 prompts、4K 输入 / 1 token
输出，`FULL_DECODE_ONLY`、关 prefix cache；日志确认 `raw-group path active`。A 用 runtime
flag `0`（vendor pack），B 用 `1`（raw-group copy）。

| 指标 | A vendor | B fused | B−A |
|---|---:|---:|---:|
| TTFT mean（16 rep） | 221.22 ms | 222.22 ms | **+1.00 ms** |
| TTFT median（16 rep） | 217.41 ms | 217.44 ms | +0.03 ms |
| 配对 8 seed | — | 4/8 B 更快 | 中位 **−0.80 ms**、均值 +1.00 ms、stdev 5.24 ms |
| 去掉 2 个尖峰 seed | — | 3/6 B 更快 | 中位 −0.80 ms、均值 −0.33 ms、stdev 3.43 ms |

原始数据：`.work/qwen4/union_fuse_ab/interleaved_results.json`；
日志：`.work/qwen4/union_fuse_ab/interleaved/server_0_1.log`；
harness：`tools/qwen4_hc/ab_union_interleaved.py`。

**结论**：组件级的 −62 µs/层是真实的，按“单算子有收益即列入有效改动”的口径归入 §3；
但 4K/16-prompt 端到端被 TTFT 噪声（配对 stdev 3.4–5.2 ms）淹没，均值方向甚至略负，
**不能证明单独端到端正收益**；但叠加 E2E（G2+store+union）中位 −5.36 ms，所以按
“单算子有效 + 叠加 E2E 为正”默认 on。若单独评估 union，仍需更干净窗口。

### 3.3 `static_range` VEC=1（单算子正收益，未落地）

- 单算子实测：1×3840 compress 134.8 → **104.1 µs（3.55×）**；
- 但代码已回退，当前不生效；G2 主收益不依赖它；
- 如果未来重新评估，需要先解决 register/编译稳定性。

---

### 3.4 compress + raw/rope ring store 融合（单算子）

#### 问题

vendor 的 `_update_and_compress` 在 fused norm/store 路径上是三次 launch：

```text
compress（读旧 ring，写 compressed cache）
  -> _store_qsa_cache_rows(raw_ring, ...)   # 3840 个 program，绝大多数 slot=-1
  -> _store_qsa_cache_rows(rope_ring, ...)
```

`circular_qsa_slot_mapping` 只给每个 request 最后 `capacity` 行有效 slot，其余全是 `-1`；
但 store 仍按 `rows` 启动 program，prefill 4K 时 3840 个 program 里只有约 32 个真正写。
而 raw/rope ring 的写入又必须发生在 **所有 compress 读完成之后**（ring 覆盖竞争）。

#### 做法

- 一个 **persistent kernel**，grid = AIV core 数（不是 rows）；
- 把 vendor compress body 原样放进 `for row in tl.range(program, num_rows, num_programs)`；
- 全部 program 执行 `sync_block_all("all_vector", 0)`；
- 第二阶段按同一个 strided loop 把 `raw_keys` / `raw_positions` 写到 raw/rope ring；
- `token_k` / `position_rows` 本身就是 staging 数据，barrier 就是 staging 边界，**不需要额外
  staging buffer**；
- slot 为 `-1` 的行自然跳过，ring 只写最后 `capacity` 行；program 顺序不重要，因为有效
  slot 在最后 `capacity` 行内互不重复；
- 只支持 fused norm/store 路径（BF16 head 128、rotary 64）；PCP、non-fused、rope cache 缺失
  都回退 vendor。

#### 单算子（实测）

**怎么测**（单算子定义见 §2.1）：

- 对象：一层 GBSA 的 ⑤+⑥（compress + raw/rope ring store），**不是模型/端到端**；
- 输入：8 requests × 480 token = 3840 行，capacity=4，固定张量；
- 每调用一次就 `torch.npu.synchronize()`，测的是单层关键路径，不是吞吐；
- 先 warmup 8 次；每个配置 30 rep ×3 轮；再做 ABBA（base2/fused/fused/base2）×6 轮，取中位；
- 输出与 vendor 路径逐位比较（见“正确性”）。

**结果**：

| 项 | µs/层 | 含义 |
|---|---:|---|
| compress only | 362.2 | 只跑 vendor compress，不写 raw/rope ring |
| store pair only | 36.3 | 只跑 raw+rope 合并后的 store，不含 compress |
| vendor 3-launch | 387.8 | compress + raw store + rope store（原始三连） |
| vendor 2-launch | 380.1 | compress + store 4→2 的 raw/rope pair |
| **fused（1-launch）** | **358.6** | persistent grid 跑 compress，`sync_block_all` 后同 kernel 写 raw/rope ring |

**怎么读**：

- **compress only**：只跑 vendor compress（读旧 ring、写 compressed cache），不含 raw/rope store；
- **store pair only**：只跑 raw+rope 两个 store 合并成的 1 个 launch，不含 compress；
- **vendor 3-launch**：compress + raw store + rope store（原始三连）；
- **vendor 2-launch**：compress + 合并后的 raw/rope store pair（store 4→2 的版本）；
- **fused**：persistent grid（56 个 AIV program，每个 strided loop 多行）跑 vendor compress body，
  `sync_block_all` 后同 kernel 写 raw/rope ring。

**怎么算收益**：

- 相对 2-launch：`380.1 − 358.6 = 21.5 µs/层`；
- 相对 3-launch：`387.8 − 358.6 = 29.2 µs/层`；
- 10 层：`21.5–29.2 × 10 = 0.215–0.292 ms/块`；
- 4K TTFT 约 220 ms，所以约 **0.1%**。

**为什么 fused 比 compress only 还低**：不是测错。fused 用 56 个 AIV program 的 persistent
grid 跑 compress，本身比 vendor 的 3840-program grid 略快；store 阶段只增加约 5–8 µs，
所以总数 358.6 可以低于 compress only 的 362.2。单算子测的是**关键路径**，不是各项相加。

**为什么 0.4–0.5 ms/块的上限估计偏大**：那个估计假设把整个 store pair（36.3 µs/层）都省掉；
实际 fused 仍然要写 raw/rope ring，省的只是相对组合基线的部分，所以实测约为一半
（0.22–0.29 ms/块）。

**注意**：以上全是单算子关键路径；模型里可能与其他 kernel 重叠/被掩盖，**E2E 未测**，
不能直接当成 TTFT 收益。

#### 正确性

`tests/test_qwen4_gbsa_compress_store.py` 在 6 个形状上比较 vendor compress + 两次 store
与 fused 的最终状态，`raw ring`、`rope ring`、`compressed cache` **全部 bitwise 相等**：

| 形状 | 结果 |
|---|---|
| 8×480 | equal |
| 1×3840 | equal |
| 120×32 | equal |
| 32×1 | equal |
| 33+32+32 | equal |
| 513+7 | equal |

#### 集成与门控

- provider：`tileinfer/providers/capability/gbsa_compress_store.py`；
- bridge：`tileinfer.bridge.qwen4_gbsa:install_compress_store`；
- 只替换 `AscendQSAIndexer._update_and_compress` 的 fused 分支；其他路径调用原方法；
- 开关：`TILEINFER_QWEN4_GBSA_COMPRESS_STORE=1`；**G2 安装时自动 off，G2 关闭时默认 on**；
- 与 G2 **互斥**：fused kernel 用 vendor compress body，开 G2 时 `install_compress_store` 会拒绝，
  避免“G2 被绕过但开关看起来同时生效”；
- 端到端按用户要求暂不测；单算子已经通过。

### 3.5 叠加实测：G2 + store 4→2 + pack/union/narrow（E2E）

单算子/预算不能回答“全叠后模型快多少”，所以做了一个**单服务、运行时开关**的 ABBA：

- 一个服务同时安装 G2、store 4→2、pack/union/narrow；每步用三个文件开关
  （`TILEINFER_QWEN4_GBSA_COMPRESS_FILE`、`_STORE_FILE`、`_UNION_FUSE_FILE`）切
  A/B，避免重启/暖机漂移；
- A=全 off（vendor），B=全 on；TP2、4K 输入 / 1 token 输出、16 prompts/rep、
  8 seeds、顺序 A,B,B,A、`FULL_DECODE_ONLY`、关 prefix cache；
- 正确性：固定 4K prompt 的 greedy 文本 A/B 一致；TPOT 10.8366 vs 10.8374 ms
  （prefill-only 改动，符合预期）。

| 指标 | A vendor | B 叠加 | B−A |
|---|---:|---:|---:|
| TTFT mean | 218.28 ms | 215.26 ms | −3.02 ms |
| TTFT median | 217.22 ms | 210.88 ms | **−5.36 ms** |
| 配对 8 seed | — | **6/8 B 更快** | 中位 −5.36、均值 −3.02、stdev 9.20 ms |
| TPOT mean（1 rep，8 prompts/64 token） | 10.8366 ms | 10.8374 ms | **+0.0008 ms（+0.007%）** |

- 结论：**叠加 E2E 为正，约 −2.5% TTFT（中位）**；均值被一个 B 离群点
  （232.34 ms，seed 9202）拉低。和 G2 单独 −2.28% 同量级，store/union 的增量在
  E2E 噪声内，但至少没有回归。
- TPOT 只有**单次 8 prompts / 64 token 的采样**（A 10.8366、B 10.8374 ms），
  不是完整 TPOT A/B；差值 +0.0008 ms，和“这些改动只影响 prefill”一致。按要求
  不再补测。
- 之前用“重启式 A/B”得到 B 更慢，是暖机/JIT/频率漂移，**不作数**；单服务交错才是
  这里的有效证据。
- 数据：`.work/qwen4/gbsa_interleaved/results.json`、`summary.json`；
  harness：`tools/qwen4_hc/ab_gbsa_interleaved.py`。三个 `*_FILE` 只用于 A/B，
  生产不设置。

## 4. 已实现但未测 / 估算

### 4.1 store 4→2

- 做法：`_store_qsa_rows_kernel` 的 K/V 两段、raw/rope 两段各合并成一次 launch；
- 正确性：纯拷贝，两段各自保留 `valid`/`safe_slot`，program 顺序不变；源码测试
  `tests/test_qwen4_gbsa_qsa.py::test_pair_kernel_source_keeps_both_segments_masked`；
- **墙钟 A/B（per-call sync，实测）**：
  - prefill 3840 行：两次 store 59.11 → pair **33.61 µs/层**（−25.5）；
  - decode 32 行：45.14 → **33.36 µs/层**（−11.8）；
  - 4K 两对合计约 −51 µs/层（第二对未单独测）；这是 launch/墙钟，不是 device 时间；
- **没有单独 E2E**；§3.5 的叠加 E2E 包含它；**默认 on**。

## 5. 没有效果 / 已关闭（单算子中性或负收益）

### 5.1 pack/prepare

| 项 | 数据 | 结论 |
|---|---|---|
| prepare 多行 2D | R=1 209.77 µs（vendor 183–186） | 更慢；per-row 512 宽工作是主项 |
| prepare 多行串行 | R=4 203 µs | 减少 program 反而降并行 |
| pack+prepare prefill | 真实 prefill 走 `QsaUnionInputs`，不调 `prepare_qsa_gbsa_inputs` | 不适用；关闭 |

### 5.2 compress

| 项 | 数据 | 结论 |
|---|---|---|
| 多组/program（2/4/8） | 均比 G=1 慢 | 960 program 已足够并行 |
| 2D `[4,128]` | v2/v3 更慢；v1 `static_range` 1×3840 +7% | 4 行本来连续，tile/mask/归约成本高 |
| 3D `[G,4,128]` | pool 21.24/21.15/22.01/21.07 µs，完全持平 | pool 只占 compress ~20% |
| producer group-major | 主路径已经 4×128 连续 | 无事务减少；改 cache/ring/store 风险大 |

### 5.3 indexer / topk

| 项 | 数据 | 结论 |
|---|---|---|
| 自定义 radix topk | N=2048/8 行 51.4 vs torch 27.8 µs；N=8192 92.7 vs 16.5 µs | 16 遍扫描，慢 3–5×；关闭 |
| score-only + DeepSelect | score 端 63.9/164.9/285.2/1037.9 µs（手动）、55.6/120.2/194.9/689.7（dot）；大 M R=32 434.5+115.4=549.9 vs vendor 109.3 | score/gather 慢 5×；关闭 |
| TopK 预算 512→384/256 | 4K：TTFT 228.9/231.0/229.3 ms，TPOT 11.21/11.21/11.17 ms；16K：TTFT 570.06/577.79/578.01，TPOT 11.29/11.17/11.16；32K 2 prompts：TPOT 11.42/11.17，8 prompts：11.20/11.27 | 无稳定收益；精度风险不值；关闭 |
| indexer int8/fp8 | recall int8 Q/K 0.9957、fp8 0.9893；140.14/135.89 µs vs bf16 128.76 µs | 数值可行、性能负 0.92×；关闭 |

### 5.4 prepare / attention 调度

| 项 | 数据 | 结论 |
|---|---|---|
| prepare 按物理页排序 | 4K vendor 185.8 vs sorted 218.2 µs；32K TPOT 65.05 vs 72.73 ms（慢 12%） | 排序开销大于 page 收益；关闭 |
| aux stream 重叠 indexer/QKV | 微基准 3840 行 248.4 vs 267.6 µs（更慢）；MTP M=2 21.23 vs 39.37 µs；三版图捕获全失败（weakref / host sync / cross-stream capture） | 当前 torch_npu 图栈不可用；代码已回退 |
| group packing | QK 17.10/18.61/19.17/19.09 µs；PV 19.86/13.77/17.23/14.14 µs | 无稳定收益，额外 gather/pack；关闭 |
| attention 预取/page 合并 | vendor 已有 `PRE_LAUNCH=2`、`KV_OFFSET_STAGES=4`；三种局部性顺序同时间 | 无空间；关闭 |

---

## 6. 阻塞 / 未完成

| 项 | 阻塞原因 | 已有数据/收益 |
|---|---|---|
| KV fp8 / KV int8 | `QSA GBSA requires matching Q/K/V dtypes`；要改 QSA/GBSA dtype 路径 | 长上下文可能有利；未测 |
| selection refresh | `skip_topk` 是 Python bool，`FULL_DECODE_ONLY` 捕获固定行为；要改 model runner/双 graph | 理论 ~0.18 ms/步（约 2% TPOT） |
| ②+④ epilogue | ② 是 `ReplicatedLinear`，没有 epilogue 钩子；真融合要自定义 GEMM | ④ 已是 `triton_qsa_rmsnorm_mrope` |
| ②+① FUSE3 | 加载后临时构造 vendor 并行模块，KV cache 初始化报 `ERR02005 DIST internal error` | 需模型 init 阶段替换 + weight-loader 映射 |
| sparse_idx int16 | CANN GBSA ABI 是 int32；int16 只是无损压缩 | 需自定义 op/cast，cast 无收益 |
| TopK 预算质量评估 | 性能线已关闭（无收益），不再做 recall/精度 | 4K/16K/32K 数据见 §5.3 |
| MTP n=3 / IndexShare | n=2 8.30 vs 8.34 ms，抖动 1.45 ms，inconclusive；n=3 启动失败 | 需 10+ rep 或 indexer 计数 |
| 128K sorted | vendor out=64 的干净 baseline 被 co-tenant 打断 | 128K 可跑（关图/降并发），但对照缺失 |
| pack+union E2E | 2026-12-11 四卡被 co-tenant 占用 | 组件级 + 逐位相等已完成；interleaved harness 就绪 |
| store 4→2 E2E | 墙钟已测；没有单独 E2E | 叠加 E2E 包含它；需干净窗口做单独 A/B |

---

### 6.1 prefill 图捕获（已试，收益不明确）

- 配置：TP2、4K 输入 / 1 token 输出、16 prompts/rep、8 seeds、A/B/B/A；
  A=`FULL_DECODE_ONLY`（prefill eager），B=`FULL_AND_PIECEWISE`；
- 捕获：B 日志 `Capturing CUDA graphs (PIECEWISE): 4/4` + `(FULL): 4/4`，
  `ACL graph replay is active`；A 只有 FULL；
- 正确性：固定 4K prompt 的 greedy 文本 A/B 完全一致；
- 结果：

| 指标 | A `FULL_DECODE_ONLY` | B `FULL_AND_PIECEWISE` | B−A |
|---|---:|---:|---:|
| TTFT mean | 210.88 ms | 209.72 ms | **−1.16 ms（−0.55%）** |
| TTFT median | 212.04 ms | 210.76 ms | −0.52 ms |
| 配对 8 seed | — | 4/8 B 更快 | 中位 −0.52、stdev 2.00 ms |

- 结论：prefill 图捕获**能跑、输出一致**，但 4K prefill 已经是大 GEMM/attention 主导，
  host 发射税被计算掩盖；收益 ~0.5%，低于噪声，默认不翻。需要时用
  `TILEINFER_QWEN4_PREFILL_GRAPH=1`（`serve_qwen4.py` 注入）或显式
  `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'`；代价是编译约 30 s、
  graph 内存约 0.15 GiB；
- 数据：`.work/qwen4/prefill_graph/results.json`、`summary.json`、`logs/`；
  harness：`tools/qwen4_hc/ab_prefill_graph.py`。

## 7. 相邻工作（不在本文范围）


| 工作 | 关键数据 | 文档 |
|---|---|---|
| MTP n=1 | TPOT 11.2→8.25–8.93 ms（约 −25%）；n=2 只快 7.7%，+1812 MB，acceptance 89%；n=3 启动失败 | `docs/notes/archive/qwen4-sparse-attention/qwen4-indexer-attention-baseline.md` §2.5/§2.14 |
| HC combine+mix | prefill TTFT −10~12%（默认 off，需 A/B） | `docs/notes/qwen4-hc.md`、`docs/notes/archive/qwen4-hc/` |

MTP/HC 是模型级优化，不是 GBSA kernel；不要把它们混进 GBSA 的单算子收益。

---

## 8. 复现与数据位置

### 8.1 测试

```bash
# CPU：provider/bridge/union 合约
python3 -m pytest -q tests/test_qwen4_gbsa_union_fuse.py -k "not raw_groups_match"

# 设备：需要 CANN 环境和空闲 NPU
source /home/userlist/ww/qwen4_env/run_env.sh
ASCEND_RT_VISIBLE_DEVICES=0 .venv_qwen4/bin/python -m pytest \
  tests/test_qwen4_gbsa_qsa.py tests/test_qwen4_gbsa_union_fuse.py \
  tests/test_qwen4_gbsa_compress_store.py
```

### 8.2 G2 端到端

- 原始数据：`.work/qwen4/g2_e2e/`
- 配置：TP2、4K/128、8 prompts ×3 rep、`FULL_DECODE_ONLY`、关 prefix cache
- `TILEINFER_QWEN4_GBSA_COMPRESS=0/1` 分别对应 A/B

### 8.3 pack+union 端到端

- harness：`tools/qwen4_hc/ab_union_interleaved.py`
- 单服务、同卡、同 seed A/B/B/A，`TILEINFER_QWEN4_GBSA_UNION_FUSE_FILE` 切换；
- 结果目录：`.work/qwen4/union_fuse_ab/`
- 2026-12-11 已完成 8 seed × A/B/B/A；**E2E 未见收益**（配对中位 −0.80 ms，均值 +1.00 ms，4/8 B 更快），见 §3.2。

### 8.4 数据来源

- 单算子 profile：`docs/notes/qwen4-op-profile.md`（更广的模型画像）
- G2 E2E：`.work/qwen4/g2_e2e/`
- union 组件/逐位/E2E：`.work/qwen4/union_fuse_ab/`（`interleaved_results.json`、`interleaved_summary.json`、`narrow_bench.json`）、`tests/test_qwen4_gbsa_union_fuse.py`
- compress+store 单算子：`.work/qwen4/compress_store/bench.json`、`tests/test_qwen4_gbsa_compress_store.py`
- store 4→2 墙钟：`.work/qwen4/compress_store/store_pair_bench.json`
- prefill 图捕获 A/B：`.work/qwen4/prefill_graph/`、`tools/qwen4_hc/ab_prefill_graph.py`
- 叠加 GBSA E2E：`.work/qwen4/gbsa_interleaved/`、`tools/qwen4_hc/ab_gbsa_interleaved.py`
- 原始细节：`docs/notes/archive/qwen4-sparse-attention/`

---

## 9. 附录：单层算子预算（归因，不是叠加实测）

> **per-op 相加不是单算子测试，也不是延迟结论。** 单算子测试必须对**同一个 op 或最小链**
> 做 A/B（同输入、同进程、相邻调用、sync、多 rep）；叠加效果必须测整条链或端到端。
> 本节只是把 profile 的 device 时间按 op 归类，用来找大头/做预算；合计是 profile 归因，
> **不是实测总时间**。端到端只认 §3。
>
> 兼容性先说清楚：**G2 与 compress+store 融合互斥**（fused kernel 跑的是 vendor
> compress body）；store 4→2 与 G2 兼容；pack+union/narrow 只影响 prefill；
> `static_range` 未落地；prefill 图捕获是 E2E，不进单算子账。

### 9.1 兼容性

| 组合 | 能否叠加 | 原因 |
|---|---|---|
| G2 + store 4→2 | ✅ | G2 改 compress，store 4→2 改 store，互不覆盖 |
| G2 + pack+union/narrow | ✅（prefill） | union 只改 ⑦/⑨，G2 改 ⑤ |
| G2 + compress+store | ❌ | fused kernel 跑 vendor compress，G2 会被绕过 |
| compress+store + store 4→2 | ⚠️ | fused 已包含 raw/rope store；K/V 仍可用 4→2，但 raw/rope 不再走 pair |
| static_range | ❌ | 代码已回退，未落地 |
| prefill 图捕获 | 另算 | 减少 host launch，不改变单 op 时间 |

### 9.2 Decode c1（device µs/层，单卡）

| # | op | 基线 | G2 | G2+pack/union（decode 不适用） | 性质 |
|---|---|---:|---:|---:|---|
| ① | qkv+gate | 17.96 | 17.96 | 17.96 | 实测 |
| ② | indexer qk proj | 4.93 | 4.93 | 4.93 | 实测 |
| ③ | split norm+rope | 6.03 | 6.03 | 6.03 | 实测 |
| ④ | qsa norm+rope | 4.42 | 4.42 | 4.42 | 实测 |
| ⑤ | compress | 9.93 | **3.5** | **3.5** | 实测（G2） |
| ⑥ | store ×4 | 8.80 | 8.80 | 8.80 | device 不变；launch 见 9.4 |
| ⑦ | pack | 3.31 | 3.31 | 3.31 | 实测 |
| ⑧ | prep LI | 2.86 | 2.86 | 2.86 | 实测 |
| ⑨ | prepare GBSA | 4.72 | 4.72 | 4.72 | 实测 |
| ⑩ | LightningIndexerV2 | 14.78 | 14.78 | 14.78 | 实测 |
| ⑪ | GBSA attention | 24.47 | 24.47 | 24.47 | 实测 |
| | **profile 归因合计（不含 ⑫，不是实测总时间）** | **102.2** | **95.8** | **95.8** | |
| ⑫ | o_proj | 9.34 | 9.34 | 9.34 | 实测（不计入合计） |

- **预算推算**：G2 后 95.8 µs/层，−6.3%；store 4→2 不改变 device 时间，它的收益在 launch（9.4）。这是把 profile 归因相加，不是实测总时间。
- decode 不适用 pack+union；compress+store 与 G2 互斥（9.1）。
- 端到端参考：G2 实测 −2.28% TTFT（§3.1），不能把 device −6.3% 直接外推。

### 9.3 Prefill 4K（device µs/层，单卡）

| # | op | 基线 | G2 | +pack/union/narrow | 性质 |
|---|---|---:|---:|---:|---|
| ① | qkv+gate | 207.2 | 207.2 | 207.2 | 实测 |
| ② | indexer qk proj | 40.4 | 40.4 | 40.4 | 实测 |
| ③ | split norm+rope | 181.0 | 181.0 | 181.0 | 实测 |
| ④ | qsa norm+rope | 106.3 | 106.3 | 106.3 | 实测 |
| ⑤ | compress | 399.1 | **104–135** | **104–135** | 实测（G2） |
| ⑥ | store ×4 | 88.4 | 88.4 | 88.4 | device 不变；launch 见 9.4 |
| ⑦ | pack | 48.4 | 48.4 | **~7** | 组件实测 40.4→7；profile 基线 48.4 |
| ⑧ | prep LI | 22.0 | 22.0 | 22.0 | 实测 |
| ⑨ | prepare GBSA（含 union build） | 212.7 | 212.7 | **~200.7** | narrow 实测 −12.05 |
| ⑩ | LightningIndexerV2 | 109.3 | 109.3 | 109.3 | 实测 |
| ⑪ | GBSA attention | 312.3 | 312.3 | 312.3 | 实测 |
| | **profile 归因合计（不含 ⑫，不是实测总时间）** | **1726.1** | **1431–1462** | **1377.5–1408.5** | |
| ⑫ | o_proj | 95.1 | 95.1 | 95.1 | 实测（不计入合计） |

- **预算推算**：G2 **−15.3% ~ −17.1%**；再叠 pack+union/narrow **−18.4% ~ −20.2%**。这是归因相加，不是实测整层/整模型时间。
- pack 的 48.4→~7 是“profile 基线 → 组件 copy 实测”的混合口径；narrow 的 −12.05 µs
  是实测。两者 device 合计约 −53.4 µs/层（−3.1%）。
- store 4→2 不改变 device 时间；它省的是 launch（9.4）。
- 合计是 profile 逐项相加；端到端只认 §3：G2 −2.28%，pack+union 的 interleaved E2E
  未见收益。**device −20% 不能当成 TTFT 会降 20%。**

### 9.4 Launch/墙钟叠加（单独口径，不能直接加到 device 时间）

| 改动 | launch 变化/层 | 单算子墙钟（同输入、per-call sync） |
|---|---:|---|
| store 4→2（raw/rope pair） | −1 | 3840 行 59.11→33.61（**−25.5 µs**）；32 行 45.14→33.36（**−11.8 µs**） |
| store 4→2（K/V pair） | −1 | 同一 pair kernel；两对合计约 −51 µs/4K、−23.6 µs/decode（未单独测第二对） |
| pack+union | 0（pack→copy 1→1） | device 时间降，launch 不变 |
| narrow union buffer | −1（去掉 contiguous copy） | Union build 177.63→165.58（−12.05 µs） |
| compress+store | −2 | 358.6 vs 380.1（−21.5 µs）；与 G2 互斥 |

- **decode launch**：store 4→2 约 **−2/层**（raw/rope + K/V pair）；没有 union。
- **prefill launch**：store 4→2 **−2/层** + narrow **−1/层** = **−3/层**（10 层 −30/块）。
- 这些墙钟收益来自 host 发射/index，和 device 时间**可能重叠**；把 −51 µs/层和
  device 合计直接相加会高估。要报端到端必须实测 TTFT/TPOT，不能把 9.4 加进 9.2/9.3。
- `static_range`（1×3840 134.8→104.1 µs，3.55×）代码已回退，不计入；
  prefill 图捕获是 E2E −1.16 ms（4/8，§6.1），不改单 op 时间。

### 9.5 一句话总结（预算，不是实测）

- **device 预算**：G2 把 decode 102.2→95.8（−6.3%）、prefill 1726.1→1431–1462
  （−15.3~−17.1%）；再叠 pack/union/narrow，prefill 到 **1377.5–1408.5（−18.4~−20.2%）**。
- **launch**：store 4→2 约 −2/层，narrow 再 −1/层；4K 约 −30 次/块，decode 约 −20 次/步。
- **不能叠**：compress+store 会绕过 G2；`static_range` 未落地；prefill graph 是 E2E。
- **端到端**：G2 实测 −2.28%；**G2+store+union 叠加 interleaved E2E 中位 −5.36 ms（6/8，约 −2.5%）**；
  TPOT 单次采样 10.8366→10.8374 ms（持平）；pack+union 单独 interleaved 未见收益；
  其余只有单算子/墙钟，不能当成 TTFT 收益。

### 9.6 正确的测试方法（本节数字只用于归因）

per-op 相加为什么不能当“单算子测试”：

- profile 的 device 时间 ≠ 模型内的关键路径：相邻 kernel 会重叠/排队，频率和 cache 状态也不同；
- 单算子 microbench 的 per-call sync 墙钟包含 host 发射，和 device 时间不是同一口径；
- 把不同来源的估算、profile、microbench 相加，会把误差和重复计算一起放大；
- 总延迟的仲裁只能是**整链 A/B 或端到端 A/B**，不是附录的加法。

正确做法：

1. **单点 A/B**：同一个 op（或最小链）跑改前/改后，同输入、同进程、交替调用，
   每次 sync，20–50 rep，报 median/p95 + 正确性；本项目的 G2、compress+store、
   narrow buffer 都是这个口径。
2. **链式 A/B**：如果改动影响 launch/重叠，测最小链（如 compress+raw/rope store、
   pack+union+attention）而不是只测单个 kernel。
3. **模型 profile**：用 msprof/torch profiler 看每层 device 时间 + 派发间隙；只做归因，
   不把 trace 时长当客户端墙钟。
4. **端到端 A/B**：TTFT/TPOT 是最终仲裁；例如 G2 单算子 2.9–3.4×，E2E 只有 −2.28%，
   pack+union 单算子正、E2E 未见收益。
5. **叠加效果**：测整条 GBSA 链/整模型，不要用本节的 per-op 合计当结果。

## 10. 文档地图

| 文档 | 状态 |
|---|---|
| `docs/notes/qwen4-sparse-attention.md` | **本文，唯一入口** |
| `docs/notes/archive/qwen4-sparse-attention/qwen4-gbsa-optimization-final.md` | 归档；原始 profile/实验细节 |
| `docs/notes/archive/qwen4-sparse-attention/qwen4-indexer-attention-baseline.md` | 归档；indexer/attention 原始实验 |
| `docs/notes/archive/qwen4-sparse-attention/qwen4-gbsa-union-fuse.md` | 归档；union 设计与逐位证据 |
| `docs/notes/qwen4-op-profile.md` | 保留；全模型 per-op 画像（不只 GBSA） |
| `docs/notes/qwen4-hc.md`、`docs/notes/archive/qwen4-hc/` | 相邻；HC，不在本文 |
| `docs/notes/dsv41-*.md` | 另一模型族；DSV4.1 稀疏注意力不合并 |
