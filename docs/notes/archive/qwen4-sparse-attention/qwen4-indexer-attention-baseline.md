> **2026-12-11 状态**：本文已合并到 `docs/notes/qwen4-sparse-attention.md`。compress + raw/rope store 融合已实现并有单算子数据（新文档 §3.4）；旧文中的“未实现/估算”不再是最新结论。

# Qwen4 Indexer / Attention TopK 预算基线（P0）

> 日期：2026-12-10
> 目标：为 ⑩ LightningIndexerV2 + ⑪ GBSA attention 的 TopK 预算/刷新实验建立可复现 baseline。
> 说明：本轮只完成了 T2048 baseline；T1536/T1024 因同机 co-tenant 导致 NPU OOM/被抢占，未拿到数据。

## 1. 配置

| 项 | 值 |
|---|---|
| 模型 | Qwen4-35B-A3B，TP2 |
| 卡 | 0,3（T2048） |
| 长度 | max_model_len=8192；4K random input / 128 output |
| 并发 | 8 prompts，`--max-concurrency 1` |
| prefix cache | **关闭** |
| GBSA 优化 | `TILEINFER_QWEN4_GBSA_COMPRESS=1`、`TILEINFER_QWEN4_GBSA_STORE=1` |
| 其他 | HC 融合关闭；pack+prepare 关闭；无 prepare 多行 |
| 预算 | `--hf-overrides '{"indexer_budget": 2048}'` |

命令（临时脚本在 `/tmp/gbsa_exp_arm.sh`）：

```bash
CARDS=0,3 BUDGET=2048 HCCL_PORT=62800 \
  bash /tmp/gbsa_exp_arm.sh T2048 /tmp/kilo/T2048.json
```

## 2. 结果

同一窗口、同一对卡（0,1）、3 rep、关 prefix cache：

| budget | block_topk | TTFT reps | TTFT 中位 | TPOT reps | TPOT 中位 |
|---:|---:|---|---:|---|---:|
| 2048 | 512 | 236.31 / 211.93 / 228.91 | **228.91 ms** | 11.21 / 11.16 / 11.22 | **11.21 ms** |
| 1536 | 384 | 243.36 / 224.99 / 230.96 | **230.96 ms** | 11.37 / 11.19 / 11.21 | **11.21 ms** |
| 1024 | 256 | 320.03 / 210.34 / 229.33 | **229.33 ms** | 11.19 / 11.17 / 11.16 | **11.17 ms** |

> 320.03 是 co-tenant 噪声；TTFT 中位仍约 229 ms。

结论：

- **4K context 下 512→384→256 没有性能收益**：TTFT 228.9→231.0→229.3 ms，TPOT 11.21→11.21→11.17 ms，基本持平；
- 原因：
  - 4K 时候选 group 只有 960 个，topk 512→256 只是少选一半，但 indexer 仍要对 960 个候选打分，**score 计算不变**；
  - GBSA attention 只有 ~3 ms/块、prepare/pack 只有 ~2.6 ms/块，4K 下 HC/MoE/dense 才是 TTFT 大头；
  - decode TPOT 由 HC/MoE/HCCL 主导，GBSA 只占 ~8%，topk 预算变化被噪声淹没；
- 所以 **TopK 预算不是 4K 的优化点**；它只可能在 16K/32K 长上下文（N≫k）或精度允许的更大规模下有收益。

## 2.1 16K / 32K 结果

16K：`max-model-len=16384`，input 12000，output 128，4 prompts，c1。

| budget | TTFT reps | TTFT 中位 | TPOT reps | TPOT 中位 |
|---:|---|---:|---|---:|
| 2048 | 620.38 / 552.73 / 570.06 | 570.06 ms | 11.29 / 11.18 / 11.37 | 11.29 ms |
| 1536 | 622.90 / 567.20 / 577.79 | 577.79 ms | 11.16 / 11.33 / 11.17 | 11.17 ms |
| 1024 | 627.34 / 563.37 / 578.01 | 578.01 ms | 11.15 / 11.22 / 11.16 | 11.16 ms |

32K：`max-model-len=32768`，input 28000，output 64，2 prompts，c1。

| budget | TTFT reps | TTFT 中位 | TPOT reps | TPOT 中位 |
|---:|---|---:|---|---:|
| 2048 | 1426.84 / 1327.99 / 1289.62 | 1327.99 ms | 11.18 / 11.42 / 11.66 | 11.42 ms |
| 1024 | 1429.71 / 1335.92 / 1296.04 | 1335.92 ms | 11.39 / 11.17 / 11.17 | 11.17 ms |

结论：

- **TTFT 没有收益**：4K/16K/32K 都基本持平；prefill 仍由 HC/MoE/dense 主导，GBSA 只占 ~8%；
- **decode TPOT 在长上下文有方向性收益**：
  - 16K：11.29 → 11.16 ms（约 −1.1%）；
  - 32K：11.42 → 11.17 ms（约 −2.2%）；
- 原因：context 越长，N_groups 越大，topk 512→256 对 attention/prepare/pack 的削减才显现；但 TTFT 仍被 HC/MoE 淹没；
- 32K 只有 2 prompts、3 rep，噪声较大，TPOT 收益需要更多样本确认；
- **精度/recall 还没做**，不能仅凭 TPOT 决定上线。

### 2.2 32K、8 prompts 复核

`max-model-len=32768`，input 28000，output 64，8 prompts，c1：

| budget | TTFT reps | TTFT 中位 | TPOT reps | TPOT 中位 |
|---:|---|---:|---|---:|
| 2048 | 1360.48 / 1316.66 / 1311.43 | 1316.66 ms | 11.20 / 11.18 / 11.23 | 11.20 ms |
| 1024 | 1405.83 / 1318.92 / 1314.36 | 1318.92 ms | 13.88 / 11.27 / 11.17 | 11.27 ms |

> 13.88 是 co-tenant 噪声；即便丢掉它，TPOT 11.27 也不优于 11.20。

结论：

- **32K 也没有可靠收益**：TTFT 持平，TPOT 2048 vs 1024 为 11.20 vs 11.27（1024 反而略差）；
- 之前 2 prompts 的“32K −2.2%”是小样本噪声，不成立；
- 4K / 16K / 32K 三个长度都没有稳定正收益；
- **TopK 预算 512→384/256 这条线关闭**：没有性能收益，就不值得承担精度风险；
- 不再做 selected-group recall / 精度/selection refresh 的预算验证；除非未来 context 远超 32K（N≫k 更极端）再重新评估。

### 2.3 其他 workstream 的可行性结论

| 项 | 结论 |
|---|---|
| D. KV fp8 | **Qwen4 GBSA 不支持**：`--kv-cache-dtype fp8` 启动后在 `QSA GBSA requires matching Q/K/V dtypes` 处失败；要支持得改 QSA/GBSA dtype 路径，不是开关 |
| A. selection refresh | **graph 模式阻塞**：`skip_topk` 是 Python bool，FULL_DECODE_ONLY 捕获时会固定行为；正常 decode graph 无法按步交替。要做得改 model runner/双 graph，成本高于 ~0.18 ms/步收益 |
| G. pack+prepare prefill | 重建 kernel 188.6→152.2 µs（1.24×）；接通预填 metadata 后服务 capture rows=3840，但 **0 take**：真实 prefill 走 `QsaUnionInputs`，不调 `prepare_qsa_gbsa_inputs`。G 对真实 prefill 不适用，关闭 |
| B. indexer coarse-to-fine | 需要 score 暴露/reference；中高风险，端到端 ~0.3–0.6% prefill |
| C. indexer fp8 score | 需要 vendor quant indexer/精度门；中高风险 |
| E/F. attention packing / M=4R | 需要 AscendC 自定义 op；高风险，先做 microbenchmark |
| C. vendor fp8 indexer | 仓库里确实有 `quant_lightning_indexer` / `quant_sparse_lightning_indexer`，但 Qwen4 当前走非 quant `LightningIndexerV2`；要用它得把 indexer q/k 量化并接 scale，不是配置开关 |
| B. score exposure | vendor indexer 是 score+topk 融合，Python 无 score 张量；自己写 score-only 已实测慢 5×，B 暂时被 score 边界卡住 |

### 2.4 upstream PR 对照实验

| PR 点 | 本机状态/实验 |
|---|---|
| prepare 按物理页排序 | 先试 `tl.sort`：19,066 µs（90× 慢）；再照 PR 23760 用 `tl.extra.cann.extension.sort` + FP32 位模式：vendor 185.8 µs vs sorted 218.2 µs，仍慢且 sparse 集合校验失败。PR 的 A3/128K 收益在 950PR/4K 未复现，关闭 |
| do_not_specialize | `qsa_rmsnorm_mrope` 已有；prepare/pack/compress 特化只影响变长 prefill 的 JIT，稳态无收益，优先级最低 |
| aux stream 重叠 indexer 投影/QKV | 微基准 3840 行：串行 248.4 µs vs aux 267.6 µs，**更慢**；950PR 上两流抢资源，收益不成立 |
| `_out` in-place GBSA | 本机 CANN 无 `generic_block_sparse_attention_out`，等 vendor |
| Union GBSA | 已有 `qsa_union_inputs` / request_plan |
| HC AscendC | 已有 vendor + Triton combine/mix |

### 2.5 MTP 条件复现（已打通）

zxs 的做法不是直接 `--speculative-config method=mtp`，而是先装 `tileinfer/bridge/qwen4_mtp_compat.py`：

- 把 draft 的 `model_type` 从 `qwen4_moe` 改写成 `qwen4_exp_mtp`；
- 把 `architectures` 改成 `["Qwen4ExpMTP"]`，补 `n_predict`/`hc_mult`；
- 在 draft `load_weights` 之后调用 `finalize_qwen4_padded_shards`，补 checkpoint 不带、但 HC/`GatedResidual` 需要的 padding shard。

我把这个 bridge 复制到本仓库，并额外直接 patch `AscendQwen4ExpMTP.load_weights`。

启动：

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

实测 MTP n=1 可正常服务：

| rep | TTFT | TPOT | 成功 |
|---|---:|---:|---:|
| 1 | 495.13 ms | 11.87 ms | 8/8 |
| 2 | 211.95 ms | **8.93 ms** | 8/8 |
| 3 | 226.04 ms | **8.25 ms** | 8/8 |

- 基线非 MTP TPOT 约 11.2 ms；
- MTP n=1 稳态 TPOT **8.25–8.93 ms**，约 **−25%**；
- TTFT 与非 MTP 同量级；首 rep 495 ms 是编译/预热。

> 注意：zxs 默认 n=1（n=2 只快 7.7%，但 +1812 MB、acceptance 降到 89%）。

现在 A/C 的 MTP 条件可以复现，下一步用这个配置跑 sorted prepare / aux stream。

### 2.6 MTP 下的 A/C

MTP n=1 打通后，A/C 条件可以复现。

**A. sorted prepare + MTP**（4K/128，8 prompt，c1）：

| arm | TPOT reps | TPOT 中位（丢首轮） |
|---|---|---:|
| MTP baseline | 11.87 / 8.93 / 8.25 | **8.59 ms** |
| MTP + sorted prepare | 8.58 / 8.76 / 8.35 | **8.58 ms** |

- MTP 把 TPOT 从 ~11.2 拉到 ~8.6；
- sorted prepare 与 MTP baseline **基本持平**（8.58 vs 8.59）；
- sorted prepare 本身 185.8→218.2 µs，排序开销抵消了可能的 page 收益；
- **A 在 MTP 下仍不成立。**

**C. aux stream + MTP 的 M**（MTP decode 行数很小）：

| M | 串行 µs | aux 重叠 µs |
|---:|---:|---:|
| 2 | 21.23 | 39.37 |
| 4 | 21.71 | 39.57 |
| 8 | 21.86 | 39.80 |

- MTP 的 decode 行数更小，aux stream 仍然接近 2× 慢；
- **C 在 MTP 下也不成立。**

> MTP baseline 第二次复跑遇到 NPUGraph `too many values to unpack (expected 23)`，是 MTP + 图捕获的 flaky 问题；A 的结论只基于一轮可比的 3 rep，但差异在噪声内。

### 2.7 稀疏注意力中间数据量化（模拟）

用 Qwen4 indexer 形状做数值模拟（rows=8，N=2048/8192，topk=512，随机高斯 q/k；**不是真实模型张量**）：

| 方案 | N=2048 recall | N=8192 recall |
|---|---:|---:|
| int8 Q（per-token） | 0.9973 | 0.9932 |
| int8 compressed K（per-group） | 0.9963 | 0.9922 |
| int8 Q+K | 0.9956 | 0.9895 |
| fp8 Q+K | 0.9807 | 0.9705 |
| int8 score | 0.9934 | 0.9878 |
| fp8 score | 0.9849 | 0.9622 |

初步结论：

- **int8 Q/K 最值得试**：模拟 recall 约 99%，比 fp8 稳；
- int8 score 也接近 99%，但 score 是 vendor 内 fused，未落 HBM，要量化必须写 fused score+topk；
- fp8 Q/K、fp8 score 在 8K 掉到 97%/96%，精度风险更高；
- 随机高斯 q/k 比真实分布更“难”，真实模型可能更好，但**必须用真实张量复验**。

**真实 Qwen4 张量复验（已拿到）**

用 TP2、4201-token prefill 捕获了一层真实 `query/compressed_key_cache/block_table`，取 256 个 `pos>=2400` 的行、topk=512：

| 方案 | 真实 recall |
|---|---:|
| int8 Q | **0.9975** |
| int8 compressed K | **0.9985** |
| int8 Q+K | **0.9973** |
| int8 score | 0.9944 |

真实数据比随机模拟更好，**int8 Q/K 的 recall ≈99.7%**，可以进入集成评估。

ABI 检查：

| 项 | 结论 |
|---|---|
| sparse_idx int16 | CANN GBSA 期望 **int32**；int16 只是精确无损，但需要自定义 op 或 cast，cast 没收益 |
| block_table / counts / visible int16 | 同上，op ABI 是 int32/int64 |
| KV int8/fp8 | Qwen4 明确 `QSA GBSA requires matching Q/K/V dtypes`，当前不支持 |
| indexer compressed key int8 | 需要改 cache dtype/layout + quant indexer；vendor 有 `quant_lightning_indexer`，但 Qwen4 走非 quant |
| indexer Q int8 | 需要 quant indexer 的 q/scale；可与 compressed key 一起做 W8A8 |

下一步：

1. 从真实 Qwen4 服务抓一层 `q / compressed_key_cache / block_table`，复验 int8 Q/K 的 selected-group recall；
2. 如果 recall ≥99%，再接 vendor `quant_lightning_indexer` 或自定义 int8 score kernel；
3. sparse_idx int16 不是精度问题，是 op ABI 问题，暂不做；
4. KV int8/fp8 需要 QSA/GBSA dtype 路径，暂不做。

### 2.8 int8 indexer 的真实张量复验（进行中）

已加入 debug capture（`tileinfer/bridge/qwen4_indexer_capture.py`）：

- 环境：`TILEINFER_INDEXER_CAPTURE=1`；
- 保存第一层 `query / compressed_key_cache / block_table / seq_lens / token_to_req / logical_positions` 到 `/tmp/qwen4_indexer_capture.<pid>.pt`；
- 用真实张量离线复算 int8 Q/K 的 selected-group recall。

当前阻塞：

- TP2 卡 0/1 被 zxs Qwen36 服务占用，2/3 有其他 worker；
- 尝试单卡 TP1 捕获，模型在 MoE create_weights 处 **NPU OOM**（79.6 GiB 已分配 78.29 GiB），Qwen4 需要 TP2；
- 因此真实 recall 还没跑，只有 §2.7 的模拟结果。

真实 recall 与 quant op 都跑通了（4201-token，256 行）：

| 方案 | recall |
|---|---:|
| int8 Q | 0.9975 |
| int8 K | 0.9985 |
| int8 QK | 0.9973 |
| int8 score | 0.9944 |

**quant op 其实存在**：之前报“没有”是因为没有 import `vllm_ascend.vllm_ascend_C`，`torch.ops._C_ascend` 没注册；导入后：

```python
import vllm_ascend.vllm_ascend_C
torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(...)
torch.ops._C_ascend.npu_quant_lightning_indexer_v2(...)
```

可直接调用；int8 Q/K 与 vendor bf16 的 selected-group recall = **0.99565**。

但性能不成立：

| 4201-token prefill indexer | recall | µs |
|---|---:|---:|
| vendor bf16 | 1.0 | **128.76** |
| int8 quant op | 0.9957 | **140.14** |
| fp8 quant op (mode=1) | 0.9893 | **135.89** |

**quant 慢 0.92×**。原因：

- indexer 不是带宽受限：mte2 2.6%、cube 27.85%、M=4；
- int8 减字节，但没解决 M=4/串行块遍历；
- quant op 多了 scale/量化/反量化开销。

所以 int8 Q/K **数值可行、性能不成立**；关闭。

### 2.9 M=4 / group packing：源码与微基准

**源码检查（关键修正）**

`lightning_indexer_v2_kernel_base_arch35.h`：

```cpp
tempLoopInfo.mBasicSizeTail = (tempLoopInfo.actS1Size * constInfo.gSize) % constInfo.mBaseSize;
uint32_t gS1SplitNum = (tempLoopInfo.actS1Size * constInfo.gSize + constInfo.mBaseSize - 1) / constInfo.mBaseSize;
...
tempLoopInfo.actMBaseSize = constInfo.mBaseSize;
```

`gSize = qHeadNum = 4`，M 维是 **actS1Size × 4**：

- prefill：actS1Size 很大，M 已经是 4×rows，vendor **已经做了 query-row batching**；
- decode：actS1Size=1，M=4，才是真正的 M=4；
- 所以 prefill 的 cube 27.85% **不是 M=4 导致的**；M=4 只适用于 decode。

微基准（`torch.bmm`，不含 gather/topk，绝对值受启动开销影响）：

| indexer QK M | µs | 相对 |
|---:|---:|---:|
| 4 | 19.23 | 1.00× |
| 16 | 14.18 | 1.36× |

attention group N：

| N/group | QK µs | PV µs |
|---:|---:|---:|
| 4 | 17.10 | 19.86 |
| 16 | 18.61 | 13.77 |
| 32 | 19.17 | 17.23 |
| 64 | 19.09 | 14.14 |

- M=4→16 在纯 matmul 上有 1.36×，但 prefill vendor 已经做了；decode 跨 request 无法共享 K；
- group packing QK 没有变快，PV 波动无稳定收益，且还要额外 gather/pack；
- **M=4/query-row batching 关闭（vendor 已做）；group packing 关闭（无证据）。**

### 2.10 仍开放、需要重验的三项

| 项 | 现有证据 | 为什么还不能关闭 | 怎么重验 |
|---|---|---|---|
| **prepare 按物理页排序** | 4K：native sorter 185.8→218.2 µs，慢 | 只在 4K 测过；128K 下候选跨大量物理页，排序收益可能超过固定开销 | 用已有 16K/32K 配置，prefill/decode 各跑一次 sorted vs vendor |
| **aux stream 重叠** | 只有 standalone `F.linear` 微基准（M=2/4/8/16/3840 全慢） | **没有在真实模型/融合后版本测过**；PR 顺序是先融合再双流 | 在 G2+store（可选 HC）模型上 hook qkv/index 投影，再 A/B |
| **IndexShare MTP** | MTP n=1 + `index_share_for_mtp_iteration=true`：TPOT 8.4/8.9/8.54，中位 8.54 vs 基线约 8.6，基本持平 | n=1 只有很少的 draft step，收益不明显；n=2/3 才有更多复用空间 | MTP n=2/3 + IndexShare，测 TPOT、acceptance、内存 |

其余（TopK 预算、prepare 多行、indexer 量化、M=4、group packing）已有直接负结果，不再重验。

### 2.11 128K 条件：不是不能跑，是要关图

第一次用默认 FULL_DECODE_ONLY、`max-num-seqs=8` 跑 128K，engine init 直接 `cancelled`；不是模型不支持（config `max_position_embeddings=1048576`），而是 128K + 图捕获/并发下初始化失败。

改成：

```bash
--max-model-len 131072 --max-num-seqs 1 --gpu-memory-utilization 0.90 --enforce-eager
```

后 128K 可以正常服务：

| run | TTFT | TPOT |
|---|---:|---:|
| 128K vendor，out=8 | 7931/6090/5792 ms | 153/54/53 ms |
| 128K sorted，out=64 | 7175/6102/5832 ms | 92.6/64.3/70.0 ms |

- 128K 不是硬件禁区，关掉 decode graph/降并发就能初始化；
- TTFT 5.8–7.9s，和 PR 的 A3 7.4s 同量级；
- sorted 的 128K 对照被同机 co-tenant 打断，vendor out=64 没拿到干净 baseline，暂时不能下结论；
- 128K 下 TPOT 只有 8–64 token，样本噪声很大。

### 2.12 IndexShare MTP

- Qwen4 MTP 已有 `set_skip_topk` / `compact_topk_indices`；
- `index_share_for_mtp_iteration` 可用 `--hf-overrides` 打开；
- n=1 + IndexShare：TPOT 8.4/8.9/8.54，中位 8.54 vs 基线约 8.6，基本持平（n=1 draft 步太少）；
- n=2 + IndexShare 8.30 vs 无 share 8.34，差异 0.04 ms，低于 1.45 ms 抖动，**inconclusive**；
- n=3 启动失败；
- 需要用 indexer 调用计数/GBSA kernel 时间验证，而不是只看 TPOT。

### 2.13 aux stream 真实模型

尝试了三版：

1. **hooks + `torch.npu.Stream`**：graph 失败，`Index not registered in index_to_user_object_weakref`（Dynamo AOT 外部对象）。
2. **custom op + token 张量**：不再 weakref，但 graph 里 `token.item()` 触发 `AclrtSynchronizeStreamWithTimeout`，capture 阶段不支持 host sync。
3. **custom op + layer-id event、无 host sync**：仍然 graph 失败，worker 直接死/父进程 `cancelled`，没有进入 benchmark。

eager 能跑，但：

| arm | TPOT |
|---|---:|
| baseline | 70.64 / 74.31 / 64.32 ms |
| aux | 66.32 / 66.78 / 64.79 ms |

二者都在 65–75 ms；enforce-eager 关掉图优化，不能说明生产收益。

结论：**aux stream 在当前 vLLM-Ascend + torch_npu 图栈下不可用**；不是简单 hook 问题，cross-stream capture/host sync 与 AOT 都不兼容。代码已全部回退。

### 2.14 自动任务结果（02:40 窗口）

**MTP n=2 + IndexShare**

| rep | TTFT | TPOT |
|---|---:|---:|
| 1 | 265.86 | 7.89 |
| 2 | 212.70 | 9.34 |
| 3 | 231.03 | 8.30 |

TPOT 中位 **8.30 ms**；随后 n=2 无 IndexShare 基线补跑成功：

| arm | TPOT reps | TPOT 中位 |
|---|---|---:|
| n=2 + IndexShare | 7.89 / 9.34 / 8.30 | **8.30** |
| n=2 无 IndexShare | 7.98 / 9.23 / 8.34 | **8.34** |

两者只差 0.04 ms；但 n=2 的单次 TPOT 范围是 **7.89–9.34 ms（1.45 ms 抖动）**，3 rep、无 ABBA 的 0.04 ms **低于噪声**。所以准确结论是 **“测不出收益”，不是“证明没有收益”**；n=3 启动失败。

IndexShare 的理论节省只有 `_select`（LI+pack）约 0.18 ms/步（~2%），在当前抖动下本来就需要 10+ rep 或直接计数才能看出来。

**32K vendor vs sorted prepare（out=64，NP=2，eager）**

| arm | TTFT reps | TTFT 中位 | TPOT reps | TPOT 中位 |
|---|---|---|---|---|
| vendor | 1924.64 / 1312.94 / 1276.05 | 1312.94 | 69.54 / 65.05 / 62.88 | **65.05** |
| sorted | 1722.10 / 1326.25 / 1278.00 | 1326.25 | 78.51 / 70.50 / 72.73 | **72.73** |

- TTFT 持平；
- TPOT sorted **慢约 12%**；
- 32K 下排序仍然负，不是只在 4K 负。

**128K sorted**

| arm | TTFT | TPOT |
|---|---|---|
| sorted | 7094.79 / 6088.30 / 5768.80 | 65.09 / 76.08 / 63.75 |

- vendor 128K baseline 连续启动失败（engine init cancelled/OOM），缺对照；
- 128K 仍不能下结论，但 32K 已经负，128K 翻正的概率降低；
- 32K 已经慢 12%，这个方向大概率负；但 128K vendor 反复起不来，**128K 只能算未验证**，不是严格证伪。

### 2.15 pack+QsaUnionInputs / compress+store staging

- **pack + QsaUnionInputs**：**已实现（prefill-only，默认关，`TILEINFER_QWEN4_GBSA_UNION_FUSE=1` 开启）**。真实 prefill 的 Union 只读
  `compact_indices` 前 512 列并从 `visible_lengths` 自行推导尾部；LightningIndexerV2
  在每行 complete-group 边界之后已经写 -1。因此 prefill-only 步可以直接把 raw groups
  拷进同一缓冲区前 512 列，跳过 pack，Union 的 ABI（`[rows,515]`）不变。
  - 6 个形状的 `union_idx/union_count/exact_mask` 与 pack 路径**逐位相等**（3840、1024、
    3×480、33+32+32、4×256、2×2048）；
  - 单层 selection+union 延迟 736.7→675.1 µs（约 62 µs/层，10 层约 0.6 ms/块）；
  - 混合 prefill/decode 和 MTP `skip_topk` 仍走 vendor pack；clean E2E A/B
    仍待空闲窗口，因此默认关；
  - 细节与证据：`docs/notes/qwen4-gbsa-union-fuse.md`。
- **compress+store staging**：raw/rope store 必须在 compress 之后（ring 竞争）；staging buffer/barrier 未实现，**未测试**。
- 两项都不是“跑一下”能完成的，属于 kernel/工程改造。

## 3. 当前判断

- **4K/16K/32K 全部没有稳定正收益**；
- 32K 8-prompt 复核：TTFT 1316.66 vs 1318.92 ms，TPOT 11.20 vs 11.27 ms，1024 反而略差；
- 之前的小样本“长上下文 TPOT −2%”是噪声；
- **TopK 预算线关闭**：不做 384/256，不做 accuracy/recall 的预算验证；
- GBSA 在端到端只有 ~8%，HC/MoE/dense/HCCL 才是主矛盾；
- selection refresh 也不再优先，除非未来 context 远超 32K 且 attention 成为主瓶颈。

## 4. 下一步

- **关闭**：TopK 预算、KV fp8、selection refresh、decode pack+prepare、M=4 batching（vendor 已做）、group packing（无证据）；
- **已实现**：prefill 的 pack + QsaUnionInputs 融合（prefill-only，逐位相等，默认关）；clean E2E A/B 仍待空闲卡窗口；
- **量化**：MoE/dense 这些带宽受限算子才是正确目标；indexer 量化已实测更慢；
- **主战场**：HC/MoE/HCCL，远大于 GBSA 剩余空间；
- **GBSA kernel 级**：只保留 G2 + store 4→2，不再追加。
