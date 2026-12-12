# Qwen4 decode 步前整数元数据：十层重复计算 → 一步一次

> **状态**：设计（未实现、未上卡、未改 vLLM / vllm-ascend 源码）。
> **本设计只做到"可执行的下界臂 + 预注册判据"**：契约 §1 要求下界臂在评审前实测，本角色无卡，
> 因此把该臂排为实现的**第 0 步**，未过判据即判死、不进产品码（§6）。这一条偏差在此显式记录，
> 不隐藏。
>
> 路径简写：`$SP := .work/qwen4/venv/lib/python3.12/site-packages`（本机在役的 vLLM / vllm-ascend
> 安装目录，`.work/` 已被 `.gitignore` 忽略，仅作证据路径）。

---

## 0 判决摘要

| 项 | 内容 |
|---|---|
| **机制（一句话）** | decode 每步 10 个 QSA 层各自把**逐层无关**的同一串整数元数据重算一遍；这串算子在主机的成本按**发射次数**计价（8–512 元素、每次 5–29 µs），所以把 10 次并成 1 次就能省下约 9/10，且**不改任何数值**。 |
| **证伪下界臂** | 把 `_prepare_lightning` / `_prepare_gbsa` 里那串整数算子**移到"每步去重"之后**（缓存查询先于算术，其余一律不动），或用任务指定形态（一次 CPU 端 numpy + 一次 H2D + 持久缓冲）。两条臂都预注册，见 §5。 |
| **预期收益** | 1.40 ms（profile 口径，可省）→ **÷1.3 口径 0.78 ms**、**÷2.2 口径 0.46 ms**（实验组 A0）；A1 同口径 0.80 / 0.44 ms。见 §3.3。 |
| **判据（写死）** | 同进程交替 A/B、c=1、6 对、双指标同号、配对中位 ≤ −300 µs、符号检验 p ≤ 0.05 ⇒ **PASS**；同号但 <300 µs ⇒ **INCONCLUSIVE**；不同号或退化 ⇒ **FAIL**。见 §8。 |
| **最可能失败的原因** | 不是"算得不够快"，而是**省下的主机时间没有被暴露**：① 这串算子的 `tottime` 里含设备侧等待（契约 §5.4/探针 CAVEAT），删掉算子只是把等待挪到下一个同步点；② A1 若走 D2H（`logical_positions`/`token_to_req` 只在设备上），一次同步就可能吃掉全部收益。见 §9。 |

---

## 1 已测事实与口径

### 1.1 数据点出处（唯一成本模型来源）

| 项 | 值 |
|---|---|
| 文件 | `.work/qwen4/design/raw/R93_serve.log` **第 904 行**（1-based，`TILEINFER_HOST_ATTR_MANIFEST` JSON） |
| 采集 | `TILEINFER_HOST_ATTR=1 TILEINFER_HOST_ATTR_EVERY=10 TILEINFER_HOST_ATTR_SIZES=1`，c=8 decode |
| 样本 | `kind=sample, samples=33, step=330, closed_by=sample_tokens` |
| 步墙钟（被 profile 的） | `wall_ms = 9.769`，`python_calls = 4182`，`total_tottime_ms = 9.569`，`included_tottime_ms = 7.520`，`included_share = 0.786` |
| 同轮另一 rank 的样本 | 第 902 行（`samples=32`）：`wall_ms=15.279`、`python_calls=4353`、`clamp_max=0.490`、`_prepare_gbsa=0.480` |

**两个 rank 在同一次采集里差 1.6×**（9.769 vs 15.279 ms），所以本设计**只按单 rank 口径报数、不跨 rank 求和**
（契约 §2.3/§2.5 的口径纪律）。下文所有数字都来自第 904 行这一个样本。

### 1.2 该样本里与本设计相关的行（原文数字）

> 表里的 `input_adapter.py:266` / `:324` 是探针按**函数首行**（`co_firstlineno`）归因的，也就是
> 两个 `def` 行；算子真正写在 `:279/:280/:282` 与 `:336-347`。两套行号不要混用。

| 排名 | 行（`file:line`） | `tottime_ms` | `calls` | µs/call | 归因调用点 |
|---:|---|---:|---:|---:|---|
| 1 | `<method 'clamp_max'>`（`~:0`） | **0.580** | 21 | 27.6 | `input_adapter.py:266 _prepare_lightning` 0.281(10) / `:324 _prepare_gbsa` 0.271(10) / `qsa_indexer.py:467` 0.028(1) |
| 2 | `<method 'copy_'>` | 0.283 | 28 | 10.1 | `qsa_indexer.py:467` 0.086(6) / `gdn_attn_builder.py:207` 0.031(3) / `mamba_utils.py:1170` 0.021(1) …（**不在本臂**） |
| 3 | `<method 'to'>` | 0.280 | 35 | 8.0 | `input_adapter.py:324 _prepare_gbsa` 0.162(**20**) / `qsa_indexer.py:467` 0.037(4) / `async_utils.py:277` 0.027(2) |
| 6 | `_prepare_gbsa`（自身） | 0.236 | 10 | 23.6 | 纯 Python（签名、dict、`int()`） |
| 9 | `<builtin method torch.minimum>` | 0.351 | 12 | 29.3 | `_prepare_gbsa` 0.278(10) / `qsa_indexer.py:467` 0.073(2) |
| 10 | `<method 'floor_divide'>` | 0.140 | 20 | 7.0 | `_prepare_lightning` 0.074(10) / `_prepare_gbsa` 0.066(10) |
| 12 | `<method 'remainder'>` | 0.125 | 13 | 9.6 | `_prepare_lightning` 0.069(10) / 其余 2 处 |
| 14 | `<method 'add'>` | 0.289 | 10 | 28.9 | `_prepare_gbsa` 0.289(10)（**无第二调用点**） |
| 15 | `<method 'clamp_min'>` | 0.107 | 13 | 8.2 | `_prepare_gbsa` 0.063(10) / 其余 3 处 |
| 20 | `<built-in method torch.arange>` | 0.095 | 7 | 13.6 | 该行 top-3 caller 全是 `qsa_indexer.py:67/145/551`；`input_adapter.py:374` 的 `cu_q` **不在 top-3**，其份额**未测** |

**`alloc_sites`（同一样本，原文）**：`(9,)` int32 @ `vllm_ascend/worker/v2/model_runner.py:1032`、
`(8,)` int32 @ `:1034`、`(8,)` bool(cpu) @ `vllm_ascend/worker/v2/model_states/mamba_hybrid.py:502`、
`(8,)` @ `vllm/models/qwen4_exp/common/qsa_indexer.py:67（calls=2）/145/551`、
`(8,)` bool(cpu) @ `vllm/v1/worker/gpu/mm/encoder_runner.py:220`、
`(1, 8, 512)` int32 @ **`vllm_ascend/models/qwen4_exp/input_adapter.py:369`（`calls=1`）**。
最后这条是本设计的关键证据：`_prepare_gbsa` 每步被调用 **10** 次，而 `:369` 的 `torch.zeros`
只执行 **1** 次 ⇒ **"每步去重"机制本身已经生效**，9 层走的是缓存命中。同一结论在另一 rank 的
样本里由 `copy_` 的 caller `input_adapter.py:250 _persistent_metadata n=2`（每步 2 次 = 两个
metadata 种类各 1 次）独立复现。

### 1.3 变量隔离

同一次起服的安装行（`R93_serve.log` 第 5 行）写明：

```
step_prep=not-requested(disabled by default: set TILEINFER_STEP_PREP_QSA=1 to opt in)
gbsa_compress=not-requested  gbsa_store=not-requested  moe_down/moe_expert_hit/moe_probe=not-requested
hc_mix=installed(mode=auto)  host_attr=installed(wrapped=2; every=10)
```

> **R103 起这行字义已变**：`step.prep.qsa` 默认开启，跑本设计的 A/B **必须显式**
> `TILEINFER_STEP_PREP_QSA=0`（或 `TILEINFER_DISABLE_QWEN4_STEP_PREP=1`），此时该行显示
> `step_prep=not-requested(disabled by TILEINFER_STEP_PREP_QSA=0 (default is on: unset or =1 enables))`。
> 上面的日志是 R93 的历史样本，保留原样是为了说明"那一次只有 `hc_mix` 与 `host_attr` 在生效"。

即：**既有的步前融合（`step.prep.qsa`）是关闭的**，被测代码就是厂商原始路径；同时只有一个与本
链路无关的接缝（`hc_mix`）和一个测量仪器（`host_attr`）在生效。所以 §1.2 的数字是
"厂商路径 + 仪器"的数字，不是"某个旧改动之后的残留"。**A/B 时探针必须关**（§8.1 装置条）。

---

## 2 数据流与源码位置

### 2.1 调用链（10 层 × 2 条路径）

```
vllm_ascend/worker/v2/model_runner.py:982-999   _update_seq_lens_cpu（写 host 镜像 seq_lens_cpu）
        │                                       :1032-1034 (9,)/(8,) int32 的 query_start_loc/seq_lens
        ▼
model_state.py:84        AscendQwen4ExpModelState.prepare_attn(input_batch, cudagraph_mode, …)
model_state.py:89-92     → qsa_prepared_input_adapter.prepare_attention_metadata(metadata, full_graph=…)
        ▼
input_adapter.py:210     prepare_attention_metadata
        ├─ :217          prepared_this_step = {}            ← 每步的"去重"字典
        ├─ :218          for layer in self._layers:          ← **10 层**（:144-146 按类名
        │                                                   AscendQwen4ExpQSAAttention 收集；
        │                                                   config.layer_types 里 full_attention
        │                                                   正好 10 个 / 40 层）
        ├─ :219-221      main = metadata[layer.layer_name]
        │                raw  = metadata[layer.indexer.raw_key_cache.prefix]
        │                compressed = metadata[layer.indexer.compressed_key_cache.prefix]
        │                （源码：两者都按 `prefix` 取字典键 ⇒ 同前缀的层共享同一对象；
│                 这一条是源码性质，不是从命名推的）
        ├─ :224          _prepare_lightning(layer, compressed, prepared_this_step=…)   → def :266
        │                 :275 rows = metadata.num_actual_tokens
        │                 :276 requests = metadata.seq_lens.shape[0]
        │                 :277 lengths = metadata.seq_lens[:requests]
        │                 :278 query_start_loc = metadata.query_start_loc[:requests+1]
        │                 :279 compressed_lengths = lengths.floor_divide(GBSA_COMPRESS_RATIO)
        │                 :280 residual_lengths  = lengths.remainder(GBSA_COMPRESS_RATIO)
        │                 :281-289 common = dict(cu_seqlens_q=query_start_loc.clamp_max(rows),   ← :282
        │                                seqused_k=compressed_lengths, cmp_residual_k=residual_lengths, …)
        │                 :294-303 signature = ("lightning_v2", index_n_heads, head_dim, block_topk,
        │                                requests, rows, sig_of(lengths), sig_of(query_start_loc))
        │                 :304      prepared = prepared_this_step.get(signature)   ← **查缓存在算术之后**
        │                 :305-307  命中 → 直接挂上，返回（9 层走这里）
        │                 :310-317  未命中 → torch.ops.cann_ops_transformer.lightning_indexer_metadata(**common)
        │                 :318-322  _persistent_metadata(signature, generated) → 挂上 + 记入本步
        ├─ :235          if QSA_FIA_SHORT_MAX_KV > 0 and int(raw.seq_lens.max().item()) <= …   ← 默认阈值 0，
        │                （`fia_short.py:28`）**不进这个分支**，即当前每步没有这次 D2H/.item()
        ├─ :241          if getattr(main, "qsa_request_plan", None) is None:     ← 纯 decode 时恒为 None
        └─ :242          _prepare_gbsa(layer, main, raw, full_graph=…, prepared_this_step=…)  → def :324
                         :333 live_rows = int(main.num_actual_tokens)
                         :334 rows = int(raw.token_to_req.shape[0]) if full_graph else live_rows
                         :335 requests = int(raw.seq_lens.shape[0])
                         :336 token_to_req = raw.token_to_req[:rows].to(torch.int64)      ← `.to` #1
                         :337 positions = raw.logical_positions[:rows]
                         :341-344 visible = torch.minimum(positions.add(1).clamp_min(0),  ← `add`/`clamp_min`
                                                         raw.seq_lens[token_to_req]).to(torch.int32)  ← 取值+`minimum`+`.to` #2
                         :345 counts = visible.floor_divide(GBSA_COMPRESS_RATIO)
                         :346 max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
                         :347 counts = counts.clamp_max(max_groups)
                         :349-361 signature = ("gbsa", num_heads, num_kv_heads, head_dim, max_groups,
                                 requests, rows, block_table.shape[1], sig(token_to_req[:rows]),
                                 sig(positions), sig(raw.seq_lens))
                         :362      prepared = prepared_this_step.get(signature)   ← **同样在算术之后**
                         :363-365  命中 → 挂上，返回（9 层走这里）
                         :369-373  未命中 → sparse_idx = torch.zeros((num_kv_heads, rows, max_groups), int32)
                         :374      cu_q = torch.arange(rows+1, int64)
                         :375-386  common = dict(cu_seqlens_q=cu_q, seqused_kv=visible, …)
                         :387-397  generic_block_sparse_attention_metadata(sparse_idx, sparse_count, …, **common)
                         :398-402  _persistent_metadata(...) → 挂上 + 记入本步
```

**下游消费**（证明这些值确实是设备算子的输入，不是死代码）：

- `lightning_indexer.py:98-108`：读 `attn_metadata.qsa_lightning_v2_metadata`；`None` 或
  `rows != num_actual_tokens` 时**当场重算**该 CANN 算子（所以本臂必须保持 `rows` 语义不变）；
- `qsa.py:592-612`：GBSA 分支把 `attn_metadata.qsa_gbsa_metadata` 作为 `prepared_metadata`
  传给 `qsa_gbsa_attention`。

另外：`_persistent_metadata`（`input_adapter.py:250-264`，`copy_` 在 `:263`）已经为**输出**做了
持久缓冲，说明作者已经在意分配开销，只是没把同样的处理用到**输入**上。

### 2.2 哪些量每步变、哪些只随 batch/shape 变

| 量 | 位置 | 变化频率 | 依据 |
|---|---|---|---|
| `seq_lens[:requests]` | `:277`、`:343` | **每步 +1** | decode 每请求每步生成 1 个 token |
| `logical_positions[:rows]` | `:337` | **每步变** | `qsa_indexer.py:59-78`：`seq_lens[req] - query_len + within_query` |
| `token_to_req[:rows]` | `:336` | 只随 **batch 组成**变 | 行→请求映射由调度决定；同一批请求连续解码时不变 |
| `query_start_loc[:requests+1]`（及同族的 `cu_q`，`:374`） | `:278`、`:374` | 只随 **(requests, 行数)** 变 | decode 每请求 1 token ⇒ `[0,1,…,requests]`；图填充由 `model_runner.py:1163-1164`（`seq_lens_np[num_reqs:]=0`）与 `:1619-1670`（`_pad_query_start_loc_for_fia`）决定 |
| `rows`、`requests` | `:275-276`、`:333-335` | 只随 **batch/shape** 变 | `num_actual_tokens` / `token_to_req.shape[0]` / `seq_lens.shape[0]` |
| `index_n_heads`、`head_dim`、`block_topk`、`max_groups`、`num_heads`、`num_kv_heads` | `:290-291`、`:296-298`、`:346`、`:348`、`:351-353` | 只随 **模型配置**变 | 全部来自 `config.indexer_*` / `config.num_*`，**40 层共用同一份全局配置**；本模型 `full_attention` 层 10 个，参数相同 |
| `block_table.shape[1]` | `:357` | 只随 **KV cache 配置**变 | 启动期固定 |
| `GBSA_COMPRESS_RATIO = 4` | `gbsa.py` | 常量 | — |
| `signature` | `:294-303`、`:349-361` | 由上面**形状/存储事实**组成 | **不需要任何算术**（`_tensor_storage_signature` 只读 `data_ptr/storage_offset/shape/stride/dtype/device`，`input_adapter.py:23-32`） |

**结论（可缓存 / 不可缓存）**

- **不可缓存（每步必须重算）**：只有 `seq_lens`（及其派生 `logical_positions`）与由它决定的
  `visible` / `counts` / `compressed_lengths` / `residual_lengths`。
- **可缓存（只随 batch/shape 变）**：`cu_seqlens_q = query_start_loc.clamp_max(rows)`、`cu_q =
  arange(rows+1)`、`sparse_idx = zeros(...)`、`token_to_req`（同一批请求解码期间不变）、以及 10 层的
  全部层常量。
- **上一层事实**：这 10 个层的 `signature` **完全相同**（层常量是全局配置、`raw`/`compressed` 是同一
  对象、`requests/rows` 同值）⇒ 每步真正唯一的计算只有 **1 份**，其余 9 份是**同一结果的重复计算**。
  这一点由 §1.2 的 `alloc_sites(:369 calls=1)` 与 `_persistent_metadata n=2` 直接证实，
  不是从命名推的（契约 §2.2：形状/次数必须从源码或采集核实）。
  下界臂里还要用 `hits/calls ≈ 0.9` 在**每轮**再证一次（§7.3），因为一旦某层参数不同，
  这个 0.9 会立刻掉下来。

### 2.3 机制一句话

> 缓存已经存在、且已经命中 9/10 —— 但它检查在**算术之后**。把算术挪到检查之后，
> 第 2…10 层就一次算子都不发。**这是一个纯代码搬移，不新增任何算子、不新增任何同步、不改任何数值。**

---

## 3 成本模型（`t = a·launches + b·elements`，只能给比例）

### 3.1 数据点与自由系数（契约 §2）

| 项 | 值 |
|---|---|
| 数据点 | **1 个样本**（§1.1 第 904 行，33 个样本中的最后一个 decode 样本） |
| 目标集合 `T` | `_prepare_lightning` 的 `floor_divide/remainder/clamp_max`（:279/:280/:282）+ `_prepare_gbsa` 的 `to/add/clamp_min/index/minimum/to/floor_divide/clamp_max`（:336-347） |
| `T` 的 profile 成本 `P` | **1.553 ms**（把 §1.2 中归因到这两个函数的行相加：clamp_max 0.552 + minimum 0.278 + add 0.289 + to 0.162 + floor_divide 0.140 + remainder 0.069 + clamp_min 0.063）。注意：`seq_lens[token_to_req]` 的 `__getitem__` **未进 top-20**，所以它一分钱也没算进 `P`，账是偏保守的 |
| 每步 `T` 的发射次数 | **110**（lightning 3×10 + gbsa 8×10，其中 gbsa 的 8 含一次 `__getitem__`）；A0 之后 **11**；A1 之后 **0** |
| 扫参 | **没有扫参**。所以"每多一次发射值多少 µs"这个系数**未被单独标定**（这是本设计最大的模型弱点，见 §3.4） |
| 自由系数 | 2（固定成本 `a`、元素成本 `b`），数据点 1 ⇒ 契约 §2 判为**未验证**，**只能用来排序与给比例，不能当判据** |

### 3.2 为什么 `tottime` 不能当绝对延迟（两条独立理由）

1. **探针自身的膨胀**：`cProfile` 每个 Python 函数调用约 1 µs；该样本 `python_calls=4182`，
   即约 **4.2 ms** 的仪器成本混在 9.569 ms 的 `total_tottime_ms` 里。repo 的
   `docs/archive-index.md`（原 `reporting-standard.md` §3）把 profiler 的口径固定为"**会高估约 30%**"。
2. **`tottime` 含设备侧等待**（`tileinfer/observ/host_attr.py:52-56` 与 `CAVEAT`）：
   直接由某个 Python 帧发出的阻塞 C 调用（同步、图等待、D2H）都记在那个帧的 `tottime` 上。
   所以 `clamp_max = 27.6 µs/次` 可能是"在等"，不是"在算"。

⇒ **只能把 1.553 ms 当"可省的 profile 份额"，不能当"能省的墙钟"。**

### 3.3 收益换算（两个膨胀口径，各自给数）

设 `P_removed` 为 profile 口径下被删掉的部分，`k` 为膨胀系数，`ε` 为暴露率（主机时间下降中真正
从步墙钟里省出来的比例）：

```
Δwall ≈ P_removed / k × ε        （A1 再减一次"主机往返"成本 c_rt）
```

- **A0（去重：算术挪到缓存检查之后）**：`P_removed = 0.9 × 1.553 = 1.398 ms`
- **A1（任务指定形态：一次 CPU numpy + 一次 H2D + 持久缓冲）**：`P_removed = 1.553 ms`，
  另加 `c_rt`（2–4 次 D2H + 1 次 H2D + numpy，**未测**，按 30–120 µs 计）
- **`k` 的两个口径**：`k = 1.3`（repo 既有口径，profiler 高估 ~30%）；`k = 2.2`
  （压力口径：由 `python_calls × 1 µs ≈ 4.2 ms` 反推的整样本膨胀约 1.78×，再上浮以吸收
  builtin 行里的设备侧等待）
- **`ε` 的取值**：主口径 `ε = 0.73`。唯一同族实测锚点：`R63` 的 CPU 主机侧 Δ（`r8_n16`，
  最接近真实 decode 的形状）**327.7 µs** ↔ 设备侧 B2 端到端实测 **238 µs**
  （`R77_TOGGLE_AB.md` / `R53`），238 / 327.7 = **0.73**。这是**一个点**，跨形状不可外推。
  压力口径 `ε = 0.5`（把锚点再折半，覆盖"这条链暴露得更少"的可能）。

| 口径 | A0 | A1（已减 `c_rt`） |
|---|---:|---:|
| `P_removed`（profile） | 1.398 ms | 1.553 ms |
| ÷1.3（`k=1.3`） | **1.075 ms** | 1.195 ms |
| ÷2.2（`k=2.2`） | **0.635 ms** | 0.706 ms |
| ×`ε=0.73`，÷1.3 | **0.78 ms** | 0.87 − (0.03…0.12) = **0.75–0.84 ms** |
| ×`ε=0.73`，÷2.2 | **0.46 ms** | 0.52 − (0.03…0.12) = **0.40–0.49 ms** |
| 低角：×`ε=0.5`，÷2.2 | **0.32 ms** | 0.353 − (0.03…0.12) = **0.23–0.32 ms** |

**预注册的预期区间**：A0 **0.32–0.78 ms**，A1 **0.23–0.84 ms**；中心值（÷1.3、`ε=0.73`）
**A0 0.78 ms / A1 0.80 ms**。判据 300 µs 落在低角与中位之间 ⇒ 这条臂**既可能判活也可能判死**，
不是走过场。

**占分母多少**（契约 §5.2 要求先算分母）：1.398 / 9.769 = **14.3%**（profile 口径）；
÷1.3 后 11.0%、÷2.2 后 6.5%。对**未插桩**的请求级 TPOT（同轮 c=8：15.123 ms，
`R93_c8.json`）折算为 0.78/15.1 = 5.2%、0.46/15.1 = 3.1%。c=1 的步墙钟**未测**，
驱动必须记录（§8.1 装置条、§8.5 复跑件）。

### 3.4 这个模型**没有**回答的问题（写死，不许被引用成结论）

- **每次发射到底值多少 µs**：没有"固定发射数、只改元素数"的扫参 ⇒ `a` 未标定。
- **为什么同一形状下 per-call 成本差 4–6 倍**：`clamp_max 27.6`、`add 28.9`、`minimum 29.3` vs
  `floor_divide 7.0`、`clamp_min 8.2`、`to 8.0`、`remainder 9.6`（同为 8–9 元素）。这不是带宽差，
  也不是算力差；可能是不同 aclnn 路径的主机开销不同，也可能其中三行在**等**（§3.2 理由 2）。
  **本设计不为它编解释**，只把它写进风险（§9）。
- **`_prepare_gbsa` 自身 0.236 ms（23.6 µs/次）** 里有多少是签名/dict/`int()`：A0 **不删**这部分
  （缓存命中仍要建签名），所以收益账里**一分都没算**它，是保守的。

---

## 4 区间判定：派发受限（launch/dispatch-bound）

### 4.1 三条同源证据（都来自同一样本，不需要新测）

1. **元素数 vs 成本**：这些算子作用在 **8–9 个元素**（`seq_lens[8]`、`query_start_loc[9]`），
   最大的一笔是 `(1,8,512)` = 4096 个 int32 = 16 KiB 的 `zeros`（且它每步只 1 次）。
   8 个 int32 = 32 B，按 1.22 TB/s 的峰值带宽算是 **0.026 ns**，观测到 **5–29 µs/次** ⇒
   比带宽时间高 **10³–10⁶ 倍**。带宽不可能是约束。
2. **同形不同算子的成本聚成两簇**：`clamp_max/add/minimum` ≈ 28–29 µs，`floor_divide/remainder/
   clamp_min/to` ≈ 7–10 µs，而元素数完全相同。成本跟着**算子/调用路径**走，不跟元素数走。
3. **10 次重复 vs 1 次去重**：`signature` 相同、结果相同，代码仍算 10 遍；profile 里 `_prepare_gbsa`
   `calls=10`，而同一函数尾部 `torch.zeros` 只执行 1 次 —— 说明"次数"是这条链唯一还在变的量。

### 4.2 判别实验（写死判据数字）

| 实验 | 做法 | 若为**派发受限**（预期） | 若为**元素/带宽受限**（反例） |
|---|---|---|---|
| **E1 缩 batch** | 同一份代码 c=8 → c=1（`rows` 8→1、`requests` 8→1） | 这些算子的 **per-call 时间变化 < 20%**（27.6 µs 仍是 22–33 µs） | per-call 时间随元素数近似线性下降（≥ 4×） |
| **E2 同字节、少发射** | 1 次 `clamp_max`（32 元素）对比 4 次 `clamp_max`（8 元素） | 1 次那条的耗时 ≈ 1/4 | 两者相近 |
| **E3 同发射、多字节** | 保持 21 次调用，把每次的元素数 ×16（128 元素） | 总时间变化 < 20% | 近似 ×16 |

**E1 的自证要求**：c=1 时必须用 `alloc_sites`/计数器证明 `rows` 真的从 8 变成 1
（否则 batch 被图填充回 8，实验无效）。E2/E3 在 CPU 上不可信（没有 aclnn 发射），
必须在设备侧、同进程内做，作为 §5 下界臂的**旁证**，不参与判决。

**若 E1 显示 per-call 时间随元素数近线性**：机制描述错了（不是派发受限），但**收益方向不变**
（仍能省 9/10），此时把 §5 的预期区间按元素占比重算，并**重新预注册**才能继续 —— 不许拿旧判据套新模型。

---

## 5 证伪下界臂（本设计最重要的一节）

两条臂**都预注册**，共享同一判据（§8），按 A0 → A1 顺序跑。

### 5.1 实验组 A0（**主臂**，机制的纯净检验）

> **只改一个变量：把"每步去重"的缓存查询从算术之后挪到算术之前。**

- 改动点：
  - `_prepare_lightning`：把 `:279-289`（三条算子 + `common` 字典）整体移到 `:304` 的
    `prepared_this_step.get(signature)` **之后**；命中分支直接 `return`，不建 `common`。
  - `_prepare_gbsa`：把 `:336-347`（`token_to_req` 的 cast、`visible`、`counts`）整体移到 `:362`
    的查询之后；命中分支直接 `return`。
- **不动**：两个 CANN 算子的参数、dtype、顺序、`signature` 的构成、`_persistent_metadata`、
  `sparse_idx`/`cu_q`、`prepare_attention_metadata` 的循环结构、`hc_mix`、采样器、通信、
  任何 vLLM/vllm-ascend 源码（用与既有接缝相同的"读源码 → 变换 → exec → 绑类属性"安装方式，
  `bridge/qwen4_step_prep.py:1029-1064` 是先例）。
- **为什么它是"下界"而不是"另一个方案"**：它不引入新传输、新 kernel、新缓冲，只把已经写好的
  去重提前。如果连这个都拿不到 300 µs，**机制（"删发射能省墙钟"）就被证伪**。
- 预期：**A0 = 110 → 11 次发射/步**，`P_removed = 1.398 ms`；收益区间见 §3.3。

### 5.2 实验组 A1（任务指定形态："一次 CPU numpy + 一次 H2D + 持久缓冲"）

> 把这串逐层算子换成**一次 CPU 端 numpy 计算 + 一次 H2D 拷贝 + 持久缓冲**，其余一律不动。

- 形态：每步一次，在 `prepare_attention_metadata` 的循环**之前**算出 3 组共享量，写进 1 个持久
  int32 设备缓冲（`torch.empty(capacity, int32)`，capacity ≥ 2·(rows+1) + 2·requests + 2·rows），
  用切片视图当算子参数；10 层只读。
- **必须写明的代价**：任务给的形态里没有 D2H，是因为假设输入在主机上。**实测不是**：
  `logical_positions`（`qsa_indexer.py:59-78`）与 `token_to_req`（`qsa_indexer.py:389-464`
  的 Triton 路径 `build_qsa_metadata_triton` 产出）**只在设备上**，
  `QSAIndexerMetadata` 不带 CPU 镜像（`qsa_indexer.py:576-604`）。
  所以 A1 至少 **2–4 次 D2H**（`raw.seq_lens[:requests]`、`raw.logical_positions[:rows]`、
  `raw.token_to_req[:rows]`，若要 `query_start_loc` 再 1 次），然后 1 次 H2D。
  `c_rt = 30–120 µs`（**未测**，按"每个 D2H 10–30 µs、H2D 5–15 µs"估算，必须在臂里实测并记录）。
- 预期：**A1 = 110 → 0 次设备算子/步**（只剩 2–4 次 D2H + 1 次 H2D），
  `P_removed = 1.553 ms`，但要减 `c_rt`。
- **允许的一个变体（仍算同一变量）**：把 `seq_lens`/`query_start_loc` 改用已经在主机的
  `input_batch.seq_lens_cpu`（`model_runner.py:982-999` 维护）与
  `common_attn_metadata.query_start_loc_cpu`（`utils.py:141`），从而只留 2 次 D2H。
  **该变体必须额外过一道正确性门**（§6.4）：CPU 镜像只在"无投机解码、无 CP、非 sparse offload"
  时与设备逐位一致（`cpu_length_sync.py:13-116` 的前提）；不一致时必须回落到设备 D2H 版本，不许猜。

### 5.3 两条臂的读数矩阵（预注册，避免事后再解释）

| A0 | A1 | 读法 |
|---|---|---|
| PASS | — | 机制成立，且**不需要 CPU 路线**：按 A0 进实现（更便宜、无 D2H） |
| FAIL | PASS | 机制成立但"去重"不够（例如 a 未标定导致 11 次发射仍贵）：按 A1 进实现 |
| FAIL | FAIL | **机制被证伪**（删发射不省墙钟）⇒ 判死，写进状态文档"已判死" |
| PASS | FAIL | 预期内：说明 D2H 太贵。按 A0 进实现，A1 记为"传输死、机制活" |

**A1 只在 A0 未过 300 µs 时才必须跑**（省卡）；但两条臂的判据与预期已在本文写死，不是看到数据再补。

### 5.4 与契约 §1 的偏差（显式记录）

契约要求"下界臂在评审前就在设备上测出来"。本角色**无卡**，所以本文交付的是
**可执行的下界臂 + 预注册判据**，并把该臂排为实现第 0 步：**未过则不进产品码**。
这不是"待定"，是"判决前置到实现的第一步"。

---

## 6 正确性

### 6.1 默认档：Gate W（逐位），不是 U 档

`T` 里的算子**全是整数、全精确**：`floor_divide`/`remainder`（除数为 4）、`clamp_max`、
`clamp_min`、`add(+1)`、`minimum`、`to(int64/int32)`。没有浮点、没有归约、没有顺序敏感。
⇒ **验收用 `torch.equal`（逐位），任何 mismatch ≠ 0 一律判死**（契约 §5/§5.1 Gate W）。
A0 连算术位置都没变（只是少算 9 遍），逐位**由构造保证**；A1 换了执行载体（设备 int32 →
numpy int64 → 设备 int32），但因为都是小整数精确运算，仍然要求逐位，**不许**先声明 U 档。

### 6.2 numpy 复刻必须守住的 5 条语义（每条都有对应的单测）

| # | 语义 | 依据 | numpy 写法 |
|---|---|---|---|
| 1 | `torch.minimum(int64, int32)` **提升到 int64** | `providers/capability/qwen4_step_prep.py:23-30` 的既有注释 | 两侧都先 `astype(np.int64)` 再 `np.minimum` |
| 2 | `positions.add(1).clamp_min(0)` 在 **int64** 里做 | `:342`（`logical_positions` 是 int64） | `np.maximum(pos + 1, 0)`，pos 为 int64 |
| 3 | **负请求索引回绕**：`seq_lens[token_to_req]` 中 `-1` 指向**最后一行** | `:338-340` 注释（图填充行用 -1） | 直接用 `arr[idx]`，**禁止** `clip(idx, 0, n-1)`（那会把 -1 变成 0，是错的） |
| 4 | `floor_divide` 对负数是**向下取整**（不是截断） | torch 语义 | `//`（numpy 同语义）；`visible` 已 `clamp_min(0)`，负数不进除法 |
| 5 | 收窄点与基线一致：先 `min` 再 `.to(torch.int32)` | `:344` | `np.minimum(...).astype(np.int32)`，且断言 `0 ≤ v ≤ 2^31-1` |

`remainder`：torch 与 numpy 都按"除数符号"取模；输入非负（`seq_lens ≥ 1`）⇒ 0…3。
单测里仍要放一条 `seq_lens=1` 与一条 `seq_lens` 为 4k−1/4k/4k+1 的向量。

### 6.3 验证矩阵（必须在实现后、上卡前跑完）

| 层 | 内容 | 通过条件 |
|---|---|---|
| CPU 单测 | `tests/test_qwen4_meta_fuse.py`：numpy 复刻 vs 原 5 行 torch 链；随机 + 对抗输入（pos∈{-1,0,1,3,4,7,8}、`token_to_req` 含 -1/-2、`seq_lens∈{1,3,4,5,7,8,32768}`、`rows∈{0,1,2,8,16}`、`requests∈{1,8,16}`）各 10⁴ 例 | `torch.equal` 全绿；`rows=0` 不崩 |
| CPU 变换自检 | 对**在役文件**跑一次源码变换，两个锚点各命中 1 次（照 `R63 §1` 的交叉验证做法） | 命中失败必须 `RuntimeError`，不许静默降级 |
| CPU 数值等价 | 用假 `metadata` 对象跑 10 层循环两遍（开关 off/on），比较 5 个输出向量 | `torch.equal` 全绿 |
| 设备逐位 | 开关 off/on 两态，同 24 请求、同 prompt，`torch.equal` 比较 `qsa_lightning_v2_metadata`、`qsa_gbsa_metadata` 的**全部**张量 | mismatch = 0；形状/ dtype 也须一致 |
| 边界 | `rows` 1/8/16；`seq_len` 1/4k−1/4k/4k+1；prefill 与 decode 混合步（`qsa_request_plan != None` 时本臂应**不介入**） | 逐位一致，且混合步 `hits` 计数不虚增 |
| 图捕获 | `full_graph=True` 的捕获/重放路径（`cuda_graph` 打开） | 不出现 `.item()`/D2H 在图捕获里；捕获成功 |

### 6.4 A1 变体（用 CPU 镜像）的额外门

必须在同一进程里对 ≥100 个 decode 步做一次"设备 `seq_lens` vs `input_batch.seq_lens_cpu`
逐位比较"的**离线校验**（这一步允许一次 D2H，只在校验轮里做，不进热路径），
覆盖：MTP/投机解码开关两态、CP=1/2、`sparse_kv_offload` 开关两态。
**任一组不等 ⇒ 该变体判死**（改用设备 D2H 版本），并把结论写进"已判死"表。

---

## 7 接入分层（providers 只声明 / bridge 安装 / resolve 决策）

### 7.1 文件与职责

| 层 | 文件（新建） | 内容 | 硬约束 |
|---|---|---|---|
| L4 `providers/` | `tileinfer/providers/capability/qwen4_meta_fuse.py` | **纯声明 + 纯函数**：`shared_signature(...)`、`lightning_common_torch(...)`、`gbsa_visible_counts_torch(...)`、`gbsa_visible_counts_numpy(...)`、`NUMERIC_CONTRACT`（§6.2 的 5 条，作为常量文本进 manifest） | 只 import `torch`/`numpy`；**不许** import `vllm`/`vllm_ascend`（与 `providers/capability/qwen4_step_prep.py` 同规矩） |
| 声明 | `tileinfer/providers/candidates.py` | `QWEN4_META_FUSE = ProviderSpec(capability=Capability.ATTENTION_FULL, name="tileinfer.qwen4_meta_fuse", impl="tileinfer.providers.capability.qwen4_meta_fuse", status="candidate", scope="model", install="model_impl", evidence="docs/design/qwen4_meta_fuse.md", delete_when="vllm-ascend 的 `_prepare_gbsa`/`_prepare_lightning` 不再逐层重算，或本项判死")` | 候选**不是默认**；`evidence`/`delete_when` 必填（`docs/development-rules.md` §12） |
| L5 `bridge/` | `tileinfer/bridge/qwen4_meta_fuse.py` | 读厂商源码 → 变换 → `exec` → 绑 `Qwen4ExpPreparedInputAdapter` 的类属性；开关解析；控制文件轮询；计数器；manifest；liveness/自报状态 | 与 `bridge/qwen4_step_prep.py` 同构（`inspect.getsource` → `textwrap.dedent` → 锚点断言恰好 1 次 → `exec(compile(...), vars(IA))` → `setattr(cls, ...)`） |
| L5 注册 | `tileinfer/bridge/compat_hooks.py` | `HOOKS["qwen4_meta_fuse"] = CompatHook(kind="monkeypatch", target="vllm_ascend.models.qwen4_exp.input_adapter.Qwen4ExpPreparedInputAdapter._prepare_lightning/_prepare_gbsa", installer="tileinfer.bridge.qwen4_meta_fuse:install", disable_env="TILEINFER_DISABLE_QWEN4_META_FUSE", delete_when=…, evidence="docs/design/qwen4_meta_fuse.md")` | 走已有的 bring-up hook 通道（与 `host_attr` 一样不需要 plan selection） |
| L3 `resolve/` | `tileinfer/resolve/decide.py` | **决策 = 不选它**：默认计划里该 provider 保持 `status="candidate"`，只有 `--allow-candidates` 的 bring-up 计划才可能选到；另加一条断言测试：任何默认计划都不得把 `tileinfer.qwen4_meta_fuse` 选为默认 | 不新增 `Capability` 枚举成员（会牵动 `tests/test_v3_contracts.py` 的封闭性 pin，契约 §5.4「pin 漂移」） |

### 7.2 开关（写死）

| 变量 | 作用 | 默认 |
|---|---|---|
| `TILEINFER_QWEN4_META_FUSE=1` | 安装本接缝（`0`/未设 = 一个属性都不加、热路径与今天逐位相同） | 关 |
| `TILEINFER_DISABLE_QWEN4_META_FUSE=1` | **回滚变量**，优先于上面；也用于"装了但要跑对照组" | — |
| `TILEINFER_QWEN4_META_FUSE_CONTROL=<path>` | **运行时交替**：`1|on` 走本接缝，`0|off` 委派捕获的原厂方法；未设 ⇒ 热路径零 `open`/`stat` | 未设 |
| `TILEINFER_QWEN4_META_FUSE_POLL_EVERY=N` | 每 N 次元数据调用读一次控制文件（默认 16） | 16 |
| `TILEINFER_QWEN4_META_FUSE_MANIFEST=1` | 退出 + `SIGTERM` 打 manifest（含 `hits`） | 关 |
| `TILEINFER_QWEN4_META_FUSE_MANIFEST_EVERY=N` | 每 N 次调用打一行（防 vLLM 引擎核自己的 SIGTERM 处理器覆盖，见 `bridge/qwen4_step_prep.py:90-92`、`:898-900`） | 0 |

**默认关闭时的等价性**：`install()` 在任何 env 命中之前不 import 厂商模块、不读文件、不改类属性；
`prepare_attention_metadata` 走原厂实现。这是"逐位等价"的字面意思，也是回滚臂。

### 7.3 装不上时如何自证（必须打印 `hits > 0`）

计数器（进 `metrics()` 与 manifest）：

| 计数器 | 含义 | 健康值 |
|---|---|---|
| `meta_fuse_calls` | 进入 `_prepare_lightning`/`_prepare_gbsa` 的次数（两条路径各 10 次/步） | ≥ 20 × 步数 |
| `meta_fuse_hits` | 在算术**之前**命中去重的次数（A0/A1 的融合分支） | **> 0**，且 `hits/calls ≥ 0.85`（理论 0.9） |
| `meta_fuse_misses` | 每步每个种类第一次（要真正算） | ≈ `calls/10` |
| `meta_fuse_builds` | A1 里构建共享向量的次数（A0 恒 0） | ≈ `calls/10` |
| `meta_fuse_d2h` | A1 的 D2H 次数（A0 恒 0） | = `builds` × (2…4) |
| `meta_fuse_fallbacks` | 走了原厂路径（异常/门不满足） | **必须 0**（>0 即本轮 INVALID） |
| `gate_reasons` / `gate_inputs` | 按门分桶的拒绝原因 + 首次判据的实际 int/shape/dtype | 只用于诊断 |

自报一行必须形如：`meta_fuse=installed(hits=900 calls=1000 transform=ok)`；
未安装时 `meta_fuse=requested-but-not-installed(failed: RuntimeError: anchor_missing)`。
**liveness 只许从精确字段解析**（`tools/liveness_probe.py` 的三个取值
`installed / not-requested / requested-but-not-installed`），不许正则匹配整行（R74 F1 的教训）。

### 7.4 与既有 `step.prep.qsa` 接缝的互斥（必须先定，否则会测错东西）

既有接缝 `qwen4_step_prep`（`bridge/qwen4_step_prep.py`，开关 `TILEINFER_STEP_PREP_QSA`）的
**seam 2** 已经把 `_prepare_gbsa` 的 `visible/counts` 块换成一个 Triton kernel
（`transform_gbsa_source`，锚点见 `bridge/qwen4_step_prep.py:410-431`；本机在役文件已核对：
dedent 后两个锚点各命中 1 次）。它与本设计的 A0/A1 **打在同一段代码上**。

规定（写死，二选一，不许同时装）：

1. `qwen4_meta_fuse.install()` 先读 `bridge.qwen4_step_prep.state()["gbsa_seam"]`；
   已绑 ⇒ **拒绝安装**，打印 `meta_fuse=not-installed(conflict: step_prep gbsa seam)`
   （fail-closed，不覆盖别人的绑定）。第二条判据是 step_prep 的开关**显式 armed**
   （`TILEINFER_STEP_PREP_QSA` 设成真值且未被 `TILEINFER_DISABLE_QWEN4_STEP_PREP` 关掉）——
   R103 起该开关默认开启，若把"默认开"也算 armed，本接缝将永远无法安装；因此 A/B 必须
   显式 `TILEINFER_STEP_PREP_QSA=0`（见 §8.1），这也让"两个都显式开"仍然 fail closed。
2. 反向同理：`qwen4_step_prep` 的 seam 2 若发现 `meta_fuse` 已绑 `_prepare_gbsa`，跳过 seam 2 并在
   manifest 记 `gbsa_transform="skipped: meta_fuse owns _prepare_gbsa"`。
3. `qwen4_step_prep` 的 `delete_when` 里"`_prepare_gbsa` stops recomputing visible/counts once per
   layer"这条目标，若本设计 PASS，应在实现评审时把 seam 2 标为**被取代**（同一个目标不保留两套实现）。

既有接缝的 **seam 1**（`qsa_indexer.py:467 _build_qsa_metadata_torch`，每步 2 次、
`to/where/copy_` 合计约 0.24 ms）**不在本臂**：它不在 `_prepare_lightning/_prepare_gbsa` 里，
动它就是第二个变量。它由既有接缝负责，本轮不碰。

---

## 8 判据（写死，三档 + 装置门）

### 8.1 装置

- **同进程交替**（契约 §2.6）：一次起服，控制文件每 `BLOCK_S` 翻转；`tools/ab_analyze.py
  --toggle-blocks` 判决。整臂交替（换起服、两组各起一次）**不许**用于本判据：σ≈1 ms 会吃掉 300 µs。
- **c=1**：客户端开 1 条持续流（`--concurrency 1`），按块切分、不中断；`BLOCKS=12`（6 对）；
  `BLOCK_S=20`；`SETTLE_S=2`；`POLL_EVERY=16`。每块**有效请求数 ≥ 8**（共享同一 prompt、同 OSL）。
- **探针关闭**（`TILEINFER_HOST_ATTR` 未设）：判定轮不许开 `cProfile`。
- **既有接缝关闭**：`TILEINFER_STEP_PREP_QSA=0`（或 `TILEINFER_DISABLE_QWEN4_STEP_PREP=1`）。
  自 R103 起该开关**未设即开**，所以"未设"不再等于"关闭"；两套实现仍然互斥（§7.4），
  不显式关掉 step_prep 就跑 meta-fuse 的 A/B，装上的只会是 step_prep 的 seam 2。
- **前置工具改动（必须在跑之前完成并自测）**：
  1. `tools/ab_client.py` 的并发数从硬编码 8 改成 `--concurrency`（默认 8，保持既有 A/B 不变）；
  2. `tools/run_toggle_ab.sh` 把"接缝名/开关/控制文件/计数器键"参数化（`SEAM=meta_fuse`），
     计数器门改为 `meta_fuse_calls>0 ∧ meta_fuse_hits>0 ∧ hits/calls ≥ 0.85 ∧ fallbacks == 0`；
  3. `tools/liveness_probe.py` 支持 `meta_fuse=<state>` 精确字段；
  4. 上述三项**默认行为不变**，并有 CPU 测试守住。

### 8.2 预注册 meta（在第一个块之前落盘，看到数据后不许改）

```json
{
  "mode": "toggle-blocks",
  "seam": "meta_fuse",
  "metric_primary": "per_req_p50_ms",
  "metric_co": "tpot_p50_ms",
  "effect_us": 300.0,
  "aa_max_us": 50.0,
  "min_pairs": 5,
  "pairs_planned": 6,
  "blocks_planned": 12,
  "block_s": 20.0,
  "settle_s": 2.0,
  "concurrency": 1,
  "sign_alpha": 0.05,
  "load_match_us": 1.5,
  "arm_spread_us": 1500.0,
  "pairing": "adjacent opposite-state blocks; difference = on - off (fused - vendor)",
  "power_sigma_us": 50.0
}
```

### 8.3 三档（判决器打印 `verdict / pairs_used / pairs_required / median_diff_us(双指标) /
sign_test_p / load_rho / drift_us / power`）

| 档 | 条件（全部满足） | 动作 |
|---|---|---|
| **PASS** | `pairs_used ≥ 5`；6 对配对差**全部同号**（全负）；精确单侧符号检验 `p ≤ 0.05`（n=6 ⇒ p=0.0156）；**双指标**（`per_req_p50_ms` / `tpot_p50_ms`）同号且配对中位都 `≤ −300 µs`；`fallbacks == 0`；`hits/calls ≥ 0.85` | 进实现（A0 或 A1，按 §5.3 的读数矩阵）；≥500 µs 且逐位全绿 ⇒ 可排产品码（仍需默认关 + 单独评审） |
| **INCONCLUSIVE** | 同号但配对中位 `> −300 µs`；或对数不足；或窗口不平稳（负载差/臂内跨度不过门） | 默认关，不排产品码；`need_more=true`，最多按预注册再补一轮 |
| **FAIL** | 配对差**不同号**；或同号但中位为正（退化）；或 `fallbacks > 0` 导致的"假阴性" | **判死**：写进状态文档"已判死"表 + 复跑件路径；代码不进产品码（默认关也算负债，契约 §6） |

**装置门（⇒ 该轮 INVALID，不进入判决）**：`max_procs > own_procs + allow_procs`；
任一块有效请求数 < 8 或客户端 rc≠0；任一块 `state=unknown`；`/proc/<pid>/environ` 与期望值不逐字一致
（`TILEINFER_QWEN4_META_FUSE=1`、`..._CONTROL`、`..._POLL_EVERY`、`..._MANIFEST=1`）；
`meta_fuse_calls == 0`（一次都没进接缝）；缺 base/fuse 任一块。

### 8.4 设备侧附带门（契约 §5.4「判决量必须钉在设备侧」）

`PASS` 还要求一个**只许下调**的门：在 on/off 各取 1 个块、同形状、10 s 的 device 级采集
（profiler 或既有 exposure 工具）里，**设备步墙钟不退化**：

```
median(step_wall_device | on) ≤ median(step_wall_device | off) + 50 µs
```

不过门 ⇒ 从 PASS 降为 INCONCLUSIVE，并写明"主机时间下降、设备步墙钟未动 ⇒ 未过线（依赖型）"。
这条门**不能**把 INCONCLUSIVE/FAIL 升成 PASS。

### 8.5 复跑件（写进结论，不带路径的结论不算）

`.work/qwen4/design/raw/toggle_<TS>.jsonl`（逐块）、`.meta.json`（预注册）、
`_<TS>_judge.json`（判决）、`_<TS>_flips.log`（翻转时刻）、`.work/qwen4/logs/r*_toggle_*.log`
（起服 + manifest）、以及 `npu-smi` 与各臂 `/proc/<pid>/environ` 的原文摘录。

---

## 9 最可能失败的原因（按概率排序，逐条给判据可分性）

| # | 原因 | 为什么会发生 | 怎么在数据上认出来 | 认出来之后 |
|---|---|---|---|---|
| 1 | **省下的主机时间没被暴露**：`clamp_max/add/minimum` 的 27–29 µs/次里含设备侧等待，删掉算子只是把等待挪到下一个同步点 | 契约 §2.3"占用≠暴露"；R53 的 213 次发射只换 238 µs 就是同族先例 | 上/下两个块 `per_req_p50` 同号但中位 <300 µs；同时 host-side 计数证明 `hits>0`、发射数确实降了 | 判 INCONCLUSIVE（证据不足）或 FAIL（若中位≈0）；**不许**改判据凑结论 |
| 2 | **A1 的 D2H 吃掉收益**（`logical_positions`/`token_to_req` 只在设备上） | §5.2：任务形态假设输入在主机，实际不是 | `meta_fuse_d2h > 0` 且块差 ≈ 0 或为正；host 归因里出现新的 `_local_scalar_dense`/`to(cpu)` 行 | A1 判死，改跑 A0；机制仍活 |
| 3 | **互斥没生效，测到的是另一套实现**（既有 `step.prep.qsa` seam 2 也绑了 `_prepare_gbsa`） | §7.4；两套实现同目标 | `fallbacks>0` 或 `transform=skipped(conflict)`；`hits` 虚高但发射数不变 | 该轮 INVALID，先修互斥 |
| 4 | **`rows` 在 c=1 被图填充回 8**：判别实验 E1 无效，且"c=1 更快"的直觉不成立 | ACL graph 的填充行为（`model_runner.py:1163-1164`、`:1619-1670`）未在本设计里核实 | c=1 时 `alloc_sites` 仍显示 `(1,8,512)` / `(9,)` | E1 改做 E2/E3；判决仍按 §8 |
| 5 | **数值不等**（A1 的 numpy 复刻在边界上错） | 负索引回绕、int64 提升、收窄点（§6.2） | 逐位测试 mismatch≠0；或设备两态 `torch.equal` 失败 | 直接判死（Gate W），不许改口成 U 档 |
| 6 | **装上了但没被调用**（hook 到本栈不执行的函数） | 契约 §5.4 假阳性 | `meta_fuse_calls == 0`、`hits == 0` | 该轮 INVALID（不是"没收益"） |

---

## 10 实施顺序与工作量（设计→实现→校验三角分工）

| 步 | 内容 | 产出 | 卡 |
|---:|---|---|---|
| 0 | **下界臂 A0**：源码变换 + CPU 逐位测试 + 变换锚点自检 | 变换后的两个方法、`tests/test_qwen4_meta_fuse.py`、CPU 全绿 | 无 |
| 1 | 起服 + `meta_fuse` 计数器/manifest/liveness + 工具参数化（§8.1） | 起服日志里 `hits>0` | 有（起服一次） |
| 2 | 设备 toggle A/B（c=1，12 块，6 对）+ 判决 + 设备侧附带门 | `_judge.json` | 有（约 2×12×20 s + 起服） |
| 3 | 仅当 A0 未过 300 µs：A1（CPU numpy + 1 H2D + 持久缓冲） | 同上 | 有 |
| 4 | 校验由一个**独立 agent** 重跑判据、自建逐位对照、抽查实现是否偏离设计 | 校验报告（契约 §8） | 有 |

**判死即停**：第 2 步（或第 3 步）未过 ⇒ 写"已判死"，保留复跑件，不进产品码。

---

## 附录 A 被引用的源码位置（本机在役文件，`input_adapter.py` 405 行）

| 位置 | 内容 |
|---|---|
| `$SP/vllm_ascend/models/qwen4_exp/input_adapter.py:144-146` | `_layers` 由类名 `AscendQwen4ExpQSAAttention` 收集 |
| `input_adapter.py:210-248` | `prepare_attention_metadata` 主循环（10 层） |
| `input_adapter.py:224` / `:266-322` | `_prepare_lightning` 调用点 / def（`floor_divide:279`、`remainder:280`、`clamp_max:282`、签名 `:294-303`、查缓存 `:304`） |
| `input_adapter.py:242` / `:324-402` | `_prepare_gbsa` 调用点 / def（`to:336`、`add/clamp_min:342`、取值 `:343`、`to:344`、`floor_divide:345`、`clamp_max:347`、签名 `:349-361`、查缓存 `:362`、`zeros:369`、`arange:374`） |
| `input_adapter.py:250-264` | `_persistent_metadata`（输出持久缓冲 + `copy_:263`） |
| `$SP/vllm_ascend/models/qwen4_exp/model_state.py:84-93` | `AscendQwen4ExpModelState.prepare_attn` → 适配器调用 |
| `$SP/vllm/models/qwen4_exp/common/qsa_indexer.py:59-78` | `_logical_positions`（int64） |
| `.../qsa_indexer.py:389-464` | `build_qsa_metadata_triton` / `_build_qsa_metadata_torch` 产出 `token_to_req/logical_positions`（设备） |
| `.../qsa_indexer.py:576-604` | `QSAIndexerMetadata`（**无** CPU 镜像字段） |
| `$SP/vllm_ascend/ops/triton/qwen4_exp/prepare_qsa_visible_lengths_triton.py:9-40` | 与 `_prepare_gbsa` 的 `visible` **同语义**的一次性 Triton 实现（含负索引回绕），仅在 prefill union 路径每步调用一次（`qsa.py:682`） |
| `$SP/vllm_ascend/models/qwen4_exp/fia_short.py:28` | `QSA_FIA_SHORT_MAX_KV` 默认 **0** ⇒ `input_adapter.py:235` 的 `.item()` 当前**不执行** |
| `$SP/vllm_ascend/worker/v2/model_runner.py:982-999` | `seq_lens_cpu` 主机镜像的维护（A1 变体的输入） |
| `tileinfer/bridge/qwen4_step_prep.py:410-431`、`:1029-1064` | 既有 seam 2 的锚点与"读源码→变换→exec→绑类属性"安装先例 |

## 附录 B 未测清单（契约 §7：没测就写"未测"）

| 项 | 状态 | 谁来测 |
|---|---|---|
| 每次发射的固定成本 `a`（µs/launch） | **未测**（无扫参） | 下界臂旁证 E2/E3 |
| 每次 D2H / H2D 的成本 | **未测**（按 10–30 / 5–15 µs 估） | A1 块的 `meta_fuse_d2h` + host 归因 |
| profiler 膨胀系数 `k` | **未知**（本文用 1.3 / 2.2 两个口径） | 一次"开关 profile 的同一份代码"对比 |
| c=1 的步墙钟与 TPOT | **未测** | 驱动第 1 个块 |
| `rows` 在 c=1 是否被图填充 | **未测**（E1 的前提） | `alloc_sites` / counters |
| 本设计对 prefill 步的影响 | **不适用**（`qsa_request_plan != None` 时本臂不介入） | 由混合步逐位测试覆盖 |

## 附录 C 与 `perf_design_contract.md` 的逐条对照

| 契约条款 | 本文位置 | 说明 |
|---|---|---|
| §1 证伪下界臂 | §5 | A0（主）/A1（任务指定），预期区间与读数矩阵写死；**评审前实测**这一条因无卡未满足，已显式记录（§5.4） |
| §2 成本模型来源 | §3.1 | 1 个样本、无扫参 ⇒ 判为"未验证"，只给比例 |
| §2.2 形状/次数从源码核实 | §1.2、§2.2 | `alloc_sites(:369 calls=1)` + `_persistent_metadata n=2` 证明去重已命中 |
| §2.3 占用≠暴露 | §3.3、§9#1 | 用 `ε=0.73` 的实测锚点与 `ε=0.5` 的压力口径各给一档 |
| §4 区间判别 | §4 | 派发受限 + E1/E2/E3 与判据数字 |
| §5 判据写死/逐位优先 | §6、§8 | Gate W；三档 + 装置门 + 设备侧附带门 |
| §5.2 小收益不用端到端 | §3.3、§8.1 | 分母 3.1–5.2% ⇒ 只用同进程交替；端到端只作"没变坏"旁证 |
| §5.4 生效证明 | §7.3、§9#6 | `hits>0` + `hits/calls ≥ 0.85` + `fallbacks == 0` |
| §6 死/活 | §8.3、§10 | FAIL 即判死并记录复跑件 |
| §7 先测后设 | 附录 B | 未测项逐条列出，不用"约等于" |
| §8 三角分工 | §10 | 实现与校验分离 |
