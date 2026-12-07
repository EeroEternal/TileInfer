# 模型验证矩阵

> 一个模型"在役"，不是"服务能起"，而是下面每一格都有可复现的证据。
> 本文件是 [`acceptance.md`](acceptance.md) §2.2 的展开，也是
> [`long-term-task.md`](long-term-task.md) §4 第 10 条的执行表。
>
> 当前对象：**Qwen3.6-35B-A3B**（基线模型）。M5 起每个新模型——尤其是厂商部署不了的——
> 沿用同一张表，另加缺口报告与 provider 证据。

---

## 0. 规则

1. **空格不是通过。** 必填格必须有证据；没测过的能力写"未验证"，不能写"支持"。
2. **"厂商已支持"不免测。** 厂商支持只说明能力存在；要的是在本机、本参数、本组合下跑过。
3. **组合格单独跑。** 长上下文 × 图、投机 × 图、投机 × 长上下文，不能由单格推断。
4. **证据五件套**：命令、时间、参数、原始日志/JSON、对照（基线或参考实现）。
5. **基线分支**按 [`acceptance.md`](acceptance.md) §2.1：有基线用比值，无基线用绝对口径 +
   参考实现一致性；禁止跨场景拼比值。
6. **回退非 0 是缺陷**，不是"正常降级"；回退要计数、进日志、能被断言。
7. **未启用的能力要显式声明**（量化 / TP / EP / 视觉），不能留空让人误读成"支持"。
8. **部署受审批约束**：见 §6；任何起服务、重启、绑端口、占卡，先征得使用者同意。

状态列是 2026-11-12 的快照；每次验证后同步 [`status.md`](status.md)，两处冲突以 status 为准。

> **算子级精度不按本文判。** 换/融合一个算子时的判据见 [`accuracy.md`](accuracy.md)
> （L1：p99.9 ≤1 ulp、max ≤2 ulp、不劣于厂商；L2：bf16 rtol 1.6e-2 / cos ≥0.9999；
> D：同配置两跑逐位相同）。本文里的"与基线一致/逐位对比（logprobs 四位）"是**模型级 C2**
> 的样本证据，**不是**要求新算子与厂商算子逐位相同——跨实现逐位不可达，也不作门禁。

---

## 1. Qwen3.6 验证矩阵

### 1.1 基础端到端

| # | 场景 | 证据 | 门 | Qwen3.6 |
|---|---|---|---|---|
| E1 | 4K 内单流，温度 0 | 完整输出 + 与基线逐位对比（logprobs 四位） | C1 + C2 | ✅ 2026-11-12 |
| E2 | `doctor` 四道门 | plan / layer_guard / bridge / graph_metrics | 全 PASS | ✅ 4K 下 |
| E3 | 同输入复跑一致 | 两次请求的 token 与 logprobs | 完全一致 | ⬜（每档长上下文/投机都复跑一次） |

### 1.2 长上下文

| # | 场景 | 证据 | 门 | Qwen3.6 |
|---|---|---|---|---|
| L1 | 8K prompt | TTFT/TPOT、HBM 峰值、输出与基线一致 | C1–C4 | ✅ 2026-11-12：TTFT 1.0080×、TPOT 0.9988×；9/9 needle 逐 token 同；[证据](notes/m1-long-context.md) |
| L2 | 16K | 同上 | 同上 | ✅ 2026-11-12：TTFT 1.0108×、TPOT 1.0018×；9/9 needle 同 |
| L3 | 32K | 同上 + 图回退 | 同上 | ✅ 2026-11-12：TTFT 1.0077×、TPOT 1.0019×；6 图/0 回退；32K 峰值 HBM 107,380 MB |
| L4 | 128K | 同上 + 峰值激活 | 同上，可单独放宽并发 | ✅ 2026-11-12：单流 TTFT 0.9433×、TPOT 0.9884×、吞吐 1.0117×；3/3 needle 逐 token 同；2 图/0 回退；峰值 HBM 107,374 MB |
| L5 | >128K（config 上限 262,144） | 仅历史探索，**不纳入验收** | — | ⬜ 2026-12-01 移出验收；2026-11-12 的 262K 探索记录保留在 `notes/m1-long-context.md`，不作为模型验收结论 |

**2026-12-01 口径：长上下文验收上限为 128K（L4）。** `max_position_embeddings=262144`
只是模型架构上限；L5 的 262K 试验仅作历史探索，不参与性能/质量验收，也不能用它判定
某个模型“验收失败”。LFM3 等尚未写 `max_context_verified` 的模型，仍需补到 128K 或
声明一个经过验证的更低上限。

长上下文必须记录：`max-model-len`、prompt tokens（以 usage 为准）、KV 容量、峰值 HBM、
是否触发 chunked prefill、TTFT 随长度的斜率。模型上限 262,144 不代表单卡一定能服务到；
测出来的可用上限写进声明，不写"理论上支持"。

参考：33K 配置下实测 KV 32.39 GiB / 1,383,782 tokens（约 24.5 KiB/token），
单请求 262K 的 KV 约 6.1 GiB，容量不是最明显的墙；**真正要先量的是 262K prefill
的峰值激活与非 torch 内存**。40,960/8 的 OOM 主要是 8 seq 放大的图/非 torch 内存，
不能外推成 128K/1 不可行；128K 单流已过（L4）。262K 单流能起（峰值 HBM 约
107,376 MB），但 d90 检索失败、C4 边缘失败，L5 判不过；**实际质量上限是 128K**。

prompt 用 `benchmarks/make_long_prompt.py --tokens N --out /tmp/prompt-Nk.txt` 生成，
探针用 `TI_PROMPT=/tmp/prompt-Nk.txt benchmarks/v3_long_ttft.py <port> <label> <out> [runs]`；
正确性用 `benchmarks/needle_probe.py`（10% / 50% / 90% 三个深度埋码），操作步骤见
[`notes/long-context-runbook.md`](notes/long-context-runbook.md)。
两者都以 `usage.prompt_tokens` 为准，不拿字符数冒充 token 数。

### 1.3 图模式

| # | 场景 | 证据 | 门 | Qwen3.6 |
|---|---|---|---|---|
| G1 | 4K 单流 + conc16 | `captured_graphs`、`capture_keys`、`decode_hits`、`fallbacks` | 捕获 > 0，稳态回退 = 0 | ✅ 8 张（4 FULL + 4 PIECEWISE），0 回退 |
| G2 | 32K 长上下文 | 同上 | 同上 | ✅ 6 张（3 FULL + 3 PIECEWISE），0 回退（2026-11-12，33K cap） |
| G3 | 投机开启 | 同上 + capture sizes 含 `num_spec_tokens + 1` 的倍数 | 同上 | ⬜ |
| G4 | batch 1/4/16/32/64 | 每个尺寸都命中捕获图 | 回退 = 0 | 部分：1–32 已捕获，64 未验 |
| G5 | 投机 + 长上下文 | 同上 | 同上 | ⬜ |

### 1.4 投机解码

| # | 场景 | 证据 | 门 | Qwen3.6 |
|---|---|---|---|---|
| S1 | ngram 冒烟（无 draft 权重） | 服务起、输出、投机 token 统计 | C1；不要求加速 | ✅ 2026-11-12：4K/16K 服务与输出通过；acceptance 60.8% / 56.9%（mean 1.61 / 1.57）；不要求加速 |
| S2 | MTP k=1，4K | 套件、needle、接受率、TPOT | Q1 任务正确 + Q3 性能（非逐位） | ✅ 2026-11-12：套件 8/8、needle 9/9、Q2 两次一致、Q3 93.9% / 1.35×；非逐位；[证据](notes/m1-spec-quality.md) |
| S3 | MTP k=1 + 图 | `captured_graphs`、`fallbacks` | 回退 = 0 | ✅ 6 图（PIECEWISE 3 / FULL 0）、0 回退；MTP+32K Q5 已跑 |
| S4 | MTP k=1 + 长上下文 32K/128K | 同上 + HBM | Q1 + 回退 = 0；长上下文单列 | ⚠️ 32K：9/9、TTFT 1.037×、6 图/0 回退；acceptance 81–88%；128K 未测 |
| S5 | 投机验收口径写进声明 | `manifests/` 里的字段 | 见下 | ✅ 2026-11-12：S-Q Q1–Q5 写入 `acceptance.md` §2.3，明确非逐位 |

**投机口径已定：B 质量等价（非逐位）**，细则见 `acceptance.md` §2.3。

- 4K：套件 8/8、needle 9/9、同请求两次完全一致、接受率 93.9%、TPOT 1.35× → S2 过。
- 32K：needle 9/9、TTFT 1.037×、6 图/0 回退；acceptance 81–88%，按长上下文单列记录，
  不套用 4K 的 90% 门 → S4 只算部分通过，128K 未测。
- 严格逐位证据保留为诊断（8K 第 58 token、4K char 71），不再作为 S2 的门。
- **接受率**：记录 `accepted_tokens / draft_tokens`，低接受率要能解释。

厂商侧已具备的条件（2026-11-12 代码核对）：模型 `mtp_num_hidden_layers=1`、权重里
19 个 `mtp.*` 张量；vLLM 0.23 有 `qwen3_5_mtp.py`；vllm-ascend 把 `qwen3_5_moe` 映射到
`qwen3_5_mtp`，并注册了 GDN / KV 绑定 / 拒绝采样补丁。**这是"能力在"，不是"已验证"。**

2026-11-12 实测补充（[`notes/m1-mtp-smoke.md`](notes/m1-mtp-smoke.md)）：

- MTP 能加载（`Qwen3_5MoeMTP`，权重 +2.52 GiB），接受率 93.9%、mean acceptance 1.94，
  非流式 128 token 约 **1.35×**；图 6 张、0 回退，但 FULL=0。
- **严格逐位未过**：同 cap 下 MTP 与不启用投机在 8K 第 58 token 分叉（max logprob 0.76）；
  ngram 与不启用投机在第 10 token 分叉；MTP 与 ngram 也互不相同；MTP 自身两次一致。
- 图/async/cascade 已排除：非投机 FULL 与 PIECEWISE 输出完全相同；MTP eager 与
  PIECEWISE 输出完全相同；但 MTP 与 ngram 仍与非投机在 8K/4K 分叉。MTP 从第 2 个
  token 起 logprob 漂移，ngram 到第 10 个 token 才分叉，指向 GDN spec 多 token 前向；
  不是启动参数能修的，继续需插桩/厂商修复。
- 2026-11-12 决议 **B（质量等价）**：投机不再要求逐位，按 `acceptance.md` §2.3 的
  S-Q 门。Q1 套件 8/8 + needle 9/9、Q2 两次 `same`、Q3 93.9% / 1.35× 全部过，S2 判过；
  S4 32K 的 needle/图/TTFT 已过、acceptance 81–88%、128K 未测，只算部分通过。严格逐位
  证据保留为诊断，不再作为门。

### 1.5 并发

| # | 场景 | 证据 | 门 | Qwen3.6 |
|---|---|---|---|---|
| P1 | conc 1 / 4 / 16 | 吞吐、TTFT、TPOT 与基线比值 | C4 | ✅ |
| P2 | conc 32（当前 `max-num-seqs` 上限） | 同上 + 回退计数 | C4 | N/A（控制模型，见 §1.9） |
| P3 | conc 64 | 同上；需先抬 `max-num-seqs`，重新捕获图 | C4 + 回退 = 0 | N/A（控制模型，见 §1.9） |

### 1.6 冷启动

| # | 场景 | 证据 | 门 | Qwen3.6 |
|---|---|---|---|---|
| K1 | 清空 `torch.compile` / AOT 缓存后启动 | 到 `/health` 时间、首请求 TTFT、编译日志 | 启动时间可测量；请求期零编译 | N/A（控制模型，见 §1.9） |
| K2 | 同一配置热缓存复跑 | 同上 | 两臂条件一致才可比值 | N/A（控制模型，见 §1.9） |
| K3 | TileLang 缓存清空（涉及我方 kernel 时） | 每核编译时间 | 构建期预编译，运行期只命中缓存 | N/A（当前全厂商 kernel） |

冷缓存指**编译缓存为空**，不是 KV cache 冷、也不是权重没加载。清缓存用"移走"不用"删除"，
两臂要同冷/同热，否则 A/B 作废。当前 v3/Qwen3.6 的冷缓存成本主要是
`torch.compile`（2026-11-12 启动日志：12.21 s，且有一次 AOT 加载失败后重编），
不是 TileLang；TileLang 的 70–100 s/核 要等 M5 引入我方 kernel 才成为主要项。

### 1.7 观测与证据

| # | 项 | 证据 | 门 | Qwen3.6 |
|---|---|---|---|---|
| O1 | 算子级审计 | `TILEINFER_AUDIT` JSON：类、impl、实例数、调用数 | 热路径无非厂商实现，或有解释 | ✅ 23 类 / 903 实例（类级） |
| O2 | 设备侧 profiler | `torch_npu.profiler` / msprof 的 kernel 列表 | 覆盖 decode 稳态 | N/A（控制模型，见 §1.9） |
| O3 | 回退计数 | `fallbacks`、`errors` | 稳态 = 0 | ✅ 4K / 32K / 128K / 262K / MTP 均 0 回退（图 8/6/2/2/6 张） |

### 1.8 范围声明（不许默认"支持"）

| 项 | Qwen3.6 现状 | 规则 |
|---|---|---|
| 量化 | 只跑 bf16 | 未验证的组合不声明支持 |
| TP / EP / 多卡 | 未做，单卡 | 明确延后；不要用"理论上" |
| 视觉输入 | 模型是多模态架构，只跑文本 | 若目标含图，补 image 请求；否则写"不支持" |
| 前缀缓存 / 其他调度特性 | 未单独验 | 不作为"支持"的依据 |

### 1.9 控制模型免测项（仅 Qwen3.6）

> C2 样本形态：manifest 声明 `benchmark.api="chat"` 和 `messages`，冻结值来自 chat 端点。
> 用 `/v1/completions` 发送同一个 `prompt` 会得到首 token `" Paris"`，不是 `"Here"`；
> 端点不同就不构成同一条 C2 证据（2026-12-01 回归时发现并修正）。

Qwen3.6 是**控制模型**，用来校准 TileInfer 在厂商已支持路径上的行为，不是补缺口交付物。
2026-11-12 用户明确：不再为它跑并发/冷启动/profiler。因此：

- **P2/P3 免测**：并发是 M5 新模型/容量问题，不是控制模型的"跑通/跑对"。
- **K1/K2 免测**：冷编译缓存是部署验收，不是控制模型门。
- **O2 免测**：设备 profiler 是诊断证据，不是功能门。

这些 N/A **不放宽 §2**：M5 新模型仍必须验 MTP/图模式/长上下文/并发/冷启动；
免测只适用于控制模型，不能拿 Qwen3.6 的 N/A 去推断新模型。

---

## 1bis. MuseGlimmer-30B（厂商缺失架构，V3 bridge）

> 2026-11-17/18 单卡 Ascend950PR，真权重。基础矩阵 `max-model-len 32768 / max-num-seqs 8 /
> gpu-memory-utilization 0.85`；128K 与 16/32 路使用 `max-model-len 131072 / max-num-seqs 32 /
> gpu-memory-utilization 0.9`。完整命令与原始数字见
> [`notes/muse-glimmer-v3-validation-20261117.md`](notes/muse-glimmer-v3-validation-20261117.md)。
> **状态：C1–C4 已过（单卡 + TP=2；C2 用 fp32 oracle + 声明容差，C4 用绝对门）。128K 单流/图、128K needle、8/16/32 路、128K×4、TP=2 C4 已验；无独立厂商基线（N/A，厂商无该架构）。**
> **2026-12-01 增补：TP=4 的 C1/C3 通过（6 图、0 回退）；TP=4 C2 不在声明范围**——token 集合
> 相同，但 top-1 logprob 差 **4.18e-3**，超出 `tolerance_tp.top1_logprob=2e-3`，因此不能写
> “TP=4 跑对”。`tolerance_tp.verified_tp=[2]` 已把 C2 的适用范围显式收窄到 TP=2。

| # | 场景 | 证据 | 门 | MuseGlimmer |
|---|---|---|---|---|
| C1 | 端到端服务 | `/v1/models` + chat 200，ATEM parser 生效 | 能返回完整输出 | ✅ |
| C2 | 数值一致 | fp32 CPU oracle；top-5 全同，top-1 差 3.7e-5、最大 0.059（容差 1e-3 / 0.1） | 参考实现容差内 | ✅ |
| C2-TP | 跨 TP 数值 | `check_c2.py --tp-size 2`：token 集合相同，top-1 差 **1.14e-3**（`tolerance_tp` 2e-3），top-5 max 0.058；TP=1/TP=2 各自复跑一致。**TP=4：top-1 差 4.18e-3，超出 2e-3** | 按 [`acceptance.md`](acceptance.md) §2.1.1 的声明容差；`verified_tp=[2]` | ✅ TP=2；TP=4 C2 不声明 |
| C3 | 图捕获 | 32K 8 图（PIECEWISE 4 + FULL 4）；4K 99/99 命中、0 回退；**TP=2：6 图、99/99、0 回退**；**TP=4（2026-12-01）：6 图、0 回退**；**128K×图：125,891 tokens、6 图、14/14、0 回退**；128K needle 125,325 tokens → content `7391`、150/150、0 回退 | 捕获 > 0 且回退 = 0 | ✅ |
| C4 | 性能 | 单流 41 ms/tok；8K TTFT 1.26 s（graph）；128K TTFT 30.3 s / TPOT 48.4 ms；8 路 175 tok/s；冷启动 38 s | 绝对门：TPOT≤100ms、8K TTFT≤3s、8路≥100 tok/s、冷启动≤120s | ✅ |
| C4-TP | TP=2 性能 | TPOT **23.9–24.1 ms**；8,675-token TTFT **0.62 s**；8 路 **279.4 tok/s**（max TTFT 0.252 s）；fresh-cache 冷启动 **75.2 s** | 同一绝对门 | ✅ TP=2 |
| P1 | 并发 8/16/32 | 956-token prompt，64 输出：175 / 331 / 608 tok/s；max TTFT 280 / 253 / 413 ms | 完成 + 计数 | ✅ |
| P2 | 128K × 2 并发 | 125,002-token prompt × 2，64 输出：128 tokens、33.7 s、max TTFT 30.4 s | 完成 + 计数 | ✅ |
| P3 | 128K × 4 并发 | TP=2、关 prefix cache：4/4 × 64 token，wall 76.1 s，max TTFT 74.2 s | 完成 + 计数 | ✅（TP=2；宿主 HCCL workaround） |
| L1–L4 | 8K/16K/32K/125K | 6,356 / 25,256 / 125,002 prompt tokens 完成；125K 为单流+图；125K needle head/middle 都答出 `7391` | 按模型上限 | ✅ |
| K1 | 冷启动 | fresh `VLLM_CACHE_ROOT`：单卡 38 s；**TP=2 75.2 s** 到 ready（weights 2.08 s，engine 1.93 s） | 可测量；≤120 s（TP=2 绝对门） | ✅ |
| MTP | 投机 | 该 checkpoint 无 MTP | 显式声明不支持 | N/A（显式） |

未验证格：**独立厂商 A/B = N/A**（vLLM/vllm-ascend 无该架构，按
`acceptance.md` §2.1 用绝对门）。TP=2 需要宿主把空的 `/etc/hccl_rootinfo.json` 临时移走（已恢复）。
跨 TP 的 C2 按 [`acceptance.md`](acceptance.md) §2.1.1 判（manifest 的 `tolerance_tp`）；LFM3 与
Nemotron 的 provider TP 尚未验证（LFM3 单卡 fail-closed；Nemotron 候选单卡）。

## 1.10 并行配置（TP）——控制模型与 route-O

> 规则见 [`acceptance.md`](acceptance.md) §2.1.1：跨并行配置的 C2 必须由 manifest 的
> `benchmark.tolerance_tp` 显式声明；没有声明就只能写 C1/C3/C4。
> 这里的 C1/C3 是"能跑/能上图"，不是"数值等价"。

| 模型 | 配置 | 结果 | 结论 |
|---|---|---|---|
| Qwen3.6（控制，厂商路径） | TP=2 | health 65 s；6 图；decode 15/15；0 回退 | ✅ C1/C3 |
| Qwen3.6（控制，厂商路径） | TP=4 | health 75 s；6 图；decode 99/99；0 回退 | ✅ C1/C3 |
| Qwen3.6（控制，厂商路径） | TP=8 | health 90 s；捕获 6 图；**首个请求挂起**（shared-memory broadcast starvation），`decode_calls=0` | ❌ 未验证 |
| MuseGlimmer（route-O） | TP=2 | C2 容差内（1.14e-3 ≤ 2e-3）；6 图；99/99；0 回退；128K×4 | ✅ C1/C2/C3 |
| MuseGlimmer（route-O） | TP=4 | C1 通过（62 s）；6 图、0 回退；C2 top-1 差 4.18e-3 > 2e-3 | ✅ C1/C3；C2 不声明（未达声明容差） |
| LFM3（route-O） | TP≥2 | short-conv 显式单卡；模型声明 `("single",)` | 显式拒绝（fail-closed） |
| Nemotron（route-O 候选） | TP≥2 | 候选 provider 单卡；manifest `support.tp=["1"]` | 显式拒绝（fail-closed） |

Qwen3.6 的跨 TP C2 **不声明**（无 `tolerance_tp`；TP=1/TP=2 第 7 token 分叉）。TP=8 的
挂起是厂商/HCCL/图路径问题，细节见 [`notes/qwen36-tp4-tp8-20261118.md`](notes/qwen36-tp4-tp8-20261118.md)。

## 2. 新模型附加项（M5+）

0. 先过**版本 gate V0**：确认这台 950 能否拿到更新的 vllm-ascend build；拿不到就冻结
   当前栈，并在 gap report 里写明"pinned-stack gap"。见
   [`notes/version-strategy.md`](notes/version-strategy.md)。
1. 先用 `tileinfer plan build` 得到缺口报告：`servable=False` 与 required gap 列表。
2. 每个 gap 对应一个 provider，声明五项：coverage / graphable / parallel / 证据 / `delete_when`。
3. 跑完 §1 全表；无厂商基线时按 [`acceptance.md`](acceptance.md) §2.1 的绝对口径。
4. 记录"从声明到在役"的人日与缺口条数（边际成本，见 acceptance §4）。
5. 接入点总数仍 ≤ 8（已定义 6，计划只选子集）；加第 7 个要改封闭列表并写例外说明。
6. 矩阵不是可选项：**新模型也必须验证 MTP / 图模式 / 长上下文 / 并发 / 冷启动**，
   不能只验"能跑"。

---

## 3. 判定

- 所有必填格有证据且过门 → 可以写"在役"。
- 任一稳态回退 ≠ 0 → 缺陷，停止加模型，先修根因。
- 未测 / 未启用 → "未验证 / 未声明"，不得写成"支持"。
- 组合格未跑 → 不能由单格推断"组合没问题"。

---

## 4. 证据落盘

- 状态页：`docs/status.md`（唯一权威）。
- 单次验证：`docs/notes/` 下的笔记，带命令、时间戳、参数、原始 JSON。
- 长上下文/投机的原始输出放 `/tmp` 可以，但结论与命令必须进仓库；`/tmp` 会被清。
- 指标 JSON 命名建议：`<date>-<model>-<scenario>-metrics.json`。

---

## 5. 当前游标

Qwen3.6 按以下顺序推进：

1. ✅ 长上下文 L1 8K → L2 16K → L3 32K → L4 128K（2026-11-12，L4 单流）；L5 262K 已于 2026-12-01 移出验收（仅历史探索）。
2. ✅ 投机质量门：S2（4K）Q1/Q2/Q3 过；S3 图 6 图/0 回退过；S4 32K 部分，128K 未测。
3. 组合：S3 已跑；S4 32K 已跑；S4 128K/262K 未测，控制模型不做。
4. 控制模型免测：P2/P3、K1/K2、O2（见 §1.9）；M5 新模型仍全验。
5. 下一步：M5 目标已定 `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`；先做离线静态 gap report，不下载、不占卡；任务书见 [`notes/m5-nemotron-task.md`](notes/m5-nemotron-task.md)。

---

## 6. 部署审批（共享环境）

环境上有其他同事在用，**部署不是本任务可以自动做的动作**。

- 任何 `vllm serve`、重启、端口绑定、占卡之前，先向使用者说明：命令、端口、预计时长、
  预计 HBM 占用、要验证的场景。
- 先 `npu-smi info` 确认卡空闲；卡被占用就等，不抢。
- 得到明确同意后再执行；未获同意不得部署/重启。
- 不 kill 不属于本任务的进程；已有服务是上一轮遗留时，也要先问再处置。
- 验证结束按约定关闭自己起的服务，释放端口与卡。
