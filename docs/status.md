# 状态

> 一页纸回答两个问题：**建成了什么（凭什么相信）**、**哪里还断着**。
> 目标形态见 [`architecture.md`](architecture.md)，验收口径见 [`acceptance.md`](acceptance.md)，
> 数字见 [`performance.md`](performance.md)。
>
> **2026-12-01 目标调整：允许并优先使用已验证的自研实现**：
> 默认决策策略从 `vendor_first` 改为 `tileinfer_first`：当某能力存在 `status="default"` 的
> TileInfer provider，且 `covers`/并行轴匹配时，即使厂商也支持该能力，也选我们的实现。
> `vendor_first` 保留为 A/B 基线臂和回退路径（`TILEINFER_POLICY=vendor_first`）。
> `plan_id` 同时改为只对 selection 内容寻址，不再包含 `reason`（人类可读文本/策略名）：
> 切换策略不会使已部署计划失效，旧 plan 仍可加载；locator 变化仍会产生新 id。
> 决策层同步修复两个选择缺陷：`GLOBAL_PROVIDERS` 改为按 name 存储，一个 capability 可有
> 多条 default（model scope → priority → name 决定顺序）；`covers` 的每个键都参与匹配
> （shape 事实缺失时 fail closed），不再有“声明了但不生效”的元数据键。
> 准入不变：性能替换必须先以 `candidate` 通过 C1–C4 和同窗口端到端配对 A/B（≥4 对，默认
> ≥1.03），才能升 `default`；`vendor.py` 条目永不删除。详见
> [`extending.md`](extending.md) §3.0。**当前尚无已准入的性能替换 provider，因此行为未变。**
>
> **2026-12-01 设备回归（选择/并行使能修复后）**：LFM3/Muse/Qwen 单卡与 Muse TP=2/TP=4、
> Qwen TP=2 已重跑 C1–C3；Muse TP=2 C2 1.14e-3（≤2e-3）、TP=4 C2 4.18e-3（>2e-3，不声明），
> 三个模型均捕获 6 图、0 回退。回归中发现并修复三个新问题：显式 plan 在 EngineCore/worker
> 被按 `single` 误拒（TP=2 时模型注册缺失）；Qwen C2 样本未声明 chat 端点；Muse TP=4 C2
> 容差未限定 TP 范围。C4 本轮未重跑，仍引用既有 2026-11 证据。详见
> [`notes/device-regression-20261201.md`](notes/device-regression-20261201.md)。
>
> 最后核对：**2026-11-19 17:30**，Muse TP=2 的 C4 与 128K×图收口（vendor-absent 在役）；
> 多卡交付增量（模型级并行门、跨 TP C2 口径、Qwen TP=4、HCCL rootinfo 预检）；
> 单卡/双卡 Ascend950PR，CANN 9.3.0。
>
> **2026-11-19 适配层统一重构**：provider 统一 registry、安装结果统一 `InstallResult`、
> plan 记录 mechanisms/hooks、install/doctor 共用 runtime gate、`support` 改为受校验的
> `SupportSpec`；目标用例与 LFM3/Muse/Nemotron 真权重 C1 已重跑。
>
> **2026-11-20 结构优化 P0–P3（CPU 验证，设备回归待排）**：
> 1) 决策唯一真源（`TILEINFER_PROVIDERS` 恢复为 `GLOBAL_PROVIDERS` 同一对象别名，
>    `resolve/vendor.py` 兼容重导出恢复）；`covers` 改为闭集、`ProviderSpec` 构造即校验；
>    删除 `TILEINFER_ALLOW_UNSERVABLE` 与交付 CLI 的 `--allow-candidates`。
> 2) 启动流程改为 `EngineArgs.create_model_config` 内决策 + 前置注册、`create_engine_config`
>    后复核；无默认 Qwen 回退；未纳管模型不注入，必需适配失败则拒绝启动；Ray 与独立
>    draft 明确拒绝。
> 3) 生产 wheel 与 `tileinfer-research` 分离：attention/kernels/serving/testing/metadata/
>    plan/utils/DSV4.1/fused_moe_oot 迁入 `research/src`，两 wheel 文件交集为空；A/B 开关
>    留在 `providers/flags.py`；删除空占位包 `aot/`、`weights/`。
> 4) MuseGlimmer 拆为轻 `config`/`__init__` + 重 `runtime`，注册路径不变；ATEM parser 迁到
>    `bridge/parsers/atem.py`（旧路径 re-export，locator 变化会生成新 plan id）。
>
>
> **2026-11-23 provider 按能力收敛、生产包与 research 解耦**：
> 1) `providers/` 只按能力组织实现：`capability/moe.py`、`capability/state/{mamba2,short_conv}.py`；
>    candidate 声明集中到 `candidates.py`（纯数据），其余声明与 registry 留在本层根。不建
>    `models/<family>/`：模型关联由 `covers`/`scope` 和 manifest 表达，registry 查询仍只按
>    capability + covers，没有模型族分支。
> 2) 删除旧扁平路径 shim（`providers/moe.py`、`providers/state/`、`providers/nemotron/`）；
>    legacy v2 的两个“已废弃位置”适配器改指新路径；拆分前的 plan 仍可读取，但须重新生成
>    后才能安装。
> 3) locator：`tileinfer.providers.capability.state.short_conv:ShortConvState`、
>    `tileinfer.providers.capability.moe`、`tileinfer.providers.capability.state.mamba2`。
>    LFM3 的 short_conv locator 未变；Nemotron 两个 candidate 的 plan id 变化。
> 4) 生产包彻底不碰 `research/`：删除 `tileinfer/__init__.py`、`models/__init__.py`、
>    `providers/__init__.py` 里的 `TILEINFER_RESEARCH_SRC` overlay；开发检出的 overlay 只在
>    仓库根 `conftest.py` 里挂载。根包仍保留显式访问才加载的旧 SDK 名兼容 alias。
>
> 验证：`tests/test_layer_deps.py`（含生产不得 import research、字符串 locator 两条新守卫）、
> `test_v3_contracts`、`test_autostart`、`test_p0/p1/p2`、`test_v3_impl_table`、
> `test_nemotron_offline`、`test_serving_flags`、`test_atem_reasoning` 等按文件单独通过；
> 两个 wheel 已构建并核对文件集合；在独立 venv 里共同安装、卸载 research 后主包仍可
> 导入（未安装 torch 的 venv 只能验证主包与文件归属，SDK 数值不在其中）。
>
> **2026-11-20 远端（192.168.235.16，8×Ascend950PR）结构验证**：把工作树同步到
> `/tmp/tileinfer-check`，在真实机器上跑了导入边界、AST 守卫和启动链路：
> - 生产树 + research overlay 的导入边界用例、`test_v3_contracts`、`test_autostart`、
>   `test_serving_flags` 全部通过（用 `-S` 隔离掉宿主机上另一份 editable 安装后）。
> - **真实启动**：`vllm.entrypoints.openai.api_server` 未设置 `TILEINFER_MANIFEST`/`TILEINFER_PLAN`，
>   bridge 自动匹配到 MuseGlimmer 与 LFM3 声明并写出完整 plan；同一模型在两个 venv
>   （transformers 4.57.6 / 5.17.0）下 plan id 一致（Muse `812db7484a8e571d`，
>   LFM3 `d0ded082891fbb99`），说明决策与版本环境无关的部分稳定。
> - LFM3-1.7B 在卡 1（`--gpu-memory-utilization 0.2 --enforce-eager`）**40 s 内 /health 通过**，
>   权重加载、KV 缓存分配、接入点安装均完成。
> - **未完成 C1–C4**，原因是宿主环境而非本次代码：首请求在 vllm-ascend 的
>   `_compute_slot_mapping_kernel[...]` 处报 `TypeError: 'function' object is not subscriptable`，
>   该环境的 Triton 3.9 只带 amd/nvidia backend（无 NPU backend），`@triton.jit` 退化为普通函数；
>   Muse 的 tokenizer 在 transformers 4.57.6 下报 `TokenizersBackend` 不存在，换 5.17.0 后
>   tokenizer 正常但同样卡在上述 Triton 路径；且当时 8 张卡均被其他作业占用 48–52 GB HBM，
>   30B 权重放不下（未干扰他人进程）。**这些数字不能当作 C1–C4 证据。**

---

## 0. 一句话

**v3 形态已经跑通：vllm-ascend 仍是平台/worker/KV/图捕获的主人，TileInfer 只做
"声明 → 决策 → 选实现 → 补缺口"。**
本轮验收范围按 [`acceptance.md`](acceptance.md) §2.0：**所有模型长上下文验收上限 128K**；
Qwen/Muse **不含多模态**；Qwen 262K/TP8、Muse Vision/MTP、LFM3 TP≥2、Nemotron 均不纳入本轮。
Qwen3.6 作为**控制模型**，核心路径 4K/8K/16K/32K/128K 的 C1–C4 已过；262K 已移出验收
（仅保留历史探索记录），不再作为 Qwen 的验收失败项。
P2/P3、K1/K2、O2 对控制模型免测，见 `verification-matrix.md` §1.9；M5 新模型仍全验。

2026-11-17 的路线 O 现状：

| 模型 | 状态 | 证据 |
|---|---|---|
| MuseGlimmer-30B | **在役（vendor-absent，绝对门）**：C1–C4 通过（单卡 + TP=2；C2 容差内，C4 TPOT 24 ms、8K TTFT 0.62 s、8 路 279 tok/s、冷启动 75 s）；128K×图/needle 通过；无独立厂商基线（N/A） | `notes/muse-glimmer-v3-validation-20261117.md` |
| LFM3-1.7B | C1/C2/C3/C4 均通过：C2 top-5 集合一致且 logprob 在 0.1 内；C4 conc1 TTFT 26.7–122.1 ms、TPOT 5.88–6.06 ms，conc16 404–1136 tok/s；short-conv provider | `notes/lfm3-adaptation.md` |
| Nemotron-3.5-30B-A3B | C1/C3 通过；candidate providers；`servable=false`；C2 教师强制 top-1/top-5 rank 通过；TP8 out-of-scope | `notes/m5-nemotron-validation-20261116.md` |

M5 的 C2 已改用教师强制 top-1/top-5 rank：4 个 prompt 的 top-1 id 全同或有 near-tie，参考 top-1 全在服务 top-5；绝对 logprob 差仅诊断（capital step31 0.574，code 首 token 0.198）；MTP 已在 TP=1 图模式做到 greedy 逐 token 等价，TP=8 已列为 out-of-scope（共享 HCCL rootinfo/ACL 环境阻塞，不作为本轮交付阻塞）。

v2 的四项旧账（图捕获没接、TPOT 2.53×、TTFT 11.8×、MTP 未做）仍然成立；它们描述的是
v2 自带平台层的形态，v3 不再走那条路。本页 §1 的 v3 数字与 §1.1 的 v2 资产不要混着比。

| 验收 | 结论 | 凭什么相信 |
|---|---|---|
| **C1 能跑** | ✅ | `:8322` 服务 70 s 就绪，`/health=200`；平台插件只有 `ascend`，TileInfer 只在 general_plugins |
| **C2 跑对** | ✅ | 与 `/tmp/baseline_fia.json` 去掉 `id/created/system_fingerprint` 后 JSON 全等；首 token `Here -0.0302655640989542` |
| **C3 能上图** | ✅ | `captured_graphs=8`（PIECEWISE 4 + FULL 4），`decode_calls=15（门禁轮）/ 2375（压测轮，旧口径）`, `graph_hits` 同步，`fallbacks=0`；`doctor` 绿 |
| **C4 跑得快** | ✅（4K/128K 单流） | 单流 TTFT 0.907–1.016×、TPOT 0.999–1.001×；4K（3939 tok）1.000×/0.999×；conc16 吞吐 1.003×、TTFT 0.997×；128K 0.9433×/0.9884×/1.0117× |
| **262K** | ⬜ 移出验收 | 2026-12-01 起仅保留为历史探索记录；长上下文验收上限为 128K（L4） |

证据页：[`notes/m0-baseline.md`](notes/m0-baseline.md)（v2 冻基线）、
[`notes/m1-v3-bridge.md`](notes/m1-v3-bridge.md)（v3 设计、接入点、A/B、复现命令）。

---

## 1. v3 M1 已建成（2026-11-12）

| 能力 | 状态 | 凭什么相信 |
|---|---|---|
| 声明层（`manifests/qwen3_6.py`） | ✅ | 40 层/30 GDN+10 full、16Q/2KV、256 experts top-8、8 项 required capability，纯数据可校验 |
| 契约层（`contracts/`） | ✅ | 8 个 `Protocol` + plan/manifest/gap schema；未知 key、重复选择、超预算都拒绝 |
| 决策层（`resolve/`） | ✅ | 纯函数；vendor 在→8/8 选 vendor、gap=0；vendor 不在→8 条 required gap、servable=False（这是"会不会服务不了"的判定，不是"要去补 8 个实现"的待办） |
| 接入层（`bridge/`） | ✅ | 6 个接入点：`plugin_entry`、`impl_table`、`model_table`、`attn_select`、`method_wrap`、`graph_hook`；`config_gate` 是 plugin entry 下的配置 seam。Muse/LFM3 已用 `model_table`，LFM3/Nemotron 已用 `impl_table` |
| 分层禁令 | ✅ | AST 守卫：只有 `tileinfer/bridge/` 可 import `vllm_ascend`；另有测试防止 carve-out 变空 |
| 观测 | ✅ | capture/fallback 计数落 JSON（`SIGUSR1`/500 步/atexit）；API server 的零计数不再覆盖 EngineCore；算子级审计（`TILEINFER_AUDIT`）2026-11-12 跑通：23 类/903 实例，热路径全 vendor，3 个非 vendor 行均有解释，见 `notes/m1-op-audit.md` |
| CLI / doctor | ✅ | `plan build/show/verify`、`tileinfer doctor`；doctor 在最终 metrics 上全 PASS |

### 1.1 v2 资产（已归档到 `legacy/v2/`，v3 只保留结论）

| 能力 | 状态 | 凭什么相信 |
|---|---|---|
| 平台层（平台插件、注意力枚举接管）**v2 形态，v3 不用** | ⛔ | 已归档到 `legacy/v2/`；v3 由 vllm-ascend 拥有平台槽 |
| worker 四个 hook（设备初始化 / 可用显存 / 配置初始化 / 编译预热） | ✅ 归档 | 有契约测试锁住形状；v3 不安装 |
| attention 后端四件套（后端 / 元数据 / 实现 / KV 写入） | ✅ 归档 | 设备上出过 token，与参考实现对得上；实现留在 `legacy/v2/`，v3 只在厂商缺口时重写 |
| 混合 KV cache（30 线性 + 10 full，单池两种页） | ✅ 归档 | 能力探测为真；v2 设备实测不报池一致性错误 |
| 线性注意力（GDN）算子族：卷积 / chunk / kkt / wu / solve_tril / delta_h / gating / recurrent / post_conv | ✅ | 单测 + 设备对数；离线比值见 `notes/perf-candidates.md` |
| MoE 算子族（排序路由 / bmm / 严格缓存） | ✅ | 三个候选已进默认，各有离线比值与 bench 脚本 |
| 分相计时（主机/设备双时钟） | ✅ | 报告可复现 |
| 一键剖析工具 | ✅ | 2026-11-10：57 s 就绪、首字 814.7 ms、单步 106.62 ms。2026-11-12 复跑首请求 4963.9 ms，疑似首请求 JIT；见 M0 §3 |
| 分层守卫（原"绝对不依赖 vllm-ascend"） | ✅ 已反转 | 改为"仅 bridge 可 import"；`test_no_vllm_ascend.py` 2 passed |

---

## 2. 没建成 / 已知缺陷

> 完整的模型验证矩阵（长上下文/图/投机/并发/冷启动）见
> [`verification-matrix.md`](verification-matrix.md)；本表只列当前断点。

| 项 | 现状 | 影响 |
|---|---|---|
| **补缺口已经不是空的** | Qwen3.6 的 8 项能力厂商全覆盖，gap=0 是"没有缺口"；LFM3 已有模型作用域 provider `tileinfer.short_conv`；Nemotron 有两个候选 provider（`tileinfer.mamba2_state`、`tileinfer.nemotron_moe`），默认仍不选，plan `servable=false` | LFM3 的 short-conv 由模型内部消费，C1/C3 已过；Nemotron 真权重 C1/C3 已过，C2 教师强制 top-1/top-5 rank 通过（dt floor 修复后），MTP greedy 图模式已闭合；TP8 out-of-scope。P0/P1 已把 provider 的 status/scope/install/graph_safe/evidence_level 声明化 |
| **M5 Nemotron 真权重** | 单卡 TP=1 可服务；短文本 token/text 与 HF 一致（单 prompt）；8K–261K 长度可完成；2026-11-16 首轮图捕获 2/6，2026-11-17 P0/P1 复测 8/8（8/8 命中、0 回退）；2/4 路并发和冷启动通过；TP=2/4 已通过；TP=8 为 out-of-scope；greedy MTP 图模式 512 token 512/512、4 路各 32 token、32K/130K prompt 各 8 token 全同，metrics 786/786/0、57/57/0、24/24/0；C2 教师强制 top-1/top-5 rank 通过（dt floor 修复 capital step31；绝对 logprob 差仅诊断） | 不能写成“已支持”；TP8 不作为本轮交付阻塞；详见 [`notes/m5-nemotron-validation-20261116.md`](notes/m5-nemotron-validation-20261116.md) 与 [`notes/m5-delivery-gates-20261117.md`](notes/m5-delivery-gates-20261117.md) |
| **图捕获** | v3 已接上（厂商捕获 + 我们计数）；Qwen 4K 8 张/32K 6 张；Muse 4K/32K 8 张；Nemotron C1 8 张 + MTP 6 张（PIECEWISE，FULL=0）；LFM3 doctor captured=8；`impl_table` / `model_table` 已分别用于 provider 和路线 O 模型注册，不再是空实现 | MTP+32K、128K 组合和长期并发仍未全验 |
| **MuseGlimmer-30B（厂商缺失架构，在役）** | C1 ✅；C2 ✅（fp32 CPU oracle：top-5 token 全同，top-1 差 3.7e-5，最大差 0.059，容差已写入 manifest；TP=2 容差 1.14e-3 ≤ 2e-3）；C3 ✅（32K 8 图；4K 99/99、TP=2 6 图/99/99、128K×图 6 图/14/14，均 0 回退；128K needle 125,325 → `7391`、150/150）；C4 ✅ 绝对门（单卡 TPOT 41 ms、8K TTFT 1.26 s、8 路 175 tok/s、冷启动 38 s；**TP=2 TPOT 24 ms、8K TTFT 0.62 s、8 路 279 tok/s、冷启动 75 s**）；128K 单流 30.3 s/48.4 ms；8/16/32 路 175/331/608 tok/s；128K×4 TP=2 74.2 s max TTFT | 无未闭合门；**独立厂商 A/B = N/A**（厂商无该架构，按绝对门）；TP=2 需宿主 HCCL workaround；证据见 [`notes/muse-glimmer-v3-validation-20261117.md`](notes/muse-glimmer-v3-validation-20261117.md)，复现见 [`quickstart-muse-950.md`](quickstart-muse-950.md) |
| **投机解码 / MTP** | S2/S3 按 B 质量等价过：套件 8/8、needle 8K/16K/32K 9/9、同请求两次 `same`、4K 93.9% / 1.35×；图 6 张、0 回退。严格逐位不成立（256 token 中 85.9% 相同、第 58 token 分叉），明确非逐位。S4 32K 部分：9/9、TTFT 1.037×、6 图/0 回退，acceptance 81–88%、128K 未测。**M5 Nemotron 本轮**：图模式 greedy 512 token 512/512、4 路各 32 token、32K/130K prompt 各 8 token 全同；metrics 786/786/0、57/57/0、24/24/0。证据见 [`notes/m1-spec-quality.md`](notes/m1-spec-quality.md) | Qwen S2/S3 过；S4 仅 32K 部分；M5 greedy 逐 token 等价已闭合；TP=8 MTP 未测；不能外推成所有采样参数/所有 TP 都逐位 |
| **TPOT / 首字** | v3 M1：单流 0.907–1.016× / 0.999–1.001×；4K 1.000× / 0.999×；长上下文 8K/16K/32K：TTFT 1.008–1.011×、TPOT 0.999–1.002× | 门已过（本机、本参数） |
| **长上下文** | **L1–L4 已过**（8K/16K/32K/128K；128K 单流，3/3 needle 逐 token 同，峰值 HBM 107,374 MB）。**2026-12-01 起长上下文验收上限统一为 128K**；262K 仅保留为历史探索，不参与验收。当前 33K/4 用于投机/并发，128K 需 `max-num-seqs=1`。证据见 [`notes/m1-long-context.md`](notes/m1-long-context.md) | 验收上限 128K；262K 不声明支持 |
| **量化** | 只做 bf16 | 未验证组合一律不声明支持 |
| **TP / EP / 多卡** | **Phase 0 + 模型级并行门（2026-11-18）**：环境探测 tp/ep/dp/pp、plan 记录并行、provider 与 **route-O 模型**都按 `parallel` fail-closed（`ModelManifest.parallel` 只对自带模型实现生效，厂商模型不受阻）、`doctor` 有 parallel 与 HCCL rootinfo 门。已验：Qwen3.6 **TP=2/4** 的 C1/C3（6 图、命中 15/15 与 99/99、0 回退），跨 TP C2 **不声明**（无 `tolerance_tp`，第 7 token 分叉）；**TP=8 首个请求挂起（未验证）**；**MuseGlimmer TP=2** 的 C1–C4（C2 1.14e-3 ≤ 2e-3；C3 6 图/99/99/0 回退；C4 TPOT 24 ms、8K TTFT 0.62 s、8 路 279 tok/s、冷启动 75 s）以及 128K×图（6 图/14/14/0 回退）与 needle（125,325 → `7391`）。仍未做：LFM3/Nemotron 的 provider TP、EP、Qwen TP 性能。**环境注意**：本机需临时移走空的 `/etc/hccl_rootinfo.json` 才能建 HCCL 组（已恢复，属宿主问题；doctor 会提前报出）。证据见 [`notes/muse-glimmer-v3-validation-20261117.md`](notes/muse-glimmer-v3-validation-20261117.md)、[`notes/qwen36-tp4-tp8-20261118.md`](notes/qwen36-tp4-tp8-20261118.md) |
| **冷缓存 / 首次启动** | 控制模型免测（[matrix §1.9](verification-matrix.md)）；M5 部署时再量 | M2 预编译门要单独回答 |
| **长上下文上限** | 128K 已过：TTFT 0.9433×、TPOT 0.9884×、吞吐 1.0117×、峰值 107,374 MB。**2026-12-01 起所有模型验收上限统一为 128K**；262K 仅保留为历史探索记录，不参与验收。 | 128K 为声明/验收上限；262K 不作支持声明 |

---

## 3. 定位演进与已作废结论

### 3.1 三次定位

| | 依赖 vllm-ascend | 结果 | 现在怎么处理 |
|---|---|---|---|
| **v1 寄生** | 是 | 短上下文与基线打平（0.91–1.09），补丁点散落十几处 | 代码冻结在 `legacy/`，作为 v3 接入点的素材 |
| **v2 原生** | 否 | 能跑能对，但 TPOT 2.53×、TTFT 11.8×，图捕获未接 | 形态作废；内核、契约、计时、剖析工具保留 |
| **v3 兼容层** | 是 | 控制模型 4K/128K 单流 C1–C4 过；262K 已移出验收；6 个钩子/已定义 6 类机制（上限 8） | 目标形态，见 [`architecture.md`](architecture.md)、[`notes/m1-v3-bridge.md`](notes/m1-v3-bridge.md) |

### 3.2 已作废的结论（保留在案，防止重犯）

| 结论 | 状态 | 依据 |
|---|---|---|
| "图捕获在 950 上不可达" | **已作废** | v1 在服务里跑过图模式（捕获次数 > 0、回退 0） |
| "只要重写平台层就能拿回性能" | **已作废** | v2 的代价就是这条假设的反证：TPOT 2.53× |
| "AI 侧能跑起来就算支持" | **已作废** | 四条独立结论（见 acceptance.md），能跑只是第一条 |

**留这条的目的**：这三个念头每一个都曾经看起来很有道理，并且各自花掉过以周计的时间。

---

## 4. 证据分级（引用数字前先看这个）

| 级别 | 含义 |
|---|---|
| **[已核实]** | 有落盘日志、命令可复现，且知道当时的口径 |
| **[待复核]** | 只在某一个窗口测过。跨窗口漂移可达 2×，不能当结论 |
| **[已作废]** | 曾写进文档但被后续实验推翻。**保留在案，防止重犯** |

---

## 5. 上机第一件事

```bash
cd /path/to/TileInfer
source scripts/env-ascend102.sh
npu-smi info | head -20            # 先确认卡是空的（本项目不抢别人的卡）
python3 scripts/ti_trace.py config
python3 scripts/ti_trace.py run --preset smoke
```

剖析工具自己会查显存门（占用 > 20 GB 就拒绝）并加设备锁，不会和别的进程抢卡。
报告落在 `trace_out/<时间戳>-smoke/`，先看 `summary.md` 顶部的异常汇总，再看 `stages.csv`。

---

## 6. 环境

| 项 | 值 |
|---|---|
| 机器 | `tileinfer-102`（10.119.5.102），`/home/userlist/zxs/TileInfer` |
| 卡 | 1 × Ascend950PR，131072 MB HBM |
| CANN | 9.3.0，在 `.work/cann930/install/cann` |
| 版本策略 | 冻结 vLLM 0.23.0 / vllm-ascend 0.23.0-**950**；M5 前做 V0 gate，见 [`notes/version-strategy.md`](notes/version-strategy.md) |
| Python（本题后端） | `.venv_lfm3`（本机 2026-11-17 验证）：transformers 5.17.0、torch 2.10.0+cpu、torch_npu 2.10.0.post4、vLLM 0.23.0、tilelang 0.1.15 |
| Python（CPU 契约） | zxs 的 4.57.6 环境；通用 CPU 用例可用，但注意 editable 指向 zxs 仓库 |
| Triton / Ascend | 真权重 C1 需 `PYTHONPATH=/home/zxs/triton-ascend-3.2.2:$PYTHONPATH`，否则 block table 会走错误 Triton 实现 |
| TileLang 缓存 | `$HOME/tl_cache_213`（**不要放进仓库**） |
| 统一入口 | `source scripts/env-ascend102.sh` |

`scripts/env-ascend102.sh` 是唯一的环境定义。它曾经只活在未跟踪的临时目录里，
删掉那个目录就等于删掉项目唯一的工具链定义——这是已经修掉的坑。

---

## 7. 测试现状（2026-11-10 实测，尚未修）

**CPU 套件在 102 上不是绿的**：`pytest tests -m 'not npu and not tilelang'` 有 80 项失败。
三条已核实的事实，避免误判：

1. **每个文件单独跑是绿的。** 例：同一个文件单独跑 30/30 passed，在整套里会失败。
   **是跨文件顺序污染，不是算子坏了。**
2. **与仓库清理无关。** 清理前 89 项失败，清理后 80 项，0 项新增、9 项被修好。
3. **诱因是"装了真 vLLM"这个事实本身。** 契约测试用假的 vLLM 钉住 API 形状，
   该 fake 只在没有真 vLLM 时注入自己，于是同一份代码在不同机器、不同文件顺序下含义不同。
   把 vLLM 藏起来再跑反而更差（100 项失败），所以"换个环境跑"不是解。

**结论**：这是独立的一轮排查任务。在它被修掉之前：判断某次改动有没有破坏东西，
用逐文件跑，不要用整套的红绿。设备侧测试是另一套入口。

2026-11-19 适配层统一重构后，目标用例全部通过：`test_p0_adaptation`、`test_p1_adaptation`、
`test_p2_architecture`、v3 contracts、LFM3、Nemotron、impl_table、plan、parallel、layer_deps、
manifest/checkpoint verifier 等。真权重 C1 重跑 LFM3/Muse/Nemotron，均正常出 token；
Muse/Nemotron C3 为 8 图/8 命中/0 回退；Qwen/LFM3 doctor 均 PASS。

---

## 8. 仓库纪律

- 没有证据的算子不许进主干：有基线给同一窗口的成对比值，无基线给绝对数 + 与参考实现的
  一致性（口径见 [`acceptance.md`](acceptance.md) §2.1），并且都要有 bench 脚本。
- **性能替换必须有端到端证据**：厂商已能正确部署的能力可以替换，但必须先过 C1–C4 和同窗口
  配对 A/B；没有证据就回退厂商，`vendor_first` 必须始终可用（[`extending.md`](extending.md) §3.0）。
- 环境产物、编译缓存、profiling dump 一律不进仓库。
- `reference/vllm-0.23/` 下的文件不许改——它们是行号锚点。
- `legacy/` 只减不增。
- 环境定义必须随仓库走，不许只活在临时目录里。
- **文档里提到的目录必须真实存在**；不存在就写"计划"，不要写进目录表。
