# 文档归档索引（docs archive index）

> **2026-12-11 文档收缩**：`docs/` 从 **171 篇 tracked** 收缩到 **18 篇 tracked + 2 篇新建**（本表与
> [`decision-log.md`](decision-log.md)）。用户原话："不止这一轮，包括之前的冗余文档，都一起删除了，
> 这么多文档没人看的"。旧审计的"每篇都被引用"是**自指的证据网**（文档引用文档），所以那个结论不再
> 作为保留理由。
>
> **本文是每一篇被 `git rm` 的文档的墓碑**。被删的是 *tracked* 文件，所以它们**没有丢**：
>
> ```bash
> git show <sha>:<path>            # 取回该文档最后一次入库的全文（sha 见下表第 3 列）
> git log --oneline -- <path>      # 看它的完整历史
> ```
>
> **有 5 篇在被删时带着未提交的工作树改动**（另一个 agent 的在途编辑）。它们的**工作树内容**已写成
> git blob 存进对象库，blob sha 记在对应行的最后一列：`git cat-file blob <blob>` 逐字取回，不需要 commit。
>
> **遇到指向本表路径的引用怎么办**：`docs/notes/foo.md` 与 `docs/notes/foo.md:123` 都已失效，
> 内容用上面的 `git show` 取回；如果引用要的是**判决 / 数字 / 证伪条件**，直接看
> [`decision-log.md`](decision-log.md) 的对应章节（下表最后一列写明去向）。
> 保留文档里**能改的**指针已改成 `docs/archive-index.md`（原 `foo.md:123`）或 `docs/decision-log.md#go|#no-go|#retracted`；
> **不能改的**（`.py` 注释；不得改写的 `development-rules.md` / `optimization-registry.md`）所指向的
> 文档**一律保留**，因此那里的 `file:line` 引用仍然有效。登记表末尾补了一节 §A，说明它的正文里
> 出现退役路径时怎么解析（只补规则，未改任何数字）。
>
> 保留的 18 篇 tracked 文档：`development-rules.md`、`optimization-registry.md`、`perf_design_contract.md`、
> `extending.md`、`acceptance.md`、`design/qwen4_meta_fuse.md`、`design/textgated_residual.md`、
> `design/comm_restructure.md`、`design/moe_overhead.md`、`design/moe_compact.md`、
> `design/moe_compact_ub_gather.md`、`notes/op-coverage-qwen36.md`、`notes/moe-dense-probe.md`、
> `notes/hc-dot-occupancy.md`、`notes/e2e-vendor-vs-ours-20261210.md`、`optimization-lessons-deepseek.md`、
> `notes/m5-nemotron-config.json`、`notes/m5-nemotron-mtp.json`。
> 另有 3 篇**未跟踪但受保护**的文件不属于本轮处置范围：`measurement-protocol.md`、
> `notes/claims-ledger-20261211.md`、`notes/claim_check_20261211.md`。
>
> **残留的路径级提及（已清点，均可按本表解析）**：`file:line` 形式的引用**全树为 0**（本表与
> [`decision-log.md`](decision-log.md) 里的 `sha path` 是墓碑记录，不是引用）。仍以纯路径提到退役文档的
> 还有 **111 处 / 44 个文件**，全部落在不能改或不该改的地方：**53 处**在 `.py`/`.sh`（本轮禁止改代码：
> manifest 的 `source=`、台账工具的 `--out` 默认值、测试的路径字面量）、**38 处**在四篇受保护文档
> （`optimization-registry.md` 35 处，已在文末补 §A 解析规则；`development-rules.md`、`measurement-protocol.md`、
> `claims-ledger-20261211.md` 各 1 处）、**20 处**在其他 agent 在途的未跟踪文档与 `reference/` 里。
>
> 退役合计 **153 个 tracked 文件**（123 篇 `.md` +
> 28 个 `.json` + 2 个 `.png`）。
> 按主题：历史 sprint 与 v2 旧版 **26** · 探测残留 **76** · 决定记录 **10** ·
> 已被取代 **24** · 已并入登记表/决策日志的一次性笔记 **17**。

## 索引

| 路径 | 一句话用途 | 最后改动 sha | 退役原因 |
|---|---|---|---|
| `docs/accuracy.md` | 算子级精度：怎么判、什么不算通过 | `7b04de4` | merged into `docs/acceptance.md` C2 + `docs/development-rules.md` §12.3 |
| `docs/architecture.md` | 架构 | `a0e8363` | superseded by `docs/development-rules.md` §1 (layering) + `docs/extending.md` |
| `docs/assets/arch-layers.png` | 架构图：七层依赖归属与外部世界（原 `architecture.md` 图 1） | `88d9e5a` | probe leftover (figure of the retired `architecture.md`) |
| `docs/assets/arch-lifecycle.png` | 架构图：离线构建/启动/稳态三时点（原 `architecture.md` 图 2） | `88d9e5a` | probe leftover (figure of the retired `architecture.md`) |
| `docs/design/hc_fuse3.md` | hc_fuse3 — 自有 HC 三个 kernel 的合并与提利用率：判死 | `10d4d3a` | decision record now in decision-log (NO-GO, four named reasons) |
| `docs/design/hc_mix_tilelang.md` | hc_mix: two Triton kernels -> one TileLang kernel (grid barrier) | `99beea9` | superseded by the TileLang port line; verdict in decision-log |
| `docs/design/mc2_shared_overlap.md` | MC2 融合 & shared-expert 多流重叠：开关怎么开、精度档位、证伪臂与回退 | `99beea9` | decision record now in decision-log (A no-go, B conditional-go) |
| `docs/design/microbatch_pipeline.md` | 微批流水（micro-batch pipeline）：把一次 decode step 的 batch 切成 M 片，让 A 的集合通信压 B 的计算 | `7b04de4` | decision record now in decision-log (§4.6 measured, not inferred) |
| `docs/design/moe_compact_dispatch_proposal.md` | 提案：把 MoE 的 pad 折进 dispatch（30 行，未实现，待用户点头） | `99beea9` | decision record now in decision-log (no-go inside the hook)；**工作树未提交版本 blob `425e8855e276bf5e249f6be841391fac2614887a`**（`git cat-file blob 425e8855e276bf5e249f6be841391fac2614887a`） |
| `docs/design/mtp_p7_decision_20261211.md` | MTP 默认开启吗？—— P7 预注册协议（2026-12-11） | `96c22f9` | decision record now in decision-log (pre-registration, 未测; criteria pinned) |
| `docs/design/mtp_weight_amortization.md` | MTP 权重摊薄：2.03 GB/步 能不能摊到 k 个 token 上 | `10d4d3a` | decision record now in decision-log (MTP stays opt-in) |
| `docs/design/overlap_and_metadata.md` | 两条独立方向：D-A 通信/计算流重叠、D-B 步前 metadata 整数链一次性融合 | `7b04de4` | decision record now in decision-log (D-A and D-B both dead) |
| `docs/design/prefill_textgated_20261211.md` | prefill 侧的 TextGatedResidual：能不能打赢，以及先证伪什么（20261211） | `10d4d3a` | decision record now in decision-log (served shape −1.3 %) |
| `docs/development-plan.md` | TileInfer 开发方案 | `e15d2bd` | superseded by `final-optimization-plan.md`, itself retired |
| `docs/final-optimization-plan.md` | TileInfer 最终结构优化方案 | `dfebf33` | historical plan (P0–P4 shipped 2026-11-23); the result is the tree |
| `docs/hardware-checklist.md` | TileInfer 昇腾 950 硬件点亮清单（bring-up checklist） | `02640d1` | superseded (v2-era bring-up commands; v3 uses `tileinfer doctor`) |
| `docs/integration.md` | 与上游的接入关系 | `7b04de4` | merged into `docs/development-rules.md` §1 + `docs/extending.md` |
| `docs/known-issues.md` | Known issues and post-mortems | `7092db0` | decision record now in decision-log (post-mortems KI-1…KI-7) |
| `docs/lfm3-1.7b-adaptation-report.md` | LFM3-1.7B 在 TileInfer 上的适配报告 | `78170d7` | merged into decision-log (LFM3 adaptation; manifest `source=` resolves through this row) |
| `docs/long-term-task.md` | 长期任务：TileInfer v3 落地，并在 Qwen3.6 上端到端跑通 | `6a95ffb` | historical task brief (v3 migration, done) |
| `docs/migration-m0.md` | M0 迁移清单：把 v2 代码搬进 v3 分层 | `dfebf33` | historical plan (v2→v3 migration, done) |
| `docs/notes/2026-foreign-open-models.md` | 2026 年国外 5–40B 开放权重模型：vllm-ascend 支持性调研 | `b125af1` | probe leftover (static survey, never on card) |
| `docs/notes/ab-report-m0-m2.md` | 同环境 A/B 记录（M0–M2 阶段汇总） | `7092db0` | historical sprint doc (M0–M2) |
| `docs/notes/accuracy-campaign-20261210.md` | 精度战役 2026-12-10：默认组合 vs 纯厂商，端到端四臂对比 | `10d4d3a` | probe leftover (numbers → decision-log) |
| `docs/notes/archive/integration-vllm-native-v2.md` | vLLM 官方扩展点耦合图 | `88d9e5a` | superseded revision (v2-era, banner-marked) |
| `docs/notes/archive/multicard-phase0.md` | 多卡 Phase 0：并行成为声明与门禁（2026-11-17） | `b125af1` | superseded revision (v2-era, banner-marked) |
| `docs/notes/archive/multicard-tp2-verification-20261117.md` | 多卡场景 A 验证：Qwen3.6 TP=2（2026-11-17） | `b125af1` | superseded revision (v2-era, banner-marked) |
| `docs/notes/archive/muse-glimmer-static.md` | MuseGlimmer-30B on TileInfer/Ascend 950PR — status (2026-11-16, V3-only) | `b125af1` | superseded revision (v2-era, banner-marked) |
| `docs/notes/archive/plan-vllm-native-backend-v2.md` | TileInfer 作为 vLLM 原生昇腾后端：Qwen3.6 单卡方案 | `f211bf3` | superseded revision (v2-era, banner-marked) |
| `docs/notes/bottleneck-20261210.md` | 瓶颈定位：源码位置 + 数据流 + 可回收份额（20261210 18:33 安静轮，纯离线） | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/c16-repeat-20261211.md` | c=16 有结论了：13 % 的离散主要来自"每起服只测一个窗口"（2026-12-11） | `10d4d3a` | probe leftover (numbers → decision-log) |
| `docs/notes/c2-acceptance-standard.md` | C2 acceptance standard: teacher-forced top-1/top-5 rank | `ba778c2` | merged into `docs/acceptance.md` C2 |
| `docs/notes/causal-conv1d-fallback.md` | causal_conv1d_update_npu 缺失：warning 是真的，但它不在 Qwen4 的热路径上，也没有挡掉 decode FULL 图 | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/collective-accounting.md` | 集合通信的 2891.6 ms 到底由什么组成（trace 1210_140311，两卡离线复算） | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/comm_v2_probe.md` | V2 探针：手写两卡交换 + 融合归约能否把 per-collective 固定开销压到 ≤6.2 µs | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/concurrency-sweep-20261210.md` | 并发扫描 c=8→64：平台到 c=16 为止，c=24 是 5% 拐点，吞吐在 c=64 见 4.53× | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/decode-idle-attribution-20261211.md` | decode 稳态 22% 空转的宿主侧归因（1211 trace） | `10d4d3a` | probe leftover (numbers → decision-log) |
| `docs/notes/dev-env-windows.md` | Dev environment notes (Windows workstation) | `c8ce5c2` | historical env note (Windows workstation) |
| `docs/notes/device-regression-20261201.md` | 2026-12-01 单卡/TP 设备回归（C1–C3） | `dfebf33` | historical sprint doc (M0–M2) |
| `docs/notes/dsv41-facts.md` | DeepSeek-V4.1-Flash 架构事实核准（S0） | `f211bf3` | superseded model-facts note (DSV4.1) |
| `docs/notes/dsv41-final-report.md` | DeepSeek-V4.1-Flash on Ascend950PR — 性能/验收终态报告 | `f211bf3` | superseded model-facts note (DSV4.1) |
| `docs/notes/dsv41-native-mmap.md` | 原生 vllm-ascend V4.1-Flash：可回收 mmap 权重 + 逐专家 NZ 方案 | `f211bf3` | superseded model-facts note (DSV4.1) |
| `docs/notes/e2e-recheck-ad76d2e6-20261211.md` | c=1 / c=8 在主指纹 ad76d2e6 上的重测（2026-12-11） | `10d4d3a` | probe leftover (numbers → decision-log)；**工作树未提交版本 blob `80ada5fadca21b7f845ceca10df3f023885bc856`**（`git cat-file blob 80ada5fadca21b7f845ceca10df3f023885bc856`） |
| `docs/notes/enginecore-hotspot.md` | EngineCore 主线程的 1 核花在哪：88–90% 是"等 worker 回复"的自旋，不是工作量 | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/fla-chunk-contract.md` | FLA chunk 链路移植契约（vLLM 0.23 GDN 的四个待移植算子） | `f211bf3` | superseded (v2-era FLA port contract) |
| `docs/notes/handover-2026-10-28.md` | 原生 vLLM 后端交接状态（status-native-backend） | `f211bf3` | superseded handover (v2) |
| `docs/notes/handover-20261211.md` | 交付单页：这轮到底拿到了什么、怎么开、怎么退（2026-12-11） | `10d4d3a` | superseded by `docs/decision-log.md` + README；**工作树未提交版本 blob `26767186f2d0bad5f9c9ebb60f7f1e7b4447abb0`**（`git cat-file blob 26767186f2d0bad5f9c9ebb60f7f1e7b4447abb0`） |
| `docs/notes/hc_mix_bitwise_fix_20261210.md` | hc_mix 与厂商算子不等价：接缝默认关闭，差异源定位中（2026-12-10） | `10d4d3a` | probe leftover (numbers → decision-log) |
| `docs/notes/hc_mix_precision_standard_20261210.md` | hc_mix 精度验收：按 §12.3 通用口径（60 条 prompt，2026-12-10） | `10d4d3a` | probe leftover (numbers → decision-log) |
| `docs/notes/host-attr-probe.md` | 主机侧归因探针（TILEINFER_HOST_ATTR）：主机时间到底花在哪个函数上 | `7b04de4` | probe leftover (numbers → decision-log) |
| `docs/notes/host-spin-dead-end-20261211.md` | Host 侧自旋这条线判死 —— 20261211 | `10d4d3a` | probe leftover (numbers → decision-log) |
| `docs/notes/host-stall-investigation.md` | 一步边界上 5–63 ms 主机停摆的源码级候选清单 | `7b04de4` | probe leftover (numbers → decision-log) |
| `docs/notes/idle-split-20261210.md` | 19.75% 的空转在 prefill 还是 decode，以及图模式能不能消掉它 | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/idle-truth-20261210.md` | 空转真值：不被 profiler 污染的那部分有多大（以及设备侧剩下的四个小核） | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/kernel-design-and-env.md` | 内核层设计与环境事实 | `88d9e5a` | merged into `docs/optimization-registry.md` §2.4 |
| `docs/notes/kernel-table-20261210.md` | Kernel 级性能表（20261210 trace，rank0，离线 CSV） | `99beea9` | superseded measurement table |
| `docs/notes/kernel-table-20261210-mon1821.md` | Kernel 级性能表 —— 20261210 18:21 轮（被扰存档：Qwen4-35B-A3B / Ascend 950PR / TP=2 / c=16 / 轻探针） | `99beea9` | superseded measurement table |
| `docs/notes/kernel-table-20261210-mon1833.md` | Kernel 级性能表 —— 20261210 18:33 轮（安静窗口主口径：Qwen4-35B-A3B / Ascend 950PR / TP=2 / c=16 / 轻探针） | `99beea9` | superseded measurement table |
| `docs/notes/kernel-table-20261211.md` | Kernel 级性能表 —— 20261211 采集（Qwen4-35B-A3B / Ascend 950PR / TP=2 / c=16 / 默认发货配置） | `10d4d3a` | superseded measurement table |
| `docs/notes/lfm3-adaptation.md` | LFM3-1.7B adaptation evidence (route O) | `78170d7` | merged into decision-log (LFM3 C1/C3/C4 evidence; manifest `source=` resolves through this row) |
| `docs/notes/long-context-runbook.md` | 长上下文验证 runbook（待批准窗口） | `8fcd889` | historical runbook (128K acceptance cap now in decision-log) |
| `docs/notes/m0-baseline.md` | M0 基线冻结（v2，2026-11-12） | `1089388` | historical sprint doc (M0–M2) |
| `docs/notes/m1-delete-list.md` | M1 收尾：v2 已归档到 legacy/v2/ | `f211bf3` | historical sprint doc (M0–M2) |
| `docs/notes/m1-long-context.md` | Qwen3.6 长上下文 L1–L5 + G2（2026-11-12） | `dfebf33` | historical sprint doc (M0–M2) |
| `docs/notes/m1-mtp-smoke.md` | Qwen3.6 投机解码冒烟：ngram / MTP k=1（2026-11-12） | `4594aef` | historical sprint doc (M0–M2) |
| `docs/notes/m1-op-audit.md` | M1 算子级回退审计：厂商实现到底有没有被选中 | `d9589e0` | historical sprint doc (M0–M2) |
| `docs/notes/m1-spec-quality.md` | Qwen3.6 投机质量门 S-Q 证据（2026-11-12） | `e8b4a48` | historical sprint doc (M0–M2) |
| `docs/notes/m1-v3-bridge.md` | M1：v3 适配层跑通 Qwen3.6-35B-A3B（2026-11-12） | `a9d7848` | historical sprint doc (M0–M2) |
| `docs/notes/m5-delivery-gates-20261117.md` | M5 Nemotron 交付门禁复核（2026-11-17） | `38234f3` | probe leftover (numbers → decision-log) |
| `docs/notes/m5-nemotron-blocker.md` | Nemotron 30B 真权重验证的当前阻塞 | `b125af1` | superseded sprint note (M5) |
| `docs/notes/m5-nemotron-c3-attempt.json` | m5-nemotron-c3-attempt.json | `5bc483b` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-config-load.json` | m5-nemotron-config-load.json | `940ae3a` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-config.md` | Nemotron 目标 config 快照来源 | `28f79ce` | superseded sprint note (M5) |
| `docs/notes/m5-nemotron-declaration.md` | Nemotron 模型声明草案（O2，离线） | `ba95476` | merged into decision-log (facts derive from kept `m5-nemotron-config.json`) |
| `docs/notes/m5-nemotron-gap.json` | m5-nemotron-gap.json | `ba95476` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-hf-reference.json` | m5-nemotron-hf-reference.json | `92fcf41` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-mamba2-ops.json` | m5-nemotron-mamba2-ops.json | `5bc483b` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-op-audit.json` | m5-nemotron-op-audit.json | `5bc483b` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-op-inventory.md` | Nemotron 热路径算子清单（静态，O1/O4 补充） | `2d99d13` | superseded sprint note (M5) |
| `docs/notes/m5-nemotron-provider.md` | Nemotron provider 契约草案（O4，离线） | `332e65c` | superseded sprint note (M5) |
| `docs/notes/m5-nemotron-real-weights.json` | m5-nemotron-real-weights.json | `e0127bc` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-runbook.md` | Nemotron 实机运行手册（O6，默认不执行） | `38234f3` | superseded sprint note (M5) |
| `docs/notes/m5-nemotron-shapes.json` | m5-nemotron-shapes.json | `1d7257e` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-shard-headers.json` | m5-nemotron-shard-headers.json | `0740f64` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-static-audit.json` | m5-nemotron-static-audit.json | `56e7866` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-static-gap.md` | Nemotron 3.5 Lightning 30B-A3B：静态缺口先验（离线，不上卡） | `5bc483b` | superseded sprint note (M5) |
| `docs/notes/m5-nemotron-target-concurrency.json` | m5-nemotron-target-concurrency.json | `e1c9be5` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-target-dummy.json` | m5-nemotron-target-dummy.json | `5bc483b` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-target-graph.json` | m5-nemotron-target-graph.json | `05401ab` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-target-long.json` | m5-nemotron-target-long.json | `e1c9be5` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-target-mtp.json` | m5-nemotron-target-mtp.json | `8aeda9b` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-task.md` | M5 交付模型任务书：Nemotron 3.5 Lightning 30B-A3B | `e0127bc` | superseded sprint note (M5) |
| `docs/notes/m5-nemotron-tiny-mamba2.json` | m5-nemotron-tiny-mamba2.json | `940ae3a` | probe leftover (config/shape snapshot) |
| `docs/notes/m5-nemotron-v3-migration.md` | Nemotron v2 → v3 migration (2026-11-16) | `1365b61` | superseded sprint note (M5) |
| `docs/notes/m5-nemotron-validation-20261116.md` | Nemotron 3.5 Lightning 昇腾实机验证（2026-11-16） | `38234f3` | superseded sprint note (M5) |
| `docs/notes/m5-nemotron-weight-map.json` | m5-nemotron-weight-map.json | `d91fd6d` | probe leftover (config/shape snapshot) |
| `docs/notes/model-bringup-layers.md` | 模型 bring-up：vLLM 不支持时，到底要补什么 | `c6e7644` | merged into decision-log (M5 selection rule) |
| `docs/notes/moe_e0_probe.md` | E0：MoE 分组矩阵乘的时间是否 ∝ 组数（npu_grouped_matmul 真机微基准） | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/moe-expert-hit.md` | MoE E_hit 采集：一个测量模式，以及它换来的 headroom | `7b04de4` | probe leftover (numbers → decision-log) |
| `docs/notes/mtp_acceptance_exactness_20261210.md` | MTP 的接受/拒绝路径是不是"精确验证"（2026-12-10，只读源码判定） | `10d4d3a` | probe leftover (numbers → decision-log) |
| `docs/notes/mtp-quality.md` | Qwen4-35B-A3B MTP 质量影响（实测） | `7b04de4` | probe leftover (numbers → decision-log) |
| `docs/notes/mtp-trial.md` | Qwen4-35B-A3B MTP 投机解码真机试验 | `7b04de4` | probe leftover (numbers → decision-log) |
| `docs/notes/muse-glimmer-v3-validation-20261117.md` | MuseGlimmer-30B on V3 — device validation (2026-11-17) | `b125af1` | merged into decision-log (manifest `source=` still names this path) |
| `docs/notes/nemotron-4k-gate-20261204.md` | Nemotron 4K×8 TTFT 门：定量结论与傍晚七项决策（2026-12-04 晚间） | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-accept-matrix-20261202.json` | nemotron-accept-matrix-20261202.json | `02640d1` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-c2-check-20261202.json` | nemotron-c2-check-20261202.json | `02640d1` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-c4-20261201.md` | Nemotron 3.5 C4 bring-up data (2026-12-01) | `02640d1` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-c4-20261203.json` | nemotron-c4-20261203.json | `02640d1` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-chunk-scan-metrics-20261202.md` | Nemotron chunk_scan + MoE 最新指标（2026-12-02） | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-chunk-scan-opt-20261202.json` | nemotron-chunk-scan-opt-20261202.json | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-chunk-scan-opt-20261202.md` | Nemotron Mamba2 chunk_scan 优化（2026-12-02） | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-chunk-scan-round2-20261202.md` | Nemotron chunk_scan 第二轮：per-kernel 分析与优化（2026-12-02） | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-inference-metrics-20261202.md` | 推理通用指标与 scan 优化（2026-12-02） | `02640d1` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-long-context-profile-20261202.json` | nemotron-long-context-profile-20261202.json | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-moe-opt-20261202.md` | Nemotron MoE 优化（2026-12-02） | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-moe-roofline-20261202.md` | Nemotron MoE 计算量 / 带宽 / Roofline（2026-12-02） | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-needle-depths-20261202.json` | nemotron-needle-depths-20261202.json | `02640d1` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-needle-depths-before-fix-20261202.json` | nemotron-needle-depths-before-fix-20261202.json | `02640d1` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-needle-hf-20261202.json` | nemotron-needle-hf-20261202.json | `02640d1` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-observability-contract-20261202.md` | 通用性能指标契约（2026-12-02） | `02640d1` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-op-profile-20261202.json` | nemotron-op-profile-20261202.json | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-phase-tables-20261204.md` | Nemotron C4 分阶段时间/带宽/算力（2026-12-04 重测，最新代码） | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-profile-20261201.md` | Nemotron 3.5：观测、归因与优化方案 | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-quant-and-census-20261204.md` | Nemotron 量化否决与全量内核普查（2026-12-04） | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-roofline-20261202.json` | nemotron-roofline-20261202.json | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-scan-batch-20261203.json` | nemotron-scan-batch-20261203.json | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/nemotron-scan-tilelang-20261202.md` | Mamba2 chunk-scan：分组 GEMM + 4D 广播（2026-12-03） | `5d0d684` | probe leftover (Nemotron M5 measurement) |
| `docs/notes/perf-candidates.md` | 性能候选登记表（candidate registry） | `dfebf33` | superseded by `docs/optimization-registry.md` §1/§3 |
| `docs/notes/perf-comparison-rules.md` | 性能对比规则（A/B 前提） | `c8ce5c2` | merged into `docs/measurement-protocol.md` |
| `docs/notes/prefill-served-shape-20261211.md` | 服务形状（prefill 分块 T=640）上的核成本，与 c=8 的 −10 % 归因（20261211） | `10d4d3a` | probe leftover (numbers → decision-log) |
| `docs/notes/prewarm-cache.md` | Kernel prewarm cache (M2) | `8cd6ba2` | decision record now in decision-log (M2 prewarm) |
| `docs/notes/profile-decode-only-20261211.md` | decode-only 核级账：厂商那 14.56 % 变成了我们的 10.91 %（2026-12-11） | `10d4d3a` | probe leftover (numbers → decision-log) |
| `docs/notes/qwen36-c2-tp1-vs-tp2-20261117.md` | Qwen3.6 C2：TP=1 vs TP=2（2026-11-17） | `91c27d5` | historical sprint doc (M0–M2) |
| `docs/notes/qwen36-perf-profile.md` | Qwen3.6-35B-A3B per-op profile (2026-12-01) | `6112a82` | historical sprint doc (M0–M2) |
| `docs/notes/qwen36-tp4-tp8-20261118.md` | Qwen3.6 TP=4 / TP=8 运行验证（2026-11-18） | `91c27d5` | historical sprint doc (M0–M2) |
| `docs/notes/qwen4-meta-fuse.md` | Qwen4 QSA 元数据融合（A0）：把整数元数据挪到"每步去重命中"之后 | `7b04de4` | probe leftover (numbers → decision-log) |
| `docs/notes/remonitor-20261210.md` | 重新监测（当前配置）：kernel 表、空转、以及步边界停摆的 worker 侧栈 | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/review_moe_ub_gather_20261210.md` | 反方评审：moe_compact_ub_gather.md（判 go）能不能被拆 | `10d4d3a` | probe leftover (numbers → decision-log)；**工作树未提交版本 blob `ce5daa46235fb888238bb83d697270963734e7ec`**（`git cat-file blob ce5daa46235fb888238bb83d697270963734e7ec`） |
| `docs/notes/step-boundary-host-cost.md` | Step-boundary host cost: what the 5–46 ms bubbles actually are, and what removing them is worth | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/tilelang_barrier_price.md` | TileLang-ascend 修复 + 一次 grid barrier 的价格（实测） | `99beea9` | probe leftover (numbers → decision-log) |
| `docs/notes/tmp-perf-tool-goal.md` | 性能测试组件 · 开发目标（v1） | `7092db0` | probe leftover (tool goal v1) |
| `docs/notes/version-strategy.md` | 环境版本策略（2026-11-12） | `a9e2a60` | historical pin decision (no upgrade during Qwen3.6) |
| `docs/notes/vllm-api-0.23.md` | vLLM 0.23.0 API reference (verified from source, not memory) | `f211bf3` | reference transcription only; Qwen4 runs vLLM 0.34 |
| `docs/notes/vllm-attention-contract.md` | vLLM 0.23 attention contract, transcribed from the local source | `f211bf3` | reference transcription only; Qwen4 runs vLLM 0.34 |
| `docs/notes/workspace-cleanup-2026-11-10.md` | 工作区清理记录（2026-11-10） | `f211bf3` | historical cleanup record |
| `docs/performance.md` | 性能：口径、基线、当前数字 | `7b04de4` | merged into `docs/optimization-registry.md` §0/§1 |
| `docs/project-structure.md` | 项目结构 | `dfebf33` | superseded by `docs/development-rules.md` §1 + README tree；**工作树未提交版本 blob `9ba464674b9b61f354393a06c6f3e1ad54ab8b08`**（`git cat-file blob 9ba464674b9b61f354393a06c6f3e1ad54ab8b08`） |
| `docs/quickstart-muse-950.md` | Quickstart: MuseGlimmer-30B on Ascend 950PR (V3 bridge) | `44a0083` | merged into README quickstart |
| `docs/reporting-standard.md` | 报告标准：术语、指标、表格格式 | `1fec3d6` | merged into `docs/development-rules.md` §0.4/§12 + `docs/measurement-protocol.md` |
| `docs/status.md` | 状态 | `7b04de4` | merged into `docs/optimization-registry.md` §0 + decision-log |
| `docs/structural-cleanup-plan.md` | 结构清理计划 | `7e91564` | superseded by `final-optimization-plan.md`, itself retired |
| `docs/upstream-issue-pto-cv-hang.md` | Upstream issue draft: PTO cube→vector hand-off hangs on Ascend 950PR (CANN 9.1.1) | `88d9e5a` | probe leftover (one-off upstream draft) |
| `docs/verification-matrix.md` | 模型验证矩阵 | `c858db0` | merged into `docs/acceptance.md` C1–C4 |

## 2026-12-12 第二轮退役（4 篇，**从未入库** ⇒ 无 sha；全文在 `.work/qwen4/doc_prune/retired/`）

> 这 4 篇是本轮从工作树移出的**未跟踪**文件（`git status` 里一直是 `??`）：没有 commit，所以
> `git show <sha>:<path>` 取不回来；全文逐字放在 `.work/qwen4/doc_prune/retired/`，逐篇结论已搬进
> 下表第 4 列点名的活文档（只搬数字与判决，不搬过程）。本表上面那 153 行仍是上一轮 `git rm` 的
> *tracked* 文件，取回方式不变。

| 路径 | 一句话用途 | 最后改动 sha | 退役原因 |
|---|---|---|---|
| `docs/design/round3_comm_20261211.md` | 第三轮集合通信：换引擎之后剩下的钱在哪（7 个候选 + AICPU/AG 三笔零卡实测） | —（未入库） | 搬进 `docs/topics/comm.md` §11（含 4 条 `comm3.*` claim）；退役副本 `.work/qwen4/doc_prune/retired/round3_comm_20261211.md` |
| `docs/design/round3_hc_20261211.md` | hc 链第三轮：平台项 0.694 ms/步、8 个候选（P1/P2 已落地）、W1/W2/W3 权重族结案 | —（未入库） | 搬进 `docs/topics/hc_chain.md` §12（含 4 条 `hc_round3.*` claim；落地记录见 §11）；退役副本 `.work/qwen4/doc_prune/retired/round3_hc_20261211.md` |
| `docs/design/round3_platform_20261211.md` | 第三轮平台开销族：attention 17 名建账 1.652 ms + P1/P3 实现记录 + ACL 图捕获闸门 | —（未入库） | 搬进 `docs/topics/platform_facts.md` §10（含 3 条 `plat3.*` claim；字节账 4.239/1.652/1.587 本就在 `docs/topics/step_ledger.md`）；退役副本 `.work/qwen4/doc_prune/retired/round3_platform_20261211.md` |
| `docs/notes/g2_slot_cache_prereg_20261211.md` | G2 预注册：持久紧凑专家缓存（V/C 两臂）的判据与执行面 | —（未入库） | 搬进 `docs/topics/moe.md` §9（判据本体在 §5、命中曲线在 §4、终局在 §7.6）；退役副本 `.work/qwen4/doc_prune/retired/g2_slot_cache_prereg_20261211.md` |
