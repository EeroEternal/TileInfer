# 开发规范（v3 模型适配与 Provider）

> 本文件是**规范性文档**，描述新增模型、provider、bridge 代码、证据和文档必须遵守的规则。
> [`extending.md`](extending.md) 是操作指南；两者冲突时，以本文件为准。

## 0. 优化工作的约束边界（2026-12-09 明确，此前被误解为"只能算子级替换"）

**唯一的两条禁止**：

1. **量化**——任何以降低数值精度换吞吐的手段（fp8/int8 权重、激活量化、KV 量化）一律不做；
2. **修改 vLLM / vllm-ascend 的源码**，包括 site-packages 里的安装副本。

**除此之外，TileInfer 内部一切手段都可用**，包括但不限于：

| 手段 | 说明 |
|---|---|
| 算子级替换 | 现有的 capability provider（换掉某个 aclnn/torch 算子） |
| **函数级 hook** | 接管整个调用序列（例如某步前准备的一串 torch op），不必逐个替换算子 |
| **组合算子** | 在 TileInfer 内自己建 stream、发集合通信、用 event 同步 |
| **调度 / 流编排** | 多流、事件、跨阶段重叠 |
| **新增 capability 或 flow** | 按既有分层新增声明与安装路径 |

此前因"只能算子级包装、拿不到流的控制权"而搁置的方案，应当**重新评估**，不得再以接入方式为由拒绝。

**但放宽不等于可以破坏结构**，以下仍然强制：

- 遵守 §1 的分层与 import 边界，遵守 §4 的 registry 单一入口；
- 新机制必须与算子级接入**解耦**：默认关闭时行为与今天**逐位相同**，`plan_id` 不变；
- 计划之外不得注入；安装必须幂等、可审计、可回退（§6、§7）；
- 新增非算子级机制（例如跨算子的 flow）属于架构改动，**必须经多轮独立子智能体评审**（架构一致性 / 解耦与回归 / 可行性与收益）才能进入实现。

**提交**：一个阶段一个 commit，代码与钉住它的测试同一次提交；耦合的规则/契约/registry 行可以随代码走（有预算，见 §0.4）。设计散文、测量笔记、产物**不**随代码提交，它们各自单独一次。也不为单个小改动开提交。**完整规则见 §0.4「提交卫生」**——旧文"不单独提交文档"指的是"不要把一个概念的落地拆成三次提交"，不是"可以把 15 篇笔记塞进代码提交"。


## 0.1 模型路径级实现（2026-12-11 明确：**允许**，不只是算子替换）

用户原话："改模型路径可以作为我们的实现思路……属于我说的另辟蹊径"。这条此前**只存在于对话里**，没有写进任何规范文档，导致实现阶段反复以"越界"为由被搁置。现补写为正式许可。

**许可内容**：TileInfer 可以在自己的包里**完整重新实现一个模型的 forward 路径**（`Qwen4ExpDecoderLayer` / `Qwen4ExpSparseMoeBlock` / `Qwen3NextSparseMoeBlock.forward` 这一级，含层内多算子融合、跨层调度），不要求逐个算子替换。

**仍然不许的三条**（与 §0 一致，不变）：

1. 量化；
2. 改 vLLM / vllm-ascend 源码（含 site-packages 安装副本）；
3. 绕过分层：（a）模型实现放在 `tileinfer/bridge/models/`（路线 O 既有位置，见 `docs/project-structure.md` §2）；（b）只由 `bridge/impl_table.py` 按 Plan 做表替换，默认关闭时**逐位相同且 `plan_id` 不变**；（c）不得在 `providers/`、`resolve/`、`contracts/` 里 import 上游。

**与算子级 capability 的关系**：两者是**互斥选择**，不是叠加。同一权重区间（例如整个 MoE block）只能有一个所有者；模型路径级实现接管后，其内部的算子级 capability **必须让位**，否则会双重替换。这条互斥校验属于设计阶段必须交代的内容（见 `docs/topics/decisions.md` 的 `covers_capabilities` / `covered_by`）。

**验收不变**：默认关闭时逐位；打开后按 §12.3 的业界通用精度口径（不是逐位）验收，改变算术顺序的必须标注 U 档并给 ULP/ΔPPL。

**设计流程不变**：仍须过 `docs/perf_design_contract.md` 的下界臂，且模型路径级改动属于架构改动，必须经多轮独立评审（§0 末条）。

## 0.2 算子实现语言（2026-12-11 用户明确：**只 TileLang**，性能不足才 AscendC，**禁 Triton**）

用户原话："我们预期只通过 tilelang 实现算子，只有当性能不行时，我们考虑直接使用 AscendC 实现算子，不能通过 triton 实现。"

| 语言 | 允许 | 条件 |
|---|---|---|
| **TileLang** | ✅ 默认且唯一的目标语言 | 任何新算子先用它实现 |
| **AscendC** | ✅ 仅在 TileLang 达不到性能要求时 | 必须留下对照数据（TL vs AscendC 的实测），写明"TL 卡在哪" |
| **Triton** | ❌ 禁止新增 | 存量按 `docs/topics/platform_facts.md` 迁移/替换/删除 |
| torch 组合 / aclnn | ✅（不是"写算子"） | 仍按 capability 的既有规则接入 |

**存量处理**：每个 Triton kernel 必须落到三档之一——迁 TileLang、改 AscendC、或删除；不允许长期保留"默认关的 Triton 实现"。迁移必须逐位（`torch.equal`）或标 U 档并给 ULP/ΔPPL，且不得改 `plan_id`、不得改默认行为（除用户明确要求的默认开，见 §0.3）。

**判定证据**：TL 与 Triton/AscendC 的对比必须在**同进程、同输入、同卡**下测；跨时间对比不算（协议 P2）。

## 0.3 默认开关政策（2026-12-11 用户明确）

- **有优化效果的算子：默认开。** "有优化效果"指同轮配对测量下收益超过 A/A 门限（协议 P3），且逐位或 U 档量化通过。有收益却默认关，等于用户拿不到收益——不允许，除非有明确的正确性/质量理由（例如 `spec.mtp` 的 U 档质量与 TTFT 代价，那种情况必须在 registry 里写清"为什么默认关"）。
- **没有优化效果的算子：必须解释它为什么存在。** 三选一：删除；保留为**回滚臂/测量工具**并写明删除条件（`delete_when`）；或证明它是更大改动的必要中间件且已有排期。允许"默认关 + 无收益 + 无解释"长期存在，视为技术债，登记在 `docs/optimization-registry.md`。
- 每次新增/修改 capability，`status`、`evidence`、`delete_when` 三个字段必须同步更新（`ProviderSpec` 已强制）。
- **默认开必须先证明它会触发。** 证据必须是**产物级**的：metrics dump 里该载体自己的触发计数在**目标负载**上（按需 c=1 / c=8 / c=16）**> 0**；微基准不算，带的推导也不算（协议 P9）。
- **载体赢的形状如果在出货配置里不可达，它就不是默认开，是死代码。** 二选一：撤掉翻转，或登记为 A/B-only 臂并写明**带日期**的 `delete_when`。**禁止**用"把带放宽"去覆盖一个不可达形状——带边界不是 bug。
- **每次默认开必须带触发计数**（`tl_calls` / `tl_fired`）并出现在 metrics dump 里；连 dump 块都没有的载体，先补一个块。没有计数的翻转无法验证，因此不得默认开。
- 反面教材：`hc_combine` 的 plain `1≤T≤16` 在 P7 stats 通道默认开后是**空集**（触发率 0 %），见 `docs/topics/step_ledger.md`。

### 0.3.1 两层门槛：立项判据 vs 落地判据（2026-12-11 立；修正"拿 0.45 一条线判一切"）

- **立项判据 = 0.45 ms/步，只与"上界"比较。** 它只回答一个问题：**要不要开一个新的设计项目**——那笔成本是**一次 5–20 人日 + 卡时窗口 + 回归风险**。所以比较对象必须是**最大可能收益**（把相关设备时间全当零成本删掉的物理极限）；连上界都到不了 0.45，才不立项。判据本身来自任务书：`docs/topics/decisions.md` §1 的判决记录（原文 `docs/design/model_path_first_candidate_20261211.md:6`，已归档）写的是「门槛按题目给定 **0.45 ms/步**（= 9.42 ms 的 **4.78 %**，derived）」。**文档不得把 0.45 写成物理门槛，也不得写成测量敏度**——它既不是"低于此值即不可测"，也不是"低于此值即不该做"。
- **落地判据 = 与"实测值"比较：逐位（或带门）+ ≥0.05 ms/步（≈2.5× c=1 的 A/A 噪声 0.02 ms）+ 有触发计数（协议 P9）+ 不新增不可验证的形状门 ⇒ 可以合，不必过 0.45。** 低于 0.05 ms 的改动**不因"收益小"被否**，而是标"**低于噪声底，不可测**"，除非能给出敏度更高的测量方法（同进程图重放、同图重复 N 次取差分、触发计数）。"单笔 <0.45"不是否决理由，"单笔 <噪声底"才是（且只否"这个测法"，不否这笔改动本身）。

- **派生数字必须写明基准（2026-12-11 立；当日四笔同型错：算术全对，基准全错）。** 每个派生数字都要写成点名**运算与操作数**的显式形式——`Δ = A_after − A_before`、`ratio = X / Y`、`share = a / total`——且 `Y` / `total` / `A_before` 必须点名到**某个 kernel 或某次测量**，不得写成"基线"、"原来"、"整体"。例：`ratio = 36.29 µs / 24.73 µs = 1.47`，其中 24.73 µs 是**未融合 `hc_mix` 的 down+up 整次调用**（T=16 同进程微基准，`docs/topics/hc_chain.md:186`）——**不是** combine 的 2.235 µs，也不是 c=1 的 ours 16.53 µs（`docs/topics/step_ledger.md` §8；原 `docs/notes/vs_vendor_profile_20261211.md` §2.2，已归档）。
  - **禁止悬空指代**：「相对它」、「比原来」、「提升了 X」、「快了 N 倍」——基准不在本句或紧邻括号里写出来即违规。
  - **比值必须写两侧 + 方向约定**：`ratio_tl_over_triton > 1` = TL 更慢（方向表见 `docs/topics/decisions.md` §7；原 `docs/notes/claim_check_20261211.md` §4，已归档）；两个候选若是"同一量的两种假设"（如 81 vs 80 次调用），其比值**不能**用来区分这两个假设——用了必须当场说明"这条不区分"。
  - **行合计已含某项时，紧跟写「行合计（不得与 X 相加）」**：+0.036 ms/步 是 `g2.decode` 的整行合计（已含前缀 +0.014），再加一次前缀就是双重计数；真净是 −0.019…−0.021 ms/步。
  - **为什么**：`tools/claim_check.py` 能验算术、单位、方向、引用，**验不了"该减的是哪一项"**。这条是这类错唯一的机械防线，也是最便宜的一条。

- **组合核算**：维护一张累计表（宿主：`docs/optimization-registry.md` §2.19，含"累计"列）；**每次合批后必须做一次端到端测量**确认加和关系（协议 P10）。允许因共享关键路径而**小于**算术和，但**不许未测就宣称相加**——"算术和 0.30"与"测得 0.30"是两个断言。
- **为什么立这条**：按旧口径（把 0.45 当逐改动的否决线），今天这四笔会被**全部否掉**——`combine→down` 折叠 **0.193**、删死掉的 `rstd` 写 **0.043–0.047**、G2 前缀融合 **0.019–0.021**、重算→缓存 **≤0.04**；合起来 **≈0.30 ms/步 = c=1 TPOT（9.42 ms）的 3.2 %**，而每一笔单独看都"不过 0.45"。

### 0.3.2 图内 Python 判定的可达性法则（2026-12-11 立；实测得到，不是推测）

**任何"按每步 shape 决定要不要做某件事"的 Python 判定，若位于被 torch.compile / ACL graph 捕获的路径里，它只在 trace 期求值一次，且求值用的是 profiling dummy 的 shape。** vLLM 默认 `DynamicShapesType.BACKED` 会**丢弃 shape guard**，于是 dummy 形状的图直接服务真实步，**永远不会以真实 shape 重新 trace**。

⇒ 这条判定要么落进 **splitting op 的 eager body**（replay 期 Python 真的执行），要么**只依赖图不变量**（如 `max_model_len`）。二者之外的写法会**静默变成 no-op**：不报错、计数为 0 或停在旧值、结果仍然正确（fail-closed），但收益为零。

**判别法（三条任一成立即"不可达"）**：
1. trace 期日志里能看到判定被求值，且 shape 是 dummy（`rows=8192` 之于 1-token decode）；
2. 该分支的计数在整个 replay 期为 0，而同一进程里另一个落在 splitting op 里的同类分支计数正常；
3. 把判定改成恒真后，图内 kernel 数**不变**。

**已踩过的两个实例**：① `element_waste` 的 GDN 站点把它判死在 dump 的 8192 行上，kernel 数 30→30（`ZerosLike 1,16,128`），只有落在 splitting op 里的 QSA 站点生效（10→0）；② `indexer_bypass` 因此**主动加了图闸门**，对 `max_model_len > 2048` 一律 fail-closed，只在 eager 服务与 prefill 步兑现。

**推论**：**任何"按每步 shape 旁路"的候选，其上界必须再乘一个"可达窗口占比"**，否则报出来的数是不可兑现的。给出候选时必须写明它在「eager / 图 decode / 图 prefill」三种情形里各能否生效。

## 0.4 提交卫生（2026-12-11 立）

> **为什么立这条**：`7b04de4` 97 个文件 / +35973 行，`3c2002f` 78 个文件 / −28432 行，`1fec3d6` 75 个文件 / +24816 行，`99beea9` 44 个，`10d4d3a` 31 个。**97 个文件的 diff 没有人能逐行评审，所以它从来没有被验证过**——这和"一个没被验算过的数字"是同一类可靠性问题，只是发生在版本控制层。判据和数字一样：**可评审 = 可验证**。**一个 commit 只回答一个可评审的问题。**

### 0.4.1 四条硬规则

1. **一个 commit = 一个可评审的改动。** 一个评审单元是下列之一：生产改动（代码 + 钉住它的测试）、一次删除、一次纯文档改动、一次产物提交（见第 3 条）。**不得混**：生产改动不得夹带设计/测量散文或产物；文档改动不得夹带产物。
2. **文件清单必须在 commit message 里声明，并逐个给出理由。** 格式固定，`tools/check_commit_scope.py` 机械校验（§0.4.3）：

   ```text
   Files:
     tileinfer/bridge/qwen4_hc_combine.py
     tests/test_qwen4_hc_combine_fuse.py
   ```

   清单之外的任何改动都判失败；"顺手改的"就不该在这个 commit 里。
3. **产物进 `.work/`（未跟踪），除非它就是某个 claim block 的 provenance。** 只有 `tools/claim_check.py` 的 `artifact:` 指着它、或它是 P5/P9 追溯的那一份 JSON 时才提交；**提交理由必须写在 commit message 里，并引用那条 claim 的 id**（例如 `Artifact-of: hc_mix.t1_cost`）。生成的 JSON 默认被 `.gitignore` 拒绝（`*.json`，例外只有 `data/**`、`docs/**`、`scripts/**`）。
4. **每个 commit 写测试证据与 plan id。** 测试证据 = 命令 + **失败集 delta（按 node id）**，不是"全绿"两个字；计划若有移动，写 `plan_id`：

   ```text
   Test: python -m pytest tests/test_x.py -q  (0 failed; node set unchanged vs 96c22f9)
   Plan: 1fa2827ab06e73fb
   ```

### 0.4.2 耦合文档的边界

代码改动**必须**带它自己的规则/契约/registry 行（否则文档与实现漂移），但那只允许**≤2 个文件、≤200 行新增**（`--max-doc-files` / `--max-doc-lines`）。超出这个预算的是设计或测量散文，**单独一次提交**。判据不是"有没有文档"，而是"文档能不能和这次改动一起被同一个人在一屏里评审"。

### 0.4.3 机械校验

```bash
python tools/check_commit_scope.py --staged          # 提交前：读 .git/COMMIT_EDITMSG
python tools/check_commit_scope.py HEAD              # 回看一次提交
python tools/check_commit_scope.py 7b04de4 --json    # 审计历史（本次立规时五笔全部被拒）
```

| 闸门 | 失败条件 | 默认阈值 |
|---|---|---|
| G1 size | 改动文件数超限；纯删除提交按删除数计 | 20 / 200 |
| G2 mixed | 生产 + 产物、文档 + 产物；生产 + 文档超预算 | 2 个文档 / 200 行 |
| G3 declaration | 没有 `Files:` 块，或有改动不在清单里 | — |

**删除提交单独计上限**：删除不引入逻辑，一次问答（"每一条都真的没人用吗"）就足以评审，所以 200 个以内的纯删除可以一次提交；但**删除列表与逐条的未使用证据必须同时给出**（`prune_list.md` 形态），否则这次删除同样不可验证。

> **与 `tools/git_hooks/pre-commit` 的关系**：那个钩子立的是 H1（禁止纯文档提交）/H3（改了代码就必须同时带测试或文档）/H4（消息里要有实测数字或判定词）。H1、H4 继续有效；**H3 的字面要求（代码必须和文档同一次提交）被本节取代**——代码与测试是一个单元，文档是另一个单元，只有耦合的那 ≤2 个文件可以同行。钩子迁移到 `check_commit_scope.py` 是单独一次提交，本次先立规则与工具。

## 0.5 瓶颈不得搁置（2026-12-12 用户明确，原话：**"我说的是方案不能搁置，你要自己推进……一定不要因为方案不行就搁置，等我来询问！"**）

### 0.5.1 原则
对**耗时占比大**的瓶颈，必须持续跑「设计 → 执行 → 验证 → **再设计**」的循环。**"这个方案不可行"不是终点，是下一轮设计的起点。** 禁止把一个瓶颈判成"已关闭 / 暂缓 / 待定 / 等下次"之后停止工作、等用户再次问起才动。

已发生的违规（写在这里是为了不再重犯）：
- **集合通信引擎族**：换引擎的合法臂实测更慢（`r = 1.83`）⇒ 整族关闭、不再触碰。**但"让通信与计算重叠"这条从未试过**；事后用 `op_summary` 的 start/duration 实测发现通信 **1.299 ms/步、与计算 100% 不重叠、占一步 14%**。
- **hc 链**：`C0`（fold，预测 0.171 ms/步）与 `C3′`（T=1 split-K，预测 0.84 ms/步）**代码早已存在、默认关、零设备读数**，被搁置数轮。
- **G2**：门槛 0.45 高于方案可达上界 0.40 ⇒ 方案被算术判死，而非被实测判死。

### 0.5.2 硬性要求
1. **每个大瓶颈必须有一个当前活动臂**（正在设计 / 正在上卡 / 正在验证），并登记在 `docs/topics/bottlenecks.md`：瓶颈名、占一步比例、当前臂、负责人、下一次动作、判定线。
2. **任何一轮结束时，该表中不得存在"无活动臂"的行。** 某臂失败 ⇒ **同一轮内**登记下一条臂；若认为已穷尽，必须写明**穷尽判据**（列出已被实测否证的路径，且每条都有设备读数）。
3. **"已实现 + 默认关"且预测收益 ≥ 0.10 ms/步的臂，必须在同一轮内上卡给出设备读数**；做不到就删除，或标 `STALLED` 并在**下一轮**上卡。**同一行连续两轮 `STALLED` 即流程错误。**
4. **关闭一条路径需要三类证据**：①机制证据（为什么这条路在本栈上不可能）；②**至少一次设备读数**；③"是否还有其它路径"的说明。**只凭"设计方案算出来不划算"不足以关闭。**
5. **一轮结束时如果仍需等待**，必须写清「已委派对象 + 交付物 + 判定线」，不许写"正在等"。

### 0.5.3 机械校验
`tools/bottleneck_check.py` 校验 `docs/topics/bottlenecks.md`：
- 每行必须有非空的 `活动臂` / `下一次动作` / `判定线`；
- `状态` 只允许 `设计中` / `上卡中` / `验证中` / `已验证`；**不允许** `搁置` / `暂缓` / `待定` / `closed`；
- `预测收益 ≥ 0.10` 的行，`设备读数` 必须非空，或 `状态 ∈ {上卡中, 验证中}`；
- 连续两轮 `STALLED` 的行报错。

## 0.6 机制成本必须与收益同价（2026-12-12 立）

**任何"加速机制"在算收益之前，必须先给它自己的成本定价。** 我们反复在同一个地方摔：**给收益定价很勤快，给"拿到收益要付的机制成本"很懒**。

三个同病的实例（都是本会话的实测）：

| 实例 | 收益 | 机制成本 | 结果 |
|---|---:|---:|---|
| G2 紧凑分组矩阵乘 | 矩阵乘本体省 **18.34 µs/层** | `map 9.15 + fill 13.27 + perm 2.61 = 25.03 µs/层` | **机关吃掉 136%** ⇒ 净 **+0.267…+0.30 ms/步（更慢）** |
| B′ 通信窗口预取 | 预取字节 × 命中差价 | **L2 命中只值 1.10×**（0.729→0.66 µs/MB） | 上界塌到 **0.0945**，门槛无解 |
| 发射地板巨核 | 毛 2.048 | barrier 0.209 + 已认领 0.088 + 段首 0.118 | 净 **1.63–1.84**（仍为正，但小了一档） |

**硬性要求**：

1. **收益与成本必须同尺**：同一窗口、同一测量基准、同一形状。**禁止跨形状相减**（G2 的 `−0.62` 假账就是拿 `vendor-gmm1 27.00` 减 `compact-gmm2 10.17`）。
2. **"查表/搬权重/建索引"式加速，先算查表本身的 `O(规模)` 工作量**：G2 的 `map` 是 **对 256 个专家的 O(ne) 扫描 6.71 µs**，它比省下的 18.34 小不了多少——**这类机制必须给出"规模 n 增大时成本怎么长"**。
3. **缓存/预取类机制，先量"命中价"而不是"命中率"**：命中率 100% 也可能一分钱不值（R48 全命中只快 7.0%、R52 差 10%）。**必须区分"可交付带宽"与"可消费带宽"**——L2 可交付 3.19 TB/s，GEMM 可消费只有 1.5 TB/s。
4. **禁止令机制价为 0 的上界**：B′ 的 1.035 就是令 L2 命中价=0 得出的，属契约 §2.1 禁止的字节账。**任何上界都必须写清"哪一项价格被设为 0，依据是什么"。**
5. **覆盖率不是收益**：G2 解码段覆盖率 11280/11280 = 100%，**仍然净亏**。覆盖率与收益必须分开报。
6. **被设备账推翻的臂，重开必须换方法**：不得用"模型上界"重开（G2 的 7.1–7.5 就是这样被推翻的），**必须走预注册的设备 A/B**——同形状、同窗口、48 题 × 3 轮交错、A/A 中位 ≤0.45，并用同一套 `op_summary` 复算脚本，**同时报设备账与墙钟**。**禁止用"覆盖率 100%"当收益证据。**
7. **机制成本要给"规模增长"的导数**：`O(ne)` 的查表在 256 专家时是 6.71 µs，规模翻倍会变成什么？**没给导数的机制不得按当前规模定价**。

## 0.7 每轮复盘：教训必须变成规则（2026-12-12 立）

**每轮结束（第 8 步"再监测"之后）必须做第 9 步"复盘沉淀"，并回答四问。没有第 9 步的轮次不算完成。**

### 0.7.1 四问（缺一即流程错误）

1. **本轮哪些数字被推翻或作废？** 逐条列：原值 → 真值 → 推翻原因（是"没测"、"测错口径"、还是"算错"）。
2. **哪些假设被证伪？** 标出它是**从未被测量**，还是**测量口径错了**——两者的补救完全不同。
3. **由此新增或改写了哪条规则？** 给编号（L 系列）与落点文件；**若本轮没有新增规则，必须说明为什么**（"没学到东西"通常是没复盘，不是真没有）。
4. **下一位设计者最容易重犯的是哪一条？** 指名道姓到编号，并说明他会在哪一步踩到。

### 0.7.2 规则索引（每轮复盘后必须维护）

| 编号 | 现象（一句话） | 规则 | 落点 |
|---|---|---|---|
| **L1** | 报了 `−0.62 ms/步` 的收益，实际是 **+0.27…+0.30（更慢）** | **A/B 必须同形状、同窗口、只差一个变量**；禁止跨形状相减 | §0.6 第 1 条 |
| **L2** | 解码段覆盖率 11280/11280 = 100%，仍然净亏 | **覆盖率不是收益**，两者分开报 | §0.6 第 5 条 |
| **L3** | 省 18.34 µs/层，新增的三个小核花 25.03 µs/层 | **机制成本必须与收益同价**，先给机制定价再算收益 | §0.6 开头 |
| **L4** | 以为"预取进 L2 就等于省掉 HBM 时间" | **先量命中价、不是命中率**；**必须区分"可交付带宽"与"可消费带宽"**（L2 可交付 3.19 TB/s，GEMM 可消费 1.5 TB/s） | §0.6 第 3 条 |
| **L5** | 递下去一个 1.035 ms 的上界，实为 0.0945 | **禁止令机制价为 0 的上界**；任何上界必须写清"哪一项价格被设为 0、依据是什么" | §0.6 第 4 条 |
| **L6** | 用"模型上界"反复重开已被设备账推翻的臂 | 重开必须换方法：**预注册设备 A/B**，禁止模型上界与"覆盖率"当证据 | §0.6 第 6 条 |
| **L7** | `map` 的 6.71 µs 看着像常数，其实是 `O(ne)` | 机制成本要**给规模增长的导数**；没给导数不得按当前规模定价 | §0.6 第 7 条 |
| **L8** | 用 `Σbusy − TPOT = 3.421 ms` 断言"存在重叠" | **跨基准相减只能叫残差**；重叠必须由同一窗口的 `Task Start/Duration` **区间并集**得出 | P11.4 |
| **L9** | 单次 `Event` 计时被 8.09 µs 空转地板污染 | **仪器分辨率必须小于被测对象**；3–20 µs 的核禁止逐次计时 | P11.3 |
| **L10** | 用 HBM 峰值带宽去除 AI CPU 的几百字节 | **指标与执行单元必须匹配**；`n/a` 必须配整句说明 | P11.2 |
| **L11** | 一次失败尝试后断言"本镜像不产出算子级设备时间" | **坑在模式不在二进制**；采集后先做存在性断言，拿不到就 fail 不往下算 | P11.1 / P12 |
| **L12** | 同一配置两个实例差 4.7%（9.750 vs 9.312） | **进程退出 ≠ 设备释放**；起服前必须过 settle 门（无进程 + HBM ≤6 GB + 连续 12 s） | P12 |
| **L13** | 死进程的 `/proc` 读空，被误报成"配置漂移" | 身份断言必须在**实例存活期间**做并落盘快照 | P12 |
| **L14** | 方案判负后就停在那里，等用户来问 | **瓶颈不得搁置**；判负即换臂，每个瓶颈常驻一个活动臂 | §0.5 |
| **L15** | "留着但默认关"当作处置方式 | **有收益就默认开；没收益就解释或删除** | §0.3 |
| **L16** | 门槛定得比可达上界还高（如 0.45 > 0.40） | **门槛必须 ≤ 可达上界**，并写出 `门槛/上界` 比值；≥1.0 即无效门槛 | §0.3.1 / 契约 |
| **L17** | 把"每步只读一次"的 `lm_head` 508.8 MB 摊进 40 层，得出"每层 92.8 MB" | **摊薄前先确认该量的真实频率**；每步一次 ≠ 每层一次（真实值 79.0 MB/层） | §0.6 |
| **L18** | 主 agent 前台 `sleep` 轮询等设备 | **主 agent 不得阻塞**；交给子智能体或后台 job，由完成通知驱动 | 任务目标 |
| **L19** | 文档膨胀到没人看，冗余文件进提交 | 提交只含必须文件；**一个阶段一个 commit，代码/测试/文档同一次提交** | 任务目标 / §0.4 |
| **L20** | 队头在等卡，已持卡的低优先级作业继续起新 phase，队头等了 8 分钟 | **队列门只防抢锁、不防已持有者**：优先级高的排在队头时，持有者必须在当前 phase 结束后让出；连续不让 ⇒ 强制终止并记录 | §0.5 |
| **L21** | 队头去修脚本临时离队，回来发现位置被低优先级作业占了 | **离队即弃权**：队列必须有 `paused` 状态保留 `(priority, 入队序号)`，只有完成或主动放弃才让位 | §0.5 |
| **L22** | 写了「计数不符即无效」的准入，但从没验证它会不会真的挡 | **门禁必须用注入坏数据证明它会挡**：把实例计数改成期望外、或在 c0 臂里塞进 `_combine_final`，必须看到该实例被判无效且配对数减少（实测 n=5→4、→3） | §0.7 / §0.4.3 |
| **L23** | 提交门声称检查"本次提交信息里的实测数字"，实际读的是 `.git/COMMIT_EDITMSG`，在 `git commit -F <file>` 时该文件装的还是**上一条**提交信息，于是它校验的是上一次提交 | **门必须校验它声称要校验的那个对象**：用 `commit-msg` 钩子（`$1` 就是本次消息文件），不要用 `pre-commit` 去猜消息 | §0.4.3 |
| **L24** | 同一个集合通信，生产 trace 里摊薄 **11.65 us/次**，微基准背靠背测得 **18.00 us/次**（1.80 倍）；用前者当基线会把候选判轻 1.8 倍 | **微基准测的是背靠背成本，生产测的是摊薄成本**——背靠背时前一次的尾部无处隐藏。两者都可报，但**必须标明是哪一种**，且候选与基线必须同一种 | §0.6 / P11 |
| **L25** | 表里写"MoE 改 EP 净 **-0.164 ms/步**"，读者读成"优化了 0.164"，实际是"慢了 0.164" | **Δ 一律以整步步时为对象：`+` = 更慢、`−` = 更快，并同时给自然语言（更快/更慢）**；禁止只给带符号数字。收益与代价相减必须写清 `谁 − 谁` | §0.6 / §0.7 |
| **L26** | 三道门靠脚本作者记得调用；settle 门有两条读取路径，一条读错就放行 | **门的位置必须由代码结构保证，不靠记性**：被门保护的副作用（起服、写盘、提交）全仓只允许**一个调用点**，门就放在它前面 N 行；`grep` 该副作用只能命中 1 处，否则门可被绕过 | §0.5 / §0.7 |
| **L27** | 自测把合成 fixture（`70000 MB` / 假 pid）打进 campaign 的同一个 `run.log`，排查时被当成生产读数，据此误判"门有两条读路径" | **自测输出必须与生产日志物理隔离**：独立文件、每行带 `[selftest]` 前缀、不调用生产的日志句柄。混淆的代价是**把测试用例当成设备现场** | §0.7 / P12 |
| **L28** | `run_instance` 只在失败分支写 `instance.json` 与 `valid`，成功路径什么都不写 ⇒ 12 个实例"测量成功、全部丢失"，日志显示 `invalid: []`（空列表）看起来像没跑 | **成功路径必须显式落盘**：成功与失败是两条对称路径，都要写记录；`finally` 里加兜底——只要测到了数据而记录不存在，强制落盘（可标 `valid=False`）。**"只有失败才写"等于"成功即丢失"** | §0.4.3 / §0.5 |
| **L29** | 一天里提交了 3 个 commit（2 feat + 1 chore），**没有一个含实测收益**；而两个真收益（元素死零 0.0761、hc 预取 0.0736）**至今未提交** | **提交必须与收益同向**：要么带一个带单位的实测数（收益或判死），要么就别提交。**"清理/文档/机制"类提交不得与收益提交混在同一阶段**，且每阶段结束必须核对"本阶段所有收益是否都已入库" | §0.4 |
| **L30** | 判死一条实验后，它的测试仍留在 `tests/` 里，于是"删代码"会被测试拦住，形成僵尸测试；`tests/` 已累积 **153 个文件**，其中相当部分测的是已关闭的臂 | **测试必须与"活着的默认路径"或"必须守住的契约"一一对应**：删代码时同一 commit 内删它的测试；判死一个方向时先删测试再删实现 | §0.4.2 |
| **L31** | 主智能体在等测量结果时进入空转，直到用户问"能不能并行做方案设计"才启动设计子智能体 | **后台必须常驻非测量型工作**：任意时刻至少有 **2 个不占卡**的子智能体在推进（设计 / 离线取证 / 重算 / 审计）；每个测量窗口（≥10 min）内至少完成 1 个；**不得等用户询问才启动**。测量排队时先问"现在有什么不用卡的事可做" | §0.5 / §0.7 |
| **L32** | 用 c=1 的接受率 `p1=0.8017` 外推得到"c=8 下 k=2 的 break-even L=2.447 > 链式上界 2.444 ⇒ 永远赢不了"，据此判死；而 c=8 实测 **L=2.867、TPOT 8.323→6.810（−18.2%）**，判死被自己的实测推翻 | **接受率 p 随 batch 变化，不许跨构型外推**：任何上界只能在与它同构型（同 c、同 temperature、同 prompt 分布）下用实测 `p` 标定。**跨 c 外推必须显式写出"假设 p 不变"并把它列为可推翻项**，否则该上界不许用于判死 | §0.3.1 / P11.2 |

### 0.7.3 机械检查

`tools/lessons_check.py` 校验：①编号连续无重复；②每行三列非空；③落点指向的文档存在；④**同一现象不得对应两条规则**（出现即需合并）；⑤表格结构完整（标题、表头、列数、位置）。`--strict-refs` 为门禁用（裸中文注记不容忍）；日常用默认模式。

定义在代码里的那段也要能跑：`pytest tests/test_lessons_check.py`。

## 1. 分层与 import 边界


| 层 | 目录 | 允许 import | 禁止 |
|---|---|---|---|
| L1 声明 | `tileinfer/manifests/` | `contracts` | vLLM / vllm-ascend |
| L1 engine-free 辅助 | `tileinfer/models/` | `contracts`、标准库、torch（纯数学） | vLLM / vllm-ascend |
| L2 决策 | `tileinfer/resolve/` | `contracts`、`manifests`、`providers` 的声明 | 引擎、provider 实现 |
| L3 契约 | `tileinfer/contracts/` | 标准库 | 引擎、模型实现 |
| L4 Provider 声明/实现 | `tileinfer/providers/`（能力级 `capability/`、模型级 `models/`） | `contracts`、torch | vLLM / vllm-ascend |
| L5 Bridge / 模型 payload | `tileinfer/bridge/` | vLLM、vllm-ascend、providers、models | 被 L1–L4 import |
| R 可选研发 | `research/src/tileinfer/` | torch、生产包 | 生产代码反向 import |

硬规则：

- **只有 `tileinfer/bridge/` 可以 import vLLM / vllm-ascend。**
- 会 import vLLM 的模型类放在 `tileinfer/bridge/models/`，不要放回 `tileinfer/models/`。
- `tileinfer/models/` 只放 engine-free 的配置、布局、兼容和纯数学代码。
- **生产包不得 import `research/src/tileinfer/` 下的模块**（attention/kernels/serving/
  testing/metadata/plan/utils/DSV4.1/fused_moe_oot）。需要共享的实现放生产包，例如 A/B
  开关在 `tileinfer/providers/flags.py`；历史名字只允许通过 `tileinfer/__init__.py` 的
  懒加载 alias 暴露。`tests/test_layer_deps.py` 有两条守卫：AST 扫描和字符串 locator。
- research 发行版不得提供 `tileinfer/__init__.py`、`tileinfer/models/__init__.py`、
  `tileinfer/providers/__init__.py`，否则两个 wheel 会互相覆盖。
- 生产包不得读取或扫描仓库根 `research/`：生产代码里不出现指向 research 目录的环境变量、
  路径拼接或 `extend_path`。开发检出的 overlay 只允许在测试 `conftest.py` 里挂载。
- `legacy/v2/` 是历史归档，不新增功能、不新增测试、不 import。
- 新代码不得引入 `tileinfer.vllm` 路径。

## 2. 模型适配的唯一流程

```text
manifest 声明
  → 启动时读 checkpoint config 匹配声明（或部署期 plan build）
  → resolve.decide 生成完整 Plan，导出 TILEINFER_PLAN
  → bridge 在 ModelConfig 构造前完成 config/model/parser 注册
  → 按 Plan 安装 provider / 模型 / parser / 接入点
  → create_engine_config 返回后用最终 VllmConfig 复核
  → doctor / C1–C4 验证
```

决策默认发生在 `EngineArgs.create_model_config()`（模型已知、ModelConfig 未建），
`TILEINFER_PLAN` 显式指定时沿用部署期计划；两种路径都必须在 `create_engine_config`
之后复核架构、并行轴与声明上下文上限，不一致即拒绝启动。

模型事实只写在 manifest，不要写在 bridge、provider 或测试代码里。

### 2.1 Manifest 必须表达的事实

- `name` / `manifest_id` / `arch` / `model_type`；
- `num_layers` / `layer_types`；
- attention 几何、sliding window、RoPE 参数；
- `linear` / `state` / `mamba` / `moe` 等 mixer；
- 必需 capability；
- benchmark 样本；
- `model_impl` / `config_impl` / parser；
- `support`（SupportSpec）；
- `parallel`（已验证的并行轴）；
- `hooks`（需要的 CompatHook 名称）。

新增模型必须提供 `verify_manifest()` 能通过的 checkpoint 校验；没有真实 config 的模型只能算草案。

### 2.2 `model_impl`

- 模块必须提供 `register_config()` 和 `register_models()`；
- 只做注册，不写业务逻辑；
- 模型类放在 `bridge/models/<model>_model.py` 或 `bridge/models/<model>/model.py`；
- `model_impl` 为空表示模型由 vendor 提供。

### 2.3 `config_impl`

- 指向 `module:actor`，默认 actor 为 `register`；
- 在 `ModelConfig` 创建之前执行；
- 用于未知 `model_type`、嵌套 text/vision config、layer type / rope 规范化；
- 失败必须 fail closed，不允许带着未初始化 config 继续启动。

### 2.4 Parser

- `reasoning_parser` 是 CLI 名称；
- `reasoning_parser_impl` 是 `module:Class`；
- parser 注册属于 ModelAdapters，不要散落在模型文件里。

## 3. ModelAdapters：唯一模型注册流水线

文件：`tileinfer/bridge/model_adapters.py`

固定顺序：

```text
config adapter
  → model.register_config
  → model.register_models
  → parser.register
```

规则：

- 每一步返回 `InstallResult`；
- 任何一步失败，整个 adapters 结果为 `ok=False`；
- 结果缓存，`install()` 和 `model_table` seam 共用，不允许重复注册；
- actor 返回 `{"registered": False}` / `{"ok": False}` 必须视为失败；
- 新模型只实现 adapter 需要的 actor，不要自己写一套 import/异常处理循环。

## 4. Provider 统一注册表

文件：`tileinfer/providers/registry.py`

所有 provider 查询必须通过：

```text
find_provider(name)
providers_for(capability)
records_for(capability)
global_provider(capability)
route_providers(capability)
candidate_providers(capability)
```

禁止：

- 在 `decide`、`doctor`、`impl_table` 里各自拼表；
- 在 seam 里按 provider 名字写 `if name == "tileinfer.short_conv"`；
- 新增 provider 只加到某一张表而忘记 registry / plan / doctor。

实现只按能力分目录，模型关联写在声明里：

```text
capability/    providers/capability/moe.py、capability/state/{mamba2,short_conv}.py
candidates.py  candidate 声明（纯数据；当前是 Nemotron 的 Mamba2/MoE）
```

不要建 `providers/models/<family>/`：provider 是能力缺口或已验证性能替换的实现，同一个能力
可以被多个模型声明；按模型族分会制造大量一次性目录和重复实现，而且 registry 根本不会按模型
族查询。性能替换必须先以 `candidate` 过 C1–C4 和端到端配对 A/B，再升 `default`。
模型专属的运行时/适配在 `bridge/models/<arch>.py`，不在 provider 层。

四类来源仍然存在，但只由 registry 解释：

```text
vendor    providers/vendor.py
global    providers/global_.py
route_o   providers/catalog.py
candidate providers/candidates.py
```

## 5. Provider 声明规范

`ProviderSpec` 必须表达：

| 字段 | 规则 |
|---|---|
| `capability` | 来自封闭的 `Capability` 枚举 |
| `name` | 全局唯一，`tileinfer.*` |
| `impl` | 实际实现路径 |
| `covers` | 每个键都必须被决策匹配：`model_type` / `mixer` / `head_dim` / `num_heads` / `num_kv_heads` / `linear_*` / `state_kernel` / `mamba_conv_kernel` / `moe_*`；manifest 缺该事实时 fail closed，未知键构造即拒绝（见 [`extending.md`](extending.md) §3.0） |
| `status` | `default` 或 `candidate` |
| `priority` | 同一 capability 多条 default 时的确定性排序（高者先；同值按 name） |
| `scope` | `global` 或 `model` |
| `install_actions` | 一个或多个安装动作 |
| `parallel` | 已验证的并行轴 |
| `graphable` | 声明“形状上可图” |
| `graph_safe` | 实测图捕获/replay/无 host 同步 |
| `evidence_level` | `declared/candidate/cpu/device-c1..c4/verified` |
| `evidence` / `delete_when` | 必须有；没有删除条件的临时实现不允许合入 |

### 5.1 安装动作

新 provider 必须使用 `install_actions`：

```python
InstallAction("impl_bind", actor="module:function")
InstallAction("vendor_patch", hook="compat_hook_name")
InstallAction("model_call")
```

- `impl_bind`：把实现绑定到 vLLM 算子/方法表；
- `vendor_patch`：安装一个已在 `compat_hooks.py` 注册的 CompatHook；
- `model_call`：provider 由我们的模型实现内部消费，不安装到算子表。

`install` / `install_actor` 是旧兼容字段；新代码不要使用，也不要再增加 `PROVIDER_BINDERS` 之类的第二张表。

### 5.2 status / scope

- `status=candidate` 只能通过显式 bring-up 进入计划，计划必须保持 `servable=false`；
- `status=default` 才能在正常计划中被选中；
- 性能替换从 `candidate` 开始；只有 C1–C4 和同窗口端到端 A/B 正收益后才升 `default`，
  并填写 `measured_ratio` / `evidence`；没有证据就回退厂商；
- `scope=model` 只对声明了 `model_impl` 的模型生效；
- 不允许把模型作用域 provider 放进全局默认表；
- `providers/vendor.py` 的基线条目永不删除，`vendor_first` 必须始终可跑。

## 6. 安装结果与失败语义

所有安装动作统一返回 `tileinfer/bridge/results.py::InstallResult`：

```text
ok / installed / skipped / failed / detail
```

规则：

- 任何 failed 非空 → `ok=False`；
- 不允许“捕获异常后返回 registered=False，但外层仍报 OK”；
- `install()`、`model_table`、`impl_table`、config adapter、compat hook 使用同一结果类型；
- provider 依赖的 hook 被禁用时，必须 fail closed；
- 安装是幂等的；同一进程内重复执行不能重复注册或重复报错。

## 7. Plan 是唯一安装依据

`Plan` 必须记录：

- `selections`：每个 capability 的实现；
- `access_points`：粗粒度接入点；
- `mechanisms`：实际注入类别（config_adapter / model_register / parser_register / impl_bind / model_call / vendor_patch 等）；
- `hooks`：本次计划涉及的 CompatHook 名称；
- `parallel`：构建计划时的并行轴；
- `servable`：是否可部署。

规则：

- `install()` 只能按 Plan 安装，不能“按模型名猜”；
- `install()` 和 `doctor` 必须共用 `bridge/runtime_gate.py` 的版本/并行/provider 适用性检查；
- 单卡计划不得注入 TP/EP/DP/PP 运行；
- `support`、`mechanisms`、`hooks` 是审计元数据，不进入 plan id；`parallel` 和 `config_impl` 等部署事实进入 plan id。

## 8. 支持范围（SupportSpec）

`manifest.support` 必须是 `SupportSpec`，状态只允许：

```text
verified / partial / failed / not_applicable / not_implemented / not_verified
```

- `text` / `vision` / `audio` / `mtp` 用上述状态；
- `quant`、`tp`、`max_context_verified` 必须写实际验证值；
- 不允许把 C1 成功写成 `verified`；
- C2 未做、C3 未测、C4 未测必须分别标明。

## 9. 共享工具

### 9.1 WeightMapSpec

`tileinfer/bridge/weight_map.py`

新模型优先声明：

- `renames`；
- `stacked`（qkv / w13 / gate_up）；
- `skip_prefixes` / `skip_substrings`；
- `expert_remap`；
- `fp32_prefixes`。

不要在模型 `load_weights()` 里重复写遍历循环。

### 9.2 StateLayout

`tileinfer/models/state_layout.py`

- 逻辑 state shape、dtype、Ascend 页对齐、padded shape 必须从这里计算；
- 不允许每个模型自己复制 `_padded_state_len`；
- 图捕获安全更新由模型/provider 的 `graph_safe` 证据负责，不能只靠声明。

### 9.3 CompatHook

`tileinfer/bridge/compat_hooks.py`

每个兼容补丁必须声明：

```text
name / kind / target / installer
disable_env / delete_when / evidence
```

- `kind`：`rope_patch` / `platform_guard` / `monkeypatch` / `model_side_numeric_fix`；
- `disable_env` 必须可关闭；
- `delete_when` 必须写上游修复条件；
- 不允许无登记地 monkeypatch 全局对象。

## 10. 目录与命名约定

新模型建议使用：

```text
tileinfer/manifests/<model>.py
tileinfer/bridge/models/<model>.py          # register_config / register_models
tileinfer/bridge/models/<model>_model.py    # vLLM 模型，按需
tileinfer/models/<model>/config.py          # engine-free config/compat
tileinfer/models/<model>/state.py           # 可选纯数学
```

当前 Muse/LFM3/Nemotron 的布局尚未完全统一；新代码必须按上述目标布局，不再新增单文件混合 config/model/parser 的模式。

## 11. 新模型接入检查清单

- [ ] manifest 通过 `validate()`；
- [ ] `verify_manifest()` 与真实 `config.json` 一致；
- [ ] `model_impl` 的 actors 存在且幂等；
- [ ] `config_impl`（如需要）存在且失败 fail closed；
- [ ] provider 使用 registry + install_actions 声明；
- [ ] `Plan.mechanisms` / `Plan.hooks` 能解释所有实际注入；
- [ ] `SupportSpec` 写清 text/vision/mtp/quant/tp/context；
- [ ] C1 真权重通过；
- [ ] C2 有参考/top-5/容差；
- [ ] C3 图捕获和 fallback 计数；
- [ ] C4 有 TTFT/TPOT/吞吐和门禁；
- [ ] doctor PASS；
- [ ] 证据文档、plan id、README/status 更新。

## 12. 禁止事项

- 禁止在 bridge 里按模型名/provider 名写特例；
- 禁止 provider 没有 `evidence` 或 `delete_when`；
- 禁止把 vendor 已能正确提供的实现写成 provider；
- 禁止不同模块各自定义“安装成功”；
- 禁止 plan 外的注入（config adapter、vendor patch 必须可审计）；
- 禁止开发者本机路径进入跟踪文件；
- 禁止在 C2/C4 未闭合时宣称“支持”。

## 12.1 性能改动的设计契约

任何以“把某个阶段做快”为目标的改动（tiling 改写、核内重叠、融合、替换厂商算子、env 调参），
在设计评审前必须满足 [`perf_design_contract.md`](perf_design_contract.md) 的六条：

1. **证伪下界臂**：只改一个变量的退化版本必须先测出 ≥X% 的收益；
2. **成本模型来源**：数据点数、扫参时被一起改的量、自由系数个数；
3. **内部量边界实测**：`cbuf`/UB/流水/descriptor 上限禁止单点外推；
4. **区间判别**：带宽受限 / 延迟受限 / 占用受限，附判别实验与阈值；
5. **判据写死**：同 harness、多轮中位、go/no-go 三档，逐位门槛优先于性能；
6. **结论只有“死”或“活”**：未过判据的代码不得进产品码（默认关也算负债）。

违反任一条的设计会被打回，不进入实现。已判死的方向要写进状态文档，避免下一轮重走。

### 12.1.1 计时纪律：三类"假数字"必须自查（2026-12-10，各自都花掉过一整轮）

这三类错误都不会报错，只会让人得出"通过了/不通过"的相反结论。任何性能数字上报前逐条自查：

1. **准备工作算在计时区外**。例：把建表/索引预计算放在 `start` 之前，于是报出 0.57 ms/步，
   走真实路径后是 **负收益 0.5 ms/步**（[`moe_compact.md`](design/moe_compact.md) §3.17）。
2. **单发数含发射地板**。Ascend 上一条空核的单发也 **6.5–7 µs**；单节点 `NPUGraph` replay 另有
   约 **19 µs** 固定开销 ⇒ 一个节点一个图**测不出**图内成本，必须同一图内重复 N 次取
   `(T(N)-T(1))/(N-1)`，且两臂同口径（§3.13）。
3. **分项之和 ≠ 总量**。漏列算子（`cast`、`src copy_`）和忽略"链上调度间隙 + 路径开销"两层加价
   会让分项账差出 30 µs 而看起来自洽。

**纪律**：任何分项账必须**闭合到总量（差 <5%）**才允许用它做归因；两臂比较必须同 harness、
同几何、同计时边界；"含发射"与"图内"两种口径不得混用，也不得跨行相减。

另外两条同样会静默出错的口径事实：**profiled 绝对值偏高约 30%**，且重探针（带 CALLCHAIN）
的税是 **+2.7–2.8 ms/step**（ρ=1.135）而轻探针是 **+0.700 ms/step**（ρ=1.0605）⇒ 每份
profiled 结论都必须附 ρ；**跨 rank 不得求 kernel 和**，**「×1.3」不得逐核套用**。

## 12.2 测量双人制：任何测量都要「执行 / 校验」两步（2026-12-10 立）

**为什么立这条**：这一轮统计口径连错五次——集合通信重复行被求和（HCCL 31.66% 实为 18.56%）、
"厂商臂"其实跑的是我们（`TILEINFER_PLAN` 为空会被自动 build 成默认组合）、"逐位"其实是
A/A 重跑而非跨实现（`hc_mix` 与 CANN 从不逐位）、单发数含 6.5–7 µs 发射地板、分项和与总量
差 30 µs 却看起来自洽。**每一次都有一份"看起来很干净"的产物**，靠人眼看不出来。

**规则**：

1. **执行者不给自己出结论。** 子智能体（或后台 job）负责"跑"和"落原始产物"；
   **结论由主智能体下**，且主智能体必须用**独立于执行路径**的方法复核（重算、交叉校验、
   或对着源码/口径重读）。执行者可以写"我认为是 X"，但那个状态是 `PENDING`，不是结果。
2. **设计也要两步。** 方案设计由一个智能体出，**反方评审**由另一个出（专找"这个方案凭什么能
   赢"和"什么情况下会得出假赢"）。评审没写"我检查了哪几处"的设计，不算设计。
3. **产物必须可校验**：每次测量落一个 `RUN.json`（§12.2.1），校验器 `tools/verify_run.py`
   机械地过九道闸门（§12.2.2），任一 FAIL ⇒ 整轮 `INVALID`，不许"解释一下继续用"。
4. **校验器自己也要被校验**：`tools/verify_run.py --selftest` 必须能对**每一道闸门**造出一个
   坏样例并断言它真的报警。**一个不会失败的校验器等于没有校验器。**

### 12.2.1 `RUN.json` 契约

驱动脚本每臂落一个，字段缺失按 FAIL 处理（缺失就是"无法证明"，不是"默认通过"）：

```json
{
  "arm": "V1",
  "role": "vendor",                  // vendor | ours | probe
  "served_model": "qwen36",
  "cards": [1, 2],
  "started_at": "...", "ended_at": "...",
  "plan_id": null,                    // ours 臂必填
  "env": {"TILEINFER_V3": "0"},       // 从 /proc/<pid>/environ 实读，不是"我设了"
  "engine_pids": [123, 456],
  "log": {"tileinfer_lines": 0, "bridge_active_markers": 0},
  "metrics": {"hc_mix.ours_calls": 0},
  "workload": {"n_requests": 32, "prompt_tokens": [4106, ...], "completion_tokens": [128, ...],
               "nonce_prefix": true},
  "timings": {"tpot_ms": [12.2, ...], "ttft_ms": [...], "throughput_tok_s": 1090.6},
  "host": {"foreign_procs_during": [], "contended": false},
  "artifacts": {"trace": "...", "kernel_table": "...", "logprobs": "..."}
}
```

### 12.2.2 九道闸门（`tools/verify_run.py`）

| # | 闸门 | 抓的是哪次真实事故 |
|---|---|---|
| G1 出处完整 | `arm/role/served_model/cards/started_at` 齐全；`ours` 臂必须有 `plan_id` | 无 |
| G2 臂身份证据 | `vendor` 臂：每个 engine pid 的 env 有 `TILEINFER_V3=0` 且 `tileinfer_lines==0`；`ours` 臂：有 `plan_id` 且（若声明 hc_mix）`ours_calls>0` | "不设 PLAN 的厂商臂" |
| G3 两臂真的不同 | 每对比较的两臂，**生效签名必须不同**（plan_id 不同 或 V3 开关不同），否则 `INVALID` | 同上；A/A 冒充 A/B |
| G4 噪声地板 | 同臂重复对存在且 `max|Δ|` ≤ 阈值；没有重复对 ⇒ 噪声 `UNPROVEN` | 采样随机性冒充配置差异 |
| G5 跨实现 | "逐位/bitwise"结论必须来自**两个不同 role 的臂**，且 `max|Δ| == 0.0`（严格等于，不是 ≤tol） | `hc_mix` 的"A/A 逐位" |
| G6 负载可比 | 各臂 `prompt_tokens` 的中位数差 ≤10%、`completion_tokens` 一致、`nonce_prefix==true` | prefix cache 让第 2..N 请求跳过 prefill |
| G7 采样充分 | `n_requests` ≥ 声明值；`completion_tokens` 全等于设定值（否则被截断）；报 TPOT 的 p50/p95 与离散度 | 用 1 个请求冒充吞吐 |
| G8 闭合 | 若带 kernel 表：`Σ分项/总量` ∈ [0.95, 1.05]，且 `dup_ratio` 高时必须用 `--dedup` 口径 | 集合通信重复行 +41% |
| G9 无外部污染 | `host.foreign_procs_during` 为空；否则整轮打 `HOST_CONTENDED`，只能当趋势 | 泄漏的僵尸服务器污染别人的窗口 |

**G5 是最容易被绕过的一道**：它要求 `role` 不同。**任何"我们自己跑两次一样"都不能叫逐位。**

### 12.3 精度验收标准（业界通用口径，**不要求逐位**）

**这一节是硬规则，优先级高于任何个人偏好。**

**逐位一致不是验收标准，也不是"更严格的标准"。** 两个不同的实现（不同的归约顺序、
不同的 K 分块、不同的算子融合），即使是同一套数学，也几乎不可能逐位相同。业界换引擎、
换算子的验收口径是**统计等价**，不是比特等价。把逐位当门槛会导致一个严重后果：
**合格且更快的实现被否决，而否决的理由与用户真正在意的"精度有没有变差"无关。**

（教训：`hc_mix` 曾因"不逐位"被从默认配置里拿掉，而真正该问的问题是它的统计偏差是
多少、是否在业界口径内。这个错误持续了数天，代价是丢掉一条已验证快 20% 的路径。）

#### 12.2.9 一个文件只能有一个改动者（2026-12-10 事故）

同一晚两个 agent 同时改 `tileinfer/bridge/qwen4_hc.py`：一个在加"启动自证探针"，一个在修算子数值。
结果是探针递归、**任何 `auto` 配置都起不来**，而 CPU 侧 41/41 测试仍然全绿。

规则：

```
并行工作时，按**文件**划分所有权，不按"任务"划分。
所有权要写进任务下发文本里，并在交接时显式转让（"从现在起 X 归你，直到我说放"）。
```

**这条的教训不是"小心并发"，是"任务边界不是文件边界"。** 我按任务分了工，两个任务的落点却在同一个文件里，
于是"分工声明"本身成了一条"声明 ≠ 生效"。

#### 12.2.10 用桩替代 op 的测试看不见调用图

同一次事故里，41 条测试全部通过，但真实路径在第一次调用就递归崩溃。原因：CPU 桩直接应答，
根本不进入 `torch.ops` 调用，所以"op 内部又调 op"这件事在桩世界里不存在。

规则：

```
凡是"改动了某个 op 的调用链"的改动，必须有一条测试走真实调用路径
（或至少显式模拟重入），否则测试通过不能作为该改动安全的证据。
```

#### 12.2.11 全绿只在"整份跑"时才算数，而且要先确认环境（2026-12-11 补）

两件同源的事，都发生在 2026-12-11 凌晨：

**其一：把"环境没配好"误判成"测试有缺陷"。** 裸 shell 跑 `pytest tests/` 时，设备用例在
`torch.npu.set_device` 处抛 `aclInit, error code 1343225857`，我据此说"测试该 skip 却 ERROR"。
真相是**调用方没有 `source scripts/env-ascend102.sh`**——这件事仓库里早就写着
（`docs/notes/moe-dense-probe.md:273`、`docs/notes/hc-dot-occupancy.md:223`）。
source 之后同一批用例直接通过。**先排除仪器，再怀疑被测对象。**

**其二：逐个文件跑都过，整份跑有 5 条失败。** `test_qwen4_hc_combine_fuse_device.py` 与
`test_qwen4_hc_combine_dispatch.py` 单独跑 16/16、两两跑也全过，但放进整份套件里就红——
**这是顺序依赖（跨模块状态污染），不是被测代码错**。同类问题此前已记录过一条
（`tests/test_autostart.py` 之后跑 `test_qwen4_hc_combine_dispatch` 会红，从 `git archive HEAD` 可复现）。

规则：

```
1. 说"测试全绿"时，必须写清是怎么跑的（哪个解释器、source 了哪个 env、哪种选择器）。
2. 逐文件绿 ≠ 整套绿。声称"没有回归"要给出整份跑的失败清单，并逐条说明是否既有失败。
3. 既有失败的判定要用干净基线（git worktree at HEAD），不能靠记忆；
   若干净基线缺未跟踪的辅助模块而无法收集，就明写"未能建立基线"，不要含糊过去。
4. 凡是顺序依赖的失败，都是测试缺陷，不是产品缺陷——但**只有证明它在干净基线上同样出现**之后，
   才能这么归类。
```

#### 12.2.14 指纹只哈希"被 git 跟踪的文件"，所以 `git add` 本身就会让它变（2026-12-11 补）

实测：提交前树是脏的、测出来 `fingerprint=ad76d2e6…`；把 31 个文件 `git add -A` 并提交之后，
**同一份代码**再测变成 `6d5f6084…`。原因不是代码变了，是 `tools/code_fingerprint.sh` 用
`git ls-files` 取文件清单——**五个文件从"未跟踪"变成"已跟踪"**，就被纳入了哈希：

```
tests/test_qwen4_hc_mix_narrow_effective.py
tools/code_fingerprint.sh
tools/commit_hygiene.py
tools/git_hooks/pre-commit
tools/verify_run.py
```

**验证**：把脚本复制一份、在取完 `git ls-files` 之后把这五个路径滤掉，重跑得到
**`ad76d2e6…`，与提交前逐字相同（65 位全同）**；不滤则是 `6d5f6084…`。所以差异 100 % 来自清单，不是内容。

规则：

```
1. 跨提交比较指纹之前，先问"这期间有没有文件从 untracked 变成 tracked"。
   有 ⇒ 指纹不可直接比，要么用"滤掉新增文件"的复算证明内容未变，要么改用内容哈希（git hash-object 全树）。
2. 报告里写指纹，必须同时写 `git_head`（脚本已经输出），否则无法判断是"同一棵树"还是"同一批跟踪文件"。
3. 不要为了让指纹对上而在提交前后各测一次"证明没变"——**那证明的是清单没变，不是代码没变**。
```

**一句话**：指纹回答的是"这批被跟踪文件的内容是否相同"，**不是**"运行中的代码是否相同"。

#### 12.2.13 分析脚本"读不到输入"必须非零退出（2026-12-11 补）

实测事故：`analyze.py` 的 `load()` 读 `runs/<label>-<c>/RUN.json`，而采集脚本写的是
`arms/<label>/windows_<c>.json` —— **这个接口从来没存在过**。八个臂全部读不到，脚本把它们
逐个打印成 `skip ...`，然后 **`exit 0`** 结束，还写了一份"结论为空"的 `report.json`。

于是"没有结论"被伪装成"跑完了"。**这类失败比算错更危险**，因为它不留红色。

规则：

```
1. 分析脚本的前置条件（输入文件、必需字段、样本量）不满足 ⇒ **非零退出**，并打印缺了什么。
   "跳过某个样本"必须是显式参数（--allow-missing），默认不允许。
2. 判据脚本必须在**读到数据之后**才打印结论；读到的样本数要写进结果文件（n=... 每臂/每窗）。
3. 任何"结论为空/无结论"的报告，先区分三种原因：数据没有、数据不够、脚本没读到。三者不可互换。
4. 修法优先"把 loader 对齐到真实写出的文件"，而不是"让采集脚本去迎合分析脚本"——
   后者会让采集端多一个只为分析器存在的接口。
```

**自检口令**：一个分析脚本如果能在输入全缺的情况下返回 0，那它一定也会在输入错的时候返回 0。

#### 12.2.12 采集器会自己切文件，读它的时候必须问"我读全了吗"（2026-12-11 补）

msprof 把 `op_summary` 按 **1 000 000 行**切成 `slice_0`/`slice_1`。切窗脚本（包括仓库里的参考实现
`.work/qwen4/profile1211/window_split.py`）只读了 `rank0[0]`，于是**一个完整的窗口被读成"0 行"**——
看起来像"这段没采到"，其实是"我没读第二个文件"。

**危险之处不是它错，而是它错得像真的**：0 行会被解释成"这个 burst 没数据"，进而被排除出统计；
而排除是"有理由的"，所以没人再问。

规则：

```
1. 读采集器输出前，先确认它有没有分片（行数 / 文件数 / 清单文件），并断言
   "我消费的行数 == 采集器报告的行数"。
2. 任何"某窗口 0 行 / 某段时间没数据"的结论，必须先排除"读少了"，再谈"采少了"。
3. 参考实现也会错：`window_split.py` 的这个 `rank0[0]` 在短 trace（<1e6 行）上完全正确，
   所以它在过去几十次测量里从没暴露过——**只在长 trace 上出事**。
```

**判定既有数据是否被污染，用行数就够了**：厂商基准表来自 444 026 行的文件（<1e6），未切片，未受影响。

#### 12.3.0 先分清两种比较（2026-12-10 实测后修订）

**跨批形状的 token 级比较不能作为验收判据。** 证据：同一个纯厂商引擎、同一份配置、同一批 prompt，
只是把并发从 1 改成 8（batch 形状变了），**16 条里 11 条输出不同**，分歧点的 top-2 logprob 差最大到 1.5 nat
（`docs/notes/mtp-quality.md` §3.2）。也就是说：**如果拿"token 逐条相同"当标准，厂商会被自己判死。**

因此分两层：

```
同形状比较（同一 batch 形状、同一并发、同一 ISL）
    用途：诊断。判断某个改动是否改变数值。
    判据：token 级五项（12.3.1）。这一层要求严格，因为形状没变，差异只可能来自实现。

跨配置/跨实现验收（并发不同、核不同、引擎不同）
    用途：交付判定。
    判据：困惑度（PPL）相对差 ≤1%  +  任务准确率差 ≤1pp（12.3.2）
    理由：PPL 是词表分布层面的度量，对"哪一条序列被选中"不敏感；
          它正是量化/换引擎时业界用的口径。
```

**这一条不是放宽，是纠错**：原来的五条 token 级指标被误用到了不同批形状的比较上，
而那个比较连厂商自身都过不了。

#### 12.3.1 五条指标与阈值（`tools/verify_run.py` 的 `TOLERANCE_LIMITS` 同步）

| 指标 | 阈值 | 含义 | 为什么是这个数 |
|---|---|---|---|
| `max_abs_logprob` | **≤ 0.10 nats** | 两次运行都吐出的那些位置上，对数概率差的最大值 | 0.1 nat ≈ 概率比 1.1×，远小于采样温度带来的抖动 |
| `mean_kl` | **≤ 1e-2 nats/token** | 厂商分布到我们分布的平均 KL | 1e-2 是引擎里程碑对比里常用的上限 |
| `ppl_rel` | **≤ 1%** | 困惑度相对变化 | 任务指标通常 ±1pp 内视为噪声 |
| `top1_agreement` | **≥ 99.5%** | 每一步 argmax token 相同的比例 | 贪心解码下唯一直接对应"输出是否变"的量 |
| `greedy_match_rate` | **≥ 95%** | 整条序列完全相同的 prompt 比例 | 允许长尾处个别 token 抖动，但不允许成片改变 |

#### 12.3.2 记录要求（缺一条即判 FAIL）

一个精度声明必须**同时给出全部五项**。只报对自己有利的那一项，等同于造假——
`verify_run.py` 的 G5 在 `mode="tolerance"` 下会检查五键齐全，缺键直接 FAIL，
理由写的是"a numeric claim must state every criterion, not just the flattering one"。

#### 12.3.2 PPL 怎么测（可复现）

用 vLLM 的 `prompt_logprobs` 取**教师强制**下每个 prompt token 的 logprob（不是生成 token 的），
在**固定的、与评测无关的语料**上求 PPL：

```
语料：固定文件，≥30k token，混合中英/代码/数学（写入 corpus.sha256）
请求：prompt = 语料分片，max_tokens=1，prompt_logprobs=0（返回全部位置）
PPL  = exp(-mean(logprob))
判据：|PPL_ours - PPL_vendor| / PPL_vendor ≤ 1%
```

**为什么不用生成 token 的 logprob**：那会受"选了哪条路径"影响，正是 12.3.0 要避开的。

#### 12.3.3 三个层级分别怎么用

```
算子级  与 fp64 参考比相对误差；判据是"不比被替换的算子更差"，不是"与它逐位相同"
模型级  上面五条（用固定 prompt 集、固定采样参数、固定 OSL）
任务级  一组有确定答案的小基准，要求 |Δaccuracy| ≤ 1pp
```

**三层都过才叫"不丢精度"。** 任何一层不过，先定位再决定，而不是直接退役。

#### 12.3.4 逐位仍然有用，但只在一个场合

**诊断**：当两条路径本应相同（同一实现、同一配置重复跑）时，逐位相同是证明
"没有隐藏状态、没有非确定性"的最快手段。**它证明的是可复现性，不是精度。**

### 12.2.3 脚本层两条硬纪律（2026-12-10 各付过一次代价）

1. **`local` 不许在同一条语句里引用刚声明的变量**。bash 会先把整条命令的**所有 word 展开完**，
   再执行 `local` 这个 builtin，所以

   ```bash
   local dir=$ARMS/$label pidfile=$BASE/$label.pid log=$dir/serve.log   # WRONG
   local dir=$ARMS/$label                                              # right
   local pidfile=$BASE/$label.pid log=$dir/serve.log
   ```

   第二行里的 `$dir` 用的是旧值（未定义），在 `set -u` 下直接
   `line 146: dir: unbound variable` —— 2026-12-10 19:58 的 7 臂脚本就是这样在**起服 1 秒后**
   崩掉的，白占了一次独占窗口。

2. **测量脚本的失败路径必须 `trap cleanup EXIT INT TERM` 停本臂服务并清 pidfile**，且
   **断言只许引用确实拿得到的证据**：
   - `logger.info("... disabled by TILEINFER_V3")` 打不到 vLLM 的 serve log（没接 handler），
     所以"厂商臂纯净"不能靠那行日志，要靠 `/proc/<pid>/environ` 实读 + `[tileinfer]` 行数 = 0；
   - `kill -KILL -$pgid` 在进程已退出时返回非零，若脚本带 `set -e` 会在 `rm -f $pidfile` **之前**
     中断，正好留下别人下一次会撞上的 pidfile ⇒ 一律写成 `kill ... || true`。

   2026-12-10 19:24 泄漏的 72.7 GB × 2 进程组，起因就是只有 `return 1`、没有 trap。

3. **「在测试输入上没产生差异」不构成排除**。阴性结果只有在**输入能激活该机制**时才算证据：
   合成张量/小值域常常落在两个实现相同的区间里，此时 0 差异说明的是输入没有区分力，不是实现等价。
   同一天实测：`hc_mix` 重建里 `rstd_chunk`、三个 `sigmoid` 写法在合成输入上**一个元素都不差**，
   在真实 `H=8192` 值域上是候选主嫌。判据必须是**在真实 dump 上产生差异**。
   推论：搜索类实验要**留出验证**（不同 prompt、不同形状、不调参）；只在一条输入上成立的组合
   就是过拟合——同日自测里"只在 A 上逐位"的组合在 B 上差 1 个元素，把 B 放进验收条件后
   剩下的组合才泛化到第三次抽样。

## 13. 验证命令

CPU 契约测试：

```bash
python -m pytest tests/test_p0_adaptation.py tests/test_p1_adaptation.py \
  tests/test_p2_architecture.py tests/test_v3_contracts.py \
  tests/test_v3_impl_table.py tests/test_plan.py tests/test_parallel.py \
  tests/test_manifest_checkpoint_verifier.py -q -m 'not npu and not tilelang'
```

设备测试：按 `verification-matrix.md` 跑 C1–C4；Muse/LFM3/Nemotron 的 C1 必须使用真实权重和对应 transformers/CANN 环境。
