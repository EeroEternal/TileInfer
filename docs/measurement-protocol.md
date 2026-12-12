# 测量协议（P1–P10）：任何数字离开主 agent 之前必须全部满足

> 立此文档的直接原因：2026-12-11 的四臂 e2e 表按**顺序**测量（V→VM→H2→M2，跨 4 小时），
> 其中 "厂商+MTP" 臂的 `speculative_config=None`（MTP 从未生效），却比配置相同的 V 臂慢 19.9–44.2 %。
> 该差值不是效应，是**机器漂移**。表因此作废，而我曾把它当结论汇报。

## P1 身份断言（缺一即废）

每个测量实例启动后，必须从服务日志解析并记录：

| 字段 | 来源 | 断言 |
|---|---|---|
| `speculative_config` | `[core.py] Initializing a V1 LLM engine … speculative_config=…` | 与臂意图一致；`None` 不等于"默认开" |
| `[tileinfer]` 行数 | 服务日志 | `vendor` 臂必须 **0 行**；`ours` 臂必须有 `features …` 行 |
| **plan 文件本身**：`sha256` + `plan_id` + selection 数 | `sha256sum <plan>`；plan JSON 的 `plan_id` 与 `len(selections)` | 三者都与臂意图一致（规范值：`plan_id=9126628fda14f7e5`、**10** 个 selection、无 `spec.mtp`）；**不能只信日志里解析出的 `plan_id`**——共享文件可以在起服前被邻居换掉 |
| `plan_id` | `[tileinfer] plan: … plan_id=` | 与臂意图一致（日志口径仍要记，与上面的文件断言互为交叉验证） |
| `max_num_seqs` | 服务日志 `config:` 行 / 引擎 args | 与臂意图一致 |
| `max_num_batched_tokens`、`enable_chunked_prefill` | `Chunked prefill is enabled with max_num_batched_tokens=…` 与 `config:` 行 | 与臂意图一致；本机默认 **8192 / True / 256**（依次 `max_num_batched_tokens` / `enable_chunked_prefill` / `max_num_seqs`），chunking 会改变我们测的**每一个 prefill M** |
| `hc_mix` 模式 | `features hc_mix=installed(mode=…)` | 与臂意图一致 |

断言失败 ⇒ 该实例**丢弃**，并在报告里写"实例 N 断言失败（字段/实际值/期望值）"，**不得**进入统计。

**为什么补这三项（2026-12-11 15:5x）**：plan 文件是**共享路径**，邻居可以随时重建它——
`.work/qwen4/design/raw/serve.plan.json` 当天 15:44 被并发 agent 改成 `9126628fda14f7e5`（10 个
selection），15:49 又改成 `18979da5a6b96f9d`（11 个，多出 `spec.mtp`）；而 `start_qwen4.sh:53` 在
`TILEINFER_PLAN` 为空时正回退到该路径 ⇒ 只看日志里的 `plan_id` 不足以发现"跑的不是自己的计划"。
同理，`max_num_seqs` / `max_num_batched_tokens` / `enable_chunked_prefill` 决定 batch 与 prefill 切块
（chunking 打开时同一个 prefill 形状会被切成多个 M），邻居改配置或换默认值，读数就不再可比。
**任何臂，其解析值（含 plan 文件 `sha256`/`plan_id`/selection 数）与臂意图不一致 ⇒ 该实例丢弃**，
按上一段的格式记录，不得进入统计；跑数前先 `bash .work/qwen4/design/raw/assert_plan.sh <plan>`。

## P2 交错 + 轮转（跨时间比较一律禁止）

- 同一会话内臂必须**交替**：`A → B → A → B …`，禁止整块跑完一个臂再跑另一个。
- ≥3 个轮转；每格 ≥3 次重复。
- 只报**配对差**（同轮次内 B−A），再取配对差的中位数、极差、符号检验；禁止报全会话跨臂均值。

## P3 噪声地板（A/A 对照）

每次交错测量必须包含**配置完全相同**的 A/A 对照，且它必须**逐轮邻近**：每轮
`A→B` 之后紧跟一对 `A→A`（或把该轮的两次 A 当作本轮的 A/A），门限取**同一轮**的 A/A 差。
**任何小于本 cell 该轮 A/A 差的效应判为"统计不可区分"，不得写成提升或退化。**

> 2026-12-11 15:0x 的教训（`docs/topics/decisions.md` §4–§5；原 `docs/notes/interleaved_ab_20261211.md` §8.2，已归档）：只在 session 末尾放一对
> A/A，而那一对恰好落在主机被外部租户占满之后，门限被抬到 **1.663 ms（+14.4 %）**，比 c=1 的效应
> 1.604 ms 还大 ⇒ 四轮 4/4 同向也判 INDISTINGUISHABLE。A/A 量的是**邻近漂移**，不是整场漂移；
> 门限必须与效应同时段。report 里必须写清 `d_AA` 来自哪个实例、与配对实例相隔多久、loadavg 各是多少。

## P4 profiler 口径

- msprof 把每次集合通信写两遍（`AI_CPU` 行 + `HcclLaunchAicpuKernel_N/A_<i>_1`，stream `N/A`）。
  去重键必须是 `(start,dur)` 且保留非 `N/A` owner；`(name,start,dur)` 抓不到。
- 禁止跨 rank 求 kernel 和。
- profiled 绝对值偏高（本机实测 ×1.23 vendor / ×1.46 ours）⇒ 只比同臂内占比与逐核均值。
- 任一臂的 Σkernel 超过它自己的未插桩墙钟时，该臂 profile 只能当**相对**证据。

## P5 结论标签（每个数字必须带一个）

- **VERIFIED**：P1 通过 + P2 交错配对 + P3 对照 + 产物路径 + 可复现命令。五项齐才算。
- **PROVISIONAL**：缺 P2 或 P3。只能写"待交错复测"，不得写"提升/更快/更慢"。
- **RETRACTED**：已推翻。必须写明推翻证据，并保留在账本里不删。

## P6 无路径不报价

任何数字必须附：产物路径（JSON/CSV 绝对路径）、生成该产物的命令、臂身份四元组。
给不出路径的数字，**不写进任何汇报**。

## P7 场景有效性（2026-12-11 立：投机解码必须用自然文本 prompt）

本仓库所有 decode 基准默认发**随机 token id** 作 prompt（`.work/qwen4/profile/client.py` 的
`prompt_ids(n_in, seed)`，greedy + `ignore_eos`）。这对吞吐测量无害，但对**带 draft 的臂**
（`spec.mtp`）是无效场景：draft 无法预测随机噪声的后继，接受率会塌到 64–87 %
（实测 `.work/qwen4/interleave_1211/logs/serve_p2r1_M2.log:541`：Mean acceptance length 1.64、
acceptance 64.4 %；同实例后段 87.1 %），而历史自然文本试验是 94–100 %（`docs/notes/mtp-trial.md`）。

**规则**：任何 `spec.mtp`（或将来任何投机/草稿解码）臂的测量，prompt 必须来自**自然文本语料**，
且必须同时报告 `Mean acceptance length` 与 `Avg Draft acceptance rate`（服务日志 `metrics.py:120` 行）；
用随机 id 跑出来的 MTP 数字只能标 **PROVISIONAL**，不得写成"MTP 无收益/有收益"。
自然文本 prompt 集与客户端：`.work/qwen4/prompts/{real_text_1024.json,window_text.py}`。

## P8 调度参数口径（**提案**，待用户确认；不改变任何现有测量）

> 状态：**提案（待用户确认，不改变任何现有测量）**。用户点头之前，本节只约束"怎么写"，不改变任何
> runner 的默认值——`driver.sh` 等仍按 P1 记录实际值。

`max_num_seqs` / `max_num_batched_tokens` / `enable_chunked_prefill` 是**形状定义**，不是调优旋钮：

- **chunked prefill 决定我们测的 prefill M**：本机 `max_num_batched_tokens=8192` 且 chunking 开 ⇒ 一次
  c=16 × isl=1024 的 prefill（16384 token）会被切成**两个 chunk**（8192 + 8192）；"16×1024" 这个形状
  从未作为单批存在过，量到的 M 是 8192。
- **`max_num_seqs` 限定 decode 的 T 分布**：超过它的请求排队，量到的 T 只是"被准入的那一段"；它同时
  决定 graph-capture 的 size 列表（本机 `max_num_seqs=256`、`max_cudagraph_capture_size=512`），换它
  等于换捕获形状，不只是换排队上限。

**两个命名 profile**（每张表必须写明用的是哪一个，禁止混列）：

| profile | 参数 | 用途 |
|---|---|---|
| `serving` | 本机现状 / 生产默认：`max_num_seqs=256`、`max_num_batched_tokens=8192`、`enable_chunked_prefill=True` | 与生产、与厂商可比；端到端结论只用它 |
| `clean` | `max_num_seqs=c`、`max_num_batched_tokens ≥ c*isl`、`enable_chunked_prefill=False` | 内核级比值与形状 gate 验证；**绝不能**与 `serving` 的数字同列比较 |

`clean` 的意图是把一个 cell 变成"单批、无切块、T=c"，让 kernel ratio 与形状判据可解释；代价是它不
代表生产，所以只用于内核层对照。

**历史数据全部是 `serving`**：本仓库迄今所有数字（含 registry 的 kernel 比值与端到端表）都在
`serving`（或未声明 ⇒ 按 `serving` 记）下测得。任何 `clean` 表**必须重新测量**，不得由 `serving`
数字推导或折算；反过来，`serving` 的结论也不因 `clean` 存在而失效，只是不能混着引用。

**最该先做的实验（比调参重要）**：固定 c（建议 c=8/16、isl=1024），只把 `max_num_batched_tokens`
从 **8192 → 16384**（chunking 仍开），看**是否有任何 prefill 侧结论翻转**（TTFT 的 chunk 边界、`g2.prefill`
/ `hc_combine` prefill 的比值、形状 gate 的 `≤1.05`）。若有翻转，则此前每条 prefill 结论都带一个
**未声明的前提**，必须在引用处补写该前提；这个实验也给出"翻不翻"的上界，成本远低于给每个形状重跑。

**行业口径（3 行）**：跨实验室没有统一的 `max_num_seqs` / `max_num_batched_tokens` 标准值；可接受的
做法是 **固定 + 披露 + 各臂完全一致**。延迟类测试倾向于把 batch 压到最小，吞吐类测试让它饱和，
MLPerf 则固定整套 SUT 配置并公开披露。因此本节不规定"正确值"，只规定"必须声明并全臂一致"。

## P9 生效性检查（flip effectiveness）

**与 P1 并列，不是可选项**：P1 证明"计划装上了"，P9 证明"它真的跑了"。任何用来支撑**默认开**的测量，
必须同时记录该载体**自己的触发计数**（`tl_calls` / `tl_fired`，缺块就是缺陷）和它实际看到的**形状直方图**
（`T` / `rows` 及其键数与计数），报告必须按臂写出**触发率**（`tl_fired / tl_calls`）；触发率为 0 或
未记录的臂，其收益数字只能标 PROVISIONAL，且**不得**作为默认开的依据——"翻转了"与"生效了"是两个
断言，只有 P9 能回答后者。详见 `docs/development-rules.md` §0.3。

## P10 加和性检查（additivity）

**一批改动（1 笔或 N 笔）在写"合起来多少"之前，必须同时报四件事**：(a) 每一笔自己的实测/推导收益与**证据档**（【实测】/【推导】/【未测】，协议 P5）；(b) 它们的**算术和**；(c) 该批次的**实测端到端** Δ（同进程、交错，且过了 P2 的配对与 P3 的 A/A 门限）；(d) 当 **(c) 与 (b) 相差超过噪声底**（P3 的 `d_AA`，c=1 本机 ≈0.02 ms）时，给出差异解释（共享关键路径、同一段发射、同一段权重流、测量窗交叉）。**没有 (c) 就只能写"算术和 X，未测加和"，不许写"合计 X"/"相加得 X"**——四笔各 0.019–0.193 的小改动合成 0.30 是算术断言，"测得 0.30"是另一个断言。参照：`combine→down` 0.193 + 删死 `rstd` 写 0.043–0.047 + G2 前缀融合 0.019–0.021 + 重算→缓存 ≤0.04 ≈ **0.30 ms/步（c=1 TPOT 9.42 ms 的 3.2 %）**，每笔都低于立项判据 0.45（`docs/development-rules.md` §0.3.1），按落地判据它们是一批；这一批的 (c)(d) 必须在合批后补测，并写回 `docs/optimization-registry.md` §2.19 的累计表。

**每一行还必须写出该行的基准**——`before` 值 + 出处，或分母（`ratio = X / Y` 里的 `Y`）——用与 `docs/development-rules.md` §0.3.1「派生数字必须写明基准」相同的显式形式，因为各行的基准不同时，它们的"算术和"没有意义。

## P11 仪器匹配（2026-12-12 立：先证明仪器测得到，再相信它测的数）

**任何"这个指标测不出来 / 这个镜像不支持"的结论，必须先给出一次成功采集的尝试，否则不许写进结论。** 本轮两次栽在这一条上，形态相同、方向相反。

### 11.1 采集算子级设备时间：坑在模式，不在二进制

| 命令 | 产物 | 实测 |
|---|---|---|
| `msprof --export=on --output=<含 PROF_* 的 rank 目录>` | ✅ `mindstudio_profiler_output/op_summary_*.csv` | 465,759 行 / 147 MB / **45 s**（P253 镜像自带）；**148 s**（CANN 9.3.0 的 msprof，也能出表，只是慢 3×） |
| `msprof --analyze=on --output=<同目录>` | ❌ **零算子 CSV**：只有 `device_0/data/*.slice_N`、`host/data/*`、`mindstudio_profiler_log/` | 40 s |

**判据**：采集后必须断言 `mindstudio_profiler_output/op_summary_*.csv` 存在且**行数 > 0**，否则 **fail 并重采**。**不许拿空表继续往下算**——本轮 `parse_traces.py` 产出 `ops={}` 之后流程仍继续，导致整轮判据无设备时间支撑。

**归因写法**：结论里要区分的是「模式用错」与「镜像不支持」，两者症状不同（前者换模式即成功，后者换什么都没用），**在只有一次失败尝试时不得归因为后者**。

### 11.2 指标与执行单元必须匹配

**分母对应的单元必须真实存在于该行所在的执行单元上。** `AI_CPU` 是片上 ARM 核群，没有矩阵单元、向量单元与内存搬运引擎（MTE2）——用 HBM 峰值带宽或 cube 占用率作分母与它的工作没有物理关系。此类行必须标注 `n/a` **并给出整句说明**（做什么 / 为什么该分母无关 / 为什么不在关键路径上），**禁止只写 `n/a`**。

### 11.3 仪器时间分辨率必须小于被测对象

**单次 `Event` 空转间隔本机实测 8.09 µs**，因此 3–20 µs 级的核**禁止逐次计时**；必须用 NPUGraph 背靠背重放并报 p05/p50/p95。同理，一个 Node 的发射地板约 **2.44 µs**（`t = 2.44 + 0.729·MB + 0.0472·block`，R²=0.99995），**把小于地板的差额当成"可优化空间"是仪器误读**。

### 11.4 两个数相减前必须同基准

`Σbusy − TPOT = 3.421 ms` 这类减法只有在**同一个窗口、同一种插桩状态**下才有意义。本轮曾把"插桩窗口的每步均值"与"未插桩 TPOT"相减并称其为"重叠量"，实际两者相差 4.35 ms/步的 host 税。**正确做法**：同一窗口内用 `Task Start Time` / `Task Duration` 算**区间并集**，并集才是墙钟占用；跨基准的差只能叫"残差"，不能赋予物理含义。

## P12 实例间必须等设备真正释放（2026-12-12 立：进程退出 ≠ 设备释放）

**同一个卡上连续起第二个引擎之前，必须通过 settle 门，否则数据会被静默污染成"看起来能算的数"。**

本轮实证（MTP 臂，同一套配置）：

| 起服方式 | TPOT p50 | 现象 |
|---|---:|---|
| 上一个实例结束后 **12 s** 就起 | **9.750** | 整步慢 4.7% |
| 通过 settle 门后起 | **9.312** | 与项目监测基线 9.314 差 **0.02%** |

**机制**：引擎进程退出≠设备内存已释放。6–12 s 内起新引擎会落在半释放的 device memory 上；`journalctl -k` 可见 `[ascend][trs_drv][trs_logic_cq_show] stranded cqe` 转储，serve.log **没有任何 Python traceback**，表现为**设备级挂死而非 OOM**。

**settle 门的定义（三条同时满足才允许 start）**：
1. 目标卡上**无任何进程**；
2. 该卡 HBM 占用 **≤ 6 GB**；
3. 上述状态**连续保持 12 s**。

最长等待 300 s；**等不到就报错，不许硬起**。每次 settle 的等待时长必须打印进日志。

**两条配套的仪器纪律**：

1. **身份断言必须在实例存活期间做，并落盘快照**。进程死后 `/proc/<pid>/cmdline` 读空，会让 `max_num_seqs` 之类的字段全变成 `None`，**把"进程已死"误报成"配置漂移"**。正确做法：start 之后立刻把 `cmdline` 快照写入 record，事后解析用快照兜底，并标 `argv_source=snapshot`。
2. **死亡检测**：每个 phase 之后 ping `/health`；死了就记 `crashed_at=<phase>` 与 `crash_log_tail`，实例标 `partial`——**已测数据保留但不进结论**。

**与 P2 的关系**：settle 门不替代交错轮转。交错仍执行（`A→B→A→B`），但**每一臂的每一次起服都要单独过 settle 门**；否则"同轮配对"里的某一臂会带着另一臂的污染。

## P13 设备排队：抢占与暂停保位（2026-12-12 立）

**为什么有这一节**：一天内发生两次排队事故。①低优先级作业**已持有卡**却继续起自己的下一个 phase，队头空等 8 分钟，最后靠人肉 `kill` 解决；②队头为修脚本**临时离队**，`_queue_is_head` 立刻对低优先级返回真，位置被占。**根因相同：队列只有"在队/不在队"两种状态，只防抢锁，不防已持有者，也不保留位置。**

### 13.1 三条命令

```bash
PY=.work/qwen4/venv/bin/python
# 持有者在每个 phase 之间问一次：rc 0=继续，rc 2=必须让出，rc 3=漏了 --job（用法错误）
$PY tools/device_lane.py --check-preempt --job <作业名> --priority <优先级>
# 让出：删自己那行队列记录 + 删 preempt 标记
$PY tools/device_lane.py --release --job <作业名>
# 暂停保位 / 原序号复位（位置仍是原来的 (priority, seq)，不是插队尾）
$PY tools/device_lane.py --pause  --job <作业名>
$PY tools/device_lane.py --resume --job <作业名>
```

**`--release` 不释放文件锁**：POSIX 记录锁归 lane 进程所有，子脚本无法跨进程解锁。它做的是删自己的队列行 + 删 preempt 标记，**锁随 lane 进程退出自然释放**，等待者下一轮 poll 即可拿到。

### 13.2 接入位置（多 phase 作业照抄）

插在 **phase N 收尾之后、phase N+1 起 server 之前**；多 phase 作业按 phase 循环：

```bash
PD=.work/qwen4/venv/bin/python
if ! $PD --check-preempt --job <作业名> --priority <优先级>; then   # rc=2：必须让出
  $PD --release --job <作业名>                                     # 删队列行 + 删标记
  exit 0                                                           # 子进程退出 → lane 退出 → 卡释放
fi
```

### 13.3 纪律

**任何"我要离开队列去修东西"的动作，都必须先 `--pause`（不丢位置），修完 `--resume`。直接退出队列就是弃权**——这已经造成过一次位置被占。

### 13.4 自检与 L22 落地

改动排队逻辑后必须跑并报三行，**不许只报总数**：

```bash
# 仓库 addopts 已带 -q；不要再加 -q（-q + -q = -qq，会把 "39 passed" 那行一起吞掉）
.work/qwen4/venv/bin/python -m pytest tests/test_device_lane_preempt.py tests/test_device_queue_check.py
```

```
tests/test_device_lane_preempt.py  → A 组抢占 16 + B 组暂停 6 = 22 passed
tests/test_device_queue_check.py   → 17 passed
合计 39 passed
```

**未被任何调用点接入的门视为不存在**（规则 L22）。验证接入完成必须看到四步：**标记被写 → 持有者 `--check-preempt` 返回 2 → 作业退出 → 卡释放**，缺一不算。
