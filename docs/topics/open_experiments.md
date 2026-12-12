# 上卡执行手册：九个已预注册候选、互斥账、fail-closed 守卫

> 本文件**不含任何设备读数**。表里每个 ms/步都是**上界**（`docs/development-rules.md` §0.3.1 立项口径）；分母除注明外 = c=1 TPOT **9.42 ms**。
> **判据纪律**：`判决` 列是**原文照抄**（`……` 只作节略，一个阈值都没改），**不得在测量后用另一句话替换**；表里没有的判据就是没有（§9）。
> **取卡**：一律先过 `tools/device_lane.py`（按实测空闲 HBM 选卡并持锁），**不要**裸写 `ASCEND_RT_VISIBLE_DEVICES=`；前后各存一次 `npu-smi info`。
> **状态词**：`可跑` = 现有脚本 + 开关就能产出可判决的数；`缺件` = 缺 runner/实现/开关，**不能**产出可判决的数（≠ 不能手工取证）。
> **自检**：`python tools/device_queue_check.py`（CPU，rc 非零 = 本文件被改坏：表找不到 / 文档链接失效 / 判据丢阈值 / 命令不再是命令 / 结果表缺行）。

## §1 排序表（按"杀掉一族的成本"从低到高；缺件行按"解开后该排哪"定位）

| # | 实验 | 卡 | 墙钟 | 命令 | 采集 | 判决（原文照抄） | 文档 | 状态 |
|---|---|---|---|---|---|---|---|---|
| 0 | `ELEM` 元素核碎片（33 名 / 333 次/步） | **0**（归档 trace） | ~20 min | 缺件：无 runner；现成的只有 `.work/qwen4/vs_vendor/json/dedup_ours_w0_decode.csv` 的复算片段（按 kernel 名 × Input Shapes 分组后 `Σdur ÷ 127`） | 每个元素核名 × 次数 × µs/次，以及"零填之后是否被全覆写" | 【非预注册】「上界 0.59，可机械验证 ≥0.13，余下逐名查消费者」 | [step_ledger.md](step_ledger.md) | 缺件 |
| 1 | `ER2-1` HCCL 展开引擎（先 `AIV_ONLY` 冒烟） | 2（TP=2，`--exclude 1,2`） | 3 min 冒烟 + 20 min 六臂 | `.work/comm_v2_probe/lane.sh /tmp/er21.log bash -c '…'` → §4.1 的七臂循环，驱动 `.work/comm_v2_probe/bench_hccl.py` | 每臂 r0/r1 log 的 `graph81_us_per_call`、`steady_us_per_call`、`w1_mismatch_of_200`；HCCL 日志 `algName[...] opExpansionMode[...]`；npu-smi 前后 | 「令 `r = p50_graph81(臂) / p50_graph81(A0)`……`r ≤ 0.50` ⇒ **立项**；`0.50 < r ≤ 0.75` ⇒ 条件立项，整步 p50 收益 **≥0.25 ms/步**才落；`r > 0.75` 或日志 `algName` 仍是 `Aicpu…` ⇒ 该臂关闭；任一臂出现 `vector core exception` / 507035 ⇒ 该臂**立即判死、不重试**」 | [comm.md](comm.md) | 可跑 |
| 2 | `G5` T=1 点路径是否本来就逐位（兼 G1） | 1 | 10 min | `.work/qwen4/venv/bin/python /home/userlist/zxs/hc_mix_t1_validate.py --mode check`（先 `--dry-run`，CPU） | `out`/`injection` 三 seed 的 `torch.equal`；`xn`/`lr`/`inj` ULP 直方图；`tl_vec/triton_vec` 比值与每次省 µs | 「**G5 更便宜的出口**：若 `tl_dot` 在 T=1 本来就逐位 ⇒ `MIN_T = 1`、删掉本移植，**优先于** G1–G4」「**G3 性能**：`tl_vec/triton_vec ≤ 0.92` **且** 每次省 **≥ 1.75 µs**」 | [hc_chain.md](hc_chain.md) | 可跑 |
| 3 | `C1` `xn`/`inj` 前移进 combine（先 R1 字节假设） | 1 | 15 min | `.work/qwen4/venv/bin/python .work/qwen4/design/raw/E1_hc_decode.py --mode probe` 与 `--mode main --programs-list 16,32` | `down_ablation_progs32.gate_{on,off}_BK2048` 的 µs；`sweep.16` / `sweep.32` 的 µs 与 GB/s | 「**R1 C1**：`A0−A1 ≥ 1.6 µs/site`（= 字节隐含值 2.74 µs 的 58 %）⇒ 重读**不是** L2 免费，C1 实现……；`A0−A1 ≤ 0.5 µs/site` ⇒ C1/C2/C7/C8 **全族杀**，转 §6」 | [hc_chain.md](hc_chain.md) | 可跑 |
| 4 | `G2s` 每层 256 组标量走步 `s`（G2 的 2× 不确定度就在这里） | 1 | 10 min | `.work/qwen4/venv/bin/python tools/moe_group_scaling.py --dist-batch 16 --iters 200 --json .work/qwen4/moe_e0/moe_e0_s.json`（先 `--selftest` 纯 CPU） | `s`（µs/组）、`p`、CI、实测 `t(256)−t(32)`，以及 CONTROL-K / CONTROL-V 两臂 | 「HOLDS `s in [0.07, 0.11] us/group` AND `p in [2.0, 5.0] us` -> "scalar time is ~G" is confirmed……; SLOPE-0 `s < 0.02 us/group` -> the mechanism is wrong……; PARTIAL anything else: record the measured `s`, the CI and the actual `t(256)-t(32)` delta」 | [moe.md](moe.md) | 可跑 |
| 5 | `C0` combine→down 尾声折叠 A/B | 1 | 25 min（协议本身 ≈154 min 起服，见 §7-5 已解一半） | 缺件：无 runner；须按 `hc_chain.md` §7 骨架落 `.work/qwen4/hc_round2/e_hc2.py` 的 A2 臂（换臂已由 `tileinfer/providers/ab_override.py` 解决：一次启动 + 11 轮换臂） | `fold_calls`/`fold_fired`/`fold_materialized`；`_combine_final` 是否从 `kernel_details.csv` 消失；`_hc_down` 调用/步与自时长；`d_AA` | 「1. 实测 **Δ ≥ 0.10 ms/步**（on 比 off 快；符号以 on−off 计）；2. 每轮 **A/A 噪声 `d_AA` ≤ 0.02 ms/步**（超过则该轮作废；有效轮 < 9 则整轮重跑）」；证伪「若折叠内核**自身**时长比不折叠的 `_hc_down` 增长 **> 2.41 µs**……判 NO-GO」 | [hc_chain.md](hc_chain.md) | 缺件 |
| 6 | `G2` 紧凑专家缓存 C=32（MoE） | 1 | 25 min | `TILEINFER_QWEN4_MOE_SLOT_CACHE=32 EXTRA_VLLM_ARGS="--max-num-seqs=1" PORT=18441 bash start_qwen4.sh` → `tools/ab_client.py --concurrency 1` → `bash stop_qwen4.sh`（开关与 dump 已落：`tileinfer/bridge/qwen4_moe_slot_cache.py:45`、`providers/capability/moe_slot_cache.py`） | 逐层命中率均值、`ours_calls == calls`、缓存 GiB、图内 `(T(20)−T(1))/19`、每层 `h` 分布 | 「**主判据**：图内 `(T(20)−T(1))/19`，c=1，40 层。**净 ≥0.45 ms/步 ⇒ 立项**；0.05–0.45 且逐位 ⇒ 按**落地判据**合……；**<0.05 ⇒ 关闭本路线**」 | [moe.md](moe.md) | 可跑 |
| 7 | `TL-plain` c=8 / c=16 的 `tl_calls`/`tl_fired` dump | 2（TP=2） | 2 × 12 min | `EXTRA_VLLM_ARGS="--max-num-seqs=$C" PORT=18441 TILEINFER_METRICS_PATH=/tmp/m_c$C.json bash start_qwen4.sh` → `ab_client.py --concurrency $C` → `bash stop_qwen4.sh`（§4.4） | `/tmp/m_c8.json`、`/tmp/m_c16.json` 里 `hc_combine.tl.tl_calls` / `tl_fired` / `mode`（plain 带） | 「重新默认开之前必须用新增的 `tl_calls`/`tl_fired` 在真实 dump 上证明 c=1/8/16 的带非空，不能再用推导」；「`delete_when` = stats 变体 TL ≤1.05× Triton（**deadline 2026-12-18**）」 | [step_ledger.md](step_ledger.md) | 可跑 |
| 8 | `C3p` T=1 split-K / grid ≥ 56 | 1 | 未定（无 runner） | 缺件：`tools/hc_t1_splitk_ulp.py` 未入库、无 runner；C3′ 由另一位 owner 在实现 | `grid`、`KS`、`part[KS,T,RANK]` 归约树的 ULP 直方图、down/up µs | 【非预注册】只有「这是 **tiling 不是融合**，一次 KS 常量 A/B 可判」+ 上界 0.59（只换速率）/ 0.84（连复制一起去掉） | [hc_chain.md](hc_chain.md) | 缺件 |

> **2026-12-12 状态更新（只改状态，不改上面任何原文判决）**：第 6 行 `G2` 已执行完并判 **NO-GO，永久关闭**——本体省 18.34 µs/层，三核 25.03 µs/层（= 136%）⇒ 净 **+0.267…+0.30 ms/步（更慢）**，等价性 44/48 token id 不同；证据 `.work/qwen4/g2_prod/REPORT_G2.md` §2/§3/§8，结论见 [`moe.md`](moe.md) §7.6。第 4 行 `G2s` 只回答"每层 256 组的每步成本 `s`"，该量本身仍有独立价值，但**不再为第 6 行定价**；`G2+FP8` 随之撤回。

## §2 排序理由（每条一行）

**0 `ELEM`**：不占卡 ⇒ 排在卡窗前；它的 ≥0.13 是从归档 trace 数的，若成立直接进落地批次，不需要任何 A/B。
**1 `ER2-1`**：3 分钟单臂就能杀掉换引擎这条族（0.70 ms/步那笔；`AIV_ONLY` 报错 = 不可实现），且同一次 lane 里把 A0 基线与六臂一起取完 ⇒ 族级判决成本最低。
**2 `G5`**：一次 `--mode check` 回答"T=1 的点路径是否本来就逐位"；过了就删掉整个 T=1 移植（`MIN_T = 1`），这是删代码而非调参，10 分钟。
**3 `C1`**：R1 用现成 E1 微基准就能判（`gate` 开/关 + 16/32 块），`≤ 0.5 µs/site` 直接杀掉 C1/C2/C7/C8 全族；它同时产出 R3，而 R3 是第 8 行的前置。
**4 `G2s`**：`s` 的 2× 不确定性本身仍是独立事实（每层 256 组的每步成本）；原计划先钉 `s` 再为第 6 行的 0.89/1.26 定价，但第 6 行已判 NO-GO（2026-12-12，见上），`s` 不再服务于那一行。
**5 `C0`**：已在码、W 档、CPU 闸门已有（0.10–0.171），是"钱已经在树里"的一笔；但与 C1 互斥（§3），且必须先有 runner ⇒ 排在 C1 之后。
**6 `G2`**：单笔最大（0.89–1.26），但要先有开关；排在给它定价的 `G2s` 之后。
**7 `TL-plain`**：只回答"plain 带是否空集"，却会**改变**第 5/6 行结论的解释（TL 与 fold 互斥），且能搭任何 c=8/c=16 车 ⇒ 放最后一批。
**8 `C3p`**：上界最大（0.59–0.84），但无 runner/无判据，且它的"速率缝"要先由第 3 行的 R3 回答 ⇒ 最后。

## §3 互斥与共用账（相加就会错，只有这三条）

1. **C0 ⊥ C1**：「**C1 与本折叠互斥**（C1 要 combine 发射并把 grid 1→4，本折叠要它不发射）⇒ P10 只能取大者，绝不可把 C0 + C1 + C3′ 相加」。
2. **C1 与 C3′ 共用同一笔字节账**：「它与 C3′ 走**同一条字节账**」⇒ 取大者（0.84 > 0.319），**永不求和**。
3. **fold 买的是启动，不是字节**：删 36,892 B/site、新增 262,144 B/site，净 **+225,252 B/site 是"多发"**；4,194,304 B/site 的激活重读一字节都没删，那 4.19 MB 归 C3′ 与 C1。
   另：强制 `…_COMBINE_TL` 时折叠让位（`fold_rejected_tl`），两臂不共用一次调用。

## §4 命令（可直接复制；全部先过 lane）

**4.1 `ER2-1` 七臂**——一条 lane、两条 rank、五个 `MODE`（空串 = A0 基线），A5/A6 用 `env` 追加 `HCOMM_AICPU_TASK_CACHE_ENABLE=1` / `aclGraphZeroCopyEnable=1` 再跑一遍 A0 配置。
```bash
.work/comm_v2_probe/lane.sh /tmp/er21.log bash -c '
  source run_env_cannimage.sh >/dev/null
  export HCCL_NPU_SOCKET_PORT_RANGE=17500-17699 HCCL_HOST_SOCKET_PORT_RANGE=17700-17899
  for M in "" AIV AIV_ONLY CCU_MS CCU_SCHED; do
    export HCCL_OP_EXPANSION_MODE="$M"
    for R in 0 1; do MASTER_ADDR=127.0.0.1 MASTER_PORT=29588 WORLD_SIZE=2 RANK=$R \
      .work/qwen4/venv/bin/python .work/comm_v2_probe/bench_hccl.py > /tmp/er21_${M:-A0}_r$R.log 2>&1 & done
    wait; grep -h "^\[A " /tmp/er21_${M:-A0}_r*.log
  done'
```
**4.2 `C1` 的 A1/A3**（同一张卡；`E1` 自己按进程起子臂，所以 `TILEINFER_HC_PROGRAMS` 能被重读。已持 §4.1 的 lane 时把这两行追加进它的 `bash -c` 末尾）
```bash
tools/device_lane.py --cards 1 --wait-min 30 --exclude 1,2 -- \
  .work/qwen4/venv/bin/python .work/qwen4/design/raw/E1_hc_decode.py --mode probe
tools/device_lane.py --cards 1 --wait-min 30 --exclude 1,2 -- \
  .work/qwen4/venv/bin/python .work/qwen4/design/raw/E1_hc_decode.py --mode main --programs-list 16,32
```
**4.3 `G2s`**（先纯 CPU `--selftest` 过一遍拟合与判据，再上卡；产物给第 6 行用。同样可搭 §4.1 的 lane）
```bash
.work/qwen4/venv/bin/python tools/moe_group_scaling.py --selftest        # 无 NPU
mkdir -p .work/qwen4/moe_e0
tools/device_lane.py --cards 1 --wait-min 30 --exclude 1,2 -- \
  .work/qwen4/venv/bin/python tools/moe_group_scaling.py --dist-batch 16 --iters 200 \
  --json .work/qwen4/moe_e0/moe_e0_s.json
```
**4.4 `TL-plain`**（两次普通起服，不是 A/B；`ab_client` 的 `--concurrency` 必须与 `--max-num-seqs` 相等）
```bash
for C in 8 16; do
  EXTRA_VLLM_ARGS="--max-num-seqs=$C" PORT=18441 TILEINFER_METRICS_PATH=/tmp/m_c$C.json bash start_qwen4.sh
  .work/qwen4/venv/bin/python tools/ab_client.py --port 18441 --concurrency $C --out /tmp/c$C.json
  bash stop_qwen4.sh
done
```
**4.5 只有 30 分钟**：**跑 1 + 3（+4 若 lane 还没释放）**。第 1 行 `AIV_ONLY` 冒烟 3 min → `AIV`/`CCU_MS`/A5 三臂 ≈15 min → 第 3 行 E1 两条 ≈12 min。
**只取一次 lane**：第 1 行按 `--cards 2` 持卡；E1 调 `torch.npu.set_device(0)`、`moe_group_scaling` 也只用一张 ⇒ 把 §4.2/§4.3 追加进 §4.1 的 `bash -c` 末尾，**不要**释放再抢（lane 是进程级锁，放掉就要重新排队）。
**为什么是这三条**：① 都在窗口里**不用写代码**（脚本已在树里，`bench_hccl.py` / `E1_hc_decode.py` 只读设备）；② 各带一条 kill 判据，三条一起可判**三族**——通信引擎 0.70、hc 重读族 0.319–1.031、C3′ 的"速率缝"是否存在。
**明确不选**：`TL-plain`（≤0.02，搭车即可）；`G2` A/B（开关不在树里）；`C3p`（无 runner）；`C0`（无 runner，且与 C1 互斥，先看 C1 的 R1）。

## §5 采集清单（缺一项 = 未测）

| 行 | 必须落盘 | 计数器/字段 |
|---|---|---|
| 1 | `/tmp/er21_<M>_r{0,1}.log`、HCCL 日志、`npu-smi` 前后 | `graph81_us_per_call`、`steady_us_per_call`、`w1_mismatch_of_200`、`algName`/`opExpansionMode` |
| 2 | `/home/userlist/zxs/hc_mix_t1_validate.json` | `out`/`injection` `torch.equal`、`xn`/`lr`/`inj` ULP、`ratio`、`us_saved` |
| 3 | `.work/qwen4/design/raw/E1_hc_decode.json` | `down_ablation_progs32.gate_on/off_BK2048`、`sweep.16/32.median` |
| 4 | `.work/qwen4/moe_e0/moe_e0_s.json` | `s`、`p`、CI、`t(256)−t(32)`、CONTROL-K/V |
| 5 | `.work/qwen4/hc_round2/e_hc2/*.json`（待建） | `fold_calls`、`fold_fired`、`_combine_final` 是否消失、`d_AA` |
| 6 | 同左（待建） | 逐层 hit、`ours_calls`/`calls`、GiB、`s` |
| 7 | `/tmp/m_c8.json`、`/tmp/m_c16.json`、`/tmp/c8.json`、`/tmp/c16.json` | `hc_combine.tl.tl_calls`/`tl_fired`/`mode` |

## §6 fail-closed 守卫（命中任一条，该轮/该臂**作废**，不许"解释一下继续用"）

1. **A/A > 0.02 ms/步** ⇒ 该轮作废；有效轮 < 9 ⇒ 整轮重跑。
2. **`algName` 仍是 `Aicpu…`** ⇒ 引擎没换，该臂按"**未生效**"作废——不是"没收益"。
3. **`vector core exception` / 507035** ⇒ 该臂立即判死、不重试；同窗口后续 launch 都会失败，必须换卡重来。
4. **`ours_calls != calls`** ⇒ 该 dump 无效（有 fallback 在跑，或图重放没记到）。
5. **`[tileinfer]` 行数为 0 / `path_vendor_calls` 在涨** ⇒ 该臂**静默走了厂商**，作废（V 臂允许，ours 臂不允许）。
6. **`fold_fired == 0` 或 `_combine_final` 仍在 `kernel_details.csv`** ⇒ 折叠没发生，作废（不是"省了 0"）。
7. **`tl_calls == 0` 或 `tl_fired == 0`** ⇒ 带是空集；结论是"删模块"，**不是**"TL 没收益"。

## §7 结果表（数字只填这里，回填 registry 时照抄）

| 候选 | 预测（ms/步，上界） | 实测 | 判决 | 落地? |
|---|---|---|---|---|
| `ELEM` | 0.13–0.59 |  |  |  |
| `ER2-1` | ≤0.70（83×(12.62−4.20)） |  |  |  |
| `G5` | 0.14（81×1.75 µs 的 G3 线） |  |  |  |
| `C1` | 0.319 |  |  |  |
| `G2s` | s ∈ 0.07–0.11 µs/组（HOLDS） |  |  |  |
| `C0` | 0.10–0.171（毛 0.193） |  |  |  |
| `G2` | 0.89 / 1.10 / 1.26（C=32；C=17 为 0.70/1.10） |  |  |  |
| `TL-plain` | 无 ms 预测（只判带是否空集） |  |  |  |
| `C3p` | 0.59–0.84 |  |  |  |

## §8 另一批已预注册、等卡或等实现的实验（不占本表的 9 行，判据与出处在此）

| 项目 | 臂 / 装置 | 判据（原文阈值） | 出处 | 阻塞 |
|---|---|---|---|---|
| MoE A-0（账本可删？） | E0 脚本补扫 `G ∈ {1,4,8,16}`，rows=64，同图 `(T(20)−T(1))/19` | `t(G=4)/t(G=256) ∈ [0.36,0.50]` ⇒ 实现；`>0.65` ⇒ 判死；`<0.30` ⇒ 天花板作废 | `moe.md` §6 | 有脚本，缺一次 lane |
| MoE A-1（整块接管） | 整块（route + 两投影 + 胶水）vs 厂商 **42.76 µs/层** | `≤0.65× = 27.8 µs/层` ⇒ GO；`>0.80× = 34.2 µs` ⇒ 判死 | `moe.md` §6 | 需实现 |
| MoE B-0（段内不同块数） | 两相位 TL 核：28 块 GEMM → `ascend_sync_inter_arrive/wait` → 56 块向量 | ①20/20 逐位；②相位 2 ≤**1.10×** 单独成核；③整核 ≤**1.10×** 两核之和。任一不过 ⇒ B 判死 | `moe.md` §6 | 需实现（1–2 天） |
| MoE C-0（hc 能否进窗口） | 只读：开 `qwen4_hc_site.py`/`qwen4_hc.py` 的 81 个站点，问"有无站点输入在紧邻集合之前就绪" | 没有 ⇒ **C 立即死，零成本** | `comm.md` §6 | 30 min，纯读 |
| 通信 E1（图内重叠对） | 图内 81 对（假核 ‖ AR）；A0 只 AR、A1 eager 双流、A2 判决臂、A3 恢复依赖边 | A3 落 `[A0+10, A0+15] µs` 否则 **INCONCLUSIVE**；`A2 ≤ 15` ⇒ 机制可行；`A2 ≥ 23` ⇒ **永久关闭** | `comm.md` §6 | 25 min，需 2 卡 |
| G2 前缀融合 | `tl_fused` vs `tl_separate`（11 轮 × 100 次，`G2PF_*` 可缩轮数但 gate 只认全量） | ①任一逐位不等 ⇒ abort；②省不到 **0.5 µs/call**（n=16）⇒ abort；③`n=255` 不许回退（否则限制到 `num_requests ≤ 32`）；④任何一档不得高于改前的 1.433 / 1.382 | `moe.md` §7 | CPU 已过，未上卡 |
| 元素级死零填充 A/B | A = `TILEINFER_QWEN4_ELEMENT_WASTE=0`（默认已开）；B = `=1`；12 轮 `A B A A B A B B A B A B` | ①`Δ ≤ −0.10 ms/步`；②相邻 A/A ≤**0.02 ms**；③三条身份全过。任一不成立 ⇒ 拒绝并删模块 | `step_ledger.md` §5 | **已落地 2026-12-11（默认开）**：设备时间 76.10 µs/步、P7 定答 20/20；墙钟未测（见 §5 落地记录） |
| hc 权重预取 P1/P2 默认开 | `TILEINFER_QWEN4_HC_PREFETCH`（默认 on，2 深）× 另加默认臂（完全不带 env）；P7 定答 20 条 | ①逐位：token-logprob sha 全同、8256 探针 0 ULP、`down_applied = up_applied = 329`；②设备时间 ≥ 判据：P1 `−0.0599`、P2 `−0.0130 ms/步`（上界 0.190 / 0.197）；③P7 20/20 且 `|Δacc| ≤ 1 pp` | `hc_chain.md` §11 | **已落地 2026-12-11（默认开）**：设备时间 0.0599 + 0.0130 = 0.0736 ms/步（分臂报，只有 `all` 臂可加）；墙钟 2 burst 不作结论；回滚 `TILEINFER_DISABLE_QWEN4_HC_PREFETCH=1` |
| `hc_combine` 重新默认开 | c=1/8/16 各一次起服，读 `tl_calls`/`tl_fired` | 必须证明带**非空**（推导不作数）；`delete_when` = stats 变体 ≤1.05× Triton（**2026-12-18**） | `step_ledger.md` §6 | 本表第 7 行 |
| 厂商开关 B：`multistream_overlap_shared_expert` | 1 行 `--additional-config`（**引号陷阱**见 `mc2_shared_overlap` §1.3），c=1 与 c=16 各一次 | 上界 **0.456 ms/步 @c=16（3.65 %）**，预测 0.06–0.25；**判死线 0.20 ms**，@c=1 一并测（判死则"c=1 还有 ≥5 %"这个假设本身判死） | `decisions.md` §1 | **只需 1 行配置 + 2 次起服；今天唯一上界够线的**（排在别的腿之前） |
| TL 修复七 case 的探针与门 | `BENCH_ONLY=visible` / `BENCH_ONLY=prefix,g2` / `BENCH_ONLY=g2`，交替档 `(grid,block,threads)`；`incumbent._tilelang_carrier` 必须置 `lambda: None` 并打印 | 各 case 逐条：7681 行 `≤1.05`；g2.decode `≤1.05` 且 `n=255` 不回退；`(256,8)`/`(2048,1)`/`(1024,2)` 三档 `≤1.05`；T=1/8/16 `torch.equal` 且 `≤1.00` | `platform_facts.md` §3 | 有脚本（`bench_stage_kernels.py`） |
| **torch 参考补写**（删 Triton 的前置） | 6 个 `*_torch`：`build_qsa_metadata_torch`、`combine_torch`（归约树与 Triton 同序）、`mix_torch`（含 `ks=8`、`NARROW=False`）、`finalize_torch`、`init_torch`（`ERI`+`CNT`）、`down_torch`；就地放在各 capability 模块内 + 一个设备探针 | 逐位（`torch.equal`）**或**标 U 档并给 ULP/ΔPPL（`development-rules.md:64`）⇒ 同时承担"逐位门"与"U 档基线"两个角色，只 `allclose` 不够 | `platform_facts.md` §9 | **必须先补**：现有 `parity_device.py:29-45` 拿 Triton 臂当 `want`，Triton 一删即失效 |
| GDN 三核融合（U 档） | 融合 A/B + ΔPPL/任务准确率 | 预测 0.25–0.35 ms（**推算，未测**）；0.492 ms/步 = 5.2 %，是唯一量级接近且 **ownable 不需要模型路径**的一块 | `decisions.md` §1 | 下一轮头号待测 |
| 模型路径 A/B/C 预注册 | A 现状（plan 必须逐位复现 `9126628fda14f7e5`）／B=A+`model.path` 忠实移植（新 id、`selections=11`）／C=B+融合（仅在 B 逐位且零成本后才允许存在）；`A B B A` 镜像 ≥3 轮 | ①主判据是 **device 级**图重放轮内配对中位 Δ（<5 % 不得用 e2e 判）；②PASS 需 Δ ≥ **0.45 ms/步** + 逐位（4×24 token + 60/60）+ FULL 51/51 + 生效性门（`model_path.layers_taken_over`=40、B 臂 `fusion_calls`=0、`fallbacks`=0）；③FAIL = Δ 落在 ±d_AA 内；④`mismatch != 0` **一律判死**，不得改口 U 档 | `decisions.md` §1 | 立项前必须先落 `PREREGISTRATION.md` |
| 模型路径 v2 设备门 | `tests/test_v3_contracts.py` / `test_v3_impl_table.py` / `test_bridge_bringup.py`（46 passed，CPU 已过） | 设备侧补 T1 逐位（region 接线后） | `decisions.md` §1 | 需 region 落到 live |

## §9 缺件与对不上的地方（这张表不藏的东西）

1. **`C3p` 无 runner**：`docs/topics/hc_chain.md` 已在树里（3 条 claim），但 `tools/hc_t1_splitk_ulp.py` 未入库、无臂表/阈值/runner；C3′ 的真实现由另一位 owner 在飞。本行只有算术上界 0.59/0.84。
2. **`ER2-1` 的真实预注册在 `comm.md` §5**（七臂 A0–A6），harness 是**未跟踪的** `.work/comm_v2_probe/bench_hccl.py`（+ `lane.sh`）——不要按旧文件名找。
3. **`ELEM` 无 runner**：只有 `step_ledger.md` §5 的逐站点表与"可机械验证 ≥0.13"。**0 卡可做**：归档 trace 里数 `aclnnInplaceZero`（42 次/步）与 `InplaceCopy/Cast`（43 次/步）。
4. **`G2` 的开关已落地（18:2x，此前的"`tileinfer/` 里 0 命中"是快照过期）**：`tileinfer/bridge/qwen4_moe_slot_cache.py:45`（`ENV`/`SYNC_ENV`）＋ `providers/capability/moe_slot_cache.py` ＋ `bridge/install.py:266`、`bridge/metrics.py:94` 的计数 ⇒ 第 6 行由**缺件转可跑**，25 min 估的仍是"一次 lane + 一次 A/B"。**G2 的判据以 `docs/notes/g2_slot_cache_prereg_20261211.md` 为准**（**2026-12-12：第 6 行已执行完并判 NO-GO，本条只作历史；见上表后的状态更新**）（18:26 落盘，含过程门 (a) 逐层命中中位 ≥0.60／(b) 缓存 ≤8 GiB 且 ≤25 % 余量（C=32 ⇒ 3.75 GiB）／(c) 捕获后 `frozen` 且 `late_layers==0`／(d) `observed+skipped_*=calls`／(e) 20 条固定 prompt 的 logits 与 V 臂 `torch.equal`，以及反例判据"命中中位 ≥0.60 但 net <0.30 ⇒ 未命中搬运不是 6 MiB/专家"）。
5. **`C0`/`C1` 的 runner `.work/qwen4/hc_round2/e_hc2.py` 仍不存在**（文档自称"骨架"）。**换臂这一半已解决（18:11）**：`..._COMBINE_FOLD` 与 `TILEINFER_HC_PROGRAMS` 原来都是**进程内只读一次**（`hc_combine.py:345` / `hc_mix.py:74`），现在改成"env 只解析一次 + 每次调用优先读 A/B 臂"（`tileinfer/providers/ab_override.py` 的 `arm`/`set_arm`/`clear_arms`，wiring 在 `hc_combine.fold_mode` / `hc_mix._resolve_num_programs` / `hc_mix._resolve_t1_arm`）；
   硬闸 `TILEINFER_AB_OVERRIDE=1`（无闸 `set_arm` 抛错、`arm()` 恒 `None`，默认路径与今天逐位相同），臂生效时每轮在 INFO 打一条 **`[ab] name=value`**，**日志里没有这行 = 该轮无效** ⇒ 44 次冷启动 → **1 次启动 ≈3.5 min + 11 轮换臂**，回到 ≈25 min。
   仍成立的两条约束：①臂必须在**该臂录图之前**设好（已录的 NPUGraph 只重放录制时的臂），"每臂一张图"照旧；②折叠的 pair-head（`bridge/qwen4_hc_combine._arm_fold`）仍是**安装期**决定 ⇒ 进程要以 `..._COMBINE_FOLD=1` 起（或先 `set_arm` 再调 `install_pair_hook()`）。
6. **数字对不上**：任务书给 `G2` 的"0.57–1.10"在 `moe.md` §4 的 C 曲线里**没有对应格**（最接近的是 C=12@s=78 的 0.59、C=17 的 0.70/1.10、C=32 的 0.89/1.10/1.26）⇒ 本表按文档取，任务书那句当待更正。
7. **`combine_down_fold_20261211.md` "不存在"的断言已作废**：该文档 **120 行**，17:46 落盘，默认关 A/B 臂、未测；registry 与 `hc_chain_round2:187` 已就地更正为「存在」。
8. **本文件由 `docs/topics/open_experiments.md` 并入**（见 `decisions.md` §9 第 35 行）；自检脚本的默认路径已随之改到本文件。
