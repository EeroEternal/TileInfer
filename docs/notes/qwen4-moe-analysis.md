# Qwen4 MoE 模块优化分析（算子表 / 发射 / 通信）

> 2026-12-11。对象：Qwen4-35B-A3B 的 40 层 MoE（256 专家、top-8、TP2）。
> 数据来源：`qwen4-op-profile.md` 的 decode/prefill profile、`moe_down`/`moe_init`/`moe_finalize`
> provider 头部的单算子/服务 A/B、`docs/notes/archive/qwen4-hc/qwen4-hc-zxs-env.md` 的合并 campaign。
> 口径：单算子/服务 A/B 分开；**per-op 相加只做归因，不是延迟结论**。

## 0. 一页结论

- **decode MoE 是 27.2% 设备时间（2.741 ms/步）**，其中 GMM gate_up+down 只占 1.896 ms，
  其余是 routing/finalize/gate/SwiGLU。权重流 531 GB/s（43.5%），**没到带宽顶**。
- **prefill MoE 是 23.2%（41.04 ms/块）**，GMM 768 MiB/层、1160 GB/s（**95% 带宽**），
  kernel 级基本到顶，只能减字节（量化）或改并行。
- 已有三项 decode 优化：
  - `moe_init` **默认 auto**（服务 A/B TPOT 10.023→9.784 ms，**−2.38%**）；
  - `moe_down` 默认 off（单算子 20.274→11.255 µs/call，S=8）；
  - `moe_finalize` **默认 auto**（单算子 3.35→1.27 µs/call，服务 −37.4 µs/步，约 −0.4%）。
  三项全开相对 vendor 的 decode 增量约 **−0.64 ms/步（约 −6.6% TPOT）**；其中 init 和 finalize
  已默认 auto，新增只有 down 约 **−0.36 ms/步（−3.7%）**。合并 campaign TPOT −12.63%（含 HC/GBSA），
  不要全算给 MoE。
- **发射**：MoE 每层 6 个 kernel，40 层 = 240 次/步；现有 provider 是替换，不减少 launch。
  可做的融合是 router+init、gate_up+SwiGLU、down+finalize，最多把 6→3/层（240→120/步），
  但单项收益小（2–3 µs/层），launch 税还可能与计算重叠。
- **通信**：当前 TP2 + `TokenDispatcherWithAllGather`，MoE 本身**没有 per-layer all-to-all**；
  dispatch 是本地重排，combine 是本地 `npu_moe_token_unpermute`。83 次 HCCL/步主要不是 MoE
  （需 trace 归因）；开 sequence parallel / EP / MC2 / All2All 才会引入 MoE 通信。
- **优先级**：P0 打开 `moe_down` 并做干净服务 A/B（init/finalize 已默认 auto）；P1 做 gate_up 的 decode
  Triton band 和 down 的 S=16/32 band；P2 做 launch 融合；P3 才是 prefill 量化/EP。

## 1. 配置与链路

- 40 层都有 MoE；每层 256 专家、top-8；TP2 下每卡持全部专家、权重按 intermediate 维切分。
- decode T=1：8 个 slot、8 个活跃专家；每个专家 1 行。
- prefill 4K：3840×top-8=30720 slot，256 专家全活跃。
- 链路：

```text
gate/router → MoeInitRoutingV3（重排）→ GMM gate_up → SwiGLU → GMM down
           → MoeFinalizeRoutingV2（归并）→ shared+routed combine
```

## 2. Decode 算子表（每层每卡，µs）

| # | 阶段 | 算子 | µs/层 | 说明 |
|---|---|---|---:|---|
| 1 | gate | `MoeGatingTopK` | 2.78 | 路由打分 + top-8 |
| 2 | 重排 | `MoeInitRoutingV3` | 10.62 | index/派发；provider 已替换 |
| 3 | gate_up | `GroupedMatmulV5` | 20.31 | 826 GB/s（67.7%） |
| 4 | SwiGLU | `SwiGlu` | 2.19 | 小算子 |
| 5 | down | `GroupedMatmulV5` | 27.10 | 310 GB/s（25.4%） |
| 6 | 归并 | `MoeTokenUnpermute` | 3.33 | 小算子；provider 已替换 |
| | **合计** | | **66.33** | ×40 = **2.653 ms/步**；profile 类别 2.741 ms 含 shared/其他 |

- GMM gate_up+down 合计 47.41 µs/层；权重 24 MiB/层，531 GB/s，**43.5% 带宽**，不是到顶。
- 真正的小算子（gate/init/SwiGLU/finalize）合计 18.92 µs/层，占 MoE 的 28.5%。
- decode 只读 8/256 专家；每步每卡权重流下界 0.826 ms，实测 GMM 1.896 ms。

## 3. Prefill 算子表（4K，每层每卡）

| 项 | 值 | 说明 |
|---|---:|---|
| GMM gate_up+down | 693.8 µs/层 | 768 MiB 权重，1160 GB/s，**95% 带宽** |
| MoE 类别 | 41.04 ms/块（23.2%） | 含 routing/finalize/shared |
| 权重/块 | 32.2 GB | 256 专家全活跃 |
| 8K | ~1390 µs/层（估） | 同样 95% 带宽 |

**判定**：prefill MoE 是带宽到顶，kernel 级没有空间；只能量化/减字节，或改并行
（EP/sequence parallel）来改变每卡字节数。

## 4. 已有优化（不要重复做）

| 优化 | 单算子 | 服务/端到端 | 默认 | 备注 |
|---|---|---|---|---|
| `moe_init` | `MoeInitRoutingV3` 10.875→**1.756 µs/call**（T=1） | TPOT 10.023→9.784 ms（**−0.239 ms，−2.38%**） | **auto** | decode only；prefill 仍 vendor |
| `moe_down` | down GMM 20.274→**11.255 µs/call**（S=8） | 单算子约 −0.36 ms/步；合并 campaign TPOT −12.63%（含 HC/GBSA） | **off** | 只在 S=8；S=16 持平，S=32 更慢 |
| `moe_finalize` | finalize 3.35→**1.27 µs/call** | −37.4 µs/步（约 −0.4% TPOT），app 级低于噪声 | **auto** | decode band T≤64 |

- “默认”指 TileInfer plan/bringup 路径；裸 `vllm serve` 不装这些 hook。
- `moe_init`/`moe_finalize` 已默认 auto，不要重复实现；`moe_down` 默认 off，是当前最容易拿的
  decode 增量。`moe_init` 的服务 A/B 是在 HC up kernel 基础上测的（−0.239 ms，−2.38%），
  不是纯 MoE 单独 A/B；`moe_down` 的 20.274→11.255 是单算子 harness，profile 里的 down 是
  27.10 µs，口径不同。
- 三项全开相对 vendor 的 decode 增量约 **−0.64 ms/步**（init −0.24 + down −0.36 + finalize
  −0.04，粗略相加），约 **−6.6% TPOT**；其中 init/finalize 已默认，新增只有 down 的
  约 **−0.36 ms/步（−3.7%）**。
- 合并 campaign（zxs `CAMPAIGN_final3`）：A 全关 vs B=HC mix+H1+GBSA compress+store+MoE down，
  TTFT 256.75→213.56 ms（−16.82%），TPOT 11.07→9.68 ms（−12.63%）。**HC 本身只贡献约 −2.3%
  TTFT，TPOT 的收益主要来自 MoE down 等特性**；这是合并数，不是 MoE 单独 A/B。

## 5. 发射（launch）分析

- MoE 每层 6 个 kernel：gate、init、gate_up、SwiGLU、down、finalize；40 层 = **240 次/步**。
- 现有 provider（init/down/finalize）是**替换**，launch 数不变；它们省的是 kernel 时间。
- 可做的融合：

| 融合 | 省几个 launch/层 | 可省的 device 时间/层 | 风险 |
|---|---:|---:|---|
| router(gate)+init routing | 1 | 2.78 µs（gate）+ 中间 index 读写 | 中：两个 vendor op 语义不同 |
| gate_up + SwiGLU | 1 | 2.19 µs + 中间激活读写 | 中：需要自定义 GMM epilogue；量化路径已有 `npu_grouped_matmul_swiglu_quant_v2` |
| down + finalize | 1 | 1.27 µs（finalize provider）+ 中间 [S,N] 读写 | 中：down provider 可扩展 |
| shared+routed combine | 0–1 | 一次 add | 低：vendor `_combine_shared_and_routed_output` |

- 全部融合可把 6→3/层（240→120/步）；按 14.6 µs/launch 的墙上限约 1.75 ms/步，但 launch 税
  与计算重叠，**不能直接加**；实际可能只有 0.2–0.5 ms/步。
- decode 的 launch 税比 prefill 更值得做（prefill 的 GEMM 长，容易掩盖）。

## 6. 通信分析

- 当前配置：TP2 + `TokenDispatcherWithAllGather`。
  - dispatch：`npu_moe_init_routing` 本地重排，**没有 HCCL**；
  - combine：`npu_moe_token_unpermute` 本地归并，**没有 HCCL**；
  - shared+routed combine：`_combine_shared_and_routed_output`；只有 `is_sequence_parallel`
    为真时才走 all-reduce。当前 Qwen4 的 MoE sequence parallel 默认关闭（需用 config/trace 确认）。
- 因此 **83 次 HCCL/步（1.63 ms）按当前 dispatcher 路径推断主要不是 MoE**；更可能是
  dense row-parallel qkv/o、attention/其他 all-reduce。这是代码路径推断，**需要 trace 按 op
  归因确认**；不要把它直接当成 MoE 通信预算。
- 如果开 **sequence parallel / EP / MC2 / All2All**，MoE 才会引入 all-gather/reduce-scatter/
  all-to-all；收益与代价都要单独 A/B，当前没有数据。
- 结论：**当前 MoE 的通信优化空间很小；先做 kernel/launch，不要先动并行策略。**

## 7. 还能做的优化点（按优先级）

| 优先级 | 优化点 | 依据 | 预期 decode 收益 | 风险 |
|---|---|---|---:|---|
| **P0** | 打开 `moe_down`，做干净服务 A/B（init/finalize 已默认 auto） | 单算子 20.274→11.255 µs/call | 约 **−0.36 ms/步（−3.7% TPOT）**（新增） | 低；默认 off，需验证 S=8 band |
| **P1** | gate_up GMM 的 decode Triton band | 20.31 µs/call、826 GB/s（67.7%）；down 已证明同形状可 1.8× | 若 1.5–1.8×：**−0.27~−0.36 ms/步（−2.8~−3.7%）** | 中：gate_up 权重/输出 2×，未必达到 down 的比例 |
| **P1** | 把 `moe_down` band 从 S=8 扩到 S=16/32 | S=16 持平、S=32 更慢；batched decode 会掉出 band | 并发 decode 才有收益；需新 wide kernel | 中 |
| **P2** | router+init 融合 | gate 2.78 + init 10.62 µs/层；init provider 已替换 | ≤0.11 ms/步 + 1 launch/层 | 中 |
| **P2** | gate_up+SwiGLU 融合 | SwiGLU 2.19 µs/层 + 中间读写 | ≤0.09 ms/步 + 1 launch/层 | 中 |
| **P2** | down+finalize 融合 | finalize 1.27 µs/层 + 中间读写 | ≤0.05 ms/步 + 1 launch/层 | 中 |
| **P3** | prefill MoE 量化（W8A8/W4A16） | 768 MiB/层、95% 带宽；减字节是唯一 kernel 外杠杆 | 若 2×：约 **10–15 ms/块（5–8% TTFT）** | 高：精度/算子支持/校准 |
| **P3** | EP / MC2 / All2All / sequence parallel | 当前 MoE 本地，无 per-layer all-to-all；改并行会引入通信 | 未知；需 trace/A-B | 高 |
| **P3** | shared+routed combine 融合 | 一次 add/层 | 很小 | 低 |

## 8. 测试方法（不要 per-op 相加）

1. **单点 A/B**：每个 kernel 用同输入、同进程、交替调用、sync、20–50 rep，报 median/p95
   和 bitwise/tolerance；down/init/finalize 已有这个口径。
2. **链式 A/B**：launch 融合要测最小链（gate→init→gate_up→SwiGLU→down→finalize），不能只测单 kernel。
3. **服务 A/B**：`moe_down=1`、`MOE_FINALIZE_MODE=auto`、`MOE_INIT_MODE=auto`，用单服务
   运行时开关或 ABBA；不要用重启式 A/B（暖机/JIT 漂移已经坑过一次）。
4. **trace 归因**：用 msprof/torch profiler 数 MoE kernel 数、HCCL 次数/时间；不要把 83 次
   HCCL 直接算给 MoE。
5. **per-op 表只做归因/预算**；总收益以 TTFT/TPOT 为准。

## 9. 数据与代码

- profile：`docs/notes/qwen4-op-profile.md` §3.1/§4.4/§5.1/§6.3
- providers：`tileinfer/providers/capability/moe_down.py`、`moe_init.py`、`moe_finalize.py`、
  `moe_combine.py`
- bridges：`tileinfer/bridge/qwen4_moe_down.py`、`qwen4_moe_init.py`、`qwen4_moe_finalize.py`
- 合并 campaign：`docs/notes/archive/qwen4-hc/qwen4-hc-zxs-env.md` §9
- **来源说明**：`moe_init`/`moe_finalize`/`moe_down` 的单算子与服务数字来自
  bridge/provider 头部注释（`qwen4_moe_init.py:63`、`qwen4_moe_finalize.py:69`、
  `moe_down.py:24/62/73`）；它们引用的 `raw/p0d_serve_moe.json`、`raw/p4fv_serve_ab.json`、
  `P3_G0.md`/`P3_IMPL.md` 在 zxs 的外部 `.work/qwen4/design/raw`，**不在本仓库**，
  这里没有重跑。仓库内可直接复核的是 `qwen4-op-profile.md` 的 profile 和
  `docs/notes/archive/qwen4-hc/qwen4-hc-zxs-env.md` §9 的合并 campaign。
- 环境开关：
  - `TILEINFER_QWEN4_MOE_DOWN=1`
  - `TILEINFER_QWEN4_MOE_INIT_MODE=auto|ours|vendor`（默认 auto）
  - `TILEINFER_QWEN4_MOE_FINALIZE_MODE=auto|ours|vendor`（默认 vendor）
