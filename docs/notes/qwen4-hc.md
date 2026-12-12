# Qwen4 HyperConnection（HC）——总览与结论（2026-12-09）

> 本文是 HC 的唯一入口。**详细记录/原始数据**已归档到 `docs/notes/archive/qwen4-hc/`
> （phase0 / phases_npu / phases_ab / ab_e2e_result 等 JSON 在 `data/`）。
> 原始算子表见 `qwen4-op-profile.md`；有效代码路径见 §7。

## 1. HC 是什么、代价多大
每层之间不是 1 条 2048 残差流，而是 4 条（`[T,8192]`）。每层 **2 次 mix + 2 次 combine**，模型末尾再 +1 次 mix（81 mix + 80 combine / 块）。
- mix（`TextGatedResidual`）：分组 Gemma RMSNorm → down 8192→256 → SiLU → up 256→8192 → sigmoid → 4 流 mean；另算 gate 注入。
- combine（`_hc_combine_final`）：`residual + block_output · injection`。
- 成本（TP2/950PR）：**decode HC ≈ 24%**（2.454 ms/step），**prefill 4K ≈ 47.5%**（84 ms/块），
  有效带宽仅 **12–15% 峰值**；但 prefill 时 down/up 两个 GEMM 单独已到 **90% 峰值**——瓶颈在
  norm/sigmoid/mean 向量相位与 `up [T,8192]` 的 GM 往返，不在 GEMM。

## 2. 基线就是最快的 CANN 融合 op
Qwen4 走 `text_gated_residual` 的**通用路径**（`HcForwardMulSumKernel`，arch35），数值完整
（`inv_rms` 逐位一致，down/up/mixed 相对 fp32 参考 ~0.2–0.3%）。A1B4 fast path 只对 10240/320/2560 生效，
Qwen4 不进；**不要改 A1B4 常量**（会少算 tile）。

## 3. 环境问题与修复（必读）
- **双 CANN**：登录 shell 会 source `/home/dlb/.../set_env.sh`，导致同机不同进程解析到不同
  `cann_ops_transformer`，Python wrapper 与编译出的 `.so` 签名不一致 → `lightning_indexer_metadata`
  等随机 500。修复：venv 级 `.pth`（`tileinfer_qwen4_cann_pin`）在**每个进程**把 `.P253` 前置并清影子包，
  并把 `TORCH_EXTENSIONS_DIR` 指到按 CANN 哈希的私有目录。`start_qwen4.sh` 的 soak 已验证 64/64 通过。
- **prefix caching**（测试陷阱，见 §5）。

## 4. 尝试与结论
### 4.1 Python 重组 HC（`hc_mix_opt.py`）：不采用
单算子微基准 T≥1024 快 15–23%，但**端到端持平**——80 次/前向的派发开销吃掉了收益。留下作为参考实现。

### 4.2 自建 CANN custom op（Phase A）：可构建、数值一致
用 vendored 的 P253 源（commit `a15db9d2`）构建 `text_gated_residual` custom op 成功，
`ascend950`，用 `ASCEND_CUSTOM_OPP_PATH` 加载，`[TGR-CUSTOM]` 打印证明执行的是自编 kernel；
数值与内置一致、性能对齐（T=3840 差 ~2%）。这条线目前不是主线，但构建链可用。

### 4.3 Triton combine+mix 融合（主线，真实有收益）
在 zxs 的 Triton mix 基础上新增 `_hc_combine_stats_kernel` + `hc_combine_mix`：把 combine 折进
mix 的第一遍（算 rstd 那遍），省掉单独的 combine kernel 和一趟 `[T,8192]` 往返；再用
`torch.library.custom_op` 包成可进图算子、替换 `AscendTextGatedResidual.combine_and_mix`（prefill 门控）。
- 单算子（T=3840）：融合 ~460–464 µs vs CANN combine+mix ~1072–1081 µs（≈0.43×）；数值 fused-vs-CANN `mixed_rel≈0.0026`。
- **端到端（真实 3840 prefill，见 §5 正确测法）**：基线 TTFT ~208 ms → 融合 ~176–186 ms，**约 −10~12%**；TPOT 持平/略好（~10.8–10.9 vs ~11.4）。远小于微基准 2.3×，因为 HC 只占整体一部分，但方向为正。

## 5. 测量陷阱（务必遵守，否则结论全错）
1. **必须关闭 prefix caching**：默认开启；固定 seed 的 bench 与重复的 4K prompt 会命中缓存，
   TTFT 看起来只有 84–104 ms 且毫无差异（真实 3840 prefill ≈208 ms）。用 `--no-enable-prefix-caching`，
   bench 每轮换 seed。曾因此得出“慢 22% / 持平 / 快 10%”的矛盾伪影。
2. **Triton 冷启动**：新进程首次跑该形状会 JIT，前 1–2 个基准轮偏慢（如 251/265 ms），稳态（rep3）才正常（~178 ms）。
   上线需**预热**。
3. **ABBA 顺序 + 中位数**：同机有 co-tenant，负载随时间漂移；同一臂两次可差 ~20 ms。必须 ABBA 顺序、丢首轮取中位数。

## 6. 更正记录（曾经的错误结论，已作废）
- “公开 ops-transformer 源码与 P253 二进制不匹配” → 错，源码逐字节一致；失败是本地 A1B4 常量实验导致。
- “两套 CANN 不能整体切” → 那是 torch 扩展缓存/包解析串扰，已用 pin + 私有缓存修复。
- “graph break 导致变慢” → 静态/动态 shape 实测 graph_break 均为 0。
- “编译模式慢 22%”“融合没用” → 均为 prefix caching + 跨窗口漂移伪影；真实是约 −10% 收益。
- “graph 模式影响 TTFT” → ACL graph 只捕获 decode；TTFT 差异来自 `--enforce-eager`（关 torch.compile）。

## 7. 代码位置与下一步
- 有效代码：`tileinfer/bridge/qwen4_hc.py`、`qwen4_hc_combine.py`、`qwen4_hc_combine_mix.py`、
  `qwen4_hc_stats_channel.py`；`tileinfer/providers/capability/hc_mix.py`、`hc_combine.py`；
  `tileinfer/models/qwen4_hc.py`。
- 复现/编排：`tools/qwen4_hc/ab_e2e.py`、`serve_qwen4.py`、`one_arm.sh`。
- 研究/未采用代码：`hc_mix_opt.py`、`hc_combine_bridge.py`、`hc_dispatch.py`、`bench_*`、`diag_*`、
  `reference.py`、`verify_dispatch.py`、`triton_hc/hc_mix.py`，已 ignore。
- 下一步（若要上线）：① Triton 预热避免冷启动；② 多窗口 ABBA 复核 −10%；
  ③ 数值门（C2 教师强制 / GSM8K）；④ 确认 prefill 走融合、decode 回退 CANN。

## 8. 融合我们的做法：单 op 的 combine+mix（已实现，待 A/B）

### 设计（与仓库 stage-2 的互补/重叠）
- 仓库：`bridge/qwen4_hc.py`（换 `.mix`）+ `qwen4_hc_combine.py`（换 `.combine`，其核**已产 rstd**）+
  `qwen4_hc_stats_channel.py`（combine→mix 用**设备键控侧信道 + stamp** 传 rstd，miss 回退）。
- 我们：新增 `bridge/qwen4_hc_combine_mix.py`，用**一个 custom op 接管 `combine_and_mix`**，
  内部直接调用 `hc_combine.plan/launch`（带本地 `rstd`）和 `hc_mix(..., rstd=)`——**rstd 进程内直传，
  去掉 channel/stamp/miss**。保留仓库的 down/up/up-resident kernel，不复制 kernel。
- 结论：**kernel 收益全部来自仓库（未动）**；我们只贡献“单 op 打包 + 去掉侧信道”。二者重叠在“省 stats 一遍”，
  互补在“仓库管 kernel、我们管 combine↔mix 的打包”。

### 开关
- `TILEINFER_QWEN4_HC_COMBINE_MIX=1` 启用（**默认 off**），`..._MIN_T`（默认 1024），
  `TILEINFER_DISABLE_QWEN4_HC_COMBINE_MIX=1` 关闭；已注册进 `compat_hooks` 的 `BRINGUP_HOOKS`。
- 仅 prefill（T≥min_t）、gate 存在、`_textgr_enabled`、NPU、非 capture；否则回退原方法。
- op 体**永不抛异常**（capture/plan miss/kernel error 内部回退 torch-combine + hc_mix）。

### 已验证（卡 2）
- **bitwise 等价两步路径**：`combined`、`mixed`、`injection` 均 `torch.equal`（T=1024/3840）；
  `combined` 也与 torch compose bitwise 相等。
- 与 `models/qwen4_hc.hc_mix_torch` 参考：`mixed rel≈0.003`（bf16），`inject max≈0.0078`。
- `torch.compile(fullgraph=True)` 通过，编译==eager（rel 0）。
- `install` fail-closed：env off→未安装；on→已 patch；`uninstall` 复原。
- 设备测试：`tests/test_qwen4_hc_combine_mix_device.py`（本 venv 未装 pytest，逻辑已用脚本跑通）。

### 待办
- **端到端 A/B**：仓库默认（stage-2 通道）vs 本融合（单 op），**关 prefix cache**、ABBA、3 轮中位数，
  比 TTFT/TPOT + C2。注意两者 bitwise 等价，预期差异仅“每次边界少一次 op/Python 调用”，量级很小；
  A/B 若在噪声内就保持默认 off。

### 8.1 A/B 语义更正：融合前 vs 融合后（不是对厂商）

- **融合前（A）**：仓库现有优化路径 = 仓库 Triton `HC.mix` + 仓库 Triton `combine` + stage-2 rstd 通道，**两个 op**。
- **融合后（B）**：我们的 `qwen4_hc_combine_mix`，**同一个 combine_and_mix 一个 op**，内部复用**同一套** Triton kernel。
- 公平性（编排器 `tools/qwen4_hc/ab_e2e.py` 固化）：
  - 两臂都通过 `TILEINFER_QWEN4_HC_FORCE_REPO_MIX=1` 装仓库 mix hook（默认启动不装），combine 默认 on；
  - 唯一变量 `TILEINFER_QWEN4_HC_COMBINE_MIX=0/1`；其余同配置（TP2、`FULL_DECODE_ONLY`、`--no-enable-prefix-caching`、每轮不同 seed）；
  - ABBA、丢首轮取中位数、同窗口；
  - **运行期校验**：B 臂必须满足 `kernel_fused>0 且 fallback==0 且 capture==0`（否则判无效并重试）；A 臂必须 `kernel_fused==0`。
- 注意：B 内部直接调 `hc_combine.plan/launch`（本地 rstd）+ `hc_mix(rstd=)`，因此与 A 的 stage-2 通道 bitwise 等价（已单机验证）。

### 8.2 修复 HC.mix 自检误报（2026-12-09）

**根因**：`tileinfer/bridge/qwen4_hc.py::runtime_gate` 先把张量转 **float64** 再 `F.cosine_similarity`；
Ascend 不支持 double（日志有 “Device do not support double ... cast to float”），在 vLLM profiling 的
退化/暖机数据上该 cosine 会**错误归一化，算出 >1（实测 2.118）**，于是“首次自检失败”→ 自我退役→ 退回 vendor。

**三方对拍证明数值本身是对的**：`vendor text_gated_residual`、Triton `hc_mix`、`models/qwen4_hc` 纯 torch 参考
在 T=8/128/1024/3840/16384 上两两 rel≈0.003（bf16），`cosine=1.0`——所以是**自检指标错，不是内核错**。

**修复**：`runtime_gate` 改用 **fp32** 且**手算 cosine**（`dot/(‖a‖‖b‖)`），零范数返回 `nan` →
被 `_inconclusive_reason` 判为 inconclusive（不退役），等真实输入再判。
- 位置：`tileinfer/bridge/qwen4_hc.py`（`runtime_gate` 的 dtype 与 cosine 计算）。
- 真实服务验证：暖机全零 → `inconclusive`（重试，不退役）；首个真实输入 → `first-call self check passed`
  （cosine 0.99999、max_ulp 0.25）；`capture probe passed`。

**影响**：此前“融合前”因误退实际是 vendor mix；修复后仓库 Triton mix 能正常安装，`融合前/后` 的 A/B 才有意义。
**遗留**：我们的 `qwen4_hc_combine_mix` 直接调 `hc_mix.hc_mix`，**绕过了该自检/退役状态**；建议后续让它
在仓库 mix 被退役时也 fail-closed。
