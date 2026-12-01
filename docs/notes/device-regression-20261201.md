# 2026-12-01 单卡/TP 设备回归（C1–C3）

> 目的：在“一个 capability 允许多个 default、`covers` 全键匹配、显式 plan 可在子进程安装”
> 三处改动之后，确认已声明模型没有从“能跑/跑对/能上图”退化。**本轮不重跑 C4**：C4 是
> 同窗口端到端性能门，必须单独预约安静窗口；本文只更新 C1–C3 的设备证据。
>
> 环境：单机 4×Ascend950PR（86 GB HBM/卡），CANN 9.3.0，vLLM 0.23.0，vllm-ascend 0.23.0。
> LFM3/Muse 使用临时 `transformers 5.17.0` overlay（`PYTHONPATH`，不写共享 venv）；
> Qwen 使用 venv 自带的 4.57.6。所有服务只占本轮指定的卡，结束后已释放。

## 1. 复现入口

```bash
source scripts/env-ascend102.sh

# LFM3（单卡；需要 transformers 5.17 overlay）
PYTHONPATH="/tmp/ti-tf517:${PYTHONPATH}" \
  .venv_v3/bin/python tools/device_smoke.py \
  --manifest lfm3_1_7 --model-path /home/models/LFM3-1.7B \
  --port 8399 --gpu 0.20

# Muse（TP=2；Muse 的 ATEM parser 必须显式打开）
PYTHONPATH="/tmp/ti-tf517:${PYTHONPATH}" \
  .venv_v3/bin/python tools/device_smoke.py \
  --manifest muse_glimmer --model-path /home/models/Muse-Glimmer-30B \
  --port 8396 --tp 2 --gpu 0.85 \
  --extra-arg=--reasoning-parser --extra-arg=atem

# Qwen（控制模型，vendor-only plan 不会注入 TileInfer）
.venv_v3/bin/python tools/device_smoke.py \
  --manifest qwen3_6 --model-path /home/models/Qwen3.6-35B-A3B \
  --port 8397 --gpu 0.96
```

`tools/device_smoke.py` 读取 manifest 的 `benchmark.api` 决定走
`/v1/chat/completions` 还是 `/v1/completions`；C2 的数值容差取自
`benchmark.tolerance` / `tolerance_tp`（没有声明时用 1e-4 的冻结样本舍入地板；
token 身份和 top-5 集合仍要求精确）。图计数优先读 TileInfer 的 metrics 快照；
vendor-only plan 没有注入，则回退到厂商自己的 `Capturing CUDA graphs` /
`Replaying aclgraph` 日志，并在结果里标 `source="vendor-log"`。

## 2. 结果

| 模型 | 配置 | C1 ready | C2 首 token / top-1 差 | C2 top-5 | C3 | 结论 |
|---|---|---:|---|---|---|---|
| LFM3-1.7B | TP=1，4K | 28 s | `" Paris"` / **1.18e-3**（`logprob_abs_tol=0.1`） | 5/5 同集合，max 0.0613 ≤ 0.1 | **6 图**，`fallback=0` | ✅ C1/C2/C3 |
| MuseGlimmer-30B | TP=1，4K | 68 s | `" Paris"` / **3.7e-5**（`tolerance=1e-3`） | 5/5 同集合，max 0.059 ≤ 0.1 | **6 图**，`fallback=0` | ✅ C1/C2/C3 |
| MuseGlimmer-30B | TP=2，4K | 70 s | `" Paris"` / **1.138e-3**（`tolerance_tp=2e-3`） | 5/5 同集合，max 0.0582 ≤ 0.1 | **6 图**，`fallback=0` | ✅ C1/C2/C3 |
| MuseGlimmer-30B | TP=4，4K | 62 s | `" Paris"` / **4.176e-3** | 5/5 同集合，max 0.0635 ≤ 0.1 | **6 图**，`fallback=0` | ✅ C1/C3；**C2 不声明**（超出 TP 容差） |
| Qwen3.6-35B-A3B | TP=1，4K | 70 s | `"Here"` / **4.4e-7**（chat 端点） | 5/5 同集合，max 4.4e-7 | 厂商 3 PIECEWISE + 3 FULL，`Replaying aclgraph`；TileInfer 未注入 | ✅ C1/C2/C3 |
| Qwen3.6-35B-A3B | TP=2，4K | 80 s | `"Here"` / 3.41e-3 | 5/5 同集合，max 0.503 | 厂商图上图/回放；TileInfer 未注入 | ✅ C1/C3；C2 N/A（无 `tolerance_tp`） |

Qwen 的 C2 必须走 chat：冻结样本来自
`docs/notes/m0-baseline.md` 的 `messages` 请求；用 `/v1/completions` 发送同一个
`prompt` 会得到首 token `" Paris"`，不是 `"Here"`。本轮已在 manifest 里补
`benchmark.api="chat"` + `messages`，并在 `ModelManifest.validate()` 里要求
chat 样本必须带 messages。

## 3. 本轮发现并修复的问题

1. **显式 plan 在 EngineCore/worker 被按 `single` 误拒。**
   TP=2 启动时 API server 进程按 `tp` 生成 plan 并安装成功，但 EngineCore 进程加载
   `TILEINFER_PLAN` 后，`_plan_axes()` 只能 `probe()` 到 `single`，parallel gate 直接拒绝，
   导致 worker 里模型配置类没有注册；Muse TP=2 首轮因此报
   `Unrecognized configuration class MuseGlimmerHFConfig for AutoModel`。
   修复：`install._plan_axes(plan)` 优先使用 plan 记录的轴；真正的 `VllmConfig` 构建后仍有
   `autostart.verify_final_config()` 复核，不会掩盖并行不匹配。
   回归：`tests/test_autostart.py::test_explicit_tp_plan_installs_in_a_process_without_engine_args`。

2. **Qwen 的 C2 样本没有声明请求形态。**
   manifest 只写 `prompt`，但冻结值来自 chat；C2 跑成 completion 就会误判。
   修复：`benchmark.api` + `messages`，校验器强制 chat 样本带 messages；Qwen 单卡
   chat 复跑首 token `Here -0.0302656`、top-5 全同。文档口径已补到
   `docs/acceptance.md` §2 和 `docs/verification-matrix.md`。

3. **Muse 的 TP 容差没有限定适用 TP。**
   `tolerance_tp` 原意是 TP=2 的声明值（2e-3），但 TP=4 实测 top-1 差 4.18e-3。
   修复：`tolerance_tp.verified_tp=[2]`；TP=4 只声明 C1/C3，不把“token 集合相同”写成
   “TP=4 跑对”。这不是放宽门，而是把声明范围收窄到实测通过的那个配置。

## 4. 仍未验证 / 不在本轮范围

- **C4**：三个模型的 C4 仍引用既有证据（Muse 2026-11-19 绝对门、LFM3 conc=1 参考、
  Qwen 控制模型基线），本轮没有在安静窗口做同窗口 A/B，不能声称“C4 已复跑”。
- **Qwen 262K L5**：既有证据是失败（TPOT 1.1019×、吞吐 0.9076×）；本轮 4K 回归不覆盖。
- **Qwen TP=8**：本机只有 4 卡，且既有 TP=8 首个请求挂起（shared-memory broadcast
  starvation），需要 8 卡环境单独定位。
- **MTP**：Qwen/Muse 的 MTP 组合未在本轮验证；Muse 的 checkpoint 无 MTP，显式 N/A。
- **Vision**：两个多模态模型的图像输入未在本轮验证，状态仍是 `not_verified`。
- **Nemotron**：仍是 candidate/unregistered；`plan build` 还不能按 manifest 解析该
  checkpoint，C4 缺失，未在本轮作为“已实现模型”验收。

## 5. 附：原始结果文件

本机 `/tmp/ti-smoke-*.json` 保留了上述每次运行的完整 JSON（C1 ready、C2 的
top-1/top-5 差值、C3 的图计数与回退数）；日志在 `/tmp/tileinfer-smoke-*.log`。
