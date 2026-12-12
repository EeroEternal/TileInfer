# TileInfer

TileInfer 的目标是补齐 **vllm-ascend 的模型支持**：让 vllm-ascend 尚未支持或支持不完整的模型，在昇腾硬件上通过 vLLM 正确运行，并以标准 OpenAI API 对外服务。

当厂商路径缺少模型实现、配置兼容、输出协议解析或必要算子时，TileInfer 提供相应的适配，并将这些适配接入标准 vLLM 启动和推理流程。**TileInfer 不是独立的推理引擎，也不替换 vllm-ascend 的平台层。** vLLM 继续负责调度与执行，vllm-ascend 继续负责设备、worker、KV cache 和图捕获。

## 这个仓库能做什么

| 用户遇到的问题 | TileInfer 提供的支持 |
|---|---|
| 模型没有可用的 vLLM/vllm-ascend 实现 | 提供树外模型实现，并注册到 vLLM；当前代表为 MuseGlimmer 和 LFM3 |
| 模型需要额外的配置或输出协议适配 | 提供 transformers 配置兼容、模型配置和 reasoning parser，例如 MuseGlimmer 的 ATEM parser |
| 厂商路径缺少模型所需的特定能力 | 提供按需安装的 Provider，例如 LFM3 的 short-conv 实现 |
| 厂商实现能跑但存在可优化瓶颈 | 在 C1–C4 和端到端 A/B 通过后，用自研算子/注意力替换厂商默认路径，保留厂商作为基线 |
| 不确定模型在当前环境能否部署 | 根据模型声明和环境生成 DeploymentPlan 或 GapReport，说明可用路径和未满足能力 |
| 希望继续使用现有 vLLM 服务方式 | 通过 vLLM 插件接入，继续使用 vLLM 的服务入口和 OpenAI 兼容 API |

## 项目目标

- **扩大昇腾上的模型覆盖范围**：把更多原本无法在 vllm-ascend 上运行的模型，变成有真实权重验证的可用模型。
- **把“能运行”推进到“可交付”**：除启动和生成外，还验证输出正确性、图捕获、并行和性能，明确每个模型的支持边界。
- **优先使用我们已经验证的实现**：厂商路径是基线和回退；当自研算子/注意力通过 C1–C4 与同窗口端到端 A/B 后，默认选我们的实现。
- **保持标准 vLLM 使用体验**：用户不需要改用另一套推理引擎或请求协议，模型适配由 TileInfer 在 vLLM 启动流程中完成。

## 实现原则

- **优先使用已验证的实现**：厂商能跑的能力不默认重复实现；只有自研实现通过 C1–C4 和端到端 A/B、证明正收益后，才替换厂商默认路径。
- **只补明确缺口，或证明收益的替换**：通过模型声明、环境探测和部署计划选择必要的 Provider 或模型适配；没有证据的替换回退厂商。
- **结果可解释**：部署选择、未满足能力和安装动作均可审计。
- **支持以证据为准**：能启动不等于完整支持；正确性、图捕获和性能分别验证。

## 当前状态

当前仓库采用 v3 架构，验证栈为 **vLLM 0.23.0 + vllm-ascend 0.23 + CANN 9.3**，主要面向 Ascend 950。以下是当前交付口径的摘要；精确环境和验证证据以 [决策日志](docs/decision-log.md) 与 [优化登记表](docs/optimization-registry.md) 为准。

| 模型 | 角色与适配方式 | 当前结论 |
|---|---|---|
| Qwen3.6-35B-A3B | 厂商路径控制模型 | 4K–128K 的 C1–C4 已验证；262K 不声明支持 |
| MuseGlimmer-30B | 树外模型实现，text-only | 单卡和 TP=2 的 C1–C4 已验证 |
| LFM3-1.7B | 树外模型实现 + short-conv Provider | C1–C4 已有验证记录 |
| Nemotron-3.5-30B-A3B | 厂商模型 + config/Provider bring-up | 仍属候选适配，不作为正式可交付能力 |

C1–C4 分别表示“能运行、结果正确、图捕获有效、性能达到门槛”。完整定义和适用条件见[验收文档](docs/acceptance.md)。

## 工作方式

```text
模型声明 manifests
        +
运行环境与启动参数
        ↓
   resolve 决策
        ↓
DeploymentPlan / GapReport
        ↓
bridge 按计划注册模型、Provider、配置和兼容钩子
        ↓
vLLM + vllm-ascend 执行推理
```

TileInfer 只注册 `vllm.general_plugins`，不注册 `vllm.platform_plugins`。平台所有权始终属于 vllm-ascend。

核心目录如下：

| 目录 | 职责 |
|---|---|
| `tileinfer/manifests/` | 模型事实和适配需求声明 |
| `tileinfer/resolve/` | 环境探测、能力匹配与部署决策 |
| `tileinfer/contracts/` | Manifest、Plan、Provider 等数据契约 |
| `tileinfer/providers/` | Provider 声明与不依赖引擎的实现 |
| `tileinfer/bridge/` | 唯一允许接入 vLLM/vllm-ascend 的适配层 |
| `tileinfer/cli/` | 计划构建、校验和诊断命令 |
| `docs/` | 开发规范、优化登记表、决策日志、归档索引、扩展指南与验收标准 |

仓库还包含早期 kernel、独立 SDK 和研究代码。它们不属于上述 v3 生产调用链，历史 v1/v2 实现位于 `legacy/`，不参与主包构建和测试。

## 安装

TileInfer 安装在已经配置好的 vLLM/vllm-ascend 环境中，不负责安装或替换 CANN、torch_npu 和厂商平台包。

```bash
git clone <repository-url> TileInfer
cd TileInfer
python -m pip install -e .
```

开发工具：

```bash
python -m pip install -e '.[dev]'
```

安装后只有一个 vLLM 插件入口：

```text
vllm.general_plugins → tileinfer.bridge.install:install
```

注意力 SDK、Ascend 内核和 DeepSeek-V4.1 等研发模块在可选发行版里，部署不需要安装：

```bash
python -m pip install ./research   # 可选：tileinfer-research
```

两个发行版共享 `tileinfer` 包名但文件互不重叠，卸载研究包不会影响生产文件；分层与 import 边界见
[开发规范](docs/development-rules.md) §1。

模型运行前请核对对应运行手册中的 Python、transformers、CANN、权重和硬件要求，不要假设不同版本的组合已经验证。

## 快速开始

下面是 MuseGlimmer-30B 的启动示例。完整环境准备、权重校验、TP=2 和验收命令见 [归档索引](docs/archive-index.md)（`quickstart-muse-950.md`）。

```bash
export TILEINFER_MANIFEST=muse_glimmer

python -m vllm.entrypoints.openai.api_server \
  --model /path/to/Muse-Glimmer-30B \
  --served-model-name muse \
  --trust-remote-code \
  --max-model-len 32768 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.85 \
  --reasoning-parser atem \
  --port 8360
```

请求检查：

```bash
curl -s http://127.0.0.1:8360/v1/models

curl -s http://127.0.0.1:8360/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse",
    "messages": [{"role": "user", "content": "1+1=?"}],
    "max_tokens": 64,
    "temperature": 0
  }'
```

其他模型必须按各自声明和验证边界启动，不能仅替换模型路径后假定可用。

## 诊断与部署计划

```bash
tileinfer --help
tileinfer plan build --model /path/to/checkpoint --out plan.json --tp 1
tileinfer plan show plan.json
tileinfer plan verify plan.json
tileinfer doctor
```

`GapReport` 表示当前声明和环境下的能力缺口；它不等于已经存在可安装的适配实现。候选 Provider 仅用于内部 bring-up，不应被当作正式支持。

## 文档

- [开发规范](docs/development-rules.md)：分层与 import 边界、允许的实现手段、提交与证据规则
- [优化登记表](docs/optimization-registry.md)：唯一判死依据；已采纳项与开放项
- [决策日志](docs/decision-log.md)：每一条判决一行（数字、证伪条件、全文位置）
- [验收标准](docs/acceptance.md)：C1–C4 和性能比较口径
- [扩展指南](docs/extending.md)：新增模型、Provider 和适配点
- [性能设计契约](docs/perf_design_contract.md)：提性能改动前必须过的下界臂
- [归档索引](docs/archive-index.md)：已退役的 153 篇文档怎么按 sha 取回

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE)。[reference/vllm-0.23/](reference/vllm-0.23/) 保存用于核对 API 的 vLLM 0.23 参考源码，不参与 TileInfer 的生产安装。
