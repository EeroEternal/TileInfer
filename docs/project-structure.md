# 项目结构

本文描述**当前**目录与职责边界。设计动机见 [architecture](architecture.md)；每个模型的
支持状态见 [status](status.md)；扩展方式见 [extending](extending.md)。

## 1. 两个发行版

| 发行版 | 内容 | 谁会装 |
|---|---|---|
| `tileinfer`（生产） | 声明、决策、provider registry、bridge（注册/启动/接入点）、CLI、观测 | 部署 vLLM + vllm-ascend 的机器 |
| `tileinfer-research`（可选） | 注意力 SDK、Ascend 内核、DeepSeek-V4.1、serving/参考实现 | 研发、基准、历史 A/B |

两者共享 `tileinfer` 包名，但**文件集合不相交**：

- research 不提供 `tileinfer/__init__.py`、`tileinfer/models/__init__.py`、
  `tileinfer/providers/__init__.py`；卸载 research 不会删除生产文件。
- 生产包**不扫描** `research/`，也不读任何指向外部检出目录的环境变量；安装时两个 wheel
  的文件落在同一个 `tileinfer/` 目录，未安装 research 时无任何影响。
- 拆分前的旧 provider 路径不保留 shim：旧 plan 仍可读取，但必须用 `tileinfer plan build`
  重新生成后才能安装。
- 开发检出的 `research/src` 由仓库根 `conftest.py` 在测试会话里显式挂载（`__path__`
  追加），这是测试设施，不是生产代码路径。
- 生产代码不得 import research 模块（`tests/test_layer_deps.py` 里有一条 AST 守卫）；
  需要共享的实现放在生产包内，例如 A/B 开关在 `tileinfer/providers/flags.py`。

打包校验：

```bash
python -m pip wheel --no-deps -w /tmp/wheels .
python -m pip wheel --no-deps -w /tmp/wheels ./research
# 两个 wheel 的 namelist 交集必须为空
```

## 2. 生产包

```text
tileinfer/
├── __init__.py          # 版本 + 历史名字的懒加载 alias（research 缺失时给出明确错误）
├── contracts/           # 契约：capability、manifest、plan、gap
├── manifests/           # 每个模型一份声明；checkpoint 识别（arch/model_type）
├── resolve/             # probe + 纯函数决策（默认 tileinfer_first，vendor_first 可回退）
├── providers/           # 缺口实现 + 已验证的性能替换 + 统一 registry + flags
│   ├── capability/      #   能力级实现（moe.py、state/{mamba2,short_conv}.py）
│   ├── candidates.py    #   candidate 声明（纯数据；当前 Nemotron 的 Mamba2/MoE）
│   ├── vendor.py        #   声明：厂商默认
│   ├── global_.py       #   声明：全局默认
│   ├── catalog.py       #   声明：模型作用域（route-O）
│   └── registry.py      #   唯一查询入口
├── models/              # engine-free 辅助：state_layout、lfm3 config compat
├── bridge/              # 唯一允许 import vLLM/vllm-ascend 的包
│   ├── install.py       # vllm.general_plugins 唯一入口
│   ├── autostart.py     # create_model_config 决策 + 前置注册；create_engine_config 复核
│   ├── model_adapters.py# config → model → parser 的有序注册管线
│   ├── seams.py         # 6 个接入点安装（幂等、失败可见）
│   ├── impl_table.py    # 计划驱动的算子/模型表替换
│   ├── models/          # 路线 O 模型实现（lfm3、muse_glimmer/）
│   └── parsers/         # 推理通道解析器（atem.py，旧路径保留 re-export）
├── cli/                 # tileinfer plan build|show|verify、tileinfer doctor
└── observ/              # 计数与算子审计
```

职责红线：

- `resolve/`、`contracts/`、`manifests/` 不 import vLLM / torch_npu / vllm-ascend，可在
  CPU 上测（`test_engine_free_layers_never_import_the_engine`）。
- 只有 `bridge/` 可以 import 上游；只有它注册 `vllm.general_plugins`，**不注册平台插件**。
- 决策只输出 Plan/GapReport，不安装任何东西；安装只由 bridge 按 Plan 执行。
- 未纳管模型不注入；已纳管但必需适配无法满足则拒绝启动，不做“带病注入”。

## 3. research 包

```text
research/
├── pyproject.toml       # 发行版 tileinfer-research，namespace find over src/
├── README.md
└── src/tileinfer/
    ├── attention/       # BatchAttention、后端、SDK
    ├── kernels/         # Ascend 内核（attention/moe/gdn/sampling）
    ├── models/dsv41/    # DeepSeek-V4.1-Flash 纯 torch 实现
    ├── providers/fused_moe_oot.py
    ├── serving/         # buckets/planner/step/phases/flags 兼容 shim
    ├── testing/         # 参考实现与测试工具
    ├── integrations/    # 预热
    ├── metadata.py plan.py utils.py
```

开发期测试：

```bash
PYTHONPATH=research/src .venv_v3/bin/python -m pytest tests/
```

`pyproject.toml` 的 pytest `pythonpath` 已包含 `research/src`，直接 `pytest` 即可。

## 4. legacy

`legacy/` 冻结：不在 wheel、不可 import、只减不增。它仍 import 生产包与 research 包的部分
模块（例如 `tileinfer.serving.flags` 已由 research 的 shim 转接到
`tileinfer.providers.flags`），因此不能把旧路径当作“无兼容成本”直接删除。

## 5. 测试布局

- `tests/`：生产测试；`tests/test_layer_deps.py` 同时守“生产不 import research”和
  “research 不覆盖生产 package 文件”。
- 设备相关用例用 marker（`npu`、`tilelang`）并在无设备时 skip。
- 已知的跨文件顺序污染见 [status](status.md)；验证时按文件单独跑，不要用一次总
  `pytest` 的红绿掩盖。
