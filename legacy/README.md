# legacy/ — 冻结快照

这里存放**不在主树、不参与构建**的历史实现，按版本分目录：

| 目录 | 内容 | 状态 |
|---|---|---|
| `legacy/`（本层） | v1：旧 vLLM-Ascend 适配器、补丁、内核模块、测试、脚本 | 冻结，不再改动 |
| `legacy/v2/` | v2：`tileinfer/vllm/` 整棵后端树 + 只测 v2 的测试/脚本/benchmark + 两个 import v2 的 DSV41 脚本 | 2026-11-16 归档，源码级参考 |

v2 的说明见 [`v2/README.md`](v2/README.md)。v3 的规则见
[`docs/development-rules.md`](../docs/development-rules.md)。

## 为什么留着

1. **A/B 参考**：v1/v2 都能跑，用来回答“厂商在这条形状上是真不行，还是只是慢”。
2. **历史对照**：性能与数值回归需要旧实现做基线，删掉就失去对照。

## 边界

* **不打包**：生产 `pyproject.toml` 只包含 `tileinfer*`，`pip install tileinfer` 不会带上
  `legacy/`；research 发行版也不包含它。
* **不测试**：不参与 `pytest tests`，CI 也不跑。
* **不回收**：新代码不得 `import legacy.*`，也不得再往这里加东西——它只会缩小，不会长大。
  主树的守卫（`tests/test_layer_deps.py`、`tests/test_v3_*`）保证 v3 live 路径不引用 v2。
* **方向是单向的**：主树不依赖 legacy；但 legacy 反向依赖主树，不能当作“自包含快照”。
  已知依赖：`tileinfer.contracts`/`tileinfer.providers`（共享 Provider 实现）、
  `tileinfer.serving.flags`（现由 research 的 shim 转接到 `tileinfer.providers.flags`）、
  `tileinfer.kernels`/`tileinfer.attention`（research 发行版），以及 `tileinfer.bridge` 的
  少量安装辅助。删除或移动主树模块前必须先用下面的复现环境跑一次 legacy 导入烟测。

## 复现环境

legacy 不做数值承诺，只保证“能 import、能起旧配置”。复现时固定一个 Git 快照，不要用
latest 主树：

```bash
git worktree add /tmp/tileinfer-legacy <commit-or-tag>
cd /tmp/tileinfer-legacy
python -m venv .venv && . .venv/bin/activate
python -m pip install -e .            # 生产包
python -m pip install ./research      # 旧 SDK / kernels / serving
python -m pytest legacy/tests -q      # 仅 legacy 自带的离线用例（无设备时自动 skip）
```

生产包与 research 包共享 `tileinfer` 包名但文件不相交，两个都装才能覆盖 legacy 的 import
面；只装生产包时 legacy 的 SDK 路径会以“缺少可选依赖”报错，这是预期行为。

## 什么时候删

确认不再需要 A/B 对照、且没有外部脚本引用 `legacy/` 之后，整个目录可以直接删除——它没有
主树依赖，删掉不需要改 v3 代码。
