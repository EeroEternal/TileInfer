# tileinfer-research

TileInfer 的**可选研发发行版**，不进生产 wheel。它提供：

- `tileinfer.attention` / `tileinfer.kernels`：注意力 SDK 与 Ascend 内核；
- `tileinfer.models.dsv41`：DeepSeek-V4.1-Flash 的纯 torch 实现；
- `tileinfer.serving` / `tileinfer.testing` / `tileinfer.metadata` / `tileinfer.plan` /
  `tileinfer.utils`：SDK 与 legacy A/B 需要的 plan、bucket、观测与参考实现；
- `tileinfer.providers.fused_moe_oot`：v2 的 OOT FusedMoE 平台模拟（仅历史对照）。

## 安装

```bash
pip install tileinfer            # 生产包（模型支持层）
pip install ./research           # 可选研发包（与生产包文件集合不相交）
```

两个包共享 `tileinfer` 目录但**不重叠文件**：research 只补充子目录，不提供
`tileinfer/__init__.py`、`tileinfer/models/__init__.py`、`tileinfer/providers/__init__.py`。
因此卸载 research 不会删除生产文件。

## 开发

在仓库根目录运行测试即可：

```bash
.venv_v3/bin/python -m pytest tests/
```

仓库根 `conftest.py` 会在测试会话里把 `research/src` 挂到 `tileinfer`、`tileinfer.models`、
`tileinfer.providers` 的 `__path__` 上。这是测试设施：生产包本身不扫描 `research/`，也不读
指向外部检出的环境变量；未安装 research 时 `tileinfer.BatchAttention` 会以“可选依赖缺失”
报错。

## 边界

- 生产代码不得 import 本发行版；需要共享的实现（如 A/B 开关）放在生产包内。
- 本发行版不得成为 v3 serving 的必经依赖。
