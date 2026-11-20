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
PYTHONPATH=research/src .venv_v3/bin/python -m pytest tests/
```

`tileinfer/__init__.py` 通过 `pkgutil.extend_path` 接纳同名的 research 目录，未安装
research 时该机制不产生任何效果。

## 边界

- 生产代码不得 import 本发行版；需要共享的实现（如 A/B 开关）放在生产包内。
- 本发行版不得成为 v3 serving 的必经依赖。
