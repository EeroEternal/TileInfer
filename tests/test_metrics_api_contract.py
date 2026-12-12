"""``metrics`` 的对外 API 与调用方必须一致 —— 本轮起服即死回归的机械化防线。

事故：删 `record_slot_cache` 时按"切到文件末尾"操作，连带删掉 `record_capture_done`，
而 `seams.py` 仍在调用它。13 个测试全绿，因为没有测试 import `seams`；错误只在
真实起服时以 `RuntimeError: module has no attribute ...` 暴露，一次冷启动 3 分钟。

这里的断言不看"有没有人 import"，而是**静态解析调用方 AST**：凡 `metrics.<name>` /
`from ... import metrics` 后的属性访问，都必须在该模块里存在。零设备成本。
"""
from __future__ import annotations

import ast
import pathlib

import pytest

from tileinfer.bridge import metrics


def _metrics_attribute_uses() -> dict[str, list[str]]:
    """``{attr: [引用它的文件...]}``，全部来自静态 AST，不执行。"""
    uses: dict[str, list[str]] = {}
    root = pathlib.Path(__file__).resolve().parent.parent / "tileinfer"
    for path in root.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:  # pragma: no cover - a parse error is the other check's job
            continue
        # 模块级别的 `from ..bridge import metrics as m` 别名也要认
        # 只认指向 ``tileinfer.bridge.metrics`` 的绑定。``observ/npu_metrics.py`` 里也有一个
        # 叫 ``metrics`` 的对象（是它自己的 dict），按模块名放行会把它算进来 —— 那正是
        # "扫描器误报"的典型形态：检查器比被检查代码更不可靠，就越查越假。
        aliases: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            mod = node.module or ""
            if mod.endswith("bridge.metrics") or (node.level and mod == "metrics"):
                for a in node.names:
                    aliases.add(a.asname or a.name)
            elif mod.endswith("bridge") or (node.level and mod in {"", "bridge"}):
                for a in node.names:
                    if a.name == "metrics":
                        aliases.add(a.asname or "metrics")
        if not aliases:
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in aliases
            ):
                uses.setdefault(node.attr, []).append(str(path))
    return uses


def test_every_metrics_attribute_used_by_the_bridge_exists() -> None:
    uses = _metrics_attribute_uses()
    assert uses, "静态扫描没找到任何 metrics 用法，说明扫描本身坏了"
    missing = {name: where for name, where in uses.items() if not hasattr(metrics, name)}
    assert not missing, f"metrics 缺少被调用的属性：{missing}"


@pytest.mark.parametrize(
    "name",
    ["record_capture", "record_capture_done", "record_dispatch", "record_attention_backend"],
)
def test_the_seam_facing_recorders_are_present(name: str) -> None:
    """这四个是 `seams.py` 在 ACLGraph 捕获路径上直接调的；少一个就起不了服。"""
    assert callable(getattr(metrics, name, None)), name
