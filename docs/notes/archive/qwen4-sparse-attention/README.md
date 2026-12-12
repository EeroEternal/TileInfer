# Qwen4 sparse attention — archived detail

这些文件是 **2026-12-11 之前的原始记录**，内容已合并到：

- `docs/notes/qwen4-sparse-attention.md`

保留原因：里面有完整的 per-op profile、源码审计、实验日志和逐位验证细节，新的总表只摘录
了结论与关键数字。新增结论请写到总表；不要在这里继续追加，避免再次出现“结论在 A、数据在 B”
的分裂。

| 文件 | 原始内容 |
|---|---|
| `qwen4-gbsa-optimization-final.md` | GBSA 全链路 profile、G2、store、负结果 |
| `qwen4-indexer-attention-baseline.md` | indexer/attention baseline、TopK、int8、sorted、aux、MTP 条件 |
| `qwen4-gbsa-union-fuse.md` | pack + QsaUnionInputs 融合的设计与逐位证据 |

原文件中的旧路径（`docs/notes/qwen4-gbsa-*.md`）在引用时请改到本目录或总表。
