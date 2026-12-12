# P7 自然文本 prompt 集（2026-12-11）

用于回答“`spec.mtp` 是否应默认开启”的固定 prompt 集。**不要在这里加随机 token id**：
`docs/measurement-protocol.md` P7 规定，任何随机 token 序列上的投机数字只能标
PROVISIONAL，不能支撑默认开关的产品判决。

## 文件

| 文件 | 内容 | 规模 |
|---|---|---:|
| `p7_natural_20261211.jsonl` | 4 类 × 3 长度 × 2 语言的自然文本 | 24 |
| `p7_fixed_answers_20261211.jsonl` | 答案事先写死的 MCQ/精确题 | 20 |
| `PROVENANCE.md` | 指纹 + 逐条冻结表 + `--write` 变更历史 | — |
| `frozen/p7-zh-table-medium.txt` | 冻结的那一条原文（逐字节，无尾换行） | 2980 B |

`p7_natural_20261211.jsonl` 的每条记录：

```json
{"id":"p7-zh-code-short","order":0,"language":"zh","category":"code",
 "length":"short","tokens":195,"tokens_estimated":false,
 "tokenizer":"Qwen4-35B-A3B/AutoTokenizer(offline)","text_sha256":"...",
 "note":"...","source":"...","text":"..."}
```

- `tokens` 是用 `/home/models/Qwen4-35B-A3B` 的 tokenizer 离线 `encode(add_special_tokens=False)`
  的真实计数；`tokens_estimated` 全部为 `false`。若换 tokenizer，必须重跑 builder 并重新冻结 sha。
- `order` 固定为 0..23；测量时**不采样、不打乱**。轮转只转臂序（见协议 §2）。
- 长度带：短 80–200、中 850–1150、长 2800–3200 token；每类每带 2 条、每格 1 条。
- `note` 说明这条 prompt 为什么能压到接受率（局部可预测性、近并列、数值漂移、话题切换等）。

## 构建与校验（冻结语料）

```bash
# 默认就是 --check：从活文档重新生成，逐字节比对固化产物，任何差异都非零退出。
.work/qwen4/venv/bin/python tools/build_p7_prompts.py

# 只有显式确认才重写产物；会先打印将被改变的条目清单。
.work/qwen4/venv/bin/python tools/build_p7_prompts.py --write --i-know \
    --why '为什么这批语料要变（写进 PROVENANCE.md 的变更历史）'
```

`--check` **不写任何文件**。它比对的不只是“24 条还是 24 条”：逐条 `text` 的字节、
`text_sha256`、`tokens`、`source`，以及 `PROVENANCE.md` 里的逐条表。任何一项不一致都会
列出条目（`text_sha256` 前后值、字节差、token 差）并返回非零——**不会静默覆盖**。

`--write` 是唯一写入口：没有 `--i-know` 拒绝写，没有 `--why` 拒绝写，写之前打印将被改变的
条目；写完同时重写 `PROVENANCE.md` 的指纹与逐条表，并追加一条变更历史（时间、谁、改了哪几条、
为什么）。冻结记录见 `PROVENANCE.md`。

`p7-zh-table-medium` 是特例：它的 text **冻结**在 `frozen/p7-zh-table-medium.txt`
（= commit `96c22f9` 的原文，`text_sha256=de3a3237…`），不再随 `docs/optimization-registry.md`
漂移。该条 `source` 仍指向活文档的 anchor，只用于核对锚点仍然唯一。原因与经过写在
`PROVENANCE.md` §3 与变更历史里。

## 当前指纹

| 项 | 值 |
|---|---|
| 全文 sha256（规范值，逐字节） | `16cbcd070bf49f8e13ae04b464d1d9d67ed2e7491309c3d2a0249f06604a976f` |
| 内容 sha256（排除 `source`，规范值） | `b76a45366b886e8d3e805652e9d7e14a65e11697260e5f88796b26082f69c76c` |
| 旧全文 sha256（commit `96c22f9`，旧 `source` 路径） | `9383b44ee54015d1bd38ad099abcc6159e82dd9253100a0f7802398a2c525b87` |
| 固定答案集 | `6969ea1a4aca1c77c39b855083ba4252be6a7e2d0c628e3697149c1206f0d4cc` |

全文 sha 覆盖整份文件（含 `source`）；`source` 是元数据，文档合并会让它变而语料不变。
所以：**判“语料有没有变”用内容 sha，判“产物有没有被改过”用全文 sha**。把 7 条 `source`
还原成 `docs/design|docs/notes` 的旧路径即可复现 `9383b44e`，逐条 `text`/`tokens` 与本表相同。

改任何一条文本都必须走 `--write --i-know --why ...`；它会同时更新 `text_sha256`、`tokens`、
指纹和 `PROVENANCE.md`。逐条表是“防悄悄漂移”的核心：没有它，文档一改、生成器 rc 0、
24 条还是 24 条，而两次精度实验已经不可比了。

## 类别与假设

| 类别 | 预期接受率 | 主要风险 |
|---|---|---|
| code | 最高 | 标识符/数字选错是静默 bug |
| tabular | 最高（结构重复） | 数值错位 |
| prose | 中 | top1/top2 近并列，虚词/近义词翻转 |
| dialogue | 中高 | 话题切换处指代突然变长 |

这是**分层样本**，不是总体随机样本：它用来在四类文本上分别暴露分歧，而不是估计全网
自然文本的分歧率。0/24 的 95% 上界约 11.9%，所以协议把“≤2/24”写成产品门，不写成
总体零分歧的证明。
