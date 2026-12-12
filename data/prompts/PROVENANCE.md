# P7 固定语料：来源与冻结记录（PROVENANCE）

> 本文件的指纹与表格由 `tools/build_p7_prompts.py --write` 生成，**不要手改**。
> 对 `data/prompts/*.jsonl` 的任何改动都必须走 `--write --i-know --why ...`，
> 并在第 5 节留下一条变更历史。`--check`（默认）从活文档重新生成并逐字节比对，
> 有任何差异就非零退出——**不会静默覆盖**。

## 1. 产物指纹

```text
artifact        data/prompts/p7_natural_20261211.jsonl
rows            24
bytes           122669
sha256_full     16cbcd070bf49f8e13ae04b464d1d9d67ed2e7491309c3d2a0249f06604a976f
sha256_content  b76a45366b886e8d3e805652e9d7e14a65e11697260e5f88796b26082f69c76c
legacy_full     9383b44ee54015d1bd38ad099abcc6159e82dd9253100a0f7802398a2c525b87
answers         data/prompts/p7_fixed_answers_20261211.jsonl
answers_sha256  6969ea1a4aca1c77c39b855083ba4252be6a7e2d0c628e3697149c1206f0d4cc
generator_sha   51deb06ef0d085a05ecf5124b7240e4e6775a7a3029cfbc59a24ec864c38f97c
tokenizer       Qwen4-35B-A3B/AutoTokenizer(offline)
frozen_at       2026-12-11T19:00:00+08:00
frozen_by       killerleon94
```

> `sha256_full` 覆盖整份 JSONL 的每一个字节（含 `source`）；`sha256_content` 排除
> `source` 字段，只覆盖 `text`/`tokens`/`note` 等语料字段。文档合并只会让 `source`
> 里的路径变化，因此**判断“语料有没有变”用 `sha256_content`，判断“产物有没有被改过”
> 用 `sha256_full`**。`legacy_full` 是 commit 96c22f9 时的全文 sha（旧 `source` 路径）；把 7 条
> `source` 还原成 docs/design|docs/notes 的旧路径即可复现它，逐条 `text`/`tokens` 与本表相同。

## 2. 逐条冻结表

<!-- BEGIN PROMPT TABLE (generated; do not hand-edit) -->
| # | prompt_id | text_sha256 | tokens | bytes | source | text_origin | origin_sha256 |
|---:|---|---|---:|---:|---|---|---|
| 0 | `p7-zh-code-short` | `1ad8300ca4df1c9f6fc56ecf32c6226fa8463ecbd227f3d419d216e5805c2487` | 195 | 520 | `repo:tools/hc_dot_config_sweep.py#背景（已确立` | `repo` | `b8c1e7a4cc8b139a5bf5d0941bc1dc05449cff259872ebde79f480d6391ee550` |
| 1 | `p7-zh-code-medium` | `a51c73ecea9aaeb04a68ebf0fc2907128a09bf704ee713899d704e8da115cfbb` | 1137 | 4023 | `repo:tools/hc_dot_config_sweep.py#def ulp_report` | `repo` | `b8c1e7a4cc8b139a5bf5d0941bc1dc05449cff259872ebde79f480d6391ee550` |
| 2 | `p7-zh-code-long` | `4e02267568b742d163c8a91eb42fb5657adc190ed83e55fad2aefc05c55a54bd` | 3196 | 10704 | `repo:tools/hc_dot_config_sweep.py#def main() -> int:` | `repo` | `b8c1e7a4cc8b139a5bf5d0941bc1dc05449cff259872ebde79f480d6391ee550` |
| 3 | `p7-en-code-short` | `6508d00e3c57738c0d4efee98015ce09ebc1df47a263d0b570d4aee8e5c94606` | 198 | 700 | `repo:tools/device_lane.py#def read_state` | `repo` | `3192ddd609eb91750b537684d70e6069aff30ccbd62f416023f751f7f7da0bae` |
| 4 | `p7-en-code-medium` | `66547a688b107b016cf863e8dad8fc978b7a45d4db943622cc7fb877dee0aac6` | 1131 | 4294 | `repo:tileinfer/bridge/qwen4_hc.py#def _check_args` | `repo` | `f494e74d01073f15dabef261b6f5618a09fb0dd3508a49e220ea603c9eaca630` |
| 5 | `p7-en-code-long` | `56b99552f850a3f4e97e36bf406c00ac32a14c9dcfafaefbba4acd10b40f572a` | 3198 | 11703 | `repo:tools/mtp_quality.py#def start_arm` | `repo` | `c1742128f7c5ddb25beb4b1f9d8c645cbdc015c19e6ecbcff14beb6c07cef05b` |
| 6 | `p7-zh-prose-short` | `564606264335184eab7590c25cf165f1abbafcd2eebdd74a9cbf1bc27aa81f2a` | 182 | 585 | `repo:docs/topics/decisions.md#### 0.1 一句话` | `repo` | `2a7067ef18649a6fda6033d7c889bb6fe7fc43bcf8adf128be590c201dff4326` |
| 7 | `p7-zh-prose-medium` | `95e15a57dd76693927f0ca146bf8c9a38b5ca24db534d4882abad6fae98c5e34` | 1104 | 2899 | `repo:docs/topics/decisions.md### §2 L1 (a)` | `repo` | `2a7067ef18649a6fda6033d7c889bb6fe7fc43bcf8adf128be590c201dff4326` |
| 8 | `p7-zh-prose-long` | `e7d5bf59001fff7901f98aa1618057b165ff3f5bc04b41155448a2f7bd9b8214` | 3128 | 8059 | `repo:docs/topics/decisions.md### §1 两个测得的定律` | `repo` | `2a7067ef18649a6fda6033d7c889bb6fe7fc43bcf8adf128be590c201dff4326` |
| 9 | `p7-en-prose-short` | `45d98189effb8436decbde8ad7d3164de44e8bbb8559bae1011a33d1f78894be` | 98 | 258 | `repo:docs/topics/step_ledger.md### 5. Where` | `repo` | `16500398233e6f2b4efc90883b21764f522bb17166d1240396791807c3e0f979` |
| 10 | `p7-en-prose-medium` | `397604e62dfe36c65c5a72d357a5bed379792c98d57e5fad5e51824e9dc6b60a` | 1143 | 4051 | `repo:docs/topics/platform_facts.md### 2. Shape` | `repo` | `08483f01448e4870c0a4bcf6796295e8b3a331c2d6aa9b2c4b8a51f2521cf3fd` |
| 11 | `p7-en-prose-long` | `e58fa1ab10f9b2ea3648afdce170f97064f88f67e175c491d888c33d00978f44` | 3026 | 8437 | `repo:docs/topics/step_ledger.md### 2` | `repo` | `16500398233e6f2b4efc90883b21764f522bb17166d1240396791807c3e0f979` |
| 12 | `p7-zh-table-short` | `fa84c02c3d29f119a8206e2b2b73bac239e8eb1d1517bdfce0362a0e3808234c` | 181 | 598 | `repo:docs/optimization-registry.md### §2.5` | `repo` | `9b79255943a287391be0d504338f5f289bc6a8bf0cbc018cbac66e7040d3fa76` |
| 13 | `p7-zh-table-medium` | `de3a3237272758ceb015fd34a0ecacf74368e5a13140e19963dce15467690613` | 1143 | 2980 | `repo:docs/optimization-registry.md### §2.7.3 扁平 grid 实验` | `frozen:data/prompts/frozen/p7-zh-table-medium.txt` | `de3a3237272758ceb015fd34a0ecacf74368e5a13140e19963dce15467690613` |
| 14 | `p7-zh-table-long` | `37d8872a45c391a7c677ae5ced8c5831eb6e0decc14534fc8a3938bd1c2ffc63` | 3144 | 7424 | `repo:docs/optimization-registry.md### §2.6 MoE 路线 B 打通` | `repo` | `9b79255943a287391be0d504338f5f289bc6a8bf0cbc018cbac66e7040d3fa76` |
| 15 | `p7-en-table-short` | `a1dc8f1edb2e234bdda3f0970d2e51474d8ff8d313d346b2651bee541ab55b4b` | 159 | 453 | `repo:docs/topics/hc_chain.md### 1. Inventory:` | `repo` | `73b0499203f3b6da24c8badd27ab41a6452435599d55be66f1efc76fb40bf227` |
| 16 | `p7-en-table-medium` | `6a6dffd48d060f951c3293035ddcd386524fbc01929e88cb83da91cbc3bda0e2` | 1123 | 2085 | `repo:docs/notes/e2e-vendor-vs-ours-20261210.md### 1. Main table A` | `repo` | `f3a9a1f4c713fd6f64f14fb503efc189da407d747dbba7d6a6a05874cf722a51` |
| 17 | `p7-en-table-long` | `c5383ae30d2d383185534e2c84266e503e458be7b4820c5729aa315e6b7dd983` | 3169 | 7850 | `repo:docs/notes/e2e-vendor-vs-ours-20261210.md### 3. Main table B` | `repo` | `f3a9a1f4c713fd6f64f14fb503efc189da407d747dbba7d6a6a05874cf722a51` |
| 18 | `p7-zh-dialogue-short` | `56a11566bdc8695a3b2c7efb8e719d5347a2ae007f536d19d8b434234827dbe3` | 188 | 706 | `authored:p7_dialogue_20261211` | `authored` | `56a11566bdc8695a3b2c7efb8e719d5347a2ae007f536d19d8b434234827dbe3` |
| 19 | `p7-zh-dialogue-medium` | `823745b7fa95660607e2db446bd1d1b17784c3a4aa8d2526312a2f112ed2f79f` | 1000 | 3592 | `authored:p7_dialogue_20261211` | `authored` | `823745b7fa95660607e2db446bd1d1b17784c3a4aa8d2526312a2f112ed2f79f` |
| 20 | `p7-zh-dialogue-long` | `2dfd0a7159ef12db50e2c43d25b4c9ce39e5c2d5a816a8ea0c8c18020acc7fbd` | 2803 | 10332 | `authored:p7_dialogue_20261211` | `authored` | `2dfd0a7159ef12db50e2c43d25b4c9ce39e5c2d5a816a8ea0c8c18020acc7fbd` |
| 21 | `p7-en-dialogue-short` | `6692013d4de20852a8a6828d57891b213ebc6f7ca598667ad9d75034c0917ec7` | 187 | 806 | `authored:p7_dialogue_20261211` | `authored` | `6692013d4de20852a8a6828d57891b213ebc6f7ca598667ad9d75034c0917ec7` |
| 22 | `p7-en-dialogue-medium` | `5b228195f5cfe82f8ffa08851f5ecadc2a78d4b0e22d7a0955b7f7060ec36ece` | 871 | 3513 | `authored:p7_dialogue_20261211` | `authored` | `5b228195f5cfe82f8ffa08851f5ecadc2a78d4b0e22d7a0955b7f7060ec36ece` |
| 23 | `p7-en-dialogue-long` | `841ed27842e1ef16e3b9e2d8a3062f4d7c75fc791fb030325b46e58f129e67cb` | 2810 | 11570 | `authored:p7_dialogue_20261211` | `authored` | `841ed27842e1ef16e3b9e2d8a3062f4d7c75fc791fb030325b46e58f129e67cb` |
<!-- END PROMPT TABLE -->

- `text_origin`：`repo` = 生成时从活文档按 anchor 现切；`frozen:<path>` = 文本已冻结、
  不再随活文档漂移；`authored` = 生成器内联的对话。
- `origin_sha256`：`repo` 行是生成时源文件字节的 sha256；`frozen` 行是归档文件字节的
  sha256；`authored` 行是该条文本自身的 sha256（文本就写在生成器里，没有外部文件）。

## 3. 冻结条目（不随活文档漂移）

- `p7-zh-table-medium`：**此条冻结于归档文本，不再随活文档漂移**。文本取自
  `data/prompts/frozen/p7-zh-table-medium.txt`（sha256=`de3a3237272758ceb015fd34a0ecacf74368e5a13140e19963dce15467690613`，与 commit 96c22f9 的产物
  `p7_natural_20261211.jsonl`（blob `527a284c712a025674ee48a077f3b79afa293456`）中该条 `text` 逐字节一致）。
  `source` 仍指向 `repo:docs/optimization-registry.md### §2.7.3 扁平 grid 实验`，只用于核对锚点仍然唯一，
  **不再从该文件切文本**。

## 4. 生成时源文件 sha256

| 文件 | sha256 | 用途 |
|---|---|---|
| `data/prompts/frozen/p7-zh-table-medium.txt` | `de3a3237272758ceb015fd34a0ecacf74368e5a13140e19963dce15467690613` | frozen |
| `docs/notes/e2e-vendor-vs-ours-20261210.md` | `f3a9a1f4c713fd6f64f14fb503efc189da407d747dbba7d6a6a05874cf722a51` | repo |
| `docs/optimization-registry.md` | `9b79255943a287391be0d504338f5f289bc6a8bf0cbc018cbac66e7040d3fa76` | repo |
| `docs/topics/decisions.md` | `2a7067ef18649a6fda6033d7c889bb6fe7fc43bcf8adf128be590c201dff4326` | repo |
| `docs/topics/hc_chain.md` | `73b0499203f3b6da24c8badd27ab41a6452435599d55be66f1efc76fb40bf227` | repo |
| `docs/topics/platform_facts.md` | `08483f01448e4870c0a4bcf6796295e8b3a331c2d6aa9b2c4b8a51f2521cf3fd` | repo |
| `docs/topics/step_ledger.md` | `16500398233e6f2b4efc90883b21764f522bb17166d1240396791807c3e0f979` | repo |
| `tileinfer/bridge/qwen4_hc.py` | `f494e74d01073f15dabef261b6f5618a09fb0dd3508a49e220ea603c9eaca630` | repo |
| `tools/device_lane.py` | `3192ddd609eb91750b537684d70e6069aff30ccbd62f416023f751f7f7da0bae` | repo |
| `tools/hc_dot_config_sweep.py` | `b8c1e7a4cc8b139a5bf5d0941bc1dc05449cff259872ebde79f480d6391ee550` | repo |
| `tools/mtp_quality.py` | `c1742128f7c5ddb25beb4b1f9d8c645cbdc015c19e6ecbcff14beb6c07cef05b` | repo |

## 5. 变更历史

每次 `--write` 追加一条（时间、谁、改了哪几条、为什么）。本块之外的手改视为违规。

<!-- BEGIN CHANGE HISTORY -->
### 2026-12-11T19:00:00+08:00 · killerleon94

- **理由**：恢复 p7-zh-table-medium 的 text 到归档字节（text_sha256=de3a3237272758ce，1143 token / 2980 字节）。漂移原因：registry §2.7.3 的标题里写着 docs/design/grid_parallel_probe.md，一次悬空引用修复把它改写成 docs/topics/platform_facts.md，而该路径字符串落在打包窗口内，于是这条 text 变了（1143→1142 token、2980→2970 字节），生成器却仍 rc 0、仍是 24 条。修法不是回改 registry，而是本条改读 data/prompts/frozen/p7-zh-table-medium.txt（= commit 96c22f9 产物 blob 527a284c… 中该条 text 的逐字节副本），从此不再随活文档漂移；其余 7 条的 source 路径随文档收缩从 docs/design|docs/notes 变为 docs/topics，text/tokens 未变（把 source 换回旧路径即得旧全文 sha 9383b44e…）。本次同时建立 PROVENANCE.md 的逐条冻结表与变更历史，并把唯一写入口收到 --write --i-know --why。
- **变更条目**（1 条）：`p7-zh-table-medium`
- **全文 sha256**：`7fc175a1cfc50378aad59f27b7313b9c2fde37191495c9008a9517fbbaf8e737` → `16cbcd070bf49f8e13ae04b464d1d9d67ed2e7491309c3d2a0249f06604a976f`
- **内容 sha256**：`3958126fd4968b91934d6242879ea044d81df395a7bff2b26e563b125374a675` → `b76a45366b886e8d3e805652e9d7e14a65e11697260e5f88796b26082f69c76c`
- **明细**：
  - TEXT     p7-zh-table-medium: text_sha256 9496dc03dc4ebf6d… → de3a3237272758ce…, bytes 2970 → 2980 (Δ+10), tokens 1142 → 1143 (Δ+1), first diff at byte 118
<!-- END CHANGE HISTORY -->
