# claim_check 控制组：故意写错的一条 claim

本文件**不在**默认扫描集里（默认只扫 `docs/topics/*.md` 与 `docs/optimization-registry.md`）。
它由 `tools/claim_check.sh --controls` 与 `tests/test_claim_check.py` 显式传入，
用来证明 checker 的失败路径真的会失败。

规则：这里的 block 必须让 checker 以 exit 1（未预期的算术失败）退出；
如果它开始 PASS，说明 checker 坏了，pytest 会红。

```claim
id: control.double_count_prefix
expr: (3.56 us + 1.36 us) * 10
equals: 0.036 ms +/- 0.002
direction: lower_is_better
source: docs/topics/moe.md:1
note: 故意错（原 ledger #25 的双重计数，该条已并入 docs/topics/moe.md §7）：行合计 +3.56 µs/call 已含前缀 +1.36 µs/call，相加得 0.0492 ms，却仍按行合计 0.036 ms 报
```
