#!/usr/bin/env python3
"""Build the P7 natural-text prompt set and the fixed-answer quality set.

P7 (docs/measurement-protocol.md) forbids random token ids for any speculative arm:
a draft cannot predict noise, so acceptance collapses and the equality question is
never exercised.  This tool cuts *natural* text out of files already in the tree
(no network, no generated text) and authors six short dialogues, then records the
exact token count from the served model's own tokenizer.

The artifact is a *record*, not a build output.  Generation is therefore split in two:

    .work/qwen4/venv/bin/python tools/build_p7_prompts.py            # == --check
    .work/qwen4/venv/bin/python tools/build_p7_prompts.py --check

``--check`` (the default) regenerates the corpus from the live tree and compares it
byte for byte with the frozen artifact.  **It never writes.**  Any difference -- one
changed character, one moved ``source`` path, one missing row -- exits non-zero and
lists the affected entries (old/new ``text_sha256``, byte and token deltas).  This is
the whole point: a corpus that silently follows document edits makes two accuracy
runs incomparable while the generator still exits 0 with 24 rows.

    .work/qwen4/venv/bin/python tools/build_p7_prompts.py --write \
        --i-know --why 'reason recorded in PROVENANCE.md'

``--write`` is the only writer.  It prints the change list first, refuses without the
explicit ``--i-know`` confirmation, requires ``--why``, rewrites the JSONL, rewrites
the fingerprint/table sections of ``data/prompts/PROVENANCE.md``, and appends one
history entry (time, who, changed entries, why) to that file.

Outputs (deterministic; order is the order in ``SOURCES``):
    data/prompts/p7_natural_20261211.jsonl        24 prompts
    data/prompts/p7_fixed_answers_20261211.jsonl  20 items with known answers
    data/prompts/PROVENANCE.md                    hashes, sources, change history

Design of the 24 prompts: a 4 x 3 x 2 factorial, one prompt per cell --
category (code / prose / tabular / dialogue) x length band (short <= 200 tokens,
medium ~1k, long ~3k) x language (zh / en).  That gives every category and every
language the same length profile, so a category effect cannot be confused with a
length effect.  Text is cut greedily at a natural boundary (line, paragraph,
sentence, or dialogue turn) until the next unit would cross the band ceiling.

One cell (``p7-zh-table-medium``) is deliberately *frozen*: its bytes come from
``data/prompts/frozen/p7-zh-table-medium.txt`` (archived from commit 96c22f9), not
from the live registry, because a path string inside a table caption was rewritten
by a documentation change and that string is not what the prompt measures.  See
``frozen_file`` below and PROVENANCE.md section 3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_PROMPTS = ROOT / "data/prompts/p7_natural_20261211.jsonl"
OUT_ANSWERS = ROOT / "data/prompts/p7_fixed_answers_20261211.jsonl"
PROVENANCE = ROOT / "data/prompts/PROVENANCE.md"
GENERATOR = "tools/build_p7_prompts.py"
MODEL = "/home/models/Qwen4-35B-A3B"

# The artifact as committed in 96c22f9: hash of the *whole file*, i.e. including the
# ``source`` paths that later moved from docs/design|docs/notes to docs/topics when
# those documents were merged.  The prompt text and token counts did not change.
LEGACY_FULL_SHA256 = "9383b44ee54015d1bd38ad099abcc6159e82dd9253100a0f7802398a2c525b87"
LEGACY_COMMIT = "96c22f9"

BANDS = {
    "short": (80, 200),
    "medium": (850, 1150),
    "long": (2800, 3200),
}

# --------------------------------------------------------------------------------------------
# repo-extracted prompts
# --------------------------------------------------------------------------------------------
# ``mode`` is the boundary at which the greedy cut may stop: lines for code and tables,
# paragraphs for prose (with a sentence fallback when a single paragraph is too long).
SOURCES = [
    # ---- code: Chinese comments / docstrings ------------------------------------------------
    dict(id="p7-zh-code-short", language="zh", category="code", length="short",
         file="tools/hc_dot_config_sweep.py", anchor="背景（已确立",
         mode="lines", note="中文注释的调参脚本：命名和注释都高度可预测，接受率应接近上限；"
                            "分歧只会出现在标识符/数字选择上，适合作为接受率上界。"),
    dict(id="p7-zh-code-medium", language="zh", category="code", length="medium",
         file="tools/hc_dot_config_sweep.py", anchor="def ulp_report",
         mode="lines", note="逐位/ULP 报告函数体：大量重复的 tensor 操作与固定字段名，"
                            "草稿在括号、索引和属性名上容易连续命中；考验长距离结构一致性。"),
    dict(id="p7-zh-code-long", language="zh", category="code", length="long",
         file="tools/hc_dot_config_sweep.py", anchor="def main() -> int:",
         mode="lines", note="完整主流程：分支多、变量名长、局部约定强。长跨度上接受率若仍高，"
                            "说明收益不是靠短程重复 token 撑起来的。"),
    # ---- code: English comments ------------------------------------------------------------
    dict(id="p7-en-code-short", language="en", category="code", length="short",
         file="tools/device_lane.py", anchor="def read_state",
         mode="lines", note="Short English function with docstring and regex constants; "
                            "punctuation-heavy, locally predictable, stresses token-boundary ties."),
    dict(id="p7-en-code-medium", language="en", category="code", length="medium",
         file="tileinfer/bridge/qwen4_hc.py", anchor="def _check_args",
         mode="lines", note="Argument-validation helpers: repeated conditionals and attribute "
                            "names. Acceptance should be high, but a wrong branch is a silent bug."),
    dict(id="p7-en-code-long", language="en", category="code", length="long",
         file="tools/mtp_quality.py", anchor="def start_arm",
         mode="lines", note="Server lifecycle code with env plumbing and long literals; long-range "
                            "identifier reuse is exactly where a draft can stay on-distribution."),
    # ---- prose: Chinese --------------------------------------------------------------------
    dict(id="p7-zh-prose-short", language="zh", category="prose", length="short",
         file="docs/topics/decisions.md", anchor="### 0.1 一句话",
         mode="paragraphs", note="结论式中文段落：虚词和连接词密集，top1/top2 常只差一个近义词，"
                                 "是检验“近并列翻转”的最小样本。"),
    dict(id="p7-zh-prose-medium", language="zh", category="prose", length="medium",
         file="docs/topics/decisions.md", anchor="## §2 L1 (a)",
         mode="paragraphs", note="测量方法学中文长段：术语重复但论证递进，接受率对“复述型”"
                                 "上下文敏感，能暴露只在长距离才出现的漂移。"),
    dict(id="p7-zh-prose-long", language="zh", category="prose", length="long",
         file="docs/topics/decisions.md", anchor="## §1 两个测得的定律",
         mode="paragraphs", note="≈3k token 的中文技术论证：跨段落指代多、数字与单位混排。"
                                 "这是最接近真实长文写作的形态，也是 P7 的主要外推对象。"),
    # ---- prose: English --------------------------------------------------------------------
    dict(id="p7-en-prose-short", language="en", category="prose", length="short",
         file="docs/topics/step_ledger.md", anchor="## 5. Where",
         mode="paragraphs", note="Short English methods prose; function words and near-synonyms "
                                 "dominate, so it probes the same top1/top2 boundary as Chinese."),
    dict(id="p7-en-prose-medium", language="en", category="prose", length="medium",
         file="docs/topics/platform_facts.md", anchor="## 2. Shape",
         mode="paragraphs", note="Design narrative with lists and measured numbers; acceptance "
                                 "should be high on connectives and lower on exact figures."),
    dict(id="p7-en-prose-long", language="en", category="prose", length="long",
         file="docs/topics/step_ledger.md", anchor="## 2",
         mode="paragraphs", note="~3k token English post-mortem: long-range argument, hedged "
                                 "claims and parentheticals; tests discourse-level draft accuracy."),
    # ---- tabular: Chinese ------------------------------------------------------------------
    dict(id="p7-zh-table-short", language="zh", category="tabular", length="short",
         file="docs/optimization-registry.md", anchor="## §2.5",
         mode="lines", note="中文表格 + 标题：列名固定、行模式重复，草稿几乎必然猜中下一行前缀；"
                            "接受率高，但数值错一位不会被字节相等发现。"),
    dict(id="p7-zh-table-medium", language="zh", category="tabular", length="medium",
         file="docs/optimization-registry.md", anchor="## §2.7.3 扁平 grid 实验",
         mode="lines",
         # FROZEN (2026-12-11).  This section's title used to name
         # doc-ref: ignore-next
         # docs/design/grid_parallel_probe.md; a dangling-reference fix rewrote that
         # path to docs/topics/platform_facts.md.  The path string sits inside the
         # packed window, so the text drifted by one line (1143 -> 1142 tokens,
         # text_sha256 de3a3237... -> 9496dc03...) even though the measured content --
         # a table of dead-end experiments -- did not change.  A path string in a
         # caption is not what this prompt measures, so the archived bytes win and the
         # row stops following the live file.  ``source`` still points at the live
         # anchor so the pointer stays resolvable and the anchor stays unique.
         # Archive provenance: commit 96c22f9 blob 527a284c712a025674ee48a077f3b79afa293456.
         frozen_file="data/prompts/frozen/p7-zh-table-medium.txt",
         frozen_sha256="de3a3237272758ceb015fd34a0ecacf74368e5a13140e19963dce15467690613",
         note="多张判死表连排：每行是“结论—证据—备注”结构。局部可预测性最高，"
              "是接受率上界；同时检验模型会不会把相邻行的数字串错。"),
    dict(id="p7-zh-table-long", language="zh", category="tabular", length="long",
         file="docs/optimization-registry.md", anchor="## §2.6 MoE 路线 B 打通",
         mode="lines", note="≈3k token 的连续登记表：长表里列宽和对齐标记重复，接受率应接近 1；"
                            "若这里都掉，说明问题在数值/单位而不是结构。"),
    # ---- tabular: English ------------------------------------------------------------------
    dict(id="p7-en-table-short", language="en", category="tabular", length="short",
         file="docs/topics/hc_chain.md", anchor="## 1. Inventory:",
         mode="lines", note="English inventory table (object / kind / reachable); pipe-heavy and "
                            "locally deterministic, a high-acceptance control."),
    dict(id="p7-en-table-medium", language="en", category="tabular", length="medium",
         file="docs/notes/e2e-vendor-vs-ours-20261210.md", anchor="## 1. Main table A",
         mode="lines", note="Four-arm measurement table with many numeric cells; tests whether "
                            "the draft can carry a row's structure while the target fixes digits."),
    dict(id="p7-en-table-long", language="en", category="tabular", length="long",
         file="docs/notes/e2e-vendor-vs-ours-20261210.md", anchor="## 3. Main table B",
         mode="lines", note="≈3k token of long English tables and their captions; the worst case "
                            "for silent numeric drift, the best case for acceptance length."),
]

# --------------------------------------------------------------------------------------------
# authored dialogues (natural language, no random ids, no external corpus)
# --------------------------------------------------------------------------------------------
DIALOGUES = {
    "p7-zh-dialogue-short": """用户：我们把 Qwen4 部署到昇腾 950 上，TP=2，压测时 TPOT 忽高忽低，应该先看哪里？
助手：先固定三个量：max_num_seqs、max_num_batched_tokens 和 enable_chunked_prefill。它们决定 decode 的 T 分布和 prefill 的切块。如果邻居改过这些值，同一张表的读数就不可比。
用户：三个都固定了还是抖呢？
助手：那就看同一轮邻近的 A/A 对照。把同一配置连跑两次，门限取同一轮的差；超过门限的效应先判“统计不可区分”，不要写成提升。
用户：如果 A/A 本身很大，是不是说明这台机器当时不能测？
助手：对。A/A 量的是邻近漂移，不是整场漂移。门限必须和效应同时段，否则四轮同向也可能只是租户上机前后的差。""",
    "p7-zh-dialogue-medium": """用户：今天要定的是 MTP 要不要默认开。我们手上有 −34.7% 的 TPOT，但只有 1/8 的输出和基线逐字节相同，这个数字能不能直接拿去做产品决定？
助手：不能。那 1/8 是在随机 token id 上测的。P7 已经写明，投机臂必须用自然文本 prompt；随机 prompt 下草稿无法预测后继，接受率会塌到 64–87%，而自然文本历史上是 94–100%。
用户：自然文本上如果也不一致呢？
助手：那要看“不一致”是什么形态。先比同一 prompt 的精确 token id，记录首个分歧位置、分歧个数，以及之后是否重新汇合。历史上的分歧都落在 top1 与 top2 只差 0.125–0.375 的近并列处，7/7 在 17–56 个 token 内重新汇合。近并列翻转和语义跑偏是两件事。
用户：怎么把这两件事分开？
助手：加一组固定答案的小题，答案事先写死，不需要完整评测框架。每题只生成很短，按归一化后的精确匹配打分。再配一个逐 prompt 的精确匹配率：同一 prompt、同一温度、同一输出长度，和不开投机的臂逐 token 比。
用户：那判据应该怎么写？
助手：先写后测。比如 TPOT 中位改善至少 20%，固定答案集不下降，自然文本上分歧不超过 2/24，而且每个分歧都在 64 个 token 内重新汇合。任何一个不满足就不默认开。
用户：2/24 这个数是怎么来的？
助手：24 条是最小 prompt 集。2/24 是“仍然有 22 条完全一致”的最大分歧数；0/24 当然更好，但历史上出现过精确并列，我不希望单个近并列直接否掉 34.7% 的收益。它是一条产品门，不是对总体分歧率的置信区间。
用户：TTFT 呢？长 prompt 上 +67%，这个也能接受吗？
助手：TTFT 要单独记，不能藏在 TPOT 里。我的意见是再加一条：短/中/长三档的 TTFT p50 回归都不超过 +50%，且绝对增量不超过 40 ms；超过就只能做按负载的 opt-in，不能默认开。
用户：显存呢？
助手：n=1 大约 +536 MB，n=2 大约 +1812 MB。默认候选是 n=1；n=2 只有在比 n=1 再快 5% 以上、质量门也过、且增量不超过 2 GiB 时才考虑。
用户：如果 24 条里有一条分歧，但固定答案没掉，算过吗？
助手：在 2/24 的允许范围内，但还要看它是否重新汇合。如果它一直不汇合，或者固定答案里有一题从对变错，仍然不算过。数量和形态要一起看。
用户：为什么固定输出 128 个 token？
助手：太短看不到分歧后的走势，太长会把一次近并列放大成整段差异。128 个 token 大约覆盖历史上 17–56 个 token 的重新汇合窗口，又足够算 TPOT。
用户：听起来结论可能是“不默认开”。
助手：完全可能。协议的价值不是保证通过，而是让“不通过”也可复述。如果 TTFT 门不过，正确的产品结论就是“MTP 是一个按负载选择的特性”，而不是“MTP 没用”。
用户：那最小测量是什么？
助手：如果 24 条 × 4 臂 × 11 轮太贵，至少保留 11 轮 ×（H、H、M1）的配对，厂商臂和 n=2 各跑一次做背景。β 不是问题，20% 的效应对 5% 的 A/A 噪声，11 轮全同向的符号检验 p 约 0.0005；真正稀缺的是干净的卡时，不是样本量。
用户：好，那今天先把 prompt 集和预注册写出来，不占卡。
助手：对。CPU 上能做的只有三件事：prompt 集自检、计划文件身份、判据算术。所有性能、接受率、逐位一致性都必须等卡。""",
    "p7-zh-dialogue-long": """用户：今天这场评审只回答一个问题：MTP 要不要默认开。先把话说清楚，我们不是在评“MTP 有没有用”，而是在评“默认打开是不是对大多数用户更好”。
助手：同意。那先把“有用”拆成三个可测的东西：每 token 时间、输出是否改变、以及改变是否伤质量。三者缺一，默认开都不成立。
用户：TPOT 已经有 −34.7% 的实测，为什么还要重测？
助手：因为那次测量的 prompt 是随机 token id。随机序列没有可预测的后继，草稿的接受率只有 64–87%，和自然文本的 94–100% 不是同一个场景。更关键的是，随机 prompt 上的输出一致性没有产品含义：用户不会拿噪声当输入。
用户：自然文本上，接受率大概会是什么样？
助手：历史试验在自然文本上见过 94–100%，但那是短 prompt、64 token 输出、单轮。长文上草稿要维持更长的上下文一致性，接受率可能下降；表格式文本可能上升。方向不能先验，必须按类别分开报。
用户：所以 prompt 集要覆盖类别和长度。
助手：对，而且要做成平衡设计。四个类别：代码、散文、表格/结构化、对话。三个长度：短的不超过 200 token，中的约 1k，长的约 3k。两个语言：中文和英文。4×3×2 正好 24 条，每个格子一条。这样类别差异不会被长度或语言差异污染。
用户：为什么对话要单独一类？
助手：对话的局部可预测性和散文不同。短回合、称呼、应答模板多，草稿容易连续命中；但一旦换话题，指代会突然变长。它能测出“高接受率但语义漂移”的组合，这是纯散文不容易暴露的。
用户：表格呢？
助手：表格是接受率的上界，也是最危险的静默错误。列名和对齐符号高度重复，草稿几乎总能猜中下一行的前缀；但数字错一位，字节相等会立刻发现，语义却可能已经错了。所以表格类要同时看精确 token id 和固定答案。
用户：固定答案集怎么设计才算“不需要完整评测框架”？
助手：二十道左右，答案事先写死，题型包括算术、常识、格式指令和中文知识。每题只生成十几个 token，按归一化后的精确匹配打分。它不替代评测，但能把“分歧是否伤语义”从不可知变成一个可复述的计数。
用户：怎么防止固定答案集本身有歧义？
助手：三个办法。第一，答案唯一且短；第二，允许的别名事先列出来；第三，判分规则写死：去首尾空白、去“答案：”前缀、去句末标点、转小写，然后精确比较。选择题只取第一个 A–D 字母。
用户：那自然文本上的“输出相等”具体怎么比？
助手：同一个 prompt、temperature=0、ignore_eos=true、固定输出 128 个 token，请求里带 return_token_ids。拿 M1 的 token id 列表和同一轮 H 的列表逐位比。记录首个分歧位置、分歧位置总数、以及从哪个位置开始两条序列的后缀重新完全一致。
用户：为什么强调“同一轮”？
助手：因为跨时间的比较已经被证明不可信。2026-12-11 的四臂表就是顺序测的，结果“厂商+MTP”臂的 speculative_config 其实是 None，却比配置相同的 V 臂慢 19.9–44.2%。那不是效应，是机器漂移。协议因此要求交错和轮转。
用户：轮转具体怎么排？
助手：每轮五个启动：V、H、H、M1、M2。两个 H 是逐轮邻近的 A/A。下一轮把顺序左移，保证每个臂在每个位置都出现过。十一轮，至少十轮有效。只报同轮配对差，不报全会话均值。
用户：为什么是十一轮，不是五轮？
助手：符号检验。十一轮全同向，单侧 p 约 0.0005；十轮里十胜，p 约 0.001。即使因为一次身份断言失败丢一轮，还剩十轮。五轮全同向只有 p=0.031，扛不住一次 A/A 超门限。我们要的是能写进产品决定的证据，不是一次演示。
用户：A/A 的门限怎么定？
助手：用同一轮 H1 与 H2 的 TPOT 配对差，取绝对值的中位数。任何小于这个门限的 M1−H 效应都判“统计不可区分”。A/A 的 token id 还必须 24/24 完全一致；如果不开投机的臂自己都不确定，后面的比较直接作废。
用户：如果 H1 和 H2 的 TPOT 差很大呢？
助手：那一轮标记无效，不进统计。连续两轮无效就停手，先查主机负载、邻居租户和 NPU 进程表。不要在噪声里找效应。
用户：身份断言具体要记哪些？
助手：计划文件的 sha256、plan_id、selections 数量；日志里的 plan_id；speculative_config；max_num_seqs；max_num_batched_tokens；enable_chunked_prefill；[tileinfer] 行数；hc_mix 模式和 mtp_compat 状态。厂商臂必须 0 行 [tileinfer]，且 speculative_config=None。
用户：为什么不能只信日志里的 plan_id？
助手：因为计划文件是共享路径。当天 15:44 它被并发 agent 改成 10 个 selection 的 9126628fda14f7e5，15:49 又改成 11 个、带 spec.mtp 的 18979da5a6b96f9d。start_qwen4.sh 在 TILEINFER_PLAN 为空时会回退到那个文件，所以只看日志里的 id 不足以发现“跑的不是自己的计划”。
用户：规范计划放在哪里？
助手：canonical 私有计划是 .work/qwen4/design/raw/serve.plan.canonical.json，plan_id=9126628fda14f7e5，10 个 selection，不含 spec.mtp。MTP 臂需要另一份冻结的私有计划，含 spec.mtp，11 个 selection，id=18979da5a6b96f9d。两份都按 sha256 固定，起服前断言。
用户：如果计划 sha 对不上呢？
助手：拒绝启动，不测。计划文件被换过，后面所有数字都没有意义。runner 的 preflight 必须把 sha、id、selection 数三项都查一遍，任何一项不符就退出。
用户：调度参数为什么要显式传？
助手：因为它们定义形状。max_num_seqs 决定 decode 的 T 分布和 graph capture 的 size 列表；max_num_batched_tokens 和 chunked prefill 决定 prefill 被切成几个 M。本机默认是 256 / 8192 / True，但默认值会变，邻居也可能改。显式传给所有臂，再在日志和 cmdline 里断言，才叫“全臂一致”。
用户：TTFT 的代价怎么放进判据？
助手：单独一档，不混进 TPOT。短、中、长三个长度分别看 p50 回归。我的建议是回归不超过 +50%，绝对增量不超过 40 ms；超过就只能按负载 opt-in。MTP 的首 token 不走投机，这个代价是结构性的，不能靠调参消掉。
用户：n=2 呢？
助手：n=2 只作为变体。历史上它比 n=1 只快 7.7%，接受率从 100% 降到 89%，HBM 从 +536 MB 涨到 +1812 MB。默认候选是 n=1；n=2 只有在比 n=1 再快 5% 以上、质量门也过、显存增量不超过 2 GiB 时才考虑。
用户：如果质量门不过，但 TPOT 很好，结论是什么？
助手：不默认开。可以写成“按负载可选”，但不能写成“默认推荐”。产品决定不能拿平均 TPOT 去交换少数用户看到的输出变化，除非那个变化被量化且有界。
用户：如果所有门都过，但自然文本上 24 条里仍有 1 条分歧呢？
助手：1 条在 2/24 的允许范围内，但必须看它是不是重新汇合、固定答案有没有掉。如果它不汇合，或者固定答案掉了，仍然不默认开。分歧的“数量”和“形态”要一起看。
用户：2/24 是不是太宽了？
助手：它比历史闸门宽，历史闸门是 8/8 逐字节相同，也就是 0%。但那个闸门是在随机 prompt 上立的，没有自然文本的分布信息。24 条样本下，0/24 的 95% 上界约 11.9%，所以 0/24 也不能证明总体是 0。2/24 是一条产品门：最多两条用户可见的不一致，且都必须可解释、可汇合。它不是统计证明，报告里必须这么写。
用户：如果只测 12 条呢？
助手：12 条的 0/12 上界约 24%，而且类别×长度×语言的格子会缺一半，类别效应和长度效应会混在一起。24 条是能同时保住平衡设计和最小可解释性的下限。再少就只能叫 smoke，不能叫 P7。
用户：卡时大概多少？
助手：完整设计 11 轮 × 5 次启动 = 55 次。每次启动加测量按 4–6 分钟算，大约 4–6 小时。最小的决策子集是 11 轮 ×（H、H、M1）= 33 次，再把 V 和 M2 各跑一次做背景，约 35 次、3–4 小时。省掉的是背景臂，不是配对结构。
用户：为什么可以省掉 V？
助手：因为默认开的对照是“我们的 H”而不是“厂商 V”。V 的作用是告诉我们“我们的栈本身有没有跑偏”，它不进入 M1 的配对判据。只要 H 的身份断言通过，M1−H 的配对就能回答默认开的问题。
用户：为什么可以少跑 M2？
助手：因为 n=2 的默认资格是从属问题：它必须先过 n=1 的全部门，再证明自己比 n=1 多 5%。如果 n=1 都不过，M2 不需要跑满十一轮。协议里把它写成“条件臂”，可以省。
用户：如果起服失败怎么办？
助手：第一次失败先停服务、等 25 秒再重试一次；第二次失败就把这个实例作废并记下原因。同一个臂连续两个实例起不来就停手，不要在坏环境里继续跑。
用户：prompt 的顺序要不要每轮打乱？
助手：不要。prompt 侧必须确定：固定顺序、固定文本、不采样。轮转的是臂的顺序，不是 prompt 的顺序。这样同一轮的配对差才是臂的差，不是 prompt 集合的差。
用户：最后一个问题：这个协议最不确定的地方是什么？
助手：自然文本上的分歧率。我们只有随机 prompt 的 7/8 和自然文本的接受率，没有自然文本的逐 token 相等数据。24 条能给出方向，但给不出窄的置信区间。所以判据写成产品门，不写成“证明 MTP 无损”；报告里也要保留这句限制。
用户：那今天先交什么？
助手：交三样：24 条自然文本 prompt 集、写死的预注册协议、以及一个能在 CPU 上 dry-run 的 runner。卡一空就能按协议跑，不需要再讨论口径。""",
    "p7-en-dialogue-short": """User: Our TPOT numbers move by 10% between runs on the same build. Where should we look first?
Assistant: Fix the shape before you touch the model: max_num_seqs, max_num_batched_tokens, and enable_chunked_prefill. They decide the decode batch and how a prefill is chunked. If a neighbour changed them, the two tables are not comparable.
User: They are fixed. The jitter is still there.
Assistant: Then measure a same-round A/A pair. Run the identical configuration twice, back to back, and use that difference as the threshold. Any effect smaller than the adjacent A/A is statistically indistinguishable, not an improvement.
User: What if the A/A itself is large?
Assistant: That means the host moved during the window. Report the A/A, the load average, and the time gap; do not average across the session.""",
    "p7-en-dialogue-medium": """User: We have a 34.7% TPOT win from MTP, but only one of eight outputs is byte-identical to the baseline. Can we ship that as a default?
Assistant: Not from that evidence. The eight prompts were random token ids. A draft cannot predict noise, so acceptance collapsed to 64-87%. P7 now requires natural text for any speculative arm; the historical natural-text acceptance was 94-100%.
User: Suppose natural text still diverges. What exactly do we measure?
Assistant: Same prompt, temperature zero, ignore_eos, fixed 128 output tokens, and return_token_ids. Compare the M1 token ids with the H token ids from the same round. Record the first divergent position, the number of divergent positions, and where the two suffixes become identical again.
User: Divergence could be a near-tie or a real semantic error. How do we separate them?
Assistant: Two cheap signals. First, the per-prompt exact-match rate against the non-speculative arm. Second, a small fixed-answer set with known answers, scored by normalized exact match. Near-ties tend to reconverge; semantic errors show up as lost answers.
User: What threshold would you pre-register?
Assistant: TPOT improvement at least 20%, no drop on the fixed-answer set, at most 2 of 24 natural prompts diverging, and every divergence reconverging within 64 tokens. Plus a TTFT guard: no more than +50% and +40 ms in any length band.
User: Why 2 of 24?
Assistant: It is the largest count that still leaves 22 exact matches. Zero would be better, but 0/24 only bounds the population rate at about 12% anyway, and a single exact tie should not veto a 35% gain. It is a product gate, not a confidence interval.
User: How do we know the non-speculative arm is stable against itself?
Assistant: Run H twice per round and compare token ids before comparing anything else. If H1 and H2 differ on any prompt, that round is void. If two rounds in a row are void, stop and check the host.
User: What about TTFT and memory?
Assistant: Report them as costs, not inside TPOT. TTFT is guarded separately per length band; HBM is a hard budget. The default candidate is n=1 at about +536 MB, not n=2 at about +1.8 GB.
User: Why exactly 128 output tokens?
Assistant: Short enough to keep the round cheap, long enough to cover the 17-56 token reconvergence window seen historically, and long enough for TPOT to be a per-token number rather than a first-step artifact.
User: What if the A/A token ids differ but the TPOT difference is small?
Assistant: The round is still void. Equality is a precondition, not another metric. If the non-speculative arm cannot reproduce itself, a one-token difference in M1 cannot be attributed to speculation.
User: Do we need the vendor arm at all?
Assistant: Not for the decision, but it is the only arm that tells us whether our own stack is the thing that moved. Run it for context, keep it out of the M1 paired test, and report its identity separately.
User: What exactly counts as reconvergence?
Assistant: After the first divergent position, there is a later position from which the M1 and H token ids are identical for the rest of the 128-token window. We record that offset; a divergence that never produces an identical suffix is not a reconvergence.
User: What is the smallest run that still answers the question?
Assistant: Eleven rounds of H, H, M1, with V and M2 run once for context. That is about 35 server starts. The paired structure and the 24 prompts are what carry the decision; the extra rounds on V and M2 are context, not evidence.""",
    "p7-en-dialogue-long": """User: This review has one question: should MTP be on by default? Not whether it works, but whether the default is better for most users.
Assistant: Then separate three claims: per-token speed, whether the output changes, and whether the change damages quality. A default needs all three.
User: We already have a 34.7% TPOT number. Why repeat it?
Assistant: Because the prompts were random token ids. Noise has no predictable continuation, so draft acceptance was only 64-87%, not the 94-100% seen on natural text. More importantly, equality on random prompts has no product meaning; users do not type noise.
User: What do we expect on natural text?
Assistant: We do not know. Short natural prompts have shown 94-100% acceptance, but that was 64 output tokens and one round. Long prose may drift; tables may be easier. The direction has to be measured by category, not assumed.
User: So the prompt set needs categories and lengths.
Assistant: Yes, and it should be balanced. Four categories: code, prose, tabular or structured text, and dialogue. Three length bands: short at most 200 tokens, medium around 1k, long around 3k. Two languages: Chinese and English. That is a 4 x 3 x 2 design, 24 prompts, one per cell, so a category effect cannot be confused with a length or language effect.
User: Why is dialogue its own category?
Assistant: Dialogue has a different local predictability. Short turns, greetings, and reply templates are easy for a draft, but a topic shift makes coreference long-range. It is the best place to see high acceptance with semantic drift, which pure prose may not expose.
User: And tables?
Assistant: Tables are the acceptance ceiling and the most dangerous silent failure. Column names and alignment markers repeat, so the draft almost always guesses the next row's prefix. But one wrong digit changes the bytes while the table still looks plausible. Tables need both exact token ids and the fixed-answer set.
User: How do we build a quality check without a full eval harness?
Assistant: About twenty items with answers fixed in advance: arithmetic, common facts, format instructions, and a few Chinese items. Generate only a few tokens each and score normalized exact match. It does not replace an evaluation, but it turns "did the divergence hurt semantics" into a countable, repeatable statistic.
User: How do we keep the answer set unambiguous?
Assistant: Three rules. The answer is unique and short; allowed aliases are listed in advance; and scoring is fixed: strip whitespace, drop an "Answer:" prefix, drop trailing punctuation, lowercase, then compare exactly. For multiple choice, take the first A-D letter.
User: How exactly do we compare natural-text outputs?
Assistant: Same prompt, temperature zero, ignore_eos true, exactly 128 output tokens, and return_token_ids in the request. Compare the M1 token-id list with the H list from the same round. Record the first difference, the number of differing positions, and the first position after which the two suffixes are identical again.
User: Why same round?
Assistant: Because cross-time comparison has already failed here. On 2026-12-11 a four-arm table was measured sequentially over four hours; the "vendor plus MTP" arm actually had speculative_config=None, yet it looked 19.9-44.2% slower than a configuration-identical V arm. That was drift, not an effect. The protocol therefore interleaves and rotates.
User: What does the rotation look like?
Assistant: Five starts per round: V, H, H, M1, M2. The two H starts are the adjacent A/A. The next round shifts the order so every arm visits every position. Eleven rounds, at least ten valid. Only same-round paired differences are reported; never a session-wide arm mean.
User: Why eleven rounds and not five?
Assistant: Sign test. Eleven same-direction rounds give a one-sided p of about 0.0005; ten of eleven gives about 0.001. If one round is lost to an identity failure, ten still remain. Five same-direction rounds give p=0.031, which cannot survive one A/A outlier. We need evidence for a product decision, not a demo.
User: How is the A/A threshold defined?
Assistant: The median absolute paired TPOT difference between H1 and H2 in the same round. Any M1-H effect smaller than that is statistically indistinguishable. The A/A token ids must also be 24 of 24 identical; if the non-speculative arm is not deterministic against itself, the comparison is void.
User: What if H1 and H2 differ a lot in TPOT?
Assistant: Mark that round invalid and keep it out of the statistics. Two consecutive invalid rounds stop the run; check host load, neighbour tenants, and the NPU process table before continuing. Do not hunt for an effect inside noise.
User: Which identity fields must be recorded?
Assistant: The plan file's sha256, plan_id, and selection count; the plan_id parsed from the log; speculative_config; max_num_seqs; max_num_batched_tokens; enable_chunked_prefill; the number of [tileinfer] lines; hc_mix mode; and mtp_compat state. A vendor arm must have zero [tileinfer] lines and speculative_config=None.
User: Why not trust the plan_id in the log?
Assistant: Because the plan file is a shared path. On the same day it was rebuilt at 15:44 as 9126628fda14f7e5 with ten selections, then at 15:49 as 18979da5a6b96f9d with eleven selections including spec.mtp. start_qwen4.sh falls back to that path when TILEINFER_PLAN is empty, so a log line alone does not prove which plan ran.
User: Where is the canonical plan?
Assistant: The canonical private plan is .work/qwen4/design/raw/serve.plan.canonical.json, plan_id 9126628fda14f7e5, ten selections, no spec.mtp. The MTP arms need a second frozen private plan with spec.mtp, eleven selections, id 18979da5a6b96f9d. Both are pinned by sha256 and asserted before any server starts.
User: What if a plan sha does not match?
Assistant: Refuse to run. If the plan file changed, every number after that point is uninterpretable. The preflight checks sha, id, and selection count; any mismatch exits non-zero.
User: Why pass the scheduling parameters explicitly?
Assistant: Because they define shape. max_num_seqs sets the decode T distribution and the graph-capture size list; max_num_batched_tokens and chunked prefill decide how many M a prefill is cut into. This host defaults to 256 / 8192 / True, but defaults change and neighbours can override them. Pass them to every arm and assert them in both the log and the process cmdline.
User: How does TTFT enter the decision?
Assistant: As its own guard, not inside TPOT. Look at p50 regression in each of the three length bands. My proposal is no more than +50% and no more than +40 ms; anything larger is a workload opt-in, not a default. The first token never uses speculation, so this cost is structural.
User: And n=2?
Assistant: A variant only. Historically it was 7.7% faster than n=1, dropped acceptance from 100% to 89%, and raised HBM from +536 MB to +1812 MB. The default candidate is n=1. n=2 is considered only if it beats n=1 by another 5%, passes the same quality gates, and stays under a 2 GiB increment.
User: If quality fails but TPOT is excellent, what is the conclusion?
Assistant: Do not enable by default. It can be documented as a workload option, but not as a default recommendation. A product decision cannot trade average TPOT for output changes a minority of users will see, unless that change is quantified and bounded.
User: If every gate passes but one of the 24 natural prompts still diverges?
Assistant: One is inside the 2/24 allowance, but check whether it reconverges and whether the fixed answers dropped. If it never reconverges, or an answer is lost, the answer is still no. Count and shape are judged together.
User: Is 2/24 too loose?
Assistant: It is looser than the old gate, which required eight of eight byte-identical outputs. But that gate was set on random prompts and had no natural-text distribution behind it. With 24 prompts, even 0/24 only gives a 95% upper bound near 12%, so zero does not prove a population rate of zero either. 2/24 is a product gate: at most two user-visible inconsistencies, each explainable and reconverging. It is not a statistical proof, and the report must say so.
User: What if we only measure 12 prompts?
Assistant: A 0/12 result has an upper bound near 24%, and half the category-by-length-by-language cells disappear, so category and length effects mix. Twenty-four is the smallest set that keeps the balanced design and remains interpretable. Anything smaller is a smoke test, not P7.
User: How much card time does this cost?
Assistant: The full design is 11 rounds x 5 starts = 55 server starts. At four to six minutes per start plus measurement, that is roughly four to six hours. The smallest decision-bearing subset is 11 rounds of H, H, M1 = 33 starts, plus one V and one M2 for context, about 35 starts and three to four hours. What is dropped is context, not the paired structure.
User: Why can V be dropped?
Assistant: Because the default question compares M1 with our own H, not with vendor V. V answers "is our stack itself off the rails"; it is not part of the M1 paired test. If H passes its identity assertions, M1-H answers the default question.
User: Why can M2 be shortened?
Assistant: Because n=2 is a conditional arm: it must first pass every n=1 gate and then beat n=1 by 5%. If n=1 fails, M2 does not need eleven rounds. The protocol treats it as conditional, which is where the saving comes from.
User: What happens if a server fails to start?
Assistant: Stop it, wait twenty-five seconds, retry once. A second failure discards that instance with the log tail and the reason. Two failed instances of the same arm stop the run; do not keep measuring inside a broken environment.
User: Should the prompt order be shuffled each round?
Assistant: No. The prompt side is fixed: fixed order, fixed text, no sampling. What rotates is the arm order, not the prompt order. That keeps a same-round paired difference attributable to the arm.
User: How should the results be reported by category?
Assistant: Per category and per length band, plus the pooled number. A pooled win that comes entirely from tables is not a default win for prose users. The protocol requires the category table even when the pooled gate passes.
User: What if acceptance comes in below the historical range?
Assistant: Treat it as a scenario warning before treating it as a product result. Natural text should not look like random ids. If acceptance is far below the 94-100% historical band, check the prompt tokenisation, the draft weights, and the engine log before drawing any conclusion.
User: If the gate passes, what is the rollout?
Assistant: Default on for n=1 only, with a documented rollback to the canonical plan and a per-workload opt-out. n=2 stays opt-in. The first week reports the same acceptance and divergence counters so the default can be re-judged on production traffic.
User: Last question: what are you least confident about?
Assistant: The natural-text divergence rate. We have 7/8 divergence on random prompts and acceptance numbers on natural text, but no per-token equality data on natural text. Twenty-four prompts give a direction, not a narrow interval. That is why the rule is written as a product gate, not as a proof that MTP is lossless, and why the report must keep that limitation.
User: What do we deliver today?
Assistant: Three things: the 24-prompt natural-text set, the pre-registered protocol, and a runner that dry-runs on CPU. When a card frees, the measurement starts without another argument about definitions.""",
}

# --------------------------------------------------------------------------------------------
# fixed-answer quality set: short, unambiguous, answers fixed before measurement
# --------------------------------------------------------------------------------------------
ANSWERS = [
    dict(id="qa-en-01", language="en", kind="mcq",
         question="Which of the following is a prime number?\nA) 21\nB) 27\nC) 29\nD) 33\nAnswer with the letter only.",
         choices=["A", "B", "C", "D"], answer="C"),
    dict(id="qa-en-02", language="en", kind="mcq",
         question="Which planet is the largest in the Solar System?\nA) Earth\nB) Jupiter\nC) Saturn\nD) Neptune\nAnswer with the letter only.",
         choices=["A", "B", "C", "D"], answer="B"),
    dict(id="qa-en-03", language="en", kind="mcq",
         question="Which data structure uses first-in, first-out order?\nA) Stack\nB) Queue\nC) Heap\nD) Tree\nAnswer with the letter only.",
         choices=["A", "B", "C", "D"], answer="B"),
    dict(id="qa-zh-01", language="zh", kind="mcq",
         question="下列哪个城市是中国的首都？\nA) 上海\nB) 北京\nC) 广州\nD) 深圳\n只回答字母。",
         choices=["A", "B", "C", "D"], answer="B"),
    dict(id="qa-zh-02", language="zh", kind="mcq",
         question="下列哪个不是编程语言？\nA) Python\nB) Rust\nC) HTTP\nD) Go\n只回答字母。",
         choices=["A", "B", "C", "D"], answer="C"),
    dict(id="qa-zh-03", language="zh", kind="mcq",
         question="一年中哪个月份的天数在平年是 28 天？\nA) 一月\nB) 二月\nC) 三月\nD) 四月\n只回答字母。",
         choices=["A", "B", "C", "D"], answer="B"),
    dict(id="qa-en-04", language="en", kind="exact",
         question="17 * 23 = ? Answer with the number only.", answer="391"),
    dict(id="qa-en-05", language="en", kind="exact",
         question="What is 2 to the power of 10? Answer with the number only.", answer="1024"),
    dict(id="qa-en-06", language="en", kind="exact",
         question="What is the sum of the first five positive integers? Answer with the number only.",
         answer="15"),
    dict(id="qa-en-07", language="en", kind="exact",
         question="How many days are in a leap year? Answer with the number only.", answer="366"),
    dict(id="qa-en-08", language="en", kind="exact",
         question="The chemical symbol for gold is", answer="Au"),
    dict(id="qa-en-09", language="en", kind="exact",
         question="What is the capital of Australia? Answer with the city name only.", answer="Canberra"),
    dict(id="qa-en-10", language="en", kind="exact",
         question="Which element has atomic number 1? Answer with the element name only.",
         answer="Hydrogen", aliases=["H"]),
    dict(id="qa-en-11", language="en", kind="exact",
         question="Reverse the string 'abcd'. Answer with the reversed string only.", answer="dcba"),
    dict(id="qa-en-12", language="en", kind="exact",
         question="How many letters are in the word 'banana'? Answer with the number only.", answer="6"),
    dict(id="qa-en-14", language="en", kind="exact",
         question="Simplify 3/6. Answer as a fraction only.", answer="1/2"),
    dict(id="qa-zh-04", language="zh", kind="exact",
         question="“白日依山尽”的下一句是什么？只写下一句。", answer="黄河入海流"),
    dict(id="qa-zh-05", language="zh", kind="exact",
         question="把“昇腾”两个字的拼音首字母写出来，只写大写字母。", answer="ST"),
    dict(id="qa-zh-06", language="zh", kind="exact",
         question="三加四等于多少？只写数字。", answer="7"),
    dict(id="qa-zh-07", language="zh", kind="exact",
         question="“苹果”的英文是什么？只写英文单词。", answer="apple"),
]

# --------------------------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def load_tokenizer(model: str):
    """Return (label, encode_fn); fail loudly rather than estimating silently."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        return ("Qwen4-35B-A3B/AutoTokenizer(offline)",
                lambda s: tok.encode(s, add_special_tokens=False))
    except Exception as exc:  # noqa: BLE001
        print(f"[build] AutoTokenizer failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    try:
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(str(pathlib.Path(model) / "tokenizer.json"))
        return ("Qwen4-35B-A3B/tokenizers(offline)",
                lambda s: tk.encode(s).ids)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "cannot load the served tokenizer; refusing to fabricate token counts\n"
            f"  {type(exc).__name__}: {exc}"
        )


def units_of(text: str, mode: str) -> list[str]:
    if mode == "lines":
        return text.splitlines()
    if mode == "paragraphs":
        return [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    if mode == "sentences":
        parts = re.split(r"(?<=[。！？!?；;])\s*|(?<=[.])\s+", text)
        return [p for p in parts if p.strip()]
    if mode == "turns":
        return [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    raise ValueError(mode)


def pack(units: list[str], sep: str, max_tokens: int, min_tokens: int, enc) -> tuple[str, int]:
    """Greedily join whole units while the tokenized length stays inside the band."""
    chosen: list[str] = []
    best, best_n = "", 0
    for unit in units:
        candidate = sep.join(chosen + [unit])
        n = len(enc(candidate))
        if n > max_tokens:
            break
        chosen.append(unit)
        best, best_n = candidate, n
    if best_n < min_tokens:
        raise ValueError(f"too short after packing: {best_n} tokens (need >= {min_tokens})")
    return best.rstrip(), best_n


def pack_with_fallback(text: str, mode: str, max_tokens: int, min_tokens: int, enc) -> tuple[str, int]:
    sep = "\n" if mode == "lines" else "\n\n"
    try:
        return pack(units_of(text, mode), sep, max_tokens, min_tokens, enc)
    except ValueError:
        if mode in ("paragraphs", "turns"):
            return pack(units_of(text, "sentences"), " ", max_tokens, min_tokens, enc)
        raise


def check_anchor(entry: dict) -> str:
    """Return the source file's text after asserting the anchor occurs exactly once."""
    path = ROOT / entry["file"]
    if not path.is_file():
        raise SystemExit(f"{entry['id']}: source file {entry['file']} does not exist")
    raw = path.read_text(encoding="utf-8", errors="replace")
    anchor = entry["anchor"]
    count = raw.count(anchor)
    if count != 1:
        raise SystemExit(f"{entry['id']}: anchor {anchor!r} occurs {count} times in {path}")
    return raw


def extract(entry: dict, enc) -> tuple[str, str, dict]:
    """Cut one prompt; return ``(text, source, origin)``.

    ``origin`` records where the bytes came from *at generation time* -- the repo file
    (with its sha256), the frozen archive (with its sha256), or the generator itself
    for the authored dialogues.  PROVENANCE.md stores one row per prompt with it.
    """
    source = f"repo:{entry['file']}#{entry['anchor']}"
    if "frozen_file" in entry:
        # The live document still has to contain the anchor (the ``source`` pointer
        # must stay resolvable and unique), but the bytes come from the archive.
        check_anchor(entry)
        path = ROOT / entry["frozen_file"]
        if not path.is_file():
            raise SystemExit(f"{entry['id']}: frozen archive {entry['frozen_file']} is missing")
        text = path.read_text(encoding="utf-8")
        got = sha256_text(text)
        if got != entry["frozen_sha256"]:
            raise SystemExit(
                f"{entry['id']}: frozen archive {entry['frozen_file']} sha256 {got} "
                f"!= pinned {entry['frozen_sha256']}")
        origin = dict(kind="frozen", file=entry["frozen_file"],
                      sha256=sha256_bytes(path.read_bytes()))
        return text, source, origin
    raw = check_anchor(entry)
    body = raw[raw.index(entry["anchor"]):]
    low, high = BANDS[entry["length"]]
    text, _ = pack_with_fallback(body, entry["mode"], high, low, enc)
    origin = dict(kind="repo", file=entry["file"],
                  sha256=sha256_bytes((ROOT / entry["file"]).read_bytes()))
    return text, source, origin


def build_prompts(enc, tokenizer_label: str) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    origins: list[dict] = []
    for index, entry in enumerate(SOURCES):
        text, source, origin = extract(entry, enc)
        rows.append({
            "id": entry["id"],
            "order": index,
            "language": entry["language"],
            "category": entry["category"],
            "length": entry["length"],
            "tokens": len(enc(text)),
            "tokens_estimated": False,
            "tokenizer": tokenizer_label,
            "text_sha256": sha256_text(text),
            "note": entry["note"],
            "source": source,
            "text": text,
        })
        origins.append(origin)
    for index, (pid, text) in enumerate(DIALOGUES.items(), start=len(rows)):
        # dialogues declare their cell in the id; keep the mapping explicit
        language = "zh" if "-zh-" in pid else "en"
        length = "short" if pid.endswith("short") else "medium" if pid.endswith("medium") else "long"
        low, high = BANDS[length]
        packed, n = pack_with_fallback(text.strip(), "turns", high, low, enc)
        rows.append({
            "id": pid,
            "order": index,
            "language": language,
            "category": "dialogue",
            "length": length,
            "tokens": n,
            "tokens_estimated": False,
            "tokenizer": tokenizer_label,
            "text_sha256": sha256_text(packed),
            "note": {
                "short": "短对话：称呼、应答模板和短回合，局部可预测性极高；"
                         "用来看接受率上界与话题切换处的第一处分歧。",
                "medium": "中等对话：多轮追问、指代和术语复用并存；"
                          "检验草稿能否跨回合维持同一话题，同时在换话题时及时失效。",
                "long": "长对话：话题多次切换、结论反复引用；"
                        "接受率若仍高，说明收益不依赖单一话题的短程重复。",
            }[length],
            "source": "authored:p7_dialogue_20261211",
            "text": packed,
        })
        # The authored text lives inline in this file, so its origin hash is the hash
        # of the text itself; PROVENANCE.md spells that out.
        origins.append(dict(kind="authored", file="inline", sha256=sha256_text(packed)))
    pairs = sorted(zip(rows, origins), key=lambda pair: pair[0]["order"])
    return [pair[0] for pair in pairs], [pair[1] for pair in pairs]


def build_answers() -> list[dict]:
    rows = []
    for index, item in enumerate(ANSWERS):
        rows.append({
            "id": item["id"],
            "order": index,
            "language": item["language"],
            "kind": item["kind"],
            "question": item["question"],
            "choices": item.get("choices"),
            "answer": item["answer"],
            "aliases": item.get("aliases", []),
            "max_tokens": 8 if item["kind"] == "mcq" else 12,
            "scoring": "normalized exact match; MCQ = first A-D letter",
        })
    return rows


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(body, encoding="utf-8")


def validate(rows: list[dict], answers: list[dict], enc) -> list[str]:
    problems: list[str] = []
    ids = [r["id"] for r in rows]
    if len(rows) != 24:
        problems.append(f"expected 24 prompts, got {len(rows)}")
    if len(set(ids)) != len(ids):
        problems.append("duplicate prompt ids")
    if [r["order"] for r in rows] != list(range(len(rows))):
        problems.append("order is not 0..n-1")
    cells = {(r["category"], r["length"], r["language"]) for r in rows}
    if len(cells) != 24:
        problems.append(f"expected the full 4x3x2 grid, got {len(cells)} cells")
    for r in rows:
        low, high = BANDS[r["length"]]
        n = len(enc(r["text"]))
        if n != r["tokens"]:
            problems.append(f"{r['id']}: recorded {r['tokens']} tokens, tokenizer says {n}")
        if not (low <= n <= high):
            problems.append(f"{r['id']}: {n} tokens outside {low}..{high}")
        if r["text_sha256"] != sha256_text(r["text"]):
            problems.append(f"{r['id']}: text_sha256 mismatch")
        if re.fullmatch(r"[\s0-9,]+", r["text"]):
            problems.append(f"{r['id']}: looks like a random-id / numeric-only prompt")
        if len(r["note"]) < 12:
            problems.append(f"{r['id']}: note too short")
    for lang in ("zh", "en"):
        if sum(1 for r in rows if r["language"] == lang) != 12:
            problems.append(f"language {lang} is not 12/24")
    for cat in ("code", "prose", "tabular", "dialogue"):
        if sum(1 for r in rows if r["category"] == cat) != 6:
            problems.append(f"category {cat} is not 6/24")
    for length in ("short", "medium", "long"):
        if sum(1 for r in rows if r["length"] == length) != 8:
            problems.append(f"length {length} is not 8/24")
    if len(answers) != 20:
        problems.append(f"expected 20 fixed-answer items, got {len(answers)}")
    ans_ids = [a["id"] for a in answers]
    if len(set(ans_ids)) != len(ans_ids):
        problems.append("duplicate answer ids")
    for a in answers:
        if not a["answer"]:
            problems.append(f"{a['id']}: empty answer")
        if a["kind"] == "mcq" and a["answer"] not in (a.get("choices") or []):
            problems.append(f"{a['id']}: MCQ answer not in choices")
    return problems


# --------------------------------------------------------------------------------------------
# freeze / provenance machinery
# --------------------------------------------------------------------------------------------
# The artifact is a *record*, not a build output.  --check regenerates and compares byte
# for byte; --write is the only writer, must be confirmed (--i-know) and explained (--why),
# and appends the same information to PROVENANCE.md.
FIELD_ORDER = ("order", "language", "category", "length", "tokenizer", "tokens_estimated",
               "note", "source", "tokens", "text_sha256")
TABLE_BEGIN = "<!-- BEGIN PROMPT TABLE (generated; do not hand-edit) -->"
TABLE_END = "<!-- END PROMPT TABLE -->"
HISTORY_BEGIN = "<!-- BEGIN CHANGE HISTORY -->"
HISTORY_END = "<!-- END CHANGE HISTORY -->"
FROZEN_PROVENANCE = "527a284c712a025674ee48a077f3b79afa293456"


@dataclass(frozen=True)
class Diff:
    """One difference between the frozen artifact and a fresh regeneration."""

    pid: str
    field: str
    old: object
    new: object
    detail: str

    def render(self) -> str:
        return f"{self.field.upper():8s} {self.pid}: {self.detail}"


def read_jsonl(path: pathlib.Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def serialize_jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def content_sha256(rows: list[dict]) -> str:
    """Hash of the corpus *content*: every row field except ``source``.

    ``source`` says where a prompt was cut from.  When documents are merged the path
    moves but the words do not, so a whole-file hash changes while the corpus is the
    same.  Leaving ``source`` out makes this hash stable across such metadata-only
    moves; it is the id to quote when asking "is this the same corpus?".
    """
    digest = hashlib.sha256()
    for row in rows:
        payload = {key: value for key, value in row.items() if key != "source"}
        digest.update((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
    return digest.hexdigest()


def _short(sha: str) -> str:
    return f"{sha[:16]}…"


def _clip(value: object, limit: int = 120) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _first_diff_byte(old: str, new: str) -> int:
    limit = min(len(old), len(new))
    for index in range(limit):
        if old[index] != new[index]:
            return len(old[:index].encode("utf-8"))
    return len(old[:limit].encode("utf-8"))


def _text_diff(pid: str, old: dict, new: dict) -> Diff:
    old_bytes = old["text"].encode("utf-8")
    new_bytes = new["text"].encode("utf-8")
    return Diff(pid, "text", old["text"], new["text"],
                f"text_sha256 {_short(old['text_sha256'])} → {_short(new['text_sha256'])}, "
                f"bytes {len(old_bytes)} → {len(new_bytes)} (Δ{len(new_bytes) - len(old_bytes):+d}), "
                f"tokens {old['tokens']} → {new['tokens']} (Δ{new['tokens'] - old['tokens']:+d}), "
                f"first diff at byte {_first_diff_byte(old['text'], new['text'])}")


def diff_rows(old_rows: list[dict], new_rows: list[dict]) -> list[Diff]:
    diffs: list[Diff] = []
    old = {row.get("id"): row for row in old_rows}
    new = {row.get("id"): row for row in new_rows}
    for row in old_rows:
        if row.get("id") not in new:
            diffs.append(Diff(row.get("id", "?"), "extra", True, False,
                              "the frozen artifact has this row; regeneration does not produce it"))
    for row in new_rows:
        if row.get("id") not in old:
            diffs.append(Diff(row.get("id", "?"), "missing", False, True,
                              "the frozen artifact has no row for this prompt; regeneration does produce it"))
    for row in new_rows:
        before = old.get(row.get("id"))
        if before is None:
            continue
        keys = list(FIELD_ORDER)
        for key in list(row) + list(before):
            if key != "id" and key not in keys:
                keys.append(key)
        text_changed = before.get("text") != row.get("text")
        for key in keys:
            if key == "text":
                if text_changed:
                    diffs.append(_text_diff(row["id"], before, row))
                continue
            if text_changed and key in ("text_sha256", "tokens"):
                # Already implied by the TEXT line; reporting them again would count
                # one change three times.
                continue
            if before.get(key, "<absent>") != row.get(key, "<absent>"):
                diffs.append(Diff(row["id"], key, before.get(key), row.get(key),
                                  f"{key} {_clip(before.get(key))!r} → {_clip(row.get(key))!r}"))
    return diffs


def print_diffs(diffs: list[Diff], stream=None) -> None:
    stream = stream or sys.stderr
    print(f"  {len(diffs)} difference(s) against the frozen artifact:", file=stream)
    for diff in diffs:
        print("  " + diff.render(), file=stream)


def validate_sources(rows: list[dict]) -> list[str]:
    """Every ``source`` must resolve on the tree; a repo anchor must be unique."""
    problems: list[str] = []
    for row in rows:
        source = row.get("source", "")
        if source.startswith("repo:"):
            rel, _, anchor = source[len("repo:"):].partition("#")
            path = ROOT / rel
            if not path.is_file():
                problems.append(f"{row['id']}: source file {rel} does not exist")
                continue
            if not anchor:
                problems.append(f"{row['id']}: source {source!r} has no anchor")
                continue
            count = path.read_text(encoding="utf-8", errors="replace").count(anchor)
            if count != 1:
                problems.append(f"{row['id']}: anchor {anchor!r} occurs {count} times in {rel}")
        elif source.startswith("authored:"):
            if row["id"] not in DIALOGUES:
                problems.append(f"{row['id']}: authored source but no inline dialogue")
        else:
            problems.append(f"{row['id']}: unrecognised source {source!r}")
    return problems


def _display(path: pathlib.Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _origin_cell(origin: dict) -> str:
    if origin["kind"] == "frozen":
        return f"`frozen:{origin['file']}`"
    return f"`{origin['kind']}`"


def render_provenance(*, rows: list[dict], origins: list[dict], prompts_path: pathlib.Path,
                      answers_path: pathlib.Path, answers: list[dict], tokenizer_label: str,
                      history: str, stamp: str, who: str) -> str:
    data = serialize_jsonl(rows).encode("utf-8")
    full_sha = sha256_bytes(data)
    content_sha = content_sha256(rows)
    generator_sha = sha256_bytes((ROOT / GENERATOR).read_bytes())
    answers_sha = sha256_bytes(serialize_jsonl(answers).encode("utf-8"))
    out = [
        "# P7 固定语料：来源与冻结记录（PROVENANCE）",
        "",
        "> 本文件的指纹与表格由 `tools/build_p7_prompts.py --write` 生成，**不要手改**。",
        "> 对 `data/prompts/*.jsonl` 的任何改动都必须走 `--write --i-know --why ...`，",
        "> 并在第 5 节留下一条变更历史。`--check`（默认）从活文档重新生成并逐字节比对，",
        "> 有任何差异就非零退出——**不会静默覆盖**。",
        "",
        "## 1. 产物指纹",
        "",
        "```text",
        f"artifact        {_display(prompts_path)}",
        f"rows            {len(rows)}",
        f"bytes           {len(data)}",
        f"sha256_full     {full_sha}",
        f"sha256_content  {content_sha}",
        f"legacy_full     {LEGACY_FULL_SHA256}",
        f"answers         {_display(answers_path)}",
        f"answers_sha256  {answers_sha}",
        f"generator_sha   {generator_sha}",
        f"tokenizer       {tokenizer_label}",
        f"frozen_at       {stamp}",
        f"frozen_by       {who}",
        "```",
        "",
        f"> `sha256_full` 覆盖整份 JSONL 的每一个字节（含 `source`）；`sha256_content` 排除",
        "> `source` 字段，只覆盖 `text`/`tokens`/`note` 等语料字段。文档合并只会让 `source`",
        "> 里的路径变化，因此**判断“语料有没有变”用 `sha256_content`，判断“产物有没有被改过”",
        "> 用 `sha256_full`**。`legacy_full` 是 commit "
        f"{LEGACY_COMMIT} 时的全文 sha（旧 `source` 路径）；把 7 条",
        "> `source` 还原成 docs/design|docs/notes 的旧路径即可复现它，逐条 `text`/`tokens` 与本表相同。",
        "",
        "## 2. 逐条冻结表",
        "",
        TABLE_BEGIN,
        "| # | prompt_id | text_sha256 | tokens | bytes | source | text_origin | origin_sha256 |",
        "|---:|---|---|---:|---:|---|---|---|",
    ]
    for row, origin in zip(rows, origins):
        out.append(
            f"| {row['order']} | `{row['id']}` | `{row['text_sha256']}` | {row['tokens']} | "
            f"{len(row['text'].encode('utf-8'))} | `{row['source']}` | {_origin_cell(origin)} | "
            f"`{origin['sha256']}` |")
    out.append(TABLE_END)
    out += [
        "",
        "- `text_origin`：`repo` = 生成时从活文档按 anchor 现切；`frozen:<path>` = 文本已冻结、",
        "  不再随活文档漂移；`authored` = 生成器内联的对话。",
        "- `origin_sha256`：`repo` 行是生成时源文件字节的 sha256；`frozen` 行是归档文件字节的",
        "  sha256；`authored` 行是该条文本自身的 sha256（文本就写在生成器里，没有外部文件）。",
        "",
    ]
    frozen = [(row, origin) for row, origin in zip(rows, origins) if origin["kind"] == "frozen"]
    if frozen:
        out += ["## 3. 冻结条目（不随活文档漂移）", ""]
        for row, origin in frozen:
            out += [
                f"- `{row['id']}`：**此条冻结于归档文本，不再随活文档漂移**。文本取自",
                f"  `{origin['file']}`（sha256=`{origin['sha256']}`，与 commit {LEGACY_COMMIT} 的产物",
                f"  `p7_natural_20261211.jsonl`（blob `{FROZEN_PROVENANCE}`）中该条 `text` 逐字节一致）。",
                f"  `source` 仍指向 `{row['source']}`，只用于核对锚点仍然唯一，",
                "  **不再从该文件切文本**。",
                "",
            ]
    out += ["## 4. 生成时源文件 sha256", "",
            "| 文件 | sha256 | 用途 |", "|---|---|---|"]
    files: dict[str, tuple[str, str]] = {}
    for origin in origins:
        if origin["kind"] != "authored":
            files[origin["file"]] = (origin["sha256"], origin["kind"])
    for name in sorted(files):
        sha, kind = files[name]
        out.append(f"| `{name}` | `{sha}` | {kind} |")
    out += [
        "",
        "## 5. 变更历史",
        "",
        "每次 `--write` 追加一条（时间、谁、改了哪几条、为什么）。本块之外的手改视为违规。",
        "",
        HISTORY_BEGIN,
        history.strip("\n"),
        HISTORY_END,
        "",
    ]
    return "\n".join(out)


def read_history(text: str) -> str:
    if HISTORY_BEGIN not in text or HISTORY_END not in text:
        return ""
    return text.split(HISTORY_BEGIN, 1)[1].split(HISTORY_END, 1)[0].strip("\n")


def format_history_entry(*, stamp: str, who: str, why: str, diffs: list[Diff],
                         full_old: str | None, full_new: str,
                         content_old: str | None, content_new: str) -> str:
    ids = sorted({diff.pid for diff in diffs})
    lines = [f"### {stamp} · {who}", "", f"- **理由**：{why}"]
    if ids:
        lines.append(f"- **变更条目**（{len(ids)} 条）：" + "、".join(f"`{pid}`" for pid in ids))
    else:
        lines.append("- **变更条目**：无（只刷新 PROVENANCE 表）")
    lines.append(f"- **全文 sha256**：`{full_old or '(none)'}` → `{full_new}`")
    lines.append(f"- **内容 sha256**：`{content_old or '(none)'}` → `{content_new}`")
    if diffs:
        lines.append("- **明细**：")
        lines.extend(f"  - {diff.render()}" for diff in diffs)
    return "\n".join(lines)


def parse_fingerprint(text: str) -> dict[str, str]:
    if "```text" not in text:
        return {}
    block = text.split("```text", 1)[1].split("```", 1)[0]
    out: dict[str, str] = {}
    for line in block.strip().splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[0].strip()] = parts[1].strip()
    return out


def parse_prompt_table(text: str) -> dict[str, dict]:
    if TABLE_BEGIN not in text or TABLE_END not in text:
        return {}
    block = text.split(TABLE_BEGIN, 1)[1].split(TABLE_END, 1)[0]
    out: dict[str, dict] = {}
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 8 or not cells[0].isdigit():
            continue
        out[cells[1].strip("`")] = dict(
            order=int(cells[0]),
            text_sha256=cells[2].strip("`"),
            tokens=int(cells[3]),
            bytes=int(cells[4]),
            source=cells[5].strip("`"),
            text_origin=cells[6].strip("`"),
            origin_sha256=cells[7].strip("`"),
        )
    return out


def verify_provenance(path: pathlib.Path, rows: list[dict], origin_by_id: dict[str, dict]
                      ) -> tuple[list[str], list[str]]:
    """Return ``(problems, notices)``; problems fail ``--check``, notices do not."""
    problems: list[str] = []
    notices: list[str] = []
    if not path.is_file():
        return [f"{_display(path)} is missing; the frozen corpus has no provenance record"], []
    text = path.read_text(encoding="utf-8")
    fingerprint = parse_fingerprint(text)
    data = serialize_jsonl(rows).encode("utf-8")
    full_sha = sha256_bytes(data)
    if fingerprint.get("sha256_full") != full_sha:
        problems.append(f"sha256_full {fingerprint.get('sha256_full')!r} != artifact {full_sha}")
    if fingerprint.get("sha256_content") != content_sha256(rows):
        problems.append("sha256_content != artifact")
    if fingerprint.get("rows") != str(len(rows)):
        problems.append(f"rows {fingerprint.get('rows')!r} != {len(rows)}")
    if fingerprint.get("bytes") != str(len(data)):
        problems.append(f"bytes {fingerprint.get('bytes')!r} != {len(data)}")
    table = parse_prompt_table(text)
    if not table:
        problems.append("prompt table is missing")
    for row in rows:
        record = table.get(row["id"])
        if record is None:
            problems.append(f"no table row for {row['id']}")
            continue
        if record["text_sha256"] != row["text_sha256"]:
            problems.append(f"{row['id']}: text_sha256 {_short(record['text_sha256'])} "
                            f"!= artifact {_short(row['text_sha256'])}")
        if record["tokens"] != row["tokens"]:
            problems.append(f"{row['id']}: tokens {record['tokens']} != artifact {row['tokens']}")
        size = len(row["text"].encode("utf-8"))
        if record["bytes"] != size:
            problems.append(f"{row['id']}: bytes {record['bytes']} != artifact {size}")
        if record["source"] != row["source"]:
            problems.append(f"{row['id']}: source {record['source']!r} != artifact {row['source']!r}")
        origin = origin_by_id.get(row["id"])
        if origin is not None and record["origin_sha256"] != origin["sha256"]:
            notices.append(f"{row['id']}: source file {origin['file']} sha256 "
                           f"{record['origin_sha256'][:12]}… → {origin['sha256'][:12]}… "
                           "(text unaffected)")
    if len(table) != len(rows):
        problems.append(f"{len(table)} table rows for {len(rows)} prompts")
    if not read_history(text).strip():
        problems.append("change history is empty")
    return problems, notices


def default_who() -> str:
    try:
        proc = subprocess.run(["git", "config", "user.name"], cwd=ROOT,
                              capture_output=True, text=True, check=False)
        name = proc.stdout.strip()
        if name:
            return name
    except OSError:
        pass
    return os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="(default) regenerate and compare byte for byte; never writes")
    mode.add_argument("--write", action="store_true",
                      help="rewrite the artifact and PROVENANCE.md (requires --i-know and --why)")
    ap.add_argument("--i-know", action="store_true",
                    help="confirm that the printed change list is intended (required with --write)")
    ap.add_argument("--why", default=None,
                    help="reason for the change; recorded in the PROVENANCE.md history")
    ap.add_argument("--who", default=None,
                    help="name recorded in the history entry (default: git user.name)")
    ap.add_argument("--prompts", type=pathlib.Path, default=OUT_PROMPTS)
    ap.add_argument("--answers", type=pathlib.Path, default=OUT_ANSWERS)
    ap.add_argument("--provenance", type=pathlib.Path, default=PROVENANCE)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args(argv)
    who = a.who or default_who()

    try:
        label, enc = load_tokenizer(a.model)
        rows, origins = build_prompts(enc, label)
    except SystemExit as exc:
        print(f"[build] {exc}", file=sys.stderr)
        return 1
    answers = build_answers()
    origin_by_id = {row["id"]: origin for row, origin in zip(rows, origins)}
    frozen_rows = read_jsonl(a.prompts)
    frozen_answers = read_jsonl(a.answers)

    if a.write:
        problems = validate(rows, answers, enc) + validate_sources(rows)
        if problems:
            print("P7 prompt set: FAIL (regeneration does not validate; nothing written)",
                  file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 1
        diffs = diff_rows(frozen_rows, rows) + diff_rows(frozen_answers, answers)
        prov_problems = verify_provenance(a.provenance, frozen_rows, origin_by_id)[0] if frozen_rows else []
        print(f"[build] regenerated {len(rows)} prompts / {len(answers)} answers from the live tree")
        print(f"[build] frozen artifact: {_display(a.prompts)} ({len(frozen_rows)} rows)")
        if diffs:
            print_diffs(diffs, stream=sys.stdout)
        else:
            print("  no prompt/answer difference")
        if prov_problems:
            print(f"  PROVENANCE needs a refresh ({len(prov_problems)} problem(s)):")
            for problem in prov_problems:
                print(f"    - {problem}")
        if not diffs and not prov_problems:
            print("[build] --write: nothing to change; artifact and PROVENANCE already consistent")
            return 0
        if not a.i_know:
            print("[build] --write refused: the change list above is not confirmed; no file was"
                  " touched.\n        re-run with --i-know --why '...' if the change is intended",
                  file=sys.stderr)
            return 2
        if not a.why:
            print("[build] --write refused: --why '...' is required (it becomes the history entry);"
                  " no file was touched", file=sys.stderr)
            return 2

        old_bytes = a.prompts.read_bytes() if a.prompts.is_file() else b""
        old_full = sha256_bytes(old_bytes) if old_bytes else None
        old_content = content_sha256(frozen_rows) if frozen_rows else None
        write_jsonl(a.prompts, rows)
        write_jsonl(a.answers, answers)
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        history = read_history(a.provenance.read_text(encoding="utf-8")) if a.provenance.is_file() else ""
        entry = format_history_entry(
            stamp=stamp, who=who, why=a.why, diffs=diffs,
            full_old=old_full, full_new=sha256_bytes(a.prompts.read_bytes()),
            content_old=old_content, content_new=content_sha256(rows))
        history = f"{history}\n\n{entry}".strip() if history else entry
        a.provenance.parent.mkdir(parents=True, exist_ok=True)
        a.provenance.write_text(
            render_provenance(rows=rows, origins=origins, prompts_path=a.prompts,
                              answers_path=a.answers, answers=answers, tokenizer_label=label,
                              history=history, stamp=stamp, who=who),
            encoding="utf-8")
        print(f"[build] wrote {_display(a.prompts)}  ({len(rows)} prompts, "
              f"sha256={sha256_bytes(a.prompts.read_bytes())})")
        print(f"[build] wrote {_display(a.answers)}  ({len(answers)} answers)")
        print(f"[build] wrote {_display(a.provenance)}  (history entry by {who})")
        return 0

    # ---- default: --check ------------------------------------------------------------------
    if not a.prompts.is_file() or not a.answers.is_file():
        print(f"[build] missing frozen artifact {_display(a.prompts)} or {_display(a.answers)};\n"
              "        create it once with --write --i-know --why '...'", file=sys.stderr)
        return 1

    problems = validate(rows, answers, enc) + validate_sources(frozen_rows)
    if problems:
        print("P7 prompt set: FAIL", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    diffs = diff_rows(frozen_rows, rows) + diff_rows(frozen_answers, answers)
    failed = False
    if diffs:
        print("P7 prompt set: FAIL (regeneration is not byte-identical to the frozen artifact)",
              file=sys.stderr)
        print_diffs(diffs)
        failed = True
    else:
        for name, path, frozen in (("prompts", a.prompts, frozen_rows),
                                   ("answers", a.answers, frozen_answers)):
            if serialize_jsonl(frozen).encode("utf-8") != path.read_bytes():
                print(f"  FORMAT   {name}: bytes differ from the canonical serialization"
                      " (key order / spacing)", file=sys.stderr)
                failed = True
    prov_problems, notices = verify_provenance(a.provenance, frozen_rows, origin_by_id)
    for problem in prov_problems:
        print(f"  - PROVENANCE: {problem}", file=sys.stderr)
    failed = failed or bool(prov_problems)
    for notice in notices:
        print(f"  note  {notice}")
    if failed:
        print("  refusing to overwrite: the artifact is a record, not an output.\n"
              "  if the change is intended: --write --i-know --why '...'", file=sys.stderr)
        return 1

    print(f"P7 prompt set: OK  {_display(a.prompts)}  ({len(frozen_rows)} prompts)")
    print(f"  sha256         = {sha256_bytes(a.prompts.read_bytes())}")
    print(f"  content_sha256 = {content_sha256(frozen_rows)}")
    print(f"  legacy_full    = {LEGACY_FULL_SHA256}  (commit {LEGACY_COMMIT}; old source paths)")
    print(f"P7 fixed answers: OK {_display(a.answers)}  ({len(frozen_answers)} items, "
          f"sha256={sha256_bytes(a.answers.read_bytes())})")
    for cat in ("code", "prose", "tabular", "dialogue"):
        subset = [row for row in frozen_rows if row["category"] == cat]
        print(f"  {cat:8s} n={len(subset):2d}  "
              f"zh={sum(row['language'] == 'zh' for row in subset)} "
              f"en={sum(row['language'] == 'en' for row in subset)}  "
              f"tokens={min(row['tokens'] for row in subset)}..{max(row['tokens'] for row in subset)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
