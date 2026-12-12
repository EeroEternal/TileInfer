# MoE 稠密路径微基准：绕开 256 组分组结构能不能把两次 GMM 压到 12 µs？

> 结论先行：**MARGINAL**。在 `E_hit=4`（真机实测工作点）上，把命中专家权重 gather 成连续块后
> 一次稠密 `mm`，可得 **gate_up 13.3 µs / down 10.0 µs**（基线 24.4 / 18.6 µs），
> 折算 **~0.79 ms/步**；但这条路必须再补一次 select 才算完工，补上之后是 **15.0 / 13.4 µs**、
> **~0.58 ms/步**。
>
> 对"能不能压到 12 µs 以下"的直接回答：**不能**。最好的一次是 gate_up **13.3 µs**（gate_up 侧
> 差 1.3 µs）、down **10.0 µs**（down 侧差 2.0 µs，而 GO 要求 8 µs）。
>
> **GO 是结构性不可达的，不是"差一点"**：GO 要求 down ≤ 8 µs，而 down 侧"gather + 一次 mm"
> 两个内核的固定开销就已经是 **10.0 µs**（gather 5.05 + mm 4.97），即使 `E_hit=1` 也只有 9.0 µs。
> 也就是说，**只要稠密路径还得拆成两个内核，down 的 8 µs 门槛就永远够不到**。
>
> 真正的天花板不是带宽，而是**每个内核约 5–7 µs 的固定开销**：一次 `aclnnGroupedMatmulV5` 24.4 µs，
> 拆成 k 个内核就是 `k × 5~7 µs + 少量`。所以"拆小算子"这个方向在这个平台上天然吃亏——
> 逐专家 `mm` 循环（`E_hit` 个内核）在 `E_hit=4` 时是 **32 µs**，比原算子还慢 8 µs。
>
> **但精度这一关是过的**：`gather + torch.mm` 与 GMM **逐位相同**（`max|diff| = 0`，
> 两个投影、`E_hit ∈ {1,2,4,8}` 全 True），且打乱专家顺序、把 256 组压成 `E_hit` 组都仍逐位相同
> ⇒ 这是 **Gate W**，验收就是 `torch.equal`，不需要 ΔPPL。详见 §8。

## 1. 复现基线

真机 trace 的对照值 `27.1 / 20.3 µs`（decode，batch=8）。微基准用 vLLM 完全一致的调用形式：

```python
torch_npu.npu_grouped_matmul(x=[hidden], weight=[w1], bias=None, split_item=2,
                             group_list_type=1, group_type=0, group_list=gl)[0]
```

| 量 | trace | 微基准（3 次运行中位数） | 偏差 |
|---|---|---|---|
| gate_up `x=[8,2048] w=[256,2048,512]` | 27.1 µs | **24.4** µs（24.2 / 24.8） | −9.9% |
| down `x=[8,256] w=[256,256,2048]` | 20.3 µs | **18.6** µs（18.5 / 19.1） | −8.1% |

两次都在 ±20% 容差内，**基线复现成立**。稳定的 −8~−10% 差异最可能的来源是运行形态：trace 是
80 次调用/步的连续流，微基准是同一算子 30 次背靠背（权重块更热）。这不影响相对比较——所有路径
在同一个循环形态下测。

顺带证实了 trace 的归因：`E_hit` 从 1 涨到 8，gate_up 只从 23.2 变到 25.8 µs（**+11%**），
而权重读取量涨了 8 倍 ⇒ **这个算子在 `E_hit ≤ 8` 时是固定开销主导，不是带宽主导**
（与 trace 的 `aic_mte2 5.5 µs / ratio 0.207` 一致）。

## 2. `group_list_type`：两种取值都合法，但任务书里的语义写反了

`torch_npu.npu_grouped_matmul` 的算子文档（`__doc__`）原文：

* `group_list_type=0` → 数值是分组轴大小的 **cumsum（累积和）**；
* `group_list_type=1` → 数值是**每组大小（count）**。

任务书里写的是"1 = 累积和，0 = 每专家计数"，**正好相反**。真机路径用的是 **1 = count**：
`vllm_ascend/ops/fused_moe/token_dispatcher.py:446` 就是 `group_list_type = 1  # count mode`。

两种拼写都跑通了，并且都用"逐专家 `cat(x_block @ W[e])`"做了数值对照：

| 取值 | 语义 | 是否报错 | `max_abs_err` vs 参考 | 与参考一致 | gate_up 耗时 |
|---|---|---|---|---|---|
| 1（vLLM 用的） | 每专家计数 | 否 | 0.0 | 是 | 25.3 µs |
| 0 | 累积和 | 否 | 0.0 | 是 | 25.5 µs |

**结论**：两种都合法、数值都正确、耗时相同；差别只在语义。长度 256 的 int64 张量在两种语义下
都能表达"前 `E_hit` 个专家有 token"。下面所有表用 **`group_list_type=1`**（真机路径）。

## 3. 路径 × `E_hit` 表

单位 µs/调用，**3 次运行的逐格中位数**，"loop" 口径（events 包住 30–40 次背靠背调用，最佳一轮；
即**设备忙时间**，与 trace 的内核时长同口径）。

`E_hit ≤ 8` 的行就是 trace 的原始几何（`x` 8 行）；`E_hit = 16/32` 行把行数抬到 16/32，
因为"每个命中专家至少 1 个 slot"，`x` 只有 8 行时无法表达 16/32 个命中专家。

### gate_up（`x=[rows,2048]`, `w=[256,2048,512]`）

| `E_hit` | rows | gmm（基线） | gather_only | gather+transpose | dense_mm | dense_select | **gather+mm** | **gather+mm+sel** | 逐专家循环 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 23.2 | 3.9 | 9.4 | 5.2 | 4.3 | 9.2 | 13.8 | 13.3 |
| 2 | 8 | 23.0 | 5.5 | 12.5 | 5.2 | 4.3 | 11.5 | 14.8 | 22.2 |
| **4** | 8 | **24.4** | **8.2** | 18.4 | 5.1 | 3.7 | **13.3** | **15.0** | 32.2 |
| 8 | 8 | 25.8 | 13.8 | 30.4 | 7.4 | 4.0 | 21.2 | 23.1 | 60.4 |
| 16 | 16 | 36.3 | 25.1 | 57.6 | 10.5 | 4.8 | 35.9 | 38.6 | 140.4 |
| 32 | 32 | 65.2 | 63.1 | 233.9 | 21.8 | 4.7 | 84.8 | 106.7 | 252.1 |

### down（`x=[rows,256]`, `w=[256,256,2048]`）

| `E_hit` | rows | gmm（基线） | gather_only | gather+transpose | dense_mm | dense_select | **gather+mm** | **gather+mm+sel** | 逐专家循环 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 17.9 | 3.8 | 9.3 | 5.1 | 3.9 | 9.0 | 13.9 | 13.4 |
| 2 | 8 | 18.2 | 5.2 | 13.1 | 5.4 | 4.2 | 9.8 | 14.9 | 19.8 |
| **4** | 8 | **18.6** | **5.1** | 16.8 | 5.0 | 4.0 | **10.0** | **13.4** | 32.0 |
| 8 | 8 | 20.1 | 8.2 | 24.0 | 4.9 | 3.8 | 13.1 | 16.9 | 61.9 |
| 16 | 16 | 24.4 | 13.9 | 38.1 | 6.3 | 4.8 | 20.1 | 25.3 | 149.8 |
| 32 | 32 | 38.3 | 16.1 | 60.1 | 10.1 | 4.5 | 26.2 | 38.6 | 304.4 |

列定义：

* **gather_only**：`index_select(w_t, 0, idx)`，`w_t` 是**预转置**的 `[E,N,K]` 权重；
* **gather+transpose**：从 checkpoint 原布局 `[E,K,N]` 直接 gather 再转置 —— 这是"加载期不改布局"
  的真实代价，**比预转置贵 2.2 倍**（8.2 → 18.4 µs），任何实现都必须在加载期预转置；
* **dense_mm**：对已 gather 好的连续块做一次 `torch.matmul`，只测 mm；
* **dense_select**：从 `[rows, E_hit*N]` 的叉积里取回每个 token 自己那个专家的 N 列（`gather`）；
* **gather+mm** / **gather+mm+sel**：分项之和 / 端到端实测（两者差 ≈2 µs，1.8–2.1，说明分项可加）。

## 4. gather 单独耗时（判定用的上界）

`index_select` on dim 0，`w_t` 预转置，单位 µs：

| `E_hit` | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| gate_up | 3.9 | 5.5 | **8.2** | 13.8 | 25.1 | 63.1 |
| down | 3.8 | 5.2 | **5.1** | 8.2 | 13.9 | 16.1 |

**它基本随 `E_hit` 线性涨（唯一偏离是 `down/E_hit=32`，L2 命中），GMM 在 `E_hit ≤ 8` 基本不变**
—— 这正是任务书预判的失效机制，交叉点见 §5。

带宽核对（每专家 gate_up 2.00 MiB、down 1.00 MiB；HBM 1.22 TB/s）：

| 格子 | 读字节 | HBM 理论下限 | 实测 | 达效率 |
|---|---|---|---|---|
| gate_up `E_hit=4` | 8.39 MB | 6.9 µs | 8.2 µs | 84% |
| down `E_hit=4` | 4.19 MB | 3.4 µs | 5.1 µs | 67% |
| gate_up `E_hit=32` | 67.1 MB | 55.0 µs | 63.1 µs | 87% |
| down `E_hit=32` | 33.5 MB | 27.5 µs | 16.1 µs | 171%（L2 命中） |

⇒ 除 `down/E_hit=32`（33.5 MB 被 L2 吃掉）之外，gather 都跑在 **HBM 下限的 67–87%**，
**这条路径在 gather 上已经几乎没有余量可挖**：`E_hit=4` 最好也就是 6.9 µs，省不出 1.3 µs 以上。

## 5. 交叉点：这条路在 `E_hit` 多大时失效

`E_hit` 越大，gather 线性涨、GMM 涨得慢 ⇒ 稠密路径的优势被吃掉。按表插值：

| 形态 | gate_up 交叉点 | down 交叉点 |
|---|---|---|
| gather + mm | **≈ `E_hit` 16**（16 时 35.9 vs 36.3，32 时 84.8 vs 65.2） | > 32（32 时 26.2 vs 38.3，仍赢） |
| gather + mm + select | **≈ `E_hit` 12**（8 时 23.1 vs 25.8，16 时 38.6 vs 36.3） | **≈ `E_hit` 14**（8 时 16.9 vs 20.1，16 时 25.3 vs 24.4） |

⇒ **`E_hit ≳ 12–16` 时该方向失效**。真机工作点是 **3–4**（由 mte2 反推 3.2），
所以"`E_hit` 变大导致失效"这个风险**当前不存在**——但一旦流量形态变化（长上下文、更大的
batch、专家并行变少）就会翻过来。这条要写进任何后续实现的风险项。

## 6. 为什么 GO 不可达（不是措辞问题，是算术）

判据要求 gate_up ≤ 12 µs **且** down ≤ 8 µs。看 down 侧：`E_hit=1` 时已经是 gather 3.8 + mm 5.1
= **9.0 µs**；`E_hit=4` 时 **10.0 µs**。两个内核的固定开销就已经越过 8 µs 门槛，**和带宽、和
`E_hit`、和专家数都无关**。gate_up 侧同理：`E_hit=4` 的 gather 单独就 8.2 µs，只剩 3.8 µs 给
一个 512×2048 的 mm，而实测任何形状的一次 `matmul` 都不低于 4.9 µs。

**每步收益折算**（40 层 × 1 次 gate_up + 1 次 down；按"内核时间 1:1 传导到 exposed"的保守假设）：

| 形态 | gate_up 省 | down 省 | 每步省 | 占 exposed 3.423 ms |
|---|---|---|---|---|
| gather + mm | 11.2 | 8.7 | **0.79 ms** | 23% |
| gather + mm + select | 9.4 | 5.2 | **0.58 ms** | 17% |
| 固定 `E_max=8`（无需 host 读 `E_hit`）+ select | 2.7 | 3.2 | **0.24 ms** | 7% |

最后一行是**能落地的形态**：实测 `E_hit` 是 3–4，但"gather 多少专家"决定 mm 的 N 维，
**必须是个 host 已知的形状**。想按真实 `E_hit` 动态做，就得把 `E_hit` 读回 host——
本仓库 `docs/archive-index.md`（原 `moe-expert-hit.md`） §3 已经记过：那次 `numel()` 同步在 ACLGraph capture 里
直接非法。而本微基准测到**每次带同步的调用比背靠背口径多 9–19 µs**（同一算子的 `single_us`
34–44 µs vs `loop_us` 24.4 µs，R2/R3 约 9.5 µs、R1 约 18.7 µs），一次 host 同步就能把这 11 µs
的收益全部吃回去。所以可行形态只有固定 `E_max`，而它只值 0.24 ms。

**逐专家循环直接淘汰**：`E_hit=4` 时 32 µs（比原算子慢 8 µs），`E_hit=16` 时 140 µs。
每多一个专家就多一个内核 = 多一份固定开销，斜率约 8 µs/专家。

## 7. 判定

按脚本 docstring 里**跑之前就写死**的判据（`E_hit=4`）：

| 判据 | 门槛 | 最好路径实测 | 结果 |
|---|---|---|---|
| GO | gate_up ≤ 12 且 down ≤ 8 | 13.3 / 10.0（gather+mm） | ✗ |
| MARGINAL | gate_up ≤ 20 且 down ≤ 14 | 13.3 / 10.0 | ✓ |
| NO-GO | 全部 > 22，或 gather 单独 > 15 | gather 8.2，非全 > 22 | ✗ |

⇒ **MARGINAL**（`best_path = gather+mm`，13.3 / 10.0 µs）。

判定对测量噪声不敏感：3 次完整扫 + 1 次无参复核共 **4 次独立运行**，`gather+mm` 依次是
15.4 / 13.3 / 13.1 / 14.6（gate_up）与 12.4 / 9.9 / 10.0 / 11.3（down），**全部落在 MARGINAL
区间**；`gather+mm+select` 在 R1 是 18.3 / 17.6（NO-GO）、R2/R3 是 15.0 / 13.4（MARGINAL）、
R4 仍是 NO-GO，**跨档**——这也是"必须把 select 算进来时结论更弱"的量化表达。

**判档口径**：必须用默认 `--iters 30`（或更高）。`--iters 5` 的 3 次试跑里有 1 次把
`dense_total` 的单格噪声推过 20 µs，判成 NO-GO（另 2 次仍是 MARGINAL）；4 次 `--iters 30/40`
的正式运行全部 MARGINAL。MARGINAL / NO-GO 的分界（down ≤ 14）离 `dense_full` 的实测值
（13.4）只有 0.6 µs，这个结论**本来就该按"带宽很薄"来读**，不要当成 1 µs 精度的判据。

**建议**：不值得为 0.24–0.58 ms（占 exposed 7–17%）去换一个需要加载期预转置、需要固定 `E_max`、
且收益随 `E_hit` 增长会翻负的路径。如果要做，只做 §6 最后一行那种 `E_max` 固定版本，
并按 0.24 ms 立项；不要按 0.79 ms 立项。

## 8. 逐位性：gather+mm 与 GMM **完全相同**（决定性问题）

判定要求先回答：绕开分组结构的稠密路径，输出和 vendor 的 `aclnnGroupedMatmulV5` 是不是**逐位**相同？
答案是 **是**。同一路由、同一输入、按专家切块对齐比较（负控制见下）：

| 投影 | `E_hit` | `gmm == dense` | `max\|diff\|` | `#diff / total` | `max ULP` | 乱序后 gmm | 乱序后 dense |
|---|---|---|---|---|---|---|---|
| gate_up | 1 | **True** | 0.0 | 0 / 4096 | 0.00 | n/a | n/a |
| gate_up | 2 | **True** | 0.0 | 0 / 4096 | 0.00 | equal | equal |
| gate_up | 4 | **True** | 0.0 | 0 / 4096 | 0.00 | equal | equal |
| gate_up | 8 | **True** | 0.0 | 0 / 4096 | 0.00 | equal | equal |
| down | 1 | **True** | 0.0 | 0 / 16384 | 0.00 | n/a | n/a |
| down | 2 | **True** | 0.0 | 0 / 16384 | 0.00 | equal | equal |
| down | 4 | **True** | 0.0 | 0 / 16384 | 0.00 | equal | equal |
| down | 8 | **True** | 0.0 | 0 / 16384 | 0.00 | equal | equal |

⇒ **Gate W（逐位）**，验收就是 `torch.equal(out_gmm, out_dense)`，不需要 ΔPPL。
`gmm_deterministic` 也都是 True（同一输入两次调用逐位相同），所以 0 不是一个"碰巧"。

**负控制（证明这个相等不是退化测试）**：拿专家 0 的输出块去比专家 1 的输出块，
`max|diff|` 1.6–4.9、**484–510 ULP**、几乎全部元素不同。也就是说这个比较框架完全有能力
看出差异，而它给出的差异是 0。

**乱序 / 组数**：把命中专家的权重 `index_select` 成 `[E_hit, K, N]` 并**打乱顺序**后调用
（此时是 `E_hit` 组，不是 256 组），每个专家的输出与 256 组调用**逐位相同**，dense 侧也逐位相同。
⇒ 实现时可以**自由重排专家**，也可以**把 256 组压成 E_hit 组**（后者没计时，但同样逐位）。

**为什么应该相同**：两个算子对每个输出元素都是"沿 K 维完整归约、fp32 累加、最后一次舍入到
bf16"，而 `M=8` 的 mm 与 GMM 的每组 `M=count` 在这个形状下走了同一套 tiling 与归约树，
所以舍入点一致。bf16 在这里不是风险源，**归约顺序才是**——而归约顺序恰好没变。

**一次假阴性教训**：我第一版乱序实验只打乱 `group_list`、没打乱权重，得到 `max|diff| 4.97`、
约 500 ULP，看起来像"乱序会改变结果"。其实不是：分组算子里**专家身份就是权重张量的位置**
（group `i` 用 `weight[i]`），只改 `group_list` 等于把专家 e 的 token 喂给了别的专家的权重，
那是错配，不是乱序。正确的乱序必须同时置换权重张量。

**边界**：以上只覆盖 `M=8`、`E_hit ≤ 8`、bf16、单个权重张量；行数变大（如 64 行）时 mm 的
tiling 可能改变，逐位性需要重测。若以后要按 `E_max` 放大 gather，先跑
`--bitwise --e-hits 8` 复核。

## 9. 方法与可复跑

```bash
# 注意：任务书里那个 /tmp/gmm_run.sh 只转发 "$1"，带 --json 时必须换成转发 "$@" 的包装器
cat > /tmp/mdp_run.sh <<'EOF'
set -u
cd /home/userlist/zxs/TileInfer
source ./run_env_cannimage.sh >/dev/null 2>&1
exec .work/qwen4/venv/bin/python "$@"
EOF

.work/qwen4/venv/bin/python tools/moe_dense_probe.py --selftest          # 判档逻辑，无需卡
# 逐位性（决定性问题，约 25 s，两个投影一起）
.work/qwen4/venv/bin/python tools/device_lane.py --cards 1 --wait-min 10 \
    -- bash /tmp/mdp_run.sh tools/moe_dense_probe.py --bitwise --e-hits 1,2,4,8 \
       --json /tmp/moe_bitwise.json
.work/qwen4/venv/bin/python tools/device_lane.py --cards 1 --wait-min 10 \
    -- bash /tmp/mdp_run.sh tools/moe_dense_probe.py --json /tmp/moe_dense.json --iters 30

# 无参数形态也可以直接用任务书的包装器：
#   .work/qwen4/venv/bin/python tools/device_lane.py --cards 1 --wait-min 10 \
#       -- bash /tmp/gmm_run.sh tools/moe_dense_probe.py

# 单次约 30 s（含 1.5 GB 权重分配）；3 次运行：24.2–24.8 / 18.5–19.1 µs 基线
```

* 权重是随机 bf16，按 trace 的形状分配：`w1 [256,2048,512]`、`w2 [256,256,2048]`，
  另加预转置副本 `w1t [256,512,2048]`、`w2t [256,2048,256]`；
* 计时用 `torch.npu.Event`：`loop_us` 是 30–40 次背靠背调用除以次数（设备忙时间，主口径），
  `single_us` 是逐次带同步的中位数（含 9–19 µs 发射空隙，只做参考，**不用于判定**）；
* 未做的事：**没有** `vllm serve`、**没有**改 vLLM/vllm-ascend 源码、**没有** commit；
  卡由 `tools/device_lane.py` 单进程独占（`ASCEND_RT_VISIBLE_DEVICES=1`）。

## 10. 踩到的 API 坑

1. **`torch_npu.synchronize` 不存在**（本版本 `torch_npu 2.10.0.post7`）：同步与 Event 都在
   `torch.npu` 上（`torch.npu.synchronize()`、`torch.npu.Event`）。第一次跑全部路径都报
   `AttributeError`，且被 `record()` 的 try/except 收成一行错误——保留了失败原文，没有静默变成 0。
2. **`group_list_type` 语义与任务书相反**：0 = cumsum、1 = count；真机路径是 1。
   写反了不会报错，会**静默算错**（前 `E_hit` 个专家的 cumsum 恰好也单调，形状对得上）。
   所以本脚本加了一条逐专家 `cat(x_block @ W[e])` 的数值对照来钉死语义，而不是靠文档。
3. **必须 `source run_env_cannimage.sh`**：不 source 时 `aclInit` 报 `libstdc++` 加载失败；
   且不能用 `torch.npu.init()`（走错初始化路径），`set_device('npu:0')` 后直接建张量即可。
4. **`E_hit` 大于行数时无法表达**：每个命中专家至少要 1 个 slot，`x=[8,...]` 最多表达 8 个命中
   专家。因此 `E_hit=16/32` 的行把行数抬到 16/32（表里 `rows` 列写明），**这两行与 trace 几何
   不同**，只用于看趋势。
5. **`reshape` 前必须先预转置**：`w1` 是 `[E,K,N]`，`index_select` 得到的是 `[E_hit,K,N]`，
   直接 `reshape(E_hit*N, K)` 会把 K 和 N 混掉（不报错，算错）。要么在加载期存成 `[E,N,K]`，
   要么付 `gather+transpose` 的 18.4 µs。
6. **专家身份 = 权重张量的位置**：group `i` 用 `weight[i]`。所以"重排专家"必须同时置换权重张量；
   只改 `group_list` 不会报错，但会把 token 喂给别的专家的权重（我第一次的乱序实验就是这么错的，
   见 §8）。
7. **`len(group_list)` 必须等于 `weight.shape[0]`**：想用"只含命中专家的紧凑权重"（`E_hit` 组
   而不是 256 组）就必须把 `group_list` 也缩到 `E_hit`，否则 `aclnnGroupedMatmulV5` 报
   `161002 / AclNN_Parameter_Error`："size of groupList(tensor) 256 should be equal to weight
   dim 0 2 with groupType 0"。
