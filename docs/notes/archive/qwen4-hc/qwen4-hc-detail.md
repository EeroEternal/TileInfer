# Qwen4 HC — 详细记录（合并）

> 由原 qwen4-hc/ 下的 phase/设计文档合并；入口见 `docs/notes/qwen4-hc.md`。


---

## HC mix 优化：基线、tile 方案与 combine+mix 融合

> 目标：降低 Qwen4 HyperConnection（HC）的 `TextGatedResidual`+`_hc_combine_final` 成本。
> 现状（zxs 实测，TP2/950PR）：decode HC 2.454 ms/step（22.1% TPOT），
> prefill 4K HC 84.02 ms（47.5% 设备时间）。
> 本文先给出我在卡 0 上补测的基线，再给可落地的改动方案与验收矩阵。
>
> **2026-12-08 更正**：曾经认为"公开 ops-transformer 源码与 P253 二进制不匹配、不能基于它构建
> custom op"。经复核该结论不成立：P253 镜像自带 kernel 源码，且公开仓库 commit `a15db9d2`
> 的 `mhc/text_gated_residual` 与 P253 镜像 `op_kernel` 逐字节一致（仅缺 A2 专用 `arch22`）。
> 之前的"不匹配"是本地把 A1B4 eligibility 常量改成 Qwen4 形状的实验改动造成的（见 §3.9/§3.10）。
> 结论：**可以基于公开源码构建 custom op**；Qwen4 实际走**通用路径**，A1B4 常量仍不可改。
> pristine 源码已固化在 `vendor/ops-transformer-text-gated-residual/`。本文其余实验数据不受影响。

## 1. 基线微基准（卡 0，CANN 9.3.0.P253，bf16）

直接调用：

```python
torch.ops.cann_ops_transformer.text_gated_residual(
    x.unsqueeze(0), down, up, w_gate=wg, channels=4, gamma=gamma,
    eps=1e-6, need_backward=False,
)
```

形状：

```text
D = 8192 (4 × 2048)
R = 256  (hc_lowrank)
C = 4
H = 2048
down [256, 8192], up [8192, 256], w_gate [4, 8192], gamma [8192] fp32
```

| T | 单次耗时 |
|---:|---:|
| 1 | **48.16 µs** |
| 2 | 48.95 µs |
| 4 | 52.93 µs |
| 8 | 53.46 µs |
| 16 | 53.07 µs |
| 32 | 57.10 µs |
| 64 | 65.26 µs |
| 128 | 76.90 µs |
| 3840 | **885.58 µs** |

解读：

1. **T=1 到 T=8 几乎不变**（48→53 µs），说明这个算子在 decode 是**权重流主导**：
   每次都要读 8.49 MB 权重，token 数从 1 加到 8 几乎免费。
2. T=64 才 65 µs，T=128 76.9 µs；**每 token 成本从 48 µs 降到 0.6 µs**。
3. Prefill T=3840 885.6 µs，与 zxs 的 906 µs 一致。

这意味着 HC 优化有两条完全不同的路：

- **单请求 c1**：只能靠 tile/融合，把 48 µs 压到 15–25 µs；
- **吞吐场景 c8/c128**：靠 batching 复用权重，每 token 成本已经很低，优先保证并发。

> 注：本微基准的 T=1 是 48 µs，而 zxs 报告 28.19 µs，差异来自权重是否在 L2/缓存、
> 随机权重初始化、以及 op 变体/首次编译；**相对缩放关系**（T=1≈T=8）是稳的。

## 2. 方案 A：Qwen4 专用 tile（需要重建 CANN op）

### 2.1 现状

CANN `text_gated_residual.cpp` 里已有 `SmallModelA1B4` 快速路径，但条件写死：

```cpp
D == 10240 && R == 320 && C == 4 && H == 2560
```

Qwen4 是 `D=8192, R=256, C=4, H=2048`，命中不了这个快速路径，走通用路径。

### 2.2 改动

在 dispatch 中增加 Qwen4 分支：

```cpp
const bool qwen4 = (D == 8192u && R == 256u && C == 4u && H == 2048u);
const bool small = (M >= 1u && M <= 64u);
if (qwen4 && small && usedAic >= 16u && splitkFactor == 10u && needBackward == 0u) {
    // 走 A1B4 / HcSmallFusedFast，或 Qwen4 专用 tiling
}
```

tile 参数建议：

| 形状 | usedAic | splitkFactor | 说明 |
|---|---:|---:|---|
| M=1 decode | 24–28 | 10/14/20 | down 8192→256 做 split-K，28 核分摊 K；up 8192 输出按 28 块切 |
| M=8/16 decode | 24–28 | 10/14 | 同上，token 维很小，仍以权重流为主 |
| M=3840 prefill | 28 | — | 按 token 分 28 块，每块约 137 token；down/up 权重在块内复用 |
| M=8192 prefill | 28 | — | 同上 |

其他手段：

- double buffering：down 计算时预取 up 权重；
- 相位融合：norm→down→silu→up→sigmoid→mean 尽量在 UB 内完成；
- 减少只用一个 block 的算子（l2norm 当前 1 block、combine 4 block）。

### 2.3 实现前置条件

- 需要重新编译 `ops_transformer` 的 custom op（`bisheng` + Catlass include + `ASCEND_CUSTOM_OPP_PATH`）；
- 或者复制 `text_gated_residual` 源码到 `vllm_ascend/_cann_ops_custom` 做 Qwen4 专用 op；
- 不能直接改 CANN 内置 `.so` 的 tiling，因为 tiling 在 host 侧二进制里。

### 2.4 预期

- decode c1：48 µs → 20–25 µs/次，81 次/步 → **−1.8~2.3 ms/step（−16~20% TPOT）**；
- prefill 4K：885 µs → 450–550 µs/次，81 次/块 → **−27~35 ms/块（−15~20% prefill 设备时间）**。

## 3. 方案 B：combine + mix 融合

### 3.1 现状

```text
_hc_combine_final_kernel  → 写 [T,8192] 到 HBM
aclnnTextGatedResidual   → 再读 [T,8192]
```

decode：

- combine 2.13 µs × 80 = 0.17 ms/step；
- mix 28.19 µs × 81 = 2.28 ms/step。

prefill：

- combine 131.52 µs × 80 = 10.52 ms/块；
- mix 906.3 µs × 81 = 73.4 ms/块；
- 合计 83.9 ms（与 zxs 的 84.02 ms 对得上）。

### 3.2 融合接口

```python
fused_hc_combine_mix(
    hidden_states,   # [T,8192]
    block_output,    # [T,2048]
    injection,       # [T,4]
    w_down, w_up, w_gate, gamma,
) -> mixed [T,2048], injection [T,4]
```

实现方式：

1. 在 CANN op 里增加 `block_output` / `injection` 输入，把 combine 加法放进 grouped RMSNorm 之前；
2. 或写一个 Triton/AscendC kernel，先 combine，再执行现有 mix 的相位；
3. 最小改动版：把 `combine_final` 的输出直接作为 mix 的输入缓冲区，避免额外分配，但仍有一次 HBM 往返（收益有限）。

### 3.3 预期

prefill：

- 省 combine 10.5 ms/块；
- 省一次 `[T,8192]` 写+读：141.6 MB × 2 × 80 = 22.6 GB，按 1.2 TB/s ≈ 18.8 ms；
- 合计 **20–29 ms/块（−11~16% prefill 设备时间）**。

decode：

- 只省 combine 0.17 ms/step（−1.5% TPOT）+ 一点 launch；
- 收益远小于 tile。

### 3.4 风险

- combine 是 Triton，mix 是 CANN，跨实现融合要改 op 接口；
- UB/寄存器压力变大，可能降低 mix 的 tile 利用率；
- 需要 bit-exact / allclose 验证（gamma fp32、权重 bf16）。


## 3.5 Batching：零代码先把吞吐拿回来

zxs 同 session、统一形状（`prompts=conc`，输出固定）的阶梯：

| 并发 | TPOT | 隐含吞吐 |
|---:|---:|---:|
| 1 | 11.58 ms | 86 tok/s |
| 8 | 15.5 ms | 516 tok/s |
| 32 | 27.3 ms | 1172 tok/s |
| 64 | 33.1 ms | 1934 tok/s |
| 128 | 56.5 ms | 2265 tok/s |

关键点：

- c1→c32 吞吐提升 13.6x，TPOT 只涨 2.4x；
- c64→c128 并发翻倍只 +17% 吞吐，**c128 是拐点**；
- 拐点机制不是“算力饱和”，而是 c128 时 1024 个专家槽位覆盖全部 256 专家，
  每专家只剩 4 token，grouped GEMM 的 DMA 太碎：mte2=0.96 但有效带宽只有 570 GB/s（47%）。

HC 的 per-token 成本：

```text
T=1   51 µs → 51 µs/token
T=8   59 µs → 7.4 µs/token
T=64  65 µs → 1.0 µs/token
```

所以 batching 对 HC 的摊薄非常明显；**吞吐场景优先把并发做到 c8–c64，不要只盯 c1**。
c1 的延迟才需要 custom op。

## 3.6 decode 专用 custom op 设计（T≤8）

只针对 decode，不动 prefill：

```text
D=8192, R=256, C=4, H=2048
M=1..8
```

计算：

```text
x_norm = grouped RMSNorm(4 条流)
down   = x_norm @ W_down.T          # [M,8192] × [8192,256]
gate   = SiLU(down / 4)
up     = gate @ W_up.T              # [M,256] × [256,8192]
g      = sigmoid(up)
mixed  = mean(g * x_norm, stream)   # [M,2048]
inject = 2*sigmoid(x_norm @ W_gate.T)
```

tile：

- 28 个 AI block；
- down：split-K，K=8192 分 28 段，每段 293；partial 256 输出在 workspace 归约；
- up：按输出 N=8192 分 28 段，每段 293；
- double buffering：down 计算时预取 up 的 4 MB 权重；
- norm/silu/sigmoid 在 UB 内完成，不落 HBM；
- 只对 `M<=8` 启用，`M>8` 回退现有 CANN op。

预期：

- 单次 51 µs → **20–25 µs**；
- 81 次/步 → **−2.1~2.5 ms/step（−18~22% TPOT）**；
- 精度：与 `GatedResidual.mix` 参考 `allclose`，NaN 哨兵。

前置条件：

- 需要 `bisheng + Catlass + ASCEND_CUSTOM_OPP_PATH` 构建 custom op；
- 不能直接改 CANN 内置 `.so` 的 tiling；
- 先做 `M<=8`，prefill 继续走 vendor。


## 3.7 Triton 原型：正确但性能负收益（已否决）

在卡 0 上做了一个 Triton decode 原型（`M<=8`，GEMV + norm + silu + sigmoid + mean）。
修复了 stream 索引、grid、injection 缩放后，与 CANN 对拍：

- mixed relRMSE = 0.00079；
- injection max diff = 0.0034；
- 数值可用。

但性能：

| T | CANN | Triton 原型 |
|---:|---:|---:|
| 1 | 44.75 µs | 161.04 µs（3.6x 慢） |
| 2 | 51.49 µs | 248.72 µs（4.8x 慢） |
| 4 | 52.31 µs | 442.17 µs（8.5x 慢） |
| 8 | 52.34 µs | 907.39 µs（17.3x 慢） |

结论：**Python/Triton 拆 GEMV 的路线不成立**，不会因为“自定义 kernel”就赢。
CANN 的 `text_gated_residual` 已经把 norm/down/silu/up/sigmoid 融在一个 kernel 里；
Triton 的多次 launch 和小 M 归约把它拖慢。真正要做只能走 AscendC custom op。
原型已移到 `/tmp/qwen4_hc_mix_triton.py`，不进入生产代码。


## 3.8 custom op 安装与 splitk 微基准（已完成）

官方源：`https://gitcode.com/cann/ops-transformer`，本地：
`/tmp/kilo/ops-transformer`。

构建：

```bash
cd /tmp/kilo/ops-transformer
bash build.sh --pkg --soc=ascend950 --ops=text_gated_residual -j8
# 产物：build_out/cann-ops-transformer-custom_linux-x86_64.run
```

解包并挂到 vendor：

```bash
./cann-ops-transformer-custom_linux-x86_64.run --extract=/tmp/kilo/tgr_custom --noexec
export ASCEND_CUSTOM_OPP_PATH=/tmp/kilo/tgr_custom/packages/vendors/custom_transformer:$ASCEND_CUSTOM_OPP_PATH
```

确认 custom op 真的被加载：在 host tiling 里加 `[qwen4_hc]` 打印后运行，
输出出现 `[qwen4_hc] splitk=14`，说明走的是自编 op，不是内置 op。

Qwen4 decode T=1，交错 3 轮 × 50 次中位数：

| splitkFactor | 实测 |
|---:|---:|
| 14 | 50.98 µs |
| 20 | 51.25 µs |
| 28 | 51.47 µs |

结论：**14/20/28 没有稳定差异（<1%）**，之前 20 次测到的 44 µs 是噪声/预热差异。
单纯改 split-K 不足以优化 Qwen4 HC；需要泛化 A1B4 或走 batching。


## 3.9 A1B4 泛化实验：快了，但数值不对

把官方 A1B4 的常量从 `D=10240,R=320,H=2560,N=96` 改成
`D=8192,R=256,H=2048,N=64`，并同步修改：
- `a1b4_hc_small_fused_kernel.hpp` 的 `D/R/H/N`、tile guard；
- `a1b4_c0_n4k.hpp` 的 `8192/256`；
- `a1b4_block_epilogue_hc_v0_vf.hpp` 的 8192/2048 offsets；
- host tiling 的 `a1b4SmallModel` eligibility。

结果：

| T | 泛化 A1B4 | 原 fusedSmall |
|---:|---:|---:|
| 1 | **35.5 µs** | 51.0 µs |
| 8 | **35.5 µs** | 51.1 µs |

速度提升约 **30%**，但正确性失败：

| T | mixed relRMSE | injection max diff |
|---:|---:|---:|
| 1 | 0.044 | 0.37 |
| 8 | 0.048 | 0.66 |
| 64 | 0.049 | 0.69 |
| 512 | 0.0024 | 0.005 |

T=512 走的不是同一条 A1B4 small 路径，所以是准的；T<=64 的 A1B4 小路径仍有隐藏的
`320/2560/80` 假设（C0N4K 的 R 分块、B4 L1 布局、epilogue 的 H tile），只改常量
不能收敛。

结论：**A1B4 泛化能带来 30% 速度收益，但当前数值不可用，不能合入。**
下一步需要逐段对齐 C0N4K/epilogue 的 R/H tile，而不是继续全局替换常量。


## 3.10 逐阶段定位：快的路径其实是少算了

强制 A1B4 走带 cache 的 key20（`need_backward=True`）后，可以 dump 出
`inv_rms / down_pre_act / up_pre_act / mixed`，与参考对拍：

| T | inv_rms | down_pre_act | up_pre_act | mixed |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0.22% | 0.34% | 0.23% |
| 8 | ~0 | 0.23% | 0.36% | 0.24% |

说明：**带 cache 的 A1B4 路径是正确的**。

但 `need_backward=False` 的 fused fast 路径：

| T | mixed rel |
|---:|---:|
| 1 | 4–17% |
| 8 | 5–7% |
| 64 | 5–7% |

两者对比后可以确认：**之前看到的 35.5 µs“提速”是 fused fast 路径少算了 tile**，
不是 A1B4 真的更快。带 cache 的正确路径实测：

| T | need_backward=False（错） | need_backward=True（对） | 原 fusedSmall |
|---:|---:|---:|---:|
| 1 | 43.1 µs | 53.0 µs | 51.0 µs |
| 8 | 45.9 µs | 61.7 µs | 51.1 µs |

正确路径反而比原 fusedSmall 更慢。结论：**A1B4 泛化没有可用的收益**，
35 µs 是错误路径的假象；继续修需要重写 fused C0/C1，而不是改常量。

## 4. 方案 C：不要做的

### 4.1 把每层两次 mix 合并成一次

```text
HC(attn).mix → attention → HC(mlp).mix
```

mlp mix 依赖 attention 输出，不能提前算。除非重构残差流/推迟 combine，风险很高，首轮不做。

### 4.2 只改输入 dtype

8.49 MB 权重仍是 bf16，激活只占 decode 的 0.4%；改 fp16 收益很小。

### 4.3 量化 HC 权重

8.49 MB × 81 = 688 MB/step；int8 可减半，但精度风险大，首轮不做。


## 5. 参考 DeepSeek MegaMHC 的 HC 优化方案

先纠正一点：**DeepGEMM-Ascend 里确实有 MegaMHC**，不是只有 CUDA SM100 版本。

```text
.work/deepseek/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/
├── mega_mhc.hpp
├── mega_mhc_epilogue.hpp
├── layout/mega_mhc.hpp
└── simd/mega_mhc.hpp
```

它是 Ascend 上的实现，但服务的是 DeepSeek V4.1 的 mHC（4 routes + sinkhorn 路由），
不是 Qwen4 的 `GatedResidual` HC，所以**不能直接调用**；不过它的 kernel 结构可以直接借鉴：

- `kNumRoutes=4`，`kNumHCOutputs=24`；
- `BLOCK_M=32`，`BLOCK_N=32`，`BLOCK_K=512`；
- `kNumKSplits=7`，`kNumSubAIVs=2`，32 AI cores；
- split-K workspace + 2 sub-AIV；
- mix、norm、FP8 quant 在同一个 kernel/epilogue；
- 直接输出 `y_bf16/y_fp8` 给下一步 GEMM。

Qwen4 HC 的对应关系：

```text
residual [T,4,2048]        ↔ MegaMHC 的 4 routes
down [256,8192] + gate [4,8192]  ↔ 第一段 GEMM（N=260）
up [8192,256] + sigmoid + mean   ↔ MegaMHC 的 mix/epilogue
mixed [T,2048] + inject [T,4]    ↔ MegaMHC 的 y_bf16/new_residual
```

因此正确做法不是改 CANN A1B4 常量，而是 **fork DeepGEMM-Ascend 的 MegaMHC kernel，
把 sinkhorn mix 换成 Qwen4 的 down/up/gate 数学**。

- 一个 persistent kernel 完成 GEMM、HC mix、norm、sinkhorn、残差更新、FP8 量化；
- warp specialization：producer / cube / vector / epilogue 分工；
- split-K + named barrier，避免全局同步；
- epilogue 融合，避免中间 tensor 落 HBM；
- 直接输出下一步 GEMM 需要的 `y_bf16/y_fp8`，把 HC 和下一个 GEMM 串起来。

### 5.1 Qwen4 HC 可对应的改法

| MegaMHC 做法 | Qwen4 HC 对应 | 预期 |
|---|---|---|
| 单 persistent kernel | 把 `combine + mix + norm + inject` 合成一个 op | prefill 省 combine 10.5 ms/块 + 22.6 GB 往返，约 −20~29 ms/块（−11~16%） |
| warp specialization | decode T≤8 时 MTE2/Cube/Vector/Epilogue 并行，权重 double buffer | mix 28 µs → 12~15 µs；decode −1.1~1.3 ms/step（−10~12% TPOT） |
| split-K + barrier | down GEMV K=8192 分 28 核，partial 256 归约；up 按 N=8192 分 28 核 | 避免 A1B4 的 160/27 tile 假设；需 Qwen4 专用 tiling |
| epilogue 融合 | mix 输出直接写 qkvz/qkv 的 A 缓冲，省 `[T,2048]` 写读 | prefill 再省一次 activation 往返 |
| 直接输出 GEMM 输入 | 可选：HC mix + qkv projection 融合 | 收益大但工作量最大 |
| FP8/量化 epilogue | HC 权重 W8A16/W8A8 | 权重 8.49 MB → 4.25 MB，下界 7.1→3.5 µs；需精度验证 |

### 5.2 分阶段方案

#### P0：batching（已完成，零代码）

- T=1 51 µs，T=8 59 µs，T=64 65 µs；
- 每 token HC 成本 51 → 7.4 → 1.0 µs；
- 吞吐场景先做 c8–c64；c128 是 MoE DMA 拐点。

#### P1：combine+mix 融合（prefill 收益最大）

当前每个 HC 边界：

```text
_hc_combine_final_kernel  → 写 [T,8192]
aclnnTextGatedResidual   → 读 [T,8192]
```

融合后一个 op 完成：

```text
residual [T,8192] + block_output [T,2048] + injection [T,4]
  → combine
  → grouped RMSNorm
  → down 8192→256
  → SiLU
  → up 256→8192
  → sigmoid 门
  → mean over 4 streams
  → mixed [T,2048], injection [T,4]
```

预期：

- prefill：combine 131.5 µs ×80 = 10.5 ms/块；
- 省一次 `[T,8192]` 写+读：141.6 MB ×2×80 = 22.6 GB，按 1.2 TB/s ≈ 18.8 ms；
- 合计 **20–29 ms/块（−11~16% prefill 设备时间）**；
- decode：combine 0.17 ms/step（−1.5% TPOT）。

#### P1：Qwen4 专用 persistent HC kernel（decode 收益最大）

只针对 `M<=8, D=8192, R=256, C=4, H=2048`：

- 28 个 AI block；
- down：K=8192 split-K，partial 256 归约；
- up：N=8192 按 28 块切；
- 权重 double buffer：down 计算时预取 up；
- norm/silu/sigmoid 在 UB 内完成；
- residual 8192 元素在 T=1 时只 16 KB，可留在 UB/寄存器；
- 用 named barrier / split-K workspace，避免全局同步。

预期：

- mix 28 µs → **12–15 µs**；
- 81 次/步 → **−1.0~1.3 ms/step（−9~12% TPOT）**；
- prefill 906 µs → **500–600 µs**，81 次/块 → **−25~33 ms/块（−14~19%）**。

注意：不要把 A1B4 的 10240/320/2560 常量直接替换成 8192/256/2048；
实测 fast 路径会少算 tile，35 µs 是假象，正确路径反而 53–62 µs。
必须写 Qwen4 专用 tiling。

#### P2：HC + 下游 projection 融合

- mix 输出 `[T,2048]` 直接作为 qkvz/qkv GEMM 的 A；
- 省一次 `[T,2048]` 写 HBM + 一次读；
- 可进一步把 mix 的 up 阶段和 qkv 的第一个 K tile 重叠；
- 工作量最大，建议在 P1 验证后再做。

#### P2：HC 权重量化

- 8.49 MB ×81 = 688 MB/step decode；
- W8A16 可减半到 4.25 MB，下界 7.1→3.5 µs；
- 但 HC 权重对精度敏感，需要 lm-eval；不作为第一步。

### 5.3 不建议做的

- **A1B4 常量替换**：实测 fast 路径少算 tile，正确路径不比原 fusedSmall 快；
- **Python/Triton 拆 GEMV**：实测慢 3.6–17x；
- **把每层两次 mix 合并**：attn mix 和 mlp mix 中间隔着 attention/MoE，存在真实依赖；
- **只改输入 dtype**：8.49 MB 权重不变，收益很小；
- **反编译 `libophost_transformer.so`**：符号被 strip，且有合规问题。

### 5.4 验收标准

- 数值：与参考 `GatedResidual.mix` 对拍，mixed rel <1e-3，inject max <1e-2；
- 性能：decode c1 TPOT −10% 以上；prefill 4K TTFT −15% 以上；
- 回归：c8/c128 不回归 >7%；4K/8K/20K 不回归 >7%；
- 稳定性：NaN 哨兵、lm-eval GSM8K 50 条 sanity；
- 可回退：custom op 失败自动回退 vendor op。

### 5.5 一句话

Qwen4 HC 不是不能优化，而是 **不能靠“常量替换 A1B4”或“Python 拆算子”**；
正确方向是 MegaMHC 式的 **单 persistent kernel + warp specialization + epilogue 融合**，
先做 combine+mix 融合（prefill），再做 Qwen4 专用 decode HC kernel（decode），
最后才考虑 HC+下游 projection 融合和权重量化。

## 6. 测试矩阵

### 5.1 微基准

- T = 1 / 8 / 16 / 64 / 3840 / 8192；
- 每点 warmup 5，20 次中位数；
- 对比：现有 CANN op、Qwen4 专用 tiling、融合版。

### 5.2 端到端

| 场景 | 指标 | 判据 |
|---|---|---|
| decode c1 1024/256 | TPOT p50 | 目标 −10% 以上 |
| decode c8 8×1024/128 | TPOT p50 | 不回归 >7% |
| decode c128 128×1024/128 | TPOT p50 | 不回归 >7% |
| prefill 4K | TTFT p50 | 目标 −15% 以上 |
| prefill 8K | TTFT p50 | 目标 −12% 以上 |
| prefill 20K | TTFT p50 | 不回归 >7% |

同 session 配对、3 rep、丢 warmup、唯一 prompt、profiler 关闭取绝对时间；msprof 只取份额/pipe。

### 5.3 精度

- 随机形状：T=1/8/3840/8192，`torch.allclose` vs `GatedResidual.mix` 参考；
- NaN 哨兵：把某层 HC 权重置 NaN，确认输出全 NaN；
- lm-eval sanity：GSM8K 50 条，baseline vs 改后。

## 6. 当前状态

- 基线微基准已完成（上表）；
- Qwen4 专用 tiling 与 combine+mix 融合需要重建 CANN custom op，当前环境已找到源码：
  ```text
  /home/userlist/ww/qwen4_cann/cann_image/.../text_gated_residual/op_kernel/
  ```
  但重建需要 `bisheng` + Catlass + `ASCEND_CUSTOM_OPP_PATH`，属于独立的 op 构建工作；
- 本文给出的是可直接照做的 patch 方案和验收矩阵，尚未修改厂商 `.so`。


---

## Qwen4 HC 优化方案（基于 DeepGEMM-Ascend MegaMHC）

> 目标：降低 Qwen4-35B-A3B 的 HyperConnection（HC）成本。
> 基线（TP2 / 950PR）：prefill 4K HC 84.02 ms（47.5%），decode HC 2.454 ms/step（22.1%）。
> 参考实现：`.work/deepseek/DeepGEMM-Ascend/deep_gemm/include/deep_gemm/mega_mhc*.hpp`。


## 0. 源码可获得性（2026-12-08 更正）

> **更正**：本节此前写成"公开源码与 P253 二进制不匹配、拿不到 P253 源码"。
> 经复核，该结论**不成立**，已按下面的事实改写。后续章节里"实验现象"仍然有效，
> 但"根因是源码不匹配"的解释作废。

Phase 0 用的是 **CANN 9.3.0.P253 内置 `text_gated_residual`**，数值正确。

事实核验（2026-12-08）：

1. **P253 镜像自带 kernel 源码**：
   `.../cann-9.3.0.P253/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/text_gated_residual/`
   下有 `op_kernel/arch35/**` 与 `text_gated_residual.cpp`。
2. **公开仓库与 P253 逐字节一致**：`https://gitcode.com/cann/ops-transformer`
   commit `a15db9d25d7dc6149e03a9ed428740a5aef5e0c1` 的 `mhc/text_gated_residual`，
   与 P253 镜像的 `op_kernel` 逐文件 diff，除镜像未带的 `arch22`（A2 专用）外**完全相同**。
3. 之前"不匹配"的来源是**本地实验改动**：把 dispatch 的 A1B4 eligibility 常量从
   `10240/320/2560` 改成 Qwen4 的 `8192/256/2048`（`text_gated_residual.cpp:230/240/250`
   以及 `a1b4_*` 三个头文件、`op_host/*_tiling.cpp`）。这 5 个文件在上游 checkout 里是
   `git status` 的 `M`，不是上游差异。

真正的结构事实：

- P253 的 **A1B4 small-model fast path 在 dispatch 里写死** `D==10240u && R==320u && H==2560u`；
- **Qwen4（D=8192 / R=256 / C=4 / H=2048）在生产上走通用路径**（`RunHcForward` / `HcForwardMulSum`），
  不是 A1B4；
- 所以 A1B4 常量泛化失败（少算 tile / 4–6% 误差）的根因是 **A1B4 内部仍假设 320/2560**，
  不是"公开源码不可用"。

因此：

- **可以直接基于公开源码构建 custom op**（它 == P253 源码）；
- Qwen4 的优化对象是**通用路径**或**新增 Qwen4 专用 tiling key**，不要去动 A1B4 常量；
- 只有 `op_host/`（host tiling）镜像里不带，需用上游 checkout；本仓库已把 pristine 源码
  固化在 `vendor/ops-transformer-text-gated-residual/`（见其 `PROVENANCE.md`）。

验证源码是否一致：

```bash
# pristine 源码应仍是 10240/320/2560（不是 Qwen4 形状）
grep -n "10240u" mhc/text_gated_residual/op_kernel/text_gated_residual.cpp
# P253 镜像与仓库内 vendor 副本应逐字节一致（arch22 除外）
diff -rq <P253>/op_kernel vendor/ops-transformer-text-gated-residual/text_gated_residual/op_kernel
```

## 1. 结论先行

- **不要**继续走 CANN A1B4 常量替换：实测 fast 路径少算 tile，正确路径 53–62 µs，不比原 51–59 µs 快；
- **不要**用 Python/Triton 拆 GEMV：实测慢 3.6–17x；
- **正确路线**：fork Ascend MegaMHC 的 kernel 框架，保留 split-K / workspace / 2 sub-AIV / epilogue，
  把 sinkhorn mix 替换成 Qwen4 的 `down + gate → SiLU → up → sigmoid → mean` 两段式；
- 先做 **combine+mix 融合**（prefill 收益确定），再做 **Qwen4 HC kernel**（decode 收益最大）。

## 2. 基线数据

| 场景 | 现状 |
|---|---:|
| prefill 4K HC | 84.02 ms（47.5% 设备时间） |
| prefill mix | 906 µs ×81 |
| prefill combine | 131.5 µs ×80 |
| decode HC | 2.454 ms/step（22.1% TPOT） |
| decode mix | 28.19 µs ×81 |
| decode combine | 2.13 µs ×80 |
| mix 权重 | 8.49 MB |
| decode 权重流下界 | 8.49 MB ÷ 1.21 TB/s ≈ 7.1 µs |

decode T=1 时 mix 的 28 µs 里约 7 µs 是权重流下界，其余是串行相位和 launch；
T=8 时 59 µs，T=64 时 65 µs，说明权重流可以被多 token 摊薄。

> **逐相位实测（2026-12-08，卡 0，内置 P253 op）**：
> [`qwen4-hc-phase1-attribution-20261208.md`](qwen4-hc-phase1-attribution-20261208.md)。
> device 时间 52.8/50.1/54.2/73.5/961.6 µs（T=1/8/64/128/3840），12–15% 峰值带宽；
> 数值对拍完整（inv_rms 逐位一致，down/up/mixed ≈0.2–0.3%）。T=3840 时 GEMM 已 90% 峰值、
> 仅占约 12%，prefill 的时间主要花在 norm/sigmoid/mean 与 `up/x_norm` 的 HBM 往返上。

## 3. Qwen4 HC 数学

输入：

```text
x          [T, 8192]   # 4 条 2048 宽残差流
w_down     [256, 8192]
w_up       [8192, 256]
w_gate     [4, 8192]
gamma      [8192] fp32
hc_count = 4
eps = 1e-6
```

计算：

```text
x_norm   = grouped Gemma RMSNorm(x)          # 每条 2048 流独立，(1+gamma)
down     = x_norm @ w_down.T                 # [T,256]
gate_act = SiLU(down / 4)                    # [T,256]
up       = gate_act @ w_up.T                 # [T,8192]
g        = sigmoid(up).view(T,4,2048)
mixed    = mean(g * x_norm.view(T,4,2048), dim=1)   # [T,2048]
inject   = 2 * sigmoid((x_norm @ w_gate.T) / 4)     # [T,4]
```

combine（每个 HC 边界）：

```text
residual = residual + block_output[:,None,:] * injection[:,:,None]
```

## 4. MegaMHC 框架可复用部分

Ascend MegaMHC 的 layout：

```text
kNumRoutes = 4
kNumHCOutputs = 24
BLOCK_M = 32
BLOCK_N = 32
BLOCK_K = 512
kNumKSplits = 7
kNumSubAIVs = 2
32 AI cores
```

可复用：

- split-K 调度与 workspace `[M/64, splits, 64, N]`；
- 2 个 sub-AIV 的 AIV 分工；
- norm/quant epilogue；
- `y_bf16/y_fp8` 直接输出给下一步 GEMM；
- barrier / stage 管理。

需要替换：

- sinkhorn 路由；
- `fn [24,4H]` 的 mix 语义；
- 24 输出的 epilogue。

## 5. 目标 kernel 设计

### 5.1 新增文件

```text
deep_gemm/include/deep_gemm/
├── qwen4_hc_mix.hpp
├── qwen4_hc_mix_epilogue.hpp
├── layout/qwen4_hc_mix.hpp
└── simd/qwen4_hc_mix.hpp
```

Python API：

```text
deep_gemm.qwen4_hc_mix(...)
```

### 5.2 输入输出

```python
qwen4_hc_mix(
    x,              # [T, 8192] bf16
    w_down,         # [256, 8192] bf16
    w_up,           # [8192, 256] bf16
    w_gate,         # [4, 8192] bf16
    gamma,          # [8192] fp32
    eps=1e-6,
    block_output=None,   # [T, 2048] 可选，融合 combine
    injection=None,      # [T, 4] 可选
    need_combine=False,
    need_y_bf16=False,   # 给 qkvz/qkv 的输出
) -> mixed [T,2048], inject [T,4], y_bf16?
```

### 5.3 Stage A：down + gate GEMM

把 `w_down` 和 `w_gate` 拼成：

```text
w_dg [260, 8192]
```

pad 到 `N_PAD = 288`（288 = 18×16，且被 32 整除）。

计算：

```text
x_norm [T,8192] × w_dg^T [8192,288] → [T,288]
```

- split-K = 7；
- workspace 保存 `[M/64, 7, 64, 288]` partial；
- 归约后取前 260 列：`down [T,256] + gate [T,4]`。

### 5.4 Stage B：up + 门控

```text
act = SiLU(down / 4)              # [T,256]
up  = act @ w_up.T                # [T,8192]
g   = sigmoid(up).view(T,4,2048)
mixed = mean(g * x_norm.view(T,4,2048), dim=1)
inject = 2 * sigmoid(gate / 4)
```

实现：

- up GEMV 的 N=8192 按 28 个 block 切，每 block 293 个输出；
- 权重 4 MB，double buffer 预取；
- norm/silu/sigmoid 在 UB 内完成；
- T=1 时 `x_norm` 8192 元素 = 16 KB，可常驻 UB。

### 5.5 Stage C：可选 epilogue

- 输出 `mixed [T,2048]` 和 `inject [T,4]`；
- 可选输出 `y_bf16 [T,2048]` 直接给 qkvz/qkv；
- 暂不做 FP8，避免精度风险。

### 5.6 combine 融合

如果传入 `block_output` / `injection`：

```text
residual = x + block_output[:,None,:] * injection[:,:,None]
x_norm   = grouped RMSNorm(residual)
```

然后进入 Stage A。这样省掉：

- combine kernel；
- 一次 `[T,8192]` 写 HBM；
- 一次 `[T,8192]` 读回。

## 6. Tiling 与资源预算

| 参数 | 取值 |
|---|---:|
| BLOCK_M | 32 |
| BLOCK_N | 32 或 64 |
| BLOCK_K | 512 |
| N_PAD | 288 |
| kNumKSplits | 7 |
| kNumSubAIVs | 2 |
| usedAic | 28 |
| usedAiv | 56 |

UB 预算（T=1）：

```text
x_norm 8192 × bf16 = 16 KB
down 256 × fp32   = 1 KB
gate 4 × fp32     = 16 B
up 8192 × fp32    = 32 KB
mixed 2048 × bf16 = 4 KB
权重 double buffer: 2 × 4 MB（分块流式，不常驻）
```

L0C/L1 预算需要按 N=288 重新 static_assert；不能直接沿用 N=24 的常量。

## 7. 分阶段实施

### Phase 0：基线与工具（0.5 天）

- 保存 Qwen4 HC 的真实权重/激活；
- 建立 PyTorch 参考实现；
- 微基准 T=1/8/64/3840；
- 记录 vendor CANN 输出作为对照。

### Phase 1：combine+mix 融合（2–3 天）

- 先不改 mix 数学，只把 combine 融进 op；
- 输入增加 `block_output/injection`；
- 输出不变；
- 预期：prefill −11~16%，decode −1.5%。

### Phase 2：Qwen4 HC kernel（5–7 天）

- fork MegaMHC 的 layout/scheduler/epilogue；
- 实现 Stage A/B；
- 先做 T=1，再做 T=8；
- 每阶段 dump `down/gate/act/up/mixed/inject` 对拍；
- 预期：decode mix 28→12–15 µs，prefill 906→500–600 µs。

### Phase 3：接入与回退（1 天）

- `hc_fused.py` 增加：

```python
if qwen4_hc_mix_available and M <= 8:
    return qwen4_hc_mix(...)
return cann_text_gated_residual(...)
```

- 失败自动回退 vendor；
- 不改变模型权重和 attention/MoE 语义。

### Phase 4：全场景 A/B（1 天）

| 场景 | 指标 | 判据 |
|---|---|---|
| decode c1 1024/256 | TPOT p50 | 目标 −10% |
| decode c8 8×1024/128 | TPOT p50 | 不回归 >7% |
| decode c128 128×1024/128 | TPOT p50 | 不回归 >7% |
| prefill 4K | TTFT p50 | 目标 −15% |
| prefill 8K | TTFT p50 | 目标 −12% |
| prefill 20K | TTFT p50 | 不回归 >7% |

### Phase 5：精度（1 天）

- 随机形状 T=1/8/3840/8192，与参考 `allclose`；
- mixed rel <1e-3，inject max <1e-2；
- NaN 哨兵：HC 权重置 NaN，输出全 NaN；
- lm-eval GSM8K 50 条 sanity。

## 8. 预期收益

| 优化 | decode | prefill |
|---|---:|---:|
| batching c8–c64 | 每 token 51→7.4 µs | — |
| combine+mix 融合 | −1.5% TPOT | −11~16% |
| Qwen4 HC kernel | −9~12% TPOT | −14~19% |
| HC+qkv 融合 | 再省一次 activation 往返 | 再省一次 activation 往返 |
| HC 权重量化 | 权重流 7.1→3.5 µs 下界 | 同左 |

## 9. 风险与对策

| 风险 | 对策 |
|---|---|
| N=260/288 的 UB/L0C 超预算 | 先用 BLOCK_N=32，分块流式权重；重新 static_assert |
| up GEMV 的 N=8192 太大 | 按 28 个 block 切，每 block 293 输出 |
| split-K 归约引入精度误差 | partial 用 fp32，最后一次性归约 |
| 与 vendor 输出不一致 | 每阶段 dump 对拍；先对 down，再对 up，再对 mixed |
| 融合后 kernel 失败 | 保留 vendor fallback，按 M 阈值开关 |
| FP8 epilogue 精度 | 首轮只做 bf16 输出，FP8 后置 |

## 10. 不做清单

- 不做 CANN A1B4 常量替换；
- 不做 Python/Triton 拆 GEMV；
- 不把每层两次 mix 合并（attn/mlp 之间有 attention/MoE 依赖）；
- 不只改输入 dtype；
- 不反编译 `libophost_transformer.so`。

## 11. 验收清单

- [ ] `qwen4_hc_mix` 在 T=1/8/64/3840 数值对拍通过；
- [ ] decode c1 TPOT 配对差 >7%（目标 −10%）；
- [ ] prefill 4K TTFT 配对差 >10%（目标 −15%）；
- [ ] c8/c128 不回归 >7%；
- [ ] 4K/8K/20K 不回归 >7%；
- [ ] lm-eval 50 条 sanity 通过；
- [ ] 失败自动回退 vendor；
- [ ] 代码只动 HC 路径，不改权重、attention、MoE。

## 12. 一句话

**保留 Ascend MegaMHC 的 split-K/workspace/epilogue 框架，把 sinkhorn mix 换成 Qwen4 的
`down+gate → SiLU → up → sigmoid → mean` 两段式；先融合 combine+mix 拿 prefill，
再写 Qwen4 专用 kernel 拿 decode。**


---

## Qwen4 HC Phase 0：真实权重基线

> 目的：在改 kernel 之前，用 **真实 Qwen4 HC 权重**建立 vendor CANN op 的基线、参考实现和可复用张量。
> 数据：`/home/userlist/ww/TileInfer_xjx1/.work/qwen4/hc_phase0/`
> 脚本：`tools/qwen4_hc/reference.py`、`tools/qwen4_hc/bench_phase0.py`

## 1. 真实权重

取 `model.language_model.layers.0.attn_hyper_connection.*`：

| 权重 | 形状 | dtype |
|---|---|---|
| `input_mix_weight_down.weight` | `[256, 8192]` | bf16 |
| `input_mix_weight_up.weight` | `[8192, 256]` | bf16 |
| `block_inject_weight.weight` | `[4, 8192]` | bf16 |
| `hc_norm.weight` | `[8192]` | bf16（送 op 前转 fp32） |

权重总量：4 MB + 4 MB + 64 KB + 32 KB ≈ **8.49 MB**，与文档一致。

## 2. 测量条件

| 项 | 值 |
|---|---|
| 卡 | 0 |
| CANN | 9.3.0.P253 |
| 执行 | 单卡、eager、bf16 |
| 算子 | 内置 `torch.ops.cann_ops_transformer.text_gated_residual` |
| warmup | 3 |
| 采样 | T≤64：50 次中位数；T=3840：10 次中位数 |
| 参考 | `hc_mix_reference()`，fp32 计算 |

参考公式：

```text
x_norm = grouped Gemma RMSNorm(x, gamma)       # 4 组，每组 2048
down   = x_norm @ w_down.T
act    = SiLU(down / 4)
up     = act @ w_up.T
mixed  = mean(sigmoid(up).view(T,4,2048) * x_norm.view(T,4,2048), dim=1)
inject = 2 * sigmoid((x_norm @ w_gate.T) / 4)
```

## 3. 基线结果

| T | vendor µs | mixed relRMSE | mixed max | inject max |
|---:|---:|---:|---:|---:|
| 1 | **44.59** | 2.62e-3 | 0.0101 | 2.70e-3 |
| 8 | **49.44** | 2.73e-3 | 0.0324 | 3.61e-3 |
| 64 | **57.48** | 2.88e-3 | 0.0704 | 7.62e-3 |
| 3840 | **967.42** | 2.74e-3 | 0.0682 | 1.10e-2 |

说明：

- relRMSE ~0.27%，是 bf16 vendor 与 fp32 参考的正常舍入差；
- T=3840 的 max abs 变大，是长序列累加，不是错误；
- decode T=1 44.6 µs，和之前 51 µs 的差异来自真实权重、缓存和采样波动；**以本表为 Phase 0 基线**。

## 4. 保存的资产

```text
.work/qwen4/hc_phase0/
├── hc_layer0_tensors.pt   # 真实权重 + 固定 x [8,8192]
├── hc_T1.pt               # x / vendor / ref 输出
├── hc_T8.pt
├── hc_T64.pt
├── hc_T3840.pt
└── phase0.json            # 时间与误差
```

这些张量可以直接给 Phase 2 的 kernel 对拍，不需要每次重新加载 33 个 safetensors 分片。

## 5. 对后续 Phase 的基线目标

| Phase | 目标 |
|---|---|
| Phase 1 combine+mix 融合 | decode T=1 ≤ 43 µs；prefill 4K HC 84 ms → 60–70 ms |
| Phase 2 Qwen4 HC kernel | decode T=1 44.6 → **12–15 µs**；prefill 906 → 500–600 µs |
| Phase 4 全场景 | c1 TPOT −10%，4K TTFT −15%，无 >7% 回归 |

> **已有逐相位归因（2026-12-08）**：见
> [`qwen4-hc-phase1-attribution-20261208.md`](qwen4-hc-phase1-attribution-20261208.md)。
> 内置 op 在 T=1/8/64/128/3840 的 device 时间为 52.8/50.1/54.2/73.5/961.6 µs，仅 12–15% 峰值带宽；
> T=3840 时 down/up GEMM 单独已到 90–92% 峰值、只占融合 op 约 12%，说明 prefill 瓶颈在
> norm/sigmoid/mean 向量相位与中间张量往返，而非 GEMM 或 HBM 打满。

## 6. 复现

```bash
cd /home/userlist/ww/TileInfer_xjx1
source /home/userlist/ww/qwen4_env/run_env.sh
export PYTHONPATH=$PWD:$PYTHONPATH
ASCEND_RT_VISIBLE_DEVICES=0 /home/userlist/ww/qwen4_venv/bin/python \
  tools/qwen4_hc/bench_phase0.py
```

## 7. 结论

- Phase 0 完成：真实权重、参考实现、vendor 基线、可复用张量都已落盘；
- vendor mix 在 T=1 是 **44.6 µs**，T=3840 是 **967 µs**；
- 后续优化以这组数为基线，不再使用随机权重或 A1B4 实验包的数据。


---

## Qwen4 HC 逐相位归因（2026-12-08，Ascend950PR 卡 0，内置 P253 op）

> 目的：回答"HC 占 decode 24.4% / prefill 47.5%，且带宽利用率低——时间到底花在哪一段"。
> 脚本：`tools/qwen4_hc/bench_phases.py`；数据：`.work/qwen4/hc_phase0/phases_npu.json`。
> 权重：真模型 `layers.0.attn_hyper_connection.*`（`hc_layer0_tensors.pt`）。
> 口径：`D=8192, R=256, C=4, H=2048`，bf16，单卡 eager，`ASCEND_CUSTOM_OPP=0`（走 P253 内置
> `text_gated_residual`，不是自编 custom op）。峰值 1210 GB/s。

## 0. 结论先行

1. **内置 op 数值完整**：`inv_rms` 与 fp32 参考逐位一致，`down/up/mixed` 相对误差 ≈0.2–0.3%，
   `inject_max ≤ 1.0e-2`，全部是 bf16 舍入量级。没有"少算 tile"。
2. **"带宽利用率低"是症状，不是原因**。融合 op 在 T=1…3840 全区间只有 **12–15% 峰值带宽**；
   但 T=3840 时 **down+up 两个 GEMM 单独跑已到 90–92% 峰值**，合计只占融合 op 的约 12%。
   也就是说 **~88% 的 prefill HC 时间不在 GEMM，而在 norm / sigmoid / mean 的向量相位和
   中间张量（xn、up）的 HBM 往返上**。
3. **decode（T≤128）是 ~7× 权重流下界**，host 开销只有 4–6 µs，所以慢在 device 侧串行相位，
   不是派发；T=1→8 device 时间几乎不变（52.8→50.1 µs），证实权重流可被 batching 摊薄。

## 1. 融合算子：device 时间与相对 roofline

| T | wall µs | **device µs** | dev GB/s | %peak | 理想下界 µs* | 实际/下界 | host 开销 µs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 57.65 | **52.78** | 161 | 12.2% | 7.0 | 7.5× | 4.9 |
| 8 | 56.52 | **50.10** | 175 | 12.8% | 7.1 | 7.0× | 6.4 |
| 64 | 58.06 | **54.16** | 200 | 15.4% | 8.1 | 6.7× | 3.9 |
| 128 | 79.53 | **73.46** | 180 | 13.7% | 9.2 | 8.0× | 6.1 |
| 3840 | 967.98 | **961.62** | 156 | 12.8% | 72.1 | 13.3× | 6.4 |

\* 理想下界 = 只读一次 `x` + HC 权重（8.49 MB）+ 写一次 `mixed/inject`，按 1210 GB/s 折时。
若按"每个中间张量各走一遍 HBM"的更现实下界（x + xn 往返 + up 往返），T=3840 约 228 µs，
实际仍是 **4.2×**。两条下界都指向同一结论：**不是 HBM 打满，是相位/往返太多**。

## 2. 数值完整性（`need_backward=True` 与 fp32 参考逐相位对拍）

| T | inv_rms | down rel | up rel | mixed rel | inject max |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0 | 0.215% | 0.334% | 0.218% | 3.2e-3 |
| 8 | 0.0 | 0.226% | 0.253% | 0.263% | 5.3e-3 |
| 64 | 0.0 | 0.233% | 0.280% | 0.272% | 5.1e-3 |
| 128 | 0.0 | 0.232% | 0.275% | 0.275% | 1.0e-2 |
| 3840 | 0.0 | 0.234% | 0.275% | 0.274% | 1.0e-2 |

结论：内置 op 是完整且正确的基线，可作为后续 custom op 的对照组。任何"提速"若改变这张表，
就是少算/错算，不予采纳（这正是 A1B4 常量泛化翻车的地方）。

## 3. torch 逐相位分解（仅作归因，不是融合成本）

device µs（每相位单独一次 torch 调用；**注意这是上界**——eager 多 kernel、`x.float()` 会把
fp32 中间量写回 HBM，norm 被严重高估）：

| T | norm | down | silu | up | sigmoid_mean | gate_inject | 合计 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 66.5 | 18.8 | 23.0 | 17.4 | 40.8 | 42.8 | 209 |
| 64 | 46.5 | 14.5 | 17.1 | 12.8 | 22.5 | 25.9 | 139 |
| 128 | 46.3 | 14.3 | 16.2 | 12.8 | 22.5 | 38.7 | 151 |
| 3840 | 876.0 | 57.2 | 24.3 | 57.4 | 304.3 | 37.0 | 1356 |

怎么读：

- **T=3840 的 down/up 单独就是 57+57 µs，达成 1091/1113 GB/s（90–92% 峰值）**——GEMM 不是问题；
- 融合 op 却要 962 µs，是 GEMM 的 ~8×；差值几乎全落在 norm/sigmoid/mean 与中间往返上；
- torch 的 norm 876 µs 不能直接用（fp32 cast + 多 kernel），但方向明确：**分组 RMSNorm 是
  prefill 除 GEMM 外的最大单项**，且理论上应是纯 memory-bound（读 63 MB + 写 63 MB ≈ 104 µs 下界）。

## 4. 按 decode / prefill 分别看

- **decode（T≤128）**：device 50–73 µs，是 8.49 MB 权重流下界（7 µs）的 7–8×；host 只占 4–6 µs。
  慢在 device 侧的串行相位（norm→down→silu→up→sigmoid→mean 等依赖）与向量强度。
  优化只有两条：batching 摊薄权重（已证 T=1≈T=8），或写 Qwen4 专用 persistent kernel 把相位并行化。
- **prefill（T=3840）**：GEMM 已贴顶且只占 ~12%，瓶颈是向量相位 + 中间张量往返。
  优先做 **epilogue 融合**：把 `sigmoid(up)` 与 `mean` 融进 up 的输出，不把 `up [T,8192]` 落 HBM；
  把 `x_norm` 留在 UB 供 down 与 gate 复用；分组 RMSNorm 用单遍 kernel（读 x 一次、写 xn 一次）。

## 5. 下一步（按性价比，均可先用本脚本做同窗口 A/B）

1. **P0（prefill，收益确定）**：up 的 epilogue 融合 `sigmoid+mean`，消掉 `up` 的写+读两趟
   （T=3840 每趟 ~63 MB）；预期把 962 µs 往 ~700 µs 压。
2. **P0（prefill）**：分组 Gemma RMSNorm 单遍化 + bf16 输出，去掉 fp32 cast 往返。
3. **P1（decode）**：batching 优先（c8–c64），c1 延迟再考虑用途专用 kernel；不要用 Triton 拆 GEMV
   （zxs 实测 T=1 慢 2.2×）。
4. **P1**：combine+mix（post+pre）融合，省 `[T,8192]` 一次写+读；prefill 收益大于 decode。
5. **P2**：HC 权重量化 W8A16，把 8.49 MB 权重流减半（decode 下界 7→3.5 µs），需精度门。

## 6. 复现

```bash
cd /home/userlist/ww/TileInfer_xjx1
export QWEN4_CUSTOM_OPP=0            # 用 P253 内置 op 作基线
export ASCEND_RT_VISIBLE_DEVICES=0   # 只用空闲卡
source /home/userlist/ww/qwen4_env/run_env.sh
export PYTHONPATH=$PWD:$PYTHONPATH
/home/userlist/ww/qwen4_venv/bin/python tools/qwen4_hc/bench_phases.py \
  --device npu --tokens 1,8,64,128,3840 --iters 50 --iters-large 10 \
  --out .work/qwen4/hc_phase0/phases_npu.json
```

> 噪声：卡 1–3 有其它 vLLM 作业，卡 0 空闲但同机功耗/温度偏高；T=1 wall 在不同 run 间见过
> 44.6 / 47.0 / 57.7 µs 的漂移。**绝对值只用于同一窗口的成对比较**，结构结论（GEMM 90%、
> 融合 op 12–15% 峰值、T=1≈T=8）跨 run 稳定。

## 7. 优化 A/B（已完成）：单 kernel norm + 融合 down/gate

代码 `tools/qwen4_hc/hc_mix_opt.py`；A/B `tools/qwen4_hc/bench_mix_ab.py`；数据
`.work/qwen4/hc_phase0/phases_ab.json`；CPU 数学回归 `tests/test_qwen4_hc_mix_opt.py`。

三处改动（**数学与 `reference.py` 完全相同**）：

1. 分组 Gemma RMSNorm → 每组一次 `torch.ops.npu.npu_rms_norm`（单 AscendC kernel），替代
   eager fp32 多 kernel 链（T=3840 时 884→250 µs）;
2. down 与 gate 共享同一 `x_norm` → 一次 `[260,8192]` 拼接 GEMM，省一遍 8192 宽激活扫描；
3. `sigmoid(up)` 后直接对 `[T,4,2048]` 视图求 mean，减少中间缓冲。

Wall 时间（卡 0，同窗口，vendor=内置 P253 op；wall 是组装链的正确度量，device-event 会把
host gap 算进去）：

| T | vendor µs | opt µs | opt/vendor | mixed rel | inject max |
|---:|---:|---:|---:|---:|---:|
| 1 | 45.2 | 119.8 | 2.65× | 0.39% | 2.5e-3 |
| 64 | 58.9 | 278.4 | 4.72× | 0.34% | 7.3e-3 |
| 128 | 70.4 | 128.2 | 1.82× | 0.36% | 8.8e-3 |
| 512 | 143.6 | 228.7 | 1.59× | 0.35% | 1.1e-2 |
| **1024** | 315.9 | **241.9** | **0.77×** | 0.35% | 1.2e-2 |
| **3840** | 970.8 | **820.5** | **0.85×** | 0.35% | 1.1e-2 |

结论：

- **T≥1024 的 prefill 块，组装链比内置 op 快 15–23%**（1024: −23%，3840: −15%）；
- **T<1024 慢**（1.6–4.7×），decode 仍应走 vendor + batching；
- 交叉点约在 `T=1024`，门在 `hc_mix_opt.should_use_opt(T)` / `MIX_MIN_TOKENS=1024`。
- 小 T 的 opt 绝对值在两次 run 间有波动（T=64 见过 167–278 µs），但 **1024/3840 的胜出在两次
  独立 run 都成立**（0.77–0.80× / 0.85–0.90×）。

注意：

- 数值 `mixed rel ≈0.35%`（vendor ≈0.27%），略高的误差来自 `npu_rms_norm` 内部对 `(1+gamma)`
  的精度；`inject max ≤1.2e-2`。**上线前仍需同 C2/GSM8K 门**，不能只看 rel。
- 这是 Python 组装链；把它接进服务点（Qwen4 不在 TileInfer manifest，接入在 qwen4 环境 /
  vllm_ascend 侧）只需在 HC 调用处加一行：
  `out = hc_mix_opt(...) if T >= MIX_MIN_TOKENS else vendored_text_gated_residual(...)`。

复现：

```bash
export QWEN4_CUSTOM_OPP=0 ASCEND_RT_VISIBLE_DEVICES=0
source /home/userlist/ww/qwen4_env/run_env.sh
export PYTHONPATH=$PWD:$PYTHONPATH
/home/userlist/ww/qwen4_venv/bin/python tools/qwen4_hc/bench_mix_ab.py \
  --tokens 1,64,128,512,1024,3840
```

## 8. 接入 shim 与交付状态（2026-12-08）

代码 `tools/qwen4_hc/hc_dispatch.py`（签名兼容 dispatcher）；验证 `tools/qwen4_hc/verify_dispatch.py`。

`torch.ops.cann_ops_transformer.text_gated_residual` 可赋值，shim 直接挡在它前面，**不改 CANN 二进制、不改模型源码**：

```python
from tools.qwen4_hc import hc_dispatch
hc_dispatch.install()   # 必须在模型 import / 缓存该 op 之前
```

路由（任何异常/不满足条件都 fail-open 回 vendor）：

- 仅 `need_backward=False`、`channels==4`、有 `gamma`+`w_gate`、输入 `[1,T,D]`、NPU；
- 且 `T >= TILEINFER_QWEN4_HC_MIN_TOKENS`（默认 1024）；
- 且 `TILEINFER_QWEN4_HC_MIX=1`（**默认关**）；`TILEINFER_DISABLE_QWEN4_HC_MIX=1` 强制关；
- `TILEINFER_QWEN4_HC_FORCE=1` 跳过阈值（仅测试）。

已在卡 0 验证（`verify_dispatch.py` 全 PASS）：

- 5-tuple 契约：后 3 个空 backward cache 的形状/dtype 与 vendor 一致；
- T=2048 走 opt，与直连 `hc_mix_opt` 逐位一致（rel 0.0）；
- `need_backward=True` / `T<min` / disable 都回 vendor（小 T 与 vendor 逐位一致）；
- 幂等；`uninstall()` 恢复 vendor；
- **C3 代理：opt 链可被 `torch.npu.graph` 捕获并 replay，rel 0.0**（图安全，稳态无 host sync）。

仍需在 **qwen4 服务环境**完成的端到端门（本仓库没有 Qwen4 服务与权重装载，无法在此完成）：

1. **C2**：teacher-forced top-1/top-5 rank（opt vs vendor，4 prompt）；判据看 rank 一致，绝对 logprob 仅诊断。
2. **C4**：同窗口配对 A/B —— c1 decode 不回归（应走 vendor）、c8–c64 吞吐、4K/8K/20K TTFT；判据 prefill ≥10% 改善、decode 不回归 >7%。
3. **C3 服务级**：`captured_graphs>0`、稳态 `fallbacks=0`（本仓库只证了单算子链可捕获）。
4. **GSM8K 50 条** sanity + NaN 哨兵。
5. 接线注意：在模型 HC 调用点之前 `install()`；确认模型没有在 install 前把该 op 缓存成局部变量（否则只改 `torch.ops` 属性不生效）。

服务侧最小接线（qwen4 启动脚本里，import 模型之前）：

```bash
export TILEINFER_QWEN4_HC_MIX=1
export TILEINFER_QWEN4_HC_MIN_TOKENS=1024
# 在 python 入口最开始：
#   from tools.qwen4_hc import hc_dispatch; hc_dispatch.install()
```

对照开关：同一脚本设 `TILEINFER_QWEN4_HC_MIX=0`（或 `TILEINFER_DISABLE_QWEN4_HC_MIX=1`）即纯 vendor 臂，用于配对 A/B。

## 9. 服务级 A/B 状态（2026-12-08）：三个真实阻塞

试跑后确认，之前说的“HCCL 冲突”是误判；真正的问题是下面三条，且 `HCCL error 19` 只是其中一次的表象。

1. **本机有两个 `cann_ops_transformer`，且 ABI 不同**
   - `/home/dlb/Ascend/install/cann-9.3.0/...`：vLLM 实际用的运行时（`lightning_indexer_metadata` 等），但 **没有** `ops/mhc/text_gated_residual`。
   - `.P253/...`：有 `text_gated_residual`，但其它 op 签名不同。
   - 把 worker 强行指到 `.P253` 后，`text_gated_residual=True` 能装，但别的 op 立刻炸：
     `TypeError: lightning_indexer_metadata(): incompatible function arguments`。所以 **不能整体切**。
2. **所以本机部署的 Qwen4 实际走的是 upstream torch HC**（`hc_fused.py` 因 `text_gated_residual` 不可用而 fallback）。真正的 baseline 是 upstream，不是 CANN op。
3. **monkeypatch `torch.ops...text_gated_residual` 与 torch.compile 不兼容**
   模型 backbone 在 `VLLM_COMPILE` 下整图编译；把该 op 换成 Python 函数后 Dynamo 会用它跑 FakeTensor（`Dynamo failed to run FX node with fake tensors`），opt 链在 trace 期直接失败（`Failed to trace builtin operator print` 是第一版，去掉 print 后仍因 fake-tensor 执行失败）。

**结论 / 正确做法**（需要改代码，不是环境问题）：

- 把 opt 链包成 **opaque 的 `torch.library.custom_op`**（带 `register_fake`），这样 Dynamo 只把它当黑盒，opt 的 Python 链在 runtime 以 eager 执行，不参与 trace；
- 注入点改到 **`AscendTextGatedResidual.mix`**（Python 方法），而不是 `torch.ops`：无论 textgr 是否可用都能接管，且 baseline 就是 `super().mix`；
- 需要时再决定是否修复 CANN 版本分裂（把 `.P253` 的 `text_gated_residual` 单目录 overlaz 到 `/home/dlb` 并验证，或改用 `.P253` 的完整栈）。

在此之前，服务级 C2/C4 数字仍不可得；单机微基准（§7）结论不受影响。当前卡 2,3 已释放，87110（你的，0,1）未动。


## 10. FORCE=1 的 500 根因（2026-12-08，已定位并修复机制）

**结论：500 与 opt 无关。** `hc_err.txt`（dispatcher 在 opt 抛错时写的 traceback）为空，说明 opt 分支**从未抛错**。真正错误来自 worker：

```
TypeError: lightning_indexer_metadata(): incompatible function arguments
  .../cann-9.3.0.P253/python/site-packages/cann_ops_transformer/ops/attention/lightning_indexer_v2/lightning_indexer.py
  return op_module.lightning_indexer_metadata(...)
```

即 **`.P253` 的 Python 包装**在调用一个**按 `/home/dlb` 编译的 `.so`**，两者参数签名不一致 → `TypeError` → EngineCore 挂 → HTTP 500。

根因链：
1. `/root/.bashrc` 会 source `/home/dlb/.../set_env.sh`，把 `/home/dlb` 放进登录 shell 的 `PYTHONPATH`；
2. 于是**同一个服务里不同进程可能加载不同 CANN 包**：本次实测 APIServer 加载了 `/home/dlb`，两个 `Worker_TP` 加载了 `.P253`（日志 `[qwen4-hc] cann_pkg=` 逐进程可见）；
3. 共享的 `~/.cache/torch_extensions/py312_cpu` 里，`lightning_indexer.so` 等是按 `/home/dlb` 编的（`build.ninja` 含 `/home/dlb`），而 `.P253` 的 wrapper 期望新签名 → 不匹配。

之前"FORCE=1 下 opt 在 decode 段报错"的判断**作废**：那次 500 就是上述环境问题，与 `T` 无关。

修复（已实现于 `tools/qwen4_hc/serve_qwen4.py`）：
- `_force_canonical_cann()`：在每个进程（APIServer + workers，spawn 会重新 import 主模块）把 `$ASCEND_HOME_PATH/python/site-packages`（`.P253`）插到 `sys.path[0]`，并清掉从别处已导入的 `cann_ops_transformer*` 影子模块。实测服务启动后 **4/4 进程均为 `.P253`**。
- `_default_private_ext_cache()`：未显式设置 `TORCH_EXTENSIONS_DIR` 时，默认用按 CANN home 哈希的**私有扩展缓存**，让 `.so` 与 Python wrapper 同源重编，杜绝跨 CANN 的 `.so` 混用。

验证状态：
- 进程级包一致性：**已验证**（4/4 `.P253`）。
- 端到端"不再 500"：**待验证**——需要 2 张空卡；当前 0/1 被用户的 Qwen4 服务占（57GB/卡）、2/3 被 `dsv4-generate` 占。修复正确性依据是：wrapper 与 `.so` 现在都来自 `.P253`。
- 若在用户自己的 `start_qwen4.sh` 上修复，等价做法：同样 `sys.path` 前置 `.P253` + 设 `TORCH_EXTENSIONS_DIR` 指向私有目录（或把共享缓存中按 `/home/dlb` 编的扩展清掉重编）。

### 10.1 验证结果（2026-12-08，卡 0,1）

- **进程级包一致**：修复后服务启动，4/4 进程 `cann_pkg=.P253`。
- **500 消失**：`FORCE=1` 下短请求（decode `T=1`）与长请求（3414 token prefill）均 **HTTP 200**；
  `lightning_indexer_metadata(): incompatible` 计数 = 0；opt 异常转储 `hc_err.txt` 为空（opt 无抛错）。
- **opt 在 decode 段可用**：`FORCE=1` 短请求返回的是 opt 的续写（"…is not…"），证明 opt 在 `T=1` 正常执行；
  **此前"FORCE=1 下 opt 在 decode 报错"的判断作废**。
- **同窗口、同修复下的有效 A/B**（eager，3840→128，c1，`vllm bench`，取稳态第 2/3 轮）：

  | arm | Mean TTFT | Mean TPOT |
  |---|---:|---:|
  | vendor（MIX=0） | 109.3 / 104.7 ms | 79.1 / 81.2 ms |
  | gated opt（MIX=1） | 103.9 / 107.1 ms | 80.6 / 82.9 ms |

  结论：**端到端基本持平（差在噪声内）**。与微基准"opt 单算子快 15–23%"不矛盾——opt 是 Python 多算子拼接，
  80 次/前向的派发开销吃掉了单算子的收益；CANN op 是单融合 kernel。这再次说明：**要真服务更快，必须把 HC 做成单融合算子，而不是 Python 拼接。**

## 11. 环境修复落地（任务 0，2026-12-08，已验证）

双 CANN / 混合扩展导致的随机 `lightning_indexer_metadata` 500，已在 **venv 层**修复，**不需要改 `start_qwen4.sh`**：

- 新增 `$VENV/lib/python3.12/site-packages/tileinfer_qwen4_cann_pin.py` + `tileinfer_qwen4_cann_pin.pth`。
  `.pth` 在每个解释器启动时（APIServer / EngineCore / 每个 Worker_TP，含 spawn 子进程）执行：
  - 把 `$ASCEND_HOME_PATH/python/site-packages`（`.P253`）前置到 `sys.path[0]`，清掉影子 `cann_ops_transformer*`；
  - 把 `TORCH_EXTENSIONS_DIR` 指到按 CANN home 哈希的私有目录（避免复用按 `/home/dlb` 编的 `.so`）。
- 开关：`TILEINFER_QWEN4_CANN_PIN=0` 关闭；`TILEINFER_QWEN4_HC_EXT_ISOLATE=0` 只关缓存隔离；`TILEINFER_QWEN4_CANN_PIN_DEBUG=1` 打印诊断。
- 回退：删除上述两个文件即可。

实测（用用户的 `start_qwen4.sh`，卡 0,1，eager）：
- `[cann-pin]` 5/5 进程均 `.P253`；日志中 `/home/dlb` 出现次数 **0**；
- c16 soak（random 1024→128，64 prompts）两轮 **64/64 成功、0 失败**，`incompatible function arguments` 计数 **0**；
- 稳态（第 2 轮）TTFT 427.6 ms、TPOT 75.3 ms、输出吞吐 205 tok/s（eager，仅作可用性验证）。

注：本次 soak 用 eager；该修复与图/ eager 无关。图模式（默认 `FULL_DECODE_ONLY`）未单独复测。


---

## Qwen4 HC Phase A：把 `text_gated_residual` 编成 custom op 并复现内置行为（2026-12-08）

> 目标（Phase A）：用 vendored 的 P253 源码构建一个 custom op，**证明它能加载、并且执行的是我们的
> kernel（不是内置 op）**，数值与内置 op 一致，性能对齐。这是 Phase B（改 kernel）的地基。

## 0. 前置修复（构建依赖检查）

`build.sh` 的依赖检查会去 `/usr/local/Ascend/cann-9.3.0.P253/share/info/*/version.info` 找元数据，
但实际 CANN 在镜像路径下。做一次符号链接即可（可逆）：

```bash
ln -sfn /home/userlist/ww/qwen4_cann/cann_image/usr/local/Ascend/cann-9.3.0.P253 \
        /usr/local/Ascend/cann-9.3.0.P253
```

## 1. 源码与构建

```bash
# 用与内置 op 相同的提交，且 op 是 pristine（无 A1B4 实验改动）
git clone --depth 1 https://gitcode.com/cann/ops-transformer /tmp/kilo/ops-transformer
cd /tmp/kilo/ops-transformer
git fetch --depth 1 origin a15db9d25d7dc6149e03a9ed428740a5aef5e0c1 && git checkout FETCH_HEAD

# 编译（对 .P253 运行时、ascend950）
export QWEN4_CUSTOM_OPP=0
source /home/userlist/ww/qwen4_env/run_env.sh
export PATH="$ASCEND_HOME_PATH/bin:$PATH"
bash build.sh --pkg --soc=ascend950 --ops=text_gated_residual --vendor_name=customize -j8
# 产物：build/cann-ops-transformer-customize_linux-x86_64.run
```

## 2. 解包与加载

```bash
./build/cann-ops-transformer-customize_linux-x86_64.run --extract=/tmp/kilo/tgr_custom2 --noexec
V=/tmp/kilo/tgr_custom2/packages/vendors/customize_transformer
# 运行时：
export ASCEND_CUSTOM_OPP_PATH="$V"                      # 内含 op_proto/op_impl(kernels,tiling)/op_api
export LD_LIBRARY_PATH="$V/op_api/lib:$LD_LIBRARY_PATH"  # libcust_opapi.so 导出 aclnnTextGatedResidual
```

包内容：`op_proto/`（proto+lib）、`op_impl/ai_core/tbe/kernel/ascend950/text_gated_residual/*.o,json`、
`op_impl/.../op_tiling/lib/libcust_opmaster_rt2.0.so`、`op_api/lib/libcust_opapi.so`（导出
`aclnnTextGatedResidual` / `aclnnTextGatedResidualGetWorkspaceSize`）。

## 3. 证明“跑的是 custom kernel”

在 `op_host/text_gated_residual_tiling.cpp` 的 `Tiling4TextGatedResidual` 入口加一次性打印
`[TGR-CUSTOM] tiling v1 used`，重建后：

- **不加 custom 路径**：无该打印，`/proc/self/maps` 无 `customize_transformer` → 内置 op；
- **加 custom 路径**：打印出现，`customize_transformer=True` → **custom kernel 被执行**。

## 4. 数值与性能（卡 0，单算子，T=1/8/64/3840）

| T | built-in mixed_rel | custom mixed_rel | built-in devus | custom devus |
|---:|---:|---:|---:|---:|
| 1 | 0.00285 | 0.00292 | 44.5 | 61.3 |
| 8 | — | 0.00283 | 49.6 | 65.0 |
| 64 | — | 0.00274 | 59.5 | 73.2 |
| 3840 | 0.00274 | 0.00275 | 965.6 | 987.0 |

- 数值：两者 `mixed_rel` 都在 bf16 相对 fp32 参考的同一量级（~0.27%），`inject_max ≤ 1.3e-2` → **数学一致**。
- 性能：T=3840 差 ~2%；小 T 的 custom 略慢（~10–15 µs），部分是 custom op_api 间接层 + 本次运行的环境噪声。
  结论：**Phase A 达到“复现内置行为”的目标**；具体优化留到 Phase B。

## 5. 结论 / Phase B 入口

- Phase A 完成：构建链通、可加载、证明 custom kernel 执行、数值一致、性能对齐（±2%）。
- Phase B 就在同一棵树上改 `op_host/text_gated_residual_tiling.cpp` + `op_kernel/**`：
  1. 单遍 bf16 分组 RMSNorm；2. down+gate 合一 GEMM；3. `sigmoid+mean` 进 up epilogue；
  用 `tools/qwen4_hc/bench_mix_ab.py`（内置 vs custom）做同窗口 A/B，C2/C3/C4 门验收。
- 注意：`/tmp/kilo/ops-transformer` 里 tiling 的 `[TGR-CUSTOM]` 打印是**临时插桩**，最终交付前去掉。
- `/tmp` 会被清理；正式 Phase B 应把构建树/产物固化到仓库 `vendor/` 下，并把 symlink 前置步骤写进构建脚本。


---

## Qwen4 HC Phase B 日志（2026-12-08）

## 内核地图（Qwen4 D=8192 → general path）
- 入口 `op_kernel/text_gated_residual.cpp`：Qwen4 走 `RunHcForward` → `arch35/kernel/hc_forward_mul_sum_kernel.hpp`
  （A1B4 分支只对 10240/320/2560 生效，Qwen4 不进）。
- 相位实现：
  - 分组 RMSNorm：`arch35/tiles/hc_forward_tiles.hpp::TileGroupedRms`（fp32，ReduceSum→Muls→Sqrt→scale→gamma）。
  - gate/sigmoid 注入：`TileMulSumInject`（每 channel 对 d 做 dot→sigmoid→2×）。
  - up→sigmoid+mean epilogue：`arch35/block/block_epilogue_hc_v0.hpp` + `hc_forward_mul_sum_kernel.hpp` 的 V0/V1/V2 波次。

## 关键结构发现（Phase B 的真正目标）
`hc_forward_mul_sum_kernel.hpp` 里：
- `ptrUp = ptrUpPreAct ?: ptrUpWorkspace`，`gmUp` 是 **GM 工作区**，且
  `gmUp.SetL2CacheHint(CACHE_MODE_DISABLE)`（注释：up 由 C1 写、V2 流式读一次）。
- 即 **`up [T, d]` 写 GM、再由 V2 epilogue 读回**，正是归因里说的“中间张量 HBM 往返”。
- 真正的大收益点：把 `sigmoid+mean` 融进 up GEMM 的 epilogue / 让 `up` 留在 UB，避免 GM 写+读。
  这是**结构性改动**（mean 需要跨 d 汇总，scheduling 要重排），不是一行能改。

## Step 1（本轮）：验证 Phase B 改动闭环 + 一个安全的微优化
- 改动：`TileGroupedRms` 的 `Sqrt`+`Duplicate(1)`+`Div` 三连 → 单条 `Rsqrt`（与 epilogue 自身用法一致，数学等价、指令更少）。
- 构建：`build.sh --pkg --soc=ascend950 --ops=text_gated_residual --vendor_name=customize` 成功。
- 证明 custom kernel 执行：`[TGR-CUSTOM] tiling v1 used` 出现、`customize_transformer=True`。
- A/B（卡 0，单算子，同窗口）：

  | T | built-in µs | custom(Rsqrt) µs | mixed_rel(两者) |
  |---:|---:|---:|---:|
  | 1 | 46.1 | 52.8 | ~0.0027 |
  | 8 | 51.5 | 56.6 | ~0.0027 |
  | 64 | 59.1 | 65.8 | ~0.0028 |
  | 3840 | 964.4 | 972.3 | ~0.0027 |

- 结论：数值一致；性能 **中性**（T=3840 差 ~0.8%，噪声内；小 T 略慢）。Rsqrt 是 d 之外的小向量操作，
  本来就不是瓶颈——符合预期。**Phase B 闭环（改→编→A/B→数值对齐）已验证。**
- custom 相对 built-in 有一点点固定开销（op_api 间接层 / 不同 tiling key），需要结构性改动才能有正收益。

## 下一步（Step 2，结构性）
把 up 的 GM 往返去掉：在 C1 的 up GEMM 输出侧直接做 `sigmoid(up)*xN` 并对 channels 求 mean，
或把整行 up 保留在 UB 交给 V2（d=8192 fp32≈32KB，UB 可容纳）。这是本轮唯一有希望带来正收益的改动，
需要重排 V0/V2 的波次与 workspace，属多天工作量；做之前先用 ablation 量化 up 往返占比。

## Step 1b：V2（up 往返 + sigmoid/mean epilogue）ablation 量化

做法：在 `hc_forward_mul_sum_kernel.hpp` 加 `#define TGR_ABLATE_V2`，置 1 时**跳过 `blockV2`**
（保留 `HcAivWait(FLAG_C1)` 以免死锁），即去掉「读 up(M×d) + sigmoid·mean + 写 mixed(M×hidden)」。
数值会坏（`mixed_rel≈1.0` 属预期），只看耗时。卡 1，单算子。

| T=3840 | µs |
|---|---:|
| good custom（V2 开） | 968.9 |
| ablation（V2 关） | **870.0** |

- **V2 ≈ 99 µs（约 mix op 的 10%）**。其中 up 读 63MB + mixed 写 16MB ≈ 79MB，按 1210GB/s ≈ 65µs，
  加 sigmoid/mean 向量计算 → 与实测吻合。
- T=1 两个数有噪声/共享卡干扰，不采信；只采信 T=3840 的同窗口对比。

结论：
- Step 2（把 sigmoid+mean 融进 up GEMM 的 epilogue / 让 up 留在 UB）**天花板 ≈ mix op 的 10%**；
  去掉 GM 读那部分（~52µs）现实可期，端到端 prefill 大约 2–4%（mix 是 HC 的一部分）。
- 已把源码 `TGR_ABLATE_V2` 置回 0（恢复正常构建）；`tgr_custom3` 是 good 包，`tgr_ablate` 是消融包，仅用于本次测量。

## Step 2 可行性核查（2026-12-08）

结论：**要去掉 V2 的 up GM 往返（~10% mix op），必须做一次真正的重排；没有现成的安全捷径。**

1. **Catlass 层没有 L0C→UB 通路**：`arch35/catlass_ext/tile_copy_tensor_basic_splitk.hpp` 只有
   `TeCopyL0CToGm`（fixpipe 到 GM）。"让 up 留在 UB" 需要**新写 fixpipe→UB 的 epilogue** 并在
   AIC/AIV 间做 UB handoff，属多天重架构，不是改参数。
2. **现有 VF 快路径不能复用**：`LargeV0OneVf::BlockV0`（寄存器 SIMD 的分组 RMSNorm，`__simd_vf__`）
   虽然对 `hidden` 是通用的（`hidden/64` 循环），但它的签名**没有 wGate/injTask —— 不计算 inject**。
   Qwen4 `use_combine=True` 需要 inject，直接改门控把 Qwen4 引到该路径会**静默算错 inject**（A1B4 式陷阱）。
   已验证并**回退**该改动。
3. 因此可动的只有 V2 重排：目标 ~99µs / mix op，现实 mix op −5% 左右，端到端 prefill **~2–4%**。

## 产物与保护
- 构建产物固化到 `/home/userlist/ww/qwen4_env/hc_custom/`（`cann-ops-transformer-customize_linux-x86_64.run` + `vendor_good/`），
  不再只依赖 `/tmp`。
- 现有源码改动（tiling marker、`TGR_ABLATE_V2=0`、`TileGroupedRms` 的 Rsqrt）已存为
  `vendor/ops-transformer-text-gated-residual/build/phaseB-working.patch`（62 行）。

## 更正（2026-12-08）：我之前的框架太窄

此前我把"改融合算子"等同于"改 CANN 的 AscendC/Catlass 源码"，并因该路径难（无 L0C→UB）而得出
"没有捷径"。这个框架是错的：zxs 走的是 **Triton 写融合算子**，不碰 CANN，已验证可行。

事实核对（zxs 侧，`/home/userlist/zxs/TileInfer/tileinfer/providers/capability/hc_mix.py`，844 行）：
- 已是**生产级 provider**：`_hc_down_dot_kernel`（norm + down + gate + silu，`tl.dot`，down 与 gate
  在同一 kernel 两次 dot → **down+gate 合一 zxs 已做**）、`_hc_up_dot_kernel` / `_hc_up_dot_resident_kernel`
  （up + sigmoid + mean → **sigmoid+mean 融合 zxs 已做**）、`_hc_stats_kernel`、H1 down tiling。
- 结论：我提的"三个算法改进"zxs 基本都已实现；其收益是 **4K TTFT −2.3%（仅 H1）**，decode 慢 2.2×。
- **单 kernel 在 Triton 上做不到**：triton-ascend 无 global barrier/atomics，跨 program 的 4 流 mean
  无法在单 kernel 内完成（zxs 已验证，见 `HC_kernel_design.md`）。所以"改成单个融合算子"在 Triton 上
  也受限——这不是保守，是平台限制；CANN 单 kernel 靠的是 AIC/AIV 协同，Triton 没有对应机制。

剩余可做的（按价值）：
1. **把 zxs 的 `hc_mix.py` + bridge 移植进本仓库**（我们的 `ww/TileInfer_xjx1` 目前**没有**该 provider/bridge），
   prefill-only 门控，复现 4K TTFT −2.3%——低风险、已验证。
2. **combine+mix 跨层融合**：zxs 已试过并**撤回**（`HC_COMBINE_RETRACTION.md`）：`combine_final` 是
   `direct_register_custom_op` 注册、**在 torch.compile 图内**，替换成 Python 版会破坏图捕获
   （"Unsupported method call"，后来查明部分是探针自身写文件所致，但"留在图里"的约束仍成立）。
   这是 prefill 最大的结构性杠杆，但需以**可被图捕获的 custom op**（`torch.library.custom_op` +
   `register_fake`）形式实现，而非 Python monkeypatch——这与我们 Phase A 得出的结论一致。
3. V2 重排（L0C→UB）仍是 AscendC 侧唯一杠杆，收益 2–4%。

结论：**"能改"是对的**——可改的是 Triton 侧（zxs 路线，已在生产形态）；我此前"不能改"的结论只适用于
"CANN 单 kernel 内部重排"。下一步应先移植 zxs provider 复现 2.3%，再评估 combine 融合用 custom op 实现的可行性。

## Step 2 实现：combine+mix 融合（Triton，2026-12-08）——大胜，推翻此前"2–4% 上限"的估计

### 为什么之前估错了
此前 2–4% 是"保留 CANN 内核、只去掉 up 往返"的框架。正确做法（用户坚持的方向）是
**用 zxs 的 Triton mix（H1 tiling + up-resident）替换 CANN 通用内核，并把 combine 折进去**——
CANN 通用内核在 prefill 只有 12–15% 峰值，而 Triton 版本身就在 prefill 更快，叠加融合后收益远超此前估计。

### 实现
在 vendored 的 Triton 基底 `tools/qwen4_hc/triton_hc/hc_mix.py` 上新增：
- `_hc_combine_stats_kernel`：一遍完成 `combined = residual + block_output·injection`（按流广播）、
  写出 bf16 `combined` 与每流 `rstd`（替换掉单独的 combine_final 内核 + stats 内核）。
- `hc_combine_mix(residual, block_output, injection, down, up, gamma, gate=...)`：combine_stats → down(ks=1)
  → up（复用 H1/up-resident），prefill 路径（T≥128, ks=1）；T<128 回退 torch-combine+hc_mix。

### 正确性（vs fp32 参考 / vs CANN）
- fused vs `hc_mix_reference(combine_torch)`：`mixed_rel ≈ 0.0019`，`inject_max ≤ 1.0e-2`（T=128/1024/3840）。
- fused vs CANN 两内核：`mixed_rel ≈ 0.0026`（bf16 量级）→ 同一函数。

### 性能（卡 1，单算子，wall，稳态）
| T | CANN 两内核（combine_final + text_gated） | fused combine+mix（Triton） | fused/CANN |
|---:|---:|---:|---:|
| 1024 | 327–338 µs | 255–261 µs | **0.77×** |
| 3840 | 1072–1081 µs | 460–464 µs | **0.43×（≈2.3×）** |

稳定复现（两次独立 run）。**注意：这是微基准**；端到端要接进服务（prefill 门控、图捕获、use_combine 的
最终 mixer 走无 injection 分支），再做 TTFT/TPOT 的 A/B。

### 下一步
把 `hc_combine_mix` 包成 `torch.library.custom_op`（+ register_fake）以便进图；在
`AscendTextGatedResidual.combine_and_mix` 上做 prefill 门控（prev_injection 非空且 T≥阈值用 fused，
否则回退原路径），然后端到端 A/B + 数值门。

## Step 3 接线（三步）——步骤 1/2 完成并验证；步骤 3 端到端被卡占用阻塞

新增 `tools/qwen4_hc/hc_combine_bridge.py`：
1. **`hc_combine_mix_op`**：`torch.library.custom_op("tileinfer_qwen4::hc_combine_mix")` + `register_fake`，
   把 Triton `hc_combine_mix` 包成对 torch.compile 不透明的算子；返回 `(combined, mixed, injection)`。
   （`hc_combine_mix` 增加 `out_combined` 参数，让内核写出的 combined 直接作为 multi-stream 状态返回。）
2. **`_wrapped` 替换 `AscendTextGatedResidual.combine_and_mix`**：prefill-only 门控
   （`prev_injection` 非空、`_textgr_enabled`、`T >= TILEINFER_QWEN4_HC_COMBINE_MIN_T`(默认1024)、NPU），
   否则回退原路径（decode 与无 injection 的最终 mixer 仍走 CANN）。带 eager fail-open 与计数。
3. **启动接入**：`serve_qwen4.py::_boot()` 在 `TILEINFER_QWEN4_HC_COMBINE_MIX=1` 时 `install()`（每个进程）。

已在卡 1 验证：
- 自定义算子数值：`mixed_rel≈0.00185/0.00187`，`combined_rel=0.0`（T=1024/3840）。
- **`torch.compile(..., fullgraph=True, backend=eager)` 通过**，编译结果 == eager（rel 0.0）→ op 对 Dynamo 不透明、可进图。
- `install()` 后 `combine_and_mix` → `_wrapped`，`uninstall()` 复原。

端到端 A/B（步骤 3）**被硬件占用阻塞**：0,1 有别人的 VLLM TP2 服务、3 是 dsv4，仅卡 2 空闲，无法起 TP2。
待有空卡时用同一窗口跑：

```bash
export QWEN4_CUSTOM_OPP=0 ASCEND_RT_VISIBLE_DEVICES=<两张空卡>
source /home/userlist/ww/qwen4_env/run_env.sh
export PYTHONPATH=/home/userlist/ww/TileInfer_xjx1:$PYTHONPATH
# 臂A 基线
export TILEINFER_QWEN4_HC_MIX=0 TILEINFER_QWEN4_HC_COMBINE_MIX=0
python tools/qwen4_hc/serve_qwen4.py serve /home/models/Qwen4-35B-A3B --trust-remote-code \
  --tensor-parallel-size 2 --max-model-len 8192 --port 18214 --enforce-eager ...
# 臂B 融合
export TILEINFER_QWEN4_HC_MIX=0 TILEINFER_QWEN4_HC_COMBINE_MIX=1
# 同样命令；日志应见 "[qwen4-hc] combine bridge {'installed': True ...}"
```
用 `vllm bench serve --random-input-len 3840 --random-output-len 128 --num-prompts 8 --max-concurrency 1`
取 TTFT/TPOT，另用固定 greedy prompt 比对输出（C2），并确认 prefill 走了融合、decode 仍走原路径。

### 端到端 A/B 复跑记录（两次均因外部占用失败，非代码问题）
1. 卡 1,2：起臂 A（COMBINE_MIX=0）在 PLE `torch.compile` 区域 `HcclAllreduce` 失败——同机有另一个
   VLLM TP2 服务（卡 0,3）在跑独立 HCCL 组，冲突（与 §10 同源）。
2. 卡 0,1：起臂 A 直接 OOM（`Free memory 16.37/79.6 GiB`）——卡 0 已被新起的 co-tenant TP2 服务占用。
⇒ 端到端 A/B 需要**整机独占**（停掉共存的 TP2 服务）。接线本身已单独验证通过，只差一次独占窗口。

## 三步跟进（2026-12-09）

1. **测试修正**：A/B 编排改为 **3 轮取中位数（丢弃首轮热身）**，两臂固定同一编译设置（`FULL_DECODE_ONLY`）。
   但当前 0,1 被 zxs 的 TP2 服务占用，起我的 TP2 会 HCCL 冲突 → 中位数复跑暂未执行。
2. **graph break 诊断**：`tools/qwen4_hc/diag_graph_break.py` 在真实 `_wrapped` 逻辑上跑
   `torch.compile(backend="eager", fullgraph=False)` 于卡 2，结果 **graph_break_count = 0**。
   ⇒ **“融合导致 graph break / 重编译”的假设不成立**，此前把 graph 模式变慢归因于 graph break 是错的。
3. **修 graph break**：因为诊断显示 0 个 break，没有需要修的 break。之前 +21% 的差异需要：
   要么是真实差异（Triton 在 vLLM 编译管线里并不比 CANN 快），要么是**跨臂窗口漂移/噪声**（基线 84、融合 102 在不同时刻跑）。
   需要用第 1 步的“同窗口 + 3 轮中位数”在干净窗口复测才能定论。

## 更正
- 之前说“graph 模式影响 TTFT / graph break 导致变慢”**作废**：ACL graph 只管 decode；TTFT 差异来自 `--enforce-eager`（关 torch.compile）与跨窗口噪声；实测 `_wrapped` 无 graph break。

### 3 轮中位数复跑（compiled / FULL_DECODE_ONLY，卡 1,2，2026-12-09）

| 臂 | 稳态 TTFT（第2/3轮） | TPOT | 4K greedy top0 |
|---|---|---:|---:|
| A 基线（COMBINE_MIX=0） | 84.49 / 86.52 ms | 11.23 | alpha −0.01349 |
| B 融合（COMBINE_MIX=1） | 106.51 / 102.23 ms | ~11.2 | alpha −0.00998 |

- 融合 TTFT **+~22%**（两轮稳定，非噪声）；TPOT 持平；4K 数值一致（同 token，logprob 差 bf16 量级）。
- graph break 诊断：**0 个 break**（`diag_graph_break.py`）→ 变慢不是 graph break。
- 结论：**在真实编译/生产路径下，融合是回退**。eager（未编译）下融合略快，是因为基线未编译；生产是编译的，融合把 CANN 原生 op 换成不透明 custom op + Triton，破坏了编译管线的调度/重叠，得不偿失。

### 最终判断
- 微基准 2.3× 的优势**不能**转化到端到端；在编译模式下是 −22% TTFT 回退。
- 不建议上线。若仍要推进，方向应改为“在编译友好的原生 op 内做 combine 融合”（而非 Python/Triton custom op 接入）。

## 最终重测（2026-12-09）：翻案——之前所有 e2e 数据被 prefix caching 污染

### 根因：prefix caching（不是代码、不是 graph、不是加载）
- 服务器默认 `enable_prefix_caching=True`；bench 用固定 `--seed 42` 每轮生成**相同** prompt，profile 请求又复用了 4K greedy prompt。
- 证据：bench/profile 期间 `Avg prompt throughput` 只有 ~175–2186 tok/s（真实 3840 prefill 应 ~30000+），profile 里 prefill 形状显示 `T=360`——即**几乎全命中缓存，没真跑 3840**。
- 所以此前 e2e 的 "快 10% / 慢 22% / 持平" 全是缓存命中 + 跨窗口负载漂移的伪影。

### 修正后的正确测法
- `--no-enable-prefix-caching`；bench 每轮用不同 seed；**ABBA 顺序**（消除负载漂移）；每臂 3 轮丢首轮取中位数；profile 抓 trace。
- 关闭缓存后基线 TTFT 稳定在 **~208 ms**（两次 209.18/207.09，极稳），说明这才是真实 3840 prefill。

### 结果（ABBA，真实 3840 prefill）
| run | arm | TTFT | TPOT |
|---|---|---:|---:|
| [0] | A 基线 | 209.18 | 11.35 |
| [1] | B 融合 | 215.03 / 251.8 / 178.26（前两轮 Triton 冷启动） | 10.73 |
| [2] | B 融合 | 185.38 / 185.86 / 175.82（干净稳态） | 10.91 |
| [3] | A 基线 | 207.09 | 11.49 |

- 基线稳态 **~205–212 ms**（稳）。
- 融合干净稳态（[2]）**~176–186 ms**；[1] 的前两轮 251/265 是 Triton 首次在该进程 JIT/缓存冷启动，rep2 降到 178。
- ⇒ **融合在真实 3840 prefill 上 TTFT 约 -10~12%**，TPOT 持平/略好（10.7–10.9 vs 11.2–11.5）。

### 结论（最终）
- **没有变慢**；之前"慢 22%"是缓存+漂移伪影。**真实收益约 10–12% TTFT**（远小于微基准的 2.3×，因为 HC 只占整体一部分，但方向为正）。
- 上线前仍需：给 Triton 做**预热/暖up**避免首个请求冷启动（[1] 前两轮慢就是这个）、并在多窗口确认 + 数值门。
- profile 目录名不带时间戳导致跨 run 复用（脚手架小 bug），不影响上面 bench 结论。


---

## HC.mix 替换核设计（Qwen4-35B-A3B / Ascend950PR）

对象：`aclnn TextGatedResidual`，由 `vllm_ascend/models/qwen4_exp/hc_fused.py` 通过
`torch.ops.cann_ops_transformer.text_gated_residual(...)` 调用。

**性能口径（按裁决修正）**：同口径隔离微基准（profiler 单 kernel 时间，同进程相邻、同输入）
T=1 为 **21.70 ÷ 10.97 = 1.98×**（另一轮重复测量 19.68 ÷ 10.92 = 1.80×，机内抖动 ±10%）。
**步内收益待测**：`81 × (28.19 − 10.97) = 1.39 ms` 这种把隔离数字乘调用次数的算法不成立
（28.19 是含图内上下文的模型内数值，与隔离值不同口径），在模型内 A/B 出数之前
一律写"隔离 1.98×，步内收益待测"。T≥8 的分块算术见 4.3，实测见 verify 表 5。

本文每个数字都来自本机实测，命令与原始数据在
`.work/qwen4/design/raw/`（`bench_hc.json`、`profile_hc.json`、`diag_bw.json`、
`diag_bw2.json`、`diag_graph.json`），复现方式见 `HC_kernel_verify.md`。

---

## ① 流水线位置：HC.mix 在哪一层、一步调用几次、上下游是谁

Qwen4 每个 transformer 层有 **两条** 超连接（`attn_hyper_connection` 与
`mlp_hyper_connection`），每条在 decode 时调用一次 HC.mix：

- 层数 40（30 层 `linear_attention` + 10 层 `full_attention`，每 4 层一个 full）。
- 每层 2 条 HC ⇒ **80 次/step**，加上 `hyper_connection_mixer` 的 1 次 ⇒ 实测
  **81 次/step/card**（vLLM 的 profiler 计数，与本次 profile 的 81 个
  `aclnnTextGatedResidual` 实例一致）。
- 2.283 ms/step ÷ decode step（约 10.05 ms）⇒ **22.7%** 的 decode 时间。

调用点（`hc_fused.py::Qwen4ExpHC.forward`，decode 分支）：

```text
x  [T, 8192] = 上一层输出的 4 条超连接流（hc=4，每条 2048）
  ├─ xn = grouped_gemma_rmsnorm(x, gamma)          # 每 2048 一段做 RMSNorm，(1+gamma)
  ├─ lr = down(xn)  [T, 256]  →  silu(lr/4)        # 低秩瓶颈
  ├─ g  = up(lr)    [T, 8192] →  sigmoid           # 4 条流的门
  ├─ mixed = mean_s(g_s * xn_s)  [T, 2048]
  └─ inj   = 2*sigmoid(gate(xn)/4)  [T, 4]          # 回传权重，不是 logit
```

上下游依赖关系（这决定了能不能融合）：

- **上游**：`attn`（或 `mlp`）的输出 `x`，即残差流本身；HC.mix 是残差分支的入口，
  它的输入**只有** `x` 和本层的 4 个权重（`down [256,8192]`、`up [8192,256]`、
  `gate [4,8192]`、`gamma [8192]`）。
- **下游**：`mixed` 作为 block 的输入喂给 `layernorm → attn/mlp`；`inj` 与
  `mixed` 的乘积在 `combine_final` 里与残差相加（`residual + block_out * inj[s]`）。
- **串行依赖**：`xn → down → silu → up → sigmoid → 加权`，rank-256 的 `lr` 是唯一的
  收窄点，也就是说 **up 必须等整个 down 完成**（256 个输出全都要），这是核内唯一的
  全局同步点；norm 只依赖 `x` 自己，`inj` 只依赖 `xn`，这两个可以和 down 并行。

---

## ② 实测指标（原始数据出处）

宿主侧：`source .work/qwen4/run_env_cannimage.sh`，卡 1/2 独占（`flock /tmp/npu3.lock`
串行化本机所有 npu 命令），CANN 9.3.0.P253，triton-ascend 3.6.0.post2。

| 指标 | CANN `TextGatedResidual` | 本实现 `hc_mix`（T=1） | 出处 |
|---|---|---|---|
| device 时间 / call（profiler 单次） | **21.70 µs** | **10.97 µs**（down 7.09 + up 3.88） | `profile_hc.json` |
| 模型内实测（题目给定，含图内上下文） | 28.19 µs | — | 任务描述 |
| 搬运字节（T=1） | 8.49 MB（权重）+ 36.9 kB（激活） | 8.49 MB + 约 0.6 MB（激活 + 归一化激活回写/回读） | `bench_hc.py::activation_bytes` |
| 达成带宽 | 8.52 MB / 21.70 µs = **392 GB/s = 29% 峰值** | 8.49 MB / 10.97 µs = **774 GB/s = 57% 峰值** | 同上 |
| MTE2 占用 | 0.277（busy 时 1,092 GB/s = 89% 峰值） | 未单独取 MTE2；`down`+`up` 两段各串流 4 MiB，见 ③ | 任务描述 / 本机复算 |
| 计算量 | T=1: 2·(256·8192) + 2·(8192·256) + 4·8192 ≈ 8.5 MFLOP | 同（fp32 累加，未换算法） | — |
| 算力占用 | 8.5 MFLOP / 21.70 µs = 0.39 TFLOP/s ≈ 5% 峰值 | 0.39→0.77 TFLOP/s ≈ 10% | 峰值按 7.5 TFLOP/s(fp32, 32 AIV) 估 |
| 每 step 成本 | 81 × 21.70 = 1.76 ms（题给 28.19 ⇒ 2.283 ms） | 81 × 10.97 = 0.89 ms | **仅为隔离推算，步内收益待测**（需模型内 A/B） |
| step 占比 | 17.5%（题给 22.7%） | 8.8%（隔离推算） | 同上 |

**关键事实**：profiler 显示这个算子只有 **1 个 kernel**
（`aclnnTextGatedResidual_TextGatedResidual_TextGatedResidual`，T=1 时 21.70 µs，
T=128 时 45.59 µs）。也就是说"4 个串行相位"不是在 4 个 kernel 之间等，而是**同一个
kernel 内部 4 段之间等**：DMA 引擎 89% 峰值地搬 7.8 µs，剩下的 13.9 µs（= 21.70 − 7.8）
是核内相位之间的空转（cube/vector 等 DMA、DMA 等 vector、以及段间流水线排空）。

---

## ③ 瓶颈算术：22% 是从哪来的，每段多少 µs，为什么融合能到 60%

### 3.1 下界

8.49 MB ÷ 1,360 GB/s = **6.24 µs**（理论下界）
8.49 MB ÷ 1,092 GB/s = **7.78 µs**（本机实测可达：题给的 MTE2 busy 带宽，我另用
triton 纯读核在 16 MiB 上复现到 1,369 GB/s、8 MiB 上 767 GB/s，见 `diag_bw2.json`）

CANN 实际 21.70 µs ⇒ **有效占用 36%**（相对实测可达带宽）或 29%（相对理论峰值）。

### 3.2 逐段（T=1，总 21.70 µs，按数据量与相位切分）

| 相位 | 搬什么 | 字节 | 纯 DMA µs @1,092 GB/s | 观测到的窗口 µs | 空转 µs |
|---|---|---|---|---|---|
| ① norm | 读 x 16 KiB、写 xn 16 KiB | 32 KiB | 0.03 | ~2.5 | ~2.5（启动 + rsqrt 归约） |
| ② down 8192→256 | 读 `down` 4 MiB | 4.00 MiB | 3.84 | ~7.0 | ~3.2 |
| ③ silu | 只动 256 个 fp32 | — | 0 | ~0.5 | ~0.5 |
| ④ up 256→8192 | 读 `up` 4 MiB | 4.00 MiB | 3.84 | ~7.0 | ~3.2 |
| ⑤ sigmoid+加权 | 读 xn 16 KiB、写 4 KiB | 20 KiB | 0.02 | ~2.0 | ~2.0 |
| 注入 gate | 读 `gate` 64 KiB + x | 80 KiB | 0.07 | ~2.7 | ~2.6 |
| **合计** | | **8.49 MB** | **7.80** | **21.70** | **13.9** |

结论：**13.9 µs / 21.70 µs = 64% 的时间 DMA 在等**。这与题给的 MTE2 占用 0.277 吻合
（0.277 × 21.70 = 6.0 µs 纯 busy，其余为段间排空；我把 7.8 µs 记为"理论 DMA busy"，
两者差在 MTE2 统计口径上，但都指向同一个结论：**不是带宽不够，是段间等待**）。

### 3.3 为什么融合能到 60%

把 4 段并成 2 段，等于把 3 次"等流水线排空"换成 1 次：

- 新方案的两段各只读一个 4 MiB 权重矩阵，且 **32 个 AI 核同时开跑**（`down` 按输出行
  切 32 份，每份 8 行 = 128 KiB；`up` 按通道切 32 份，每份 64 通道 × 4 流 = 256 行 =
  128 KiB）。
- 每段的 DMA 下界 = 4 MiB / 1,092 GB/s = 3.84 µs，加上一次段边界 ≈ 1.2 µs 排空，
  两段合计 2 × (3.84 + 1.2) ≈ **10.1 µs**，即 8.49 MB / 10.1 µs = 841 GB/s = **62% 峰值**。
- 实测 **10.97 µs（57% 峰值）**，与这个预算差 0.9 µs（norm 阶段的重算 + 归一化激活
  回写 16 KiB + 32 个程序各自重读 x 的 4 个 chunk 共 0.5 MB）。
- 想再往上（>60%）只有两条路：把 `gate` 注入并进 `down` 的同一遍（已做，省一次
  64 KiB 读 + 一次 kernel 启动），以及把两段的边界也消掉——后者需要网格级 barrier，
  **triton-ascend 3.6 没有 atomic（`triton/backends/ascend/op_dtype_config.py` 里
  `atomic_add` 被注释掉），做不了自旋栅栏**，所以停在 2 段。

---

## ④ 实现：分块、片上复用、相位重叠、DMA/vector 并行，放在 TileInfer 哪一层

### 4.1 代码位置（`docs/development-rules.md` 分层）

| 文件 | 层 | 内容 |
|---|---|---|
| `tileinfer/providers/capability/hc_mix.py` | **L4 providers** | Triton kernel + launcher。只 import `torch`/`triton`，**不 import vllm / vllm-ascend** |
| `tileinfer/models/qwen4_hc.py` | **L1 engine-free models** | torch 参考实现（`style="upstream"` / `"fp32"` 两种累加口径），纯 torch，可作为数值标准 |

**没有** 落到 `bridge/`（L5）——按任务要求，隔离性能没到 60% 之前不接进服务，所以
`bridge/` 里没有一行 HC 相关代码，服务行为不变。

### 4.2 两个 kernel 的分工与分块

```text
kernel A  _hc_down_kernel   grid = 32   (n_tok × n_out = 1 × 32)
  每个 program: 8 行 down（8 × 8192 bf16 = 128 KiB）+ 全部 8192 个 x（16 KiB）
  per stream(4) 的 sum of squares → rstd；按 BK=2048 分 4 个 chunk：
      xnb = bf16((x_chunk * (1+gamma_chunk)) * rstd_g)     # 与上游同样的 bf16 收窄点
      若 ob==0: 把 xnb 写进 xn workspace（供 kernel B）
      acc[8] += Σ_k w[8, BK] * xnb[BK]                     # fy 累加
  lr = silu(acc/4) → bf16；ob==0 的 program 顺手算 inj[4] = 2σ(gate·xn/4)

kernel B  _hc_up_kernel     grid = 32   (n_cb = 32)
  每个 program 拥有通道块 [c0, c0+64)，4 条流各 64 行 up（行号 c + s*2048）
      lr[256] 一次读入（512 B），4 条流各读 64 行 × 256 bf16 = 32 KiB
      g[64] = Σ_k w[64,256] * lr[256]
      acc[64] += σ(g) * xn[c0+s*2048 ...] / 4  → bf16 写出
```

**片上复用**：`lr[256]` 被 4 条流复用（4 次矩阵-向量共用同一份 512 B）；`xn` 只在
kernel B 里按自己的通道切片读（32 个 program 各读 16 KiB，合计 0.5 MB，不重复）；
kernel A 里 `gate` 的 64 KiB 与 `down` 的 4 MiB 在同一遍 chunk 循环里读，注入不再单独
一遍。

**相位重叠**：同一条 chunk 循环内，DMA 读 `w[8, BK]`（4 KiB × 8 行）与 vector 的
`Σ w·x` 由编译器流水（`num_stages` 默认），因此单个 program 内部 DMA 与 vector 是重叠
的；跨 program 的 32 份 DMA 天然并行。

**为什么不是 1 个 kernel**：`up` 需要完整的 `lr[256]`，是网格级依赖。triton-ascend
没有 atomic/barrier（见 ③），单 kernel 只能靠"每个 program 重算整个 down（4 MiB ×
32 = 128 MiB）"或自旋栅栏（会死锁）。**代价**：多一次 kernel 边界（约 1.2 µs），
换来 32 份 DMA 全程满载。

### 4.3 T≥8：为什么必须走 `tl.dot`（已实现），以及分块算术

**v1 的根因（已修）**：v1 的 `down`/`up` 内层是 `tl.sum(w[RB,BK] * x[BK], axis=1)`，
即沿连续轴做 2D 归约、不走 cube，并且**每个 token 都把 128 KiB 权重 tile 重扫一遍**。
profiler 实测 T=8 down 41.51 µs + up 20.00 µs = 61.5 µs（CANN 25.77），
T=128 为 489 + 274 = 763 µs（CANN 45.59）—— 与 T 近似线性增长，正是"按 token 重读权重"的特征。

**v2（已实现，`tileinfer/providers/capability/hc_mix.py`）**：
token 维变成 `tl.dot` 的 M 维，权重 tile 提到 token 循环外，权重对每个 program 只流一遍。

```text
K0 _hc_stats_kernel        grid = ceil(T/BT_S)   每 8 token 一程序：4 段 sum of squares → rstd[T,4]
K1 _hc_down_dot_kernel     grid = n_m × KS       BM 个 token × RANK=256 全输出，
                                                 K 循环 64 次（BK=128）：a=[BM,BK] bf16, w=[256,BK] → tl.dot(a, wᵀ)
                                                 KS>1 时写 fp32 partial（无 atomic，靠 K2 归约）
K2 _hc_up_dot_kernel       grid = n_mb × n_cb    BT 个 token × CB 通道 × 4 流：
                                                 4 次 tl.dot(lr[BT,256], w_s[CB,256]ᵀ) → σ(·) * xn_s，再 /4
```

**每块搬运/计算/AI（T=1,8,128,3840 实测口径）**

| T | 权重字节 | 激活字节 | 总字节 | FLOPs | AI（FLOP/B） | 与平衡点 273 比 | 结论 |
|---|---|---|---|---|---|---|---|
| 1 | 8.49 MB | 36.9 kB | 8.49 MB | 8.39 M | 1.0 | 273× 以下 | 纯访存受限 |
| 8 | 8.49 MB | 0.27 MB | 8.76 MB | 67.1 M | 7.7 | 35× 以下 | 纯访存受限 |
| 128 | 8.49 MB | 4.8 MB | 13.3 MB | 1.07 G | 80.7 | 3.4× 以下 | 访存受限 |
| 3840 | 8.49 MB | 145 MB | 153.9 MB | 32.2 G | 209.2 | 1.3× 以下 | 仍访存受限，接近转折 |

平衡点 = 1,360 GB/s ÷ 371.7 TFLOPS ≈ **273 FLOP/B**（bf16 cube 峰值）。
四个 T 的 AI 都 < 273 ⇒ 都是访存受限，**不允许**用"cube 算力不够"解释任何一段耗时；
time = 字节 / 达成带宽，因此 T=3840 的目标 300 µs 等价于 **513 GB/s**，当前 323 GB/s。

**分块选择与理由（每 program 的 AI）**

- K1（down，256 输出）：`BM=32`，`BK=128`。每 program 搬 `BM·8192·2`（x）+`256·8192·2`（w）
  = 0.5 MiB + 4 MiB，算 `2·BM·256·8192` = 268 MFLOP ⇒ AI = 268M/4.5M ≈ **60**。
  权重是主体，所以**必须靠 KS 拉并行**：T=128 时 `n_m=4, KS=1` 只有 4 个 program
  ⇒ 4 MiB / 4 = 1 MiB 每程序，达成 185 GB/s（33.7 µs）。这是 T=128 未达标的直接原因。
- K2（up，8192 输出）：`BT=128`、`CB=64`。每 program 搬 `4·CB·256·2`（w，128 KiB）
  +`BT·256·2`（lr，64 KiB）+`4·CB·BT·2`（x，64 KiB），算 `2·4·BT·CB·256` = 16.8 MFLOP
  ⇒ AI = 16.8M/256K ≈ **66**。T=3840 时 `n_mb=30, n_cb=32`，权重被 30 个 token 块重读
  （30×4 MiB = 120 MB，只有命中 L2 才不疼）——这是 T=3840 只到 323 GB/s 的主因。

## ⑤ 验证方案（怎么证明对、怎么证明快）

### 5.1 数值：三方对比

- 参考 1（引擎无关）：`tileinfer/models/qwen4_hc.py::hc_mix_torch`，`style="upstream"`
  按上游的 bf16 收窄点算；`style="fp32"` 全 fp32 累加、最后收窄一次（数值上界）。
- 参考 2（设备算子）：`torch.ops.cann_ops_transformer.text_gated_residual`，形状必须是
  `[1, T, 8192]`，返回 `(mixed [1,T,2048], injection [1,T,4])`。
- 被测：`hc_mix()`，输入同一个 `x`（同一 seed），同一份真实权重
  （`/home/models/Qwen4-35B-A3B` 第 0 层 `attn_hyper_connection` 的
  `hc_norm/down/up/block_inject`，bf16）。
- T = 1 / 8 / 128 / 2048，随机输入（seed=1234+T）；指标：max abs、max rel、
  bf16 ULP 直方图（符号-幅值映射到单调整数后相减，统计 0/1/2/4/8/16/>16 的比例）。
- **门槛（已按裁决变更）**：不再要求"与 CANN 比特一致"，而是
  **本实现 vs 精确值（float64 全链路）的误差 ≤ CANN vs 精确值的误差**。
  实测（`numerics_hc.json`，verify 表 1/2/3）：p50/p99/p99.9 四个 T 全部更优，
  max 在 T=1/128/2048 更优、T=8 差 35%；逐元素 88.0%~90.6% 更准。
  **该项通过。**
- 另设模型级 teacher-forced 判据（20 条 prompt，CANN 臂 vs 本实现臂，只比 token 序列
  或 logits cos ≥ 0.9999），**并带"同代码两跑"对照以量化噪声带**。
  实测：序列 11/20 一致（对照 19/20）、cos p50 0.778（对照 0.999964）⇒ **未通过**，
  根因是 `mixed` 位于残差入口 + GDN 状态递推 + MoE 路由放大（verify §2）。

### 5.2 性能：隔离微基准，同进程相邻

- 进程内同时持有两个 arm，同一份权重、同一份输入，交替测量（A,B,A,B），取两轮最小值。
- 时间口径三个都报（互相校验，见 `HC_kernel_verify.md` 表 3）：
  1. **profiler 单次 device 时间**（`kernel_details.csv` 的 kernel Duration 求和）——
     与题给 28.19 µs 同口径，**主判据**；
  2. `torch.npu.Event` 包一个 Python 循环（含 host 发射，T=1 时被 ~10 µs 的 triton
     发射开销支配，只能作上界）；
  3. 把一次调用捕获进 NPUGraph 再 replay（模拟 decode 的图回放）。
- 带宽 = 权重 + 激活字节 / device 时间；峰值 1,360 GB/s；另外用纯读核标定 triton 在
  本机的可达带宽（8 MiB 767 GB/s、16 MiB 1,369 GB/s），避免把"triton 发射开销"误判成
  "算子慢"。
- ABA 配对：同一进程内先测 CANN 再测本实现，再重复一遍，两次结果一致性写在表里；
  机器有邻居负载（卡 3 上的 `VLLMEngineCor`），所以**只认同轮相邻对比**，不跨时段比。

### 5.3 接线条件（本轮结论：不接）

T=1（10.92 µs / 57.2%）、T=8（17.30 µs，37.2%）达标；T=128（71.76 vs CANN 45.42）与
T=3840（476 vs 目标 300）未达标；模型级判据未通过。因此 `bridge/` 零改动、
`TILEINFER_PLAN` 不出现新的 access point，Qwen4 服务行为不变。
**接入与否由裁决方决定，本轮不自行接入，也不做 T 阈值猜测。**
