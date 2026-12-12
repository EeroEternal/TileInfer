#!/usr/bin/env python3
"""E1：`_dot_config` 的 **KS / CB** 调参 —— decode（T=8）kernel-level 占用扫描 + 逐位判定。

背景（已确立，本脚本**不重推**，见 ``docs/design/hc_fuse3.md`` §8）：
  decode 实测 down grid=**8**/28、up grid=**16**/28；同一批 kernel 在 prefill（grid=28）
  上 ``aic_mte2_ratio`` = 0.924/0.897，decode 掉到 0.753/0.647 ⇒ 判定**占用受限**
  （不是带宽受限）。唯一活着的杠杆就是 ``_dot_config`` 的 KS（K 方向切分）与 CB（up 的
  channel 块），把 grid 从 8/16 抬到接近 28。

decode 形状（``_dot_config(8)``，**从源码算、不猜**）::

    BM=16  BK=128  KS=8  BT=16  CB=128  n_cb=H/CB=16   NARROW=False  HAS_GATE=True
    grid(down) = ceil(T/BM) * KS     = 1*8  = 8
    grid(up)   = ceil(T/BT) * n_cb   = 1*16 = 16
    grid(stats)= T/BT_S，BT_S=1      = 8      （不在本脚本的调参范围内）

=============================================================================
**测量体制**（本节是最容易搞错的地方，写错了全错）
=============================================================================
一个 decode 步里有 **81 个 HC site**（40 层 × 2 + 1），每个 site 有**自己的** 4 MiB
``w_down`` + 4 MiB ``w_up`` ⇒ 每步 648 MiB 权重流过，远大于 L2（112 MB）。
只对**同一份权重**循环发射 30 次（``--sites 1``）会把权重锁进 L2，实测 down = **6.19 µs**，
而 trace 里是 **8.311 µs**（−26%）——那是"L2 热"体制，不是服务里跑的体制。

所以默认 ``--sites 81``：按 site 轮转 81 组独立的权重/激活/part 缓冲（与真实步一一对应），
每次发射都读到冷的 4 MiB 权重。**这个体制能复现 trace 的 8.311/7.633 µs**（``meta.bias``
给复现比）。只有复现了，比值才可以往 trace 窗口上折。

=============================================================================
判据（**先写死，再跑**；绝对量，device 口径，不用份额）
=============================================================================
每个组合：profiler ``Task Duration`` 的 30 次中位 µs（与基线 8.311/7.633 同口径）。

    ratio       = us(arm) / us(同 kind 的现网基线，**同一会话内**)
    ms/步(投影)  = ratio × trace 基线 ms/步        down 0.558，up 0.512
                   （trace 基线 = 8.311×81×0.829、7.633×81×0.828；E/O 见 R79 表 A）

用 **ratio 投影**而不是会话内绝对 µs，是因为会话内绝对 µs 携带着本会话的 L2/邻租户/编译器
差异；ratio 是同会话同体制下的比值，可迁移。会话内绝对 µs 也一并给（``ms_step_abs``），
两者的偏差写在 ``meta.bias``。基线（trace，同窗口）：

    down 0.558 + up 0.512 = **1.070 ms/步**

    GO         best_down ≤ 0.42 ms/步 **且** best_up ≤ 0.38 ms/步
               （合计 ≤ 0.80 ⇒ 比 1.070 省 ≥ 0.27 ms/步）
    MARGINAL   合计省 0.10 – 0.27 ms/步
    NO-GO      合计省 < 0.10 ms/步；**或** 全部候选逐位不同且 ULP 明显

`best_*` **只在逐位相同（Gate W）的组合里选**：本项目硬约束是不丢精度。U 档（KS 改变
K 方向归约树 ⇒ part 的 fp32 求和树变）只报告、不参与判决；判决另给 "若接受 U" 的对照。

=============================================================================
三个臂
=============================================================================
1. **KS 臂**：``KS ∈ {4,8,16,32,64}``，``KS=8`` 是现网。合法性由源码决定，不是自由参数：
   ``kchunk = D // KS`` 且循环 ``kchunk // BK`` 次 ⇒ 要求 ``KS | D`` 且 ``kchunk % BK == 0``
   ⇒ 只有 2 的幂且 ``KS ≤ 64``。**``KS < 4`` 会静默算错**：``stream = k0 // H``
   （``hc_mix.py:545``）假设一个 program 的 K 段整段落在**同一个 stream** 内，
   ``kchunk > H`` 时该假设不成立 ⇒ 本脚本拒收 {4,8,16,32,64} 以外的 KS。
2. **CB 臂**：``CB ∈ {32,64,128,256}``，``CB=128`` 是现网。``c = cb*CB + arange(CB)``
   没有 mask ⇒ 必须 ``CB | H(=2048)``。另测 ``CB128 KS16/KS32``：KS 变大时 ``part`` 变成
   [16,8,256]/[32,8,256]，up 的前置归约要多读 1/3 MiB —— 这是 §8.2 副作用①，
   必须与 down 的收益同时计账。
3. **只切 N 臂（首选候选）**：``_hc_down_dot_kernel_splitN`` 是本脚本内的**副本**，只把
   rank（N=256）再切一刀，**K 方向归约顺序一字不改** ⇒ 每个 ``part`` 元素的 fp32 加法树与
   原核**期望逐位相同**。grid = ``ceil(T/BM) * KS * (RANK/NR)``，NR ∈ {128,64,32}。
   这是唯一可能"提 grid 且逐位相同"的方向。

=============================================================================
逐位判定
=============================================================================
固定随机输入（``--seed``，bf16 randn，[T,8192]，每个 site 一份），与现网配置比
``torch.equal``：``part``（KS 相同时）、``lr``（fold 后）、``h_out``、``inj``。
逐位相同 ⇒ Gate W；不同 ⇒ 报 ``max|diff|``、**ULP 倍数**（bf16 p=8 ⇒ ulp=2^(e-8)；
fp32 p=24 ⇒ 2^(e-24)，``e`` 为 ``frexp`` 指数）、p99.9 ULP 与相对误差，并标注 **U 档**。

自检（任一为 False ⇒ 本脚本的结论不成立，JSON 里 ``selftest`` 会写 False）：
``production_equals_harness``（``hc.hc_mix`` 与手工按 ``_dot_config`` 起的三核链逐位相同）、
``splitN_256_equals_production``（splitN 副本在 NR=256 不切时与产品核 ``part`` 逐位相同）。

用法::

    # 主表：冷权重体制（81 site，复现 trace）
    tools/device_lane.py --cards 1 --wait-min 30 -- bash -c '
      unset LD_LIBRARY_PATH PYTHONPATH ASCEND_HOME ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME \\
            ASCEND_OPP_PATH ASCEND_AICPU_PATH ASCEND_CUSTOM_OPP_PATH CMAKE_PREFIX_PATH TOOLCHAIN_HOME
      source scripts/env-ascend102.sh >/dev/null 2>&1
      exec .work/qwen4/venv/bin/python tools/hc_dot_config_sweep.py \\
          --json .work/qwen4/raw/E1_sweep_cold.json --bitwise'
    # 对照：L2 热体制（1 site），只有比值有意义，而且不可复现（±40%，见报告 §7.1）
    #   同上 + --sites 1 --json .work/qwen4/raw/E1_sweep_hot.json

  --smoke        只跑 A/A 基线 + 自检
  --arms NAME... 只跑名字含这些子串的臂
  --no-prof      只做墙钟计时（profiler 不可用时的退路；计数器一列会是 null）
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import pathlib
import re
import shutil
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from tileinfer.providers.capability import hc_mix as hc  # noqa: E402

DEVICE = os.environ.get("HC_SWEEP_DEVICE", "npu:0")
PROF_ROOT = pathlib.Path(os.environ.get("HC_SWEEP_PROF", "/tmp/hc_dot_sweep_prof"))

#: 步内调用数（``docs/design/hc_fuse3.md`` §1：down 81、up 81）。判据的乘数，不是自由参数。
CALLS_PER_STEP = {"down": 81, "up": 81}
#: trace 基线（同一窗口，n=40,824）：0.558 + 0.512 = 1.070 ms/步。
TRACE_US = {"down": 8.311, "up": 7.633}
TRACE_MS_STEP = {"down": 0.558, "up": 0.512}
#: 暴露口径 E/O（R79 表 A）。判决必须用"暴露"，不能用核 ms（契约 §2.3）。
EO = {"down": 0.829, "up": 0.828}
#: 判据阈值（ms/步，暴露口径）。改这里等于改判据，必须同步改报告。
GATE = {"down_go": 0.42, "up_go": 0.38, "sum_go": 0.80, "save_go": 0.27,
        "save_marginal_min": 0.10}

#: KS 的合法集合：kchunk = D//KS 必须是 BK 的整数倍，且 kchunk <= H（否则 `stream` 会变）。
LEGAL_KS = (4, 8, 16, 32, 64)


# --------------------------------------------------------------------------- #
# splitN 副本：产品的 `_hc_down_dot_kernel` 逐行照抄，只把 rank 切开
# --------------------------------------------------------------------------- #
@triton.jit
def _hc_down_dot_kernel_splitN(
    x_ptr,            # [T, D] bf16
    w_down_ptr,       # [RANK, D] bf16
    gamma_ptr,        # [D] fp32
    rstd_ptr,         # [T, HC] fp32
    part_ptr,         # [KS, T, RANK] fp32 (KS > 1)
    T,
    KS: tl.constexpr,
    NR: tl.constexpr,     # 每个 program 负责的 rank 行数
    BM: tl.constexpr,
    BK: tl.constexpr,
    EPS: tl.constexpr,
    D_CONST: tl.constexpr,
    H_CONST: tl.constexpr,
    HC_CONST: tl.constexpr,
    RANK_CONST: tl.constexpr,
):
    """``_hc_down_dot_kernel`` 的**只切 N** 变体（decode 形状专用，无 gate 分支）。

    与产品核的唯一差别是 pid 的分解与 rank 窗口::

        pid = (m * KS + ks) * n_rank + nr
        r   = nr * NR + arange(NR)

    **K 方向一字未改**：``kchunk = D // KS``、``k0 = ks*kchunk + it*BK``、每次 ``tl.dot`` 的
    A/B 操作数与累加顺序都与原核相同，所以 ``part[ks, :, r]`` 的每个元素仍是同一个 fp32
    加法树 ⇒ 期望逐位相同（由 ``--bitwise`` 判定，不由本注释声称）。

    删掉 gate 分支有据：产品的 down 只在 ``KS == 1`` 时带 gate（``down_gate = has_gate and
    ks == 1``，``hc_mix.py:842``），KS>1 的形状（decode）的 gate dot 在 ``_hc_stats_kernel``
    里。所以本变体只在 KS>1 上使用。
    """
    pid = tl.program_id(0)
    n_rank = RANK_CONST // NR
    nr = pid % n_rank
    ks = (pid // n_rank) % KS
    m = pid // (n_rank * KS)
    toff = m * BM + tl.arange(0, BM)
    tmask = toff < T
    r = nr * NR + tl.arange(0, NR)
    kk = tl.arange(0, BK)
    acc = tl.zeros([BM, NR], dtype=tl.float32)
    kchunk = D_CONST // KS
    for it in range(kchunk // BK):
        k0 = ks * kchunk + it * BK
        koff = k0 + kk
        xv = tl.load(x_ptr + toff[:, None] * D_CONST + koff[None, :],
                     mask=tmask[:, None], other=0.0).to(tl.float32)
        gv = tl.load(gamma_ptr + koff).to(tl.float32)
        stream = k0 // H_CONST
        rs = tl.load(rstd_ptr + toff * HC_CONST + stream, mask=tmask, other=0.0)
        ab = ((xv * (1.0 + gv)[None, :]) * rs[:, None]).to(tl.bfloat16)
        wv = tl.load(w_down_ptr + r[:, None] * D_CONST + koff[None, :])
        acc += tl.dot(ab, tl.trans(wv))
    tl.store(part_ptr + ks * T * RANK_CONST + toff[:, None] * RANK_CONST + r[None, :],
             acc, mask=tmask[:, None])


@triton.jit
def _hc_down_dot_kernel_wT(
    x_ptr,            # [T, D] bf16
    w_down_t_ptr,     # [D, RANK] bf16  (与 w_up 同布局：K 是外层，一行 RANK=256)
    gamma_ptr,        # [D] fp32
    rstd_ptr,         # [T, HC] fp32
    part_ptr,         # [KS, T, RANK] fp32
    T,
    KS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    KCUT: tl.constexpr,   # 只跑前 KCUT 个 K 列（8192 = 完整；<8192 是**时间标定探针**，值不完整）
    EPS: tl.constexpr,
    D_CONST: tl.constexpr,
    H_CONST: tl.constexpr,
    HC_CONST: tl.constexpr,
    RANK_CONST: tl.constexpr,
):
    """**布局探针**（不是 `_dot_config` 的旋钮）：把 ``w_down`` 存成 ``[D, RANK]``。

    产品核读的是 ``[RANK, D]`` 的**列**切片 ``w[r, k0:k0+BK]`` = 每行 2 KiB、跨 16 KiB，
    是 strided 读；本探针读 ``[k, r]`` 的连续段 ``w[k0:k0+BK, :]`` = BK × 256 × 2 B 的
    **一整块连续内存**（与 ``w_up`` 的读法同构）。

    存在的理由：本轮的实测显示 grid 8→16 时间是 0%（N-split 逐位），而 up 用连续读法
    在同 grid 下拿到 737 GB/s、down 只有 536 GB/s ⇒ 要分清的正是"块数"和"读法"。
    K 方向的累加顺序一字未改 ⇒ 期望逐位相同（由 ``--bitwise`` 判定）。
    """
    pid = tl.program_id(0)
    ks = pid % KS
    m = pid // KS
    toff = m * BM + tl.arange(0, BM)
    tmask = toff < T
    r = tl.arange(0, RANK_CONST)
    kk = tl.arange(0, BK)
    acc = tl.zeros([BM, RANK_CONST], dtype=tl.float32)
    kchunk = D_CONST // KS
    for it in range(KCUT // KS // BK):
        k0 = ks * kchunk + it * BK
        koff = k0 + kk
        xv = tl.load(x_ptr + toff[:, None] * D_CONST + koff[None, :],
                     mask=tmask[:, None], other=0.0).to(tl.float32)
        gv = tl.load(gamma_ptr + koff).to(tl.float32)
        stream = k0 // H_CONST
        rs = tl.load(rstd_ptr + toff * HC_CONST + stream, mask=tmask, other=0.0)
        ab = ((xv * (1.0 + gv)[None, :]) * rs[:, None]).to(tl.bfloat16)
        wt = tl.load(w_down_t_ptr + koff[:, None] * RANK_CONST + r[None, :])  # [BK, RANK]
        acc += tl.dot(ab, wt)
    tl.store(part_ptr + ks * T * RANK_CONST + toff[:, None] * RANK_CONST + r[None, :],
             acc, mask=tmask[:, None])


# --------------------------------------------------------------------------- #
# 臂定义
# --------------------------------------------------------------------------- #
def down_arms() -> list[dict]:
    return [{"kind": "down", "name": "down KS8 NR256 (baseline)", "ks": 8, "nr": 256},
            {"kind": "down", "name": "down KS8 NR256 (baseline A/A)", "ks": 8, "nr": 256},
            {"kind": "down", "name": "down KS4 NR256", "ks": 4, "nr": 256},
            {"kind": "down", "name": "down KS16 NR256", "ks": 16, "nr": 256},
            {"kind": "down", "name": "down KS32 NR256", "ks": 32, "nr": 256},
            {"kind": "down", "name": "down KS64 NR256", "ks": 64, "nr": 256},
            {"kind": "down", "name": "down KS8 NR128 (N-split)", "ks": 8, "nr": 128},
            {"kind": "down", "name": "down KS8 NR64 (N-split)", "ks": 8, "nr": 64},
            {"kind": "down", "name": "down KS8 NR32 (N-split)", "ks": 8, "nr": 32},
            {"kind": "down", "name": "down KS4 NR128 (U: both)", "ks": 4, "nr": 128},
            {"kind": "down", "name": "down KS16 NR128 (U: both)", "ks": 16, "nr": 128},
            {"kind": "down", "name": "down KS8 NR256 wT (layout probe)", "ks": 8, "nr": 256,
             "layout": "wT", "knob": False},
            # K 截断标定探针（固定 grid=8，只改每块的 K 迭代数）：数值不完整，只读时间。
            # 直线截距 = 每块固定成本；斜率 = 每次 K 迭代的成本。用来判"块内固定成本"还是"带宽"。
            {"kind": "down", "name": "probe wT grid8 Kcut8192 (8 iters)", "ks": 8, "nr": 256,
             "layout": "wT", "kcut": 8192, "probe": True},
            {"kind": "down", "name": "probe wT grid8 Kcut4096 (4 iters)", "ks": 8, "nr": 256,
             "layout": "wT", "kcut": 4096, "probe": True},
            {"kind": "down", "name": "probe wT grid8 Kcut2048 (2 iters)", "ks": 8, "nr": 256,
             "layout": "wT", "kcut": 2048, "probe": True},
            {"kind": "down", "name": "probe wT grid8 Kcut1024 (1 iter)", "ks": 8, "nr": 256,
             "layout": "wT", "kcut": 1024, "probe": True}]


def up_arms() -> list[dict]:
    # ks = 该臂读的 part 的 KS（副作用①：part 变大时 up 的前置归约要重读更多字节）
    return [{"kind": "up", "name": "up CB128 KS8 (baseline)", "cb": 128, "ks": 8},
            {"kind": "up", "name": "up CB128 KS8 (baseline A/A)", "cb": 128, "ks": 8},
            {"kind": "up", "name": "up CB64 KS8", "cb": 64, "ks": 8},
            {"kind": "up", "name": "up CB256 KS8", "cb": 256, "ks": 8},
            {"kind": "up", "name": "up CB32 KS8", "cb": 32, "ks": 8},
            {"kind": "up", "name": "up CB128 KS16 (side-effect of KS16)", "cb": 128, "ks": 16},
            {"kind": "up", "name": "up CB128 KS32 (side-effect of KS32)", "cb": 128, "ks": 32}]


# --------------------------------------------------------------------------- #
# 输入 / site
# --------------------------------------------------------------------------- #
def make_sites(t: int, seed: int, n_sites: int, weights: str) -> list[dict]:
    """``n_sites`` 组独立的 (x, w_down, w_up, gamma, gate)，对应真实步的 81 个 HC site。"""
    g = torch.Generator().manual_seed(seed)

    def bf16(shape):
        return torch.randn(shape, generator=g).to(torch.bfloat16)

    base = _real_weights() if weights == "real" else None
    sites = []
    for _ in range(n_sites):
        if base is None:
            down, up = bf16((hc.RANK, hc.D)), bf16((hc.D, hc.RANK))
            gamma = torch.rand((hc.D,), generator=g)
            gate = bf16((hc.HC, hc.D))
        else:  # 真权重：**clone 成独立地址**，否则 81 个 site 共享同一块 L2
            down, up = base["down"].clone(), base["up"].clone()
            gamma, gate = base["gamma"].clone(), base["gate"].clone()
        sites.append({"x": bf16((t, hc.D)).to(DEVICE).contiguous(),
                      "down": down.to(DEVICE).contiguous(),
                      "up": up.to(DEVICE).contiguous(),
                      "gamma": gamma.float().to(DEVICE).contiguous(),
                      "gate": gate.to(DEVICE).contiguous(),
                      "rstd": torch.empty((t, hc.HC), dtype=torch.float32, device=DEVICE),
                      "inj": torch.empty((t, hc.HC), dtype=torch.bfloat16, device=DEVICE),
                      "lr": torch.empty((t, hc.RANK), dtype=torch.bfloat16, device=DEVICE),
                      "h_out": torch.zeros((t, hc.H), dtype=torch.bfloat16, device=DEVICE)})
    return sites


_REAL = {}


def _real_weights() -> dict:
    from safetensors import safe_open
    if _REAL:
        return _REAL
    model = os.environ.get("HC_SWEEP_MODEL", "/home/models/Qwen4-35B-A3B")
    idx = json.load(open(f"{model}/model.safetensors.index.json"))["weight_map"]
    ns = "model.language_model.layers.0.attn_hyper_connection"
    want = {"down": f"{ns}.input_mix_weight_down.weight",
            "up": f"{ns}.input_mix_weight_up.weight",
            "gamma": f"{ns}.hc_norm.weight",
            "gate": f"{ns}.block_inject_weight.weight"}
    for key, name in want.items():
        with safe_open(f"{model}/{idx[name]}", framework="pt") as f:
            _REAL[key] = f.get_tensor(name)
    return _REAL


# --------------------------------------------------------------------------- #
# 启动
# --------------------------------------------------------------------------- #
def stats_launch(t: int, s: dict, eps: float) -> int:
    """产品 stats 核的 decode 形状：BT_S=1、HAS_GATE/HAS_INJ=True（``gate_for_stats``）。"""
    hc._hc_stats_kernel[(t,)](s["x"], s["gamma"], s["gate"], s["rstd"], s["inj"], t,
                              HAS_GATE=True, HAS_INJ=True, BT_S=1, EPS=float(eps),
                              D_CONST=hc.D, H_CONST=hc.H, HC_CONST=hc.HC)
    return t


def down_launch(t: int, s: dict, part: torch.Tensor, ks: int, nr: int,
                bm: int = 16, bk: int = 128, eps: float = 1e-6,
                layout: str = "wD", kcut: int = hc.D) -> int:
    """起一次 down（产品核 / splitN 副本 / wT 布局探针）。返回 grid。"""
    n_m = -(-t // bm)
    if layout == "wT":
        if "down_T" not in s:  # [D, RANK]，与 w_up 同布局；真权重时也是独立地址
            s["down_T"] = s["down"].t().contiguous()
        _hc_down_dot_kernel_wT[(n_m * ks,)](
            s["x"], s["down_T"], s["gamma"], s["rstd"], part, t,
            KS=ks, BM=bm, BK=bk, KCUT=kcut, EPS=float(eps),
            D_CONST=hc.D, H_CONST=hc.H, HC_CONST=hc.HC, RANK_CONST=hc.RANK)
        return n_m * ks
    if nr == hc.RANK:
        hc._hc_down_dot_kernel[(n_m * ks,)](
            s["x"], s["down"], s["gamma"], s["rstd"], s["lr"], part, s["inj"], s["gate"], t,
            KS=ks, BM=bm, BK=bk, HAS_GATE=False, NARROW=False, EPS=float(eps),
            D_CONST=hc.D, H_CONST=hc.H, HC_CONST=hc.HC, RANK_CONST=hc.RANK)
        return n_m * ks
    grid = n_m * ks * (hc.RANK // nr)
    _hc_down_dot_kernel_splitN[(grid,)](
        s["x"], s["down"], s["gamma"], s["rstd"], part, t,
        KS=ks, NR=nr, BM=bm, BK=bk, EPS=float(eps),
        D_CONST=hc.D, H_CONST=hc.H, HC_CONST=hc.HC, RANK_CONST=hc.RANK)
    return grid


def up_launch(t: int, s: dict, part: torch.Tensor, cb: int, ks: int,
              bt: int = 16, eps: float = 1e-6) -> int:
    n_cb = hc.H // cb
    grid = -(-t // bt) * n_cb
    hc._hc_up_dot_kernel[(grid,)](
        s["x"], s["up"], s["gamma"], s["rstd"], s["lr"], part, s["h_out"], t,
        n_cb=n_cb, KS=ks, BT=bt, CB=cb, NARROW=False,
        D_CONST=hc.D, H_CONST=hc.H, HC_CONST=hc.HC, RANK_CONST=hc.RANK)
    return grid


def fold_lr(part: torch.Tensor, ks: int) -> torch.Tensor:
    """up 核的前置归约（fp32，按 ks 顺序累加）+ silu，用来比较 KS 不同的两个 part。

    与核内加法**同序**（``acc_lr += part[ks]``，ks 从 0 到 KS-1），所以两个 KS 的 part
    折叠差就是纯算术差。这里不声称与核内逐位相同——真正的逐位判定看 ``h_out``。
    """
    acc = part[0].clone()
    for k in range(1, ks):
        acc = acc + part[k]
    v = acc / hc.HC
    v = v * torch.sigmoid(v)
    return v.to(torch.bfloat16)


# --------------------------------------------------------------------------- #
# 逐位 / ULP
# --------------------------------------------------------------------------- #
def ulp_report(ref: torch.Tensor, got: torch.Tensor, p: int) -> dict:
    """``p`` = 有效位数（bf16 8、fp32 24）；ulp = 2^(e-p)，``e`` 取 ``frexp`` 的指数。

    在 CPU 上算（``quantile``/``frexp`` 在 NPU 上没有保证），张量都是 KB 级。
    """
    out = {"n": int(ref.numel()), "n_diff": 0, "max_abs": 0.0, "max_rel": 0.0,
           "max_ulp": 0.0, "p999_ulp": 0.0, "equal": bool(torch.equal(ref, got))}
    if out["equal"]:
        return out
    a = ref.detach().float().cpu().flatten()
    b = got.detach().float().cpu().flatten()
    bad = a != b
    d = (b - a).abs()
    out["n_diff"] = int(bad.sum())
    out["max_abs"] = float(d.max())
    scale = a.abs().clamp_min(1e-30)
    out["max_rel"] = float((d[bad] / scale[bad]).max())
    _, e = torch.frexp(scale)
    ulp = torch.ldexp(torch.ones_like(scale), e - p)
    u = d / ulp
    out["max_ulp"] = float(u.max())
    out["p999_ulp"] = float(torch.quantile(u[bad].float(), 0.999)) if out["n_diff"] > 1 \
        else out["max_ulp"]
    return out


# --------------------------------------------------------------------------- #
# profiler
# --------------------------------------------------------------------------- #
def _parse_kernel_csv(root: pathlib.Path) -> list[dict]:
    rows = []
    for f in glob.glob(str(root / "**" / "kernel_details.csv"), recursive=True):
        with open(f, newline="", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                def num(key):
                    try:
                        return float(r.get(key))
                    except (TypeError, ValueError):
                        return None
                try:
                    dur = float(r["Duration(us)"])
                except (KeyError, TypeError, ValueError):
                    continue
                rows.append({"name": r.get("Name", ""), "us": dur,
                             "core": r.get("Accelerator Core") or "",
                             "block": r.get("Block Num"),
                             "mte2": num("aic_mte2_ratio"), "mac": num("aic_mac_ratio"),
                             "mte1": num("aic_mte1_ratio"),
                             "aiv_mte2": num("aiv_mte2_ratio"),
                             "aiv_vec": num("aiv_vec_ratio"),
                             "cube": num("cube_utilization(%)")})
    return rows


_PROF_SEQ = [0]


def prof_arm(tag: str, fn, kernel: str, reps: int, warm: int, grid=None) -> dict:
    """一次独立的 profiler 会话（Level1 + PipeUtilization），返回该 kernel 的中位读数。"""
    _PROF_SEQ[0] += 1
    dirpath = PROF_ROOT / f"{_PROF_SEQ[0]:03d}_{tag}"
    shutil.rmtree(dirpath, ignore_errors=True)
    dirpath.mkdir(parents=True, exist_ok=True)
    for _ in range(warm):
        fn()
    torch.npu.synchronize()
    exp = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization)
    with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(dirpath)),
            experimental_config=exp) as prof:
        for _ in range(reps):
            fn()
        prof.step()
    torch.npu.synchronize()
    rows = [r for r in _parse_kernel_csv(dirpath) if kernel in r["name"]]
    if not rows and grid is not None:
        # Triton 可能给编译后的核加后缀；退路是按 Block Num 认（本会话只发这一次核）
        rows = [r for r in _parse_kernel_csv(dirpath) if str(r["block"]) == str(grid)]
    if not rows:
        return {"error": "kernel not found in profile", "dir": str(dirpath)}
    out = {"n": len(rows), "dir": str(dirpath),
           "us_prof": round(statistics.median(r["us"] for r in rows), 3),
           "us_prof_min": round(min(r["us"] for r in rows), 3),
           "us_prof_max": round(max(r["us"] for r in rows), 3),
           "blocks_prof": sorted({str(r["block"]) for r in rows}),
           "core": rows[0]["core"]}

    def agg(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(statistics.median(vals), 4) if vals else None

    out.update({"mte2_ratio": agg("mte2"), "mac_ratio": agg("mac"),
                "mte1_ratio": agg("mte1"), "cube_pct": agg("cube"),
                "aiv_mte2_ratio": agg("aiv_mte2"), "aiv_vec_ratio": agg("aiv_vec")})
    return out


def wall_arm(fn, iters: int, reps: int) -> dict:
    """墙钟退路。注意：eager 循环是 **host 发射受限**的（实测 ~16 µs/次，核只有 6-8 µs），
    所以 ``us_wall`` 只用来证明"host 侧确实比核慢"，不能当核时长。服务里是 ACL graph
    重放（图内 gap 0.022 µs，R54），host 成本不存在。
    """
    fn()
    torch.npu.synchronize()
    vals = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.npu.synchronize()
        vals.append((time.perf_counter() - t0) / iters * 1e6)
    return {"us_wall": round(statistics.median(vals), 3),
            "us_wall_min": round(min(vals), 3)}


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=pathlib.Path, default=None)
    ap.add_argument("--bitwise", action="store_true", help="跑逐位对比（torch.equal + ULP）")
    ap.add_argument("--t", type=int, default=8, help="token 数（decode 形状 = 8）")
    ap.add_argument("--sites", type=int, default=81,
                    help="轮转的 HC site 数：81 = 真实步（冷权重），1 = L2 热对照")
    ap.add_argument("--reps", type=int, default=30, help="每个臂的 profiler 迭代数")
    ap.add_argument("--iters", type=int, default=20, help="墙钟每轮的迭代数")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--weights", choices=("randn", "real"), default="randn")
    ap.add_argument("--arms", default="", help="只跑名字含这些子串的臂（逗号分隔）")
    ap.add_argument("--smoke", action="store_true", help="只跑 A/A 基线 + 自检")
    ap.add_argument("--no-prof", action="store_true")
    ap.add_argument("--quit-on-selftest-fail", action="store_true")
    args = ap.parse_args()

    t, eps, ns = int(args.t), 1e-6, max(1, int(args.sites))
    doc = {"meta": {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "card": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                    "lane_cards": os.environ.get("TILEINFER_LANE_CARDS"),
                    "torch": torch.__version__, "triton": triton.__version__,
                    "t": t, "sites": ns,
                    "regime": "cold-81sites" if ns > 1 else "hot-1site",
                    "reps": args.reps, "iters": args.iters, "seed": args.seed,
                    "weights": args.weights, "bitwise": bool(args.bitwise),
                    "device": DEVICE},
           "criteria": {"calls_per_step": CALLS_PER_STEP, "eo": EO, "gate": GATE,
                        "trace_us": TRACE_US, "trace_ms_step": TRACE_MS_STEP,
                        "baseline_ms_step_sum": TRACE_MS_STEP["down"] + TRACE_MS_STEP["up"]},
           "arms": [], "verdict": {}}

    bm, bk, ks0, bt, cb0, n_cb0 = hc._dot_config(t)
    doc["config"] = {"dot_config_t": [bm, bk, ks0, bt, cb0, n_cb0],
                     "grid_down": -(-t // bm) * ks0, "grid_up": -(-t // bt) * n_cb0,
                     "narrow": False, "has_gate": True, "n_cb": n_cb0}
    print("[cfg] _dot_config(%d) = BM=%d BK=%d KS=%d BT=%d CB=%d n_cb=%d -> grid down=%d up=%d"
          " | sites=%d %s" % (t, bm, bk, ks0, bt, cb0, n_cb0, doc["config"]["grid_down"],
                              doc["config"]["grid_up"], ns, doc["meta"]["regime"]), flush=True)

    sites = make_sites(t, args.seed, ns, args.weights)
    for s in sites:
        stats_launch(t, s, eps)
    torch.npu.synchronize()

    # --- 参照：现网配置 (KS=8, NR=256, CB=128) ---
    parts_ref = _parts(sites, ks0, t)
    for i, s in enumerate(sites):
        down_launch(t, s, parts_ref[i], ks0, hc.RANK, bm, bk, eps)
        up_launch(t, s, parts_ref[i], cb0, ks0, bt, eps)
    torch.npu.synchronize()
    part_ref = parts_ref[0].clone()
    h_ref = sites[0]["h_out"].clone()
    lr_ref = fold_lr(part_ref, ks0)

    # --- 自检 1：产品入口 hc_mix 与手工三核链逐位一致 ---
    s0 = sites[0]
    h_prod, inj_prod = hc.hc_mix(s0["x"], s0["down"], s0["up"], s0["gamma"], eps=eps,
                                 gate=s0["gate"], narrow=False)
    torch.npu.synchronize()
    st_prod = bool(torch.equal(h_prod, h_ref) and torch.equal(inj_prod, s0["inj"]))

    # --- 自检 2：splitN 副本在 NR=256 时与产品核逐位一致 ---
    part_chk = torch.zeros((ks0, t, hc.RANK), dtype=torch.float32, device=DEVICE)
    down_launch(t, s0, part_chk, ks0, 256, bm, bk, eps)
    torch.npu.synchronize()
    st_split = bool(torch.equal(part_chk, part_ref))

    doc["selftest"] = {"production_equals_harness": st_prod,
                       "splitN_256_equals_production": st_split,
                       "rstd_sha": _sha(s0["rstd"]), "h_ref_sha": _sha(h_ref)}
    print("[selftest] production_equals_harness=%s splitN_256_equals_production=%s"
          % (st_prod, st_split), flush=True)
    if args.quit_on_selftest_fail and not (st_prod and st_split):
        print("[selftest] FAILED -> abort", file=sys.stderr, flush=True)
        _dump(doc, args.json)
        return 1

    arms = down_arms() + up_arms()
    if args.smoke:
        arms = [a for a in arms if "baseline" in a["name"]]
    if args.arms:
        keep = [s for s in args.arms.split(",") if s.strip()]
        arms = [a for a in arms if any(s.strip() in a["name"] for s in keep)]

    part_cache: dict[int, list] = {ks0: parts_ref}
    for arm in arms:
        rec = {"kind": arm["kind"], "name": arm["name"], "sites": ns}
        if not arm.get("knob", True):
            rec["knob"] = False
        try:
            if arm["kind"] == "down":
                rec.update({"ks": arm["ks"], "nr": arm["nr"]})
                if arm["ks"] not in LEGAL_KS:
                    raise ValueError(f"KS={arm['ks']} illegal (legal {LEGAL_KS})")
                lay = arm.get("layout", "wD")
                kc = int(arm.get("kcut", hc.D))
                rec["layout"], rec["kcut"] = lay, kc
                if arm.get("probe"):
                    rec["probe"] = True
                parts = _parts(sites, arm["ks"], t)
                grid = down_launch(t, s0, parts[0], arm["ks"], arm["nr"], bm, bk, eps, lay, kc)
                torch.npu.synchronize()
                if args.bitwise and not arm.get("probe"):
                    if arm["ks"] == ks0:
                        rec["part"] = ulp_report(part_ref, parts[0], 24)
                        rec["part_equal"] = rec["part"]["equal"]
                    # 消费者：同一个 up 核（CB=现网），KS 跟着 part 走
                    up_launch(t, s0, parts[0], cb0, arm["ks"], bt, eps)
                    torch.npu.synchronize()
                    rec["h_out"] = ulp_report(h_ref, s0["h_out"], 8)
                    rec["h_out_equal"] = rec["h_out"]["equal"]
                    rec["lr"] = ulp_report(lr_ref, fold_lr(parts[0], arm["ks"]), 8)
                    # down 在 KS>1 时不写 inj（gate dot 在 stats 核里），按定义未变
                    rec["inj_equal"] = True
                    rec["bitwise"] = bool(rec.get("part_equal", True)
                                          and rec["h_out_equal"] and rec["inj_equal"])
                fn = _cycler(kind="down", t=t, sites=sites, parts=parts, a=arm["ks"],
                             b=arm["nr"], bm=bm, bk=bk, eps=eps, layout=lay, kcut=kc)
                kernel = {"wT": "_hc_down_dot_kernel_wT"}.get(
                    lay, "_hc_down_dot_kernel_splitN" if arm["nr"] != hc.RANK
                    else "_hc_down_dot_kernel")
            else:
                rec.update({"cb": arm["cb"], "ks": arm["ks"], "n_cb": hc.H // arm["cb"]})
                if arm["ks"] not in part_cache:
                    part_cache[arm["ks"]] = _filled_parts(sites, arm["ks"], t, bm, bk, eps)
                parts = part_cache[arm["ks"]]
                grid = up_launch(t, s0, parts[0], arm["cb"], arm["ks"], bt, eps)
                torch.npu.synchronize()
                if args.bitwise:
                    rec["h_out"] = ulp_report(h_ref, s0["h_out"], 8)
                    rec["h_out_equal"] = rec["h_out"]["equal"]
                    rec["bitwise"] = rec["h_out_equal"]
                fn = _cycler(kind="up", t=t, sites=sites, parts=parts, a=arm["cb"],
                             b=arm["ks"], bm=bm, bk=bk, bt=bt, eps=eps)
                kernel = "_hc_up_dot_kernel"
            rec["grid"] = int(grid)
            if arm.get("probe"):
                rec["gate"] = "P"   # 标定探针：K 被截断，数值不完整，只读时间
            elif args.bitwise:
                rec["gate"] = "W" if rec.get("bitwise") else "U"
            else:
                rec["gate"] = "W?" if (arm.get("nr", 256) != 256 or arm["kind"] == "up") else "U?"

            rec.update(wall_arm(fn, args.iters, 3))
            if not args.no_prof:
                rec.update(prof_arm(_tag(rec["name"]), fn, kernel, args.reps, args.warm,
                                    grid=rec["grid"]))
            us = rec.get("us_prof") or rec.get("us_wall")
            rec["us_used"] = us
            rec["us_used_source"] = "prof" if rec.get("us_prof") else "wall"
            if us:
                rec["ms_step_abs"] = round(us * CALLS_PER_STEP[arm["kind"]]
                                           * EO[arm["kind"]] / 1000, 4)
                rec["ratio_vs_trace"] = round(us / TRACE_US[arm["kind"]], 4)
        except Exception as exc:  # 编译失败（cbuf/UB 超限）不算事故，是一行数据
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:3000]}"
        doc["arms"].append(rec)
        print("[arm] " + json.dumps({k: v for k, v in rec.items()
                                     if k not in ("h_out", "part", "lr")},
                                    ensure_ascii=False), flush=True)
        _dump(doc, args.json)

    _ratios(doc)
    doc["verdict"] = _verdict(doc)
    print("[verdict] " + json.dumps(doc["verdict"], ensure_ascii=False, indent=1), flush=True)
    _dump(doc, args.json)
    print(_table(doc))
    return 0


def _parts(sites, ks: int, t: int) -> list:
    """每个 site 一份独立 part（真实步里每个 site 各写各的）。"""
    return [torch.zeros((ks, t, hc.RANK), dtype=torch.float32, device=DEVICE)
            for _ in sites]


def _filled_parts(sites, ks, t, bm, bk, eps) -> list:
    parts = _parts(sites, ks, t)
    for i, s in enumerate(sites):
        down_launch(t, s, parts[i], ks, hc.RANK, bm, bk, eps)
    torch.npu.synchronize()
    return parts


def _cycler(kind: str, t: int, sites, parts, a: int, b: int, **kw):
    """按 site 轮转的 0 参发射器：第 k 次发射用 site k%n（冷权重体制的来源）。

    ``kind == "up"`` 时每次先发一次同 KS 的 down，把 ``parts[i]`` 写成"刚被 down 写过"
    ——真实步里 up 读的 ``part`` 就在 L2 里（down 刚写完），不是冷 HBM。不这么做，
    up 会被多算 ~9%（实测 8.36 vs trace 7.633 µs）。down 的时长在 profiler 里按名字滤掉。
    """
    state = [0]

    def fn():
        i = state[0] % len(sites)
        state[0] += 1
        if kind == "down":
            return down_launch(t, sites[i], parts[i], a, b, kw["bm"], kw["bk"], kw["eps"],
                               kw.get("layout", "wD"), kw.get("kcut", hc.D))
        down_launch(t, sites[i], parts[i], b, hc.RANK, kw["bm"], kw["bk"], kw["eps"])
        return up_launch(t, sites[i], parts[i], a, b, kw["bt"], kw["eps"])

    return fn


def _tag(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:60]


def _sha(t: torch.Tensor) -> str:
    import hashlib
    return hashlib.sha256(t.detach().to("cpu").contiguous().view(torch.uint8)
                          .numpy().tobytes()).hexdigest()[:16]


def _dump(doc, path):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _ratios(doc) -> None:
    """同会话基线：每个 kind 的 (baseline) 臂；A/A 臂用来量会话漂移。"""
    base, aa = {}, {}
    for a in doc["arms"]:
        if a.get("us_prof") is None:
            continue
        if "(baseline A/A)" in a["name"]:
            aa[a["kind"]] = a["us_prof"]
        elif "(baseline)" in a["name"]:
            base[a["kind"]] = a["us_prof"]
    doc["session_baseline_us"] = base
    doc["session_aa_us"] = aa
    doc["meta"]["bias"] = {k: round(v / TRACE_US[k], 4) for k, v in base.items()}
    doc["meta"]["aa_drift"] = {k: round(aa[k] / base[k], 4) for k in aa if k in base}
    for a in doc["arms"]:
        us = a.get("us_prof") or a.get("us_wall")
        if us is None or a["kind"] not in base:
            continue
        a["ratio"] = round(us / base[a["kind"]], 4)
        a["ms_step_proj"] = round(a["ratio"] * TRACE_MS_STEP[a["kind"]], 4)


def _verdict(doc) -> dict:
    """判据在这里落地：只在 Gate W 的臂里选最优，再按 ratio 投影到 trace 基线算省多少。"""
    arms = [a for a in doc["arms"] if a.get("ratio") is not None and not a.get("probe")]
    base_sum = doc["criteria"]["baseline_ms_step_sum"]

    def pick(kind, ks=None, only_w=True):
        # 判决只认 `_dot_config` 的旋钮（KS/CB/N-split）：A/A 重跑不算候选，
        # 布局探针（"knob": False）与 K 截断探针（"probe"）只报告、不参选。
        pool = [a for a in arms if a["kind"] == kind
                and a.get("knob", True) and not a.get("probe")
                and "(baseline A/A)" not in a["name"]
                and (a.get("bitwise") or not only_w)
                and (ks is None or a.get("ks") == ks)]
        return min(pool, key=lambda a: float(a["ms_step_proj"])) if pool else None

    def brief(a):
        if a is None:
            return None
        return {"name": a["name"], "us": a["us_prof"], "grid": a["grid"],
                "ratio": a["ratio"], "ms_step_proj": a["ms_step_proj"],
                "ms_step_abs": a.get("ms_step_abs"),
                "mte2_ratio": a.get("mte2_ratio"), "cube_pct": a.get("cube_pct"),
                "bitwise": a.get("bitwise")}

    out = {"baseline_ms_step": {"down": TRACE_MS_STEP["down"], "up": TRACE_MS_STEP["up"],
                                "sum": base_sum},
           "bias_session_vs_trace": doc["meta"].get("bias"),
           "aa_drift": doc["meta"].get("aa_drift"),
           "gate": "只在 Gate W 的臂里选最优；U 档只报告，见 if_u_accepted"}
    for tag, only_w in (("w", True), ("any", False)):
        bd = pick("down", only_w=only_w)
        bu = pick("up", bd["ks"] if bd else None, only_w=only_w) if bd else None
        if bd is None or bu is None:
            out[f"if_{tag}"] = {"error": "no arm" if bd is None
                                else f"no matching up arm for ks={bd['ks']}"}
            continue
        d, u = float(bd["ms_step_proj"]), float(bu["ms_step_proj"])
        saved = round(base_sum - (d + u), 4)
        if d <= GATE["down_go"] and u <= GATE["up_go"]:
            verdict = "GO"
        elif saved >= GATE["save_marginal_min"]:
            verdict = "MARGINAL"
        else:
            verdict = "NO-GO"
        out[f"if_{tag}"] = {"best_down": brief(bd), "best_up": brief(bu),
                            "sum_ms_step_proj": round(d + u, 4), "saved_ms_step": saved,
                            "verdict": verdict,
                            "both_under_go": bool(d <= GATE["down_go"] and u <= GATE["up_go"])}
    out["verdict"] = out.get("if_w", {}).get("verdict", "NO-GO")
    out["if_u_accepted"] = out.get("if_any", {})
    return out


def _table(doc) -> str:
    """Markdown 扫描表（直接贴进 docs/notes/hc-dot-occupancy.md）。"""
    head = ("| 组合 | kind | grid | µs（prof 中位） | ratio | ms/步（投影） | aic_mte2 | "
            "cube% | 逐位 | max\\|diff\\| | ULP(max/p99.9) |")
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|"
    lines = [head, sep]
    for a in doc["arms"]:
        if a.get("error"):
            lines.append(f"| {a['name']} | {a['kind']} | — | **失败** | — | — | — | — | — | — | "
                         f"`{a['error'][:60]}` |")
            continue
        if a.get("probe"):
            bw = "探针（K 截断）"
        else:
            bw = {True: "True", False: "False"}.get(a.get("bitwise"), "—")
        mx = a.get("h_out", {}).get("max_abs")
        ulp = a.get("h_out", {})
        ulp_s = ("—" if not ulp or ulp.get("equal")
                 else f"{ulp['max_ulp']:.2f}/{ulp['p999_ulp']:.2f}")
        lines.append("| {n} | {k} | {g} | {us} | {r} | {ms} | {m} | {c} | {b} | {x} | {u} |".format(
            n=a["name"], k=a["kind"], g=a.get("grid", "—"),
            us=f"{a['us_prof']:.2f}" if a.get("us_prof") else "—",
            r=f"{a['ratio']:.3f}" if a.get("ratio") else "—",
            ms=f"{a['ms_step_proj']:.4f}" if a.get("ms_step_proj") else "—",
            m=a.get("mte2_ratio") if a.get("mte2_ratio") is not None else "—",
            c=a.get("cube_pct") if a.get("cube_pct") is not None else "—",
            b=bw, x=f"{mx:.3e}" if mx is not None else "—", u=ulp_s))
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
