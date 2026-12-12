# Qwen4 HC — archived detail

这些是 HC 的原始记录/数据，入口已合并到 `docs/notes/qwen4-hc.md`。

| 路径 | 内容 |
|---|---|
| `qwen4-hc-detail.md` | phase0/phase1/phaseA/phaseB、mix 优化、MegaMHC、Triton 设计合并 |
| `qwen4-hc-zxs-env.md` | zxs 的 Qwen4 特性包/合并 campaign |
| `upstream-text_gated_residual/PROVENANCE.md` | 上游 kernel 来源 |
| `upstream-text_gated_residual/phaseB-working.patch` | Phase B 工作 patch |
| `data/*.json` | phase0/phases/ABBA/prompt 原始数据 |

有效代码不在归档里：

- `tileinfer/bridge/qwen4_hc.py`、`qwen4_hc_combine.py`、`qwen4_hc_combine_mix.py`、`qwen4_hc_stats_channel.py`
- `tileinfer/providers/capability/hc_mix.py`、`hc_combine.py`
- `tileinfer/models/qwen4_hc.py`
- `tests/test_qwen4_hc_combine_mix_device.py`

研究用/未采用的 `tools/qwen4_hc/hc_mix_opt.py`、`hc_combine_bridge.py`、`hc_dispatch.py`、
`bench_*`、`diag_*`、`reference.py`、`verify_dispatch.py`、`triton_hc/hc_mix.py` 已 ignore。
