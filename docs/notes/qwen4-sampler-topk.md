# Qwen4 sampler: partial top-k/top-p

## Problem

`vllm_ascend.worker.v2.sample.apply_top_k_top_p` calls
`torch_npu.npu_top_k_top_p`, which sorts all 248,320 logits per row. At
batch 24 this is about 0.92 ms per decode step. Qwen4 uses `top_k=20`,
`top_p=0.95`, so only the top candidates can survive.

## Change

Select `k_max + 128` candidates with `torch.topk`, keep all values tied with
the k-th one, apply top-p over those candidates, and delegate everything else
to the saved vendor function. Ties are ordered deterministically by descending
original index in the descending-value list.

The 128 extra slots bound the tie group that can be preserved. A tie group
larger than 128 can still differ from the vendor; this is the documented limit.
The switch is opt-in:

```text
TILEINFER_QWEN4_SAMPLER_TOPK=1
TILEINFER_DISABLE_QWEN4_SAMPLER_TOPK=1   # force vendor
```

## Correctness

CPU tests compare the finite set and values with vLLM's reference for random
float32 logits, `p=None`, and exact-tie logits. The device check additionally
covered `k=1/2/19/20/21/1024/V`, varying k/p, `p=1.0`, top-p-only, BF16,
non-contiguous input, and batch 7/8/24. All produced the same finite multiset
as the vendor; ties up to 64 values matched the vendor's k-th boundary set.

The fast path only runs for float32 contiguous 2-D logits, batch >= 8,
`max(k) + 128 <= 1024`, and when the host-side max top-k is available.

## Measurement

Microbench, B=24, V=248,320, k=20, p=0.95:

```text
vendor    925 us
partial   344 us
```

10-pair interleaved A/B, c24, 1024 input / 128 output, one server:

```text
throughput  745.37 -> 753.47 tok/s  (+1.09%, 95% CI +0.28% .. +1.90%)
TPOT         24.179 -> 23.615 ms    (-2.33%, 95% CI -3.57% .. -1.10%)
```

The TPOT gain is near the sampler's theoretical ceiling. End-to-end throughput
is diluted by prefill, queueing, and scheduling, so this remains a small
optimization rather than a primary serving change.


## Service-level comparison

Clean vendor `vllm-ascend` vs the same stack with only this TileInfer sampler
hook installed, 6 paired runs, c24, 1024 input / 128 output:

```text
throughput  736.01 -> 751.50 tok/s  (+2.10%, paired mean +1.89%, t=3.80)
TPOT         24.421 -> 23.914 ms    (-2.08%, paired mean -2.12%)
TTFT        839.87 -> 814.74 ms    (-3.00%, not significant)
```

The full TileInfer bridge on this checkpoint currently fails before serving
because its model adapter expects `input_mix_weight_down_block_inject.weight.2`
weights that the checkpoint does not contain; this comparison therefore uses
only the sampler hook, which is the change under review.
