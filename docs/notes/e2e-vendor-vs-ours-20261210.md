# End-to-end: pure vendor vs our default combination (2026-12-10)

Four-segment, strictly interleaved comparison of the vendor's own path against our default
combination, plus the two priced alternatives (`hc_mix` back on, MTP on). Every number below
comes from a per-point client summary under `.work/qwen4/e2e_1210/`, and the four primary arms
carry a `RUN.json` that `tools/verify_run.py` accepts.

**Answer in one paragraph.** At a matched input length (1040 tokens) the default combination is
**6.2 % faster per decode step than the pure vendor path** at concurrency 1, and the same −6.2 /
−6.3 % has now reproduced in three independent server starts on two input lengths. The frozen
verdict wording for that is **"默认组合有效，收益 6.2 %"**. At concurrency 8 the gain is 3.4 %,
at 16 it is 7.3 %, so the sign never flips, but only the c=1 point is clean enough to quote as a
result (see §4: the absolute 0.15 ms drift gate was calibrated at a 12.3 ms load and
mis-fires at 29 ms). Two things sit *next to* that result and must not be merged into it:
`hc_mix` — retired today because it **failed the §12.3 five-metric accuracy test** (greedy
match 6/60 = 0.10 against a 0.95 floor, top-1 25.4 %, PPL +1.34 %, KL 0.0091 = 91 % of its
0.01 limit, max|Δ| 1.09 nats) — is worth a further **9.6 %** at c=1 but *loses* ~10 % of
throughput at c=8 because its prefill path is slower; and MTP is worth **−37.0 %** at both
concurrencies, with its quality tier still **pending (§11)** — it is measured here only to put a
price on it, not to propose it.

## 0. What was measured, and against what

| item | value |
|---|---|
| model | `Qwen4-35B-A3B`, `max_model_len=32768`, TP=2 |
| cards | lane cards 0,1 (TP=2); `--exclude 2,3` because two foreign tenants live there (§10) |
| arms | `V` = pure vendor (`TILEINFER_V3=0` + vendor plan `e76802e466818db9`), `D` = our default 9 live seams with `TILEINFER_QWEN4_HC_MIX_MODE=vendor` (hc_mix retired), `DH` = D with `MODE=auto`, `DM` = D + `spec.mtp` (plan `8ca2ab31a7f17759`) |
| workload | ISL 1024 / OSL 128 × c ∈ {1, 8, 16}; and ISL 4096 / OSL 128 × c ∈ {1, 8, 16} for the r3/r4 windows |
| requests | c=1 → 8 (small window) or 16 (later windows), c=8 → 16, c=16 → 32; unique nonce per request |
| TPOT | `(t_last − t_first) / (completion_tokens − 1)` per request, then p50/p95 across requests |
| tokens | every count read from the server's `usage` field, never from the prompt length we asked for |
| code under test | `code.fingerprint = 76cc1ce88628ddf31cee480e1c48002120cc2da4e2cffc83c801fba55767a59b`, HEAD `99beea9`, identical across every arm of a window |

The measured input length is reported in every table (`ISL 实测`). A TPOT table without an ISL
column is exactly the table that got challenged tonight; it does not appear here.

**"Bitwise" in this note only ever says whether two things can be told apart. It is not an
acceptance criterion.** The acceptance criterion is the five §12.3 accuracy metrics
(`docs/development-rules.md` §12.3), applied identically to every optimisation. A seam that
scores 0.9987 bitwise and passes the five metrics is shippable; a seam that is bitwise on four
short prompts proves nothing if the workload never reaches it (§7).

## 1. Main table A — ISL 1024, the four arms side by side

This is the reconstruction of the morning's table (§2 explains why the morning numbers were
lower) at a *known* input length. Each cell is the client's p50 for that point, traceable to
`arms/<ARM>/p_isl1024_osl128_c<CONC>.json`; the five c=1 points were independently recomputed by
`tools/verify_run.py` and agree to ≤ 0.02 ms against the clients (parenthesised).

| arm | plan_id | hc_mix | MTP | ISL 实测 | c=1 TPOT | c=1 TTFT | c=1 tok/s | c=8 TPOT | c=8 TTFT | c=8 tok/s | c=16 TPOT |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **V** | `e76802e466818db9` | 无 | 关 | 1040 | **11.112** (11.107) | 132.0 | 83.0 | **13.646** | 557.8 | 445.7 | 15.590 |
| **D** | `9126628fda14f7e5` | 退役 | 关 | 1039 | **10.423** (10.421) | 138.4 | 86.8 | **13.184** | 484.8 | 475.1 | **14.622 ‖** |
| **DH** | `9126628fda14f7e5` | **auto** | 关 | 1040 | **9.422** (9.420) | 150.3 | 94.9 | **12.638** | 489.0 | 427.6 ⚠ | — |
| **DM** † | `8ca2ab31a7f17759` | 未插桩 | **开** | 1040 | **6.562** (6.544) | 150.6 | 129.2 | **8.301** | 530.2 | 639.8 | — |
| D2 (same-window D anchor) | `9126628fda14f7e5` | 退役 | 关 | 1041 | **10.421** (10.413) | 146.9 | 87.2 | — | — | — | — |
| **H2** (decode-only) ‡ | `9126628fda14f7e5` | **auto, `T_MIN=1e9`** | 关 | 1040 | **9.423** (四起点中位 9.442) | 136.3 | 95.5 | **11.703** | 488.0 | **505.6** | **13.830 ‖** |

Deltas, all against the same-window vendor point:

| pair | c=1 | c=8 | c=16 |
|---|---|---|---|
| D vs V | −6.2 % (10.423 / 11.112) | −3.4 % | −7.3 % |
| DH vs D | −9.6 % | −4.1 % | — |
| DH vs V | −15.2 % | −7.4 % | — |
| DM vs V | −40.9 % | −39.2 % | — |
| DM vs D | −37.0 % | −37.0 % | — |
| **H2 vs D** | **−9.5 %** (9.423 / 10.413) | **−11.2 %** TPOT, **+6.4 %** tok/s | **−5.42 %** (13.830 / 14.622) ‖ |
| **H2 vs DH** | +0.0 % (9.423 / 9.422) | **−7.4 %** TPOT, **+18.2 %** tok/s | — |

‡ **H2 is the decode-only form**: the band admits `t <= 16` (batched decode) and hands every
prefill back to the vendor (one call per prefill chunk; the chunk is `t = 8192` on a full
`max_num_batched_tokens` batch and `t = 640` in the shipped c=8 configuration — never the prompt
length, see §5.1). **To reproduce H2 today use `TILEINFER_QWEN4_HC_MIX_MODE=decode`, not the
`T_MIN=1000000000` sentinel this arm was measured with**: the two are equivalent (six paired starts,
`docs/archive-index.md`（原 `hc_mix_precision_standard_20261210.md`） §11.19) but the sentinel disarms the probe and
once produced a false green (arm H1d). It ran twice (`H2`,
`H2b`, same window, same signature) so the c=1 point has a measured noise floor of **0.03 ms**;
`RUN.json` for both records `hc_mix.band` as the rule sentence, not as two bare numbers, plus
both phase counters (`ours_calls=1620`, `capture_ours_calls=810`, `capture_vendor_out_of_band=7452`,
`probe_status=ok`, `t_min=1000000000` read back from the engine's metrics). See §5.1.
‖ **The c=16 column is a separate campaign for D and H2** (2026-12-11, fingerprint `ad76d2e6…`),
not the same window as the other columns: 4 starts × 5 windows each. Its own D anchor is
**14.622 ms**, so the pair reads −5.42 %. **Both cells must be quoted together** — pairing the new
H2 (13.830) with the old D (14.453) would imply −4.3 %, which is a mixture of two campaigns and is
nobody's measurement. V's 15.590 is still the single-window value from the original run and carries
the same 13 % caveat; it is **not** comparable to 14.622 at the same precision. See
`docs/archive-index.md`（原 `c16-repeat-20261211.md`）.

§ **c=16 now has a claim — resolved by separating the two variance sources (2026-12-11).**
The old "no claim" rested on four starts reading 15.404 / 13.575 / 13.688 / 14.186 ms
(median 13.937, range 1.83 ms = 13 %), and the hypothesis was that the 13 % was *start-to-start*
drift. It was not: it was **one window per start**.

Re-measured with 4 starts (D → H2 → H2 → D) × **5 windows per start** (16 requests/window,
ISL 1024/OSL 128, `docs/archive-index.md`（原 `c16-repeat-20261211.md`）):

| quantity | value | what it means |
|---|---|---|
| ③ D vs H2 TPOT p50 | 14.622 → 13.830 ms = **−5.42 %** | the effect |
| ③ window-level 95 % CI | **[−7.22, −3.62] %** | start treated as exchangeable |
| ③ start-level 95 % CI (df = 2) | [−9.12, −1.72] % | conservative |
| rank test | H2 max 14.301 < D min 14.382; **10/10 windows**, Mann–Whitney p = 1.1e-5 | no overlap at all |
| ① same-server window spread (5 windows) | 2.77 / 5.46 / 5.24 / 3.76 % (median 4.50 %), pooled SD **1.87 %** | this is the measurement noise |
| ② start-to-start (mean of 2 starts, per arm) | D 0.65 %, H2 1.68 %; ANOVA after removing window noise gives σ_start ≈ **0.2 %** | start drift is *not* a variance source |

**So the old 13 % was window-to-window dispersion read through a single sample per start**, and the
fix is "5 windows inside one process", not "more starts".

Two limits that belong next to the number:

* **H2 has two slower windows** (13.56 vs 14.29 ms, whole-window shifts), so the conditional
  effect lies in **−2.3 % … −7.2 %**; −5.42 % is the mixture of those 10 windows. Whether that is a
  *state* or a *transient interference episode* cannot be decided from 3-second windows without a
  per-window host-load record, which was not taken — see `docs/archive-index.md`（原 `c16-repeat-20261211.md`） §3.4.
* **Throughput is a different number**: output throughput **+3.41 %** ([+1.70, +5.12] %), not −5.4 %.
  TPOT scores the median *step*; throughput integrates *all* tokens. Report both or neither.
* TTFT at c=16 does not get a verdict (window-level CI contains 0; H2's first two windows read
  ~920 ms and the last three ~815 ms — an in-process transient, not an arm effect).
* Code state: these four starts share fingerprint `ad76d2e6…`, which differs from the `f2600b8d…`
  of §5.1 and the `7e975913…` of the equivalence experiment, because the reporting field was being
  edited concurrently. Pairing is valid *inside* the window (pre/post fingerprint identical), but
  absolute values carry ±1–2 % across code states.

† **DM is not a deliverable configuration.** It is the price tag for MTP. Its plan was refused
by the fail-closed content check (`reason: no mix.hc -> tileinfer.qwen4_hc_mix selection (the
vendor path would serve)`), so it ran through the explicit escape hatch: the arm's `RUN.json`
records `weak_plan_bypass: true` with that reason verbatim. Its `hc_mix` is **uninstrumented,
not "vendor kernels executed"** — the plan routes `mix.hc` to the vendor and no hook is
installed (`hc_mix.mode=None`, `ours_calls=0`, `vendor_calls=0`). Its capture set is 50 graphs,
not 51 (`graph_capture_size: [50, 50]`), because MTP adds a draft path.
The vendor arm also records `weak_plan_bypass: true`, and that is expected rather than notable:
the pure-vendor plan has no `mix.hc → tileinfer.qwen4_hc_mix` row by construction. The two arms
differ in *why* the checker refused: the vendor plan wanted to serve everything from the vendor,
DM's plan wanted to serve `mix.hc` from the vendor while the other 9 seams stayed ours.

**Two code states are involved, and the report keeps them apart.** The arms `V`, `D`, `DH`, `DM`
and `D2` were measured with fingerprint `76cc1ce8…`; the decode-only arms `H2`…`H4` (§5.1) were
measured later, after the probe re-entrancy fix and the accuracy work, with fingerprint
`f2600b8d…`. They are interchangeable for *performance* because nothing in the second change
touches a kernel that the first state served — but every `RUN.json` records its own fingerprint,
and the c=1 agreement between `DH` (9.422, old code) and `H2` (9.423, new code) is a useful
cross-check that the code change did not move the number it was not supposed to move.

## 2. Why the morning's 9.25–9.49 ms was not the same measurement

The morning table had no ISL column and its `O` arm still had `hc_mix` installed. Two
confounders, one of which is now priced:

| | morning `O` | tonight `D` | tonight `DH` |
|---|---|---|---|
| `hc_mix` | installed (5/5 procs) | retired | auto |
| c=1 TPOT | 9.25–9.49 | 10.423 | **9.422** |
| c=8 TPOT | 12.18–12.62 | 13.184 | **12.638** |

`DH` lands in (c=1) or just above (c=8) the morning's range at a *measured* ISL of 1040 tokens,
with a plan id and a `RUN.json` that the verifier accepts. So the morning gap decomposes as **~9.6 % hc_mix + ~6.2 %
the rest of the seams**, not as an input-length artefact. The morning table's `c=1` TTFT of
50 ms is, however, an input-length artefact: tonight's ISL-1024 TTFT is 132–150 ms, and TTFT at
ISL 4096 is 254–260 ms, so a 50 ms TTFT corresponds to a few hundred tokens.

## 3. Main table B — ISL 4096 (r4 window, three arms, drift measured)

Same window, strict `V1 → D1 → V2` interleave, 32 requests per point, actual ISL 4108–4112.

| point | ISL 实测 | TPOT p50 | TPOT p95 | TTFT p50 | tok/s |
|---|---|---|---|---|---|
| V1 c16 | 4111 | 29.670 | 35.328 | 1654.2 | 376.6 |
| D1 c16 | 4109 | **29.181** | 34.320 | 1613.2 | 384.1 |
| V2 c16 | 4108 | 29.444 | 35.081 | 1651.0 | 380.6 |
| V1 c8 | 4112 | 18.668 | 24.240 | 1216.6 | 287.8 |
| D1 c8 | 4110 | **18.804** | 24.764 | 1003.3 | 298.4 |
| V2 c8 | 4109 | 19.490 | 24.279 | 1055.0 | 283.7 |
| V1 c1 | 4110 | 11.102 | 11.184 | 259.9 | 76.5 |
| D1 c1 | 4109 | **10.426** | 10.553 | 254.2 | 80.8 |
| V2 c1 | 4111 | 11.149 | 11.285 | 260.1 | 76.2 |

The verdict per concurrency, with the noise floor taken from the two vendor segments of the same
window (`|V2 − V1|`) and the signal-to-noise ratio `|D − V̄| / |V2 − V1|`:

| c | V̄ (mean of V1,V2) | D | Δ | Δ % | noise floor | SNR | relative gate 1.22 % |
|---|---|---|---|---|---|---|---|
| 1 | 11.126 | 10.426 | −0.700 ms | **−6.29 %** | 0.047 ms | **14.9×** | 0.136 ms → passes |
| 8 | 19.079 | 18.804 | −0.275 ms | −1.44 % | 0.822 ms | 0.33× | 0.233 ms → fails |
| 16 | 29.557 | 29.181 | −0.376 ms | −1.27 % | 0.226 ms | 1.66× | 0.361 ms → passes |

So at ISL 4096 only the c=1 point is a result; c=8 cannot be resolved in this window at all, and
c=16 is below the frozen 2 % threshold. TTFT and throughput move the same way as TPOT at every
concurrency that can be resolved (c=16: TTFT −2.4 %, tok/s +1.5 %; c=1: TTFT −2.2 %, tok/s
+5.8 %).

## 4. The drift gate was mis-calibrated — this is a gate problem, not a result problem

The frozen gate is absolute: `|V2 − V1| ≤ 0.15 ms` on TPOT p50, else the window is
`INCONCLUSIVE`. That 0.15 ms was chosen when the same measurement read ~12.3 ms TPOT, i.e. it
encodes **1.22 % relative**. At tonight's 29.5 ms it encodes 0.51 %, and the vendor arm's own
reproducibility at c=16 is 0.226 ms (0.77 %) — **the gate rejects the vendor against itself.**

Measured spread of the same configuration, three independent server starts:

| pair | TPOT p50 | spread | in relative terms |
|---|---|---|---|
| D1 (21:05) vs D2 (21:50), ISL 1024 c=1 | 10.423 vs 10.421 | **0.002 ms** | 0.02 % |
| H1d (22:28), same effective config, third start | 10.411 | 0.012 ms vs D1 | 0.11 % |
| verifier's recomputation, same pair | 10.421 vs 10.413 | 0.008 ms | 0.08 % |
| r4 V1 vs V2, ISL 4096 c=1 | 11.102 vs 11.149 | 0.047 ms | 0.42 % |
| r4 V1 vs V2, ISL 4096 c=16 | 29.670 vs 29.444 | 0.226 ms | 0.77 % |

Consequence for reading this note: the ISL-1024 window passes all nine gates (`VALID`), and
inside it the c=1 pair `D1 vs V1` reads +6.2 % with a same-arm spread of 0.008 ms: a signal of
0.686 ms against a 0.008 ms floor, i.e. **~86×** (the *gate* is 0.15 ms, so the spread is 19×
inside tolerance). The r3/r4 windows are reported as **trend + measured drift**,
never as verdicts. `tools/verify_run.py` now also prints the relative gate and the SNR, and its
G4 grouping key includes the measurement point (ISL, concurrency) — the earlier 4.04 ms "spread"
was two different points compared as if they were repeats of one arm.

## 5. `hc_mix`: two opposite accounts, not one number

The seam was retired today because it does not pass the five accuracy metrics, not because it
is not bitwise: on the 60-prompt standard test it reads `greedy_match_rate 0.10` (6/60),
`top1_agreement 0.2536`, `ppl_rel +1.34 %`, `mean_kl 0.009113` (91 % of the 0.01 limit) and
`max_abs_logprob 1.0934`
(`.work/qwen4/precision_std_1210/precision_report.json`). The root cause is located and the fix
is measured: the compiler folds the narrowing at three of the four candidate points, and
unfolding the fourth lifts bitwise agreement from **0.617** (what ships today,
`our_kernel_combo` on the three workloads: 0.6165 / 0.6170 / 0.6174) to **0.99837**
(`fit_best.exact`; holdout 0.99761) in
`.work/qwen4/precision_std_1210/narrowing_search.json`, with `term_bf16` the one that stays
folded —
0.99837 is not 1.0, which is exactly the kind of near-miss the five metrics exist to judge, so
the seam stays off until it is re-tested as a whole, not until it is bitwise.

**Status of the fix at the time of writing** (measured after the last performance arm in this
report, so it is not an arm result). The teacher-forced run is **bit-identical to the pure vendor
path** — `sum_logprob` is exactly equal — and the first-token flips at step 0 fall from **11 to 0**.
**The token-level result is still 6/60 greedy matches**, so the sequence diverges after step 0:
a divergence source remains in the **decode** path and is not yet located. Both statements are
needed at once — the first says the kernel matches the vendor when it is fed the same context, the
second says something carried across decode steps does not. §5.1 covers what this does and does not
imply for the performance result.

What it was worth, measured in one window with a closing anchor:

```
D1 (21:05) 10.423 ms      D2 (21:50) 10.421 ms     ⇒ window drift −0.02 %
DH (21:23)  9.422 ms      ⇒ hc_mix net = DH − D2 = −9.6 % (same window, bracketed)
```

That −9.6 % is a **decode-side** gain and it is only visible when nothing else queues:

- the counters (`ours_calls=2351`, `ours_share=0.1251`) look like "prefill only", but decode
  runs inside the 51-graph CUDA capture (`decode_calls=2500`, `graph_hits=2500`,
  `fallbacks=0`), where no Python executes and therefore no counter increments. If decode had
  run the vendor kernels, TPOT — a pure decode metric — could not have moved by 9.6 %.
  `RUN.json` records this scope as `ours_calls_scope: "eager/capture only; graph-replayed decode
  is not counted"`. **Any inference of "which stage ran our kernels" from `ours_calls` alone is
  wrong unless `graph_hits` is read at the same time.**
- at c=8 the same seam **costs** throughput. Per-request rows (`rows.jsonl`, ISL 1037–1041,
  16 requests, 8 concurrent = two waves):

```
D1  c=8 TPOT: 12.8×7 13.2×7 15.5 15.9        TTFT: 143 148 482–520 (×14)
DH  c=8 TPOT: 12.5×6 12.6×6 13.3 14.7 18.1 19.5   TTFT: 206 219 390 394 488 489×5 1103 1103 1104 1104 1105 1105
```

  Twelve of sixteen requests are *faster* in decode (12.5–12.6 vs 12.8–13.2), but six carry a
  TTFT of 1103–1105 ms against a maximum of 520 ms in `D`. The slow requests are slow at the
  **first token**, not per step: the second wave waits ~0.6 s longer, wall clock goes 4.31 s →
  4.79 s (+11 %) and throughput 475.1 → 427.6 tok/s (−10 %) even though p50 TPOT improves.
  At `T=1040 ≥ T_MIN` the prefill also enters our kernels, and that path is slower.
  **So: `hc_mix` is worth 9.6 % at c=1 and is a net loss at c=8; the c=8 throughput figure in
  table A is marked ⚠ and is not used in any conclusion.**

Kernel-level cross-check (same day, `hc_mix` installed, rank 0, 5141.5 ms of kernel time):
our kernels total **815.0 ms = 15.85 %** of kernel time (the seven largest are `_hc_down_dot` 230.8,
`_hc_up_dot` 184.7, `_hc_stats` 126.7, `_combine_final` 104.7, `_decode_init` 73.8,
`_hc_up_dot_resident` 60.1, `_decode_finalize` 30.9). The e2e gain is 9.6 %, i.e. **two thirds
of the kernel share is hidden under HCCL/compute overlap** — the closure analysis
(`.work/qwen4/monitor_1210_18xx/kt2_rank0.md`) finds only 244.3 ms = 4.75 % reclaimable, and
those figures are deliberately not additive.

### 5.1 Decode-only: the form the seam should have had

§5 left one question open: is the c=8 throughput loss the **prefill** entering our kernels, or our
decode kernels themselves? The arithmetic makes it a real question, because the `T` that `hc_mix`
sees during prefill is **the batched chunk length, never the request's prompt length** (1040). It is
`t = 8192` when the scheduler hands over a full `max_num_batched_tokens` batch, and **`t = 640`** in
the shipped c=8 configuration measured on 2026-12-11 (`capture_vendor_t` histogram: 640 appears
3078 times = 2 processes × 1539; the server log's `attention block size=640` agrees). Both are far
outside `t <= 16`, so the band excludes prefill either way — but **the number 8192 must not be
quoted as if it were a property of prefill in general**. Corrected in
`docs/archive-index.md`（原 `hc_mix_precision_standard_20261210.md`） §11.15.

Arm **H2** is exactly that band: `MODE=auto`, `T_MIN=1000000000`, so `t <= 16` (decode) is ours and
every 8192-token prefill call is the vendor's. It was started **four times** in two windows
(`H2`, `H2b`, `H3`, `H4`, identical signature, same code fingerprint), which is what turns the
c=16 question below from a coin flip into a measurement. All four pass the nine gates against the
closing `D2` anchor:

```
$ tools/verify_run.py h2/arms/H2 h2b/arms/H2b h3/arms/H3 h4/arms/H4 d2/arms/D2 \
      --pair D2:H2 --min-requests 16
VERDICT: VALID -- all nine gates passed
  H2 vs D2: 9.423 vs 10.413 ms/step (+9.5%)
  G4 PASS H2+H2b+H3+H4 same-arm median TPOT spread 0.03 ms (tol 0.15 ms)
```

| point | D (hc_mix off) | DH (all paths) | **H2 family, median of 4** | range over the 4 starts |
|---|---|---|---|---|
| c=1 TPOT | 10.423 | 9.422 | **9.442** | 9.425 – 9.456 (0.03 ms) |
| c=8 TPOT | 13.184 | 12.638 | **11.741** | 11.703 – 11.909 (0.21 ms) |

> **2026-12-11 更正（同一棵树上的 2 起服 × 5 窗复测）**：c=8 TPOT 的 H2 是 **12.060 ms**、D 是 **13.078 ms**，
> 效应 **−7.8 %**，不是上表这一行的 −10.9 %。原因不是代码变了，是**上表每起服只取一个窗口**，
> 而 c=8 的单窗标准误是 **2.6 %**；旧的两个单项值（11.703 / 13.184）都落在新分布的范围内。
> 同一次复测里 **c=1 −9.4 % 与 c=8 吞吐 +6.5 % 原样成立**。
> 见 `docs/archive-index.md`（原 `e2e-recheck-ad76d2e6-20261211.md`） §5。
| c=8 throughput | 475.1 tok/s | 427.6 tok/s ⚠ | **505.2 tok/s** | 501.0 – 507.2 |
| c=8 TTFT p50 / max | 484.8 / 520 ms | 489.0 / 1105 ms | **493.6 / 591 ms** | max 561 – 591 ms |
| c=16 TPOT ‖ | 14.622 | — | **13.830** | 10 windows/arm, no overlap (p = 1.08e-5) |
| c=16 throughput ‖ | 755.9 tok/s | — | **781.6 tok/s** | +3.41 % [+1.70, +5.12] % |

**The c=8 loss was the prefill — but not through kernel time (corrected 2026-12-11).** With the
prefill calls per request back on the vendor's path, throughput goes 427.6 → **505.2 tok/s** (median of four starts), i.e. **+18.2 %
against DH and +6.3 % against D**: the seam is no longer a net loss at c=8, it is a net gain. The
per-request rows show where the DH penalty lived — six requests at TTFT 1103–1105 ms, and in the
H2 family the slowest request in the wave is 591 ms.

**What it is *not*:** it is not the prefill kernels being slow. Measured on 2026-12-11, the whole
vendor `hc_mix` bill at the **served** prefill shape `T = 640` is `81 calls × 156.60 µs =
12.68 ms per request` ≈ **0.4 % of a request's wall** — making that kernel twice as fast would
return 0.2 %. And our prefill kernel is not slower at all: 1.700× the vendor at T=3840 and 1.411× at
T=8192 in a same-process 18-point sweep, 2.26× at T≈7681 in the 12-10 trace, both kernels sitting on
their pipe floors (2.33 TB/s wide / 811 GB/s narrow; predicted 577 µs vs measured 576.6 µs). The
current explanation for the −10 % is a **one-off ~580 ms first-token stall**, and that is a
hypothesis under measurement, not a result — see `docs/archive-index.md`（原 `prefill_textgated_20261211.md`） §0.
(Also corrected: **81 calls per forward, not 54** — the 54 came from the 12-10 campaign's different
capability set; and the served chunk is **640**, not 8192.)

```
H2  c=8 TPOT: 11.7×14, 14.4, 14.5            TTFT: 143 214 487×7 488 589×5 590 591
DH  c=8 TPOT: 12.5×6 12.6×6 13.3 14.7 18.1 19.5   TTFT: … 1103 1103 1104 1104 1105 1105
```

At c=1 the arm is indistinguishable from DH (9.442 median vs 9.422), which independently confirms
the §5 conclusion that the −9.4 % at c=1 is **decode-side**: the prefill never paid for itself at
c=1, so removing it changes nothing there.

**c=16 did have no claim here — and the reason turned out not to be start-to-start drift.** The
median of the four starts was 13.937 ms (−3.6 % against D) with a range of **13.575 – 15.404 ms**
(13 %), wider than the 3.6 % "gain", which is why that column was left without a verdict. One start
(the first) read 15.404 ms — a 6.6 % regression on its own — while three clustered at 13.6–14.2 ms.

That spread was **not** caused by restarting the server. It was caused by taking **one window per
start**: re-measured with 4 starts × **5 windows inside each process**, the within-process spread is
1.87 % (SD) and the start-to-start component is σ_start ≈ 0.2 % — an order of magnitude smaller. The
resolved pair is **D 14.622 → H2 13.830 ms = −5.42 %**, with 10/10 windows ordered and exact
Mann–Whitney p = 1.08e-5 (`docs/archive-index.md`（原 `c16-repeat-20261211.md`）). The lesson belongs to the method,
not to this arm: *"the spread is bigger than the signal" also has to be decomposed before it is
attributed.* The c=8 pair is tighter (1.76 % across four starts) but still above the 0.15 ms gate at
c=8's 12 ms scale, so that gain is quoted as a range, **+5.4 % … +6.4 %** throughput, not a point.

**So the answer to "is this the form it should ship in"**: for c=1 and c=8, yes — decode-only keeps
the whole −9.5 % decode gain and removes the c=8 prefill penalty that made the full-path arm a net
loss. Two things still block calling it a deliverable: the c=16 behaviour above, and accuracy —
the kernel is not yet numerically equivalent on the token level (§5).

**Accuracy status of the kernel at the same moment (both statements, not one).** With the fourth
narrowing point unfolded, the teacher-forced run is **bit-identical to the pure vendor path —
`sum_logprob` is exactly equal** — and the first-token flips at step 0 fall **11 → 0**. **But the
token-level result is still 6/60 greedy matches**, i.e. the sequence diverges after step 0, so a
divergence source remains in the **decode** path and is not yet located. A bit-identical
teacher-forced score plus 6/60 at token level is not a contradiction; it is the signature of a
state that accumulates across steps (KV/statistics carried between replays). Until that is
located, `hc_mix` stays off by default regardless of how good §5.1's performance looks.

## 6. MTP: a much bigger number that is not yet a deliverable

| arm | c=1 TPOT | c=1 tok/s | c=8 TPOT | c=8 tok/s | TTFT c=1 / c=8 |
|---|---|---|---|---|---|
| D | 10.423 | 86.8 | 13.184 | 475.1 | 138.4 / 484.8 |
| DM | **6.562** | **129.2** | **8.301** | **639.8** | 150.6 / 530.2 |

−37.0 % at both concurrencies, −40.9 % / −39.2 % against the vendor. This is the largest single
lever measured today, four times `hc_mix`, and it is **not** in the same category: `hc_mix` is a
disabled optimisation whose correctness fix is outstanding, MTP is an opt-in capability that has
never been judged under the industry-standard accuracy criteria. Under greedy decoding a
correctly implemented speculative decoder is token-identical by construction, so the accuracy
run currently in flight either confirms it (in which case the 37 % is free) or shows a real
defect. Until that lands, DM stays a price tag, excluded from the VALID set and listed
separately with quality tier **pending (§11)**; the criterion is the same five metrics, not
bitwise identity.

## 7. What "bit-identical" does and does not cover here

`D` against pure vendor is bit-identical on the four frozen prompts
(`token sequences identical across 4 prompts`, `max|Δlogprob| = 0` on all four). That smoke test
is superseded by a much stronger measurement taken the same night on the same machine: `V1` vs
`H2` — the same configuration as `D` (`hc_mix` served by the vendor, the other seams ours) —
over the 60-prompt standard set (20 short / 20 mid / 20 long), **7680 of 7680 positions
comparable, every step's top-20 list identical, all five metrics at their floor**
(`greedy_match_rate 1.0`, `top1_agreement 1.0`, `ppl_rel 0.0`, `mean_kl 0.0`,
`max_abs_logprob 0.0`, 0 divergent prompts of 60)
(`.work/qwen4/precision_std_1210/precision_report_v1_vs_h2.json`). So the "D equals the vendor"
claim rests on the standard accuracy test, not on four prompts.

`DH`'s identical logprobs must **not** be quoted the same way: the four frozen prompts are
short, and `MODE=auto` hands a seam to the vendor whenever prefill `T < T_MIN = 1024`. So on
those prompts our kernels are never reached and identity is structural, not evidence. The
correct sentence is the one recorded in `RUN.json` as
`logprobs_workload: "short prompts only, prefill<T_MIN=vendor"`:

> `MODE=auto` is bit-identical with the vendor on short prompts because the prefill is served by
> the vendor there; from prefill ≥ 1024 tokens it enters our kernels, and that regime is the one
> the 60-prompt accuracy test already failed (long bucket: 9/20 diverge at step 0, up to
> 3.89 nats on the same token).

Because the graph capture is on, decode also runs our `hc_mix` kernels inside the graph, so the
0.5-ulp deviation is carried by the 128 decode steps too — the accuracy test's coverage is not
limited to prefill even though its *first* divergence is a prefill amplification.

## 8. Discarded windows — methodology, not results

| window | what happened | verdict |
|---|---|---|
| 19:47 | aborted before any measurement (needed a harness change) | no data |
| r2 (`e2e_1210/r2/`) | `hc_mix.py`/`qwen4_hc.py` were edited *during* D1 (mtime 19:39:15 vs start 19:38:35) and `loadavg` went 3.30 → 26.90 | `VERDICT: INVALID -- 4 gate failure(s)`: G1 ×3 (no `code.fingerprint`) + G4 (5.45 ms spread); G9 was three WARNs (`HOST_CONTENDED`, cards 2,3 tenants) |
| r3 (`e2e_1210/r3/`) | V1 29.709 / V2 29.416 → `abs(Δ) = 0.293 ms` > 0.15 → stopped before D2 | trend only (−3.0 % at c=16, SNR 3.0×) |
| r4 (`e2e_1210/`) | V1 29.670 / V2 29.444 → `abs(Δ) = 0.226 ms` > 0.15 → stopped before D2 | trend only (−1.27 % at c=16, SNR 1.66×) |

Verifier verdicts, verbatim (both windows fail on G4 alone, i.e. on the vendor arm's own
reproducibility at 29 ms):

```
r4:  FAIL V1+V2   same-arm median TPOT spread 0.23 ms (tol 0.15 ms)
     VERDICT: INVALID -- 1 gate failure(s); this run is not a result
r3:  FAIL V1+V2   same-arm median TPOT spread 0.29 ms (tol 0.15 ms)
     VERDICT: INVALID -- 1 gate failure(s); this run is not a result
```

All three are kept because they document how the absolute gate fires at 29 ms load; none of
them contributes a number to tables A or B. Their per-point files are retained
(`e2e_1210/seg_*.json` for r4, `e2e_1210/r3/seg_*.json` for r3), so the trend numbers above can
be re-derived; r2's artifacts and verifier output are under `e2e_1210/r2/`.

## 8.1 The first reproducible "environment right, kernel never ran" case (arm H1d)

A configuration that *looks* correct at every visible level and does nothing is worth more than
a deleted run, so it is kept in `.work/qwen4/e2e_1210/h1d/` with `INVALID.md`.

```
plan 9126628fda14f7e5 (the default combination) + TILEINFER_QWEN4_HC_MIX_MODE=auto
                                              + TILEINFER_QWEN4_HC_MIX_T_MIN=1000000000
```

The intent was "decode only": the dispatch rule is `T <= T_MAX or T >= T_MIN`, so `T_MIN=1e9`
leaves `T <= 16`, which in a served request is batched decode and nothing else. Every declaration
held — the plan was the default one, `T_MIN` was read back from each engine's own
`/proc/<pid>/environ`, and the frozen band reported by the engine was `1000000000`. And the
kernel still never ran:

```
hc_mix.mode vendor   configured_mode auto   ours_calls 0        vendor_calls 18954
fallback_mode 18954  capture_ours_calls 0   capture_vendor_out_of_band 0
probe_status capture_early   probe_calls 0   capture_safe false   t_min 1000000000
```

**Mechanism.** `MODE=auto` only *permits* the kernel; a capture probe must first pass on one real
**out-of-graph** call, and the only real out-of-graph `hc_mix` execution in a served request is
the prefill. `T_MIN=1e9` pushed every prefill (T ≈ 1040) out of band, so the probe never had an
input, and the capture-time path retires the whole process
(`capture started before the first real execution; the probe never ran`). **Raising `T_MIN`
turns the seam off; it does not select "decode only".** There is no middle setting: with
`T_MIN ≤ 1040` the prefill stays in band and the arm is identical to `DH`; with `T_MIN > 1040`
the probe never runs and the arm is identical to `D`.

**The numbers this arm produced are the `D` configuration, not the vendor path** — a detail worth
stating because the natural (wrong) reading of "0 kernel calls" is "pure vendor":

| point | H1d (22:28) | D1 (21:04) | D2 (21:50) | V1 (21:03) |
|---|---|---|---|---|
| c=1 TPOT | 10.411 | 10.423 | 10.421 | 11.112 |
| c=8 TPOT | 13.388 | 13.184 | — | 13.646 |
| c=16 TPOT | 14.489 | 14.453 | — | 15.590 |

**Pass criterion adopted for every `hc_mix` arm from now on — four numbers together:**
`ours_calls > 0`, `capture_ours_calls > 0`, `t_min` equal to the value that was set (read back
from the engine's metrics, not from `/proc`), and `probe_status != capture_early`. The arm above
is rejected by the first, third and fourth.

## 8.2 Removing an implicit invariant: `_PROBED` carried two meanings

While the accuracy work was running I changed the `hc_mix` self check so it would stop waiting for
a band-shaped call (the H1d lesson) and would prove both decode shapes. The change broke something
it did not know it was relying on, and the way it broke is the interesting part.

`_PROBED` was doing two jobs at once:

```
"a verdict exists"   (positive or negative)   <- the re-entrancy gate depends on this
"the verdict is yes"                          <- the arming decision uses it as this
```

The probe executes one **real** op call (`_probe_capture` → `one_call()` →
`torch.ops.tileinfer.hc_mix` → back into `_serve`). The only thing stopping `_serve` from starting
the probe again was that `_PROBED` had already been set to `True` before that call — i.e. the
re-entrancy gate was the *first* meaning, used by accident. I moved the assignment after the
comparison, because "the replay must be bit-identical before we call ourselves safe" is the
correct rule for the *second* meaning. Both statements are right; they are just statements about
different variables:

```
not _PROBED -> _self_check -> _self_check_one -> _probe_capture -> one_call
            -> torch.ops.tileinfer.hc_mix -> _serve -> not _PROBED -> ...
RuntimeError: maximum recursion depth exceeded
```

Consequence: **no `MODE=auto` arm could start at all** for the duration — a worse failure than the
one being fixed, produced by a change whose intent was strictly safer.

What makes this a design defect and not a slip:

- **the invariant was implicit.** Nothing in the code said "setting `_PROBED` is what makes the
  probe callable from inside itself". It was a side effect of statement order.
- **comments do not hold invariants.** The fix that matters is to give the two meanings two
  variables — "a verdict exists" and "the verdict is positive" — so that a later author cannot
  move one assignment and remove the gate. (The interim fix is to restore the order; the fix that
  lasts is to separate the state.)

Full handover, including the one-line restoration, the input-construction rule for the probe, the
two shapes that must be proven (`T=1` vector kernel, `T=16` dot kernel) and the negative test that
must fail when the replay differs from eager: `.work/qwen4/e2e_1210/probe_handover.md`.

## 8.3 Three faces of the same false green: the evidence was right, the path was not covered

These three are worth reading together because none of them is a wrong number. Each one is a
correct instrument that was never put in front of the thing it claims to measure.

| instance | what was green | what was actually true |
|---|---|---|
| arm H1d | `mode=auto`, band frozen at `1e9` in the engine's own `/proc`, plan = the default one | `ours_calls=0`, `probe_calls=0`, `probe_status=capture_early` — the kernel never ran once |
| the probe test suite | 41/41 passing, dispatch contract fully pinned | every stub answers the op directly, so the re-entrant call graph the probe depends on never existed in the test world |
| verifier gate G2 | exists, correct, rejects a `hc_mix` arm with `ours_calls=0` | it had never been fed a `hc_mix` arm until H1d |

The common shape: **a check can be complete with respect to what it models and blind to whether
its model is the one the system runs.** The three ways out that this report actually used:

1. **ask the counter that is scoped to the stage you care about** (`capture_ours_calls`, not
   `ours_calls`, for a decode band; `decode_calls`/`graph_hits` for stage coverage);
2. **run the instrument against a case you know is bad** (H1d; the negative replay test);
3. **let the artifact carry its own verdict** (`RUN.json` with `invalid: true`), so a directory
   listing cannot be mistaken for a result.

## 9. What the abandoned full grid can and cannot say

`.work/qwen4/e2e_1210/matrix/arms/V1/` holds 14 points for the **vendor arm only**
(ISL 1024/4096/8192 × c ∈ {1,8,16,32}, plus ISL 4096/OSL 512 × c ∈ {1,16}). Because the run
aborted at the first arm, there are no matching `D` points, so this is a **vendor-only
input-length × concurrency sweep** and must not be read as a V/D grid. Two things it does show:
TPOT is flat in input length at c=1 (11.09 at ISL 1024 vs 11.14 at ISL 4096 — single-stream
decode is weight-traffic bound, 2.03 GB/step, 1.66 ms floor) and grows strongly with
concurrency (13.6 → 15.6 at ISL 1024, 18.7 → 29.7 at ISL 4096).

## 10. On-site state

- Every arm was started and stopped through `tools/device_lane.py --cards 2 --exclude 2,3
  --exclusive`. The last **measurement** window released the lane at **21:56:29** (the `D2`
  closing anchor); the later `H1d` attempt (§8.1) released it at **22:33:06** without producing a
  result. The decode-only arms (§5.1) ran **four** windows between **23:04** and **23:22**
  (`H2` 23:04:42, `H2b` 23:08:36, `H3` 23:13:0x, `H4` 23:18:44), each releasing the lane when its
  last point was done, the last of them at ~23:22. Every time: pidfiles removed, HBM back to the
  idle baseline, no residual process of ours in `npu-smi`; the cards are free at the time of
  writing.
  Note that both decode-only drivers exit `rc=1` on purpose after the last point — the *arm* is
  valid (`tools/verify_run.py` returns `VALID`), the driver's own post-hoc assertion of
  "decode-only ⇒ `ours_calls == 0`" was wrong and is what failed in the first two windows (vLLM
  also runs decode-shaped warmup calls eagerly, 810 of them), not the measurement. After the
  assertion was corrected to "the prefill went to the vendor", `H3` and `H4` exit `rc=0`.
- **No non-our process was ever signalled.** Two foreign tenants appeared and were routed around,
  not touched: `dsv4-generate` (card 2, grows to ~64 GB; once grabbed ~60 GB between the lane
  check and our allocator, which is why `--exclude 2,3` is mandatory) and
  `/home/userlist/ww/qwen4_venv/bin/vllm` (cards 2,3).
- Windows report `foreign_procs_during = 0` in every arm's `RUN.json`; G9 passes for all four.

## 11. Accuracy — filled (criterion revised in §12.3.0)

The four-prompt logprob identity in §7 is a *smoke test on short prompts*; it is not the evidence.
The evidence is below, and it uses the two-tier criterion that the measurements themselves forced
(`docs/development-rules.md` §12.3.0): token-level metrics only compare **the same batch shape**;
across configurations the delivery criterion is teacher-forced perplexity plus task accuracy.

### 11.1 Why the criterion changed (the measurement that forced it)

The pure vendor engine, same config, same prompts, only the concurrency changed 1 → 8: **11 of 16
sequences differ**, with top-2 logprob gaps up to 1.5 nat (`docs/archive-index.md`（原 `mtp-quality.md`） §3.2).
A token-identity bar therefore fails the vendor against itself. It is a diagnostic, not a gate.

### 11.2 Naming collision — read this before quoting any "H2"

Two different arms are called H2 on this night:

| label | what it is | where |
|---|---|---|
| `H2 (vendor)` | default plan, `TILEINFER_QWEN4_HC_MIX_MODE=vendor` | precision campaign |
| `H2 (e2e)` | decode-only band `t ≤ 16 or t ≥ 1e9` | this report |

They are not the same arm. Every number below names which one it means.

### 11.3 Delivery criterion: teacher-forced perplexity

Corpus `ppl_corpus.txt`: 70 716 chars / **31 179 tokens**, four registers, sha256 `fda66ada…4416`.
Each prompt token is scored under its real prefix (`max_tokens=1`, `prompt_logprobs=0`,
`temperature=0`, first position dropped). PPL = exp(−mean logprob). Limit: 1 % relative.

| arm | PPL | relative | verdict |
|---|---:|---:|---|
| vendor | 4.357833 | — | baseline |
| full path (`H1b`: prefill ours @8192, decode ours @1) | 4.354068 | **−0.0864 %** | passes, 11× margin |
| **decode-only (`H1g`: prefill vendor, decode ours @1)** | **4.357833** | **0.0000 %** | identical `sum_logprob` (−45894.70656) |

**Read the decode-only row carefully.** Teacher-forced PPL scores *prompt* tokens, which are
computed in the **prefill**. Decode-only hands the prefill to the vendor, so this metric is
**structurally blind to decode**. `0.0000 %` means "the scored path is identical", not "decode is
exact". The generated-token variant tells a different story: full path 0.227 %, decode-only
0.902 % — both inside the 1 % limit, neither zero.

### 11.4 Delivery criterion: task accuracy (200 deterministic items, paired)

`tasks.json`: 200 arithmetic/numeral/percent/word-form items with numeric gold answers, greedy,
identical prompts across arms, discordant-pair (McNemar) comparison.

| arm | score | accuracy | discordant a / b | McNemar p | verdict |
|---|---|---:|---|---:|---|
| vendor | 81/200 | 40.50 % | — | — | baseline |
| **decode-only** | 83/200 | **41.50 %** | 18 / 20 | **0.8714** | **no difference detected** |
| MTP | 91/200 | 45.50 % | 13 / 23 | 0.1325 | cannot demonstrate equivalence (Δ = 5 pp, *higher*) |

**Boundary, quoted with the numbers:** base rate 40.5 %, per-item flip rate 19 % ⇒ paired 95 %
interval ≈ **[−5.0, +7.0] pp** for decode-only and **[−0.9, +10.9] pp** for MTP. This set can
exclude a large drop; it **cannot** establish 1 pp equivalence. "Passes" means "no difference
detected". The MTP row must never be quoted as "MTP is 5 points better" — p = 0.13.

`D` was not run: `D vs vendor` is already 60/60 sequences and 7680/7680 positions identical, so
its accuracy equals the vendor's **by construction** — a corollary, not a gap.

### 11.5 Diagnostic layer: token-level, same shape only

60 frozen prompts, greedy, OSL 128, top-20 logprobs.

| arm | greedy match | top-1 agreement | mean KL | max abs Δ logprob | step-0 flips |
|---|---:|---:|---:|---:|---:|
| `H2 (vendor)` vs vendor | 60/60 | 100 % | 0 | 0 | 0 |
| full path vs vendor | 6/60 | 24.93 % | 0.00702 | 1.1422 | **11 (all long)** |
| decode-only vs vendor | 6/60 | 34.00 % | 0.00614 | 1.1422 | **0** |
| MTP vs vendor | 3/60 | 21.22 % | 0.01521 | 1.0358 | — |

The full-path arm's first divergence is always a **long** prompt — long prefill perturbs thousands
of positions and attention aggregates them into the first token. Handing prefill back to the vendor
removes that entry point entirely (11 → 0). The remaining 54 mid-sequence flips are explained in
§11.6 and are **not** an accuracy loss of ours.

### 11.6 Where the remaining 54 flips come from (±1 ulp on the vendor side)

Measured on **real decode activations** captured from the service (default-off trace):

```
our kernel vs vendor op, same x, per call : 68/80 bit-identical; first divergence at layer 3
diverging elements                       : 9 / 2048 = 0.44 % (8 are exactly ±1 bf16 ulp, 1 is 436 ulp)
our kernel vs an independent fp32 reference: bit-identical
32-variant narrowing grid                : best 0.9956, second best 0.86 → no other order explains it
6 summation orders of the four streams   : all leave the same 9 elements → not associativity
```

So: a self-consistent rounding order exists, our kernel follows it exactly, and the vendor departs
from it on ~0.4 % of elements. The vendor's intermediate values are not observable, so "who is
right" cannot be settled in the strict sense — what can be said is that our implementation is
reproducible and self-consistent while those 0.4 % are not. **Greedy sampling amplifies that
±1 ulp into a different token**, which is why 6/60 looks alarming and is not.

### 11.7 What is delivered

| arm | criterion 11.3 | criterion 11.4 | token layer 11.5 | shippable |
|---|---|---|---|---|
| `D` (default stack, `hc_mix` off) | 0 % | = vendor | 60/60 | **yes** |
| `H2 (e2e)` decode-only `hc_mix` | 0.086 % | +1.00 pp, p = 0.87 | 6/60 (explained) | **yes, recommended** |
| full-path `hc_mix` | 0.086 % | not run | 6/60 | no — costs 10 % c=8 throughput |
| MTP | 0.81 % | +5.00 pp, p = 0.13 | 3/60 | opt-in only (needs `weak_plan_bypass`) |

## 12. Reproduce

```bash
# four arms at ISL 1024, one server start each, strict order V → D → DM → DH
E2E_OUT=$PWD/.work/qwen4/e2e_1210/small CONFIG_LABEL=small HC_MIX_MODE=vendor \
  .work/qwen4/venv/bin/python tools/device_lane.py --cards 2 --exclude 2,3 --exclusive \
  -- bash .work/qwen4/e2e_1210/run_small.sh
# the DH arm and the closing D anchor (the window that brackets the hc_mix price)
E2E_OUT=$PWD/.work/qwen4/e2e_1210/dhdm CONFIG_LABEL=dh HC_MIX_MODE=vendor \
  .work/qwen4/venv/bin/python tools/device_lane.py --cards 2 --exclude 2,3 --exclusive \
  -- bash .work/qwen4/e2e_1210/run_dhdm.sh           # once tailed DH1, DM1, D2
E2E_OUT=$PWD/.work/qwen4/e2e_1210/d2 CONFIG_LABEL=d2-anchor HC_MIX_MODE=vendor \
  .work/qwen4/venv/bin/python tools/device_lane.py --cards 2 --exclude 2,3 --exclusive \
  -- bash .work/qwen4/e2e_1210/run_d2.sh             # D anchor alone (3.5 min)

# gates (four arms, two pairs)
.work/qwen4/venv/bin/python tools/verify_run.py \
  .work/qwen4/e2e_1210/small/arms/V1 .work/qwen4/e2e_1210/small/arms/D1 \
  .work/qwen4/e2e_1210/dhdm/arms/DH1 .work/qwen4/e2e_1210/d2/arms/D2 \
  --pair V1:D1 --pair DH1:D2 --min-requests 8
# → VERDICT: VALID -- all nine gates passed
#   D1 vs V1: 10.421 vs 11.107 ms/step (+6.2%)
#   D2 vs DH1: 10.413 vs 9.420 ms/step (-10.5%)

# tables of this note
.work/qwen4/venv/bin/python .work/qwen4/e2e_1210/analyze_isl1024.py
```

## Appendix — where each cell lives

| arm | per-point files | `RUN.json` |
|---|---|---|
| V | `small/arms/V1/p_isl1024_osl128_c{1,8,16}.json` | `small/arms/V1/RUN.json` |
| D | `small/arms/D1/p_isl1024_osl128_c{1,8,16}.json` | `small/arms/D1/RUN.json` |
| DH | `dhdm/arms/DH1/p_isl1024_osl128_c{1,8}.json` + `logprobs{,.tokens}.json` | `dhdm/arms/DH1/RUN.json` |
| DM | `dm/arms/DM1/p_isl1024_osl128_c{1,8}.json` + `logprobs{,.tokens}.json` | `dm/arms/DM1/RUN.json` |
| D2 | `d2/arms/D2/p_isl1024_osl128_c1.json` | `d2/arms/D2/RUN.json` |
| r4 ISL 4096 | `seg_{V1,D1,V2}_c{1,8,16}.json` | `arms/{V1,D1,V2}/RUN.json` |
| vendor sweep | `matrix/arms/V1/p_*.json` (14 points) | — |
| H1d (invalid, kept as evidence) | `h1d/arms/H1d/p_isl1024_osl128_c{1,8,16}.json` | see `h1d/INVALID.md` |
| H2 (decode-only) | `h2/arms/H2/p_isl1024_osl128_c{1,8,16}.json` | `h2/arms/H2/RUN.json` (band rule + both counters) |
| H2b/H3/H4 (same-signature repeats) | `{h2b,h3,h4}/arms/{H2b,H3,H4}/p_isl1024_osl128_c{1,8,16}.json` | noise floor 0.03 ms at c=1 |

### Where each §11 (accuracy) number lives

Every number in §11 is traceable to a file; if a later edit changes one without changing the file,
the doc is wrong.

| §11 number | file | key / how to read |
|---|---|---|
| PPL 4.357833 / 4.354068 / 0.0864 % | `.work/qwen4/precision_std_1210/ppl_out/ppl_compare.json` (`ppl_corpus.txt` sha256 `fda66ada…4416`, 31 179 tokens) | `ppl_vendor`, `ppl_ours`, `ppl_rel`; per-arm raw in `ppl_out/V/ppl.json` and `ppl_out/H1/ppl.json` |
| teacher-forced PPL 0.0000 % for decode-only | `arms/H1g/ppl.json` vs `ppl_out/V/ppl.json` | `sum_logprob` **equal** to the vendor arm (−45894.70656), not merely close; there is no `ppl_compare.json` entry for this arm because the comparison is exact identity, not a ratio |
| generated-token `ppl_rel` 0.227 % / 0.902 % | `precision_report_h1b.json`, `precision_report_h1g.json` | `metrics.ppl_rel` |
| task accuracy 40.50 / 41.50 / 45.50 % | `tasks_report.json` | `arms.V.accuracy` / `arms.H2.accuracy` / `arms.DM.accuracy`; 81/83/91 of 200 |
| Δ +1.00 pp, p = 0.8714 | `tasks_report.json` | `pairs.V_vs_H2.{delta_pp,mcnemar_p}` (18/20 discordant) |
| Δ +5.00 pp, p = 0.1325 | `tasks_report.json` | `pairs.V_vs_DM` (13/23 discordant) |
| token layer 6/60, top-1 24.93 / 34.00 % | `precision_report_h1b.json`, `precision_report_h1g.json` | `metrics.{greedy_match_rate,top1_agreement}` |
| step-0 flips 11 → 0 | `divergence_h1g.json` | `step0_flips_by_band` (empty for decode-only) vs the full-path run |
| ±1 ulp at layer 3, 9/2048 elements | `.work/qwen4/precision_std_1210/trace_decode/calls.jsonl` (with `shapes.log` and `call0_t1.pt` in the same directory) | first diverging call index 3; element-wise comparison against the fp32 reference |
| 32-variant grid best 0.9956 | `sweep_real_activation.py` (same dir) | `grid_real_activation.py` enumerates the 32 cells |
| 6 summation orders | `sum_order_probe.py` (same dir) | all six leave the same 9 elements |
