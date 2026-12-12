"""P1/P3 static gates: "this step's sparse selection is the whole set" and "this step completes
no compression group".

Both P1 and P3 are **launch eliminations**, so their whole correctness rests on one question per
step: is the kernel we are about to skip a no-op *for this step*?  This module owns the two
predicates and the reference arithmetic; ``tileinfer/bridge/qwen4_indexer_bypass.py`` owns the
vendor call sites, the switches and the counters (same L4/L2 split as ``qwen4_meta_fuse``).

Why the P1 predicate is exact (the mechanism, from source)
----------------------------------------------------------
``LightningIndexerV2`` selects at most ``block_topk = token_topk // compress_ratio`` blocks
(``vllm_ascend/models/qwen4_exp/lightning_indexer.py:95``).  For a row whose visible length is
``L`` the candidate set is ``floor(L / compress_ratio)`` complete groups
(``ops/triton/qwen4_exp/qsa.py:43-49``), because the compressed key cache holds one key per
``compress_ratio`` raw tokens.  Therefore

    ceil(L / compress_ratio) <= block_topk   =>   candidate set <= selection width
                                             =>   the top-k keeps everything.

The selected ids then **are** ``0 .. n-1`` in ascending order, not merely the same set: the
kernel seeds the index buffer with ``Arange``
(``.../arch35/vf/lightning_indexer_v2_fast_topk.h:405-415``),
compacts strictly-greater positions first and equal positions next, both in ascending chunk
order (``:198-224``), and gathers the ids at those ascending positions
(``.../lightning_indexer_v2_fast_service_vector_arch35.h:340-360``).  So the packed buffer of a
full selection is a pure function of ``(position, length)``: ``column < complete_groups ? column
: -1`` plus the up-to-three residual token ids.  ``pack_rows`` below is the vendor packing kernel
with that substitution written out, and ``full_selection_rows`` is the substitution itself.

Why P3's predicate is exact
---------------------------
``_compress_qsa_groups_kernel`` computes a group for row ``r`` only when its own
``valid_row`` holds, and ``valid_row`` requires ``compressed_slot >= 0``
(``ops/triton/qwen4_exp/qsa.py:183-190``).  The vendor says the same thing in prose: rows with an
invalid compressed slot are "dead rows" that "compression emits ... for every scheduled token"
(``vllm_ascend/models/qwen4_exp/qsa.py:128-133``).  A decode row completes a group exactly when
``(position + 1) % compress_ratio == 0``, i.e. ``seq_len % compress_ratio == 0``.  When no row of
the step satisfies that, every accumulator stays zero, ``pooled`` is zero and
``first_positions`` is zero -- which is what ``zeros_outputs`` returns instead of a launch.

Graph capture (the reason ``graph_frozen`` exists)
--------------------------------------------------
Both predicates read **per-step** host values.  A Python branch that runs inside a captured ACL
graph is frozen at capture time and re-evaluated never: a bypass decided at capture would then
apply to every later replay, including replays whose ``L`` is far past the budget.  That is a
silent wrong-answer path, not a slow path, so the in-forward sites must fail closed whenever the
decision could be frozen.  ``graph_frozen`` is that signal; the only graph-invariant bypass P1
can offer is "no request this process will ever serve can exceed the budget", which is a config
integer (``max_model_len``) and therefore exactly the "shape + config" class the task asks for.

Nothing here reads a device value: every input is a Python int, a shape or a host list.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

#: Capability name.  The declaration lives in ``providers/candidates.py`` when this ships as a
#: plan seam; as a bring-up hook it is switched by its own environment variable.
NAME = "tileinfer.qwen4_indexer_bypass"

#: P1 switch.  ``0|off`` (default) leaves the vendor chain untouched.
ENV_ENABLE = "TILEINFER_QWEN4_INDEXER_BYPASS"
#: P3 switch.  Independent of P1: they eliminate different launches.
ENV_COMPRESS_SKIP = "TILEINFER_QWEN4_COMPRESS_SKIP"
#: Rollback arms, checked first and never importing the vendor module's callee.
ENV_DISABLE = "TILEINFER_DISABLE_QWEN4_INDEXER_BYPASS"
ENV_DISABLE_COMPRESS = "TILEINFER_DISABLE_QWEN4_COMPRESS_SKIP"

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")

#: P1's two vendor call sites.  ``chain`` is ``qsa_select_paged_tokens_lightning_v2`` (LI +
#: ``prepare_qsa_lightning_v2_inputs`` + pack: 10 x (14.30 + 2.98 + 2.95) us/step by the round-3
#: ledger); ``metadata`` is ``_prepare_lightning``'s ``lightning_indexer_metadata`` op (89.23
#: us/step, 1 call).  They are all-or-nothing: the metadata tensor is an argument of LI, so a
#: step that skips one site and not the other feeds LI either stale metadata or a stale index
#: buffer.  :func:`decide_indexer_bypass` is therefore called with the *same* arguments from
#: both sites, and the metadata site is only allowed to skip when the chain site may skip too.
SITE_CHAIN = "chain"
SITE_METADATA = "metadata"
SITES: Tuple[str, str] = (SITE_CHAIN, SITE_METADATA)

#: Reason codes.  Stable strings: the metrics block publishes the last one and a histogram, and
#: a pre-registered A/B greps for them, so they are part of the interface.
R_OK = "ok"
R_SWITCH_OFF = "switch_off"
R_BAD_ROWS = "bad_rows"
R_BAD_TOKEN_TOPK = "bad_token_topk"
R_BAD_COMPRESS_RATIO = "bad_compress_ratio"
R_RATIO_NOT_DIVISIBLE = "ratio_not_divisible"
R_NO_OUTPUT_BUFFER = "no_output_buffer"
R_WIDTH_MISMATCH = "width_mismatch"
R_NO_MAX_SEQ_LEN = "no_max_seq_len"
R_OVER_BUDGET = "max_seq_len_over_budget"
R_GRAPH_NO_MODEL_BOUND = "graph_frozen_without_model_bound"
R_MODEL_OVER_BUDGET = "max_model_len_over_budget"
R_BAD_SITE = "bad_site"

R_GRAPH_FROZEN = "graph_frozen"
R_NO_SEQ_LENS = "no_seq_lens"
R_SEQ_LENS_NOT_EXACT = "seq_lens_not_exact"
R_PREFILL_ROWS = "prefill_rows"
R_NOT_SINGLE_TOKEN = "single_step_is_not_decode"
R_GROUP_COMPLETES = "some_group_completes"
R_ROWS_MISMATCH = "rows_mismatch"
R_BAD_QUERY_LENS = "bad_query_lens"


@dataclass(frozen=True)
class Decision:
    """One gate's answer, plus the numbers that produced it (so a dump explains the zeros)."""

    ok: bool
    reason: str
    site: str = ""
    budget: int = 0
    bound: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "reason": self.reason,
            "site": self.site,
            "budget": int(self.budget),
            "bound": int(self.bound),
        }


def parse_switch(raw: Optional[str]) -> Optional[bool]:
    """``True``/``False`` for a recognised value, ``None`` for unset or unparseable.

    Unparseable is *not* an error: the caller counts it and keeps the feature off ("a
    misspelled switch must never arm an unvalidated seam").
    """
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text:
        return None
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    return None


def _as_int(value: Any) -> Optional[int]:
    """A host integer or ``None``.  Rejects bools, tensors and anything with a device."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return int(value)
    try:
        # ``numpy`` scalars and 0-d host tensors are integers too; a device tensor is not.
        if hasattr(value, "device") and getattr(value, "device").type != "cpu":
            return None
        if hasattr(value, "item") and not hasattr(value, "__len__"):
            got = value.item()
            return int(got) if isinstance(got, int) and not isinstance(got, bool) else None
    except Exception:  # noqa: BLE001 - an unreadable value is "unknown", never a guess
        return None
    return None


def ceil_div(value: int, divisor: int) -> int:
    """Integer ceiling division for a non-negative ``value``; ``0`` for a non-positive divisor."""
    if divisor <= 0:
        raise ValueError("divisor must be positive")
    if value <= 0:
        return 0
    return -((-int(value)) // int(divisor))


def block_topk_of(token_topk: Any, compress_ratio: Any) -> Optional[int]:
    """``token_topk // compress_ratio`` or ``None`` when the pair cannot be used.

    ``None`` is the fail-closed answer: the vendor itself asserts divisibility before packing
    (``ops/triton/qwen4_exp/qsa.py:326-328``), so an indivisible pair is a configuration this
    module does not understand and must not bypass.
    """
    topk = _as_int(token_topk)
    ratio = _as_int(compress_ratio)
    if topk is None or ratio is None or topk <= 0 or ratio <= 0:
        return None
    if topk % ratio:
        return None
    return topk // ratio


def selection_width(token_topk: int, compress_ratio: int) -> int:
    """The packed buffer width the vendor allocates: ``block_topk + compress_ratio - 1``."""
    return int(token_topk) // int(compress_ratio) + int(compress_ratio) - 1


# --------------------------------------------------------------------------------------------
# P1: "this step's selection is the whole set"
# --------------------------------------------------------------------------------------------
def decide_indexer_bypass(
    *,
    enabled: bool,
    site: str = SITE_CHAIN,
    rows: Any,
    token_topk: Any,
    compress_ratio: Any,
    max_seq_len: Any = None,
    max_model_len: Any = None,
    graph_frozen: bool = False,
    out_width: Any = None,
) -> Decision:
    """Can the indexer chain be bypassed for this step?

    Order matters: configuration problems are reported before data ones, because a switch that
    is on with a broken config must not look like a workload that is out of range.

    ``max_seq_len`` is the step's host-side longest context (``QSAIndexerMetadata.max_seq_len``,
    copied from ``CommonAttentionMetadata.max_seq_len``: "Longest context length (may be an
    upper bound)").  Using the bound, never a device read, is what keeps the predicate static.

    When ``graph_frozen`` the branch would be baked into a captured graph, so the per-step bound
    is not enough: the decision must hold for *every* replay, which is only true when the model
    itself cannot exceed the budget (``max_model_len``).
    """
    if not enabled:
        return Decision(False, R_SWITCH_OFF, site)
    if site not in SITES:
        return Decision(False, R_BAD_SITE, site)
    n_rows = _as_int(rows)
    if n_rows is None or n_rows <= 0:
        return Decision(False, R_BAD_ROWS, site)
    topk = _as_int(token_topk)
    ratio = _as_int(compress_ratio)
    if topk is None or topk <= 0:
        return Decision(False, R_BAD_TOKEN_TOPK, site)
    if ratio is None or ratio <= 0:
        return Decision(False, R_BAD_COMPRESS_RATIO, site)
    if topk % ratio:
        return Decision(False, R_RATIO_NOT_DIVISIBLE, site)
    budget = topk // ratio
    want = selection_width(topk, ratio)
    got = _as_int(out_width)
    if out_width is not None and got != want:
        # A caller buffer of another width means another model revision; never write into it.
        return Decision(False, R_WIDTH_MISMATCH, site, budget, 0)
    if site == SITE_CHAIN and out_width is None:
        return Decision(False, R_NO_OUTPUT_BUFFER, site, budget, 0)

    L = _as_int(max_seq_len)
    if L is None or L < 0:
        return Decision(False, R_NO_MAX_SEQ_LEN, site, budget, 0)
    bound = ceil_div(L, ratio)
    if bound > budget:
        return Decision(False, R_OVER_BUDGET, site, budget, bound)
    if graph_frozen:
        model_len = _as_int(max_model_len)
        if model_len is None or model_len < 0:
            return Decision(False, R_GRAPH_NO_MODEL_BOUND, site, budget, bound)
        if ceil_div(model_len, ratio) > budget:
            return Decision(False, R_MODEL_OVER_BUDGET, site, budget, bound)
    return Decision(True, R_OK, site, budget, bound)


# --------------------------------------------------------------------------------------------
# P3: "this step completes no compression group"
# --------------------------------------------------------------------------------------------
def decide_compress_skip(
    *,
    enabled: bool,
    rows: Any,
    compress_ratio: Any,
    num_prefills: Any = 0,
    max_query_len: Any = None,
    seq_lens_host: Optional[Sequence[int]] = None,
    seq_lens_exact: bool = True,
    query_lens_host: Optional[Sequence[int]] = None,
    graph_frozen: bool = False,
) -> Decision:
    """Can the compress launch be dropped for this step?

    The launch is a no-op exactly when every row of the step has an invalid compressed slot,
    which for a one-token-per-request (decode) step is ``seq_len % compress_ratio != 0`` for
    every request.  ``seq_lens_host`` must be the **exact** per-request context length *after*
    this step; an upper bound is not enough here (an optimistic bound can hide a completed
    group), so ``seq_lens_exact=False`` fails closed.

    Prefill rows and multi-token rows are rejected outright: they can complete several groups
    inside one row, and the group set then depends on the row's span, not on ``seq_len``.

    ``graph_frozen`` always fails closed.  "No group this step" is a per-step fact and positions
    advance on every replay, so a bypass frozen at capture would stop compressing the cache for
    the rest of the graph's life.
    """
    if not enabled:
        return Decision(False, R_SWITCH_OFF, "compress")
    if graph_frozen:
        return Decision(False, R_GRAPH_FROZEN, "compress")
    n_rows = _as_int(rows)
    if n_rows is None or n_rows <= 0:
        return Decision(False, R_BAD_ROWS, "compress")
    ratio = _as_int(compress_ratio)
    if ratio is None or ratio <= 0:
        return Decision(False, R_BAD_COMPRESS_RATIO, "compress")
    prefills = _as_int(num_prefills)
    if prefills is None or prefills != 0:
        return Decision(False, R_PREFILL_ROWS, "compress")
    max_q = _as_int(max_query_len)
    if max_q is None or max_q != 1:
        return Decision(False, R_NOT_SINGLE_TOKEN, "compress")
    if not seq_lens_exact:
        return Decision(False, R_SEQ_LENS_NOT_EXACT, "compress")
    if seq_lens_host is None:
        return Decision(False, R_NO_SEQ_LENS, "compress")
    lens: List[int] = []
    for raw in seq_lens_host:
        value = _as_int(int(raw) if not hasattr(raw, "device") else raw)
        if value is None or value < 0:
            return Decision(False, R_NO_SEQ_LENS, "compress")
        lens.append(value)
    qlens: Optional[List[int]] = None
    if query_lens_host is not None:
        qlens = []
        for raw in query_lens_host:
            value = _as_int(int(raw) if not hasattr(raw, "device") else raw)
            if value is None or value < 0:
                return Decision(False, R_BAD_QUERY_LENS, "compress")
            qlens.append(value)
        if len(qlens) != len(lens):
            return Decision(False, R_BAD_QUERY_LENS, "compress")
        if sum(qlens) != n_rows:
            # Graph padding / virtual batches pad ``num_actual_tokens``; if the host lens do not
            # add up to the row count we are looking at a different batch than the kernel's.
            return Decision(False, R_ROWS_MISMATCH, "compress")
    for index, length in enumerate(lens):
        if qlens is not None and qlens[index] == 0:
            # No token for this request (graph padding): it writes nothing, so it cannot make
            # the launch non-trivial.
            continue
        if length % ratio == 0:
            return Decision(False, R_GROUP_COMPLETES, "compress")
    return Decision(True, R_OK, "compress", ratio, len(lens))


# --------------------------------------------------------------------------------------------
# Reference arithmetic (the packing kernel, transcribed; the equivalence tests drive these)
# --------------------------------------------------------------------------------------------
def stable_ascending_topk(keys: torch.Tensor, block_topk: int) -> torch.Tensor:
    """Model of ``LightningIndexerV2``'s selection order (not a re-implementation of it).

    Ascending positions with ``key > kth`` first, then positions with ``key == kth`` in
    ascending order until ``block_topk`` ids are taken -- the order the kernel produces
    (``lightning_indexer_v2_fast_topk.h:198-224``).  When ``block_topk >= n`` every position is
    selected and the result is ``arange(n)``: that is the case :func:`decide_indexer_bypass`
    certifies, and it is the only case where the list is globally ascending.
    """
    flat = keys.reshape(-1)
    n = int(flat.numel())
    k = int(block_topk)
    positions = torch.arange(n, dtype=torch.int64, device=flat.device)
    if k >= n:
        return positions
    if k <= 0:
        return positions[:0]
    kth = torch.sort(flat, descending=True).values[k - 1]
    strict = positions[flat > kth]
    equal = positions[flat == kth][: max(0, k - int(strict.numel()))]
    return torch.cat((strict, equal))


def pack_rows(
    *,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Transcription of ``_pack_qsa_group_indices_kernel`` (vendor ``qsa.py:16-70``).

    ``indices`` is the selected-group matrix ``[rows, block_topk]``.  ``indices=None`` is the
    **full-selection** arm: the vendor kernel's ``tl.load(block_indices_ptr, ...)`` is replaced
    by the column index itself, which is the identity of the ascending ``0..n-1`` selection.
    ``positions`` are ``logical_positions`` (int64, padded with -1), ``lengths`` are ``seq_lens``
    for every request, ``token_to_req`` maps a row to its request.
    """
    ratio = int(compress_ratio)
    topk = int(token_topk)
    if ratio <= 0 or topk <= 0 or topk % ratio:
        raise ValueError("token_topk must be a positive multiple of compress_ratio")
    block_topk = topk // ratio
    width = block_topk + ratio - 1
    rows = int(positions.numel())
    n_requests = int(lengths.numel())
    device = positions.device
    if rows == 0:
        return torch.empty((0, width), dtype=torch.int32, device=device)
    if indices is not None and tuple(indices.shape) != (rows, block_topk):
        raise ValueError("selected-group matrix has an invalid shape")
    if int(token_to_req.numel()) < rows:
        raise ValueError("request mapping must cover every row")

    pos = positions.to(torch.int64).reshape(-1)
    req = token_to_req.to(torch.int64).reshape(-1)[:rows]
    in_range = (req >= 0) & (req < n_requests)
    safe_req = req.clamp(0, max(n_requests - 1, 0))
    length = torch.where(
        in_range,
        lengths.to(torch.int64).reshape(-1)[safe_req] if n_requests else torch.zeros_like(req),
        torch.zeros_like(req),
    )
    next_pos = pos + 1
    # ``//`` on int64 is floor division in torch, which is what the Triton kernel's ``//`` is.
    complete = torch.minimum(
        torch.minimum(next_pos // ratio, length // ratio), torch.full_like(next_pos, block_topk)
    )
    complete = complete.clamp_min(0).to(torch.int32)

    columns = torch.arange(width, dtype=torch.int64, device=device).reshape(1, width)
    is_group = columns < block_topk
    if indices is None:
        group = columns.expand(rows, width)
    else:
        safe_col = columns.clamp(max=block_topk - 1)
        selected = indices.to(torch.int64).reshape(rows, block_topk)
        # ``gather`` has the vendor's semantics: read slot ``min(column, block_topk-1)``.
        group = torch.gather(selected, 1, safe_col.expand(rows, width))
    group = torch.where(is_group & (columns < complete.reshape(rows, 1)), group,
                        torch.full_like(group, -1))
    tail_offset = columns - block_topk
    tail_start = (next_pos // ratio) * ratio
    tail_count = torch.minimum(next_pos - tail_start, torch.full_like(next_pos, ratio - 1))
    valid_tail_count = torch.minimum(tail_count, length - tail_start).clamp_min(0)
    tail = tail_start.reshape(rows, 1) + tail_offset
    valid_tail = (~is_group) & (tail_offset >= 0) & (
        tail_offset < valid_tail_count.reshape(rows, 1)
    )
    packed = torch.where(is_group, group, torch.where(valid_tail, tail, torch.full_like(tail, -1)))
    return packed.to(torch.int32)


def full_selection_rows(
    *,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    """The packed buffer a *full* selection produces: :func:`pack_rows` with the identity."""
    return pack_rows(
        positions=positions,
        lengths=lengths,
        token_to_req=token_to_req,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        indices=None,
    )


def sparse_selection_rows(
    *,
    keys: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    """The packed buffer the real (sparse) selection produces, ``keys`` being per-group scores.

    ``keys`` is ``[rows, candidate_blocks]``; this exists so a test can compare the two arms on
    the same inputs, which is the only form of "the bypass changes nothing" a CPU box can check.
    """
    block_topk = block_topk_of(token_topk, compress_ratio)
    if block_topk is None:
        raise ValueError("token_topk must be a positive multiple of compress_ratio")
    rows = int(keys.shape[0])
    picked = torch.empty((rows, block_topk), dtype=torch.int64, device=keys.device)
    for row in range(rows):
        ids = stable_ascending_topk(keys[row], block_topk)
        picked[row] = torch.cat(
            (ids, torch.full((block_topk - int(ids.numel()),), -1, dtype=torch.int64,
                             device=keys.device))
        )
    return pack_rows(
        positions=positions,
        lengths=lengths,
        token_to_req=token_to_req,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
        indices=picked,
    )


def zeros_outputs(
    rows: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    first_position_width: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The two non-fused outputs of a compress launch that did no work.

    For a row whose ``valid_row`` is false the kernel's accumulator stays zero, so it writes
    ``pooled = 0`` and ``first_positions = 0`` (``ops/triton/qwen4_exp/qsa.py:191-215, 253-254``).
    Returning zeros is therefore the *same bytes* the skipped launch would have produced, not a
    placeholder: a downstream consumer that forgot to mask reads zeros either way.
    """
    pooled = torch.zeros((int(rows), 1, int(head_dim)), dtype=dtype, device=device)
    first_positions = torch.zeros((int(rows), int(first_position_width)), dtype=torch.int64,
                                  device=device)
    return pooled, first_positions


__all__ = [
    "Decision",
    "ENV_COMPRESS_SKIP",
    "ENV_DISABLE",
    "ENV_DISABLE_COMPRESS",
    "ENV_ENABLE",
    "NAME",
    "SITES",
    "SITE_CHAIN",
    "SITE_METADATA",
    "block_topk_of",
    "ceil_div",
    "decide_compress_skip",
    "decide_indexer_bypass",
    "full_selection_rows",
    "pack_rows",
    "parse_switch",
    "selection_width",
    "sparse_selection_rows",
    "stable_ascending_topk",
    "zeros_outputs",
]
