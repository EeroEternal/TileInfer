"""CPU tests for the Qwen4 **meta fuse** (A0): transform, fail-closed gates, bitwise parity.

What is under test
------------------
* the two anchored source transforms (pure string functions; run in *every* environment);
* the fail-closed behaviour: a damaged anchor, a reordered method or a block whose moved text
  is not byte identical must bind **nothing**, not "most of it";
* bitwise parity: for the same inputs, every output tensor of the **original** vendor method is
  ``torch.equal`` to the transformed method's -- on the first (miss) call *and* on the second
  (hit) call, for a single layer, for ten layers sharing one signature, and for the case where
  the signatures differ (which must **not** hit);
* the self-proof: ``installed`` / ``hits`` / ``dupes_skipped`` / ``installed_where`` reach the
  stderr line, the manifest, the metrics column and the one-line self-report; an install that
  never hits is reported as FAILED;
* the mutual exclusion with ``step.prep.qsa`` seam 2 in both directions (design §7.4).

Two source origins
------------------
The numeric tests run against ``LIGHTNING_SRC``/``GBSA_SRC`` below: a frozen, dedented copy of
the in-service ``vllm_ascend/models/qwen4_exp/input_adapter.py`` methods (comments included,
because the transform's anchors include them).  A frozen copy is what lets the parity test run on
a box without vllm-ascend (the repo's CPU interpreter has torch but no vendor package).  The
test ``test_the_transform_matches_the_in_service_file`` runs the *same* transforms against the
installed file whenever vllm-ascend is importable, so a silent vendor update that invalidates the
anchors fails loudly on a box that has the vendor -- which is the box that would run the seam.
"""

from __future__ import annotations

import builtins
import contextlib
import importlib.util
import inspect
import sys
import textwrap
import types

import pytest

from tileinfer.bridge import qwen4_meta_fuse as MF

# --------------------------------------------------------------------------------------------
# frozen copy of the in-service methods (dedented).  Anchors are exact multi-line snippets, so
# this text is a fixture, not documentation: it is byte-identical to what ``inspect.getsource``
# returns for the methods in ``.work/qwen4/venv`` / ``.venv_v3`` at the time A0 was written.
# --------------------------------------------------------------------------------------------

LIGHTNING_SRC = '''def _prepare_lightning(
    self,
    layer: Any,
    metadata: Any,
    *,
    prepared_this_step: dict[tuple[object, ...], torch.Tensor],
) -> None:
    # QSA forward slices query rows to this existing metadata field.
    # Keep padded request capacity and use the same device boundaries as LI.
    rows = metadata.num_actual_tokens
    requests = metadata.seq_lens.shape[0]
    lengths = metadata.seq_lens[:requests]
    query_start_loc = metadata.query_start_loc[: requests + 1]
    compressed_lengths = lengths.floor_divide(GBSA_COMPRESS_RATIO)
    residual_lengths = lengths.remainder(GBSA_COMPRESS_RATIO)
    common = dict(
        cu_seqlens_q=query_start_loc.clamp_max(rows),
        seqused_k=compressed_lengths,
        cmp_residual_k=residual_lengths,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=GBSA_COMPRESS_RATIO,
    )
    head_dim = int(layer.indexer.index_head_dim)
    block_topk = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
    if int(layer.indexer.compress_ratio) != GBSA_COMPRESS_RATIO:
        raise ValueError("QSA prepared metadata requires compression ratio 4")
    signature = (
        "lightning_v2",
        int(layer.indexer.index_n_heads),
        head_dim,
        block_topk,
        requests,
        rows,
        _tensor_storage_signature(lengths),
        _tensor_storage_signature(query_start_loc),
    )
    prepared = prepared_this_step.get(signature)
    if prepared is not None:
        metadata.qsa_lightning_v2_metadata = prepared
        return
    import cann_ops_transformer  # noqa: F401

    generated = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
        layer.indexer.index_n_heads,
        1,
        head_dim,
        block_topk,
        batch_size=requests,
        **common,
    )
    metadata.qsa_lightning_v2_metadata = self._persistent_metadata(
        signature,
        generated,
    )
    prepared_this_step[signature] = metadata.qsa_lightning_v2_metadata
'''

GBSA_SRC = '''def _prepare_gbsa(
    self,
    layer: Any,
    main: Any,
    raw: Any,
    *,
    full_graph: bool,
    prepared_this_step: dict[tuple[object, ...], torch.Tensor],
) -> None:
    live_rows = int(main.num_actual_tokens)
    rows = int(raw.token_to_req.shape[0]) if full_graph else live_rows
    requests = int(raw.seq_lens.shape[0])
    token_to_req = raw.token_to_req[:rows].to(torch.int64)
    positions = raw.logical_positions[:rows]
    # Match both Python indexing and the Triton preparation kernel: a
    # negative request index addresses from the end, so graph-padding -1
    # rows use the final request rather than request zero.
    visible = torch.minimum(
        positions.add(1).clamp_min(0),
        raw.seq_lens[token_to_req],
    ).to(torch.int32)
    counts = visible.floor_divide(GBSA_COMPRESS_RATIO)
    max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
    counts = counts.clamp_max(max_groups)
    num_kv_heads = int(layer.num_kv_heads)
    signature = (
        "gbsa",
        int(layer.num_heads),
        num_kv_heads,
        int(layer.head_dim),
        max_groups,
        requests,
        rows,
        int(main.block_table.shape[1]),
        _tensor_storage_signature(raw.token_to_req[:rows]),
        _tensor_storage_signature(positions),
        _tensor_storage_signature(raw.seq_lens),
    )
    prepared = prepared_this_step.get(signature)
    if prepared is not None:
        main.qsa_gbsa_metadata = prepared
        return
    sparse_count = counts.unsqueeze(0).expand(num_kv_heads, -1).contiguous()
    # Metadata generation consumes the GBSA geometry and counts.  Selected
    # indices are produced later by LI and passed to the attention operator.
    sparse_idx = torch.zeros(
        (num_kv_heads, rows, max_groups),
        dtype=torch.int32,
        device=positions.device,
    )
    cu_q = torch.arange(rows + 1, dtype=torch.int64, device=positions.device)
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=visible,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=1,
        is_consistent_topk=False,
    )
    generated = generic_block_sparse_attention_metadata(
        sparse_idx,
        sparse_count,
        int(layer.num_heads),
        num_kv_heads,
        int(layer.head_dim),
        [1, GBSA_COMPRESS_RATIO],
        max_seqlen_q=1,
        max_seqlen_kv=int(main.block_table.shape[1] * GBSA_PAGE_SIZE),
        **common,
    )
    main.qsa_gbsa_metadata = self._persistent_metadata(
        signature,
        generated,
    )
    prepared_this_step[signature] = main.qsa_gbsa_metadata
'''

_ENV_NAMES = (
    "TILEINFER_QWEN4_META_FUSE",
    "TILEINFER_DISABLE_QWEN4_META_FUSE",
    "TILEINFER_QWEN4_META_FUSE_MANIFEST",
    "TILEINFER_QWEN4_META_FUSE_MANIFEST_EVERY",
    "TILEINFER_STEP_PREP_QSA",
    "TILEINFER_DISABLE_QWEN4_STEP_PREP",
    "TILEINFER_QWEN4_META_FUSE_CONTROL",
    "TILEINFER_QWEN4_META_FUSE_POLL_EVERY",
)


@pytest.fixture(autouse=True)
def _clean_seam(monkeypatch):
    """Every test starts and ends with no seam state, no counters and no switches."""
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    # ``step.prep.qsa`` became **default-on** (R103 PASS, -210 us/step).  Deleting the env var
    # is no longer enough to keep this seam's arm free: the two seams are mutually exclusive
    # and step-prep binds first, so meta_fuse would be refused as ``conflict``.  Opt out
    # explicitly instead of relying on the old default-off.
    monkeypatch.setenv("TILEINFER_STEP_PREP_QSA", "0")
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_STEP_PREP", raising=False)
    # Environment alone is not enough: step-prep's gbsa seam is a ``setattr`` on the vendor
    # adapter class, so an install performed by an earlier test (bring-up suite) stays bound and
    # makes this seam refuse with ``conflict``.  Unbind it explicitly.
    from tileinfer.bridge import qwen4_step_prep as SP

    SP.reset_state()
    MF.reset_state()
    MF._MANIFEST_EVERY = 0
    MF._MANIFEST_DUMPED = False
    yield
    MF.reset_state()
    MF._MANIFEST_EVERY = 0
    MF._MANIFEST_DUMPED = False
    try:
        from tileinfer.bridge import metrics as metrics_mod

        metrics_mod.record_meta_fuse(None)
        metrics_mod.reset()
    except Exception:  # pragma: no cover - metrics must never break a test
        pass


def _torch():
    return pytest.importorskip("torch", reason="this lane needs torch for the tensor assertions")


# --------------------------------------------------------------------------------------------
# transforms: the move, the direction, and the fail-closed gates
# --------------------------------------------------------------------------------------------

def test_lightning_transform_moves_the_chain_after_the_lookup():
    anchors: dict = {}
    out = MF.transform_lightning_source(LIGHTNING_SRC, anchors)
    assert anchors == {
        "lightning_arithmetic": 1,
        "lightning_signature": 1,
        "lightning_lookup": 1,
    }
    compile(out, "<test lightning>", "exec")
    # the chain appears once, after the lookup, before the miss path
    assert out.count("compressed_lengths = lengths.floor_divide") == 1
    assert out.count("residual_lengths = lengths.remainder") == 1
    assert out.count("query_start_loc.clamp_max(rows)") == 1
    assert out.count("_tileinfer_meta_fuse_hit_lightning()") == 1
    lookup = out.index("prepared_this_step.get(signature)")
    assert lookup < out.index("compressed_lengths = lengths.floor_divide")
    assert out.index("compressed_lengths =") < out.index("import cann_ops_transformer")
    # the hit branch is the vendor branch plus one counter call, in that order
    assert MF._LIGHTNING_LOOKUP_FUSED.replace(
        "        _tileinfer_meta_fuse_hit_lightning()\n", ""
    ) == MF._LIGHTNING_LOOKUP
    assert "metadata.qsa_lightning_v2_metadata = prepared" in out
    # the rest is byte identical
    for kept in (
        "rows = metadata.num_actual_tokens",
        "requests = metadata.seq_lens.shape[0]",
        'signature = (\n        "lightning_v2",',
        "generated = torch.ops.cann_ops_transformer.lightning_indexer_metadata(",
        "prepared_this_step[signature] = metadata.qsa_lightning_v2_metadata",
    ):
        assert kept in out


def test_gbsa_transform_hoists_only_the_view_and_the_host_int():
    anchors: dict = {}
    out = MF.transform_gbsa_source(GBSA_SRC, anchors)
    assert anchors == {"gbsa_arithmetic": 1, "gbsa_signature": 1, "gbsa_lookup": 1}
    compile(out, "<test gbsa>", "exec")
    # the dispatching chain is after the lookup
    assert out.index("prepared_this_step.get(signature)") < out.index("raw.seq_lens[token_to_req]")
    # ... exactly once, and before its first consumer
    assert out.count("raw.seq_lens[token_to_req]") == 1
    assert out.count("positions.add(1)") == 1
    assert out.count("counts = visible.floor_divide") == 1
    assert out.index("raw.seq_lens[token_to_req]") < out.index("sparse_count = counts.unsqueeze(0)")
    # the two non-dispatching statements stay before the signature that reads them
    assert out.index("positions = raw.logical_positions[:rows]") < out.index('signature = (\n        "gbsa"')
    assert out.index("max_groups = int(layer.indexer.token_topk") < out.index('signature = (\n        "gbsa"')
    # the moved text is the vendor block minus those two lines -- the transform derives this
    assert out.count(MF._GBSA_MOVED) == 1
    assert MF._GBSA_LOOKUP_FUSED.replace(
        "        _tileinfer_meta_fuse_hit_gbsa()\n", ""
    ) == MF._GBSA_LOOKUP
    # the rest of the method is untouched
    for kept in (
        "num_kv_heads = int(layer.num_kv_heads)",
        "sparse_idx = torch.zeros(",
        "cu_q = torch.arange(rows + 1",
        "generated = generic_block_sparse_attention_metadata(",
        "prepared_this_step[signature] = main.qsa_gbsa_metadata",
    ):
        assert kept in out


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(lambda s: s.replace(MF._LIGHTNING_ARITH, "", 1), id="missing-chain"),
        pytest.param(lambda s: s.replace(MF._LIGHTNING_ARITH, MF._LIGHTNING_ARITH * 2, 1),
                     id="duplicated-chain"),
        pytest.param(lambda s: s.replace(MF._LIGHTNING_LOOKUP, "", 1), id="missing-lookup"),
        pytest.param(lambda s: s.replace("_tensor_storage_signature(lengths)",
                                         "sig(lengths)", 1), id="signature-drift"),
        pytest.param(lambda s: GBSA_SRC, id="wrong-method"),
        pytest.param(lambda s: s.replace("    if prepared is not None:\n"
                                         "        metadata.qsa_lightning_v2_metadata = prepared\n"
                                         "        return\n",
                                         "", 1), id="missing-hit-return"),
    ],
)
def test_lightning_transform_fails_closed_on_drift(damage):
    with pytest.raises(RuntimeError, match="anchor"):
        MF.transform_lightning_source(damage(LIGHTNING_SRC))


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(lambda s: s.replace(MF._GBSA_BLOCK, "", 1), id="missing-block"),
        pytest.param(lambda s: s.replace(MF._GBSA_BLOCK, MF._GBSA_BLOCK * 2, 1),
                     id="duplicated-block"),
        pytest.param(lambda s: s.replace("        positions.add(1).clamp_min(0),",
                                         "        positions.add(1).clamp_(min=0),", 1),
                     id="chain-drift"),
        pytest.param(lambda s: s.replace(MF._GBSA_LOOKUP, "", 1), id="missing-lookup"),
        pytest.param(lambda s: s.replace("        max_groups,\n", "", 1),
                     id="signature-drift"),
        pytest.param(lambda s: LIGHTNING_SRC, id="wrong-method"),
    ],
)
def test_gbsa_transform_fails_closed_on_drift(damage):
    with pytest.raises(RuntimeError, match="anchor"):
        MF.transform_gbsa_source(damage(GBSA_SRC))


def test_a_transform_whose_input_is_already_transformed_refuses_a_second_pass():
    once = MF.transform_lightning_source(LIGHTNING_SRC)
    with pytest.raises(RuntimeError):
        # The anchors are gone on the output; a transform that "succeeds" on its own output
        # cannot detect drift, so it must fail closed instead.
        MF.transform_lightning_source(once)
    once_g = MF.transform_gbsa_source(GBSA_SRC)
    with pytest.raises(RuntimeError):
        MF.transform_gbsa_source(once_g)


def test_gbsa_transform_refuses_a_block_shape_it_cannot_move_verbatim(monkeypatch):
    """The structural self-check: if the vendor block is not the block this transform knows,
    the moved text would not be byte identical, and that must be a hard error."""
    damaged = MF._GBSA_MOVED.replace("positions.add(1)", "positions.add(2)")
    monkeypatch.setattr(MF, "_GBSA_MOVED", damaged)
    with pytest.raises(RuntimeError, match="anchor_shape"):
        MF.transform_gbsa_source(GBSA_SRC)


def test_a_two_statement_change_is_not_silently_accepted():
    """Anchor order is checked, not assumed: a source that already has the lookup first is not
    "half transformed", it is a different method, and the transform must say so."""
    reordered = LIGHTNING_SRC.replace(MF._LIGHTNING_ARITH, "", 1).replace(
        MF._LIGHTNING_LOOKUP, MF._LIGHTNING_LOOKUP + MF._LIGHTNING_ARITH, 1
    )
    with pytest.raises(RuntimeError, match="anchor_order"):
        MF.transform_lightning_source(reordered)


def test_the_transform_matches_the_in_service_file():
    """Design §6.3 "CPU 变换自检": the anchors must hit the *installed* file exactly once.

    Skipped when vllm-ascend is not importable (the repo's CPU interpreter).  This is the test
    that turns a vendor upgrade into a red test instead of a silent 55-launch step.
    """
    IA = pytest.importorskip(
        "vllm_ascend.models.qwen4_exp.input_adapter",
        reason="vllm-ascend not importable on this box",
    )
    cls = IA.Qwen4ExpPreparedInputAdapter
    for name, transform, labels in (
        ("_prepare_lightning", MF.transform_lightning_source,
         {"lightning_arithmetic", "lightning_signature", "lightning_lookup"}),
        ("_prepare_gbsa", MF.transform_gbsa_source,
         {"gbsa_arithmetic", "gbsa_signature", "gbsa_lookup"}),
    ):
        anchors: dict = {}
        out = transform(inspect.getsource(getattr(cls, name)), anchors)
        assert set(anchors) == labels, anchors
        assert set(anchors.values()) == {1}, anchors
        compile(out, "<live>", "exec")


# --------------------------------------------------------------------------------------------
# a stand-in vendor module: the frozen source above, real torch, and a fake operator boundary
# --------------------------------------------------------------------------------------------

_FAKE_HEAD = '''\
"""Autogenerated stand-in for vllm_ascend.models.qwen4_exp.input_adapter (CPU only)."""
from __future__ import annotations

from typing import Any

import torch as _real_torch

GBSA_COMPRESS_RATIO = 4
GBSA_PAGE_SIZE = 64


class _CannOps:
    """The only device boundary of the seam: deterministic, and a function of every input."""

    def lightning_indexer_metadata(self, *args, **kwargs):
        parts = [kwargs["cu_seqlens_q"], kwargs["seqused_k"], kwargs["cmp_residual_k"]]
        return torch.cat(
            [part.reshape(-1).to(_real_torch.int64) for part in parts]
        ).to(_real_torch.int32).unsqueeze(0)


class _Ops:
    cann_ops_transformer = _CannOps()


class _TorchProxy:
    """Real torch, except ``ops``: the CANN extension does not exist on a CPU box."""

    ops = _Ops()

    def __getattr__(self, name):
        return getattr(_real_torch, name)


torch = _TorchProxy()


def _tensor_storage_signature(tensor):
    return (
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
    )


def generic_block_sparse_attention_metadata(
    sparse_idx, sparse_count, num_heads, num_kv_heads, head_dim, compress_ratio,
    *, max_seqlen_q, max_seqlen_kv, **common,
):
    parts = [
        sparse_count.reshape(-1).to(_real_torch.int64),
        common["seqused_kv"].reshape(-1).to(_real_torch.int64),
        common["cu_seqlens_q"].reshape(-1).to(_real_torch.int64),
    ]
    return torch.cat(parts).to(_real_torch.int32).unsqueeze(0)


class _AdapterBase:
    def __init__(self):
        self._metadata_buffers = {}

    def _persistent_metadata(self, signature, generated):
        kind = str(signature[0]) if signature else "operator"
        key = (*signature, generated.dtype, generated.device)
        buffer = self._metadata_buffers.get(key)
        if buffer is None:
            buffer = _real_torch.empty_like(generated)
            self._metadata_buffers[key] = buffer
        elif buffer.shape != generated.shape:
            raise RuntimeError(f"QSA {kind} metadata shape changed for a fixed graph signature")
        buffer.copy_(generated)
        return buffer

    def prepare_attention_metadata(self, metadata, *, full_graph):
        """One call per decode step, like the vendor loop (the toggle's poll anchor)."""
        prepared_this_step = metadata["prepared_this_step"]
        case = metadata["case"]
        for layer in metadata["layers"]:
            self._prepare_lightning(layer, case.meta, prepared_this_step=prepared_this_step)
            self._prepare_gbsa(
                layer, case.main, case.raw,
                full_graph=full_graph,
                prepared_this_step=prepared_this_step,
            )

'''

_FAKE_TAIL = '''

class Qwen4ExpPreparedInputAdapter(_AdapterBase):
    """The class the installer binds (subclass, so the base methods stay pristine)."""


class VendorAdapter(_AdapterBase):
    """The vendor arm: the same methods, untouched."""


class FusedAdapter(_AdapterBase):
    """The fused arm: the same methods, transformed and bound by ``MF._bind``."""


class BrokenAdapter(_AdapterBase):
    pass
'''


def _build_adapter_module(tmp_path, name="tileinfer_fake_input_adapter",
                          lightning=None, gbsa=None):
    """Write and import a vendor-shaped module so ``inspect.getsource`` works on its methods."""
    methods = (lightning if lightning is not None else LIGHTNING_SRC) + "\n" + (
        gbsa if gbsa is not None else GBSA_SRC
    )
    source = _FAKE_HEAD + textwrap.indent(methods, "    ") + _FAKE_TAIL
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _install_fake_vendor(monkeypatch, module):
    """Make ``import vllm_ascend.models.qwen4_exp.input_adapter`` resolve to ``module``."""
    root = types.ModuleType("vllm_ascend")
    models = types.ModuleType("vllm_ascend.models")
    qwen4 = types.ModuleType("vllm_ascend.models.qwen4_exp")
    root.models = models
    models.qwen4_exp = qwen4
    qwen4.input_adapter = module
    root.__path__ = []  # type: ignore[attr-defined]
    models.__path__ = []  # type: ignore[attr-defined]
    qwen4.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm_ascend", root)
    monkeypatch.setitem(sys.modules, "vllm_ascend.models", models)
    monkeypatch.setitem(sys.modules, "vllm_ascend.models.qwen4_exp", qwen4)
    monkeypatch.setitem(sys.modules, MF._VENDOR_INPUT_ADAPTER, module)


# --------------------------------------------------------------------------------------------
# the two arms on the same inputs: every output tensor must be torch.equal
# --------------------------------------------------------------------------------------------

_SEQ_LENS = (7, 8, 4, 3, 32768, 5, 1, 9, 2, 11, 6, 13, 12, 15, 10, 16)
_TOKEN_TO_REQ = (-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
_POSITIONS = (-1, 0, 1, 3, 4, 7, 8, 2, 9, 5, 6, 10, 11, 12, 13, 14)


def _layer(token_topk=2048, compress_ratio=4, index_head_dim=128, num_heads=32,
           num_kv_heads=8, head_dim=128):
    indexer = types.SimpleNamespace(
        index_head_dim=index_head_dim,
        index_n_heads=64,
        token_topk=token_topk,
        compress_ratio=compress_ratio,
    )
    return types.SimpleNamespace(
        indexer=indexer,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )


def _case(torch, *, requests=8, rows=8, full_graph=False, block_cols=16):
    """One decode step's inputs.  Fresh tensors per call, so the two arms are independent."""
    seq_lens = torch.tensor(_SEQ_LENS[:requests], dtype=torch.int32)
    query_start_loc = torch.arange(requests + 1, dtype=torch.int32)
    token_to_req = torch.tensor(_TOKEN_TO_REQ[:rows], dtype=torch.int32)
    logical_positions = torch.tensor(_POSITIONS[:rows], dtype=torch.int64)
    raw = types.SimpleNamespace(
        token_to_req=token_to_req,
        logical_positions=logical_positions,
        seq_lens=seq_lens,
    )
    meta = types.SimpleNamespace(
        num_actual_tokens=rows,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        qsa_lightning_v2_metadata=None,
    )
    main = types.SimpleNamespace(
        num_actual_tokens=rows,
        block_table=torch.zeros((requests, block_cols), dtype=torch.int32),
        qsa_gbsa_metadata=None,
    )
    return types.SimpleNamespace(
        compressed=object(),
        raw=raw,
        meta=meta,
        main=main,
        prepared={},
        full_graph=full_graph,
        requests=requests,
        rows=rows,
    )


@contextlib.contextmanager
def _stub_cann_package():
    """Shield the process from the vendor source's own ``import cann_ops_transformer``.

    That import sits on the miss path next to the CANN operator call.  On a box where the real
    CANN package is installed it registers a ``TORCH_LIBRARY`` for the namespace, which then
    breaks any later test that wants to register one itself (``test_cann_sig_adapter.py`` does
    exactly that: ``torch.library.Library("cann_ops_transformer", "DEF")``).  The seam is not
    what we are testing there, so a throw-away stub keeps the vendor source verbatim.
    """
    if "cann_ops_transformer" in sys.modules:
        yield
        return
    sys.modules["cann_ops_transformer"] = types.ModuleType("cann_ops_transformer")
    try:
        yield
    finally:
        sys.modules.pop("cann_ops_transformer", None)


def _run(adapter, layers, case):
    """Call both methods per layer and snapshot what each layer attached."""
    out = []
    with _stub_cann_package():
        for layer in layers:
            adapter._prepare_lightning(layer, case.meta, prepared_this_step=case.prepared)
            lightning = case.meta.qsa_lightning_v2_metadata
            adapter._prepare_gbsa(
                layer, case.main, case.raw,
                full_graph=case.full_graph,
                prepared_this_step=case.prepared,
            )
            gbsa = case.main.qsa_gbsa_metadata
            out.append((lightning, gbsa))
    return out


def _assert_tensors_equal(left, right):
    assert left is not None and right is not None
    assert left.shape == right.shape, (left.shape, right.shape)
    assert left.dtype == right.dtype, (left.dtype, right.dtype)
    assert left.device == right.device, (left.device, right.device)
    assert _torch().equal(left, right), "output tensor is not bitwise identical"


def _bind_fused(module):
    return MF._bind(module.FusedAdapter, vars(module))


@pytest.mark.parametrize("requests,rows", [(1, 1), (8, 8), (16, 16), (8, 0)])
def test_bitwise_parity_of_both_arms_on_a_single_layer(tmp_path, requests, rows):
    module = _build_adapter_module(tmp_path)
    _bind_fused(module)
    layers = [_layer()]
    vendor_case = _case(_torch(), requests=requests, rows=rows)
    fused_case = _case(_torch(), requests=requests, rows=rows)

    vendor_out = _run(module.VendorAdapter(), layers, vendor_case)
    fused_out = _run(module.FusedAdapter(), layers, fused_case)

    _assert_tensors_equal(vendor_out[0][0], fused_out[0][0])
    _assert_tensors_equal(vendor_out[0][1], fused_out[0][1])
    # a single layer is one miss per method: nothing to dedupe yet
    assert MF._COUNTERS["meta_fuse_calls"] == 2
    assert MF._COUNTERS["meta_fuse_hits"] == 0


def test_bitwise_parity_for_ten_layers_sharing_one_signature(tmp_path):
    module = _build_adapter_module(tmp_path)
    _bind_fused(module)
    layers = [_layer() for _ in range(10)]
    vendor_out = _run(module.VendorAdapter(), layers, _case(_torch()))
    fused_out = _run(module.FusedAdapter(), layers, _case(_torch()))

    assert len(fused_out) == 10
    for (vendor_light, vendor_gbsa), (fused_light, fused_gbsa) in zip(vendor_out, fused_out):
        _assert_tensors_equal(vendor_light, fused_light)
        _assert_tensors_equal(vendor_gbsa, fused_gbsa)
    # all ten layers must attach the *same* metadata within one arm (that is the premise)
    for index in range(1, 10):
        _assert_tensors_equal(fused_out[0][0], fused_out[index][0])
        _assert_tensors_equal(fused_out[0][1], fused_out[index][1])

    counters = MF._COUNTERS
    assert counters["meta_fuse_calls"] == 20
    assert counters["meta_fuse_hits"] == 18          # nine per method
    assert counters["meta_fuse_dupes_skipped"] == 9 * MF._LIGHTNING_OPS + 9 * MF._GBSA_OPS
    assert counters["meta_fuse_misses"] == 2
    from tileinfer.providers.capability import qwen4_meta_fuse as Q4

    before, after = Q4.launch_budget(10)
    assert (before, after) == (110, 11)
    assert before - counters["meta_fuse_dupes_skipped"] == after


def test_the_real_vendor_class_accepts_the_binding(tmp_path):
    """When the vendor package is importable, bind the **real** class.

    A subclass is used so the process-wide class stays untouched; the two methods are the real
    source, ``_persistent_metadata`` is the real one, and only the two CANN/device boundaries are
    the same CPU stand-ins as above.  This is the "use the real class when you can" arm of the
    parity test; it is skipped where vllm-ascend is absent (the repo's default CPU interpreter).
    """
    IA = pytest.importorskip(
        "vllm_ascend.models.qwen4_exp.input_adapter",
        reason="vllm-ascend not importable on this box",
    )
    fake = _build_adapter_module(tmp_path)

    class Fused(IA.Qwen4ExpPreparedInputAdapter):
        pass

    class Original(IA.Qwen4ExpPreparedInputAdapter):
        pass

    namespace = dict(vars(IA))
    namespace["torch"] = fake.torch
    namespace["generic_block_sparse_attention_metadata"] = (
        fake.generic_block_sparse_attention_metadata
    )
    anchors = MF._bind(Fused, namespace)
    assert set(anchors) == {"_prepare_lightning", "_prepare_gbsa"}
    # the base class is untouched: only the subclass carries the wrappers
    assert getattr(Fused, "_prepare_lightning") is not getattr(
        IA.Qwen4ExpPreparedInputAdapter, "_prepare_lightning")

    # The vendor arm must run the same real source through the same stand-in namespace: the
    # untouched method would call the absent CANN operator.  Exec'ing the original source is the
    # strongest form of "compare against what the vendor wrote".
    vendor_namespace = dict(namespace)
    for name in ("_prepare_lightning", "_prepare_gbsa"):
        source = textwrap.dedent(
            inspect.getsource(getattr(IA.Qwen4ExpPreparedInputAdapter, name))
        )
        exec(compile(source, f"<vendor {name}>", "exec"), vendor_namespace)  # noqa: S102
        setattr(Original, name, vendor_namespace[name])

    def instance(cls):
        obj = object.__new__(cls)          # __init__ wants a whole model; these two methods
        obj._metadata_buffers = {}         # only need the buffer cache
        return obj

    layers = [_layer() for _ in range(10)]
    vendor_out = _run(instance(Original), layers, _case(_torch()))
    fused_out = _run(instance(Fused), layers, _case(_torch()))
    for (vendor_light, vendor_gbsa), (fused_light, fused_gbsa) in zip(vendor_out, fused_out):
        _assert_tensors_equal(vendor_light, fused_light)
        _assert_tensors_equal(vendor_gbsa, fused_gbsa)
    assert MF._COUNTERS["meta_fuse_calls"] == 20
    assert MF._COUNTERS["meta_fuse_hits"] == 18


def test_the_second_call_on_the_same_step_is_a_hit_and_still_bitwise(tmp_path):
    module = _build_adapter_module(tmp_path)
    _bind_fused(module)
    layers = [_layer() for _ in range(10)]
    vendor_case = _case(_torch())
    fused_case = _case(_torch())

    first_vendor = _run(module.VendorAdapter(), layers, vendor_case)
    first_fused = _run(module.FusedAdapter(), layers, fused_case)
    # the same ``prepared_this_step``, i.e. the second pass is a pure cache hit
    second_vendor = _run(module.VendorAdapter(), layers, vendor_case)
    second_fused = _run(module.FusedAdapter(), layers, fused_case)

    for vendor_pass, fused_pass in ((first_vendor, first_fused), (second_vendor, second_fused)):
        for (vendor_light, vendor_gbsa), (fused_light, fused_gbsa) in zip(vendor_pass, fused_pass):
            _assert_tensors_equal(vendor_light, fused_light)
            _assert_tensors_equal(vendor_gbsa, fused_gbsa)
    for (light_a, gbsa_a), (light_b, gbsa_b) in zip(first_fused, second_fused):
        _assert_tensors_equal(light_a, light_b)
        _assert_tensors_equal(gbsa_a, gbsa_b)
    # pass 1: 18 hits; pass 2: every call hits (20).  No miss on a warm step.
    assert MF._COUNTERS["meta_fuse_hits"] == 38
    assert MF._COUNTERS["meta_fuse_misses"] == 2


def test_a_different_signature_is_not_deduplicated(tmp_path):
    """The dedup key must still discriminate: two layers with different constants compute twice.

    This is the anti-false-dedup test -- if the move ever made a hit unconditional, this is the
    case that silently returns the wrong layer's metadata.
    """
    module = _build_adapter_module(tmp_path)
    _bind_fused(module)
    layers = [_layer(token_topk=2048), _layer(token_topk=1024)]
    vendor_case = _case(_torch())
    fused_case = _case(_torch())
    for case in (vendor_case, fused_case):
        # long context + large positions so the `clamp_max(max_groups)` actually binds:
        # token_topk 2048 -> 512 vs token_topk 1024 -> 256, i.e. visibly different counts
        case.raw.seq_lens.fill_(32768)
        case.raw.logical_positions.fill_(4095)
    vendor_out = _run(module.VendorAdapter(), layers, vendor_case)
    fused_out = _run(module.FusedAdapter(), layers, fused_case)
    for (vendor_light, vendor_gbsa), (fused_light, fused_gbsa) in zip(vendor_out, fused_out):
        _assert_tensors_equal(vendor_light, fused_light)
        _assert_tensors_equal(vendor_gbsa, fused_gbsa)
    assert MF._COUNTERS["meta_fuse_calls"] == 4
    assert MF._COUNTERS["meta_fuse_hits"] == 0
    assert MF._COUNTERS["meta_fuse_misses"] == 4
    # and the two layers really did produce different metadata (otherwise the case proves nothing)
    assert not _torch().equal(fused_out[0][1], fused_out[1][1])


def test_an_in_place_value_change_keeps_the_vendor_cache_semantics(tmp_path):
    """A0 must not change *what the cache keys on*: the vendor signature is storage-based.

    Within one step the tensors are the same storages, so a second layer hits the same entry
    even after an in-place value change -- in **both** arms.  The test pins that the two arms
    agree; if someone "fixes" the signature to include values, the two arms diverge here.
    """
    torch = _torch()
    module = _build_adapter_module(tmp_path)
    _bind_fused(module)
    layers = [_layer(), _layer()]
    vendor_case = _case(torch)
    fused_case = _case(torch)

    vendor_first = _run(module.VendorAdapter(), layers[:1], vendor_case)
    fused_first = _run(module.FusedAdapter(), layers[:1], fused_case)
    _assert_tensors_equal(vendor_first[0][0], fused_first[0][0])
    _assert_tensors_equal(vendor_first[0][1], fused_first[0][1])

    for case in (vendor_case, fused_case):
        case.raw.seq_lens.add_(1)          # same storage, new values
        case.raw.logical_positions.add_(1)
    hits_before = MF._COUNTERS["meta_fuse_hits"]
    vendor_second = _run(module.VendorAdapter(), layers[1:], vendor_case)
    fused_second = _run(module.FusedAdapter(), layers[1:], fused_case)
    _assert_tensors_equal(vendor_second[0][0], fused_second[0][0])
    _assert_tensors_equal(vendor_second[0][1], fused_second[0][1])
    assert MF._COUNTERS["meta_fuse_hits"] == hits_before + 2  # both methods hit
    assert torch.equal(fused_second[0][0], fused_first[0][0])


def test_full_graph_rows_come_from_the_padded_token_to_req(tmp_path):
    """``full_graph=True`` takes ``rows`` from ``token_to_req``, not from ``num_actual_tokens``.

    The seam must not change that boundary: the two arms agree, and the counter set is the
    same shape as the non-graph case.
    """
    torch = _torch()
    module = _build_adapter_module(tmp_path)
    _bind_fused(module)

    def case():
        item = _case(torch, requests=8, rows=8, full_graph=True)
        # padded token_to_req: 16 rows, values are *request* indices in [-requests, requests)
        item.raw.token_to_req = torch.tensor(
            [-1, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
        item.raw.logical_positions = torch.tensor(_POSITIONS[:16], dtype=torch.int64)
        item.main.num_actual_tokens = 8       # the live rows, deliberately smaller than 16
        item.meta.num_actual_tokens = 8
        return item

    vendor_case, fused_case = case(), case()
    vendor_out = _run(module.VendorAdapter(), [_layer()], vendor_case)
    fused_out = _run(module.FusedAdapter(), [_layer()], fused_case)
    _assert_tensors_equal(vendor_out[0][0], fused_out[0][0])
    _assert_tensors_equal(vendor_out[0][1], fused_out[0][1])
    # sparse_count is counts(16) broadcast over num_kv_heads(8) -> 128, plus seqused_kv(16)
    # and cu_seqlens_q(17); one int32 row
    assert fused_out[0][1].shape == (1, 8 * 16 + 16 + 17)
    assert MF._COUNTERS["meta_fuse_calls"] == 2


# --------------------------------------------------------------------------------------------
# install gates: default off, disable arm, drift, atomicity
# --------------------------------------------------------------------------------------------

def test_default_off_binds_nothing_and_imports_nothing(monkeypatch):
    from tileinfer.bridge import qwen4_meta_fuse as module

    original_import = builtins.__import__

    def _poisoned(name, *args, **kwargs):
        if "vllm_ascend" in name:
            raise AssertionError(f"install() imported {name} while the seam is off")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _poisoned)
    state = module.install()
    assert state["installed"] is False
    assert state["reason"].startswith("disabled by default")
    assert state["reason"].endswith("TILEINFER_QWEN4_META_FUSE=1 to opt in")
    # default off means no column in a metrics dump either
    from tileinfer.bridge import metrics as metrics_mod

    assert metrics_mod.COUNTERS.snapshot()["meta_fuse"] == {}


def test_the_rollback_switch_wins_over_the_enable_switch(tmp_path, monkeypatch):
    module = _build_adapter_module(tmp_path)
    _install_fake_vendor(monkeypatch, module)
    monkeypatch.setenv("TILEINFER_QWEN4_META_FUSE", "1")
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_META_FUSE", "1")
    state = MF.install()
    assert state["installed"] is False
    assert state["reason"].startswith("disabled by TILEINFER_DISABLE_QWEN4_META_FUSE")
    adapter_cls = module.Qwen4ExpPreparedInputAdapter
    assert adapter_cls._prepare_gbsa is module._AdapterBase._prepare_gbsa


def test_a_drifted_method_binds_neither_method(tmp_path, monkeypatch):
    """Fail closed means *atomic*: one good anchor and one bad one must bind nothing."""
    damaged = GBSA_SRC.replace("    counts = counts.clamp_max(max_groups)\n", "", 1)
    module = _build_adapter_module(tmp_path, lightning=LIGHTNING_SRC, gbsa=damaged)
    _install_fake_vendor(monkeypatch, module)
    monkeypatch.setenv("TILEINFER_QWEN4_META_FUSE", "1")
    before = {
        name: getattr(module.Qwen4ExpPreparedInputAdapter, name)
        for name in ("_prepare_lightning", "_prepare_gbsa")
    }
    state = MF.install()
    assert state["installed"] is False
    assert "anchor" in state["reason"]
    assert state["transform"] == "failed"
    for name, original in before.items():
        assert getattr(module.Qwen4ExpPreparedInputAdapter, name) is original, name


def test_a_missing_vendor_module_fails_closed_with_a_reason(monkeypatch):
    monkeypatch.setenv("TILEINFER_QWEN4_META_FUSE", "1")
    real_import = builtins.__import__

    def _no_vendor(name, *args, **kwargs):
        if "vllm_ascend.models.qwen4_exp.input_adapter" in name:
            raise ModuleNotFoundError("no vllm_ascend on this box")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_vendor)
    state = MF.install()
    assert state["installed"] is False
    assert "fail-closed: cannot import" in state["reason"]


# --------------------------------------------------------------------------------------------
# self-proof: the four fields, in all four places
# --------------------------------------------------------------------------------------------

def _install_and_drive(module, monkeypatch, *, layers=10):
    _install_fake_vendor(monkeypatch, module)
    monkeypatch.setenv("TILEINFER_QWEN4_META_FUSE", "1")
    state = MF.install()
    assert state["installed"] is True
    case = _case(_torch())
    adapter = module.Qwen4ExpPreparedInputAdapter()
    out = _run(adapter, [_layer() for _ in range(layers)], case)
    return state, adapter, out


def test_install_reports_the_four_fields_on_stderr(tmp_path, monkeypatch, capsys):
    module = _build_adapter_module(tmp_path)
    _install_and_drive(module, monkeypatch)
    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if line.startswith("TILEINFER_QWEN4_META_FUSE ")]
    assert lines, err
    line = lines[-1]
    assert "installed=1" in line
    assert "hits=0" in line
    assert "dupes_skipped=0" in line
    assert "installed_where=Qwen4ExpPreparedInputAdapter._prepare_lightning+" \
           "Qwen4ExpPreparedInputAdapter._prepare_gbsa" in line
    assert "hits counted from the first decode step" in line


def test_state_metrics_manifest_and_selfreport_carry_hits(tmp_path, monkeypatch, capsys):
    module = _build_adapter_module(tmp_path)
    state, _adapter, _out = _install_and_drive(module, monkeypatch)

    assert state["installed_where"] == (
        "Qwen4ExpPreparedInputAdapter._prepare_lightning+"
        "Qwen4ExpPreparedInputAdapter._prepare_gbsa"
    )
    assert state["anchors"] == {
        "_prepare_lightning": {"lightning_arithmetic": 1, "lightning_signature": 1,
                              "lightning_lookup": 1},
        "_prepare_gbsa": {"gbsa_arithmetic": 1, "gbsa_signature": 1, "gbsa_lookup": 1},
    }

    health = MF.health()
    assert health["verdict"] == "installed"
    assert health["ok"] is True
    assert (health["calls"], health["hits"], health["misses"]) == (20, 18, 2)
    assert health["dupes_skipped"] == 99
    assert health["hit_ratio"] == 0.9
    assert health["installed_where"] == state["installed_where"]

    from tileinfer.bridge import metrics as metrics_mod

    snapshot = metrics_mod.COUNTERS.snapshot()
    assert snapshot["meta_fuse"]["health"]["hits"] == 18
    assert snapshot["meta_fuse"]["state"]["installed_where"] == state["installed_where"]
    assert snapshot["meta_fuse"]["identity"]["lightning"] is True

    MF._write_manifest("test")
    err = capsys.readouterr().err
    payload = err.split("TILEINFER_QWEN4_META_FUSE_MANIFEST ", 1)[1].splitlines()[0]
    import json

    manifest = json.loads(payload)
    assert manifest["seam"] == "meta_fuse"
    assert manifest["health"]["hits"] == 18
    assert manifest["counters"]["meta_fuse_dupes_skipped"] == 99
    assert manifest["state"]["installed_where"] == state["installed_where"]
    assert manifest["numeric_contract"] and len(manifest["numeric_contract"]) == 5

    from tileinfer.bridge import selfreport

    rows = {row["feature"]: row for row in selfreport.feature_states()}
    assert "meta_fuse" in rows
    assert rows["meta_fuse"]["installed"] is True
    assert "hits=18" in rows["meta_fuse"]["reason"]
    assert "dupes_skipped=99" in rows["meta_fuse"]["reason"]
    assert state["installed_where"] in rows["meta_fuse"]["reason"]
    assert "meta_fuse=" in selfreport.report_line(selfreport.feature_states())


def test_an_install_that_never_hits_is_reported_as_failed(tmp_path, monkeypatch):
    module = _build_adapter_module(tmp_path)
    _install_fake_vendor(monkeypatch, module)
    monkeypatch.setenv("TILEINFER_QWEN4_META_FUSE", "1")
    assert MF.install()["installed"] is True

    # never called yet: not a failure, but not proof either
    health = MF.health()
    assert health["verdict"] == "installed-but-never-called"
    assert health["ok"] is False

    # a call that cannot dedupe: two layers with different signatures -> hits == 0
    case = _case(_torch())
    adapter = module.Qwen4ExpPreparedInputAdapter()
    _run(adapter, [_layer(token_topk=2048), _layer(token_topk=1024)], case)
    health = MF.health()
    assert health["calls"] == 4 and health["hits"] == 0
    assert health["verdict"] == "installed-without-hits"
    assert health["ok"] is False

    from tileinfer.bridge import selfreport

    rows = {row["feature"]: row for row in selfreport.feature_states()}
    reason = rows["meta_fuse"]["reason"]
    assert "hits=0" in reason
    assert "FAILED install" in reason
    assert rows["meta_fuse"]["installed"] is True
    assert rows["meta_fuse"]["state"]["verified"] is False


def test_a_short_hit_ratio_is_below_the_pre_registered_band(tmp_path, monkeypatch):
    """``hits/calls >= 0.85`` is part of the verdict (design §7.3), not decoration."""
    module = _build_adapter_module(tmp_path)
    _install_fake_vendor(monkeypatch, module)
    monkeypatch.setenv("TILEINFER_QWEN4_META_FUSE", "1")
    assert MF.install()["installed"] is True
    case = _case(_torch())
    adapter = module.Qwen4ExpPreparedInputAdapter()
    # two layers share a signature (one hit per method), two more share another one: 8 calls,
    # 4 hits -> 0.5, below the 0.85 band even though the seam is working
    _run(adapter, [_layer(), _layer(), _layer(token_topk=1024), _layer(token_topk=1024)], case)
    health = MF.health()
    assert health["calls"] == 8 and health["hits"] == 4
    assert health["hit_ratio"] == 0.5
    assert health["verdict"] == "hit-ratio-below-band"
    assert health["ok"] is False


def test_every_counter_is_bumped_by_a_real_path(tmp_path, monkeypatch):
    module = _build_adapter_module(tmp_path)
    _state, adapter, _out = _install_and_drive(module, monkeypatch)

    class _BreakingMeta:
        num_actual_tokens = 8

        @property
        def seq_lens(self):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        adapter._prepare_lightning(_layer(), _BreakingMeta(), prepared_this_step={})
    # the vendor arm would raise the same exception; the fallback must be counted, not hidden
    assert MF._COUNTERS["meta_fuse_fallbacks"] == 1

    for key, value in MF._COUNTERS.items():
        if key in MF._TOGGLE_COUNTERS:
            assert value == 0, f"unarmed toggle counter {key} moved"
            continue
        assert value > 0, f"counter {key} was never bumped"


# --------------------------------------------------------------------------------------------
# mutual exclusion with step.prep.qsa seam 2 (design §7.4)
# --------------------------------------------------------------------------------------------

def test_both_switches_on_installs_neither_seam(tmp_path, monkeypatch):
    module = _build_adapter_module(tmp_path)
    _install_fake_vendor(monkeypatch, module)
    monkeypatch.setenv("TILEINFER_QWEN4_META_FUSE", "1")
    monkeypatch.setenv("TILEINFER_STEP_PREP_QSA", "1")
    before = {
        name: getattr(module.Qwen4ExpPreparedInputAdapter, name)
        for name in ("_prepare_lightning", "_prepare_gbsa")
    }
    state = MF.install()
    assert state["installed"] is False
    assert "conflict" in state["reason"]
    assert "TILEINFER_STEP_PREP_QSA" in state["reason"]
    for name, original in before.items():
        assert getattr(module.Qwen4ExpPreparedInputAdapter, name) is original, name

    from tileinfer.bridge import qwen4_step_prep as SP

    saved = dict(SP._STATE)
    saved_orig = SP._ORIG_PREPARE_GBSA
    try:
        SP._ORIG_PREPARE_GBSA = None
        assert SP._meta_fuse_conflict_reason() is not None
        assert SP._install_gbsa_seam(None) is False
        assert SP._STATE["gbsa_transform"].startswith("skipped: meta_fuse owns _prepare_gbsa")
    finally:
        SP._STATE.clear()
        SP._STATE.update(saved)
        SP._ORIG_PREPARE_GBSA = saved_orig


def test_step_prep_seam_two_skips_when_meta_fuse_is_installed(tmp_path, monkeypatch):
    module = _build_adapter_module(tmp_path)
    _install_and_drive(module, monkeypatch)
    from tileinfer.bridge import qwen4_step_prep as SP

    saved = dict(SP._STATE)
    saved_orig = SP._ORIG_PREPARE_GBSA
    try:
        SP._ORIG_PREPARE_GBSA = None
        assert SP._meta_fuse_conflict_reason() == "skipped: meta_fuse owns _prepare_gbsa"
        assert SP._install_gbsa_seam(None) is False
        assert SP._STATE["gbsa_transform"] == "skipped: meta_fuse owns _prepare_gbsa"
    finally:
        SP._STATE.clear()
        SP._STATE.update(saved)
        SP._ORIG_PREPARE_GBSA = saved_orig


def test_meta_fuse_refuses_when_step_prep_seam_two_is_bound(monkeypatch):
    from tileinfer.bridge import qwen4_step_prep as SP

    saved = dict(SP._STATE)
    try:
        SP._STATE.update(gbsa_seam=True, installed=True)
        monkeypatch.setenv("TILEINFER_QWEN4_META_FUSE", "1")
        state = MF.install()
        assert state["installed"] is False
        assert state["reason"].startswith("fail-closed: conflict")
    finally:
        SP._STATE.clear()
        SP._STATE.update(saved)


def test_only_one_switch_on_still_installs(tmp_path, monkeypatch):
    module = _build_adapter_module(tmp_path)
    _install_fake_vendor(monkeypatch, module)
    monkeypatch.setenv("TILEINFER_QWEN4_META_FUSE", "1")
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_STEP_PREP", "1")
    monkeypatch.setenv("TILEINFER_STEP_PREP_QSA", "1")
    # step_prep requests it but is disabled -> no conflict; meta_fuse installs.
    assert MF.install()["installed"] is True


# --------------------------------------------------------------------------------------------
# declaration, layering and the decision layer
# --------------------------------------------------------------------------------------------

def test_the_declaration_is_a_candidate_and_never_selectable():
    from tileinfer.contracts.capabilities import CAPABILITIES, Capability
    from tileinfer.providers.candidates import CANDIDATES, QWEN4_META_FUSE
    from tileinfer.providers.registry import records

    assert QWEN4_META_FUSE in CANDIDATES
    assert QWEN4_META_FUSE.name == "tileinfer.qwen4_meta_fuse"
    assert QWEN4_META_FUSE.status == "candidate"
    assert QWEN4_META_FUSE.evidence and QWEN4_META_FUSE.delete_when
    # no new capability member: the closed-set pin must not drift (design §7.1).  The pin moved
    # 15 -> 16 when ``spec.mtp`` was appended and 16 -> 17 when the region anchor
    # ``region.qwen4_layer`` was appended (an anchor, not an operator capability); this test
    # still guards that the meta-fuse provider reuses an existing capability instead of
    # inventing one.
    assert len(CAPABILITIES) == 17
    assert QWEN4_META_FUSE.capability is Capability.STEP_PREP_QSA
    record = {row.name: row for row in records()}["tileinfer.qwen4_meta_fuse"]
    assert record.origin == "candidate"
    assert record.selectable is False


def test_no_default_plan_selects_the_meta_fuse_provider():
    from tileinfer.manifests.qwen4 import QWEN4
    from tileinfer.resolve.decide import decide
    from tileinfer.resolve.probe import Environment

    env = Environment(
        vllm="0.23.0",
        vllm_ascend="0.23.0",
        python="3.12",
        torch="2.10.0",
        device_type="A5",
        has_vendor=True,
    )
    for policy in ("vendor_first", "tileinfer_first"):
        plan, _ = decide(QWEN4, env, policy=policy)
        assert "tileinfer.qwen4_meta_fuse" not in {
            selection.provider for selection in plan.selections
        }, policy


def test_the_hook_is_declared_and_armed_by_the_bringup_pass():
    from tileinfer.bridge.compat_hooks import BRINGUP_HOOKS, HOOKS

    hook = HOOKS["qwen4_meta_fuse"]
    assert hook.installer == "tileinfer.bridge.qwen4_meta_fuse:install"
    assert hook.disable_env == MF._DISABLE_ENV
    assert hook.evidence and hook.delete_when
    assert hook.kind == "monkeypatch"
    assert "qwen4_meta_fuse" in BRINGUP_HOOKS


def test_the_bridge_module_does_not_import_torch_at_import_time():
    """``selfreport`` imports this module in *every* process, including the API server.

    The transforms are pure strings; only ``_write_manifest``/``_bind`` need the provider
    module (which imports torch).  A top-level ``import torch`` here would make the one-line
    self-report pay for torch in the API-server process.
    """
    source = inspect.getsource(MF)
    for line in source.splitlines():
        stripped = line.strip()
        assert stripped not in ("import torch", "from torch"), line
        assert not stripped.startswith("import torch "), line


def test_the_counter_weights_match_the_provider_declaration():
    from tileinfer.providers.capability import qwen4_meta_fuse as Q4

    assert MF._LIGHTNING_OPS == Q4.LIGHTNING_OPS_PER_CALL
    assert MF._GBSA_OPS == Q4.GBSA_OPS_PER_CALL
    assert Q4.launch_budget(10) == (110, 11)


# --------------------------------------------------------------------------------------------
# the provider's A1 transcription (design §6.2): numpy vs the vendor torch chain
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rows", [0, 1, 2, 8, 16])
@pytest.mark.parametrize("requests", [1, 8, 16])
@pytest.mark.parametrize("ratio", [4])
def test_numpy_transcription_matches_the_torch_chain(rows, requests, ratio):
    torch = _torch()
    np = pytest.importorskip("numpy")
    from tileinfer.providers.capability import qwen4_meta_fuse as Q4

    seq_values = [1, 3, 4, 5, 7, 8, 32768, 4095, 4096, 4097,
                  15, 16, 17, 31, 63, 64][:requests]
    seq_lens = torch.tensor(seq_values, dtype=torch.int32)
    # -1 / -2 are the graph-padding rows: they must address from the end, not be clamped to 0.
    token_values = [(-1 if index % 5 == 0 else index % requests) for index in range(rows)]
    token_to_req = torch.tensor(token_values, dtype=torch.int32)
    position_values = [-1, 0, 1, 3, 4, 7, 8, 2, 9, 5, 6, 10, 11, 12, 13, 14][:rows]
    positions = torch.tensor(position_values, dtype=torch.int64)
    max_groups = 512
    raw = types.SimpleNamespace(token_to_req=token_to_req, seq_lens=seq_lens)

    visible_t, counts_t = Q4.gbsa_visible_counts_torch(raw, positions, rows, max_groups, ratio)
    visible_n, counts_n = Q4.gbsa_visible_counts_numpy(
        token_to_req.numpy(), positions.numpy(), seq_lens.numpy(), rows, max_groups, ratio
    )

    assert np.array_equal(visible_t.numpy(), visible_n), (rows, requests)
    assert np.array_equal(counts_t.numpy(), counts_n), (rows, requests)
    assert visible_n.dtype == np.int32 and counts_n.dtype == np.int32
    assert visible_t.dtype == torch.int32 and counts_t.dtype == torch.int32
    if rows:
        assert int(counts_n.max()) <= max_groups
        assert int(visible_n.min()) >= 0


def test_the_numeric_contract_records_the_five_semantics():
    from tileinfer.providers.capability import qwen4_meta_fuse as Q4

    assert len(Q4.NUMERIC_CONTRACT) == 5
    text = " ".join(Q4.NUMERIC_CONTRACT).lower()
    for needle in ("int64", "negative", "floor", "int32", "clamp"):
        assert needle in text, needle


# --------------------------------------------------------------------------------------------
# runtime toggle: same-process A/B on a control file (design §7.2)
# --------------------------------------------------------------------------------------------

def _steps(adapter, case, count, layers=None):
    """Drive whole steps through the poll anchor (one ``prepare_attention_metadata`` per step)."""
    for _ in range(count):
        adapter.prepare_attention_metadata(
            {"layers": layers or [_layer()], "case": case, "prepared_this_step": {}},
            full_graph=case.full_graph,
        )


def _armed_install(module, monkeypatch, control, poll="1"):
    _install_fake_vendor(monkeypatch, module)
    monkeypatch.setenv("TILEINFER_QWEN4_META_FUSE", "1")
    monkeypatch.setenv(MF._TOGGLE_ENV, str(control))
    monkeypatch.setenv(MF._TOGGLE_POLL_ENV, str(poll))
    state = MF.install()
    assert state["installed"] is True
    return state


def _write_control(path, text):
    path.write_text(text, encoding="utf-8")


def _arm_state(cls, module):
    """'fused' / 'vendor' / 'mixed' for the two data methods: the atomicity assertion."""
    originals = (module._AdapterBase._prepare_lightning, module._AdapterBase._prepare_gbsa)
    light, gbsa = getattr(cls, "_prepare_lightning"), getattr(cls, "_prepare_gbsa")
    if (light, gbsa) == originals:
        return "vendor"
    if light is not originals[0] and gbsa is not originals[1]:
        return "fused"
    return "mixed"


def test_the_control_env_names_follow_the_ab_flags_derivation():
    from tools import ab_flags

    assert MF._TOGGLE_ENV == ab_flags.control_env("qwen4.meta_fuse")
    assert MF._TOGGLE_POLL_ENV == ab_flags.poll_env("qwen4.meta_fuse")
    assert ab_flags.control_env("meta_fuse") == MF._TOGGLE_ENV  # the documented alias
    pairs = ab_flags.seam_env_pairs("/raw/toggle.control", "meta_fuse", poll_every=16)
    assert f"{MF._TOGGLE_ENV}=/raw/toggle.control" in pairs
    assert f"{MF._TOGGLE_POLL_ENV}=16" in pairs


def test_without_the_control_env_nothing_is_opened_or_bound(tmp_path, monkeypatch):
    module = _build_adapter_module(tmp_path)
    opened: list[str] = []
    real_open = builtins.open

    def counting_open(*args, **kwargs):
        opened.append(str(args[0]))
        return real_open(*args, **kwargs)

    monkeypatch.setattr(builtins, "open", counting_open)
    _install_and_drive(module, monkeypatch)

    assert opened == [], "the unarmed seam touched the file system"
    assert MF.toggle_state()["armed"] is False
    assert MF.toggle_state()["verdict"] == "not-armed"
    assert MF.state()["toggle"]["armed"] is False
    adapter_cls = module.Qwen4ExpPreparedInputAdapter
    assert adapter_cls.prepare_attention_metadata is module._AdapterBase.prepare_attention_metadata


def test_the_control_file_flips_at_the_sixteenth_step(tmp_path, monkeypatch):
    module = _build_adapter_module(tmp_path)
    control = tmp_path / "toggle.control"
    _write_control(control, "off")
    _armed_install(module, monkeypatch, control, poll="16")   # the default poll period
    cls = module.Qwen4ExpPreparedInputAdapter
    fused_light = cls._prepare_lightning
    assert _arm_state(cls, module) == "fused"

    adapter, case = cls(), _case(_torch())
    _steps(adapter, case, 15)
    toggle = MF.toggle_state()
    assert (toggle["polls"], toggle["switches"]) == (0, 0)
    assert _arm_state(cls, module) == "fused"

    _steps(adapter, case, 1)                               # step 16: first poll, file says off
    assert MF.toggle_state()["polls"] == 1
    assert MF.toggle_state()["switches"] == 1
    assert MF.toggle_state()["current_arm"] == "vendor"
    assert _arm_state(cls, module) == "vendor"
    # "off" is *the vendor method object*, not a copy of it (the evidence for the off arm)
    assert cls._prepare_lightning is module._AdapterBase._prepare_lightning
    assert cls._prepare_gbsa is module._AdapterBase._prepare_gbsa

    _write_control(control, "on")
    _steps(adapter, case, 16)                              # step 32: poll, file says on
    assert MF.toggle_state()["switches"] == 2
    assert MF.toggle_state()["current_arm"] == "fused"
    assert _arm_state(cls, module) == "fused"
    assert cls._prepare_lightning is fused_light


def test_switch_count_matches_the_poll_period(tmp_path, monkeypatch):
    module = _build_adapter_module(tmp_path)
    control = tmp_path / "toggle.control"
    _write_control(control, "on")
    _armed_install(module, monkeypatch, control, poll="4")
    adapter, case = module.Qwen4ExpPreparedInputAdapter(), _case(_torch())

    _steps(adapter, case, 4)                               # poll 1: on == fused -> no switch
    toggle = MF.toggle_state()
    assert (toggle["polls"], toggle["switches"]) == (1, 0)

    _write_control(control, "off")
    _steps(adapter, case, 4)                               # poll 2 -> switch
    toggle = MF.toggle_state()
    assert (toggle["polls"], toggle["switches"]) == (2, 1)
    assert _arm_state(module.Qwen4ExpPreparedInputAdapter, module) == "vendor"

    _write_control(control, "on")
    _steps(adapter, case, 4)                               # poll 3 -> switch back
    toggle = MF.toggle_state()
    assert (toggle["polls"], toggle["switches"]) == (3, 2)
    assert _arm_state(module.Qwen4ExpPreparedInputAdapter, module) == "fused"


def test_hits_and_calls_grow_only_while_the_fused_arm_is_bound(tmp_path, monkeypatch):
    module = _build_adapter_module(tmp_path)
    control = tmp_path / "toggle.control"
    _write_control(control, "on")
    _armed_install(module, monkeypatch, control, poll="2")
    cls = module.Qwen4ExpPreparedInputAdapter
    adapter, case = cls(), _case(_torch())
    layers = [_layer() for _ in range(10)]

    _steps(adapter, case, 2, layers)                       # step 2 poll: on -> no switch
    assert MF.toggle_state()["current_arm"] == "fused"
    fused_hits = MF._COUNTERS["meta_fuse_hits"]
    fused_calls = MF._COUNTERS["meta_fuse_calls"]
    assert fused_hits == 18 * 2 and fused_calls == 20 * 2

    _write_control(control, "off")
    _steps(adapter, case, 4, layers)                       # step 3 fused, step 4 flips to vendor
    assert MF.toggle_state()["current_arm"] == "vendor"
    hits_after_flip = MF._COUNTERS["meta_fuse_hits"]
    calls_after_flip = MF._COUNTERS["meta_fuse_calls"]
    assert hits_after_flip == fused_hits + 18              # step 3 still ran fused
    assert calls_after_flip == fused_calls + 20

    _steps(adapter, case, 2, layers)                       # steps 5-6 vendor: nothing moves
    assert MF._COUNTERS["meta_fuse_hits"] == hits_after_flip, "a hit was counted in vendor arm"
    assert MF._COUNTERS["meta_fuse_calls"] == calls_after_flip, "vendor arm went through a wrapper"

    _write_control(control, "on")
    _steps(adapter, case, 2, layers)                       # step 8 flips back, body fused
    assert MF.toggle_state()["current_arm"] == "fused"
    assert MF._COUNTERS["meta_fuse_hits"] == hits_after_flip + 18


def test_a_missing_or_illegal_control_file_keeps_the_arm_and_counts_errors(
    tmp_path, monkeypatch
):
    module = _build_adapter_module(tmp_path)
    control = tmp_path / "toggle.control"                  # deliberately never created
    _armed_install(module, monkeypatch, control, poll="1")
    cls = module.Qwen4ExpPreparedInputAdapter
    adapter, case = cls(), _case(_torch())

    _steps(adapter, case, 2)                               # two polls, both ENOENT
    toggle = MF.toggle_state()
    assert toggle["current_arm"] == "fused"
    assert toggle["errors"] == 2
    assert toggle["file_seen"] is False
    assert "FileNotFoundError" in toggle["last_error"]

    _write_control(control, "banana")
    _steps(adapter, case, 1)                               # illegal content: keep the arm
    toggle = MF.toggle_state()
    assert toggle["current_arm"] == "fused"
    assert toggle["errors"] == 3
    assert toggle["file_seen"] is True
    assert "illegal control content" in toggle["last_error"]

    _write_control(control, "off")
    _steps(adapter, case, 1)                               # a valid value still works afterwards
    assert MF.toggle_state()["current_arm"] == "vendor"
    assert _arm_state(cls, module) == "vendor"


def test_a_toggle_that_never_fires_is_reported(tmp_path, monkeypatch, capsys):
    module = _build_adapter_module(tmp_path)
    control = tmp_path / "toggle.control"
    _write_control(control, "on")                          # same arm the install already bound
    _armed_install(module, monkeypatch, control, poll="1")
    adapter, case = module.Qwen4ExpPreparedInputAdapter(), _case(_torch())
    _steps(adapter, case, 2, [_layer() for _ in range(10)])   # 10 layers: the install is healthy

    assert MF.toggle_state()["file_seen"] is True
    assert MF.toggle_state()["polls"] == 2
    assert MF.toggle_state()["switches"] == 0
    assert MF.toggle_state()["verdict"] == "toggle-never-fired"
    assert MF.health()["toggle_verdict"] == "toggle-never-fired"
    assert MF.health()["toggle_ok"] is False
    assert MF.health()["ok"] is True                      # the *install* is still healthy

    from tileinfer.bridge import selfreport

    rows = {row["feature"]: row for row in selfreport.feature_states()}
    assert "toggle-never-fired" in rows["meta_fuse"]["reason"]

    MF._write_manifest("test")
    err = capsys.readouterr().err
    import json

    payload = json.loads(err.split("TILEINFER_QWEN4_META_FUSE_MANIFEST ", 1)[1].splitlines()[0])
    assert payload["toggle"]["verdict"] == "toggle-never-fired"
    assert payload["toggle_env"] == MF._TOGGLE_ENV
    assert payload["toggle_path"] == str(control)
    assert payload["switches"] == 0
    assert payload["current_arm"] == "fused"


def test_every_toggle_counter_moves_and_metrics_publish_the_fields(tmp_path, monkeypatch):
    module = _build_adapter_module(tmp_path)
    control = tmp_path / "toggle.control"
    _write_control(control, "off")
    _armed_install(module, monkeypatch, control, poll="1")
    adapter, case = module.Qwen4ExpPreparedInputAdapter(), _case(_torch())
    _steps(adapter, case, 1)                               # one poll + one switch
    _write_control(control, "definitely-not-a-state")       # ... and one counted error
    _steps(adapter, case, 1)

    for key in MF._TOGGLE_COUNTERS:
        assert MF._COUNTERS[key] > 0, key

    block = MF.metrics()
    assert block["toggle_env"] == MF._TOGGLE_ENV
    assert block["toggle_path"] == str(control)
    assert block["switches"] == 1
    assert block["current_arm"] == "vendor"
    assert block["toggle"]["polls"] == 2
    assert block["toggle"]["errors"] == 1
    assert block["toggle"]["file_seen"] is True

    state = MF.state()
    assert state["toggle"]["current_arm"] == "vendor"
    assert "toggle=toggle-errors arm=vendor switches=1 polls=2 errors=1" in state["reason"]
