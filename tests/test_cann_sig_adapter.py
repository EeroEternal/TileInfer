"""CPU-only tests for the CANN operator signature compat hook.

The bug these lock down: the CANN 9.3.0.P253 python wrapper calls the pybind binding with one
more positional argument than the 9.3.0 build accepts (a trailing derived ``metadataSize``),
which pybind reports as ``TypeError: incompatible function arguments``.  The adapter must pad
only what the schema says is defaulted, trim only vendor-internal surplus scalars, forward
everything else byte-identically, and never take the process down if it cannot install.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from tileinfer.bridge import qwen4_cann_sig as sigmod

#: The schema as registered by the CANN package (verbatim, from the running venv).
REAL_SCHEMA = (
    "cann_ops_transformer::lightning_indexer_metadata("
    "int num_heads_q, int num_heads_k, int head_dim, int topk, *, "
    "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, "
    "Tensor? seqused_k=None, Tensor? cmp_residual_k=None, int? batch_size=None, "
    "int? max_seqlen_q=None, int? max_seqlen_k=None, str? layout_q=None, str? layout_k=None, "
    "int? mask_mode=None, int? cmp_ratio=None) -> Tensor"
)

FAKE_SCHEMA = (
    "fake::demo(int a, int b, int c, Tensor? t, *, Tensor? x=None, int? n=3, "
    'str layout="TND", Tensor required_tail) -> Tensor'
)


@pytest.fixture(autouse=True)
def _clean_state():
    sigmod.reset_for_tests()
    yield
    sigmod.reset_for_tests()


# --------------------------------------------------------------------------- schema parsing


def test_parse_real_schema_slots_types_and_defaults() -> None:
    sig = sigmod.parse_schema(REAL_SCHEMA)
    assert sig.name == "lightning_indexer_metadata"
    assert [p.name for p in sig.positional] == [
        "num_heads_q", "num_heads_k", "head_dim", "topk",
    ]
    assert all(p.type == "int" and not p.optional for p in sig.positional)
    assert all(p.default is sigmod._REQUIRED for p in sig.positional)
    assert len(sig.keyword_only) == 12
    assert sig.slots == 16
    by_name = {p.name: p for p in sig.ordered()}
    assert by_name["cu_seqlens_q"].type == "Tensor" and by_name["cu_seqlens_q"].optional
    assert by_name["cu_seqlens_q"].default is None
    assert by_name["batch_size"].type == "int" and by_name["batch_size"].optional
    assert by_name["layout_k"].type == "str"
    assert by_name["mask_mode"].default is None


def test_parse_schema_optional_tensor_defaults_and_required() -> None:
    sig = sigmod.parse_schema(FAKE_SCHEMA)
    assert sig.name == "demo"
    assert [p.name for p in sig.positional] == ["a", "b", "c", "t"]
    by_name = {p.name: p for p in sig.ordered()}
    assert by_name["t"].type == "Tensor" and by_name["t"].optional
    assert by_name["x"].default is None
    assert by_name["n"].default == 3  # int default, not None
    assert by_name["layout"].default == "TND"
    assert by_name["required_tail"].default is sigmod._REQUIRED


def test_parse_schema_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        sigmod.parse_schema("not a schema")
    with pytest.raises(ValueError):
        sigmod.parse_schema("fake::op(int) -> Tensor")  # parameter has no name


# --------------------------------------------------------------------------- native arity


def test_parse_native_arity_from_pybind_doc() -> None:
    doc = (
        "lightning_indexer_metadata(arg0: typing.SupportsInt, arg1: typing.SupportsInt, "
        "arg2: torch.Tensor | None, arg3: str) -> torch.Tensor\n\nlightning_indexer_metadata"
    )
    assert sigmod.parse_native_arity(doc) == 4
    assert sigmod.parse_native_arity(None) == -1
    assert sigmod.parse_native_arity("") == -1
    assert sigmod.parse_native_arity("no parens here") == -1


# --------------------------------------------------------------------------- argument transform


def test_padding_fills_only_defaulted_positions_in_order() -> None:
    """Four positional + two missing optional slots -> None/3 appended *at the right places*."""
    sig = sigmod.parse_schema(
        "fake::p(int a, int b, int c, int d, *, Tensor? x=None, int? n=3) -> Tensor"
    )
    args, action = sigmod.adapt_positional(sig, 6, (1, 2, 3, 4))
    assert action == "padded"
    assert args == (1, 2, 3, 4, None, 3)


def test_a_matching_call_is_byte_identical() -> None:
    sig = sigmod.parse_schema(REAL_SCHEMA)
    args = (4, 1, 128, 512, "t", None, None, None, None, 512, -1, -1, "TND", "PA_BBND", 3, 4)
    adapted, action = sigmod.adapt_positional(sig, 16, args)
    assert action == "passthrough"
    assert adapted is args


def test_the_17_to_16_arity_trim_drops_only_the_vendor_internal_scalar() -> None:
    """The real crash: schema has 16 slots, the wrapper passes a 17th derived int."""
    sig = sigmod.parse_schema(REAL_SCHEMA)
    args = (4, 1, 128, 512, "t", None, None, None, None, 512, -1, -1, "TND", "PA_BBND", 3, 4, 1024)
    adapted, action = sigmod.adapt_positional(sig, 16, args)
    assert action == "trimmed"
    assert adapted == args[:-1]
    assert adapted[15] == 4  # cmp_ratio is still the last forwarded argument


def test_a_surplus_tensor_is_never_dropped() -> None:
    sig = sigmod.parse_schema(REAL_SCHEMA)
    args = (4, 1, 128, 512, "t", None, None, None, None, 512, -1, -1, "TND", "PA_BBND", 3, 4, object())
    with pytest.raises(sigmod.CannotAdapt):
        sigmod.adapt_positional(sig, 16, args)


def test_a_missing_required_tensor_is_not_padded() -> None:
    sig = sigmod.parse_schema(
        "fake::q(Tensor q, int topk, *, Tensor? x=None) -> Tensor"
    )
    # Only "q" given, but the binding wants 3: position 1 (topk) has no default.
    with pytest.raises(sigmod.CannotAdapt):
        sigmod.adapt_positional(sig, 3, ("q",))


# --------------------------------------------------------------------------- adapter + counters


def _fake_native(expected):
    calls = []

    def native(*args):
        calls.append(args)
        if len(args) != expected:
            raise TypeError("incompatible function arguments")
        return "ok"

    native.__doc__ = "native(" + ", ".join(f"arg{i}: int" for i in range(expected)) + ")"
    return native, calls


def test_adapter_counts_and_forwards_the_original_error_on_refusal() -> None:
    native, calls = _fake_native(3)
    sig = sigmod.parse_schema("fake::r(Tensor a, Tensor b, Tensor c) -> Tensor")
    adapter = sigmod._make_adapter(native, 3, sig)

    assert adapter(1, 2, 3) == "ok"            # passthrough
    with pytest.raises(TypeError) as err:      # refusal -> original error, not a rewrite
        adapter(1, 2)
    assert "incompatible function arguments" in str(err.value)
    assert calls[-1] == (1, 2)

    block = sigmod.metrics()
    assert block["passthrough_calls"] == 1
    assert block["errors"] == 1
    assert block["adapted_calls"] == 0


def test_adapter_counts_pad_and_trim() -> None:
    native, calls = _fake_native(3)
    sig = sigmod.parse_schema("fake::s(int a, *, int? b=None, int? c=None) -> Tensor")
    adapter = sigmod._make_adapter(native, 3, sig)
    assert adapter(1) == "ok"                  # padded to (1, None, None)
    assert calls[0] == (1, None, None)

    sig4 = sigmod.parse_schema("fake::t(int a, int b, *, int? c=None) -> Tensor")
    native4, calls4 = _fake_native(3)
    adapter4 = sigmod._make_adapter(native4, 3, sig4)
    assert adapter4(1, 2, 3, 4) == "ok"        # trimmed to (1, 2, 3)
    assert calls4[0] == (1, 2, 3)

    block = sigmod.metrics()
    assert block["padded_calls"] == 1
    assert block["trimmed_calls"] == 1
    assert block["adapted_calls"] == 2


def test_adapt_module_patches_a_checked_module_once() -> None:
    native, _ = _fake_native(17)

    class _Checked:
        def __init__(self) -> None:
            self._cache = {}

        def __getattr__(self, name):  # mimics cann_ops_transformer.utils.arg_check
            if name == "op":
                return native
            raise AttributeError(name)

    module = _Checked()
    sig = sigmod.parse_schema(REAL_SCHEMA)
    out = sigmod._adapt_module(module, "op", sig)
    assert out is module
    assert callable(module._cache["op"])
    assert module._tileinfer_cann_sig is True
    first = module._cache["op"]
    sigmod._adapt_module(module, "op", sig)  # idempotent
    assert module._cache["op"] is first
    assert sigmod.metrics()["native_arity"] == 17


# --------------------------------------------------------------------------- install fail-open


def test_install_fails_open_when_the_package_is_missing(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)  # import raises ImportError
    block = sigmod.install()  # must not raise
    assert block["installed"] is False
    assert block["errors"] >= 1
    assert "cann_ops_transformer" in block["reason"] or "ImportError" in block["reason"]


def test_install_fails_open_when_disabled(monkeypatch) -> None:
    monkeypatch.setenv(sigmod.DISABLE_ENV, "1")
    block = sigmod.install()
    assert block["installed"] is False
    assert sigmod.DISABLE_ENV in block["reason"]
    assert block["errors"] == 0


def test_metrics_block_shape() -> None:
    block = sigmod.metrics()
    for key in ("installed", "op", "padded_calls", "trimmed_calls", "passthrough_calls",
                "adapted_calls", "errors", "native_arity", "schema_slots", "reason"):
        assert key in block, key
    assert block["installed"] is False


# --------------------------------------------------------------------------- slot boundary


def test_a_schema_slot_beyond_the_binding_is_never_trimmed() -> None:
    """17 schema slots + a 16-parameter binding + 17 args must refuse, not drop a declared slot.

    This is the *safety* half of the 17->16 rule: only positions the schema does not declare
    may be dropped.  (The production schema has exactly 16 slots, so the real call is
    ``native_arity == sig.slots``; this test pins the boundary that keeps a future 17-slot
    schema from being silently truncated.)
    """
    extras = ", ".join(f"int? k{i}=None" for i in range(13))
    sig17 = sigmod.parse_schema(
        f"fake::wide(int a, int b, int c, int d, *, {extras}) -> Tensor"
    )
    assert sig17.slots == 17
    args = tuple(range(17))
    with pytest.raises(sigmod.CannotAdapt):
        sigmod.adapt_positional(sig17, 16, args)

    # ... and the same rule one step lower: a binding narrower than the schema.
    sig16 = sigmod.parse_schema(REAL_SCHEMA)
    with pytest.raises(sigmod.CannotAdapt):
        sigmod.adapt_positional(sig16, 15, tuple(range(16)))


# --------------------------------------------------------------------------- kwargs / arity guards


def test_keyword_calls_are_forwarded_untouched() -> None:
    """A caller that uses keywords must not have them dropped by the positional transform."""
    calls = []

    def native(*args, **kwargs):
        calls.append((args, kwargs))
        return "ok"

    native.__doc__ = "native(arg0: typing.SupportsInt, arg1: typing.SupportsInt, arg2: int)"
    sig = sigmod.parse_schema("fake::kw(int a, int b, *, int? c=None) -> Tensor")
    adapter = sigmod._make_adapter(native, 2, sig)  # 2 < slots; only kwargs can carry c
    assert adapter(1, 2, c=3) == "ok"
    assert calls == [((1, 2), {"c": 3})]
    assert sigmod.metrics()["passthrough_calls"] == 1


def test_unknown_native_arity_is_passthrough() -> None:
    sig = sigmod.parse_schema(REAL_SCHEMA)
    args = tuple(range(5))
    adapted, action = sigmod.adapt_positional(sig, -1, args)
    assert action == "passthrough" and adapted is args


def test_a_call_past_the_schema_pads_the_vendor_metadata_size() -> None:
    """16 args for a 17-parameter binding (the rollback direction) gets the vendor default."""
    sig = sigmod.parse_schema(REAL_SCHEMA)  # 16 slots
    args = tuple(range(16))
    padded, action = sigmod.adapt_positional(sig, 17, args)
    assert action == "padded"
    assert padded == args + (sigmod.METADATA_SIZE_FALLBACK,)


# --------------------------------------------------------------------------- install seam


_TEST_OP = "tif_cannsig_meta"
_TEST_BUILDER = "tif_cannsig_builder"
_NATIVE_DOC = "tif_cannsig_meta(" + ", ".join(
    f"arg{i}: typing.SupportsInt" for i in range(6)) + ") -> torch.Tensor"


#: The torch.library handle must outlive the call: letting it be garbage-collected
#: unregisters the schema again and ``packet.default`` then raises "Found no matching schema".
_TEST_LIB = None


def _register_test_op() -> str:
    """Define a real torch schema under the vendor namespace, once per process."""
    global _TEST_LIB
    try:
        torch_op = getattr(torch.ops.cann_ops_transformer, _TEST_OP)
        return str(torch_op.default._schema)
    except Exception:  # noqa: BLE001 - not registered yet
        _TEST_LIB = torch.library.Library("cann_ops_transformer", "DEF")
        _TEST_LIB.define(
            f"{_TEST_OP}(int a, int b, int c, int d, *, Tensor? e=None, int? f=None) -> Tensor"
        )
        return str(getattr(torch.ops.cann_ops_transformer, _TEST_OP).default._schema)


class _FakeVendorModule:
    """Mimics ``cann_ops_transformer.utils.arg_check._CheckedOpModule``."""

    def __init__(self, native) -> None:
        object.__setattr__(self, "_native", native)
        object.__setattr__(self, "_cache", {})

    def __getattr__(self, name):
        if name == _TEST_OP:
            cache = self._cache
            if name not in cache:
                cache[name] = self._native
            return cache[name]
        raise AttributeError(name)


def _install_fake_vendor(monkeypatch):
    """A CPU-only stand-in for the vendor package: torch schema + OpBuilder.load seam."""
    schema = _register_test_op()
    calls = []

    def native(*args):
        calls.append(args)
        if len(args) != 6:
            raise TypeError("incompatible function arguments")
        return "ok"

    native.__doc__ = _NATIVE_DOC

    class FakeOpBuilder:
        _loaded_ops = {}

        def __init__(self, name: str) -> None:
            self.name = name

        def load(self, verbose: bool = True):
            module = self._loaded_ops.get(self.name)
            if module is None:
                module = _FakeVendorModule(native)
                self._loaded_ops[self.name] = module
            return module

    original_load = FakeOpBuilder.load
    pkg = types.ModuleType("cann_ops_transformer")
    ob = types.ModuleType("cann_ops_transformer.op_builder")
    builder_mod = types.ModuleType("cann_ops_transformer.op_builder.builder")
    builder_mod.OpBuilder = FakeOpBuilder
    pkg.op_builder = ob
    ob.builder = builder_mod
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", pkg)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.op_builder", ob)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.op_builder.builder", builder_mod)
    monkeypatch.setenv(sigmod.OP_ENV, _TEST_OP)
    monkeypatch.setenv(sigmod.BUILDER_ENV, _TEST_BUILDER)
    return schema, FakeOpBuilder, original_load, native, calls


def test_install_patches_the_load_seam_for_one_builder(monkeypatch) -> None:
    schema, FakeOpBuilder, original_load, native, calls = _install_fake_vendor(monkeypatch)
    block = sigmod.install()
    assert block["installed"] is True, block
    assert block["schema_slots"] == 6
    assert sigmod._STATE["schema"] == schema  # the registered schema, not a hardcoded copy
    assert FakeOpBuilder.load is not original_load

    from cann_ops_transformer.op_builder.builder import OpBuilder as Patched

    builder = Patched(_TEST_BUILDER)
    module = builder.load()
    assert module._tileinfer_cann_sig is True
    assert sigmod.metrics()["native_arity"] == 6
    assert module.tif_cannsig_meta(1, 2, 3, 4, 5, 6, 7) == "ok"  # 7 -> 6
    assert calls[-1] == (1, 2, 3, 4, 5, 6)
    assert sigmod.metrics()["trimmed_calls"] == 1

    # A different builder is not touched: same call still fails with the vendor's own error.
    other = Patched("some_other_builder")
    other_module = other.load()
    assert not getattr(other_module, "_tileinfer_cann_sig", False)
    with pytest.raises(TypeError):
        other_module.tif_cannsig_meta(1, 2, 3, 4, 5, 6, 7)


def test_a_second_install_is_idempotent_and_uninstall_restores(monkeypatch) -> None:
    schema, FakeOpBuilder, original_load, native, calls = _install_fake_vendor(monkeypatch)
    sigmod.install()
    patched = FakeOpBuilder.load
    assert sigmod.install()["installed"] is True  # early return, no second patch
    assert FakeOpBuilder.load is patched

    sigmod.uninstall()
    assert FakeOpBuilder.load is original_load
    with pytest.raises(TypeError):
        FakeOpBuilder(_TEST_BUILDER).load().tif_cannsig_meta(1, 2, 3, 4, 5, 6, 7)


def test_install_failure_leaves_the_vendor_seam_untouched(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)
    block = sigmod.install()
    assert block["installed"] is False
    assert sigmod._PATCHED_CLASS is None  # nothing was half-installed


def test_metrics_provider_lands_in_the_dump(monkeypatch) -> None:
    from tileinfer.bridge import metrics as bridge_metrics

    try:
        bridge_metrics.record_cann_sig(lambda: {"installed": True, "trimmed_calls": 3})
        assert bridge_metrics.COUNTERS.snapshot()["cann_sig"] == {
            "installed": True, "trimmed_calls": 3,
        }
    finally:
        bridge_metrics.record_cann_sig(None)
    assert bridge_metrics.COUNTERS.snapshot()["cann_sig"] == {}
