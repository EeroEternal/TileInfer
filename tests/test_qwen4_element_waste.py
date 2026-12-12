"""Dead-zero A/B arm: the three source transforms, the fill semantics, install/uninstall, and the
buffer-content equivalence the arm rests on.

Nothing here needs a card.  What a CPU-only box **can** pin is exactly the part the arm's
correctness claim is made of:

* the three source transforms are pure string functions over the **real** vendor files (parsed with
  ``ast`` so a version drift is caught without importing ``vllm_ascend``), and they fail closed on
  every shape of drift the install path could mis-patch.  The ``_forward_core`` transform is the
  one that decides at replay, so its three insertion points (both early returns + the prologue
  before the merge) are checked one by one;
* the op-body fill's truth table: tail zeroed only when ``actual < rows``, whole buffer on the two
  early returns, no kernel when the merge covers everything;
* ``install``/``uninstall`` re-execute the patched methods, publish both shims in the vendor module
  namespace (dynamo resolves globals there), gate ``torch.empty`` on the proven core binding, and
  put every original function object back;
* the buffer the shims hand on is **element-for-element** what the zeroed buffer was, with the
  allocation pre-poisoned with NaN to model a graph pool's residual.

What cannot live here: the device-side bitwise check (the aclnn ``RecurrentGatedDeltaRule`` /
``GenericBlockSparseAttention`` outputs are the producer) and the A/B latency.  Both are in
``docs/topics/step_ledger.md`` Part C; the falsifier there is a kernel count.
"""

from __future__ import annotations

import ast
import pathlib
import sys
import textwrap
import types

import pytest
import torch

from tileinfer.bridge import metrics
from tileinfer.bridge import qwen4_element_waste as W


@pytest.fixture(autouse=True)
def _clean():
    W.reset_for_tests()
    yield
    W.reset_for_tests()


# --------------------------------------------------------------------------- anchors
_VENDOR_LIKE = '''
class AscendGatedDeltaNetAttention:
    prefix = "model.layers.0.linear_attn"
    num_v_heads = 8
    tp_size = 2
    head_v_dim = 16

    def forward(self, hidden_states):
        num_tokens = hidden_states.size(0)
        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self._forward_core(core_attn_out)
        return core_attn_out

    def _forward_core(self, core_attn_out):
        attn_metadata = get_forward_context().attn_metadata

        if attn_metadata is None:
            # V1 profile run
            return
        head_sharded_pcp = False
        if head_sharded_pcp and self.prefix not in attn_metadata:
            # MRV2 profiling may omit the recurrent layers from the metadata.
            return
        num_actual_tokens = attn_metadata.num_actual_tokens
        core_attn_out[:num_actual_tokens] = attn_metadata.src
'''

_QSA_LIKE = '''
class AscendQSAImpl:
    def _dispatch_qsa(self, output, attn_metadata, write=None):
        """Run the GBSA attention path selected for this step."""
        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output
        write(output[:num_tokens])
        return output
'''

#: module-level holder the fake vendor's ``get_forward_context`` reads.
_CTX = {"metadata": None}

#: The fake vendor's forward context: one object, mutated per test.
def _get_forward_context():
    return types.SimpleNamespace(attn_metadata=_CTX["metadata"])


class _Step:
    def __init__(self, num_actual_tokens, src=None):
        self.num_actual_tokens = num_actual_tokens
        self.src = src

    def __contains__(self, key):  # the real metadata is a dict keyed by layer prefix
        return False


def _vendor_source(rel: str, cls: str, method: str) -> str:
    """Pull one method's source out of the installed vendor file, without importing the package."""
    for base in sys.path:
        candidate = pathlib.Path(base) / rel
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8")
            tree = ast.parse(text)
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == cls:
                    for sub in node.body:
                        if isinstance(sub, ast.FunctionDef) and sub.name == method:
                            return ast.get_source_segment(text, sub)
            raise AssertionError(f"{rel}: {cls}.{method} not found")
    pytest.skip(f"{rel} not on sys.path (no vendor checkout)")


def _method_source(src: str, class_name: str, method: str) -> str:
    text = textwrap.dedent(src)
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == method:
                    return ast.get_source_segment(text, sub)
    raise AssertionError(f"{class_name}.{method} not in the fake source")


# --------------------------------------------------------------------------- transforms
def test_gdn_transform_renames_the_allocation_and_nothing_else() -> None:
    plan = W._patched_gdn_source(_VENDOR_METHOD())
    assert plan["removed"].strip() == "core_attn_out = torch.zeros("
    assert plan["inserted"].strip() == "core_attn_out = _tileinfer_core_attn_out(self.prefix,"
    # the rendered call keeps the vendor's own argument list verbatim; only the callee changed and
    # the prefix became the first argument (kept for diagnostics, not for a trace-time decision).
    rendered = plan["source"]
    assert "core_attn_out = _tileinfer_core_attn_out(self.prefix, " in rendered
    lines = [line.strip() for line in rendered.splitlines()]
    assert "(num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim)," in lines
    assert "dtype=hidden_states.dtype," in lines
    assert "device=hidden_states.device," in lines
    assert "torch.zeros(" not in rendered
    compile(plan["source"], "<test:gdn>", "exec")


def test_gdn_transform_matches_the_real_vendor_file() -> None:
    src = _vendor_source("vllm_ascend/attention/gdn.py", "AscendGatedDeltaNetAttention", "forward")
    plan = W._patched_gdn_source(src)
    assert plan["anchor_line"] > 40
    compile(plan["source"], "<real:gdn>", "exec")


def _VENDOR_METHOD() -> str:
    return _method_source(_VENDOR_LIKE, W._GDN_CLASS, W._GDN_METHOD)


def _VENDOR_CORE() -> str:
    return _method_source(_VENDOR_LIKE, W._GDN_CLASS, W._GDN_CORE_METHOD)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda s: s.replace("core_attn_out = torch.zeros(", "core_attn_out = torch.empty("),
         "expected exactly 1"),
        (lambda s: s.replace(
            "core_attn_out = torch.zeros(",
            "core_attn_out = torch.zeros(\n            (1,)\n        )\n"
            "        core_attn_out = torch.zeros("),
         "expected exactly 1"),
        (lambda s: s.replace("self.num_v_heads // self.tp_size", "1"),
         "sizes itself from"),
        (lambda s: s.replace("core_attn_out = torch.zeros(",
                             "_tileinfer_core_attn_out(self.prefix, ("),
         "already patched"),
    ],
)
def test_gdn_transform_fails_closed(mutate, message) -> None:
    with pytest.raises(RuntimeError, match=message):
        W._patched_gdn_source(mutate(_VENDOR_METHOD()))


def test_gdn_core_transform_inserts_both_early_returns_and_the_prologue() -> None:
    plan = W._patched_gdn_core_source(_VENDOR_CORE())
    rendered = plan["source"]
    lines = rendered.splitlines()
    none_at = next(i for i, line in enumerate(lines) if line.strip() == W._GDN_CORE_NONE_GUARD)
    prefix_at = next(i for i, line in enumerate(lines)
                     if line.strip() == W._GDN_CORE_PREFIX_GUARD)
    rows_at = next(i for i, line in enumerate(lines)
                   if line.strip() == W._GDN_CORE_ROWS_LINE)
    merge_at = min(i for i, line in enumerate(lines) if W._GDN_CORE_MERGE in line)
    fill = W._GDN_CORE_SHIM
    # both early returns are covered with the whole-buffer call, *before* their return
    assert fill + "(core_attn_out, 0)" in lines[none_at + 2]
    assert lines[none_at + 3].strip() == "return"
    assert fill + "(core_attn_out, 0)" in lines[prefix_at + 2]
    assert lines[prefix_at + 3].strip() == "return"
    # the prologue sits after the live row count and before every merge
    assert fill + "(core_attn_out, num_actual_tokens)" in lines[rows_at + 1]
    assert rows_at < merge_at
    # exactly three insertions; nothing removed
    assert plan["removed_lines"] == 0
    assert plan["inserted"].count(fill) == 3
    compile(rendered, "<test:gdn-core>", "exec")


def test_gdn_core_transform_matches_the_real_vendor_file() -> None:
    src = _vendor_source("vllm_ascend/attention/gdn.py", "AscendGatedDeltaNetAttention",
                         "_forward_core")
    plan = W._patched_gdn_core_source(src)
    assert plan["inserted"].count(W._GDN_CORE_SHIM) == 3
    compile(plan["source"], "<real:gdn-core>", "exec")


@pytest.mark.parametrize(
    "mutate, message",
    [
        # a guard disappears: the early path would hand an unfilled buffer to the consumer
        (lambda s: s.replace("if attn_metadata is None:", "if attn_metadata is not None:"),
         "expected exactly 1"),
        # a guard is duplicated: two returns, no single proof
        (lambda s: s.replace(
            "        if attn_metadata is None:\n            # V1 profile run\n            return\n",
            "        if attn_metadata is None:\n            # V1 profile run\n            return\n"
            "        if attn_metadata is None:\n            return\n"),
         "expected exactly 1"),
        # the guard body writes before returning: our whole-buffer fill would be one of two writes
        (lambda s: s.replace(
            "        if attn_metadata is None:\n            # V1 profile run\n            return\n",
            "        if attn_metadata is None:\n            # V1 profile run\n"
            "            core_attn_out.zero_()\n            return\n"),
         "does not return directly"),
        # the live row count moved or vanished
        (lambda s: s.replace("num_actual_tokens = attn_metadata.num_actual_tokens",
                             "num_actual_tokens = 1"),
         "expected exactly 1"),
        # no merge left to precede
        (lambda s: s.replace("core_attn_out[:num_actual_tokens] = attn_metadata.src",
                             "attn_metadata.src"),
         "no longer writes"),
        # a return between the fill and the merge would skip the fill after we decided it runs
        (lambda s: s.replace("        num_actual_tokens = attn_metadata.num_actual_tokens\n",
                             "        num_actual_tokens = attn_metadata.num_actual_tokens\n"
                             "        return\n"),
         "a return sits between"),
        (lambda s: s.replace("        num_actual_tokens = attn_metadata.num_actual_tokens\n",
                             "        _tileinfer_gdn_zero_unwritten(core_attn_out, 0)\n"
                             "        num_actual_tokens = attn_metadata.num_actual_tokens\n"),
         "already patched"),
    ],
)
def test_gdn_core_transform_fails_closed(mutate, message) -> None:
    with pytest.raises(RuntimeError, match=message):
        W._patched_gdn_core_source(mutate(_VENDOR_CORE()))


def test_qsa_transform_replaces_the_one_statement() -> None:
    plan = W._patched_qsa_source(_QSA_LIKE)
    assert plan["removed"] == "        output.zero_()\n"
    assert plan["inserted"] == "        _tileinfer_qsa_output_zero(output, num_tokens)\n"
    assert "output.zero_()" not in plan["source"]
    compile(plan["source"], "<test:qsa>", "exec")


def test_qsa_transform_matches_the_real_vendor_file() -> None:
    src = _vendor_source("vllm_ascend/models/qwen4_exp/qsa.py", "AscendQSAImpl", "_dispatch_qsa")
    plan = W._patched_qsa_source(src)
    assert plan["inserted"].strip() == "_tileinfer_qsa_output_zero(output, num_tokens)"
    compile(plan["source"], "<real:qsa>", "exec")


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda s: s.replace("output.zero_()", "output.fill_(0)"), "expected exactly 1"),
        (lambda s: s.replace("output.zero_()", "output.zero_()\n        output.zero_()"),
         "expected exactly 1"),
        # The shim is handed ``num_tokens``: if the vendor stops defining it on the line before,
        # the patch must refuse rather than pass a stale/absent count.
        (lambda s: s.replace("num_tokens = attn_metadata.num_actual_tokens",
                             "num_tokens = len(rows)"),
         "the line before"),
        (lambda s: s.replace("output.zero_()", "output.zero_().contiguous()"),
         "not a statement of its own"),
        (lambda s: s.replace("output.zero_()", "_tileinfer_qsa_output_zero(output, 1)"),
         "already patched"),
    ],
)
def test_qsa_transform_fails_closed(mutate, message) -> None:
    with pytest.raises(RuntimeError, match=message):
        W._patched_qsa_source(mutate(_QSA_LIKE))


# --------------------------------------------------------------------------- gates / fills
def test_gdn_gate_allows_only_a_full_coverage_step() -> None:
    assert W.covers_whole_buffer(_Step(1), 1) is True
    assert W.covers_whole_buffer(_Step(8), 8) is True
    # the count is the *only* condition: all three merge branches write [:num_actual_tokens]
    assert W.covers_whole_buffer(_Step(8), 8) is True
    # a padded graph replay, an inverted step, an empty step, an absent step: keep the zero
    assert W.covers_whole_buffer(_Step(1), 8) is False
    assert W.covers_whole_buffer(_Step(8), 1) is False
    assert W.covers_whole_buffer(_Step(0), 1) is False
    assert W.covers_whole_buffer(None, 1) is False


def test_gdn_gate_never_raises_on_an_unprovable_count() -> None:
    class _Sym:
        def __int__(self):
            raise TypeError("symbolic")

    assert W.covers_whole_buffer(_Step(_Sym()), 1) is False
    assert W.covers_whole_buffer(object(), 1) is False


def test_qsa_gate_allows_only_a_buffer_without_padding_rows() -> None:
    assert W.qsa_has_no_padding_rows(1, 1) is True
    assert W.qsa_has_no_padding_rows(8, 8) is True
    assert W.qsa_has_no_padding_rows(8, 1) is False   # padded graph replay: keep the zero
    assert W.qsa_has_no_padding_rows(0, 0) is False
    assert W.qsa_has_no_padding_rows(1, 0) is False


def test_qsa_shim_zeroes_exactly_when_the_step_has_padding(monkeypatch) -> None:
    monkeypatch.setattr(W, "_ENABLED", True)
    sentinel = torch.full((8, 2, 4), 7.0)
    W._qsa_output_zero(sentinel, 1)                  # padded: must zero
    assert torch.equal(sentinel, torch.zeros_like(sentinel))
    kept = torch.full((4, 2, 4), 7.0)
    W._qsa_output_zero(kept, 4)                      # no padding: no launch
    assert torch.equal(kept, torch.full_like(kept, 7.0))


def test_gdn_tail_fill_zeroes_only_the_rows_the_merge_cannot_write() -> None:
    """``actual < rows``: the tail is zeroed; ``actual == rows``: no kernel at all."""
    poisoned = torch.full((4, 2, 8), float("nan"))
    W._gdn_zero_unwritten(poisoned, 1)
    assert torch.isnan(poisoned[0]).all()            # row 0 is the merge's, untouched here
    assert torch.equal(poisoned[1:], torch.zeros(3, 2, 8))

    covered = torch.full((4, 2, 8), float("nan"))
    W._gdn_zero_unwritten(covered, 4)                # nothing to fill, so no launch
    assert torch.isnan(covered).all()

    early = torch.full((4, 2, 8), float("nan"))
    W._gdn_zero_unwritten(early, 0)                  # the two early returns pass 0
    assert torch.equal(early, torch.zeros(4, 2, 8))


def test_allocation_is_empty_only_when_the_core_fill_is_proven(monkeypatch) -> None:
    """Fail-closed: without the proven op body the allocation stays the vendor's zeros."""
    monkeypatch.setattr(W, "_ENABLED", True)
    monkeypatch.setattr(W, "_GDN_CORE_OK", True)
    W._core_attn_out("p", (4, 2, 8), dtype=torch.float32, device="cpu")
    assert W.metrics()["zeros_skipped"] == 1

    monkeypatch.setattr(W, "_GDN_CORE_OK", False)
    kept = W._core_attn_out("p", (4, 2, 8), dtype=torch.float32, device="cpu")
    assert torch.equal(kept, torch.zeros(4, 2, 8))
    assert W.metrics()["gdn_zeros_kept"] == 1
    assert W.metrics()["zeros_kept"] == 1


def test_unproven_core_patch_falls_back_to_vendor_zeros_not_a_crash(monkeypatch) -> None:
    """The landed arm's one safety valve: no proven tail fill -> the vendor's zeroed buffer.

    This is the state a *late* vendor copy or a missed binding produces: ``_ENABLED`` is true (the
    default) but ``_GDN_CORE_OK`` never became true, and the forward must still return a fully
    zeroed buffer of the requested shape - the vendor guarantee, at the vendor cost - while the
    fallback is counted so "on but ineffective" cannot hide.
    """
    monkeypatch.setattr(W, "_ENABLED", True)
    monkeypatch.setattr(W, "_GDN_CORE_OK", False)
    buf = W._core_attn_out("model.layers.0.linear_attn", (8, 4, 128),
                           dtype=torch.bfloat16, device="cpu")
    assert buf.shape == (8, 4, 128) and buf.dtype is torch.bfloat16
    assert torch.equal(buf, torch.zeros(8, 4, 128, dtype=torch.bfloat16))
    assert W.metrics()["gdn_zeros_kept"] == 1
    assert W.metrics()["gdn_core_ok"] is False


def test_switch_defaults_on_and_only_explicit_off_values_disable_it(monkeypatch) -> None:
    """The landed default is on; a typo must not silently disable it (unrecognized == on)."""
    monkeypatch.delenv(W._ENV, raising=False)
    monkeypatch.delenv(W._DISABLE_ENV, raising=False)
    assert W.configure_from_env()["requested"] is True          # unset -> on
    for value in ("1", "true", "on", "again", ""):             # truthy *and* unrecognized
        monkeypatch.setenv(W._ENV, value)
        assert W.configure_from_env()["requested"] is True, value
    for value in ("0", "false", "no", "off", "disable"):
        monkeypatch.setenv(W._ENV, value)
        assert W.configure_from_env()["requested"] is False, value


def test_disable_env_beats_the_arm_switch(monkeypatch) -> None:
    monkeypatch.setenv(W._ENV, "1")
    monkeypatch.delenv(W._DISABLE_ENV, raising=False)
    assert W.configure_from_env()["requested"] is True
    monkeypatch.setenv(W._DISABLE_ENV, "1")
    env = W.configure_from_env()
    assert env["requested"] is False and env["disabled_by"] == W._DISABLE_ENV
    monkeypatch.delenv(W._ENV, raising=False)                   # disable alone is enough too
    assert W.configure_from_env()["requested"] is False


# --------------------------------------------------------------------------- install / uninstall
#: ``(module name, method name) -> the source ``inspect.getsource`` answers there.
_METHODS: dict = {}


def _fake_module(monkeypatch, module_name: str, src: str, class_name: str):
    """A module shaped like the vendor one, with ``inspect.getsource`` answering per method."""
    mod = types.ModuleType(module_name)
    ns: dict = {"torch": torch, "__name__": module_name,
                "get_forward_context": _get_forward_context}
    exec(compile(textwrap.dedent(src), f"<fake:{module_name}>", "exec"), ns)  # noqa: S102
    cls = ns[class_name]
    cls.__module__ = module_name
    setattr(mod, class_name, cls)
    monkeypatch.setitem(sys.modules, module_name, mod)
    tree = ast.parse(textwrap.dedent(src))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef):
                    _METHODS[(module_name, sub.name)] = ast.get_source_segment(
                        textwrap.dedent(src), sub)
    monkeypatch.setattr(W, "_inspect_source",
                        lambda fn: _METHODS[(fn.__module__, fn.__name__)])
    return mod, cls, ns


def _fake_exec_module(monkeypatch, gdn_cls, forward=None, core=None):
    """The Qwen class as ``patch_qwen3_5`` leaves it: *copies* of the Ascend function objects."""
    mod = types.ModuleType(W._GDN_EXEC_MODULE)
    attrs = {"forward": forward if forward is not None else gdn_cls.forward,
             "_forward_core": core if core is not None else gdn_cls._forward_core}
    cls = type(W._GDN_EXEC_CLASS, (), attrs)
    cls.__module__ = W._GDN_EXEC_MODULE
    setattr(mod, W._GDN_EXEC_CLASS, cls)
    monkeypatch.setitem(sys.modules, W._GDN_EXEC_MODULE, mod)
    return mod, cls


def _install_fakes(monkeypatch, gdn_src=_VENDOR_LIKE, qsa_src=_QSA_LIKE):
    _fake_module(monkeypatch, W._GDN_MODULE, gdn_src, W._GDN_CLASS)
    _fake_module(monkeypatch, W._QSA_MODULE, qsa_src, W._QSA_CLASS)
    gdn_cls = sys.modules[W._GDN_MODULE].AscendGatedDeltaNetAttention
    _fake_exec_module(monkeypatch, gdn_cls)
    return W.install(enabled=True)


def test_install_off_touches_no_vendor_module(monkeypatch) -> None:
    monkeypatch.setenv(W._ENV, "0")
    mod, cls, _ = _fake_module(monkeypatch, W._GDN_MODULE, _VENDOR_LIKE, W._GDN_CLASS)
    original_forward, original_core = cls.forward, cls._forward_core
    report = W.install()
    assert report["installed"] is False
    assert "disabled" in report["reason"]
    assert cls.forward is original_forward and cls._forward_core is original_core
    assert not hasattr(mod, W._GDN_SHIM) and not hasattr(mod, W._GDN_CORE_SHIM)


def test_install_patches_three_sites_and_publishes_the_shims(monkeypatch) -> None:
    report = _install_fakes(monkeypatch)
    assert report["installed"] is True, report
    assert [s["site"].split(":")[1] for s in report["sites"]] == [
        f"{W._GDN_CLASS}.{W._GDN_CORE_METHOD}",
        f"{W._GDN_CLASS}.{W._GDN_METHOD}",
        f"{W._QSA_CLASS}.{W._QSA_METHOD}",
    ]
    gdn_mod = sys.modules[W._GDN_MODULE]
    qsa_mod = sys.modules[W._QSA_MODULE]
    # dynamo re-resolves globals through the *module* namespace
    assert gdn_mod._tileinfer_core_attn_out is W._core_attn_out
    assert gdn_mod._tileinfer_gdn_zero_unwritten is W._gdn_zero_unwritten
    assert qsa_mod._tileinfer_qsa_output_zero is W._qsa_output_zero
    assert W.metrics()["gdn_core_ok"] is True
    assert W.metrics()["gdn_core_binding"] == "adopted"
    assert W.metrics()["gdn_binding"] == "adopted"
    assert W.install(enabled=True)["reason"] == "already installed"
    # and turning the switch back off must not leave a patch behind while claiming to be off
    original = (gdn_mod.AscendGatedDeltaNetAttention.forward,
                gdn_mod.AscendGatedDeltaNetAttention._forward_core)
    off = W.install(enabled=False)
    assert off["reason"].startswith("disabled; the previous install was removed")
    assert gdn_mod.AscendGatedDeltaNetAttention.forward is original[0].__wrapped__
    assert gdn_mod.AscendGatedDeltaNetAttention._forward_core is original[1].__wrapped__


def test_uninstall_restores_the_original_function_objects(monkeypatch) -> None:
    gdn_mod, gdn_cls, _ = _fake_module(monkeypatch, W._GDN_MODULE, _VENDOR_LIKE, W._GDN_CLASS)
    qsa_mod, qsa_cls, _ = _fake_module(monkeypatch, W._QSA_MODULE, _QSA_LIKE, W._QSA_CLASS)
    # the Qwen class really holds copies of both Ascend methods before us -- the vendor shape
    _, qwen_cls = _fake_exec_module(monkeypatch, gdn_cls)
    before = (gdn_cls.forward, gdn_cls._forward_core, qsa_cls._dispatch_qsa,
              qwen_cls.forward, qwen_cls._forward_core)
    report = W.install(enabled=True)
    assert report["sites"][0]["binding"]["binding"] == "adopted"
    assert report["sites"][1]["binding"]["binding"] == "adopted"
    assert qwen_cls.forward is not before[3]          # the executed class got the patches
    assert qwen_cls._forward_core is not before[4]
    assert W.metrics()["gdn_binding"] == "adopted"
    assert W.metrics()["gdn_core_binding"] == "adopted"
    W.uninstall()
    assert gdn_cls.forward is before[0]
    assert gdn_cls._forward_core is before[1]
    assert qsa_cls._dispatch_qsa is before[2]
    assert qwen_cls.forward is before[3]              # and a stand-down gives them back
    assert qwen_cls._forward_core is before[4]
    assert not hasattr(gdn_mod, W._GDN_SHIM) and not hasattr(gdn_mod, W._GDN_CORE_SHIM)
    assert not hasattr(qsa_mod, W._QSA_SHIM)
    assert W.metrics()["installed"] is False


def test_a_forward_the_vendor_swapped_is_reported_not_patched(monkeypatch) -> None:
    """If the Qwen class holds a *different* forward, patching it would be a guess: say so."""
    _fake_module(monkeypatch, W._GDN_MODULE, _VENDOR_LIKE, W._GDN_CLASS)
    _fake_module(monkeypatch, W._QSA_MODULE, _QSA_LIKE, W._QSA_CLASS)
    foreign = lambda self, hidden_states: hidden_states  # noqa: E731 - a different code object
    _, qwen_cls = _fake_exec_module(monkeypatch, sys.modules[W._GDN_MODULE]
                                    .AscendGatedDeltaNetAttention, forward=foreign)
    report = W.install(enabled=True)
    by_site = {s["site"].split(":")[1]: s for s in report["sites"]}
    binding = by_site[f"{W._GDN_CLASS}.{W._GDN_METHOD}"]["binding"]
    assert binding["binding"] == "not-adopted", binding
    assert "not the Ascend forward" in binding["reason"]
    assert qwen_cls.forward is foreign               # untouched


def test_the_copy_is_found_by_code_identity_not_by_class_name(monkeypatch) -> None:
    """The vendored copy is one *function object* on two classes: ``__code__`` is the discriminator.

    A class that merely inherits the method is folded onto the class that defines it (so one
    binding, one rebind), and a look-alike with an equal-but-different code object is not a
    candidate at all - patching it would be a guess about what that method does.
    """
    def forward(self, hidden_states):            # noqa: ANN001 - shaped like the vendor's
        return hidden_states

    def look_alike(self, hidden_states):         # noqa: ANN001 - same shape, different code
        return hidden_states

    ascend_like = type("AscendLike", (), {"forward": forward})
    qwen_like = type("QwenLike", (), {"forward": forward})       # the copy
    derived = type("DerivedLike", (ascend_like,), {})          # inherits: not a second binding
    foreign = type("ForeignKey", (), {"forward": look_alike})
    mod = types.ModuleType("fake_gdn_holders")
    mod.A, mod.B, mod.C, mod.D = ascend_like, qwen_like, derived, foreign
    monkeypatch.setitem(sys.modules, "fake_gdn_holders", mod)

    owners = {id(owner) for (_m, owner, _a, _f) in W._gdn_holders(forward.__code__)}
    assert id(ascend_like) in owners and id(qwen_like) in owners
    assert id(derived) not in owners            # folded onto AscendLike
    assert id(foreign) not in owners            # different code object


def test_both_copies_made_after_install_are_adopted_at_layer_construction(monkeypatch) -> None:
    """The vendor copy can land after us; construction is the one point before any forward.

    Install-first order is what makes this real: the executed class still holds *different*
    functions when ``install`` runs, so the scan cannot see the copies.  The vendor later assigns
    the **pristine** function objects (the stale-reference case), and the layer-construction hook
    must adopt both in place - once, class-wide, so every replay after that is the fast path.
    """
    gdn_mod, gdn_cls, _ = _fake_module(monkeypatch, W._GDN_MODULE, _VENDOR_LIKE, W._GDN_CLASS)
    _fake_module(monkeypatch, W._QSA_MODULE, _QSA_LIKE, W._QSA_CLASS)
    pristine_forward, pristine_core = gdn_cls.forward, gdn_cls._forward_core
    foreign_forward = lambda self, hidden_states: hidden_states          # noqa: E731
    foreign_core = lambda self, buffer: None                             # noqa: E731
    _, qwen_cls = _fake_exec_module(monkeypatch, gdn_cls, forward=foreign_forward,
                                    core=foreign_core)

    report = W.install(enabled=True)
    by_site = {s["site"].split(":")[1]: s for s in report["sites"]}
    assert by_site[f"{W._GDN_CLASS}.{W._GDN_METHOD}"]["binding"]["binding"] == "not-adopted"
    assert by_site[f"{W._GDN_CLASS}.{W._GDN_CORE_METHOD}"]["binding"]["binding"] == "not-adopted"
    assert W.metrics()["gdn_core_ok"] is False        # fail closed until adopted
    assert W.metrics()["gdn_candidates"] == 0

    qwen_cls.forward = pristine_forward               # the vendor's late copy, from its stale ref
    qwen_cls._forward_core = pristine_core
    qwen_cls()                                        # layer construction runs the hook
    assert qwen_cls.forward is gdn_cls.forward        # rebound to the patched body, class-wide
    assert qwen_cls._forward_core is gdn_cls._forward_core
    assert W.metrics()["gdn_late_adopt"] == 1
    assert W.metrics()["gdn_core_late_adopt"] == 1
    assert W.metrics()["gdn_core_ok"] is True         # and the allocation may now be empty
    assert W.metrics()["gdn_binding"] == "adopted"
    assert W.metrics()["gdn_core_binding"] == "adopted"
    qwen_cls()                                        # fast path: not counted twice
    assert W.metrics()["gdn_late_adopt"] == 1
    assert W.metrics()["gdn_core_late_adopt"] == 1


def test_a_core_patch_that_cannot_be_found_keeps_the_vendor_zeros(monkeypatch) -> None:
    broken = _VENDOR_LIKE.replace("num_actual_tokens = attn_metadata.num_actual_tokens",
                                  "num_actual_tokens = 1")
    report = _install_fakes(monkeypatch, gdn_src=broken)
    by_site = {s["site"].split(":")[1]: s for s in report["sites"]}
    core = by_site[f"{W._GDN_CLASS}.{W._GDN_CORE_METHOD}"]
    assert core["installed"] is False
    assert "expected exactly 1" in core["reason"]
    # fail closed: the allocation is *not* switched to torch.empty when the fill is unproven
    forward = by_site[f"{W._GDN_CLASS}.{W._GDN_METHOD}"]
    assert forward["installed"] is False
    assert "not proven" in forward["reason"]
    assert W.metrics()["gdn_core_ok"] is False
    # and the dump names the half-install instead of reporting a bare "installed"
    failures = W.metrics()["site_failures"]
    assert f"{W._GDN_MODULE}:{W._GDN_CLASS}.{W._GDN_CORE_METHOD}" in failures
    assert f"{W._GDN_MODULE}:{W._GDN_CLASS}.{W._GDN_METHOD}" in failures
    # the other site still installs: one bad anchor must not cost the good one
    assert by_site[f"{W._QSA_CLASS}.{W._QSA_METHOD}"]["installed"] is True
    assert report["installed"] is True


def test_a_forward_patch_that_cannot_be_found_leaves_the_allocation_alone(monkeypatch) -> None:
    broken = _VENDOR_LIKE.replace("core_attn_out = torch.zeros(", "core_attn_out = _other(")
    report = _install_fakes(monkeypatch, gdn_src=broken)
    by_site = {s["site"].split(":")[1]: s for s in report["sites"]}
    assert by_site[f"{W._GDN_CLASS}.{W._GDN_METHOD}"]["installed"] is False
    assert "expected exactly 1" in by_site[f"{W._GDN_CLASS}.{W._GDN_METHOD}"]["reason"]
    # the core site is independent and still installs; the allocation keeps the vendor's zeros
    assert by_site[f"{W._GDN_CLASS}.{W._GDN_CORE_METHOD}"]["installed"] is True
    assert by_site[f"{W._QSA_CLASS}.{W._QSA_METHOD}"]["installed"] is True
    assert report["installed"] is True


# --------------------------------------------------------------------------- equivalence
def _build_patched_class(monkeypatch, poison: bool = False):
    """Build the fake class with *both* patched methods, optionally poisoning the allocation.

    ``torch.empty`` in the real graph returns whatever the pool held; the poison wrapper makes
    that residual NaN, the worst case for "was a row read before it was written".
    """
    ns: dict = {"torch": torch, "__name__": "fake_vendor",
                "get_forward_context": _get_forward_context}
    exec(compile(textwrap.dedent(_VENDOR_LIKE), "<fake>", "exec"), ns)  # noqa: S102
    cls = ns[W._GDN_CLASS]
    pns = dict(ns)
    pns[W._GDN_SHIM] = W._core_attn_out
    pns[W._GDN_CORE_SHIM] = W._gdn_zero_unwritten
    if poison:
        def poisoned(prefix, shape, dtype=None, device=None):
            buf = W._core_attn_out(prefix, shape, dtype=dtype, device=device)
            buf.fill_(float("nan"))
            return buf

        pns[W._GDN_SHIM] = poisoned
    plans = {
        W._GDN_METHOD: W._patched_gdn_source(_VENDOR_METHOD()),
        W._GDN_CORE_METHOD: W._patched_gdn_core_source(_VENDOR_CORE()),
    }
    for method, plan in plans.items():
        exec(compile(plan["source"], f"<fake-patched:{method}>", "exec"), pns)  # noqa: S102
        setattr(cls, method, pns[method])
    monkeypatch.setattr(W, "_ENABLED", True)
    monkeypatch.setattr(W, "_GDN_CORE_OK", True)
    return cls, pns


def _drive(monkeypatch, patched: bool, rows: int, actual: int):
    """Run the fake vendor forward end to end for one arm; return the buffer the consumer sees."""
    if patched:
        cls, _ = _build_patched_class(monkeypatch, poison=True)
    else:
        ns: dict = {"torch": torch, "__name__": "fake_vendor",
                    "get_forward_context": _get_forward_context}
        exec(compile(textwrap.dedent(_VENDOR_LIKE), "<fake>", "exec"), ns)  # noqa: S102
        cls = ns[W._GDN_CLASS]
        monkeypatch.setattr(W, "_ENABLED", False)
        monkeypatch.setattr(W, "_GDN_CORE_OK", False)
    torch.manual_seed(20261211)
    _CTX["metadata"] = _Step(actual, src=torch.randn(actual, 4, 16))
    return cls().forward(torch.zeros(rows, 8))


@pytest.mark.parametrize("actual", [1, 4])
def test_buffer_contents_are_identical_with_the_op_body_fill(monkeypatch, actual: int) -> None:
    """The arm's safety claim: the patched (poisoned-empty) buffer is bitwise the zeroed one."""
    off = _drive(monkeypatch, False, rows=4, actual=actual)
    on = _drive(monkeypatch, True, rows=4, actual=actual)
    assert torch.equal(off, on)
    assert torch.isfinite(on).all()
    if actual < 4:
        assert W.metrics()["gdn_tail_zeroed"] >= 1
    else:
        assert W.metrics()["gdn_tail_zeroed"] == 0


def test_the_early_return_arms_zero_the_whole_buffer(monkeypatch) -> None:
    """``attn_metadata is None`` (the V1 profile path): nothing merges, so everything must be 0."""
    off = _drive(monkeypatch, False, rows=4, actual=1)       # zeros allocation, normal merge
    # B arm with the vendor early return: whole-buffer fill, no merge at all
    cls, _ = _build_patched_class(monkeypatch, poison=True)
    _CTX["metadata"] = None
    on = cls().forward(torch.zeros(4, 8))
    assert torch.equal(on, torch.zeros(4, 4, 16))
    assert off.shape == on.shape
    assert W.metrics()["gdn_tail_full"] >= 1


def test_the_equivalence_test_can_go_red(monkeypatch) -> None:
    """Negative control: a missing tail fill hands NaN to the consumer, so the test is not vacuous.

    Same allocation (poisoned), two core bodies: the real one fills the tail before the merge, the
    forced no-op does not, and the two buffers differ exactly where the producer never wrote.
    """
    off = _drive(monkeypatch, False, rows=4, actual=1)
    cls, pns = _build_patched_class(monkeypatch, poison=True)
    pns[W._GDN_CORE_SHIM] = lambda core_attn_out, actual: None       # the "forgot the fill" arm
    _CTX["metadata"] = _Step(1, src=torch.randn(1, 4, 16))
    bad = cls().forward(torch.zeros(4, 8))
    assert not torch.equal(off, bad)
    assert torch.isnan(bad[1:]).all()


# --------------------------------------------------------------------------- metrics
def test_metrics_block_is_published_in_both_arms(monkeypatch) -> None:
    monkeypatch.setenv(W._ENV, "0")
    W.install()
    block = metrics.COUNTERS.snapshot()["element_waste"]
    assert block["enabled"] is False and block["installed"] is False
    assert block["payload_calls_per_step"] == 40
    assert "eager" in block["counter_scope"]
    assert block["gdn_core_ok"] is False
    W.uninstall()
    assert metrics.COUNTERS.snapshot()["element_waste"] == {}
