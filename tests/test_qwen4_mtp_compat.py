"""The Qwen4 MTP draft-config shim: conditioned injection, rollback, and zero behaviour.

The shim changes a *draft* config that vLLM builds in-process from the served checkpoint, so
the tests do not need vLLM, a device, or the 20 GB checkpoint: a tiny fake
``vllm.config.speculative`` module stands in for the vendor, and the assertions are about

* the exact condition (``method == "mtp"`` **and** pre-rename ``qwen4_moe`` model type **and**
  a real MTP head) -- everything else must come out byte-identical;
* the fields upstream's own ``qwen4_exp`` branch would set, so the draft resolves to
  ``Qwen4ExpMTP`` instead of a second full Qwen4;
* ``TILEINFER_DISABLE_QWEN4_MTP_COMPAT=1`` restoring the vendor objects untouched;
* fail-closed behaviour when the rewrite cannot be completed.

Why a fake module instead of the real one: the CPU suite must not import vLLM, and the property
under test is "what we do to the config object vLLM hands us", not vLLM's own branch.
"""

from __future__ import annotations

import pickle
import sys
import types
from typing import Any, Literal

import pathlib

import pytest

from tileinfer.bridge import qwen4_mtp_compat


# --------------------------------------------------------------------------------------------
# fakes
# --------------------------------------------------------------------------------------------

def _config(model_type: str, text_model_type: str = "qwen4_moe_text", **text: Any):
    """The shape of the checkpoint config vLLM hands the override: nested ``text_config``."""
    text_config = types.SimpleNamespace(model_type=text_model_type, **text)
    return types.SimpleNamespace(
        model_type=model_type,
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config=text_config,
    )

def _mtp_checkpoint(**overrides: Any):
    fields = {
        "mtp_num_hidden_layers": 1,
        "hc_count": 4,
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "vocab_size": 248320,
    }
    fields.update(overrides)
    return _config("qwen4_moe", "qwen4_moe_text", **fields)


def _vendor_override(hf_config: Any, transformers_mtp_overrides: Any = None) -> Any:
    """Stand-in for vLLM's own ``hf_config_override``: it only knows the new spelling."""

    def _update(values: dict) -> None:
        for key, value in values.items():
            setattr(hf_config, key, value)

    if transformers_mtp_overrides is not None:
        _update(transformers_mtp_overrides)
        return hf_config
    if getattr(hf_config, "model_type", None) in {"qwen4_exp", "qwen4_exp_text"}:
        hf_config.model_type = "qwen4_exp_mtp"
    if getattr(hf_config, "model_type", None) == "qwen4_exp_mtp":
        text = hf_config.text_config
        _update(
            {
                "hc_mult": int(text.hc_count),
                "n_predict": int(text.mtp_num_hidden_layers),
                "architectures": ["Qwen4ExpMTP"],
                "index_share_for_mtp_iteration": False,
            }
        )
    return hf_config


class _DraftModelConfig:
    """The draft ``ModelConfig``-ish holder the fake post-init fills, like vLLM's configure()."""

    def __init__(self, hf_config: Any) -> None:
        self.hf_config = hf_config


class _FakeSpeculativeConfig:
    """Enough of ``SpeculativeConfig`` for both wrappers: method + build-the-draft."""

    method: Any = None

    def __post_init__(self) -> None:
        draft = getattr(self, "_draft", None)
        if draft is not None:
            self.draft_model_config = _DraftModelConfig(
                type(self).hf_config_override(draft)
            )

    @staticmethod
    def hf_config_override(hf_config: Any, transformers_mtp_overrides: Any = None) -> Any:
        return _vendor_override(hf_config, transformers_mtp_overrides)


def _fake_vllm_modules() -> dict:
    vllm = types.ModuleType("vllm")
    config = types.ModuleType("vllm.config")
    speculative = types.ModuleType("vllm.config.speculative")
    speculative.SpeculativeConfig = _FakeSpeculativeConfig
    speculative.MTPModelTypes = Literal["mtp"]
    config.speculative = speculative
    vllm.config = config
    return {
        "vllm": vllm,
        "vllm.config": config,
        "vllm.config.speculative": speculative,
    }


@pytest.fixture
def fake_vllm(monkeypatch):
    """Install the fake vendor module *before* the shim wraps it; restore the shim after."""
    modules = _fake_vllm_modules()
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delenv(qwen4_mtp_compat.DISABLE_ENV, raising=False)
    qwen4_mtp_compat.reset()
    yield modules["vllm.config.speculative"]
    qwen4_mtp_compat.reset()


def _build_draft(method: str, hf_config: Any):
    """Run the wrapped post-init exactly like ``SpeculativeConfig.__post_init__`` would."""
    cls = sys.modules["vllm.config.speculative"].SpeculativeConfig
    spec = cls()
    spec.method = method
    spec._draft = hf_config
    spec.__post_init__()
    return spec.draft_model_config.hf_config


# --------------------------------------------------------------------------------------------
# the pure condition
# --------------------------------------------------------------------------------------------

def test_updates_match_the_upstream_qwen4_exp_branch():
    updates = qwen4_mtp_compat.mtp_compat_updates(_mtp_checkpoint())
    assert updates == {
        "model_type": "qwen4_exp_mtp",
        "hc_mult": 4,
        "n_predict": 1,
        "architectures": ["Qwen4ExpMTP"],
        "index_share_for_mtp_iteration": False,
    }
    # ``num_nextn_predict_layers`` is the older spelling of the same field.
    alt = _mtp_checkpoint(mtp_num_hidden_layers=None, num_nextn_predict_layers=2)
    assert qwen4_mtp_compat.mtp_compat_updates(alt)["n_predict"] == 2


def test_updates_are_pure():
    hf = _mtp_checkpoint()
    before = dict(vars(hf))
    qwen4_mtp_compat.mtp_compat_updates(hf)
    assert vars(hf) == before


@pytest.mark.parametrize(
    "make",
    [
        lambda: _config("qwen4_exp", "qwen4_exp_text", mtp_num_hidden_layers=1, hc_count=4),
        lambda: _config("qwen4_exp_mtp", "qwen4_exp_text", mtp_num_hidden_layers=1, hc_count=4),
        lambda: _config("qwen3_next", "qwen3_next_text", mtp_num_hidden_layers=1, hc_count=4),
        lambda: _config("qwen4_moe", "qwen4_moe_text", hc_count=4),                 # no MTP head
        lambda: _config("qwen4_moe", "qwen4_moe_text", mtp_num_hidden_layers=0, hc_count=4),
        lambda: _config("qwen4_moe", "qwen4_moe_text", mtp_num_hidden_layers=1),    # no hc_count
        lambda: _config("qwen4_moe", "qwen4_moe_text", mtp_num_hidden_layers=None, hc_count=4),
    ],
)
def test_not_the_checked_in_family_is_never_a_candidate(make):
    assert qwen4_mtp_compat.mtp_compat_updates(make()) is None


def test_promoted_text_config_with_an_mtp_head_is_a_candidate():
    """A checkpoint that promotes ``text_config`` carries the MTP fields on the top object."""
    promoted = types.SimpleNamespace(
        model_type="qwen4_moe_text", mtp_num_hidden_layers=1, hc_count=4
    )
    updates = qwen4_mtp_compat.mtp_compat_updates(promoted)
    assert updates is not None
    assert updates["n_predict"] == 1
    assert updates["hc_mult"] == 4


# --------------------------------------------------------------------------------------------
# injection through the installed wrappers
# --------------------------------------------------------------------------------------------

def test_mtp_draft_gets_the_mtp_branch(fake_vllm):
    assert qwen4_mtp_compat.install()["installed"] is True

    hf = _build_draft("mtp", _mtp_checkpoint())
    assert hf.model_type == "qwen4_exp_mtp"
    assert hf.architectures == ["Qwen4ExpMTP"]
    assert hf.n_predict == 1
    assert hf.hc_mult == 4
    assert hf.index_share_for_mtp_iteration is False
    # The draft-local fields the model reads are untouched.
    assert hf.text_config.mtp_num_hidden_layers == 1

    state = qwen4_mtp_compat.status()
    assert state["injections"] == 1
    assert state["last"] == {
        "from_model_type": "qwen4_moe",
        "to_model_type": "qwen4_exp_mtp",
        "n_predict": 1,
        "hc_mult": 4,
    }


def test_target_side_config_is_not_shared_with_the_draft(fake_vllm):
    """The rewrite must be draft-local; the served model's own config object is a different one."""
    assert qwen4_mtp_compat.install()["installed"] is True
    target = _mtp_checkpoint()
    draft = _mtp_checkpoint()
    assert target is not draft
    _build_draft("mtp", draft)
    assert draft.model_type == "qwen4_exp_mtp"
    assert target.model_type == "qwen4_moe"
    assert target.architectures == ["Qwen4MoeForConditionalGeneration"]
    assert not hasattr(target, "n_predict")


def test_other_methods_and_other_models_are_untouched(fake_vllm):
    assert qwen4_mtp_compat.install()["installed"] is True

    # method is not MTP: even the MTP-capable checkpoint must not be rewritten.
    eagle = _build_draft("eagle3", _mtp_checkpoint())
    assert eagle.model_type == "qwen4_moe"
    assert not hasattr(eagle, "n_predict")

    # a draft checkpoint of the new family: vendor already handles it, we add nothing.
    exp = _config("qwen4_exp", "qwen4_exp_text", mtp_num_hidden_layers=1, hc_count=4)
    vendor_only = _config("qwen4_exp", "qwen4_exp_text", mtp_num_hidden_layers=1, hc_count=4)
    got = _build_draft("mtp", exp)
    expected = _vendor_override(vendor_only)
    assert got.model_type == expected.model_type == "qwen4_exp_mtp"
    assert got.n_predict == expected.n_predict
    assert got.hc_mult == expected.hc_mult
    assert qwen4_mtp_compat.status()["injections"] == 0


def test_no_draft_config_means_no_work(fake_vllm):
    assert qwen4_mtp_compat.install()["installed"] is True
    cls = fake_vllm.SpeculativeConfig
    for method in ("ngram", "mtp", None):
        spec = cls()
        spec.method = method
        spec.__post_init__()  # no ``_draft``: nothing to rewrite
    assert qwen4_mtp_compat.status()["injections"] == 0


# --------------------------------------------------------------------------------------------
# rollback and fail-closed
# --------------------------------------------------------------------------------------------

def test_disable_env_restores_the_vendor_objects(fake_vllm, monkeypatch):
    vendor_override = fake_vllm.SpeculativeConfig.hf_config_override
    vendor_post_init = fake_vllm.SpeculativeConfig.__post_init__
    monkeypatch.setenv(qwen4_mtp_compat.DISABLE_ENV, "1")

    state = qwen4_mtp_compat.install()
    assert state["installed"] is False
    assert qwen4_mtp_compat.DISABLE_ENV in state["reason"]
    # Nothing was wrapped, so the rolled-back process is the vendor process.
    assert fake_vllm.SpeculativeConfig.hf_config_override is vendor_override
    assert fake_vllm.SpeculativeConfig.__post_init__ is vendor_post_init

    hf = _build_draft("mtp", _mtp_checkpoint())
    assert hf.model_type == "qwen4_moe"          # vendor keeps the pre-rename type
    assert not hasattr(hf, "n_predict")


def test_disable_env_wins_even_after_install(fake_vllm, monkeypatch):
    assert qwen4_mtp_compat.install()["installed"] is True
    monkeypatch.setenv(qwen4_mtp_compat.DISABLE_ENV, "1")
    hf = _build_draft("mtp", _mtp_checkpoint())
    assert hf.model_type == "qwen4_moe"
    assert qwen4_mtp_compat.status()["injections"] == 0


def test_a_config_that_cannot_be_updated_is_left_untouched(fake_vllm):
    assert qwen4_mtp_compat.install()["installed"] is True

    class _Frozen(types.SimpleNamespace):
        def __setattr__(self, name, value):
            if name == "hc_mult":
                raise RuntimeError("read-only config")
            super().__setattr__(name, value)

    text = _Frozen(
        model_type="qwen4_moe_text", mtp_num_hidden_layers=1, hc_count=4
    )
    hf = _Frozen(
        model_type="qwen4_moe",
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config=text,
    )
    out = _build_draft("mtp", hf)  # must not raise

    assert out.model_type == "qwen4_moe"                  # rolled back
    assert out.architectures == ["Qwen4MoeForConditionalGeneration"]
    assert not hasattr(out, "n_predict")
    assert "injection failed" in qwen4_mtp_compat.status()["reason"]


def test_vllm_missing_is_reported_not_raised(monkeypatch):
    qwen4_mtp_compat.reset()
    monkeypatch.delenv(qwen4_mtp_compat.DISABLE_ENV, raising=False)
    for name in ("vllm.config.speculative", "vllm.config", "vllm"):
        monkeypatch.setitem(sys.modules, name, None)  # makes `import` raise ImportError
    state = qwen4_mtp_compat.install()
    assert state["installed"] is False
    assert "vllm unavailable" in state["reason"]


def test_install_is_idempotent_and_single_wrapped(fake_vllm):
    first = qwen4_mtp_compat.install()
    wrapped_override = fake_vllm.SpeculativeConfig.hf_config_override
    wrapped_post_init = fake_vllm.SpeculativeConfig.__post_init__
    second = qwen4_mtp_compat.install()
    assert second["installed"] is True
    assert fake_vllm.SpeculativeConfig.hf_config_override is wrapped_override
    assert fake_vllm.SpeculativeConfig.__post_init__ is wrapped_post_init

    hf = _build_draft("mtp", _mtp_checkpoint())
    # A double wrap would nest ``Qwen4ExpMTP`` twice or fail on the second pass; one is right.
    assert hf.architectures == ["Qwen4ExpMTP"]
    assert qwen4_mtp_compat.status()["injections"] == 1
    assert first["installed"] is True


# --------------------------------------------------------------------------------------------
# the callable travels to spawned workers by reference
# --------------------------------------------------------------------------------------------

def test_override_is_picklable_by_reference():
    """The composed override callable rides on the draft ModelConfig into worker processes."""
    assert qwen4_mtp_compat.hf_config_override.__module__ == qwen4_mtp_compat.__name__
    assert qwen4_mtp_compat.hf_config_override.__qualname__ == "hf_config_override"
    round_trip = pickle.loads(pickle.dumps(qwen4_mtp_compat.hf_config_override))
    assert round_trip is qwen4_mtp_compat.hf_config_override
    # A worker that only imports the module (no install()) must still be able to run it: the
    # vendor chain is absent, so it applies the local rewrite or nothing -- never raises.
    assert callable(round_trip)


# --------------------------------------------------------------------------------------------
# the config gate must not check the draft against the served checkpoint's plan
# --------------------------------------------------------------------------------------------

def _fake_platform(monkeypatch):
    """A ``vllm_ascend.platform.NPUPlatform`` with only the method the gate wraps."""
    platform_module = types.ModuleType("vllm_ascend.platform")
    calls: list = []

    class NPUPlatform:
        @classmethod
        def check_and_update_config(cls, vllm_config):
            calls.append(vllm_config)

    platform_module.NPUPlatform = NPUPlatform
    package = types.ModuleType("vllm_ascend")
    package.platform = platform_module
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    monkeypatch.setitem(sys.modules, "vllm_ascend.platform", platform_module)
    return NPUPlatform, calls


def _plan():
    return types.SimpleNamespace(
        model=types.SimpleNamespace(
            arch="Qwen4MoeForConditionalGeneration", name="Qwen4-35B-A3B"
        ),
        parallel=("tp",),
    )


def _vllm_config(*, draft=None, arch="Qwen4MoeForConditionalGeneration", model_config=None):
    target = model_config or types.SimpleNamespace(
        architectures=[arch], max_model_len=32768
    )
    parallel = types.SimpleNamespace(
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
    )
    spec = types.SimpleNamespace(draft_model_config=draft) if draft is not None else None
    return types.SimpleNamespace(
        model_config=target, parallel_config=parallel, speculative_config=spec
    )


def test_draft_identity_is_the_only_thing_the_gate_skips():
    from tileinfer.bridge.autostart import is_speculative_draft_config

    draft = types.SimpleNamespace(architectures=["Qwen4ExpMTP"])
    target = types.SimpleNamespace(architectures=["Qwen4MoeForConditionalGeneration"])

    served = _vllm_config(draft=draft, model_config=target)
    assert is_speculative_draft_config(served) is False   # its own draft exists, but it is target
    draft_config = _vllm_config(draft=draft, model_config=draft)
    assert is_speculative_draft_config(draft_config) is True
    assert is_speculative_draft_config(_vllm_config()) is False  # no speculative_config
    assert is_speculative_draft_config(types.SimpleNamespace()) is False


def test_config_gate_passes_the_speculative_draft_through(monkeypatch):
    from tileinfer.bridge import seams

    platform, calls = _fake_platform(monkeypatch)
    monkeypatch.setattr(seams, "_DRAFT_GATE_LOGGED", False)
    assert seams.install_config_gate(_plan()).ok is True

    draft = types.SimpleNamespace(architectures=["Qwen4ExpMTP"], max_model_len=32768)
    draft_config = _vllm_config(draft=draft, model_config=draft)
    platform.check_and_update_config(draft_config)      # must not raise
    assert calls == [draft_config], "vendor normalisation still has to run for the draft"


def test_config_gate_still_rejects_a_different_served_checkpoint(monkeypatch):
    from tileinfer.bridge import seams

    platform, calls = _fake_platform(monkeypatch)
    monkeypatch.setattr(seams, "_DRAFT_GATE_LOGGED", False)
    seams.install_config_gate(_plan())

    with pytest.raises(RuntimeError, match="plan/model mismatch"):
        platform.check_and_update_config(_vllm_config(arch="SomeOtherModel"))
    assert calls == [], "the vendor hook must not run for a rejected checkpoint"


# --------------------------------------------------------------------------------------------
# the checkpoint-less hyper-connection padding shard of the MTP draft
# --------------------------------------------------------------------------------------------

def _fake_loader_modules():
    """A fake ``vllm.model_executor.model_loader.base_loader`` with just ``initialize_model``."""
    base_loader = types.ModuleType("vllm.model_executor.model_loader.base_loader")

    def initialize_model(*args, **kwargs):
        model_config = kwargs.get("model_config") or args[1]
        return model_config.build()

    base_loader.initialize_model = initialize_model
    modules = {}
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.model_loader"):
        modules[name] = types.ModuleType(name)
    modules["vllm.model_executor.model_loader"].base_loader = base_loader
    modules["vllm.model_executor"].model_loader = modules["vllm.model_executor.model_loader"]
    modules["vllm"].model_executor = modules["vllm.model_executor"]
    modules["vllm.model_executor.model_loader.base_loader"] = base_loader
    return modules


def _draft_class():
    """A fresh class with the vendor MTP name; a new object per test, so no patch leaks."""

    class AscendQwen4ExpMTP:
        def load_weights(self, weights):
            self.loaded = list(weights)
            return {"model.weight"}

    return AscendQwen4ExpMTP


def test_padding_shard_patch_wraps_once_and_delegates():
    calls = []
    cls = _draft_class()
    model = cls()
    assert qwen4_mtp_compat.patch_mtp_padded_shards(
        model, finalize=lambda m: calls.append(m)
    ) is True
    assert model.load_weights([1, 2]) == {"model.weight"}
    assert model.loaded == [1, 2]
    assert calls == [model]

    again = cls()
    assert qwen4_mtp_compat.patch_mtp_padded_shards(again, finalize=lambda m: calls.append(m))
    assert qwen4_mtp_compat.status()["padding_fix"] is True


def test_padding_shard_patch_ignores_other_models():
    class Qwen4ExpForCausalLM:
        def load_weights(self, weights):
            return set()

    assert qwen4_mtp_compat.patch_mtp_padded_shards(
        Qwen4ExpForCausalLM(), finalize=lambda m: None
    ) is False


def test_creation_hook_patches_the_draft_before_its_weights_load(monkeypatch):
    modules = _fake_loader_modules()
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        qwen4_mtp_compat,
        "_vendor_finalize_padded_shards",
        staticmethod(lambda: lambda model: setattr(model, "finalized", True)),
    )
    qwen4_mtp_compat.reset()
    assert qwen4_mtp_compat.install_model_creation_hook()["installed"] is True
    base_loader = modules["vllm.model_executor.model_loader.base_loader"]

    model = base_loader.initialize_model(
        model_config=types.SimpleNamespace(build=_draft_class())
    )
    assert model.load_weights(["w"]) == {"model.weight"}
    assert model.finalized is True


def test_creation_hook_is_idempotent(monkeypatch):
    modules = _fake_loader_modules()
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    qwen4_mtp_compat.reset()
    first = qwen4_mtp_compat.install_model_creation_hook()
    second = qwen4_mtp_compat.install_model_creation_hook()
    assert first["installed"] and second["reason"] == "already installed"
    qwen4_mtp_compat.reset()


# --------------------------------------------------------------------------------------------
# plan-driven selection (``spec.mtp`` is an optional capability)
# --------------------------------------------------------------------------------------------
#
# The capability is declared under ``optional_capabilities``, so nothing selects it implicitly:
# not the default policy, not ``--allow-candidates`` (which exists for *required* bring-up).
# These tests pin both halves of that contract plus the injection point the task depends on.

from tileinfer.bridge import autostart
from tileinfer.manifests.qwen4 import QWEN4
from tileinfer.resolve.decide import decide
from tileinfer.resolve.probe import Environment


def _host(**overrides: Any) -> Environment:
    facts = dict(
        vllm="0.34.0",
        vllm_ascend="0.34.0rc1",
        torch="2.9.0",
        python="3.12.14",
        device_type="A5",
        has_vendor=True,
    )
    facts.update(overrides)
    return Environment(**facts)


def _decide(**kwargs: Any):
    return decide(QWEN4, _host(), **kwargs)


class _EngineArgs:
    """The two fields the injection touches: the model path and the spec config."""

    def __init__(self, model: str = "/nonexistent/Qwen4-35B-A3B", spec: Any = None) -> None:
        self.model = model
        self.speculative_config = spec


@pytest.fixture
def _clean_bridge(monkeypatch):
    """No ambient opt-in / rollback, no active plan, and a writable plan directory."""
    for name in (autostart.PLAN_ENV, autostart.POLICY_ENV, autostart.OPT_IN_ENV,
                 qwen4_mtp_compat.DISABLE_ENV):
        monkeypatch.delenv(name, raising=False)
    autostart.reset()
    qwen4_mtp_compat.reset()
    yield
    autostart.reset()
    qwen4_mtp_compat.reset()


def test_opt_in_is_the_only_way_into_a_plan(_clean_bridge):
    off, report_off = _decide()
    assert off.selection("spec.mtp") is None
    assert report_off.servable is True
    assert "spec.mtp" not in [g.capability for g in report_off.gaps]

    on, report_on = _decide(opt_in=("spec.mtp",))
    selection = on.selection("spec.mtp")
    assert selection is not None
    assert selection.provider == "tileinfer.qwen4_mtp"
    assert selection.source == "tileinfer"
    assert report_on.servable is True
    # A selected optional capability is a decision, not a gap: the plan must stay servable.
    assert "spec.mtp" not in [g.capability for g in report_on.gaps]
    # The selection is part of the content-addressed identity.
    assert on.plan_id != off.plan_id
    assert on.instrumentation["opt_in"] == ["spec.mtp"]


def test_allow_candidates_cannot_switch_it_on(_clean_bridge):
    """The start script always builds with ``--allow-candidates``; that must not imply MTP."""
    bringup, _report = _decide(allow_candidates=True)
    assert bringup.selection("spec.mtp") is None
    # ... while the opt-in still works *with* the bring-up flag, which is how a start script
    # would build a plan that has both the hc_mix bring-up row and the MTP decision.
    both, _ = _decide(allow_candidates=True, opt_in=("spec.mtp",))
    assert both.selection("spec.mtp") is not None
    assert both.selection("mix.hc").provider == "tileinfer.qwen4_hc_mix"


def test_unknown_opt_in_fails_at_plan_build_time(_clean_bridge):
    with pytest.raises(ValueError, match="unknown opt-in capabilities.*spec.nope"):
        _decide(opt_in=("spec.nope",))


def test_selected_plan_injects_speculative_config(_clean_bridge):
    plan, _report = _decide(opt_in=("spec.mtp",))
    args = _EngineArgs()

    assert autostart.inject_speculative_config(args, plan) is True
    assert args.speculative_config["method"] == "mtp"
    assert args.speculative_config == {"method": "mtp", "num_speculative_tokens": 1}
    assert args.speculative_config["num_speculative_tokens"] == 1, (
        "n=1 is the measured arm; n=2 costs +1812 MB for 7.7% and is not the default"
    )

    # Idempotent: a second EngineArgs in the same process gets the same field, and re-running
    # the injection does not report a second write.
    second = _EngineArgs()
    assert autostart.inject_speculative_config(second, plan) is True
    assert autostart.inject_speculative_config(second, plan) is False


def test_plan_without_the_selection_has_zero_behaviour(_clean_bridge):
    plan, _report = _decide()
    args = _EngineArgs()

    assert autostart.speculative_config_for(plan) is None
    assert autostart.inject_speculative_config(args, plan) is False
    assert args.speculative_config is None


def test_disable_env_rolls_the_injection_back(_clean_bridge, monkeypatch):
    plan, _report = _decide(opt_in=("spec.mtp",))
    monkeypatch.setenv(qwen4_mtp_compat.DISABLE_ENV, "1")

    assert qwen4_mtp_compat.enabled() is False
    args = _EngineArgs()
    assert autostart.inject_speculative_config(args, plan) is False
    assert args.speculative_config is None
    # The rollback restores the vendor path, so nothing runs without the shim.
    assert qwen4_mtp_compat.install()["installed"] is False


def test_an_operator_speculative_config_is_never_overwritten(_clean_bridge):
    plan, _report = _decide(opt_in=("spec.mtp",))
    operator = {"method": "ngram", "num_speculative_tokens": 3}
    args = _EngineArgs(spec=dict(operator))

    assert autostart.inject_speculative_config(args, plan) is False
    assert args.speculative_config == operator, (
        "the plan must not silently replace an explicit engine argument"
    )


def test_activate_injects_before_the_startup_guard(_clean_bridge, monkeypatch, tmp_path):
    """The guard has to see the configuration the engine will run, not the pre-injection one."""
    plan, report = _decide(opt_in=("spec.mtp",))
    monkeypatch.setenv("TILEINFER_PLAN_DIR", str(tmp_path))
    monkeypatch.setattr(
        autostart, "plan_for_checkpoint", lambda *a, **k: (plan, report, QWEN4, _host())
    )
    monkeypatch.setattr("tileinfer.bridge.install.apply_plan", lambda *a, **k: True)
    seen: dict = {}

    def _guard(engine_args: Any) -> None:
        seen["spec"] = engine_args.speculative_config

    monkeypatch.setattr(autostart, "unsupported_startup_reason", _guard)
    args = _EngineArgs()

    assert autostart.activate(args.model, engine_args=args) is plan
    assert seen["spec"] == {"method": "mtp", "num_speculative_tokens": 1}


def test_the_engine_hook_injects_for_every_engine_args(_clean_bridge, monkeypatch, tmp_path):
    """``EngineArgs.create_model_config`` (the real hook) covers the cached-plan branch too."""
    plan, report = _decide(opt_in=("spec.mtp",))
    monkeypatch.setattr(
        autostart, "plan_for_checkpoint", lambda *a, **k: (plan, report, QWEN4, _host())
    )
    monkeypatch.setenv("TILEINFER_PLAN_DIR", str(tmp_path))
    monkeypatch.setattr("tileinfer.bridge.install.apply_plan", lambda *a, **k: True)
    monkeypatch.setattr(autostart, "unsupported_startup_reason", lambda *a, **k: None)

    vllm = types.ModuleType("vllm")
    engine = types.ModuleType("vllm.engine")
    arg_utils = types.ModuleType("vllm.engine.arg_utils")

    class _RealShapeEngineArgs:
        def __init__(self) -> None:
            self.model = "/nonexistent/Qwen4-35B-A3B"
            self.speculative_config = None
            self.tensor_parallel_size = 1
            self.data_parallel_size = 1
            self.pipeline_parallel_size = 1
            self.enable_expert_parallel = False

        def create_model_config(self) -> Any:
            return types.SimpleNamespace(model_config="built")

        def create_engine_config(self) -> Any:  # not exercised
            raise AssertionError("not called")

    arg_utils.EngineArgs = _RealShapeEngineArgs
    engine.arg_utils = arg_utils
    vllm.engine = engine
    for name, module in (
        ("vllm", vllm),
        ("vllm.engine", engine),
        ("vllm.engine.arg_utils", arg_utils),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    assert autostart.arm()["armed"] is True
    first = _RealShapeEngineArgs()
    assert first.create_model_config().model_config == "built"
    assert first.speculative_config == {"method": "mtp", "num_speculative_tokens": 1}

    # ``_ACTIVE`` is set now, so this goes through the cached-plan branch of the wrapper.
    second = _RealShapeEngineArgs()
    second.create_model_config()
    assert second.speculative_config == {"method": "mtp", "num_speculative_tokens": 1}


def test_step_prep_default_and_spec_mtp_coexist(_clean_bridge):
    """Two decisions on the same model, independent switches: neither disables the other."""
    from tileinfer.bridge import qwen4_step_prep

    plan, _report = _decide(opt_in=("spec.mtp",))
    step_prep = plan.selection("step.prep.qsa")
    mtp = plan.selection("spec.mtp")
    assert step_prep is not None and step_prep.provider == "tileinfer.qwen4_step_prep"
    assert mtp is not None and mtp.provider == "tileinfer.qwen4_mtp"
    assert step_prep.provider != mtp.provider, "two capabilities, two declarations"

    # step.prep.qsa stays on-when-unset while the MTP decision is present, and the MTP shim
    # install does not consume or flip that switch.
    assert qwen4_step_prep.configure_from_env()["enabled"] is True
    assert qwen4_mtp_compat.install()["installed"] is True
    assert qwen4_step_prep.configure_from_env()["enabled"] is True
    assert qwen4_mtp_compat.status()["injections"] == 0, "no draft was built by these tests"


def test_impl_table_binds_the_compat_shim_for_a_selected_plan(fake_vllm):
    """Install is where a plan selection becomes work: the shim must be bound, or the start dies."""
    from tileinfer.bridge import impl_table
    from tileinfer.contracts.plan import Selection

    plan = types.SimpleNamespace(
        selections=[
            Selection(
                capability="spec.mtp",
                provider="tileinfer.qwen4_mtp",
                impl="tileinfer.bridge.qwen4_mtp_compat",
                reason="test",
                source="tileinfer",
            )
        ],
        access_points=["impl_table"],
        servable=True,
    )
    report = impl_table.install(plan)
    assert report.ok, report.failed
    assert "spec.mtp:mtp_compat" in report.installed
    assert qwen4_mtp_compat.status()["installed"] is True
    assert report.extra["spec_mtp"]["installed"] is True


def test_impl_table_reports_the_rollback_as_disabled_not_failed(fake_vllm, monkeypatch):
    from tileinfer.bridge import impl_table
    from tileinfer.contracts.plan import Selection

    monkeypatch.setenv(qwen4_mtp_compat.DISABLE_ENV, "1")
    plan = types.SimpleNamespace(
        selections=[
            Selection(
                capability="spec.mtp",
                provider="tileinfer.qwen4_mtp",
                impl="tileinfer.bridge.qwen4_mtp_compat",
                reason="test",
                source="tileinfer",
            )
        ],
        access_points=["impl_table"],
        servable=True,
    )
    report = impl_table.install(plan)
    assert report.ok, report.failed
    assert report.failed == {}
    assert any("spec.mtp" in item for item in report.disabled)
    assert qwen4_mtp_compat.status()["installed"] is False


def test_the_provider_declaration_is_an_optional_u_class_candidate():
    """Declaration-level half of the contract: candidate, u_class, plan-only seam."""
    from tileinfer.contracts.capabilities import Capability
    from tileinfer.providers.candidates import CANDIDATES, QWEN4_MTP
    from tileinfer.providers.registry import records

    assert QWEN4_MTP in CANDIDATES
    assert QWEN4_MTP.capability is Capability.SPEC_MTP
    assert QWEN4_MTP.name == "tileinfer.qwen4_mtp"
    # Not a default, and never promotable to one in this round: TTFT cost + U-class output.
    assert QWEN4_MTP.status == "candidate"
    assert QWEN4_MTP.u_class is True
    assert QWEN4_MTP.evidence_level.startswith("device-")
    assert QWEN4_MTP.evidence and "6.72" in QWEN4_MTP.evidence
    assert QWEN4_MTP.delete_when
    assert QWEN4_MTP.parallel == ("single", "tp")
    assert QWEN4_MTP.as_dict()["u_class"] is True
    assert QWEN4_MTP not in [
        record.spec
        for record in records()
        if record.origin == "global" and record.selectable
    ]
    assert Capability.SPEC_MTP.value == "spec.mtp"


def test_a_pinned_plan_that_disagrees_with_the_decision_fails_closed(
    _clean_bridge, monkeypatch, tmp_path
):
    """The plan a check tool approved must be the plan this process runs - both directions."""
    on, report = _decide(opt_in=("spec.mtp",))
    off, _ = _decide()
    monkeypatch.setenv("TILEINFER_PLAN_DIR", str(tmp_path))
    monkeypatch.setattr("tileinfer.bridge.install.apply_plan", lambda *a, **k: True)

    def _activate_against(pinned, decided, decided_report):
        autostart.reset()
        path = tmp_path / f"pinned-{pinned.plan_id}.json"
        pinned.write(str(path))
        monkeypatch.setenv(autostart.PLAN_ENV, str(path))
        monkeypatch.setattr(
            autostart,
            "plan_for_checkpoint",
            lambda *a, **k: (decided, decided_report, QWEN4, _host()),
        )
        with pytest.raises(RuntimeError, match="disagrees"):
            autostart.activate("/nonexistent/Qwen4-35B-A3B")

    # File: off, decision: on (``TILEINFER_OPT_IN`` exported but the plan was not rebuilt).
    _activate_against(off, on, report)
    # File: on, decision: off (a plan built with ``--opt-in`` but started without the variable).
    _activate_against(on, off, report)

    # Agreement is not an error: the same pair on both sides proceeds.  The plan that runs is
    # the *file's* plan (the pinned plan is authoritative; the recomputation only validates it),
    # so the assertion is on the decision, not on the Python object the mock returned.
    autostart.reset()
    path = tmp_path / "pinned-agree.json"
    on.write(str(path))
    monkeypatch.setenv(autostart.PLAN_ENV, str(path))
    monkeypatch.setattr(
        autostart, "plan_for_checkpoint", lambda *a, **k: (on, report, QWEN4, _host())
    )
    applied = autostart.activate("/nonexistent/Qwen4-35B-A3B")
    assert applied.plan_id == on.plan_id
    assert applied.identity() == on.identity()
    assert applied.selection("spec.mtp") is not None
