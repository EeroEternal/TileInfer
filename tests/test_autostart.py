"""Startup contract: decide from the real checkpoint, register early, verify late.

These tests use the engine-free fixtures (a temporary ``config.json`` and a report from the
real ``decide``); nothing here needs a device or a live vLLM.
"""

from __future__ import annotations

import json
import platform
import types
from dataclasses import replace
from typing import Any

import pytest

from tileinfer.bridge import install as install_module
from tileinfer.bridge import autostart
from tileinfer.manifests import MANIFESTS, QWEN3_6
from tileinfer.manifests.lfm3_1_7 import LFM3_1_7
from tileinfer.manifests.muse_glimmer import MUSE_GLIMMER
from tileinfer.resolve.probe import Environment


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for name in (
        autostart.PLAN_ENV,
        autostart.MANIFEST_ENV,
        autostart.POLICY_ENV,
        "TILEINFER_ALLOW_UNSERVABLE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TILEINFER_PLAN_DIR", str(tmp_path))
    autostart.reset()
    install_module._INSTALLED = False
    yield
    autostart.reset()
    install_module._INSTALLED = False


def _checkpoint(tmp_path, arch: str, **config: Any):
    model = tmp_path / "checkpoint"
    model.mkdir(exist_ok=True)
    payload = {"architectures": [arch], **config}
    (model / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return str(model)


def _env(**overrides: Any) -> Environment:
    base = dict(
        vllm="0.23.0",
        vllm_ascend="0.23.0",
        torch="2.8.0",
        python=platform.python_version(),
        device_type="A5",
        has_vendor=True,
    )
    base.update(overrides)
    return Environment(**base)


@pytest.fixture
def vendor_env(monkeypatch):
    """Pretend this box has the vendor stack, so the decision can be servable on CPU."""
    monkeypatch.setattr(autostart, "probe", lambda **kwargs: _env(**kwargs))
    return _env


def _spy_apply(monkeypatch) -> list:
    calls: list = []

    class _Adapters:
        requested = True

        def install(self):
            calls.append("adapters")

            class _Result:
                ok = True
                detail = ""

                def as_dict(self):
                    return {"ok": True, "detail": ""}

            return _Result()

    monkeypatch.setattr(
        "tileinfer.bridge.model_adapters.ModelAdapters.from_plan",
        classmethod(lambda cls, plan: _Adapters()),
    )
    monkeypatch.setattr(
        "tileinfer.bridge.seams.install_all",
        lambda plan: {"ok": True, "seams": [{"name": "config_gate", "ok": True}]},
    )
    return calls


def test_undeclared_checkpoint_is_a_noop(tmp_path, vendor_env):
    model = _checkpoint(tmp_path, "SomeUpstreamModel")
    assert autostart.activate(model) is None
    assert autostart.active_plan() is None
    assert autostart.PLAN_ENV not in __import__("os").environ


def test_required_gap_fails_closed_and_writes_nothing(tmp_path, vendor_env, monkeypatch):
    calls = _spy_apply(monkeypatch)
    model = _checkpoint(tmp_path, LFM3_1_7.arch)

    # The declaration is validated single-card; TP=2 is a required gap, not a warning.
    with pytest.raises(RuntimeError, match="cannot be served"):
        autostart.activate(model, tp=2)

    assert calls == []
    assert autostart.PLAN_ENV not in __import__("os").environ
    assert not list(tmp_path.glob("tileinfer-plan-*.json"))


def test_servable_plan_is_written_installed_and_exported(
    tmp_path, vendor_env, monkeypatch
):
    calls = _spy_apply(monkeypatch)
    model = _checkpoint(tmp_path, MUSE_GLIMMER.arch)

    plan = autostart.activate(model)

    assert plan is not None and plan.model.arch == MUSE_GLIMMER.arch
    path = __import__("os").environ[autostart.PLAN_ENV]
    from tileinfer.contracts.plan import Plan

    assert Plan.load(path).plan_id == plan.plan_id, "children must load the full plan"
    assert calls == ["adapters"], "the plan must be applied exactly once"
    assert autostart.active_plan() is plan


def test_vendor_only_plan_installs_nothing(tmp_path, vendor_env, monkeypatch):
    calls = _spy_apply(monkeypatch)
    model = _checkpoint(tmp_path, QWEN3_6.arch)

    plan = autostart.activate(model)

    assert plan is not None
    assert not autostart.requires_layer(plan)
    assert calls == []
    assert autostart.PLAN_ENV not in __import__("os").environ


def test_unsupported_startup_modes_are_rejected_when_adaptation_is_needed(
    tmp_path, vendor_env, monkeypatch
):
    _spy_apply(monkeypatch)
    model = _checkpoint(tmp_path, MUSE_GLIMMER.arch)
    for args in (
        types.SimpleNamespace(distributed_executor_backend="ray", speculative_config=None),
        types.SimpleNamespace(distributed_executor_backend=None, speculative_config={"method": "ngram"}),
    ):
        with pytest.raises(RuntimeError, match="startup mode is not supported"):
            autostart.activate(model, engine_args=args)
        assert autostart.active_plan() is None or not list(
            tmp_path.glob("tileinfer-plan-*.json")
        )
        autostart.reset()


def test_unsupported_startup_modes_do_not_reject_the_vendor_path(tmp_path, vendor_env, monkeypatch):
    calls = _spy_apply(monkeypatch)
    model = _checkpoint(tmp_path, QWEN3_6.arch)
    args = types.SimpleNamespace(distributed_executor_backend="ray", speculative_config=None)
    plan = autostart.activate(model, engine_args=args)
    assert plan is not None and not autostart.requires_layer(plan)
    assert calls == []


def test_verify_final_config_rejects_a_different_arch(tmp_path, vendor_env, monkeypatch):
    _spy_apply(monkeypatch)
    autostart.activate(_checkpoint(tmp_path, MUSE_GLIMMER.arch))
    live = types.SimpleNamespace(
        model_config=types.SimpleNamespace(architectures=["OtherModel"], max_model_len=1024),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=1),
    )
    with pytest.raises(RuntimeError, match="plan/model mismatch"):
        autostart.verify_final_config(live)


def test_verify_final_config_rejects_new_parallelism(tmp_path, vendor_env, monkeypatch):
    _spy_apply(monkeypatch)
    autostart.activate(_checkpoint(tmp_path, MUSE_GLIMMER.arch))
    live = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            architectures=[MUSE_GLIMMER.arch], max_model_len=1024
        ),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=4),
    )
    with pytest.raises(RuntimeError, match="plan/parallel mismatch"):
        autostart.verify_final_config(live)


def test_verify_final_config_rejects_an_unverified_context(tmp_path, vendor_env, monkeypatch):
    _spy_apply(monkeypatch)
    manifest = replace(
        MUSE_GLIMMER,
        support={**dict(MUSE_GLIMMER.support or {}), "max_context_verified": 4096},
    )
    monkeypatch.setitem(MANIFESTS, manifest.arch, manifest)
    autostart.activate(_checkpoint(tmp_path, manifest.arch))
    live = types.SimpleNamespace(
        model_config=types.SimpleNamespace(architectures=[manifest.arch], max_model_len=8192),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=1),
    )
    with pytest.raises(RuntimeError, match="verified up to 4096"):
        autostart.verify_final_config(live)


def test_arm_wraps_engine_args_once(tmp_path, monkeypatch):
    created: dict = {}

    class FakeEngineArgs:
        def __init__(self, model: str):
            self.model = model
            self.tensor_parallel_size = 1
            self.pipeline_parallel_size = 1
            self.data_parallel_size = 1
            self.enable_expert_parallel = False

        def create_model_config(self):
            created["model_config"] = self.model
            return "model-config"

        def create_engine_config(self):
            return "engine-config"

    fake_module = types.ModuleType("vllm.engine.arg_utils")
    fake_module.EngineArgs = FakeEngineArgs
    monkeypatch.setitem(__import__("sys").modules, "vllm.engine.arg_utils", fake_module)

    assert autostart.arm()["armed"] is True
    assert autostart.arm()["detail"] in {"already armed", "already wrapped"}
    args = FakeEngineArgs(_checkpoint(tmp_path, "UnknownModel"))
    assert args.create_model_config() == "model-config"
    assert args.create_engine_config() == "engine-config"
    assert created["model_config"].endswith("checkpoint")


def test_explicit_tp_plan_installs_in_a_process_without_engine_args(
    tmp_path, vendor_env, monkeypatch
):
    """EngineCore/worker processes have no EngineArgs; the plan's axes are the only fact.

    Regression: the runtime gate used to probe ``single`` in those processes and reject a
    correct TP=2 plan, leaving the model config unregistered in every worker.
    """
    _spy_apply(monkeypatch)
    model = _checkpoint(tmp_path, MUSE_GLIMMER.arch)
    plan, report, manifest, env = autostart.plan_for_checkpoint(model, tp=2)
    assert plan is not None and plan.parallel == ("tp",)
    path = tmp_path / "tp2-plan.json"
    plan.write(path)

    monkeypatch.setenv(autostart.PLAN_ENV, str(path))
    monkeypatch.setenv("TILEINFER_BRIDGE_IGNORE_VERSIONS", "1")
    install_module._INSTALLED = False

    assert install_module.install() is True
    assert install_module.status()["plan_id"] == plan.plan_id


def test_install_without_a_plan_arms_autostart(monkeypatch):
    armed: list = []
    monkeypatch.setattr(autostart, "arm", lambda: armed.append("arm") or {"armed": True})
    monkeypatch.setattr(
        "tileinfer.bridge.install.ModelAdapters",  # not imported here; ensure no adapter use
        None,
        raising=False,
    )
    assert install_module.install() is False
    assert armed == ["arm"]
    assert install_module.status()["skipped"] == "unset"
