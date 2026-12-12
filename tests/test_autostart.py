"""Startup contract: decide from the real checkpoint, register early, verify late.

These tests use the engine-free fixtures (a temporary ``config.json`` and a report from the
real ``decide``); nothing here needs a device or a live vLLM.
"""

from __future__ import annotations

import json
import os
import platform
import types
from dataclasses import replace
from typing import Any

import pytest

from tileinfer.bridge import autostart
from tileinfer.bridge import install as install_module
from tileinfer.manifests import MANIFESTS, QWEN3_6
from tileinfer.manifests.lfm3_1_7 import LFM3_1_7
from tileinfer.manifests.muse_glimmer import MUSE_GLIMMER
from tileinfer.manifests.qwen4 import QWEN4
from tileinfer.resolve.probe import Environment


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for name in (
        autostart.PLAN_ENV,
        autostart.MANIFEST_ENV,
        autostart.POLICY_ENV,
        autostart.OPT_IN_ENV,
        "TILEINFER_ALLOW_UNSERVABLE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TILEINFER_PLAN_DIR", str(tmp_path))
    # The fake vendor environment declares vLLM/vllm-ascend 0.23.0 while the host may have a
    # different build installed.  The version gate has its own coverage (bridge runtime gate);
    # here it would turn every assertion about *which plan runs* into an unrelated skip.  The
    # pinned plan is now compared field by field, versions included, so the fixture has to make
    # the two sides describe the same machine.
    monkeypatch.setattr(
        install_module,
        "_versions",
        lambda: {
            "vllm": "0.23.0",
            "vllm_ascend": "0.23.0",
            "python": platform.python_version(),
            "torch": "2.8.0",
        },
    )
    monkeypatch.setitem(install_module._STATUS, "versions", None)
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


def test_mtp_same_checkpoint_is_allowed_but_external_drafts_are_not():
    """MTP drafts with ``mtp.*`` tensors of the served checkpoint, not a second model.

    The guard exists because "this layer decides for one checkpoint per process"; a spec method
    whose draft head lives inside that same checkpoint does not violate it.  Anything naming its
    own weights still has to be refused -- including a dict mislabelled ``method="mtp"``.
    """
    import types as _types

    from tileinfer.bridge.autostart import _spec_is_same_checkpoint

    ok = (
        {"method": "mtp"},
        {"method": "mtp", "num_speculative_tokens": 2},
        _types.SimpleNamespace(method="mtp", model=None, draft_model_path=None),
    )
    for spec in ok:
        assert _spec_is_same_checkpoint(spec) is True, spec

    bad = (
        {"method": "ngram"},
        {"method": "eagle3", "model": "/models/draft"},
        {"method": "mtp", "model": "/models/draft"},          # mislabelled external draft
        {"method": "mtp", "draft_model_path": "/models/draft"},
        _types.SimpleNamespace(method="mtp", model="/models/draft"),
        _types.SimpleNamespace(
            method="mtp",
            model=None,
            draft_model_path=None,
            draft_model_config=_types.SimpleNamespace(model="/models/draft"),
        ),
        None,
    )
    for spec in bad:
        assert _spec_is_same_checkpoint(spec) is False, spec

    rejected = types.SimpleNamespace(distributed_executor_backend=None, speculative_config={"method": "ngram"})
    assert "second decision" in autostart.unsupported_startup_reason(rejected)
    allowed = types.SimpleNamespace(distributed_executor_backend=None, speculative_config={"method": "mtp"})
    assert autostart.unsupported_startup_reason(allowed) == ""


# --------------------------------------------------------------------------------------- #
# A pinned plan file is authoritative; the recomputation is only the drift check.
#
# Why this section exists: in the Qwen4 bring-up the shell built a plan with
# ``--allow-candidates`` (``mix.hc -> tileinfer.qwen4_hc_mix``) and ``activate`` recomputed
# without the flag, so the API process applied the file and then exported a *second* plan
# (``mix.hc -> vllm_ascend.text_gated_residual``) that every worker loaded.  One process group,
# two plan ids, and the audited capability installed in no process that ran the model.
# --------------------------------------------------------------------------------------- #


def _pinned_bringup_plan(tmp_path, model: str, *, tp: int = 2, opt_in: tuple = ()):
    """Write the plan file ``plan build --allow-candidates`` writes for the Qwen4 start."""
    plan, _report, _manifest, _env = autostart.plan_for_checkpoint(
        model, tp=tp, allow_candidates=True, opt_in=tuple(opt_in)
    )
    # These two markers are what the CLI records on top of the decision; the seam that allows
    # an unservable bring-up plan reads ``bringup``.
    plan.instrumentation["bringup"] = True
    plan.instrumentation["allow_candidates"] = True
    path = tmp_path / "serve.plan.json"
    plan.write(str(path))
    return plan, path


def test_pinned_bringup_plan_is_the_plan_that_runs(tmp_path, vendor_env, monkeypatch):
    """Same file, same plan id, same path: no second decision is written or exported.

    Regression for the split that started this: the recomputation must not replace the audited
    file, and ``--allow-candidates`` (which has no environment spelling) is replayed from the
    file so the two sides describe the same decision.
    """
    calls = _spy_apply(monkeypatch)
    model = _checkpoint(tmp_path, QWEN4.arch)
    built, path = _pinned_bringup_plan(tmp_path, model)
    monkeypatch.setenv(autostart.PLAN_ENV, str(path))

    applied = autostart.activate(model, tp=2)

    assert applied.plan_id == built.plan_id
    assert applied.selection("mix.hc").provider == "tileinfer.qwen4_hc_mix"
    assert applied.instrumentation.get("bringup") is True
    assert os.environ[autostart.PLAN_ENV] == str(path), "children must load the audited file"
    assert not list(tmp_path.glob("tileinfer-plan-*.json")), "no second plan id may be written"
    assert autostart.active_plan() is applied
    assert calls == ["adapters"]


def test_pinned_plan_with_a_different_provider_fails_closed(tmp_path, vendor_env, monkeypatch):
    """Any selection difference is a startup refusal, and the message names the difference."""
    _spy_apply(monkeypatch)
    model = _checkpoint(tmp_path, QWEN4.arch)
    built, path = _pinned_bringup_plan(tmp_path, model)
    payload = json.loads(path.read_text(encoding="utf-8"))
    for row in payload["selections"]:
        if row["capability"] == "mix.hc":
            row.update(
                provider="vllm_ascend.text_gated_residual",
                impl="torch.ops.cann_ops_transformer.text_gated_residual",
                source="vendor",
            )
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv(autostart.PLAN_ENV, str(path))

    with pytest.raises(RuntimeError) as excinfo:
        autostart.activate(model, tp=2)

    message = str(excinfo.value)
    assert "disagrees" in message
    assert "mix.hc: pinned provider=vllm_ascend.text_gated_residual" in message
    assert "recomputed provider=tileinfer.qwen4_hc_mix" in message
    assert "policy=tileinfer_first" in message, "both policies must be reported"
    assert '"parallel_axes": ["tp"]' in message or "'parallel_axes': ['tp']" in message, (
        "the recomputed environment must be reported"
    )
    assert autostart.active_plan() is None
    assert os.environ[autostart.PLAN_ENV] == str(path), "a rejected plan is not overwritten"
    assert built.plan_id in message


def test_pinned_plan_with_a_stale_optional_capability_fails_closed(
    tmp_path, vendor_env, monkeypatch
):
    """``spec.mtp`` (optional) is compared like everything else: the env must reproduce it."""
    _spy_apply(monkeypatch)
    model = _checkpoint(tmp_path, QWEN4.arch)
    built, path = _pinned_bringup_plan(tmp_path, model, opt_in=("spec.mtp",))
    monkeypatch.setenv(autostart.PLAN_ENV, str(path))

    # TILEINFER_OPT_IN is not exported: the file claims a decision this start does not make.
    with pytest.raises(RuntimeError) as excinfo:
        autostart.activate(model, tp=2)
    assert "spec.mtp" in str(excinfo.value)

    # Exporting the same opt-in makes the file the accepted, authoritative plan again.
    autostart.reset()
    monkeypatch.setenv(autostart.OPT_IN_ENV, "spec.mtp")
    applied = autostart.activate(model, tp=2)
    assert applied.plan_id == built.plan_id
    assert applied.selection("spec.mtp") is not None


def test_pinned_plan_for_other_parallel_axes_fails_closed(tmp_path, vendor_env, monkeypatch):
    """A plan built for TP is not run single-carded: the axes are part of the comparison."""
    _spy_apply(monkeypatch)
    model = _checkpoint(tmp_path, QWEN4.arch)
    _built, path = _pinned_bringup_plan(tmp_path, model, tp=2)
    monkeypatch.setenv(autostart.PLAN_ENV, str(path))

    with pytest.raises(RuntimeError) as excinfo:
        autostart.activate(model, tp=1)

    message = str(excinfo.value)
    assert "parallel: pinned=['tp'] recomputed=['single']" in message
    assert autostart.active_plan() is None


def test_without_a_pinned_plan_the_decision_is_still_written_and_exported(
    tmp_path, vendor_env, monkeypatch
):
    """Default-off path: no file pinned -> decide, write, export exactly as before."""
    _spy_apply(monkeypatch)
    model = _checkpoint(tmp_path, QWEN4.arch)
    assert autostart.PLAN_ENV not in os.environ

    plan = autostart.activate(model, tp=2)

    assert plan is not None
    exported = os.environ[autostart.PLAN_ENV]
    from tileinfer.contracts.plan import Plan

    loaded = Plan.load(exported)
    assert loaded.plan_id == plan.plan_id
    assert loaded.identity() == plan.identity()
    assert os.path.basename(exported).startswith(f"tileinfer-plan-{os.getpid()}-")
