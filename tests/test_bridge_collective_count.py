"""The collective counter must be provably absent when its switch is unset.

Two failure modes are excluded here:

* importing the bridge wraps ``torch.distributed`` anyway (a default run would then pay, and
  its byte-for-byte neutrality could not be argued);
* the switch only works in an arm where the bridge installs, i.e. never in the ``TILEINFER_V3=0``
  arm whose collectives are the ones under investigation.

The counter counts graph-capture calls, not replay calls: at c=1 decode the whole step is one
ACL-graph replay, so a session's calls are the per-step count.  That is asserted here with a
synthetic capture context, because the real one needs an NPU.
"""

from __future__ import annotations

import json
import os

import pytest
import torch
import torch.distributed as dist

from tileinfer.bridge import coll_count, install


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    coll_count.reset_for_tests()
    for name in (
        coll_count.ENV,
        coll_count.DISABLE_ENV,
        coll_count.PATH_ENV,
        "TILEINFER_METRICS_PATH",
        "TILEINFER_STEP_TIMELINE",
    ):
        monkeypatch.delenv(name, raising=False)
    yield
    coll_count.reset_for_tests()
    if dist.is_initialized():
        dist.destroy_process_group()


def _pg(tmp_path):
    if not dist.is_initialized():
        dist.init_process_group(
            backend="gloo",
            init_method="file://%s" % (tmp_path / "store"),
            rank=0,
            world_size=1,
        )


def test_unset_env_installs_nothing_and_leaves_torch_distributed_alone(monkeypatch) -> None:
    """A normal ``TILEINFER_V3=0`` run must be byte-identical: no wrapper, no import side effect."""
    original = dist.all_reduce
    monkeypatch.setenv("TILEINFER_V3", "0")
    assert coll_count.requested() is False

    assert install.install() is False  # the V3 gate still wins
    assert dist.all_reduce is original
    assert not getattr(dist.all_reduce, "__tileinfer_coll_count__", False)
    assert coll_count.state()["installed"] is False
    assert "collectives" not in install._STATUS


def test_switch_counts_in_a_v3_zero_arm(monkeypatch, tmp_path) -> None:
    """The counter must reach the arm where the bridge never installs, or it cannot answer."""
    original = dist.all_reduce
    monkeypatch.setenv("TILEINFER_V3", "0")
    monkeypatch.setenv(coll_count.ENV, "1")
    monkeypatch.setenv(coll_count.PATH_ENV, str(tmp_path / "coll"))

    assert install.install() is False  # measurement only: the bridge stays off
    assert dist.all_reduce is not original
    assert getattr(dist.all_reduce, "__tileinfer_coll_count__", False)

    _pg(tmp_path)
    payload = torch.ones(4, dtype=torch.float32)
    dist.all_reduce(payload, op=dist.ReduceOp.SUM)

    snap = coll_count.snapshot()
    assert snap["calls"] == 1
    assert snap["bytes"] == 16
    assert snap["eager_calls"] == 1
    s = coll_count.state()
    assert s["installed"] is True
    assert "torch.distributed.all_reduce" in s["wrappers"]

    coll_count.flush()
    sidecar = json.loads((tmp_path / ("coll.%d.json" % os.getpid())).read_text())
    assert sidecar["calls"] == 1
    assert sidecar["bytes"] == 16
    assert sidecar["histogram"][0]["key"] == "all_reduce|4|float32|g1"


def test_capture_session_calls_are_the_per_step_count(monkeypatch, tmp_path) -> None:
    """One replay of a captured full graph issues the session's calls, with zero Python calls."""
    monkeypatch.setenv(coll_count.ENV, "1")
    monkeypatch.setenv(coll_count.PATH_ENV, str(tmp_path / "coll"))
    monkeypatch.setattr(coll_count, "_flow_mode", lambda: "FULL")
    _pg(tmp_path)
    assert coll_count.install()["installed"] is True

    import contextlib

    cm = contextlib.nullcontext()
    with coll_count._GraphSession(cm):
        dist.all_reduce(torch.ones(8, dtype=torch.bfloat16))
        dist.all_reduce(torch.ones(8, dtype=torch.bfloat16))
    # Outside capture: an eager call (prefill path, or a non-graph arm).
    dist.all_reduce(torch.ones(2, dtype=torch.float32))

    snap = coll_count.snapshot()
    assert [s["calls"] for s in snap["capture_sessions"]] == [2]
    assert snap["capture_sessions"][0]["mode"] == "FULL"
    assert snap["calls"] == 3
    assert snap["eager_calls"] == 1
    assert snap["bytes"] == 8 * 2 * 2 + 2 * 4

    block = coll_count.data()
    assert block["capture_calls_per_graph"] == 2
    assert block["capture_unanimous"] is True
    assert block["histogram"][0]["calls"] == 2  # the captured shape is the hot one


def test_disabled_switch_wins_over_enable(monkeypatch) -> None:
    monkeypatch.setenv(coll_count.ENV, "1")
    monkeypatch.setenv(coll_count.DISABLE_ENV, "1")
    assert coll_count.requested() is False
    assert coll_count.install()["installed"] is False
