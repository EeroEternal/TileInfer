"""CPU tests for the host-attribution probe (``TILEINFER_HOST_ATTR``).

The contract under test, without a device, a card or a server:

* **off is off**: with no switch, ``install()`` installs nothing - no wrapper object on any
  class, no counter advanced, and no ``host_attr`` block in the metrics dump;
* **one step in N**: the switch plus ``TILEINFER_HOST_ATTR_EVERY=N`` profiles exactly the
  N-th, 2N-th, ... step of a driven counter, and the window covers the sampler half
  (``sample_tokens``) when the runner has one - otherwise the sampler's host time would sit
  silently outside the sample;
* **aggregation**: rows are keyed by ``(filename, funcname)``, one logical function spread over
  two call sites is one row, and the slowest function is first with ``file:line``;
* **builtin rows**: a C function has no frame, so the row carries its slowest 3 ``callers``
  (``file:line in func``) and Python rows do not; ``alloc_sites`` records the first 4 distinct
  ``torch.zeros``/``arange`` call sites of the sampled step (8 rows max), each with the size of
  its first call, and the wrappers are removed again even on an exception;
* **honesty**: the manifest carries the caveat (cProfile ~1 us/call, ranking only, not
  absolute latency, builtin time includes the device memset wait) next to the numbers, on
  every line;
* **failure containment**: a profile that cannot be created, or a step that raises, must not
  change what the step returns or leave the profiler enabled.

Everything here is deterministic: the only timing input is a Python-level loop inside
functions of this file (``time.sleep`` would not do - ``cProfile`` charges a C call to the C
frame, so a sleeping function shows ~0 own time), and the assertions compare *ordering* and
*counts*, never absolute microseconds.
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import sys
import types
from typing import Any, Dict, List

import pytest

from tileinfer.bridge import host_attr as HA
from tileinfer.bridge import metrics, selfreport
from tileinfer.observ import host_attr as O

HERE = pathlib.Path(__file__).resolve().parent


def _slow() -> int:
    """A known, large host cost.  Its frame must win the ranking.

    The loop is deliberate: own time is time spent *in this frame*, so a helper call or
    ``time.sleep`` would move the cost to another frame and the test would assert nothing.
    """
    total = 0
    for i in range(120_000):
        total += i
    return total


def _fast() -> int:
    """A known, small host cost (10x cheaper than :func:`_slow`)."""
    total = 0
    for i in range(12_000):
        total += i
    return total


def _spend(iterations: int) -> int:
    """One function called from two call sites: it must aggregate into a single row."""
    total = 0
    for i in range(int(iterations)):
        total += i
    return total


def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Closed state, no switches, and only this file's frames count as workload."""
    HA.reset_for_tests()
    for name in (HA.ENABLE_ENV, HA.DISABLE_ENV, HA.EVERY_ENV, HA.MANIFEST_ENV, O.SIZES_ENV):
        monkeypatch.delenv(name, raising=False)
    O.RECORDER.frame_filter = O.FrameFilter([str(HERE)])
    O.RECORDER.frame_filter.ignore_file(HA.__file__)


def _arm(monkeypatch: pytest.MonkeyPatch, *, every: int = 1, manifest: bool = True) -> Dict[str, Any]:
    monkeypatch.setenv(HA.ENABLE_ENV, "1")
    monkeypatch.setenv(HA.EVERY_ENV, str(every))
    if not manifest:
        monkeypatch.setenv(HA.MANIFEST_ENV, "0")
    return HA.install()


class _Runner:
    """A stand-in for ``NPUModelRunner``: same split step, no tensors anywhere."""

    def __init__(self, *, execute=None, sample=None, raise_in_sample: bool = False) -> None:
        self._execute = execute
        self._sample = sample
        self._raise_in_sample = raise_in_sample
        self.calls: List[str] = []

    def execute_model(self, scheduler_output: Any = None) -> str:
        self.calls.append("execute_model")
        if self._execute is not None:
            self._execute()
        return "exec"

    def sample_tokens(self, grammar_output: Any = None) -> str:
        self.calls.append("sample_tokens")
        if self._sample is not None:
            self._sample()
        if self._raise_in_sample:
            raise ValueError("sampler exploded")
        return "tok"


class _UnsplittedRunner:
    """Older runner: ``execute_model`` contains sampling, so the window closes there."""

    def __init__(self) -> None:
        self.calls = 0

    def execute_model(self, scheduler_output: Any = None) -> int:
        self.calls += 1
        _fast()
        return self.calls


class _SchedulerOutput:
    """The only attribute the probe reads: ``num_scheduled_tokens``."""

    def __init__(self, counts: Dict[str, int]) -> None:
        self.num_scheduled_tokens = counts


def _drive(runner: Any, steps: int, *, split: bool = True, scheduled: int = 1) -> None:
    schedule = _SchedulerOutput({"req": scheduled})
    for _ in range(steps):
        runner.execute_model(schedule)
        if split:
            runner.sample_tokens(None)


class _FakeProfile:
    """A finished profile with a hand-built ``pstats`` map: no timing, no device, no torch."""

    def __init__(self, stats: Dict[Any, Any]) -> None:
        self.stats = stats
        self.enabled = False

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def create_stats(self) -> None:
        return None


#: The exact ``pstats`` name a C allocator gets; the row is keyed on it, not on a Python frame.
_FAKE_BUILTIN = "<built-in method torch.zeros>"


def _zeros_at_helper(torch: Any, n: int = 4) -> Any:
    """One allocation call site (the ``torch.zeros`` line is what ``alloc_sites`` must name)."""
    return torch.zeros(n, dtype=torch.int64)


def _five_zeros_sites(torch: Any) -> None:
    """Five distinct ``torch.zeros`` call sites: only the first four are recorded."""
    torch.zeros(1)
    torch.zeros(2)
    torch.zeros(3)
    torch.zeros(4)
    torch.zeros(5)


def _four_arange_sites(torch: Any) -> None:
    """Four distinct ``torch.arange`` call sites: with the zeros above, exactly eight rows."""
    torch.arange(1)
    torch.arange(2)
    torch.arange(3)
    torch.arange(4)



# ---------------------------------------------------------------------------- default off
def test_default_off_installs_nothing_and_counts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh(monkeypatch)

    report = HA.install()
    assert report["installed"] is False
    assert HA.ENABLE_ENV in report["reason"]
    assert HA.state()["installed"] is False
    assert O.RECORDER.enabled is False

    class _Untouched:
        def execute_model(self, scheduler_output: Any = None) -> str:
            return "exec"

        def sample_tokens(self, grammar_output: Any = None) -> str:
            return "tok"

    before = set(vars(_Untouched))
    assert HA.install_runner(_Untouched)["installed"] is False
    # not one attribute added, by construction
    assert set(vars(_Untouched)) == before
    assert not hasattr(_Untouched, "_tileinfer_host_attr_runner")

    _drive(_Untouched(), 10)
    assert (O.RECORDER.steps, O.RECORDER.samples, O.RECORDER.errors) == (0, 0, 0)
    assert O.RECORDER.last is None
    # and the metrics dump carries no column at all for a probe that never armed
    assert metrics.COUNTERS.snapshot()["host_attr"] == {}


def test_disable_env_wins_over_enable(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh(monkeypatch)
    monkeypatch.setenv(HA.ENABLE_ENV, "1")
    monkeypatch.setenv(HA.DISABLE_ENV, "1")

    env = HA.configure_from_env()
    assert env["enabled"] is False
    assert env["disabled_by"] == HA.DISABLE_ENV

    report = HA.install()
    assert report["installed"] is False
    assert report["disabled_by"] == HA.DISABLE_ENV
    assert O.RECORDER.enabled is False
    rows = {row["feature"]: row for row in selfreport.feature_states()}
    assert rows["host_attr"]["requested"] is False


# -------------------------------------------------------------------------------- schedule
def test_every_n_profiles_exactly_one_step_in_n(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh(monkeypatch)
    assert _arm(monkeypatch, every=5, manifest=False)["installed"] is True
    runner = _Runner()
    assert HA.install_runner(_Runner)["installed"] is True

    _drive(runner, 12)

    assert O.RECORDER.steps == 12
    assert O.RECORDER.samples == 2
    assert [entry["step"] for entry in O.RECORDER.history] == [5, 10]
    assert O.RECORDER.last["step"] == 10
    assert O.RECORDER._profile is None  # nothing left enabled after the last sampled step


def test_every_one_samples_every_step_and_covers_the_sampler_half(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_Runner)

    runner = _Runner(execute=_slow, sample=_fast)
    _drive(runner, 1)

    sample = O.RECORDER.last
    assert sample["closed_by"] == "sample_tokens"
    assert sample["kind"] == "decode"
    names = {entry["func"] for entry in sample["top"]}
    assert {"_slow", "_fast"} <= names, names
    # the sampler half is inside the window, not after it
    assert O.RECORDER._profile is None


def test_unsplitted_runner_closes_the_window_in_execute_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_UnsplittedRunner)

    _drive(_UnsplittedRunner(), 1, split=False)

    sample = O.RECORDER.last
    assert sample["closed_by"] == "execute_model"
    assert O.RECORDER._profile is None
    assert any(entry["func"] == "_fast" for entry in sample["top"])


def test_nested_execute_model_is_counted_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A runner whose ``execute_model`` calls ``super().execute_model`` must not double-count."""
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)

    class _Base:
        def execute_model(self, scheduler_output: Any = None) -> str:
            return "base"

    class _Child(_Base):
        def execute_model(self, scheduler_output: Any = None) -> str:
            return super().execute_model(scheduler_output)

    # wrap the child (as the bridge does for NPUModelRunner) and the base it delegates to
    # (as the bridge does for GPUModelRunner): ``super().execute_model`` must not advance the
    # step counter a second time, or ``every=N`` would silently become ``every=N/2``.
    HA.install_runner(_Base)
    HA.install_runner(_Child)
    _drive(_Child(), 3, split=False)

    assert O.RECORDER.steps == 3
    assert O.RECORDER.samples == 3


def test_install_runner_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)

    first = HA.install_runner(_Runner)
    second = HA.install_runner(_Runner)
    assert first["installed"] is True and second["reason"] == "already installed"
    assert len(first["wrapped"]) == 2  # execute_model + sample_tokens, once each

    _drive(_Runner(), 3)
    assert O.RECORDER.steps == 3


# ---------------------------------------------------------------------------- aggregation
def test_aggregation_puts_the_slow_function_first_with_file_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_Runner)

    _drive(_Runner(execute=_slow, sample=_fast), 1)

    top = O.RECORDER.last["top"]
    assert top[0]["func"] == "_slow"
    assert top[0]["line"] == _slow.__code__.co_firstlineno
    assert top[0]["file"] == __file__
    assert top[0]["file_line"] == f"{__file__}:{_slow.__code__.co_firstlineno}"
    fast_ms = max(entry["tottime_ms"] for entry in top if entry["func"] == "_fast")
    assert top[0]["tottime_ms"] >= 4 * fast_ms
    assert sum(entry["share"] for entry in top) <= 1.0 + 1e-9


def test_one_function_at_two_call_sites_is_one_row(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_Runner)

    _drive(_Runner(execute=lambda: _spend(4_000), sample=lambda: _spend(4_000)), 1)

    rows = [entry for entry in O.RECORDER.last["top"] if entry["func"] == "_spend"]
    assert len(rows) == 1
    assert rows[0]["calls"] == 2


def test_top_is_capped_at_the_requested_size(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh(monkeypatch)
    monkeypatch.setenv(HA.ENABLE_ENV, "1")
    monkeypatch.setenv(HA.EVERY_ENV, "1")
    monkeypatch.setenv(HA.MANIFEST_ENV, "0")
    HA.install()
    O.RECORDER.top_n = 2
    HA.install_runner(_Runner)

    _drive(_Runner(execute=_slow, sample=_fast), 1)

    assert len(O.RECORDER.last["top"]) == 2


def test_frame_filter_keeps_the_workload_and_drops_the_instrument() -> None:
    frame_filter = O.FrameFilter([str(HERE)])
    frame_filter.ignore_file(HA.__file__)
    here = str(HERE / "workload.py")

    assert frame_filter.interesting(here, "forward") is True
    assert frame_filter.interesting("/usr/lib/python3.12/importlib/_bootstrap.py", "exec_module") is False
    assert frame_filter.interesting("<frozen importlib._bootstrap>", "exec_module") is False
    assert frame_filter.interesting("~", "time.sleep") is False
    assert frame_filter.interesting("~", "<method 'disable' of '_lsprof.Profiler' objects>") is False
    # an ATen boundary is the thing this probe exists to expose
    assert frame_filter.interesting("~", "<built-in method torch._C._nn.linear>") is True
    # the probe's own file is never workload
    assert frame_filter.interesting(O.__file__, "_collect") is False
    assert frame_filter.interesting(HA.__file__, "execute_model") is False


def test_the_bridge_per_step_hook_binds_the_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe rides the bridge's existing lazy per-step hook - no new entry point.

    Driven through the real ``_maybe_hook_npu_step`` with a fake ``NPUModelRunner`` in
    ``sys.modules``: the class becomes wrapped, and a second pass over the same class must not
    wrap it twice (``every=N`` would then be off by a factor of two).
    """
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)

    from tileinfer.bridge import seams

    class _FakeNPURunner:
        def execute_model(self, scheduler_output: Any = None) -> str:
            return "exec"

        def sample_tokens(self, grammar_output: Any = None) -> str:
            return "tok"

    module = types.ModuleType("vllm_ascend.worker.model_runner_v1")
    module.NPUModelRunner = _FakeNPURunner
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.model_runner_v1", module)
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.v2.model_runner", module)

    seams._maybe_hook_npu_step()
    assert getattr(_FakeNPURunner, "_tileinfer_host_attr_runner", False) is True
    _drive(_FakeNPURunner(), 1)
    assert O.RECORDER.steps == 1
    assert O.RECORDER.samples == 1

    seams._maybe_hook_npu_step()  # idempotent: the step hook is already in place
    _drive(_FakeNPURunner(), 2)
    assert O.RECORDER.steps == 3


# ------------------------------------------------------------------------------- manifest
def test_manifest_carries_every_field_and_the_caveat(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=True)
    assert HA.state()["reason"].startswith("armed")
    HA.install_runner(_Runner)
    _drive(_Runner(execute=_slow, sample=_fast), 1)

    payload = HA.manifest_payload("sample")
    for key in (
        "seam", "kind", "measurement_only", "device_syncs_per_sample",
        "tensor_reads_per_sample", "caveat", "installed", "armed", "wrapped", "switches",
        "every", "steps_seen", "samples", "errors", "open_window", "last", "history", "install",
    ):
        assert key in payload, key
    assert payload["seam"] == HA.SEAM == "host.attr"
    assert payload["measurement_only"] is True
    assert payload["device_syncs_per_sample"] == 0
    assert payload["tensor_reads_per_sample"] == 0
    assert payload["switches"]["enable"] == "TILEINFER_HOST_ATTR"
    assert payload["samples"] == 1
    assert payload["errors"] == 0
    assert payload["wrapped"] and payload["last"]["top"]
    assert ":" in payload["last"]["top"][0]["file_line"]

    # The frequency view rides on the same line: a 4182-call step's tottime top 20 covers 9.7%,
    # so without these three fields the manifest cannot name an optimisation target.
    last = payload["last"]
    for key in ("top_by_calls", "calls_covered", "call_share", "by_prefix"):
        assert key in last, key
    assert last["top_by_calls"], last
    assert last["top_by_calls"][0]["calls"] >= last["top_by_calls"][-1]["calls"]
    assert 0.0 <= last["call_share"] <= 1.0
    assert sum(row["calls"] for row in last["by_prefix"]) == last["python_calls"]
    assert set(last["top_by_calls"][0]) >= {"func", "file", "file_line", "calls", "share"}

    # metrics publishes the same sample (it returns ``snapshot()["last"]`` verbatim).
    metrics_last = HA.metrics()["last"]
    assert metrics_last["top_by_calls"] and metrics_last["by_prefix"]

    caveat = payload["caveat"]
    assert "1 us" in caveat
    assert "rank" in caveat.lower()
    assert "NOT absolute latency" in caveat


def test_manifest_line_is_one_parsable_json_line(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=True)
    HA.install_runner(_Runner)
    capsys.readouterr()  # drop anything written before the call under test

    _drive(_Runner(execute=_slow, sample=_fast), 1)

    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if line.startswith(HA.MANIFEST_PREFIX)]
    assert len(lines) == 1, err
    payload = json.loads(lines[0][len(HA.MANIFEST_PREFIX):])
    assert payload["kind"] == "sample"
    assert payload["caveat"] == HA.CAVEAT
    assert payload["last"]["top"][0]["func"] == "_slow"


def test_manifest_can_be_suppressed(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    _fresh(monkeypatch)
    assert _arm(monkeypatch, every=1, manifest=False)["manifest"] is False
    HA.install_runner(_Runner)
    capsys.readouterr()

    _drive(_Runner(execute=_slow, sample=_fast), 1)

    assert HA.MANIFEST_PREFIX not in capsys.readouterr().err
    assert O.RECORDER.samples == 1  # suppressed output, not suppressed measurement


# ---------------------------------------------------------------------- failure containment
def test_profile_construction_failure_does_not_break_the_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)

    def _boom() -> Any:
        raise RuntimeError("no profiler for you")

    monkeypatch.setattr(O, "_new_profile", _boom)
    HA.install_runner(_Runner)
    runner = _Runner(execute=_slow, sample=_fast)

    assert runner.execute_model(_SchedulerOutput({"req": 1})) == "exec"
    assert runner.sample_tokens(None) == "tok"
    assert O.RECORDER.samples == 0
    assert O.RECORDER.errors == 1
    assert O.RECORDER._profile is None


def test_a_raising_step_propagates_and_leaves_the_profiler_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_Runner)
    runner = _Runner(execute=_slow, sample=_fast, raise_in_sample=True)

    runner.execute_model(_SchedulerOutput({"req": 1}))
    with pytest.raises(ValueError, match="sampler exploded"):
        runner.sample_tokens(None)

    assert O.RECORDER._profile is None
    # the window up to the raise is still evidence, so it is recorded, not discarded
    assert O.RECORDER.samples == 1
    assert O.RECORDER.errors == 0


def test_an_execute_model_raise_closes_the_window_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raise before the sampler half must not leave the profiler on for the next N-1 steps."""
    _fresh(monkeypatch)
    _arm(monkeypatch, every=5, manifest=False)

    class _RaisingExecute:
        def execute_model(self, scheduler_output: Any = None) -> str:
            raise RuntimeError("forward exploded")

        def sample_tokens(self, grammar_output: Any = None) -> str:  # pragma: no cover
            return "tok"

    HA.install_runner(_RaisingExecute)
    runner = _RaisingExecute()

    # step 1 is not sampled: nothing is open, so the raise simply propagates
    with pytest.raises(RuntimeError, match="forward exploded"):
        runner.execute_model(None)
    assert O.RECORDER._profile is None

    for _ in range(4):
        with pytest.raises(RuntimeError):
            runner.execute_model(None)
    assert O.RECORDER.steps == 5
    assert O.RECORDER.samples == 1  # step 5 was sampled and closed by the raise
    assert O.RECORDER.last["closed_by"] == "execute_model_raised"
    assert O.RECORDER._profile is None


def test_a_failing_aggregation_is_counted_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)

    class _Hostile:
        def enable(self) -> None:
            return None

        def disable(self) -> None:
            return None

        def create_stats(self) -> None:
            raise RuntimeError("stats exploded")

        stats = {"x": (1, 1, 1.0, 1.0, {})}

    monkeypatch.setattr(O, "_new_profile", lambda: _Hostile())
    HA.install_runner(_Runner)

    _drive(_Runner(), 1)

    assert O.RECORDER.samples == 0
    assert O.RECORDER.errors == 1


# ------------------------------------------------------------------- metrics + self-report
def test_metrics_block_is_published_only_when_armed(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh(monkeypatch)
    assert metrics.COUNTERS.snapshot()["host_attr"] == {}

    _arm(monkeypatch, every=7, manifest=False)
    block = metrics.COUNTERS.snapshot()["host_attr"]
    assert block["installed"] is True
    assert block["armed"] is True
    assert block["every"] == 7
    assert block["caveat"] == HA.CAVEAT
    assert block["last"] is None


def test_selfreport_column_reports_requested_and_armed(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh(monkeypatch)
    rows = {row["feature"]: row for row in selfreport.feature_states()}
    assert "host_attr" in rows
    assert rows["host_attr"]["requested"] is False
    assert rows["host_attr"]["installed"] is False

    _arm(monkeypatch, every=5, manifest=False)
    rows = {row["feature"]: row for row in selfreport.feature_states()}
    assert rows["host_attr"]["requested"] is True
    assert rows["host_attr"]["installed"] is True
    assert "armed" in rows["host_attr"]["reason"]

    HA.install_runner(_Runner)
    rows = {row["feature"]: row for row in selfreport.feature_states()}
    assert "wrapped" in rows["host_attr"]["reason"]

    line = selfreport.report_line(selfreport.feature_states(), pid=1, rank=0)
    assert "host_attr=installed(" in line
    assert "\n" not in line


def test_switches_are_parsed_once_and_never_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    _fresh(monkeypatch)
    assert HA.configure_from_env() == {
        "enabled": False, "disabled_by": "", "every": O.DEFAULT_EVERY,
        "top_n": O.TOP_N, "manifest": False,
    }

    monkeypatch.setenv(HA.ENABLE_ENV, "1")
    monkeypatch.setenv(HA.EVERY_ENV, "not-a-number")
    assert HA.configure_from_env()["every"] == O.DEFAULT_EVERY
    monkeypatch.setenv(HA.EVERY_ENV, "0")
    assert HA.configure_from_env()["every"] == O.DEFAULT_EVERY
    monkeypatch.setenv(HA.EVERY_ENV, "7")
    assert HA.configure_from_env()["every"] == 7
    assert HA.configure_from_env()["manifest"] is True
    monkeypatch.setenv(HA.MANIFEST_ENV, "0")
    assert HA.configure_from_env()["manifest"] is False


# ------------------------------------------------------------------------- builtin callers
def test_builtin_rows_keep_the_three_slowest_callers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A C row has no frame of its own: its ``callers`` map is the only "who called it"."""
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    here = os.path.abspath(__file__)
    callers = {
        (here, 20, "_hot"): (1, 1, 0.0009),
        (here, 10, "_warm"): (1, 1, 0.0004),
        (here, 30, "_cold"): (1, 1, 0.0001),
        (here, 40, "_never_shown"): (1, 1, 0.00005),
    }
    stats = {
        ("~", 0, _FAKE_BUILTIN): (4, 4, 0.0020, 0.0020, callers),
        (here, 500, "python_row"): (1, 1, 0.0010, 0.0010, {(here, 1, "_slow"): (1, 1, 0.001)}),
    }
    monkeypatch.setattr(O, "_new_profile", lambda: _FakeProfile(stats))
    HA.install_runner(_Runner)

    _drive(_Runner(), 1)

    rows = {row["func"]: row for row in O.RECORDER.last["top"]}
    builtin = rows[_FAKE_BUILTIN]
    assert [entry["where"] for entry in builtin["callers"]] == [
        f"{here}:20 in _hot",
        f"{here}:10 in _warm",
        f"{here}:30 in _cold",
    ]
    tottimes = [entry["tottime_ms"] for entry in builtin["callers"]]
    assert tottimes == sorted(tottimes, reverse=True)
    assert tottimes[0] == 0.9
    assert builtin["callers"][0]["calls"] == 1
    # a Python row already carries its own file:line; a caller list would be noise
    assert "callers" not in rows["python_row"]


def test_the_size_wrapper_is_transparent_to_the_caller_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wrapper sits between the workload and ``torch.zeros``; the row must name the site."""
    torch = pytest.importorskip("torch")
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_Runner)

    def execute() -> None:
        _zeros_at_helper(torch)
        _zeros_at_helper(torch)

    _drive(_Runner(execute=execute), 1)

    builtin = next(row for row in O.RECORDER.last["top"] if "torch.zeros" in row["func"])
    callers = builtin["callers"]
    assert len(callers) == 1, callers
    assert callers[0]["calls"] == 2
    assert callers[0]["where"].startswith(os.path.abspath(__file__) + ":")
    assert "in _zeros_at_helper" in callers[0]["where"]
    # the probe's own file must never be the answer to "who allocated"
    assert os.path.abspath(O.__file__) not in callers[0]["where"]


# --------------------------------------------------------------------------- allocation sites
def test_one_call_site_records_only_its_first_size(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_Runner)

    def execute() -> None:
        for dim in (4, 64):
            torch.zeros(dim)  # same site, two sizes: the first one is the record

    _drive(_Runner(execute=execute), 1)

    sites = O.RECORDER.last["alloc_sites"]
    assert len(sites) == 1, sites
    assert sites[0]["calls"] == 2
    assert sites[0]["size"] == "(4,)"
    assert sites[0]["dtype"] == "default"
    assert sites[0]["device"] == "default"
    assert "in execute" in sites[0]["where"]


def test_alloc_sites_are_capped_at_eight_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Four sites per function, eight rows in total; the fifth zeros site is not recorded."""
    torch = pytest.importorskip("torch")
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_Runner)

    def execute() -> None:
        _five_zeros_sites(torch)
        _four_arange_sites(torch)

    _drive(_Runner(execute=execute), 1)

    sites = O.RECORDER.last["alloc_sites"]
    assert len(sites) == O.MAX_ALLOC_SITES == 8
    assert [site["size"] for site in sites] == [
        "(1,)", "(2,)", "(3,)", "(4,)", "(1,)", "(2,)", "(3,)", "(4,)",
    ]
    assert "(5,)" not in [site["size"] for site in sites]
    assert len({site["where"] for site in sites}) == 8
    assert {site["calls"] for site in sites} == {1}


def test_sizes_zero_does_not_wrap_torch_zeros(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    _fresh(monkeypatch)
    monkeypatch.setenv(O.SIZES_ENV, "0")
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_Runner)

    original = torch.zeros
    inside: List[bool] = []

    def execute() -> None:
        inside.append(torch.zeros is original)
        torch.zeros(3, dtype=torch.int64)

    _drive(_Runner(execute=execute), 1)

    assert inside == [True]  # not wrapped even inside the sampled step
    assert torch.zeros is original
    assert O.RECORDER.last["alloc_sites"] == []
    assert O.RECORDER.snapshot()["sizes"] is False


def test_wrapped_allocators_return_the_same_bits_and_are_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_Runner)

    original_zeros, original_arange = torch.zeros, torch.arange
    captured: Dict[str, Any] = {}

    def execute() -> None:
        captured["wrapped"] = (
            torch.zeros is not original_zeros and torch.arange is not original_arange
        )
        captured["zeros"] = torch.zeros(6, dtype=torch.int64)
        captured["arange"] = torch.arange(0, 6)

    _drive(_Runner(execute=execute), 1)

    assert captured["wrapped"] is True
    # bit-for-bit the same object content as an unwrapped call
    assert torch.equal(captured["zeros"], original_zeros(6, dtype=torch.int64))
    assert torch.equal(captured["arange"], original_arange(0, 6))
    # and the originals are back the moment the window closes
    assert torch.zeros is original_zeros
    assert torch.arange is original_arange


def test_a_raising_size_record_does_not_break_the_step_and_restores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_Runner)

    original = torch.zeros

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("sizes exploded")

    monkeypatch.setattr(O.SizeProbe, "_record", _boom)
    runner = _Runner(execute=lambda: torch.zeros(2, dtype=torch.int64))

    assert runner.execute_model(_SchedulerOutput({"req": 1})) == "exec"
    assert runner.sample_tokens(None) == "tok"
    assert torch.zeros is original
    assert O.RECORDER.samples == 1
    assert O.RECORDER.snapshot()["sizes_errors"] >= 1  # counted, not raised
    assert O.RECORDER.last["alloc_sites"] == []


def test_a_raising_step_restores_the_allocators(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    _fresh(monkeypatch)
    _arm(monkeypatch, every=1, manifest=False)
    HA.install_runner(_Runner)

    original = torch.zeros

    def execute() -> None:
        torch.zeros(2, dtype=torch.int64)
        raise RuntimeError("forward exploded")

    runner = _Runner(execute=execute)
    with pytest.raises(RuntimeError, match="forward exploded"):
        runner.execute_model(_SchedulerOutput({"req": 1}))
    # the window closes on the raise, and the wrappers close with it
    assert torch.zeros is original
    assert O.RECORDER._profile is None


# ------------------------------------------------------------------------------ source guard
def test_the_probe_never_touches_a_tensor_or_synchronises() -> None:
    """The probe runs inside a serving step; a tensor read or a sync would change the thing
    it measures.  A source guard is the only way to keep that true over edits."""
    forbidden_calls = {"item", "cpu", "numpy", "tolist", "synchronize"}
    for path in (pathlib.Path(O.__file__), pathlib.Path(HA.__file__)):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name for alias in node.names]
                module = getattr(node, "module", "") or ""
                joined = " ".join([module] + names)
                assert "torch" not in joined, f"{path.name} imports torch: {joined}"
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute):
                    assert func.attr not in forbidden_calls, (
                        f"{path.name}:{node.lineno} calls .{func.attr}()"
                    )


# ------------------------------------------------------------------- call-count ranking
def _pstats_rows(rows: List[Any]) -> Dict[Any, Any]:
    """``(file, func, calls, tottime_s, callers|None)`` -> a ``pstats`` ``stats`` map.

    The line number is the row index + 1: nothing reads it here, it only has to be stable.
    """
    stats: Dict[Any, Any] = {}
    for index, (filename, funcname, calls, tottime, callers) in enumerate(rows):
        stats[(filename, index + 1, funcname)] = (
            calls, calls, float(tottime), float(tottime), callers or {},
        )
    return stats


def _collect_rows(rows: List[Any], *, top_n: int = O.TOP_N) -> Dict[str, Any]:
    """Aggregate a hand-built profile: no cProfile, no clock, no device."""
    recorder = O.Recorder(frame_filter=O.FrameFilter(["/fake/root"]), top_n=top_n)
    return recorder._collect(_FakeProfile(_pstats_rows(rows)), 1.0, "test")


def test_top_by_calls_ranks_by_frequency_not_by_own_time() -> None:
    rows: List[Any] = [
        ("/fake/root/vllm/worker.py", "_hot", 1, 0.003, None),
        ("/fake/root/vllm/worker.py", "_frequent", 40, 0.0002, None),
    ]
    rows += [(f"/fake/root/vllm/mod{i}.py", f"f{i}", 2, 0.00001, None) for i in range(35)]

    sample = _collect_rows(rows)

    assert sample["top"][0]["func"] == "_hot"            # the old ranking is unchanged
    assert sample["top_by_calls"][0]["func"] == "_frequent"
    assert sample["top_by_calls"][0]["calls"] == 40
    assert len(sample["top_by_calls"]) == O.TOP_CALLS_N == 30
    counts = [entry["calls"] for entry in sample["top_by_calls"]]
    assert counts == sorted(counts, reverse=True)
    # Same row shape as ``top`` (plus ``callers`` only on builtin rows, which this has none of).
    assert set(sample["top_by_calls"][0]) == set(sample["top"][0])


def test_top_by_calls_builtin_rows_keep_their_callers() -> None:
    callers = {("/fake/root/vllm/attn.py", 7, "_site"): (50, 50, 0.5, 0.5)}
    rows: List[Any] = [
        ("~", "<built-in method torch.zeros>", 50, 0.02, callers),
        ("/fake/root/vllm/worker.py", "_loop", 60, 0.01, None),
    ]

    ranking = {entry["func"]: entry for entry in _collect_rows(rows)["top_by_calls"]}

    builtin = ranking["<built-in method torch.zeros>"]
    assert builtin["calls"] == 50
    assert builtin["callers"][0]["where"].endswith("attn.py:7 in _site")
    assert builtin["callers"][0]["calls"] == 50


def test_top_by_calls_python_rows_carry_no_callers() -> None:
    rows: List[Any] = [
        ("/fake/root/vllm/worker.py", "_loop", 10, 0.01, {("x.py", 1, "f"): (1, 1, 1, 1)}),
    ]

    sample = _collect_rows(rows)

    assert "callers" not in sample["top_by_calls"][0]
    assert "callers" not in sample["top"][0]


def test_call_share_is_the_covered_fraction_of_python_calls() -> None:
    interesting = [("/fake/root/vllm/worker.py", f"f{i}", 2, 0.001, None) for i in range(20)]
    filler = [("/usr/lib/python3/frozen.py", f"g{i}", 1, 0.0001, None) for i in range(60)]

    sample = _collect_rows(interesting + filler)

    assert sample["python_calls"] == 100
    assert sample["calls_covered"] == 40
    assert sample["call_share"] == 0.4
    assert sum(entry["calls"] for entry in sample["top_by_calls"]) == sample["calls_covered"]


def test_by_prefix_groups_and_totals_match_the_whole_sample() -> None:
    rows: List[Any] = [
        ("/fake/root/vllm/models/qwen4_exp/input_adapter.py", "_prepare_gbsa", 10, 0.010, None),
        ("/fake/root/vllm/worker/gpu_model_runner.py", "_update_states", 5, 0.005, None),
        ("/fake/root/vllm_ascend/worker/model_runner_v1.py", "execute_model", 20, 0.020, None),
        ("/fake/root/tileinfer/bridge/seams.py", "timed_execute", 3, 0.003, None),
        ("/fake/root/torch/nn/modules/module.py", "__call__", 7, 0.007, None),
        ("/fake/root/numpy/core/fromnumeric.py", "sum", 2, 0.002, None),
        ("~", "<built-in method torch.zeros>", 6, 0.006, None),
        ("/usr/lib/python3.12/os.py", "getcwd", 4, 0.004, None),
    ]

    sample = _collect_rows(rows)
    groups = {row["prefix"]: row for row in sample["by_prefix"]}

    assert groups["vllm/models/qwen4_exp"]["calls"] == 10   # the longest prefix wins
    assert groups["vllm"]["calls"] == 5
    assert groups["vllm_ascend"]["calls"] == 20
    assert groups["tileinfer"]["calls"] == 3
    assert groups["torch"]["calls"] == 7
    assert groups["numpy"]["calls"] == 2
    assert groups["other"]["calls"] == 10                   # builtin 6 + stdlib 4, and only those
    assert sum(row["calls"] for row in sample["by_prefix"]) == sample["python_calls"] == 57
    assert abs(
        sum(row["tottime_ms"] for row in sample["by_prefix"]) - sample["total_tottime_ms"]
    ) < 1e-3
    assert abs(sum(row["calls_share"] for row in sample["by_prefix"]) - 1.0) < 1e-3
    calls = [row["calls"] for row in sample["by_prefix"]]
    assert calls == sorted(calls, reverse=True)
