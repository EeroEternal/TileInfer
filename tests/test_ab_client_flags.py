"""The toggle A/B's c=1 and second-seam flags, pinned on CPU (no NPU, no server, no vLLM).

Why this file exists
--------------------
``tools/run_toggle_ab.sh`` + ``tools/ab_client.py`` are the measurement device for every
1 ms-scale judgement in this repository, and they had exactly one hard-coded concurrency and one
hard-coded seam.  The two new flags must not move the default run by a single field, because a
default run's JSONL is compared against rows already on disk.  So the assertions here are
snapshots of the *default command* and of the *default JSONL schema*, not shape checks:

* the block-mode argv (and the warm-up argv) must equal the exact strings the driver used
  before the flags existed;
* the default service environment must be the same five ``TILEINFER_STEP_PREP_*`` variables;
* ``--concurrency 1`` must reach the request layer (a fake transport counts in-flight calls);
* two ``--seam`` arguments must produce two independent control files -- each seam owns its
  file, which is what makes an interleaved flip impossible to confuse;
* a non-positive concurrency must exit non-zero, before any HTTP request is attempted.

Run: ``pytest tests/test_ab_client_flags.py -q -m "not npu and not tilelang"``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tools import ab_client, ab_flags

ROOT = Path(__file__).resolve().parents[1]

#: The exact command ``tools/run_toggle_ab.sh`` passed to the block-mode client before the flags
#: existed (script revision before this change: `--port`, `--blocks`, `--block-s`, `--settle-s`,
#: `--control`, `--jsonl`, `--ready-file`, in that order).  A snapshot, deliberately: a new flag
#: that learns to serialize itself into the default run fails here instead of in a card-hour.
DEFAULT_BLOCK_ARGV = [
    "--port", "18300",
    "--blocks", "12",
    "--block-s", "20",
    "--settle-s", "2",
    "--control", "/raw/toggle_x.control",
    "--jsonl", "/raw/toggle_x.jsonl",
    "--ready-file", "/raw/toggle_x_ready",
]

#: The exact warm-up command the driver passed before this change.
DEFAULT_WARMUP_ARGV = ["--port", "18300", "--prompts", "4", "--out", "/raw/toggle_x_warmup.json"]

#: The exact environment the driver exported before this change.
DEFAULT_SEAM_ENV = [
    "TILEINFER_STEP_PREP_QSA=1",
    "TILEINFER_STEP_PREP_QSA_CONTROL=/raw/toggle_x.control",
    "TILEINFER_STEP_PREP_QSA_POLL_EVERY=16",
    "TILEINFER_STEP_PREP_MANIFEST=1",
    "TILEINFER_STEP_PREP_MANIFEST_EVERY=100",
]

#: Every field a default (single-seam) block row has carried since R77.  ``ab_analyze.py
#: --toggle-blocks`` reads a subset of these; the rest are the provenance of the run.
DEFAULT_ROW_FIELDS = {
    "block_idx", "state", "state_start", "state_mid", "ts", "block_s", "settle_s", "control",
    "per_req_p50_ms", "per_req_p10_ms", "per_req_p90_ms", "tpot_p50_ms", "requests_ok",
    "requests_seen", "requests_failed", "gaps", "load", "mean_load", "max_load",
}


# --------------------------------------------------------------------------------------------
# 1. default command construction (snapshot)
# --------------------------------------------------------------------------------------------

def test_default_block_command_is_the_historical_command():
    argv = ab_flags.client_argv(
        port="18300", blocks="12", block_s="20", settle_s="2",
        control="/raw/toggle_x.control", jsonl="/raw/toggle_x.jsonl",
        ready_file="/raw/toggle_x_ready",
    )
    assert argv == DEFAULT_BLOCK_ARGV
    # The defaults must not be spelled out: the point is the *command* staying identical, not
    # only the effect, so a reader can diff a runbook against what actually executed.
    assert "--concurrency" not in argv
    assert "--seam" not in argv


def test_default_warmup_command_is_the_historical_command():
    argv = ab_flags.warmup_argv(port="18300", prompts="4", out="/raw/toggle_x_warmup.json")
    assert argv == DEFAULT_WARMUP_ARGV
    assert "--concurrency" not in argv


def test_default_seam_environment_is_the_historical_environment():
    pairs = ab_flags.seam_env_pairs("/raw/toggle_x.control", None, poll_every=16)
    assert pairs == DEFAULT_SEAM_ENV
    assert ab_flags.control_paths("/raw/toggle_x.control", None) == {
        "step.prep.qsa": "/raw/toggle_x.control"
    }


def test_driver_builds_its_commands_through_ab_flags():
    """The snapshot above only protects the default run if the script actually calls this code."""
    script = (ROOT / "tools" / "run_toggle_ab.sh").read_text(encoding="utf-8")
    assert "client-argv" in script
    assert "warmup-argv" in script
    assert "flip --control" in script
    # ... and it runs exactly the argv the builder produced, not a second inline copy.
    assert '"$PY" "$ROOT/tools/ab_client.py" "${CLIENT_ARGV[@]}"' in script


def test_extra_flags_are_appended_only_when_requested():
    argv = ab_flags.client_argv(
        port="18300", blocks="12", block_s="20", settle_s="2",
        control="/raw/toggle_x.control", jsonl="/raw/toggle_x.jsonl",
        ready_file="/raw/toggle_x_ready", concurrency=1, seams="step.prep.qsa,qwen4.meta_fuse",
    )
    assert argv == DEFAULT_BLOCK_ARGV + [
        "--concurrency", "1",
        "--seam", "step.prep.qsa",
        "--seam", "qwen4.meta_fuse",
    ]
    assert ab_flags.warmup_argv(
        port="18300", prompts="4", out="/raw/toggle_x_warmup.json", concurrency=1
    ) == DEFAULT_WARMUP_ARGV + ["--concurrency", "1"]


# --------------------------------------------------------------------------------------------
# 2. --concurrency reaches the request layer (fake transport counts in-flight requests)
# --------------------------------------------------------------------------------------------

class _FakeResponse:
    """Minimal streamed-completion response: one SSE line per iteration, then ``[DONE]``."""

    def __init__(self, lines: list[bytes], on_close) -> None:
        self._lines = lines
        self._on_close = on_close

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._on_close()
        return False

    def __iter__(self):
        for line in self._lines:
            time.sleep(0.002)
            yield line


def _install_fake_transport(monkeypatch, tokens: int = 20) -> dict:
    """Replace ``ab_client.post_json`` with a transport that counts concurrent calls."""
    lock = threading.Lock()
    state = {"active": 0, "max_active": 0, "requests": 0}

    def fake_post(url: str, payload: dict):
        with lock:
            state["active"] += 1
            state["requests"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        time.sleep(0.005)          # hold the slot so a second caller can overlap
        lines = [b'data: {"choices": [{"text": "x"}]}\n'] * tokens + [b"data: [DONE]\n"]

        def close() -> None:
            with lock:
                state["active"] -= 1

        return _FakeResponse(lines, close)

    monkeypatch.setattr(ab_client, "post_json", fake_post)
    return state


def _block_args(tmp_path: Path, *, concurrency: int, seams: list[str] | None = None,
                blocks: int = 1, block_s: float = 0.6) -> argparse.Namespace:
    control = tmp_path / "toggle.control"
    control.write_text("on\n", encoding="utf-8")
    return argparse.Namespace(
        port=1,
        blocks=blocks,
        block_s=block_s,
        settle_s=0.0,
        control=str(control),
        jsonl=str(tmp_path / "toggle.jsonl"),
        ready_file=None,
        concurrency=concurrency,
        seams=seams or [ab_flags.DEFAULT_SEAM],
    )


@pytest.mark.parametrize("concurrency", [1, 3])
def test_concurrency_reaches_the_request_layer(tmp_path, monkeypatch, capsys, concurrency):
    state = _install_fake_transport(monkeypatch)
    args = _block_args(tmp_path, concurrency=concurrency)
    assert ab_client.run_blocks(args, "model", "prompt") == 0
    capsys.readouterr()

    assert state["requests"] > 0
    assert state["max_active"] == concurrency, (
        f"--concurrency {concurrency} produced {state['max_active']} in-flight requests: "
        "the flag did not reach the worker pool"
    )


def test_single_arm_single_concurrency_is_sequential(tmp_path, monkeypatch, capsys):
    state = _install_fake_transport(monkeypatch)
    args = argparse.Namespace(port=1, prompts=3, out=str(tmp_path / "single.json"),
                              concurrency=1)
    assert ab_client.run_single(args, "model", "prompt") == 0
    capsys.readouterr()
    assert state["max_active"] == 1
    payload = json.loads((tmp_path / "single.json").read_text(encoding="utf-8"))
    assert payload["requests_ok"] == 3


# --------------------------------------------------------------------------------------------
# 3. two seams: two control files, each written and read on its own
# --------------------------------------------------------------------------------------------

def test_two_seams_write_two_independent_control_files(tmp_path):
    base = str(tmp_path / "toggle.control")
    flips = tmp_path / "toggle_flips.log"
    sleeps: list[float] = []

    written = ab_flags.run_flips(
        base, ["step.prep.qsa", "qwen4.meta_fuse"], blocks=4, block_s=20.0,
        flips_log=str(flips), sleeper=sleeps.append,
    )

    primary = tmp_path / "toggle.control"
    second = tmp_path / "toggle.control.qwen4_meta_fuse"
    assert written == 3
    # block 1 -> off, block 2 -> on, block 3 -> off: the historical schedule, exactly.
    assert sleeps == [20.0 - ab_flags.FLIP_FIRST_MARGIN_S, 20.0, 20.0]
    assert primary.read_text(encoding="utf-8") == "off\n"
    assert second.read_text(encoding="utf-8") == "off\n"
    assert [line.split(" ", 1)[1] for line in flips.read_text(encoding="utf-8").splitlines()] == [
        "block=1 state=off", "block=2 state=on", "block=3 state=off",
    ]

    # Writing one seam's file must not touch the other's: that is what makes a later run able
    # to flip one seam alone without corrupting the other seam's recorded arm.
    ab_flags.write_control(base, "on")
    assert primary.read_text(encoding="utf-8") == "on\n"
    assert second.read_text(encoding="utf-8") == "off\n"


def test_two_seams_arm_only_when_both_files_agree(tmp_path):
    base = tmp_path / "toggle.control"
    base.write_text("on\n", encoding="utf-8")
    (tmp_path / "toggle.control.qwen4_meta_fuse").write_text("on\n", encoding="utf-8")
    seams = ["step.prep.qsa", "qwen4.meta_fuse"]
    controls = ab_flags.control_paths(str(base), seams)
    assert controls == {
        "step.prep.qsa": str(base),
        "qwen4.meta_fuse": str(base) + ".qwen4_meta_fuse",
    }

    # Both files are read; agreement is the arm ...
    assert ab_client.read_seam_states(controls) == {
        "step.prep.qsa": "on", "qwen4.meta_fuse": "on"
    }
    assert ab_client.common_state(ab_client.read_seam_states(controls)) == "on"

    # ... and a disagreement is "unknown" (excluded by the judge), never one of the two arms.
    (tmp_path / "toggle.control.qwen4_meta_fuse").write_text("off\n", encoding="utf-8")
    assert ab_client.common_state(ab_client.read_seam_states(controls)) == "unknown"


def test_two_seam_jsonl_row_records_every_seam_but_default_row_does_not(tmp_path, monkeypatch,
                                                                        capsys):
    state = _install_fake_transport(monkeypatch)
    seams = ["step.prep.qsa", "qwen4.meta_fuse"]

    default_args = _block_args(tmp_path, concurrency=1, block_s=0.4)
    assert ab_client.run_blocks(default_args, "model", "prompt") == 0
    default_row = json.loads(Path(default_args.jsonl).read_text(encoding="utf-8").splitlines()[0])
    capsys.readouterr()
    assert set(default_row) == DEFAULT_ROW_FIELDS

    (tmp_path / "toggle.control.qwen4_meta_fuse").write_text("on\n", encoding="utf-8")
    multi_args = _block_args(tmp_path, concurrency=1, seams=seams, block_s=0.4)
    multi_args.jsonl = str(tmp_path / "multi.jsonl")
    assert ab_client.run_blocks(multi_args, "model", "prompt") == 0
    multi_row = json.loads(Path(multi_args.jsonl).read_text(encoding="utf-8").splitlines()[0])
    capsys.readouterr()

    assert state["max_active"] == 1
    assert set(multi_row) == DEFAULT_ROW_FIELDS | {
        "seams", "controls", "seam_states", "seam_states_mid"
    }
    assert multi_row["seams"] == seams
    assert multi_row["seam_states"] == {"step.prep.qsa": "on", "qwen4.meta_fuse": "on"}
    assert multi_row["state"] == "on"


# --------------------------------------------------------------------------------------------
# 4. illegal values fail closed, before any request
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["0", "-1", "-7"])
def test_illegal_concurrency_exits_nonzero(value):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "ab_client.py"), "--concurrency", value],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode != 0, proc.stdout
    assert "positive integer" in proc.stderr


def test_positive_int_accepts_and_rejects():
    assert ab_flags.positive_int("1") == 1
    assert ab_flags.positive_int(8) == 8
    for bad in (0, -1, "0", "-3", "x", None):
        with pytest.raises((ValueError, TypeError)):
            ab_flags.positive_int(bad)


def test_invalid_seam_name_exits_nonzero_before_any_request():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "ab_client.py"), "--seam", "Not A Seam"],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode != 0, proc.stdout
    assert "seam" in proc.stderr.lower()


def test_ab_flags_cli_refuses_a_bad_seam_instead_of_deriving_a_dead_env_var():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "ab_flags.py"), "seams", "--seams", "bad seam"],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode != 0, proc.stdout
    assert "invalid seam name" in proc.stderr


def test_second_seam_maps_to_the_designed_env_vars():
    """Both spellings of the second seam must arm ``TILEINFER_QWEN4_META_FUSE*``, not nothing.

    ``docs/design/qwen4_meta_fuse.md:481`` calls the switch ``SEAM=meta_fuse`` while the env vars
    it defines (``:417-422``) carry the ``QWEN4_META_FUSE`` prefix.  A name that derived
    ``TILEINFER_META_FUSE_CONTROL`` would arm no seam at all and still produce a plausible JSONL.
    """
    for spelling in ("qwen4.meta_fuse", "meta_fuse"):
        pairs = ab_flags.seam_env_pairs("/raw/toggle_x.control", ["step.prep.qsa", spelling])
        assert "TILEINFER_QWEN4_META_FUSE=1" in pairs
        assert "TILEINFER_QWEN4_META_FUSE_CONTROL=/raw/toggle_x.control.qwen4_meta_fuse" in pairs
        assert "TILEINFER_QWEN4_META_FUSE_POLL_EVERY=16" in pairs
        assert "TILEINFER_QWEN4_META_FUSE_MANIFEST=1" in pairs
        # The first seam's manifest switch does NOT carry the seam suffix; it must not be renamed.
        assert "TILEINFER_STEP_PREP_MANIFEST=1" in pairs
        assert ab_flags.control_paths("/raw/toggle_x.control", [spelling]) == {
            "qwen4.meta_fuse": "/raw/toggle_x.control"
        }


def test_seam_flag_accepts_repeats_and_commas():
    assert ab_flags.normalize_seams(["step.prep.qsa", "qwen4.meta_fuse,step.prep.qsa"]) == [
        "step.prep.qsa", "qwen4.meta_fuse"
    ]
    assert ab_flags.normalize_seams(None) == ["step.prep.qsa"]
    assert ab_flags.normalize_seams(["meta_fuse"]) == ["qwen4.meta_fuse"]
    with pytest.raises(ValueError):
        ab_flags.normalize_seams(["step prep qsa"])


def test_defaults_did_not_move():
    """The two defaults the flags must preserve: c=8 and the one seam that exists today."""
    assert ab_client.CONCURRENCY == 8
    assert ab_flags.DEFAULT_CONCURRENCY == 8
    assert ab_flags.DEFAULT_SEAM == "step.prep.qsa"
