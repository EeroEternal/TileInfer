"""The deployment CLI is a supported entry point: ``plan build`` must actually write files."""

from __future__ import annotations

import json
from argparse import Namespace

from tileinfer.cli import plan as plan_cli
from tileinfer.manifests import QWEN3_6


def test_plan_build_writes_plan_and_gaps(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps({"architectures": [QWEN3_6.arch]}), encoding="utf-8"
    )
    out = tmp_path / "plan.json"
    args = Namespace(
        model=str(checkpoint),
        manifest_id=QWEN3_6.manifest_id,
        policy="tileinfer_first",
        tp=1,
        ep=1,
        dp=1,
        pp=1,
        out=str(out),
        gaps=None,
    )

    assert plan_cli.build(args) == 0
    assert out.exists()
    gaps = tmp_path / "plan.gaps.json"
    assert gaps.exists(), "the default gap report path is next to the plan"
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["model"]["name"] == QWEN3_6.name
    assert payload["parallel"] == ["single"]
