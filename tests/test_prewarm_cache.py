"""CPU tests for the prewarm cache roots, content keys and marker index."""

from __future__ import annotations

import os
import pathlib
import time

from tileinfer import prewarm_cache as cache


def test_root_set_falls_back_when_the_first_root_is_not_a_directory(tmp_path: pathlib.Path) -> None:
    broken = tmp_path / "not-a-directory"
    broken.write_text("x")
    good = tmp_path / "cache"
    roots = cache.CacheRootSet([broken, good])
    assert roots.select() == good
    described = {item["path"]: item for item in roots.describe()}
    assert described[str(broken)]["failures"] >= 1
    assert described[str(good)]["failures"] == 0


def test_root_probe_times_out_and_disables_after_repeated_failures(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    def slow(*args, **kwargs):
        time.sleep(0.2)
        raise FileNotFoundError

    monkeypatch.setattr(cache.tempfile, "NamedTemporaryFile", slow)
    root = cache.CacheRoot(tmp_path / "slow", timeout=0.01, max_failures=2)
    assert root.probe() is False
    assert root.probe() is False
    assert root.enabled is False
    assert root.failures == 2


def test_from_env_deduplicates_and_keeps_order(tmp_path: pathlib.Path, monkeypatch) -> None:
    primary = tmp_path / "primary"
    first = tmp_path / "first"
    second = tmp_path / "second"
    monkeypatch.setenv("TILELANG_CACHE_DIR", str(first))
    monkeypatch.setenv(cache.ROOTS_ENV, f"{first}{os.pathsep}{second}")
    roots = cache.CacheRootSet.from_env(primary)
    assert [str(r.path) for r in roots.roots] == [str(primary), str(first), str(second)]


def test_kernel_key_is_content_addressed_and_generation_sensitive() -> None:
    a = cache.kernel_key("decode", 8, 2, 128, generation="g1")
    b = cache.kernel_key("decode", 8, 2, 128, generation="g1")
    c = cache.kernel_key("decode", 8, 2, 128, generation="g2")
    d = cache.kernel_key("decode", 16, 2, 128, generation="g1")
    assert a == b
    assert len({a, c, d}) == 3


def test_source_generation_changes_with_file_content(tmp_path: pathlib.Path) -> None:
    source = tmp_path / "kernel.py"
    source.write_text("build(1)\n")
    first = cache.source_generation([source])
    source.write_text("build(2)\n")
    second = cache.source_generation([source])
    assert first != second


def test_index_records_and_verifies_markers(tmp_path: pathlib.Path) -> None:
    index = cache.CacheIndex(tmp_path / "cache")
    key = cache.kernel_key("decode", 1, generation="g")
    assert index.verify([key]) == [key]
    index.record(key, {"batch": 1}, generation="g")
    assert index.has(key)
    assert index.verify([key]) == []
    data = index.load()
    assert data["entries"][key]["generation"] == "g"
    manifest = index.write_manifest(tmp_path / "manifest.json", {"generation": "g", "keys": [key]})
    assert manifest.is_file()
    assert "decode" not in manifest.read_text()
    assert key in manifest.read_text()


def test_doctor_verifies_the_prewarm_manifest(tmp_path: pathlib.Path, monkeypatch) -> None:
    from tileinfer.cli.doctor import PASS, FAIL, Report, _check_kernel_cache

    root = tmp_path / "cache"
    index = cache.CacheIndex(root)
    key = cache.kernel_key("decode", 1, generation="g")
    index.record(key, {"batch": 1}, generation="g")
    manifest = index.write_manifest(
        root / ".tileinfer-prebuilt.manifest.json",
        {"schema": 1, "generation": "g", "root": str(root), "keys": [key]},
    )
    monkeypatch.setenv("TILEINFER_KERNEL_MANIFEST", str(manifest))
    monkeypatch.delenv("TILELANG_CACHE_DIR", raising=False)
    report = Report()
    _check_kernel_cache(report)
    assert report.checks[-1]["status"] == PASS

    index.marker_path(key).unlink()
    broken = Report()
    _check_kernel_cache(broken)
    assert broken.checks[-1]["status"] == FAIL
