"""Import boundaries of the two distributions, checked in clean subprocesses.

In-process assertions are not enough: an earlier test in the same session may already have
imported the research SDK, which would hide exactly the property we want to pin.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESEARCH_SRC = ROOT / "research" / "src"


def _run(
    code: str, *, with_research: bool, isolated_site: bool = False
) -> subprocess.CompletedProcess:
    env = {
        "PYTHONPATH": str(ROOT),
        "PATH": "/usr/bin:/bin",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
    }
    # ``-S`` skips site-packages, which on a dev box may contain an *editable* finder for
    # another checkout of this same package: that finder would resolve the SDK even though
    # the research overlay is absent, hiding the behaviour under test.
    argv = [sys.executable] + (["-S"] if isolated_site else []) + ["-c", code]
    return subprocess.run(
        argv,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_importing_the_bridge_does_not_load_the_research_sdk() -> None:
    code = (
        "import sys\n"
        "import tileinfer.bridge\n"
        "loaded = [m for m in sys.modules if m.startswith(('tileinfer.attention', 'tileinfer.kernels', 'tileinfer.metadata', 'tileinfer.plan', 'tileinfer.serving', 'tileinfer.testing'))]\n"
        "assert not loaded, loaded\n"
        "assert 'vllm' not in sys.modules\n"
        "print('ok')\n"
    )
    proc = _run(code, with_research=False, isolated_site=True)
    assert proc.returncode == 0, proc.stderr
    assert "ok" in proc.stdout


def test_lazy_alias_without_research_names_the_optional_distribution() -> None:
    code = (
        "import tileinfer\n"
        "try:\n"
        "    tileinfer.BatchAttention\n"
        "except ImportError as exc:\n"
        "    assert 'tileinfer-research' in str(exc), exc\n"
        "    print('missing-as-expected')\n"
        "else:\n"
        "    raise SystemExit('expected ImportError')\n"
    )
    proc = _run(code, with_research=False, isolated_site=True)
    assert proc.returncode == 0, proc.stderr
    assert "missing-as-expected" in proc.stdout


MOUNT_RESEARCH = (
    "import pathlib\n"
    "import tileinfer, tileinfer.models, tileinfer.providers\n"
    f"_base = pathlib.Path({str(RESEARCH_SRC)!r}) / 'tileinfer'\n"
    "for _pkg, _sub in ((tileinfer, ''), (tileinfer.models, 'models'), (tileinfer.providers, 'providers')):\n"
    "    _p = _base / _sub\n"
    "    if _p.is_dir() and str(_p) not in _pkg.__path__:\n"
    "        _pkg.__path__.append(str(_p))\n"
)


def test_lazy_alias_resolves_when_research_is_mounted() -> None:
    code = MOUNT_RESEARCH + (
        "import sys\n"
        "import tileinfer\n"
        "assert 'tileinfer.attention' not in sys.modules\n"
        "cls = tileinfer.BatchAttention\n"
        "assert 'tileinfer.attention' in sys.modules\n"
        "assert cls.__name__ == 'BatchAttention'\n"
        "print('resolved')\n"
    )
    proc = _run(code, with_research=True)
    assert proc.returncode == 0, proc.stderr
    assert "resolved" in proc.stdout
