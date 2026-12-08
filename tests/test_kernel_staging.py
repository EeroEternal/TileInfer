"""Concurrency tests for generated-kernel staging (the 3/4-ranks bug).

The bug: both generated kernels were written to a **fixed** ``/tmp`` path.  Two TP ranks are two
processes, and one rank could rewrite the file between the other rank's ``exec_module`` and
triton's ``inspect.getsource``, so that rank fell back to the vendor path with

``ValueError: @jit functions should be defined in a Python file``

A single-process test cannot see that, so these tests use real subprocesses (the weakest possible
model of "two ranks") as well as threads (which catch the in-process variant: same directory,
concurrent builds).
"""

from __future__ import annotations

import concurrent.futures as futures
import subprocess
import sys
import textwrap

import pytest

from tileinfer.providers.capability import _kernel_file, gbsa_store

#: A tiny valid kernel body; the point is triton's ``getsource``, not the math.
_SRC = '''import triton
import triton.language as tl


@triton.jit
def _staged_probe(x_ptr, n):
    i = tl.program_id(0)
    if i < n:
        tl.store(x_ptr + i, tl.load(x_ptr + i) + 1.0)
'''


def test_each_build_gets_its_own_file() -> None:
    _kernel_file.reset_for_tests()
    a = _kernel_file.materialise("probe", _SRC)
    b = _kernel_file.materialise("probe", _SRC)
    assert a != b, "two builds of the same kernel must not share a path"
    assert a.parent == b.parent == _kernel_file.staging_dir()


def test_the_staging_dir_is_per_process() -> None:
    _kernel_file.reset_for_tests()
    mine = _kernel_file.staging_dir()
    assert str(__import__("os").getpid()) in mine.name
    # a *different* process must resolve a different directory
    other = subprocess.run(
        [sys.executable, "-c",
         "from tileinfer.providers.capability import _kernel_file as k; print(k.staging_dir())"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()[-1]
    assert other != str(mine)


def test_threads_building_both_kernels_concurrently_all_succeed() -> None:
    """Eight concurrent builds: every one must import and jit without touching a shared file."""

    def build(i: int) -> str:
        if i % 2:
            kernel = gbsa_store.paired_kernel()
            return f"store:{type(kernel).__name__}"
        module = _kernel_file.load_module("thread_probe", _SRC)
        return f"probe:{callable(module._staged_probe)}"

    gbsa_store.reset_for_tests() if hasattr(gbsa_store, "reset_for_tests") else None
    with futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(build, range(8)))
    assert len(results) == 8
    assert all(r.endswith("True") or r.startswith("store:JITFunction") for r in results), results


def test_two_processes_build_the_same_kernels_at_the_same_time() -> None:
    """The actual failure mode: two ranks start together and build the same kernel."""
    code = textwrap.dedent(
        """
        import sys
        from tileinfer.providers.capability import gbsa_store, _kernel_file
        from tileinfer.providers.capability.gbsa_qsa import build_g2_kernel

        for _ in range(20):                       # widen the window on purpose
            k = gbsa_store.paired_kernel()
            m = _kernel_file.load_module("rank_probe", k_source)
        print("OK", k_source is not None)
        """
    ).replace("k_source", repr(_SRC))
    procs = [
        subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
        for _ in range(4)
    ]
    outs = [(p.wait(timeout=180), p.stdout.read(), p.stderr.read()) for p in procs]
    for code_out, out, err in outs:
        assert code_out == 0, f"rank failed: rc={code_out}\n{err[-2000:]}"
        assert "OK True" in out, out


def test_a_stale_fixed_path_is_not_used_any_more() -> None:
    """Regression guard: the old fixed paths must not come back."""
    import inspect

    from tileinfer.providers.capability import gbsa_qsa

    # the old code *constructed* the path; the docstrings are allowed to name it (they explain
    # the bug), so the guard looks for construction, not for the string in a comment
    for module in (gbsa_store, gbsa_qsa):
        source = inspect.getsource(module)
        assert 'Path("/tmp' not in source and "Path('/tmp" not in source
    assert "_kernel_file.load_module" in inspect.getsource(gbsa_store)
    assert "_kernel_file.load_module" in inspect.getsource(gbsa_qsa)


@pytest.mark.parametrize("name", ["gbsa_store_pair", "p2_g2_compress"])
def test_the_module_table_gets_a_unique_entry(name: str) -> None:
    a = _kernel_file.load_module(name, _SRC)
    b = _kernel_file.load_module(name, _SRC)
    assert a is not b
    assert a.__name__ != b.__name__
    assert sys.modules[a.__name__] is a
