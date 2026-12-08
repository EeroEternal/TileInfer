"""Materialise generated ``triton.jit`` kernels into a **process-private** file.

``triton.jit`` needs the function to live in a real Python file (it goes back to
``inspect.getsource`` on every new specialisation).  Generated kernels - the GBSA compressed-grid
compress and the merged store pair - therefore have to be written somewhere and imported.

Writing them to a fixed ``/tmp/<name>.py`` is not safe under tensor parallelism: two TP ranks are
two independent processes, and one rank can overwrite the file *between* the other rank's
``exec_module`` and triton's ``getsource``.  The visible symptom is

``ValueError: @jit functions should be defined in a Python file``

raised inside ``triton.jit``, which lands the whole feature in the vendor fallback on that rank
only - 3/4 processes installed, the fourth silently on the vendor store path.  A single-process
test never sees it, which is why this module exists.

Layout::

    /tmp/tileinfer_kernels_<pid>_<rand>/<name>.py     one directory per process
    <name> includes a uuid4 suffix                     one file per build

The directory is removed at interpreter exit (``atexit``).  Deleting it earlier would be wrong:
triton reads the source again for every new signature it specialises, so the file must live as
long as the process might launch that kernel.  At exit nothing compiles any more, and a crashed
process leaves the same empty directory behind as any other tmp file - it is small, and the pid
in the name makes stale ones obvious.
"""

from __future__ import annotations

import atexit
import importlib.util
import pathlib
import shutil
import sys
import tempfile
import uuid
from typing import Dict, Optional

_DIR: Optional[pathlib.Path] = None
#: ``name -> path`` for the paths this process wrote (diagnostics / tests read it).
WRITTEN: Dict[str, pathlib.Path] = {}


def staging_dir() -> pathlib.Path:
    """The process-private directory, created on first use."""
    global _DIR
    if _DIR is None:
        _DIR = pathlib.Path(tempfile.mkdtemp(prefix=f"tileinfer_kernels_{pathlib.os.getpid()}_"))
        atexit.register(_cleanup, _DIR)
    return _DIR


def _cleanup(path: pathlib.Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def materialise(name: str, source: str) -> pathlib.Path:
    """Write ``source`` to a fresh file in this process's directory and return the path.

    The *file name* carries a uuid, not just the directory: a single process can build the same
    kernel twice (two model instances, a re-install), and one build must never be able to change
    the file another build is about to import.
    """
    path = staging_dir() / f"{name}_{uuid.uuid4().hex[:8]}.py"
    path.write_text(source, encoding="utf-8")
    WRITTEN[f"{name}:{path.name}"] = path
    return path


def load_module(name: str, source: str):
    """Materialise ``source`` and import it as module ``name`` (unique per build)."""
    path = materialise(name, source)
    module_name = f"{name}_{path.stem.rsplit('_', 1)[-1]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot build an import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def reset_for_tests() -> None:
    """Forget the directory (tests only; the directory itself is left for ``atexit``)."""
    global _DIR
    _DIR = None
    WRITTEN.clear()


__all__ = ["WRITTEN", "load_module", "materialise", "reset_for_tests", "staging_dir"]
