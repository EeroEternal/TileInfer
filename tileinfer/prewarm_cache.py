"""Prewarm cache bookkeeping: content keys, cache roots, markers, startup verification.

Borrowed from DeepJIT's compile-cache practice, scaled to TileInfer's needs:

* a cache root is probed with a bounded I/O timeout and disabled after repeated failures, so a
  hung network filesystem falls back to the next root instead of blocking a boot;
* a compiled kernel is recorded under a content key (spec + source generation), so a source
  change cannot silently reuse an old object;
* verification is marker-based and read-only: the deploy/doctor step can prove the expected
  variants were prewarmed into this root before a server starts.

The module is engine-free and stdlib-only.  It knows nothing about TileLang's internal cache
layout; the marker is TileInfer's own receipt that a given spec was compiled here.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DEFAULT_INDEX = ".tileinfer-prebuilt.json"
DEFAULT_MARKERS = ".tileinfer/markers"
ROOTS_ENV = "TILEINFER_CACHE_ROOTS"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def kernel_key(*parts: Any, generation: str = "") -> str:
    blob = json.dumps(
        {"parts": list(parts), "generation": generation},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode()
    return _sha256(blob)[:32]


def source_generation(paths: Iterable[os.PathLike[str] | str]) -> str:
    """Hash file contents (and relative names) so a source edit invalidates old markers."""
    digest = hashlib.sha256()
    for raw in sorted(pathlib.Path(p) for p in paths):
        if raw.is_file():
            digest.update(raw.name.encode())
            digest.update(raw.read_bytes())
        elif raw.is_dir():
            for path in sorted(raw.rglob("*")):
                if path.is_file() and path.suffix in {".py", ".asc", ".h", ".cuh", ".cpp"}:
                    digest.update(str(path.relative_to(raw)).encode())
                    digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


class CacheRoot:
    def __init__(self, path: os.PathLike[str] | str, *, timeout: float = 2.0, max_failures: int = 3) -> None:
        self.path = pathlib.Path(path)
        self.timeout = timeout
        self.max_failures = max_failures
        self.failures = 0
        self.reason = ""

    @property
    def enabled(self) -> bool:
        return self.failures < self.max_failures

    def probe(self) -> bool:
        if not self.enabled:
            return False
        outcome: Dict[str, Any] = {}

        def work() -> None:
            try:
                self.path.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    dir=self.path, prefix=".tileinfer-probe-", delete=True
                ) as handle:
                    handle.write(b"ok")
                    handle.flush()
                    handle.seek(0)
                    outcome["ok"] = handle.read() == b"ok"
            except Exception as exc:  # noqa: BLE001 - a probe reports, never raises
                outcome["error"] = f"{type(exc).__name__}: {exc}"

        thread = threading.Thread(target=work, name="tileinfer-cache-probe", daemon=True)
        thread.start()
        thread.join(self.timeout)
        if thread.is_alive():
            self.failures += 1
            self.reason = f"probe timed out after {self.timeout:.1f}s"
            return False
        if outcome.get("ok"):
            self.failures = 0
            self.reason = ""
            return True
        self.failures += 1
        self.reason = str(outcome.get("error") or "probe failed")
        return False


class CacheRootSet:
    def __init__(self, roots: Sequence[os.PathLike[str] | str], **kwargs: Any) -> None:
        self.roots = [CacheRoot(root, **kwargs) for root in roots]

    @classmethod
    def from_env(
        cls,
        primary: Optional[os.PathLike[str] | str] = None,
        *,
        timeout: float = 2.0,
        max_failures: int = 3,
    ) -> "CacheRootSet":
        ordered: List[str] = []
        if primary:
            ordered.append(str(primary))
        env = os.environ.get("TILELANG_CACHE_DIR", "").strip()
        if env:
            ordered.append(env)
        extra = os.environ.get(ROOTS_ENV, "")
        for part in extra.replace(";", os.pathsep).split(os.pathsep):
            part = part.strip()
            if part:
                ordered.append(part)
        seen: set[str] = set()
        unique = []
        for path in ordered:
            if path not in seen:
                seen.add(path)
                unique.append(path)
        return cls(unique, timeout=timeout, max_failures=max_failures)

    def select(self) -> Optional[pathlib.Path]:
        for root in self.roots:
            if root.probe():
                return root.path
        return None

    def describe(self) -> List[Dict[str, Any]]:
        return [
            {
                "path": str(root.path),
                "enabled": root.enabled,
                "failures": root.failures,
                "reason": root.reason,
            }
            for root in self.roots
        ]


class CacheIndex:
    def __init__(
        self,
        root: os.PathLike[str] | str,
        *,
        index_name: str = DEFAULT_INDEX,
        markers: str = DEFAULT_MARKERS,
    ) -> None:
        self.root = pathlib.Path(root)
        self.index_path = self.root / index_name
        self.marker_dir = self.root / markers

    def _atomic_json(self, path: pathlib.Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def load(self) -> Dict[str, Any]:
        try:
            with open(self.index_path, encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except Exception:
            return {}

    def marker_path(self, key: str) -> pathlib.Path:
        return self.marker_dir / f"{key}.json"

    def has(self, key: str) -> bool:
        return self.marker_path(key).is_file()

    def record(self, key: str, spec: Any, *, generation: str = "", extra: Optional[Mapping[str, Any]] = None) -> None:
        payload = {
            "key": key,
            "spec": spec,
            "generation": generation,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if extra:
            payload.update(dict(extra))
        self._atomic_json(self.marker_path(key), payload)
        index = self.load()
        entries = dict(index.get("entries", {}))
        entries[key] = {
            "marker": str(self.marker_path(key).relative_to(self.root)),
            "spec": spec,
            "generation": generation,
        }
        index.update(
            {
                "schema": 1,
                "generation": generation,
                "root": str(self.root),
                "entries": entries,
            }
        )
        self._atomic_json(self.index_path, index)

    def verify(self, keys: Iterable[str]) -> List[str]:
        return [key for key in keys if not self.has(key)]

    def write_manifest(
        self, destination: os.PathLike[str] | str, payload: Mapping[str, Any]
    ) -> pathlib.Path:
        path = pathlib.Path(destination)
        self._atomic_json(path, payload)
        return path


__all__ = [
    "CacheIndex",
    "CacheRoot",
    "CacheRootSet",
    "DEFAULT_INDEX",
    "DEFAULT_MARKERS",
    "ROOTS_ENV",
    "kernel_key",
    "source_generation",
]
