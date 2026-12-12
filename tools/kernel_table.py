#!/usr/bin/env python3
"""Offline kernel-level performance table from one msprof ``op_summary`` CSV.

No service, no device, no allocation: it reads the CSV that ``msprof --export=on`` already
wrote and nothing else.  One row per kernel name, sorted by total device time.

    python tools/kernel_table.py --trace .work/qwen4/profile/raw/1210_085155 --rank 0 \\
        --top 30 --json out.json

Why a separate tool instead of ``tools/budget_report.py``/``r49_analyze.py``: those two
answer "which *budget bucket* owns the step" and read the R42 npz caches.  This one answers
"which *kernel* costs the time, and is it bandwidth, math, occupancy or launch bound" and
reads a single CSV whose columns are the ones the profiler actually exported.  They are
complementary; neither subsumes the other.

Units and denominators -- three, and they are never mixed:

* ``kernel 内占比`` -- ``total_ms / Σ(all rows on this rank)``.  This is the denominator the
  table is contractually about.
* ``占墙钟`` -- ``total_ms / (max(start+dur) - min(start))`` of the same rank.  A *different*
  number; a kernel can be 17% of kernel time and 16% of wall.
* ``空转`` -- ``1 - |union of [start, start+dur)| / wall``.  Same definition as
  ``.work/qwen4/design/raw/r68_idle.py`` (union of every task interval, gaps are what is
  left), recomputed here because that script loads the R42 npz cache by fixed path.

Two ranks must NEVER be summed: with TP=2 the two rows are two devices doing the same work,
so adding them double counts.  ``--rank`` selects one; the default is 0.

Attribution (ours|vendor) is evidence, not a guess.  A name is *ours* only when
``tileinfer/`` declares that kernel (``def <name>`` or a generated-source ``"def <name>("``);
it is *vendor* when a vendor tree declares it, or when an op-library descriptor ships it
(``REG_OP(<name>)`` in torch_npu, ``"<name>":`` in a vendor ``ops-info.json``).  Anything
else is ``unknown`` and the report says which roots were searched.

Duplicate rows -- msprof writes the *same* collective twice (an AICPU launch row plus a
COMMUNICATION row), and for one rank the two rows are byte-identical in ``(start, dur)``
(verified on mon_1210_183313 rank0: 20736/20736 exact).  ``Σ dur`` therefore counts those
collectives twice and overstates the busiest kernel.  Every row carries three time bases:
* ``ms`` -- ``Σ dur`` (``total_ms``).  **Unchanged default**, so historical notes stay
  comparable, and the table still sorts by it.
* ``dedup_ms`` -- ``Σ dur`` over the *first* occurrence of each ``(kernel, start, dur)`` key,
  where ``kernel`` is the **displayed** name (after ``HCCL_VARIANT`` merging) -- i.e. exactly
  the key the table sums over, so a launch row and its duplicated ``_N/A_`` row collapse.
  Equal to ``total_ms`` when there are no duplicate rows (asserted by ``--selftest``).
* ``union_ms`` -- ``|∪[start, start+dur)|`` for that kernel name (meta only, not a table
  column).  ``Σ dur`` over concurrent tasks has no physical meaning; the union is the time
  the name actually occupied, which is what a wall-clock argument needs.

``--dedup`` switches the whole time basis to ``dedup_ms`` (sort + displayed ``ms`` + shares);
``--selftest`` runs the synthetic cases, including the epoch-scale one below.

Numerical trap, does not show up in tests with small timestamps: ``Task Start Time(us)``
sits at ~1.8e15 us, where the float64 ulp is 0.25 us.  ``Σ(end - start)`` over such values
cancels catastrophically (a real run printed a *negative* union of -7.7e16 ms), so every
interval op here subtracts ONE base (the file's ``min(start)``) before any arithmetic.  Two
independent sweeps that each subtract their own minimum land on different origins: that
mismatch turned ``|H ∩ C| = 637.5 ms`` into 772.9 ms on this trace.  Hence ``base`` is an
explicit argument, never recomputed inside a sweep.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:  # optional: the union sweep is O(n log n) and wants vectorisation at 750k rows
    import numpy as _np
except ImportError:  # pragma: no cover - only on a numpy-less host, which is not our venv
    _np = None

ROOT = Path(__file__).resolve().parents[1]

#: Cold-state measured peaks (docs/notes/kernel-design-and-env.md, R42 HBM cold run).
PEAK_TFLOPS = 371.71
PEAK_BW_TBPS = 1.22

#: dtype token -> bytes per element.  ``DT_`` prefix is stripped before lookup.
DT_BYTES = {
    "BF16": 2, "BFLOAT16": 2, "FLOAT16": 2, "FP16": 2, "HALF": 2,
    "FLOAT": 4, "FP32": 4, "FLOAT32": 4, "DOUBLE": 8, "FP64": 8,
    "INT8": 1, "UINT8": 1, "BOOL": 1, "UINT1": 1, "INT4": 1,
    "INT16": 2, "UINT16": 2, "INT32": 4, "UINT32": 4,
    "INT64": 8, "UINT64": 8, "COMPLEX64": 8,
    "HIFLOAT8": 1, "FLOAT8": 1, "FLOAT8_E4M3": 1, "FLOAT8_E5M2": 1,
}

#: Guard against pointer addresses that the profiler writes into a shape slot.
SHAPE_DIM_MAX = 2e6
TENSOR_ELEMS_MAX = 2 ** 32

PIPE_COLS = (
    "aic_mac_ratio", "aic_mte1_ratio", "aic_mte2_ratio", "aic_mte3_ratio",
    "aic_fixpipe_ratio", "aic_scalar_ratio",
    "aiv_vec_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio", "aiv_scalar_ratio",
)

#: ``hcom_allReduce_AicpuKernel_503_31758_374`` is one launch of one kernel; the trailing
#: integers are an op hash and a sequence id, unique per call.  Collapsing them recovers the
#: kernel name instead of producing 32k one-call rows.
#
#: The same suffix carries ``N/A`` in the hash slot when the profiler does not know it, and that
#: form did not match: the 18:33 trace of 2026-12-10 recorded **20 736**
#: ``HcclLaunchAicpuKernel_N/A_*`` one-call rows (673.6 ms, Task Type COMMUNICATION) beside the
#: 21 580 ``HcclLaunchAicpuKernel`` rows (718.9 ms, AI_CPU).  Left unmerged they stayed 20 736
#: separate kernels and the top-40 coverage fell 96.9 % -> 83.9 %, halving the busiest kernel's
#: reported time.  ``N/A`` is one token in the same slot, so it belongs in the pattern.
HCCL_VARIANT = re.compile(r"^(hcom_[A-Za-z_]+?|Hccl[A-Za-z]+?)(?:_(?:N/A|\d+))+$")

GEMM_HINTS = ("matmul", "gemm", "mm_", "bmm", "addmm", "linear")
GROUPED_HINTS = ("groupedmatmul", "grouped_matmul", "gmm")


# --------------------------------------------------------------------------- #
# CSV discovery and field parsing
# --------------------------------------------------------------------------- #
def find_csv(trace: Path, rank: int, explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    pattern = str(trace / "**" / "mindstudio_profiler_output" / "op_summary_*.csv")
    cands = sorted(glob.glob(pattern, recursive=True))
    if not cands:
        raise SystemExit(f"no op_summary_*.csv under {trace} (run msprof --export=on first)")
    ranked = []
    for c in cands:
        # .../<rank dir>/PROF_*/mindstudio_profiler_output/op_summary_*.csv
        parts = Path(c).parts
        tag = ""
        for part in reversed(parts[:-1]):
            if re.search(r"rank\d+_", part):
                tag = part
                break
        ranked.append((f"rank{rank}_" not in tag, c))
    ranked.sort()
    if ranked[0][0]:
        raise SystemExit(
            f"rank{rank} has no exported CSV ({len(cands)} CSV(s) found, all other ranks).\n"
            f"Export it first: msprof --export=on --output=<PROF dir>  "
            f"(see the task note: never sum two ranks' kernel time).")
    return Path(ranked[0][1]).resolve()


def fnum(raw: Any) -> Optional[float]:
    """Float or None -- 'N/A', '', 'nan' and junk all become None, never 0.0."""
    if raw is None:
        return None
    s = str(raw).strip().strip('"')
    if not s or s.upper() in ("N/A", "NA", "NAN", "NONE"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_tensors(raw: Any) -> Optional[List[List[float]]]:
    """'a,b;c,d,e' -> [[a,b],[c,d,e]]; empty slots dropped.  None when unparsable."""
    s = "" if raw is None else str(raw).strip().strip('"')
    if not s or s.upper() in ("N/A", "NA"):
        return None
    out: List[List[float]] = []
    for part in s.split(";"):
        part = part.strip().strip('"')
        if not part:
            continue
        dims: List[float] = []
        for tok in part.replace(",", " ").split():
            try:
                v = float(tok)
            except ValueError:
                return None
            if v < 0:
                return None
            dims.append(v)
        if dims:
            out.append(dims)
    return out or None


def parse_dtypes(raw: Any) -> List[str]:
    s = "" if raw is None else str(raw).strip().strip('"')
    if not s or s.upper() in ("N/A", "NA"):
        return []
    out = []
    for part in s.split(";"):
        tok = part.strip().strip('"').upper()
        if tok.startswith("DT_"):
            tok = tok[3:]
        out.append(tok)
    return out


def _slots(shape_raw: Any, dtype_raw: Any) -> Optional[List[Tuple[List[float], str]]]:
    """Pair shape slots with dtype slots; empty shape slots are 'no tensor' and dropped."""
    s = "" if shape_raw is None else str(shape_raw).strip().strip('"')
    if not s or s.upper() in ("N/A", "NA"):
        return None
    dts = parse_dtypes(dtype_raw)
    slots: List[Tuple[List[float], str]] = []
    for i, part in enumerate(s.split(";")):
        part = part.strip().strip('"')
        if not part:
            continue
        dims = []
        for tok in part.replace(",", " ").split():
            try:
                v = float(tok)
            except ValueError:
                return None
            if v < 0:
                return None
            dims.append(v)
        if not dims:
            continue
        dt = dts[i] if i < len(dts) else ""
        slots.append((dims, dt))
    return slots or None


def row_bytes(row: Dict[str, Any]) -> Tuple[Optional[float], str]:
    """Read+write bytes implied by the shapes the CSV recorded for THIS task.

    Formula: ``Σ_tensors numel(dims) × sizeof(dtype)`` over every input **and** output
    tensor -- both directions count, which is the contract's "同尺" requirement (§2.1).

    All-or-nothing: if any listed tensor has an undefined/unknown dtype, a pointer-sized
    dim, or an absurd element count, the whole row is ``n/a``.  A partial sum would silently
    understate traffic and turn a bandwidth-bound verdict into a false negative.
    """
    total = 0.0
    seen = 0
    for shape_key, dtype_key in (("Input Shapes", "Input Data Types"),
                                 ("Output Shapes", "Output Data Types")):
        slots = _slots(row.get(shape_key), row.get(dtype_key))
        if slots is None:
            continue
        for dims, dt in slots:
            size = DT_BYTES.get(dt)
            if size is None:
                return None, f"{dtype_key.split()[0].lower()} dtype {dt or 'empty'} unknown"
            n = 1.0
            for d in dims:
                if d > SHAPE_DIM_MAX:
                    return None, "shape slot looks like a pointer address"
                n *= d
            if n > TENSOR_ELEMS_MAX:
                return None, "tensor element count implausible"
            total += n * float(size)
            seen += 1
    if seen == 0 or total <= 0:
        return None, "no tensor shapes recorded (graph-replay task)"
    return total, ""


def row_flops(row: Dict[str, Any]) -> Tuple[Optional[float], str]:
    """GEMM-only FLOPs (2·M·N·K), otherwise ``n/a``.  Attention / fused / comm: n/a.

    Dense matmul: ``in0=[M,K]``, ``in1=[K,N]`` -> ``2·M·N·K`` (multiply and add each count
    once, i.e. one fused multiply-add = 2 FLOPs).
    Grouped matmul (MoE): ``in0=[M,K]``, ``in1=[E,K,N]`` -> ``2·M·K·N``; the per-expert split
    of M is irrelevant to the total because ``Σ_e M_e = M``.  Quantised weights do not change
    the MAC count, so the same formula holds for the int8 variants.
    Anything whose shape does not match those forms is n/a -- no inference, no fallback.
    """
    name = str(row.get("Op Name") or "")
    low = name.lower()
    grouped = any(h in low for h in GROUPED_HINTS)
    if not grouped and not any(h in low for h in GEMM_HINTS):
        return None, "not a GEMM/conv class"
    ins = _slots(row.get("Input Shapes"), row.get("Input Data Types"))
    outs = _slots(row.get("Output Shapes"), row.get("Output Data Types"))
    if not ins or not outs or len(ins) < 2:
        return None, "shapes not recorded"
    a, b = ins[0][0], ins[1][0]
    out = outs[0][0]
    if grouped:
        if len(a) != 2 or len(b) != 3:
            return None, "grouped shapes not [M,K]/[E,K,N]"
        m, k = a
        if b[1] == k:
            e, k2, n = b
        else:
            # Ascend layout: weight is [E,N,K]; N is the middle dim.
            e, n, k2 = b
        if k != k2:
            return None, "grouped K mismatch"
    else:
        if len(a) != 2 or len(b) != 2:
            return None, "matmul shapes not 2-D"
        m, k = a
        if b[1] == k:
            # Ascend layout: weight is [N,K] (transposed), which is what the CSV shows for
            # aclnnMatmul / aclnnMm.  N is dim 0.
            n, k2 = b[0], b[1]
        else:
            k2, n = b
        if k != k2:
            return None, "matmul K mismatch"
    if len(out) < 2 or out[-2] != m or out[-1] != n:
        return None, "output shape does not match M,N"
    return 2.0 * m * n * k, ""


def _pctile(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[idx]


# --------------------------------------------------------------------------- #
# Attribution: ours vs vendor
# --------------------------------------------------------------------------- #
@dataclass
class Decls:
    """Kernel-name declarations found on disk, with file:line evidence."""

    ours: Dict[str, List[str]] = field(default_factory=dict)
    vendor: Dict[str, List[str]] = field(default_factory=dict)
    vendor_roots: List[str] = field(default_factory=list)
    ours_roots: List[str] = field(default_factory=list)
    lib_dirs: List[str] = field(default_factory=list)
    lib_files: List[str] = field(default_factory=list)
    #: Names tileinfer re-uses verbatim for a *rewritten* vendor kernel; the trace cannot
    #: tell the two bodies apart, so they must come out ``unknown`` rather than vendor.
    reused: Dict[str, List[str]] = field(default_factory=dict)
    _lib_cache: Dict[str, List[str]] = field(default_factory=dict)
    _lib_near: Dict[str, List[str]] = field(default_factory=dict)


DEF_RE = re.compile(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", re.M)
#: ``src.replace("def <vendor_name>(", "def <ours_name>(")`` -- only the *replacement* is a
#: kernel this repo ships.  Capturing the pattern string too would claim the vendor kernel as
#: ours (that is exactly how ``_compress_qsa_groups_kernel`` would be mis-attributed).
GEN_RENAME_RE = re.compile(r'\.replace\(\s*"def\s+\w+\s*\([^"]*"\s*,\s*"def\s+([A-Za-z_]\w*)\s*\(',
                           re.S)
#: ``_KERNEL_NAME = "<vendor kernel>"`` -- tileinfer exec's a modified copy of the vendor
#: source and keeps the vendor's name (providers/capability/qwen4_step_prep.py).  The profile
#: name is then genuinely ambiguous.
REUSED_NAME_RE = re.compile(r'^_?KERNEL_NAME\s*=\s*["\']([A-Za-z_]\w*)["\']', re.M)


def _scan_py_root(root: Path, tag: str, into: Dict[str, List[str]], limit: int = 4000,
                  into_reused: Optional[Dict[str, List[str]]] = None) -> int:
    """Collect ``def <name>(`` declarations (and generated-source renames) under ``root``."""
    n = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            path = Path(dirpath) / fn
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for m in DEF_RE.finditer(text):
                into.setdefault(m.group(1), []).append(
                    f"{tag}:{path}:{text.count(chr(10), 0, m.start()) + 1}")
                n += 1
            for m in REUSED_NAME_RE.finditer(text):
                into_reused.setdefault(m.group(1), []).append(
                    f"{tag}:{path}:{text.count(chr(10), 0, m.start()) + 1} (reused name)")
            for m in GEN_RENAME_RE.finditer(text):
                into.setdefault(m.group(1), []).append(
                    f"{tag}:{path}:{text.count(chr(10), 0, m.start()) + 1} (generated)")
                n += 1
            if n > limit * 200:
                break
    return n


def autodetect_vendor_roots() -> List[Path]:
    """vllm / vllm-ascend / fla_npu / torch_npu trees this repo's venvs actually use."""
    roots: List[Path] = []
    patterns = [
        ".work/qwen4/venv/lib/python3.*/site-packages",
        ".venv_v3/lib/python3.*/site-packages",
        ".venv_native213/lib/python3.*/site-packages",
    ]
    seen: set = set()
    for pat in patterns:
        for site in sorted(glob.glob(str(ROOT / pat))):
            for pkg in ("vllm_ascend", "vllm", "fla_npu", "torch_npu"):
                p = Path(site) / pkg
                if p.is_dir() and str(p) not in seen:
                    seen.add(str(p))
                    roots.append(p)
    return roots


def build_decls(ours_root: Path, vendor_roots: Iterable[Path]) -> Decls:
    d = Decls(ours_roots=[str(ours_root)], vendor_roots=[str(p) for p in vendor_roots])
    _scan_py_root(ours_root, "tileinfer", d.ours, into_reused=d.reused)
    for root in vendor_roots:
        if root.is_dir():
            _scan_py_root(root, root.name, d.vendor)
            # op-library descriptors shipped inside the vendor package
            for extra in ("opp", "_cann_ops_custom"):
                sub = root / extra
                if sub.is_dir():
                    d.lib_dirs.append(str(sub))
    d.lib_files = _collect_lib_files(d.lib_dirs)
    return d


OP_LIB_GLOBS = (
    "**/*ops-info.json",
    "**/auto_generated_ge_raw_ops.py",
    "**/op_impl/**/*.py",
)


def _collect_lib_files(lib_dirs: Iterable[str]) -> List[str]:
    """Op-library descriptor files, deduped by basename (three venvs carry the same tree)."""
    seen: set = set()
    out: List[str] = []
    for lib in lib_dirs:
        for globpat in OP_LIB_GLOBS:
            for path in glob.glob(os.path.join(lib, globpat), recursive=True):
                key = os.path.basename(path)
                if key in seen:
                    continue
                seen.add(key)
                out.append(path)
    return out


_LIB_TEXT: Dict[str, str] = {}


def _lib_text(path: str, limit_bytes: int = 40_000_000) -> Optional[str]:
    if path in _LIB_TEXT:
        return _LIB_TEXT[path] or None
    try:
        if os.path.getsize(path) > limit_bytes:
            _LIB_TEXT[path] = ""
            return None
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        _LIB_TEXT[path] = ""
        return None
    _LIB_TEXT[path] = text
    return text


def _search_op_lib(files: Iterable[str], name: str) -> Tuple[List[str], List[str]]:
    """(exact hits as file:line, near names that merely contain the token)."""
    exact: List[str] = []
    near: List[str] = []
    pat = re.compile(r'(REG_OP\(\s*%s\s*\)|"%s"\s*:|tbe_register\.register_operator\(\s*"%s")'
                     % (re.escape(name), re.escape(name), re.escape(name)))
    near_pat = re.compile(r"[A-Za-z0-9_]*%s[A-Za-z0-9_]*" % re.escape(name))
    for path in files:
        text = _lib_text(path)
        if not text:
            continue
        m = pat.search(text)
        if m:
            exact.append(f"{path}:{text.count(chr(10), 0, m.start()) + 1}")
            continue
        if name in text:
            for cand in near_pat.findall(text):
                if cand != name and cand not in near:
                    near.append(cand)
            if len(near) >= 2:
                near = near[:2]
    return exact, near


def _root_label(path: str) -> str:
    """A short, stable label for a scan root: the package name (``vllm_ascend`` ...)."""
    return Path(path).name


def _labels(roots: Iterable[str]) -> List[str]:
    out: List[str] = []
    for r in roots:
        lab = _root_label(r)
        if lab not in out:
            out.append(lab)
    return out


def classify(name: str, d: Decls) -> Tuple[str, str]:
    """(owner, evidence).  owner ∈ {ours, vendor, unknown}.  Never guessed."""
    ours = d.ours.get(name)
    vendor = d.vendor.get(name)
    reused = d.reused.get(name)
    if ours and vendor:
        return "unknown", f"declared in both ours and vendor: {ours[0]} vs {vendor[0]}"
    if reused and (ours or vendor):
        return "unknown", (f"vendor 声明 {vendor[0] if vendor else ours[0]}，"
                           f"同时 tileinfer 复用同名（{reused[0]}）：发射的是哪一份无法从名字区分")
    if reused:
        return "unknown", f"tileinfer 复用同名 kernel：{reused[0]}"
    if ours:
        return "ours", ours[0]
    if vendor:
        return "vendor", vendor[0]
    # Library-prefix rules come before the descriptor search: they are decisive and cheap, and
    # with ``--no-merge-hccl`` there are 32k distinct ``hcom_*_<hash>_<seq>`` names, each of
    # which would otherwise trigger a 77-file regex scan.
    if name.startswith("aclnn"):
        return "vendor", ("CANN aclnn op lib (name form aclnn<Op>_<OpType>_<Class>); "
                          "tileinfer ships no aclnn/AscendC kernel")
    if name.startswith(("hcom_", "Hccl", "hccl")):
        return "vendor", "HCCL collective library"
    # No python declaration anywhere: ask the op-library descriptors.
    if name in d._lib_cache:
        hits, near_lib = d._lib_cache[name], d._lib_near.get(name, [])
    else:
        hits, near_lib = _search_op_lib(d.lib_files, name)
        d._lib_cache[name] = hits
        d._lib_near[name] = near_lib
    if hits:
        return "vendor", hits[0] + " (CANN custom-op descriptor)"
    near = [n for n in d.vendor if name and name in n and n != name][:2]
    tail = ("searched tileinfer/ + " + ", ".join(_labels(d.vendor_roots)) +
            " + op-lib descriptors ("
            f"{len(d.lib_files)} files): no exact declaration")
    for cand in (near_lib or near):
        tail += f"; 仅有前缀不同的 `{cand}`（不认作同名）"
        break
    return "unknown", tail


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def display_name(name: str, merge_hccl: bool) -> Tuple[str, bool]:
    if merge_hccl:
        m = HCCL_VARIANT.match(name)
        if m:
            return m.group(1), True
    return name, False


@dataclass
class Rec:
    name: str
    calls: int = 0
    total_us: float = 0.0
    max_us: float = 0.0
    dedup_us: float = 0.0        # Σ dur over the first occurrence of each (name,start,dur)
    dup_rows: int = 0            # rows whose (name,start,dur) key was already seen
    union_us: float = 0.0        # |∪[start,start+dur)| for this name, filled after the scan
    iv_s: array = field(default_factory=lambda: array("d"))  # starts, base-relative
    iv_e: array = field(default_factory=lambda: array("d"))  # ends,   base-relative
    bytes_sum: float = 0.0
    bytes_rows: int = 0
    flops_sum: float = 0.0
    flops_rows: int = 0
    pipe_w: Dict[str, float] = field(default_factory=dict)
    pipe_n: Dict[str, float] = field(default_factory=dict)
    task_types: set = field(default_factory=set)
    op_types: set = field(default_factory=set)
    raw_names: set = field(default_factory=set)
    block_num_sum: float = 0.0
    block_num_n: int = 0
    bytes_reasons: set = field(default_factory=set)
    flops_reasons: set = field(default_factory=set)
    durs: List[float] = field(default_factory=list)
    cube_util_w: float = 0.0
    cube_util_n: float = 0.0

    def dup_us(self) -> float:
        """us counted more than once because of identical (start, dur) rows."""
        return self.total_us - self.dedup_us


def aggregate(csv_path: Path, merge_hccl: bool = True) -> Dict[str, Any]:
    recs: Dict[str, Rec] = {}
    starts: List[float] = []
    ends: List[float] = []
    #: ``(kernel, start, dur)`` already seen, for the duplicate-row audit.  Rounded to
    #: 0.001 us so a CSV that prints ``1796898951778257.5`` and ``...57.50`` still matches.
    seen: Dict[Tuple[str, float, float], int] = {}
    rows = 0
    base: Optional[float] = None
    with csv_path.open(newline="", encoding="utf-8", errors="ignore") as fh:
        reader = csv.DictReader(fh)
        need = {"Op Name", "Task Duration(us)", "Task Start Time(us)"}
        missing = need - set(reader.fieldnames or ())
        if missing:
            raise SystemExit(f"CSV lacks column(s) {sorted(missing)}")
        for row in reader:
            dur = fnum(row.get("Task Duration(us)")) or 0.0
            start_raw = row.get("Task Start Time(us)")
            start = fnum(start_raw)
            if start is None:
                continue
            if base is None:
                base = start
            disp, _merged = display_name(str(row.get("Op Name") or "").strip(), merge_hccl)
            rec = recs.get(disp)
            if rec is None:
                rec = recs[disp] = Rec(name=disp)
            rec.calls += 1
            rec.total_us += dur
            rec.durs.append(dur)
            rec.max_us = max(rec.max_us, dur)
            # Duplicate-row audit: msprof writes one collective as two rows with identical
            # (start, dur); Σ dur counts it twice.  The first occurrence owns the time.
            key = (disp, round(start, 3), round(dur, 3))
            if key in seen:
                seen[key] += 1
                rec.dup_rows += 1
            else:
                seen[key] = 1
                rec.dedup_us += dur
            # ONE base for the whole file (see _union_us): never a per-name minimum.
            rec.iv_s.append(start - base)
            rec.iv_e.append(start - base + dur)
            rec.raw_names.add(str(row.get("Op Name") or "").strip())
            rec.task_types.add(str(row.get("Task Type") or "").strip())
            rec.op_types.add(str(row.get("OP Type") or "").strip())
            bnum = fnum(row.get("Block Num"))
            if bnum is not None:
                rec.block_num_sum += bnum
                rec.block_num_n += 1
            b, breason = row_bytes(row)
            if b is None:
                rec.bytes_reasons.add(breason)
            else:
                rec.bytes_sum += b
                rec.bytes_rows += 1
            fl, freason = row_flops(row)
            if fl is None:
                rec.flops_reasons.add(freason)
            else:
                rec.flops_sum += fl
                rec.flops_rows += 1
            cu = fnum(row.get("cube_utilization(%)"))
            if cu is not None:
                rec.cube_util_w += cu * dur
                rec.cube_util_n += dur
            for col in PIPE_COLS:
                v = fnum(row.get(col))
                if v is not None:
                    rec.pipe_w[col] = rec.pipe_w.get(col, 0.0) + v * dur
                    rec.pipe_n[col] = rec.pipe_n.get(col, 0.0) + dur
            starts.append(start)
            ends.append(start + dur)
            rows += 1

    wall_us = (max(ends) - min(starts)) if rows else 0.0
    idle_frac = _idle_fraction(starts, ends, wall_us)
    # Per-name occupancy.  intervals are already relative to ``base``, so 0.0 is the base
    # here; passing the raw huge timestamps instead would cancel (see _union_us).
    for rec in recs.values():
        rec.union_us = _union_us(rec.iv_s, rec.iv_e, 0.0)
        rec.iv_s = rec.iv_e = array("d")  # free 2 x 8 bytes/row before the caller sorts
    return {
        "csv": str(csv_path),
        "rows": rows,
        "recs": recs,
        "kernel_us": sum(r.total_us for r in recs.values()),
        "kernel_dedup_us": sum(r.dedup_us for r in recs.values()),
        "dup_rows": sum(r.dup_rows for r in recs.values()),
        "wall_us": wall_us,
        "t0_us": min(starts) if rows else 0.0,
        "union_base_us": base,
        "idle_frac": idle_frac,
    }


def _union_us(starts: Sequence[float], ends: Sequence[float], base: float) -> float:
    """``|∪[start, end)|`` in us.  Vectorised: sort once, then one ``maximum.accumulate``.

    ``base`` MUST be the same value for every sweep that will be compared or subtracted
    (``aggregate`` passes the file's ``min(start)``).  Timestamps are ~1.8e15 us where the
    float64 ulp is 0.25 us, so subtracting a *per-sweep* minimum puts two sweeps on
    different origins and silently corrupts any later intersection/subtraction.

    Length of the union: with ``a`` sorted and ``b = cummax(ends)``, a new component starts
    at every ``i`` with ``a[i] > b[i-1]``; the component's length is ``b[last] - a[first]``.
    """
    n = len(starts)
    if n == 0:
        return 0.0
    if n == 1:
        return float(ends[0] - starts[0])
    if _np is None:  # fallback: same result, one Python loop over sorted input
        order = sorted(range(n), key=lambda i: starts[i])
        total, cur_s, cur_e = 0.0, starts[order[0]], ends[order[0]]
        for i in order[1:]:
            s, e = starts[i], ends[i]
            if s > cur_e:
                total += cur_e - cur_s
                cur_s, cur_e = s, e
            elif e > cur_e:
                cur_e = e
        return total + (cur_e - cur_s)
    a = _np.asarray(starts, dtype=_np.float64) - base
    b = _np.asarray(ends, dtype=_np.float64) - base
    order = _np.argsort(a, kind="stable")
    a = a[order]
    b = _np.maximum.accumulate(b[order])
    new = _np.empty(n, dtype=bool)
    new[0] = True
    _np.greater(a[1:], b[:-1], out=new[1:])  # a[i] > b[i-1]  =>  a new component starts here
    first = _np.flatnonzero(new)
    last = _np.empty_like(first)
    last[:-1] = first[1:] - 1
    last[-1] = n - 1
    return float((b[last] - a[first]).sum())


def _idle_fraction(starts: List[float], ends: List[float], wall_us: float) -> Optional[float]:
    """``1 - |∪[start,end)| / wall`` over every task on this rank.

    Identical definition to ``r68_idle.py``'s union sweep: sort intervals, merge, subtract.
    Multiple streams overlap, so the union (not the sum) is what a wall-clock is covered by;
    ``Σdur / wall`` would report a fictitious >100% coverage.
    """
    if not starts or wall_us <= 0:
        return None
    order = sorted(zip(starts, ends))
    busy = 0.0
    cur_s, cur_e = order[0]
    for s, e in order[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    busy += cur_e - cur_s
    return max(0.0, 1.0 - busy / wall_us)


# --------------------------------------------------------------------------- #
# Verdicts
# --------------------------------------------------------------------------- #
def _pipe(rec: Rec, col: str) -> Optional[float]:
    den = rec.pipe_n.get(col, 0.0)
    if den <= 0:
        return None
    return rec.pipe_w[col] / den


#: MTE = data-movement pipes.  ``max`` over them is the busiest single mover, which is a
#: direct measurement of DMA pressure (not a proxy): mte1 L1<->L0, mte2 GM->on-chip,
#: mte3 on-chip->GM.
DMA_COLS = ("aic_mte1_ratio", "aic_mte2_ratio", "aic_mte3_ratio",
            "aiv_mte2_ratio", "aiv_mte3_ratio")


def dma_pct(rec: Rec) -> Optional[float]:
    vals = [v for v in (_pipe(rec, c) for c in DMA_COLS) if v is not None]
    return max(vals) if vals else None


def verdict(rec: Rec, flops_pct: Optional[float], bw_pct: Optional[float],
            mean_us: float) -> Tuple[str, str, Optional[float], str]:
    """(bottleneck, basis, headroom_ms, headroom basis).

    Ladder, in this order, each step quoting the number it used:

    R1 算力受限   -- FLOPs known: ≥60% of 371.71 TFLOPS **and** above the bandwidth share.
    R2 带宽受限   -- bytes known: ≥60% of 1.22 TB/s while math is <5%, or at most half the
                     bandwidth share (a capture that is 10x more memory than math bound).
    R-pipe        -- neither roofline is available/triggered: the busiest *measured* pipe
                     decides.  cube MAC or AIV vec ≥60% ⇒ 算力受限 (matrix / vector maths
                     saturated); a DMA (MTE) pipe ≥60% ⇒ 带宽受限.  Still a measurement, not
                     an estimate -- but it is a pipe-occupancy verdict, not a roofline one.
    R3 延迟受限   -- per-call <10 µs and nothing ≥60%: too short for throughput to be the
       (固定开销)     limit; launch/tail dominates.  A row with no pipe counter and no
                     derivable work at all (HCCL launch / collective, AICPU metadata) has
                     nothing to be throughput-bound *on* in this CSV, and its cost tracks
                     the call count, so it lands here too -- p50 is printed so a reader can
                     see how long "fixed" actually is.
    R4 占用受限   -- everything else: no resource is saturated but the kernel is long enough
                     that the short-kernel explanation fails, so parallelism/block shape is
                     the limit.
    """
    cube = _pct(_pipe(rec, "aic_mac_ratio"))
    dma = _pct(dma_pct(rec))
    vec = _pct(_pipe(rec, "aiv_vec_ratio"))
    pipes = {"cube": cube, "dma": dma, "vec": vec}
    measured = {k: v for k, v in pipes.items() if v is not None}
    top_name, top = (max(measured.items(), key=lambda kv: kv[1]) if measured else ("-", 0.0))
    control_plane = (not measured) and rec.bytes_rows == 0 and rec.flops_rows == 0
    p50 = _pctile(rec.durs, 0.50)
    pipe_str = "/".join(f"{k} {v:.1f}%" for k, v in measured.items()) or "无 pipe"

    def fmt(v: Optional[float]) -> str:
        return "n/a" if v is None else f"{v:.1f}%"

    # R1 -- roofline, compute
    if flops_pct is not None and flops_pct >= 60.0 and (bw_pct is None or flops_pct > bw_pct):
        return ("算力受限", f"R1: 算力{flops_pct:.1f}%≥60% 且 >带宽{fmt(bw_pct)}",
                *_headroom_ms(rec, "flops", flops_pct, bw_pct))
    # R2 -- roofline, bandwidth
    if bw_pct is not None and bw_pct >= 60.0 and (flops_pct is None or flops_pct < 5.0
                                                  or bw_pct >= 2.0 * flops_pct):
        cond = (f"算力{fmt(flops_pct)}<5%" if (flops_pct is None or flops_pct < 5.0)
                else f"算力{flops_pct:.1f}% ≤ 带宽{bw_pct:.1f}% 的一半")
        return ("带宽受限", f"R2: 带宽{bw_pct:.1f}%≥60% 且 {cond}",
                *_headroom_ms(rec, "bytes", flops_pct, bw_pct))
    # pipe fallback -- only when no roofline verdict fired
    if measured and top >= 60.0:
        if top_name == "dma":
            return ("带宽受限", f"R-pipe: 无峰值判据可用/未触发，{pipe_str}，最忙 dma {top:.1f}%≥60%",
                    *_headroom_ms(rec, None, flops_pct, bw_pct))
        return ("算力受限", f"R-pipe: 无峰值判据可用/未触发，{pipe_str}，最忙 {top_name} {top:.1f}%≥60%",
                *_headroom_ms(rec, None, flops_pct, bw_pct))
    # R3 -- fixed cost
    if control_plane:
        tts = "/".join(sorted(t for t in rec.task_types if t)) or "?"
        return ("延迟受限(固定开销)",
                f"R3: {tts}，CSV 无 pipe 也无 shapes ⇒ 无法算 byte/FLOP；"
                f"per-call mean {mean_us:.1f}µs / p50 {(p50 or 0.0):.1f}µs，成本随调用次数走",
                *_headroom_ms(rec, None, flops_pct, bw_pct))
    if mean_us < 10.0 and top < 60.0:
        return ("延迟受限(固定开销)",
                f"R3: per-call {mean_us:.1f}µs<10µs，{pipe_str} 均<60%",
                *_headroom_ms(rec, None, flops_pct, bw_pct))
    # R4 -- occupancy
    return ("占用受限",
            f"R4: 无 ≥60%（{pipe_str}，算力{fmt(flops_pct)}/带宽{fmt(bw_pct)}），"
            f"per-call {mean_us:.1f}µs≥10µs",
            *_headroom_ms(rec, None, flops_pct, bw_pct))


def _headroom_ms(rec: Rec, which: Optional[str], flops_pct: Optional[float],
                 bw_pct: Optional[float]) -> Tuple[Optional[float], str]:
    """Time that would remain if the *binding* peak were reached.

    ``t_floor = work / peak``, ``headroom = total_ms - t_floor``; ``which`` picks the peak
    (``flops`` = 371.71 TFLOPS, ``bytes`` = 1.22 TB/s).

    Only a row that was actually judged peak-bound gets a number.  For a row judged
    R3/R4/R-pipe, the difference to a peak it is *not* limited by is not a reachable
    improvement -- quoting it would say the 1.29 s fused ``TextGatedResidual`` has 1.05 s of
    headroom against the bandwidth peak while it is neither streaming nor math bound.  Those
    rows say ``n/a`` and name the reason; that is the same rule as "do not invent a ×1.3".
    """
    total_ms = rec.total_us / 1000.0
    if which == "flops" and rec.flops_rows and flops_pct is not None:
        floor_ms = (rec.flops_sum / (PEAK_TFLOPS * 1e12)) * 1000.0
        return max(0.0, total_ms - floor_ms), "相对算力峰值 371.71 TFLOPS"
    if which == "bytes" and rec.bytes_rows and bw_pct is not None:
        floor_ms = (rec.bytes_sum / (PEAK_BW_TBPS * 1e12)) * 1000.0
        return max(0.0, total_ms - floor_ms), "相对带宽峰值 1.22 TB/s"
    return None, "n/a：该行未判定为峰值受限（或无可算的 FLOPs/bytes），相对峰值的差不是可达改进量"


def make_rows(data: Dict[str, Any], decls: Decls) -> List[Dict[str, Any]]:
    recs: Dict[str, Rec] = data["recs"]
    kernel_us = data["kernel_us"] or 1.0
    wall_us = data["wall_us"] or 1.0
    out = []
    for rec in recs.values():
        mean_us = rec.total_us / rec.calls if rec.calls else 0.0
        bytes_ok = rec.bytes_rows == rec.calls and rec.calls > 0
        flops_ok = rec.flops_rows == rec.calls and rec.calls > 0
        bw_pct = flops_pct = None
        if bytes_ok and rec.total_us > 0:
            bw_pct = (rec.bytes_sum / (rec.total_us * 1e-6)) / (PEAK_BW_TBPS * 1e12) * 100.0
            if bw_pct > 100.0:
                # A task cannot stream more than the HBM peak.  When the shape-derived bytes
                # do, the shape list contains a paged/persistent tensor (KV cache blocks,
                # weight slots) that this launch does not actually stream; the number is then
                # not traffic and must not be reported as one.
                rec.bytes_reasons.add(
                    f"shape 派生字节数 = 峰值带宽的 {bw_pct:.0f}% > 100%：shape 含分页/persistent 张量")
                bytes_ok = False
                bw_pct = None
        if flops_ok and rec.total_us > 0:
            flops_pct = (rec.flops_sum / (rec.total_us * 1e-6)) / (PEAK_TFLOPS * 1e12) * 100.0
            if flops_pct > 100.0:
                rec.flops_reasons.add(
                    f"shape 派生 FLOPs = 峰值算力的 {flops_pct:.0f}% > 100%：shape 含容量/padding 维")
                flops_ok = False
                flops_pct = None
        kind, basis, headroom, hbasis = verdict(rec, flops_pct, bw_pct, mean_us)
        owner, evidence = classify(rec.name, decls)
        out.append({
            "kernel": rec.name,
            "owner": owner,
            "owner_evidence": evidence,
            "calls": rec.calls,
            "total_ms": rec.total_us / 1000.0,
            # Σ dur over the first occurrence of each (kernel,start,dur); == total_ms when
            # the trace has no duplicated rows (msprof's double-written collectives).
            "dedup_ms": rec.dedup_us / 1000.0,
            "dup_rows": rec.dup_rows,
            "dup_ratio": (rec.dup_us() / rec.total_us) if rec.total_us else 0.0,
            # |∪[start,start+dur)|: the time this name actually occupied.  Σ dur over
            # concurrent tasks is not a duration, so this is the number to quote when the
            # argument is about a wall-clock.
            "union_ms": rec.union_us / 1000.0,
            "share_kernel_pct": 100.0 * rec.total_us / kernel_us,
            "share_wall_pct": 100.0 * rec.total_us / wall_us,
            "mean_us": mean_us,
            "p50_us": _pctile(rec.durs, 0.50),
            "p90_us": _pctile(rec.durs, 0.90),
            "max_us": rec.max_us,
            "bytes": rec.bytes_sum if bytes_ok else None,
            "bytes_rows": rec.bytes_rows,
            "flops": rec.flops_sum if flops_ok else None,
            "flops_rows": rec.flops_rows,
            "bytes_reasons": sorted(r for r in rec.bytes_reasons if r),
            "flops_reasons": sorted(r for r in rec.flops_reasons if r),
            "bw_pct": bw_pct if bytes_ok else None,
            "flops_pct": flops_pct if flops_ok else None,
            "cube_pct": _pct(_pipe(rec, "aic_mac_ratio")),
            "dma_pct": _pct(dma_pct(rec)),
            "vec_pct": _pct(_pipe(rec, "aiv_vec_ratio")),
            "cube_util_csv_pct": (rec.cube_util_w / rec.cube_util_n) if rec.cube_util_n else None,
            "bottleneck": kind,
            "basis": basis,
            "headroom_ms": headroom,
            "headroom_basis": hbasis,
            "task_types": sorted(t for t in rec.task_types if t),
            "op_types": sorted(t for t in rec.op_types if t),
            "merged_variants": len(rec.raw_names),
            "block_num_mean": (rec.block_num_sum / rec.block_num_n) if rec.block_num_n else None,
        })
    out.sort(key=lambda r: -r["total_ms"])
    return out


def _pct(v: Optional[float]) -> Optional[float]:
    return None if v is None else 100.0 * v


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _fmt(v: Optional[float], spec: str = ".1f", suffix: str = "") -> str:
    return "n/a" if v is None else f"{v:{spec}}{suffix}"


def _fmt_bytes(b: Optional[float]) -> str:
    if b is None:
        return "n/a"
    for unit, div in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if b >= div:
            return f"{b / div:.2f} {unit}"
    return f"{b:.0f} B"


def _fmt_flops(f: Optional[float]) -> str:
    if f is None:
        return "n/a"
    for unit, div in (("TFLOP", 1e12), ("GFLOP", 1e9), ("MFLOP", 1e6), ("KFLOP", 1e3)):
        if f >= div:
            return f"{f / div:.2f} {unit}"
    return f"{f:.0f} FLOP"


def _short(ev: str) -> str:
    """Evidence path -> short form, so the table stays readable."""
    ev = str(ev).replace(str(ROOT) + "/", "")
    m = re.search(r"^(.*?/site-packages/)", ev)
    if m:
        ev = ev.replace(m.group(1), "<site>/")
    return ev.replace("|", "/")


def render_md(rows: List[Dict[str, Any]], data: Dict[str, Any], decls: Decls, top: int,
              rank: int, trace: str, csv_path: str, merge_hccl: bool) -> str:
    kernel_ms = data["kernel_us"] / 1000.0
    wall_ms = data["wall_us"] / 1000.0
    idle = data["idle_frac"]
    head = rows[:top] if top else rows
    covered = sum(r["total_ms"] for r in head)
    cov_pct = 100.0 * covered / kernel_ms if kernel_ms else 0.0

    owners: Dict[str, List[float]] = {}
    for r in rows:
        acc = owners.setdefault(r["owner"], [0.0, 0])
        acc[0] += r["total_ms"]
        acc[1] += 1

    lines: List[str] = []
    add = lines.append
    add("# Kernel 级性能表（20261210 trace，rank0，离线 CSV）")
    add("")
    add(f"- trace：`{trace}`，rank {rank}")
    add(f"- CSV：`{csv_path}`（{data['rows']} 行，{len(data['recs'])} 个 kernel 名"
        + ("，HCCL 变体已合并" if merge_hccl else "") + "）")
    add(f"- **该 rank 的 kernel 总时间：{kernel_ms:.1f} ms**（表内 `步骤内占比` 的分母）")
    add(f"- 墙钟窗口（首个 task start → 末个 task end）：{wall_ms:.1f} ms"
        f"（`占墙钟` 的分母；Σdur/墙钟 = {100.0 * kernel_ms / wall_ms:.1f}% —— "
        f"Σdur 与 union 不是一回事：{100.0 * (idle or 0.0):.1f}% 的墙钟没有任何 kernel，"
        f"同时多流重叠让 Σdur 与并集差出 "
        f"{100.0 * kernel_ms / wall_ms - 100.0 * (1 - (idle or 0.0)):.1f} 个百分点）")
    add(f"- 峰值口径：算力 **{PEAK_TFLOPS} TFLOPS**、带宽 **{PEAK_BW_TBPS} TB/s**（HBM 冷态实测）")
    add("- 实际用到的 CSV 列：`Op Name` / `OP Type` / `Task Type` / `Task Start Time(us)` / "
        "`Task Duration(us)` / `Block Num` / `Input Shapes` / `Input Data Types` / "
        "`Output Shapes` / `Output Data Types` / `aic_mac_ratio` / `aic_mte1_ratio` / "
        "`aic_mte2_ratio` / `aic_mte3_ratio` / `aiv_vec_ratio` / `aiv_mte2_ratio` / "
        "`aiv_mte3_ratio` / `cube_utilization(%)`（只进 JSON）")
    add("")
    add("## 表")
    add("")
    add("| # | kernel 名 | 归属 | calls | 总 ms | 步骤内占比 | 占墙钟 | FLOPs / bytes | 算力% / 带宽% | cube% | dma% | vec% | 瓶颈类型 | headroom (ms) | 判定依据 |")
    add("|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---|")
    for i, r in enumerate(head, 1):
        work = []
        if r["flops"] is not None:
            work.append(_fmt_flops(r["flops"]))
        if r["bytes"] is not None:
            work.append(_fmt_bytes(r["bytes"]))
        work_s = " / ".join(work) if work else "n/a"
        peak_s = []
        peak_s.append("n/a" if r["flops_pct"] is None else f"{r['flops_pct']:.1f}%")
        peak_s.append("n/a" if r["bw_pct"] is None else f"{r['bw_pct']:.1f}%")
        peak_str = " / ".join(peak_s)
        hr = ("n/a" if r["headroom_ms"] is None
              else f"{r['headroom_ms']:.1f} ({r['headroom_basis']})")
        add(f"| {i} | `{r['kernel']}` | {r['owner']} | {r['calls']} | {r['total_ms']:.1f} | "
            f"{r['share_kernel_pct']:.2f}% | {r['share_wall_pct']:.2f}% | {work_s} | {peak_str} | "
            f"{_fmt(r['cube_pct'])} | {_fmt(r['dma_pct'])} | {_fmt(r['vec_pct'])} | "
            f"{r['bottleneck']} | {hr} | {r['basis']} |")
    add("")
    add(f"- `覆盖率：前 {len(head)} 名占 kernel 总时间 {cov_pct:.2f}%`")
    if idle is not None:
        add(f"- `空转：墙钟中无 kernel 运行比例 {100.0 * idle:.2f}%`"
            f"（= 1 − |∪[start,start+dur)| / {wall_ms:.1f} ms；定义与 "
            f"`.work/qwen4/design/raw/r68_idle.py` 的 union sweep 相同。"
            f"`tools/budget_report.py` 读取的是 R42 的 npz 缓存（路径写死），"
            f"不能用于本 trace，故在 `tools/kernel_table.py` 内用同一 union 定义重算）")
    add("")
    add("**profiled 绝对值偏高约 30%，禁止逐核套用 ×1.3。** 下表每个数字都是 profiler 观测值，"
        "不是可外推的 steady-state 值；30% 是整窗偏差，按内核乘 1.3 会把误差当成物理量。")
    add("")
    add("归属汇总（同一分母）：")
    add("")
    add("| 归属 | kernel 数 | 总 ms | kernel 内占比 |")
    add("|---|---:|---:|---:|")
    for owner in ("ours", "vendor", "unknown"):
        if owner in owners:
            ms, n = owners[owner]
            add(f"| {owner} | {n} | {ms:.1f} | {100.0 * ms / kernel_ms:.1f}% |")
    add("")
    ours_names = [r["kernel"] for r in rows if r["owner"] == "ours"]
    if ours_names:
        add("本 trace 里跑到的 ours kernel：" + "、".join(f"`{n}`" for n in ours_names)
            + "。这些名字在 trace 里出现，本身就是本次采集走了 tileinfer 那条路径的证据。")
        add("")
    add("## 公式与假设")
    add("")
    add("1. **bytes（读+写）**：`Σ_tensors numel(dims) × sizeof(dtype)`，输入与输出都计。"
        "dtype 大小取自 CSV 的 `Input/Output Data Types`（`DT_` 前缀剥掉后查表）。"
        "**全有或全无**：只要有一个张量的 dtype 未定义/未知、某个 dim > 2e6（那是指针地址，不是维度）、"
        "或元素数 > 2^32，整行 bytes 记 `n/a`。不做部分求和——部分和会把带宽%压低，"
        "把带宽受限误判成别的类型。")
    add("2. **FLOPs**：仅 GEMM 类。稠密 `[M,K]×[K,N]` ⇒ `2·M·N·K`；grouped/MoE "
        "`[M,K]×[E,K,N]` ⇒ `2·M·K·N`（`Σ_e M_e = M`，与专家切分无关；int8 权重不改变 MAC 数）。"
        "输出形状必须与 M,N 对得上，否则 `n/a`。attention / fused / 通信 / elementwise 一律 `n/a`。")
    add("3. **算力峰值%** = `FLOPs / 总ms / 371.71 TFLOPS`；"
        "**带宽峰值%** = `bytes / 总ms / 1.22 TB/s`。两者都只用该 kernel 的全部 calls。")
    add("4. **cube% / dma% / vec%**：CSV 的 pipe 计数器按 duration 加权平均，"
        "`Σ(dur×ratio)/Σdur`，只统计该列有数值的行（`N/A` 行不参与分母）。"
        "`cube% = aic_mac_ratio`，`vec% = aiv_vec_ratio`，"
        "`dma% = max(aic_mte1_ratio, aic_mte2_ratio, aic_mte3_ratio, aiv_mte2_ratio, aiv_mte3_ratio)`"
        "（所有 MTE 搬运 pipe 里最忙的一条，是对 DMA 压力的直接测量，不是代理指标）。")
    n_hr = sum(1 for r in head if r["headroom_ms"] is not None)
    add("5. **headroom** = `总ms − work/峰值`，峰值取该行的**限制项**：算力受限用 371.71 TFLOPS，"
        "带宽受限用 1.22 TB/s。**只有判定为峰值受限的行才有这个数**"
        f"（表内 {n_hr}/{len(head)} 行）。R3/R4 行写 `n/a`：拿一条它并不受其限制的峰值去减，"
        "会得到「1.29 s 的 fused 算子还有 1.05 s 可达空间」这种假结论——那个算子既不是纯搬运、"
        "也不是纯算力受限，峰值的差不是可达改进量。这与「禁止逐核 ×1.3」是同一条纪律。")
    add("6. **calls / ms / 占比** 直接从 CSV 逐行累加；占比分母是该 rank 的 kernel 总时间"
        f"（{kernel_ms:.1f} ms），`占墙钟` 另算（分母 {wall_ms:.1f} ms）。**两者不可混用。**")
    add("")
    add("## 瓶颈判定（四选一，逐条给出数字）")
    add("")
    add("- **R1 算力受限**（roofline）：FLOPs 已知且 ≥60% 峰值算力，且高于带宽份额。")
    add("- **R2 带宽受限**（roofline）：bytes 已知且 ≥60% 峰值带宽，同时算力 <5%，"
        "或算力 ≤ 带宽份额的一半（差一个量级，说明就是搬运题）。")
    add("- **R-pipe**（两条 roofline 都不可用/未触发时的兜底，仍是实测列）："
        "cube MAC 或 AIV vec ≥60% ⇒ 算力受限（矩阵/向量数学饱和）；"
        "某条 MTE 搬运 pipe ≥60% ⇒ 带宽受限。判据是 pipe 占用，不是 roofline，表内用 `R-pipe:` 标出。")
    add("- **R3 延迟受限(固定开销)**：per-call < 10 µs 且所有占用 <60%（kernel 太短，"
        "吞吐不是限制，launch/tail 主导）；另外「无任何 pipe 计数器、且无 shapes 可推 work」的行"
        "（HCCL launch / 集合通信 / AICPU metadata）在这份 CSV 里没有可被吞吐限制的资源，"
        "成本随调用次数走，也归此类——表内同时给出 p50，读者可自行判断「固定」有多长。")
    add("- **R4 占用受限**：其余——没有任何资源到 60%，但 kernel 足够长，"
        "短 kernel 解释不成立，限制在并行度/block 形状。")
    add("")
    add("## 归属判定（ours / vendor，逐名给证据）")
    add("")
    add("规则（不猜）：")
    add("")
    add("1. `tileinfer/` 里声明了该 kernel 名（`def <name>(`，或 "
        "`src.replace(\"def <vendor>(\", \"def <ours>(\")` 里的**替换目标**）⇒ **ours**。"
        "只取替换目标、不取被替换的 vendor 名，否则会把 `_compress_qsa_groups_kernel` 误认成我们的；")
    add("2. vllm / vllm-ascend 里声明了（`def <name>(`）⇒ **vendor**；")
    add("3. 两边都没有声明，但 CANN 自定义算子的描述文件里出现（`REG_OP(<name>)` 或 "
        "`\"<name>\":` in `ops-info.json`）⇒ **vendor**（CANN 算子库实现）；")
    add("4. `aclnn*` 前缀 = CANN aclnn 算子库、`hcom_*`/`Hccl*` = HCCL 通信库；"
        "`tileinfer/` 只发 triton kernel，不发 AscendC/aclnn kernel，所以这两族是 vendor；")
    add("5. `tileinfer` 用 `_KERNEL_NAME = \"<name>\"` **复用** vendor 同名 kernel（改写 kernel 体但保留名字，"
        "见 `providers/capability/qwen4_step_prep.py`）⇒ 名字分不出发的是哪一份，记 **unknown**，不当 vendor；")
    add("6. 都不满足 ⇒ **unknown**，并列出搜索过的根目录与近似名（近似名不认作同名）。")
    add("")
    labels = _labels(decls.vendor_roots)
    add(f"搜索根：`tileinfer/`（ours）、{', '.join('`'+lab+'`' for lab in labels)}"
        f"（{len(decls.vendor_roots)} 个 venv 根，去重后 {len(labels)} 个包）"
        f"，以及其中的算子描述目录 {', '.join('`'+_root_label(r)+'`' for r in decls.lib_dirs) or '（无）'}"
        f"（共 {len(decls.lib_files)} 个描述文件）。")
    add("")
    add("归属 = **实现方**（谁写了这个 kernel 体），不是「谁调用了它」。一个 aclnn kernel 可能由"
        "我们的路径发起，它的实现方仍然是 CANN。")
    extra = [r for r in rows if r["owner"] == "unknown" and r not in head]
    if extra:
        add("")
        add("表外的 unknown：" + "、".join(
            f"`{r['kernel']}`（{r['total_ms']:.2f} ms，{_short(r['owner_evidence'])}）"
            for r in extra))
    add("")
    add("需要看证据的行（`ours` 全部 + `unknown` 全部；`vendor` 行按上面的规则批量判定，抽样列 3 条）：")
    add("")
    add("| kernel | 归属 | 证据 |")
    add("|---|---|---|")
    shown_vendor = 0
    for r in head:
        take = False
        if r["owner"] in ("ours", "unknown"):
            take = True
        elif r["owner"] == "vendor" and shown_vendor < 3 and not r["owner_evidence"].startswith(
                ("CANN aclnn", "HCCL")):
            take = True
            shown_vendor += 1
        if take:
            add(f"| `{r['kernel']}` | {r['owner']} | {_short(r['owner_evidence'])} |")
    add("")
    add("## 本轮为 n/a 的列（CSV 里确实没有 / 推不出来）")
    add("")
    na_flops = [r for r in head if r["flops"] is None]
    na_bytes = [r for r in head if r["bytes"] is None]
    add(f"- `FLOPs`：表内 {len(na_flops)}/{len(head)} 行 `n/a` —— 非 GEMM 类"
        f"（attention / fused / elementwise / 通信）不给 FLOPs。")
    add(f"- `bytes`：表内 {len(na_bytes)}/{len(head)} 行 `n/a`。原因三种，均已逐行记录："
        "（a）CSV 的 `Input/Output Shapes` = `N/A`（图内 replay 的 task 不落 shapes）；"
        "（b）shape 槽里是 1e9 量级的指针地址或 `DT_UNDEFINED` 占位；"
        "（c）按 shape 推出的字节数 **超过峰值带宽**（如 `CausalConv1d` 616%、"
        "`RecurrentGatedDeltaRule` 18110%），说明 shape 里含分页/persistent 张量，"
        "不是本次发射真正搬的流量——这种数字记 `n/a` 并写明原因，"
        "而不是把 18 倍峰值当成「带宽利用率」。**不做估算、不用代理量代替。**")
    add("- `cube% / dma% / vec%`：CSV 有 `aic_mac_ratio` / `aic_mte*_ratio` / `aiv_vec_ratio` 列，"
        "**本轮不是 n/a**，直接用了；`AI_CPU` 任务这些列为 `N/A`，表中显示 `n/a`。")
    add("- `headroom`：多数行 `n/a`，理由见「公式与假设 5」——只有峰值受限的行才有定义。")
    add("- `aic_total_cycles` / `aiv_total_cycles` / `aic_icache_miss_rate` / "
        "`aiv_icache_miss_rate` / `cube_utilization(%)`：本轮未用于任何结论"
        "（`cube_utilization(%)` 按 duration 加权后保留在 JSON 的 `cube_util_csv_pct` 字段，未进表）。")
    add("")
    add("## 复跑")
    add("")
    add("```")
    add(f"python tools/kernel_table.py --trace {trace} --rank {rank} --top {top} --json out.json")
    add("```")
    add("")
    add("`--no-merge-hccl` 保留 32k 个 `hcom_allReduce_AicpuKernel_<hash>_<seq>` 原始名；"
        "默认合并回 kernel 名（合并规则：去掉尾部 `_<数字>` 序列，见 `HCCL_VARIANT`）。")
    add("")
    add("**两个 rank 的 kernel 时间绝不相加**：TP=2 时两张卡在做同一份工作，相加是重复计数。"
        "本表只报 rank0；rank1 需要时单独出一张表（rank1 目录本轮尚未 `msprof --export`）。")
    add("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _contention(threshold: float = 0.5) -> dict:
    """Was the machine shared while this trace was captured?

    ``loadavg / nproc > threshold`` is the rule the notes already use; the number is recorded
    here so a table can never be quoted as a clean measurement without it.  This cannot see a
    *neighbour on another card* -- that needs ``npu-smi`` at capture time -- so the tool says
    what it can and no more.
    """
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        return {"available": False}
    nproc = os.cpu_count() or 1
    ratio = load1 / nproc
    return {
        "available": True,
        "load1": round(load1, 2),
        "load5": round(load5, 2),
        "load15": round(load15, 2),
        "nproc": nproc,
        "ratio": round(ratio, 2),
        "threshold": threshold,
        "contended": bool(ratio > threshold),
        "note": "loadavg is read NOW, not at capture time; only a capture-time npu-smi can "
        "prove a neighbour card was free",
    }


def _selftest() -> int:
    """Synthetic cases for the dedup + union math.  Returns 0 only if every assertion holds.

    (a) no duplicates         -> ``sum == dedup`` (dedup must not "fix" anything)
    (b) every row twice       -> ``sum == 2*union``, ``dedup == union``, ``dup_rows == n``
    (c) partial overlap only  -> ``dedup == sum`` (still no exact duplicate) but ``union < sum``
    (d) the same, at 1.8e15 us -> the union must stay *exact*; this is the float64
        cancellation guard, and (c) alone cannot catch it because small timestamps hide it.
    """
    import tempfile

    def run(rows: List[Tuple[str, float, float]]) -> Dict[str, Any]:
        d = Path(tempfile.mkdtemp(prefix="kt_selftest_"))
        p = d / "op_summary.csv"
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Op Name", "Task Start Time(us)", "Task Duration(us)"])
            for nm, s, u in rows:
                w.writerow([nm, repr(s), repr(u)])
        return aggregate(p)

    checks: List[Tuple[str, bool, str]] = []

    def check(label: str, ok: bool, detail: str) -> None:
        checks.append((label, bool(ok), detail))

    def near(a: float, b: float, tol: float = 1e-6) -> bool:
        return abs(a - b) <= tol

    # (a) three distinct tasks, two names
    d = run([("kA", 1000.0, 10.0), ("kA", 2000.0, 10.0), ("kB", 1500.0, 100.0)])
    a = d["recs"]["kA"]
    check("a/no-dup: rows==3", d["rows"] == 3, f"rows={d['rows']}")
    check("a/no-dup: dup_rows==0", d["dup_rows"] == 0, f"dup_rows={d['dup_rows']}")
    check("a/no-dup: sum==dedup (kA)", near(a.total_us, a.dedup_us),
          f"sum={a.total_us} dedup={a.dedup_us}")
    check("a/no-dup: sum==dedup (total)", near(d["kernel_us"], d["kernel_dedup_us"]),
          f"sum={d['kernel_us']} dedup={d['kernel_dedup_us']}")
    check("a/no-dup: union kA==20", near(a.union_us, 20.0), f"union={a.union_us}")

    # (b) two collectives, each written twice => sum == 2*|union|
    d = run([("kA", 1000.0, 10.0), ("kA", 1000.0, 10.0),
             ("kB", 3000.0, 5.0), ("kB", 3000.0, 5.0)])
    a, b = d["recs"]["kA"], d["recs"]["kB"]
    check("b/2x: dup_rows==2", d["dup_rows"] == 2, f"dup_rows={d['dup_rows']}")
    check("b/2x: sum==2*union (kA)", near(a.total_us, 2 * a.union_us),
          f"sum={a.total_us} union={a.union_us}")
    check("b/2x: dedup==union (kA)", near(a.dedup_us, a.union_us),
          f"dedup={a.dedup_us} union={a.union_us}")
    check("b/2x: sum==2*union (all)", near(d["kernel_us"], 2.0 * (a.union_us + b.union_us)),
          f"sum={d['kernel_us']} 2*union={2.0 * (a.union_us + b.union_us)}")

    # (c) overlapping but NOT duplicated: dedup must leave the sum alone
    d = run([("kA", 1000.0, 10.0), ("kA", 1005.0, 10.0)])
    a = d["recs"]["kA"]
    check("c/overlap: dup_rows==0", d["dup_rows"] == 0, f"dup_rows={d['dup_rows']}")
    check("c/overlap: sum==dedup", near(a.total_us, a.dedup_us),
          f"sum={a.total_us} dedup={a.dedup_us}")
    check("c/overlap: union==15 < sum", near(a.union_us, 15.0) and a.union_us < a.total_us,
          f"union={a.union_us} sum={a.total_us}")

    # (d) same overlap at the real epoch: 1.8e15 us, ulp 0.25 us
    epoch = 1796898951768582.5
    d = run([("kA", epoch + 1000.0, 10.0), ("kA", epoch + 1005.0, 10.0)])
    a = d["recs"]["kA"]
    check("d/epoch: union==15 exactly", near(a.union_us, 15.0),
          f"union={a.union_us!r} (cancellation would give 0 or a huge number)")
    check("d/epoch: sum==dedup", near(a.total_us, a.dedup_us),
          f"sum={a.total_us} dedup={a.dedup_us}")

    bad = [c for c in checks if not c[1]]
    for label, ok, detail in checks:
        print(f"  [{'ok' if ok else 'FAIL'}] {label:30} {detail}")
    print(f"[selftest] {len(checks) - len(bad)}/{len(checks)} passed"
          + ("" if not bad else f" -- {len(bad)} FAILED"))
    return 0 if not bad else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", default=None, help="capture root (contains rank*/.../PROF_*)")
    ap.add_argument("--rank", type=int, default=0, help="rank whose CSV to read (default 0)")
    ap.add_argument("--csv", default=None, help="read this op_summary CSV instead of searching")
    ap.add_argument("--top", type=int, default=30, help="rows in the table (0 = all)")
    ap.add_argument("--json", default=None, help="write the full row set here")
    ap.add_argument("--md", default=None, help="write the markdown report here")
    ap.add_argument("--dedup", action="store_true",
                    help="use dedup_ms (first occurrence of each kernel,start,dur) as the "
                         "time basis: sort order, displayed ms and shares.  Default stays on "
                         "sum_ms so historical notes remain comparable")
    ap.add_argument("--selftest", action="store_true",
                    help="run the synthetic dedup/union assertions and exit")
    ap.add_argument("--no-merge-hccl", action="store_true",
                    help="keep per-launch hcom_* names instead of merging to the kernel name")
    ap.add_argument("--ours-root", default=str(ROOT / "tileinfer"),
                    help="root of the ours declarations (default tileinfer/)")
    ap.add_argument("--vendor-root", action="append", default=None,
                    help="vendor tree to scan (repeatable; default: autodetect venvs)")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if not args.trace:
        ap.error("--trace is required (unless --selftest)")

    trace = Path(args.trace).resolve()
    csv_path = find_csv(trace, args.rank, args.csv)
    data = aggregate(csv_path, merge_hccl=not args.no_merge_hccl)

    vendor_roots = [Path(p) for p in args.vendor_root] if args.vendor_root \
        else autodetect_vendor_roots()
    decls = build_decls(Path(args.ours_root), vendor_roots)
    rows = make_rows(data, decls)

    print(f"[csv]    {csv_path}")
    print(f"[rows]   {data['rows']} tasks, {len(rows)} kernel names, "
          f"kernel total {data['kernel_us'] / 1000.0:.1f} ms, "
          f"wall {data['wall_us'] / 1000.0:.1f} ms, "
          f"idle {100.0 * (data['idle_frac'] or 0.0):.1f}%")
    if data["idle_frac"] is not None:
        print(f"[idle]   1 - union(start,end)/wall = {100.0 * data['idle_frac']:.2f}%")
    print(f"[decls]  ours={len(decls.ours)} names from {decls.ours_roots}, "
          f"vendor={len(decls.vendor)} names from {len(decls.vendor_roots)} roots")

    sum_kernel_ms = data["kernel_us"] / 1000.0
    dedup_kernel_ms = data["kernel_dedup_us"] / 1000.0
    if data["dup_rows"]:
        dup_ms = sum_kernel_ms - dedup_kernel_ms
        ratio = dup_ms / sum_kernel_ms if sum_kernel_ms else 0.0
        worst = max((r for r in rows if r["dup_rows"]),
                    key=lambda r: r["total_ms"] - r["dedup_ms"], default=None)
        print("!" * 78, file=sys.stderr)
        print(f"[DUP_ROWS] {data['dup_rows']} rows repeat an earlier (kernel,start,dur) "
              f"exactly -- {dup_ms:.1f} ms = {100.0 * ratio:.1f}% of the kernel total is "
              f"counted twice, so 'ms' OVERSTATES the busiest kernel. "
              + ("(already sorted by dedup_ms)" if args.dedup
                 else "re-run with --dedup for the de-duplicated table."),
              file=sys.stderr)
        if worst is not None and ratio >= 0.10:
            # >10% is not a rounding detail: the ranking itself is wrong, so say which row.
            print(f"[DUP_ROWS] worst: `{worst['kernel']}` ms={worst['total_ms']:.1f} -> "
                  f"dedup_ms={worst['dedup_ms']:.1f} (ker% {worst['share_kernel_pct']:.1f}"
                  f" -> {100.0 * worst['dedup_ms'] / (dedup_kernel_ms or 1.0):.1f}); "
                  f"do not quote the sum for this kernel.", file=sys.stderr)
        print("!" * 78, file=sys.stderr)

    if args.dedup:
        # Switch the whole time basis.  headroom_ms/bottleneck stay on the Σ basis (they are
        # per-call properties, and verdict() read the un-deduped record); say so out loud.
        rows.sort(key=lambda r: -r["dedup_ms"])
        denom_wall = (data["wall_us"] / 1000.0) or 1.0
        view = []
        for r in rows:
            v = dict(r)
            v["total_ms"] = r["dedup_ms"]
            v["share_kernel_pct"] = 100.0 * r["dedup_ms"] / (dedup_kernel_ms or 1.0)
            v["share_wall_pct"] = 100.0 * r["dedup_ms"] / denom_wall
            view.append(v)
        rows = view
        data = dict(data, kernel_us=dedup_kernel_ms * 1000.0)
        print(f"[dedup]  sorted by dedup_ms; kernel total {dedup_kernel_ms:.1f} ms "
              f"(-{sum_kernel_ms - dedup_kernel_ms:.1f} ms, {data['dup_rows']} dup rows). "
              f"headroom_ms/bottleneck still use Σ dur (not re-derived).")

    top = args.top
    head = rows[:top] if top else rows
    hdr = f"{'#':>3} {'kernel':52} {'owner':7} {'calls':>7} {'ms':>9} {'ker%':>6} {'wall%':>6} " \
          f"{'cube%':>6} {'dma%':>6} {'vec%':>6} {'FP%/BW%':>13}  bottleneck"
    print(hdr)
    for i, r in enumerate(head, 1):
        peak = f"{_fmt(r['flops_pct'])}/{_fmt(r['bw_pct'])}"
        print(f"{i:3d} {r['kernel'][:52]:52} {r['owner']:7} {r['calls']:7d} "
              f"{r['total_ms']:9.1f} {r['share_kernel_pct']:6.2f} {r['share_wall_pct']:6.2f} "
              f"{_fmt(r['cube_pct']):>6} {_fmt(r['dma_pct']):>6} {_fmt(r['vec_pct']):>6} "
              f"{peak:>13}  {r['bottleneck']}")
    covered = sum(r["total_ms"] for r in head)
    print(f"[cover]  top {len(head)} = {covered / (data['kernel_us'] / 1000.0) * 100.0:.1f}% "
          f"of kernel total")

    cont = _contention()
    if cont.get("contended"):
        print(
            f"[HOST_CONTENDED] load1/nproc = {cont['load1']}/{cont['nproc']} = {cont['ratio']} "
            f"> {cont['threshold']} -- quote these numbers as a TREND, not as the main reading",
            file=sys.stderr,
        )

    if args.json:
        payload = {
            "meta": {
                "trace": str(trace),
                "csv": str(csv_path),
                "rank": args.rank,
                "rows": data["rows"],
                "kernel_total_ms": sum_kernel_ms,
                "kernel_total_dedup_ms": dedup_kernel_ms,
                "dup_rows": data["dup_rows"],
                "dup_ms": sum_kernel_ms - dedup_kernel_ms,
                "dup_ratio": ((sum_kernel_ms - dedup_kernel_ms) / sum_kernel_ms
                              if sum_kernel_ms else 0.0),
                "dedup_applied": bool(args.dedup),
                "wall_ms": data["wall_us"] / 1000.0,
                "idle_fraction": data["idle_frac"],
                "peak_tflops": PEAK_TFLOPS,
                "peak_bw_tbps": PEAK_BW_TBPS,
                "merge_hccl": not args.no_merge_hccl,
                "ours_roots": decls.ours_roots,
                "vendor_roots": decls.vendor_roots,
                "vendor_lib_dirs": decls.lib_dirs,
                "coverage_top": len(head),
                "coverage_pct": 100.0 * covered / (data["kernel_us"] / 1000.0),
                "note": "absolute values are ~30% high in profiling; do not scale per kernel",
                "contention": _contention(),
            },
            "rows": rows,
        }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                                   encoding="utf-8")
        print(f"[json]   {args.json}")

    if args.md:
        md = render_md(rows, data, decls, top, args.rank, str(trace), str(csv_path),
                       not args.no_merge_hccl)
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md, encoding="utf-8")
        print(f"[md]     {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
