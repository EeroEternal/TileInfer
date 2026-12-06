#!/usr/bin/env python3
"""Summarise a tileinfer phase JSON by scope.

Generic on purpose: it knows no model or layer names.  It reads the `host` / `device`
maps produced by ``tileinfer/observ/phase.py`` and prints the scopes with the largest
total time; ``--prefix op.`` shows the per-operator view, ``--prefix ''`` shows everything.

    python tools/op_profile.py /tmp/tileinfer-phase.json --prefix op. --top 25
    python tools/op_profile.py /tmp/tileinfer-phase.json --json /tmp/op-summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def _rows(scope_map: Dict[str, Dict[str, Any]], prefix: str) -> List[Dict[str, Any]]:
    rows = []
    for name, values in scope_map.items():
        if prefix and not name.startswith(prefix):
            continue
        rows.append({"scope": name, **values})
    return sorted(rows, key=lambda row: (-row.get("total_ms", 0.0), row["scope"]))


def _print(rows: Iterable[Dict[str, Any]], clock: str) -> None:
    print(f"{'scope':52} {'calls':>7} {'total_ms':>10} {'mean_ms':>9} {'p50_ms':>9} {'max_ms':>9}")
    for row in rows:
        print(
            f"{row['scope'][:52]:52} {row.get('calls', 0):7d} "
            f"{row.get('total_ms', 0.0):10.2f} {row.get('mean_ms', 0.0):9.3f} "
            f"{row.get('p50_ms', 0.0):9.3f} {row.get('max_ms', 0.0):9.3f}"
        )
    print(f"[{clock}]")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", type=Path, help="phase JSON written by TILEINFER_PHASE_PATH")
    ap.add_argument("--clock", choices=("device", "host", "both"), default="device")
    ap.add_argument("--prefix", default="op.", help="scope prefix; default is the op view")
    ap.add_argument("--top", type=int, default=30, help="number of rows to print (0 = all)")
    ap.add_argument("--json", type=Path, default=None, help="also write the filtered summary")
    args = ap.parse_args()

    data = json.loads(args.phase.read_text(encoding="utf-8"))
    clocks = ("host", "device") if args.clock == "both" else (args.clock,)
    summary: Dict[str, Any] = {"phase": str(args.phase), "prefix": args.prefix, "clocks": {}}
    for clock in clocks:
        rows = _rows(data.get(clock, {}), args.prefix)
        if args.top:
            rows = rows[: args.top]
        summary["clocks"][clock] = rows
        _print(rows, clock)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
