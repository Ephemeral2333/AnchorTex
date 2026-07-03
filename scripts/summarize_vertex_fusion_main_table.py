#!/usr/bin/env python3
"""Aggregate official corrected-GT eval logs into the unified main table.

Each eval log is the stdout of `data/run_evaluation.py`, whose final block is:

    fid	lpips	psnr	ssim
    <fid> 	 <lpips> 	 <psnr> 	 <ssim>

Usage:
    python scripts/summarize_vertex_fusion_main_table.py \
      --entry "PointDreamer full=path/to/eval.log" \
      --entry "Screen-Splat 288=path/to/eval.log" \
      --out-csv main_table.csv --out-md main_table.md
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

METRIC_KEYS = ["fid", "lpips", "psnr", "ssim"]


def parse_eval_log(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="replace")
    # Find the last "fid\tlpips\tpsnr\tssim" header and grab the numbers after it.
    matches = list(re.finditer(r"fid\s+lpips\s+psnr\s+ssim\s*\n([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)", text))
    if not matches:
        raise ValueError(f"No metric block found in {path}")
    m = matches[-1]
    return {k: float(m.group(i + 1)) for i, k in enumerate(METRIC_KEYS)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", action="append", required=True, help="LABEL=path/to/eval.log (repeatable, ordered).")
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--title", default="Unified Full54 Main Table (Corrected Clean-GT Protocol)")
    args = parser.parse_args()

    rows = []
    for entry in args.entry:
        label, _, log_path = entry.partition("=")
        if not log_path:
            raise ValueError(f"Bad --entry (expected LABEL=path): {entry}")
        metrics = parse_eval_log(Path(log_path))
        rows.append({"method": label, **metrics})
        print(f"{label}: {metrics}")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method"] + METRIC_KEYS)
        writer.writeheader()
        writer.writerows(rows)

    best = {
        "fid": min(r["fid"] for r in rows),
        "lpips": min(r["lpips"] for r in rows),
        "psnr": max(r["psnr"] for r in rows),
        "ssim": max(r["ssim"] for r in rows),
    }

    lines = [f"# {args.title}", "", "Lower is better for FID/LPIPS; higher is better for PSNR/SSIM.", ""]
    lines.append("| method | FID | LPIPS | PSNR | SSIM |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for r in rows:
        cells = []
        for k in METRIC_KEYS:
            v = f"{r[k]:.6f}" if k == "fid" else f"{r[k]:.8f}"
            if r[k] == best[k]:
                v = f"**{v}**"
            cells.append(v)
        lines.append(f"| {r['method']} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] wrote {out_csv} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
