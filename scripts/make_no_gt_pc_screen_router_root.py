#!/usr/bin/env python3
"""Route crack-free PC expert vs Screen-Splat using no-GT surface/color statistics."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path


def read_stats(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def value(row: dict[str, str], key: str) -> float:
    return float(row[key])


def choose_screen(row: dict[str, str], args: argparse.Namespace) -> tuple[bool, str]:
    mean_diff = value(row, "mean_diff")
    p90_diff = value(row, "p90_diff")
    pc_std = value(row, "pc_std")
    atlas_std = value(row, "atlas_std")
    std_gap = value(row, "std_gap")
    mean_nn_dist = value(row, "mean_nn_dist")

    geometry_bad = mean_nn_dist > args.geometry_nn_min and mean_diff < args.geometry_max_mean_diff
    if geometry_bad:
        return True, "geometry_bad_but_color_consistent"

    texture_compressed = (
        pc_std > args.compressed_pc_std_min
        and atlas_std < args.compressed_atlas_std_max
        and std_gap < args.compressed_std_gap_max
        and mean_diff < args.compressed_max_mean_diff
    )
    if texture_compressed:
        return True, "texture_compressed"

    near_identical = (
        mean_diff < args.near_identical_mean_diff_max
        and p90_diff < args.near_identical_p90_diff_max
        and args.near_identical_pc_std_min < pc_std < args.near_identical_pc_std_max
        and mean_nn_dist > args.near_identical_nn_min
    )
    if near_identical:
        return True, "near_identical_screen_sharper"

    return False, "pc_default"


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copytree(src, dst)
    else:
        os.symlink(os.path.relpath(src, dst.parent), dst)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats-csv", required=True, help="no_gt_vertex_color_router_stats.csv from the atlas-vs-PC diagnostics.")
    parser.add_argument("--pc-root", required=True)
    parser.add_argument("--screen-root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--copy", action="store_true")

    parser.add_argument("--geometry-nn-min", type=float, default=0.02)
    parser.add_argument("--geometry-max-mean-diff", type=float, default=0.105)
    parser.add_argument("--compressed-pc-std-min", type=float, default=0.095)
    parser.add_argument("--compressed-atlas-std-max", type=float, default=0.10)
    parser.add_argument("--compressed-std-gap-max", type=float, default=-0.012)
    parser.add_argument("--compressed-max-mean-diff", type=float, default=0.09)
    parser.add_argument("--near-identical-mean-diff-max", type=float, default=0.03)
    parser.add_argument("--near-identical-p90-diff-max", type=float, default=0.07)
    parser.add_argument("--near-identical-pc-std-min", type=float, default=0.055)
    parser.add_argument("--near-identical-pc-std-max", type=float, default=0.075)
    parser.add_argument("--near-identical-nn-min", type=float, default=0.0052)
    args = parser.parse_args()

    pc_root = Path(args.pc_root)
    screen_root = Path(args.screen_root)
    out_root = Path(args.out_root)
    rows = []
    for row in read_stats(Path(args.stats_csv)):
        object_name = row["object"]
        use_screen, reason = choose_screen(row, args)
        selected_label = "screen288" if use_screen else "pcExpert"
        selected_root = screen_root if use_screen else pc_root
        for kind in ("meshes", "rendered_imgs"):
            src = selected_root / kind / "google_scanned_objects" / object_name
            dst = out_root / kind / "google_scanned_objects" / object_name
            link_or_copy(src, dst, args.copy)
        rows.append({**row, "selected_label": selected_label, "reason": reason, "selected_root": str(selected_root)})
        print(rows[-1], flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    counts = {
        "pcExpert": sum(r["selected_label"] == "pcExpert" for r in rows),
        "screen288": sum(r["selected_label"] == "screen288" for r in rows),
    }
    summary = {"args": vars(args), "counts": counts, "objects": rows}
    (out_root / "no_gt_pc_screen_router_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_root / "no_gt_pc_screen_router_stats.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] wrote {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
