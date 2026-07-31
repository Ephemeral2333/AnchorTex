#!/usr/bin/env python3
"""Build Table 7: per-object failure/success analysis for the paper.

Merges 171 baseline per-object metrics with 176/172 CSVs and writes
markdown + CSV summaries under docs/paper/tables/.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pivot(rows: list[dict]) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for r in rows:
        out[r["object_name"]][r["label"]] = {
            "lpips": float(r["lpips"]),
            "psnr": float(r["psnr"]),
            "ssim": float(r["ssim"]),
        }
    return out


def better(metric: str, a: float, b: float) -> bool:
    return a < b if metric == "lpips" else a > b


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baselines-171",
        default="docs/paper/tables/supplement_per_object_baselines_171.csv",
    )
    parser.add_argument(
        "--methods-176",
        default="docs/paper/tables/supplement_per_object_176_methods.csv",
    )
    parser.add_argument("--out-md", default="docs/paper/tables/table7_failure_success_analysis.md")
    parser.add_argument("--out-csv", default="docs/paper/tables/table7_failure_success_analysis.csv")
    args = parser.parse_args()

    rows = load_rows(Path(args.baselines_171)) + load_rows(Path(args.methods_176))
    by_obj = pivot(rows)

    # Normalize label aliases
    alias = {
        "screen288": "screen288",
        "atlasBake": "atlasBake",
        "pcExpert": "pcExpert",
        "172_router": "172_router",
        "176_B2_alpha_prior": "176_B2",
        "176_v1_main": "176_v1",
    }

    analysis_rows = []
    screen_beats_pc = []
    atlas_beats_pc = []
    b2_beats_172 = []
    b2_loses_172 = []

    for obj, methods in sorted(by_obj.items()):
        m = {alias.get(k, k): v for k, v in methods.items()}
        need = ["screen288", "atlasBake", "pcExpert", "172_router", "176_B2"]
        if not all(k in m for k in need):
            continue

        def wins_all(a: str, b: str) -> bool:
            return all(better(met, m[a][met], m[b][met]) for met in ("lpips", "psnr", "ssim"))

        def count_wins(a: str, b: str) -> int:
            return sum(1 for met in ("lpips", "psnr", "ssim") if better(met, m[a][met], m[b][met]))

        row = {
            "object_name": obj,
            "lpips_screen": m["screen288"]["lpips"],
            "lpips_atlas": m["atlasBake"]["lpips"],
            "lpips_pc": m["pcExpert"]["lpips"],
            "lpips_172": m["172_router"]["lpips"],
            "lpips_176b2": m["176_B2"]["lpips"],
            "screen_beats_pc_3of3": wins_all("screen288", "pcExpert"),
            "atlas_beats_pc_3of3": wins_all("atlasBake", "pcExpert"),
            "b2_wins_vs_172": count_wins("176_B2", "172_router"),
            "note": "",
        }
        # porcelain / crack heuristic: atlas much worse LPIPS than PC
        if m["atlasBake"]["lpips"] - m["pcExpert"]["lpips"] > 0.03:
            row["note"] = "atlas_much_worse_than_pc"
        if "Porcelain" in obj or "Ramekin" in obj or "Teapot" in obj:
            row["note"] = (row["note"] + ";porcelain").strip(";")

        analysis_rows.append(row)
        if row["screen_beats_pc_3of3"]:
            screen_beats_pc.append(obj)
        if row["atlas_beats_pc_3of3"]:
            atlas_beats_pc.append(obj)
        if row["b2_wins_vs_172"] >= 2:
            b2_beats_172.append(obj)
        if row["b2_wins_vs_172"] <= 1:
            b2_loses_172.append(obj)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(analysis_rows[0].keys()))
        writer.writeheader()
        writer.writerows(analysis_rows)

    # Top LPIPS gaps Baseline(atlas) - PC
    gaps = sorted(analysis_rows, key=lambda r: r["lpips_atlas"] - r["lpips_pc"], reverse=True)

    lines = [
        "# Table 7: Failure / Success Analysis (Per-Object)",
        "",
        "Sources: 171 clean-GT per-object baselines + 176/172 official per-object CSV.",
        "Win = better on that metric (LPIPS↓ / PSNR↑ / SSIM↑).",
        "",
        "## Aggregate counts",
        "",
        f"| pattern | count / {len(analysis_rows)} |",
        "| --- | ---: |",
        f"| Screen-Splat beats PC on all 3 metrics | {len(screen_beats_pc)} |",
        f"| atlasBake beats PC on all 3 metrics | {len(atlas_beats_pc)} |",
        f"| 176 B2 wins ≥2/3 metrics vs 172 | {len(b2_beats_172)} |",
        f"| 176 B2 wins ≤1/3 metrics vs 172 | {len(b2_loses_172)} |",
        "",
        "## Where atlas / Screen still beat PC (all 3 metrics)",
        "",
    ]
    if screen_beats_pc:
        lines.append("**Screen > PC:** " + ", ".join(screen_beats_pc))
    else:
        lines.append("**Screen > PC:** none")
    lines.append("")
    if atlas_beats_pc:
        lines.append("**atlasBake > PC:** " + ", ".join(atlas_beats_pc))
    else:
        lines.append("**atlasBake > PC:** none")
    lines.extend(
        [
            "",
            "## Largest atlasBake − PC LPIPS gaps (porcelain / crack candidates)",
            "",
            "| object | ΔLPIPS (atlas−PC) | atlas | PC | 176 B2 | note |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in gaps[:12]:
        dlp = r["lpips_atlas"] - r["lpips_pc"]
        lines.append(
            f"| {r['object_name']} | {dlp:.4f} | {r['lpips_atlas']:.4f} | {r['lpips_pc']:.4f} | {r['lpips_176b2']:.4f} | {r['note']} |"
        )

    lines.extend(
        [
            "",
            "## 176 B2 vs 172 (objects where B2 wins ≥2 metrics)",
            "",
        ]
    )
    if b2_beats_172:
        lines.append(", ".join(b2_beats_172))
    else:
        lines.append("(none)")
    lines.extend(
        [
            "",
            "## Interpretation for paper",
            "",
            "1. PC expert dominates most objects; Screen/atlas only win a small minority — motivating 172's rare Screen fallback.",
            "2. Largest atlas−PC gaps concentrate on smooth / porcelain surfaces (seam & dark-crack failures).",
            "3. 176 B2 rarely beats 172 on per-object majority vote; its paper role is principled soft fusion + ablations, unless 177/174 upgrades the deployable stack.",
            "",
            f"Full per-object table: `{out_csv.name}`.",
            "",
        ]
    )
    Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] wrote {args.out_md} and {out_csv}")
    print(f"screen>pc {len(screen_beats_pc)} atlas>pc {len(atlas_beats_pc)} b2>=2wins {len(b2_beats_172)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
