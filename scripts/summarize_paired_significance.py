#!/usr/bin/env python3
"""Paired per-object significance between two methods on the same object set.

A 0.5-point FID gap between two full-benchmark rows says nothing about whether the win is
stable across objects — FID is a single set-level number with no per-object decomposition.
This script takes the per-object LPIPS/PSNR/SSIM table produced by
`scripts/official_per_object_metric_table.py` and reports, for each metric:

  * win counts (how many objects each method wins),
  * the mean paired difference with a bootstrap CI over objects,
  * a two-sided sign test on the win/loss split,
  * the objects with the largest regressions.

Bootstrap resamples objects (not views), which matches the claim we want to make: "on a fresh
draw of benchmark objects, method A would still come out ahead".
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

METRICS = [("lpips", "lower"), ("psnr", "higher"), ("ssim", "higher")]


def load(csv_path: Path) -> dict[str, dict[str, dict[str, float]]]:
    table: dict[str, dict[str, dict[str, float]]] = {}
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            entry = table.setdefault(row["label"], {})
            entry[row["object_name"]] = {m: float(row[m]) for m, _ in METRICS}
    return table


def sign_test_p(wins: int, losses: int) -> float:
    """Two-sided exact binomial p under p=0.5, ties excluded."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def bootstrap_ci(diff: np.ndarray, iters: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(iters, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="per-object metric CSV with a label column")
    parser.add_argument("--method", required=True, help="label of the method under test")
    parser.add_argument("--baseline", required=True, help="label it should beat")
    parser.add_argument("--out", default=None, help="optional markdown output path")
    parser.add_argument("--iters", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-regressions", type=int, default=5)
    args = parser.parse_args()

    table = load(Path(args.csv))
    for label in (args.method, args.baseline):
        if label not in table:
            print(f"label not in CSV: {label}. available: {sorted(table)}")
            return 1

    objects = sorted(set(table[args.method]) & set(table[args.baseline]))
    if not objects:
        print("no shared objects between the two labels")
        return 1

    lines = [
        f"# Paired significance: {args.method} vs {args.baseline}",
        "",
        f"Objects: {len(objects)} · bootstrap: {args.iters} resamples over objects · "
        f"source: `{args.csv}`",
        "",
        "| metric | method mean | baseline mean | mean paired diff | 95% CI | wins / losses / ties | sign-test p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    regressions: dict[str, list[tuple[float, str]]] = {}
    for metric, direction in METRICS:
        a = np.array([table[args.method][o][metric] for o in objects])
        b = np.array([table[args.baseline][o][metric] for o in objects])
        # Positive improvement always means "method is better".
        improvement = (b - a) if direction == "lower" else (a - b)
        wins = int((improvement > 0).sum())
        losses = int((improvement < 0).sum())
        ties = len(objects) - wins - losses
        lo, hi = bootstrap_ci(improvement, args.iters, args.seed)
        p = sign_test_p(wins, losses)
        lines.append(
            f"| {metric.upper()} ({'↓' if direction == 'lower' else '↑'}) | {a.mean():.6f} | "
            f"{b.mean():.6f} | {improvement.mean():+.6f} | "
            f"[{lo:+.6f}, {hi:+.6f}] | {wins} / {losses} / {ties} | {p:.4f} |"
        )
        regressions[metric] = sorted(
            ((float(improvement[i]), objects[i]) for i in range(len(objects))),
        )[: args.top_regressions]

    lines += [
        "",
        "Positive paired difference = method better. CI excluding 0 means the direction is stable "
        "across objects. Ties are objects where the two methods produce byte-identical renders; "
        "they carry no information and are excluded from the sign test, so a large tie count means "
        "the headline gap rests on a small subset of objects.",
        "",
    ]
    for metric, _ in METRICS:
        worst = ", ".join(f"{name} ({d:+.4f})" for d, name in regressions[metric])
        lines.append(f"- Largest {metric.upper()} regressions: {worst}")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"[done] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
