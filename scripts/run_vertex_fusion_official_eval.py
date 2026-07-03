#!/usr/bin/env python3
"""One-shot driver: predicted alpha -> fused root -> official render -> corrected-GT eval.

Chains the three existing steps for any train_vertex_fusion_gate.py output:

  1. scripts/make_vertex_fusion_gate_root.py  (build vertex-color OBJ root)
  2. data/render_meshes.py --by kaolin_per_vertex
  3. data/run_evaluation.py --gt_root_path <corrected GT>

so the main result and every ablation are evaluated with one command each,
always under the corrected clean-GT protocol (never the legacy flipped GT).

Example:
    conda run -n pointdreamer python scripts/run_vertex_fusion_official_eval.py \
      --features-root output/10_大狠劲视觉补图/176_VertexFusionGateFull54/features_full54 \
      --alpha-root output/10_大狠劲视觉补图/176_VertexFusionGateFull54/ablation_no_highfreq/predicted_alpha \
      --out-root output/10_大狠劲视觉补图/176_VertexFusionGateFull54/full54_ablation_no_highfreq
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], log_path: Path | None = None) -> None:
    print(f"[run] {' '.join(cmd)}", flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-root", required=True)
    parser.add_argument("--alpha-root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--gt-root", default="datasets/google_scanned_objects/rendered_imgs_vflip_false")
    parser.add_argument("--constant-alpha", type=float, default=None)
    parser.add_argument("--skip-build", action="store_true", help="Reuse an existing fused root, only render + eval.")
    parser.add_argument("--skip-render", action="store_true", help="Reuse existing renders, only eval.")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    py = sys.executable

    if not args.skip_build:
        cmd = [
            py, "scripts/make_vertex_fusion_gate_root.py",
            "--features-root", args.features_root,
            "--alpha-root", args.alpha_root,
            "--out-root", str(out_root),
        ]
        if args.constant_alpha is not None:
            cmd += ["--constant-alpha", str(args.constant_alpha)]
        run(cmd, out_root.parent / f"{out_root.name}.build.log")

    if not args.skip_render:
        run(
            [py, "-u", "data/render_meshes.py", "--rootpath", str(out_root), "--by", "kaolin_per_vertex"],
            out_root.parent / f"{out_root.name}.render.log",
        )

    eval_log = out_root.parent / f"{out_root.name}.corrected_gt_eval.log"
    run(
        [
            py, "-u", "data/run_evaluation.py",
            "--pred_root_path", str(out_root / "rendered_imgs"),
            "--dataset_name", "google_scanned_objects",
            "--gt_root_path", args.gt_root,
        ],
        eval_log,
    )
    print(f"[done] eval log: {eval_log}")

    text = eval_log.read_text(encoding="utf-8", errors="replace")
    tail = text.strip().splitlines()[-6:]
    print("\n".join(tail))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
