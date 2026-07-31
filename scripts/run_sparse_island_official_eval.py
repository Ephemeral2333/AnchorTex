#!/usr/bin/env python3
"""Selective render + corrected-GT eval for 178/oracle roots.

screen288 objects keep 172 textured meshes + renders (must not be
re-rendered with kaolin_per_vertex). Only objects whose rendered_imgs
folder is missing are rendered as vertex-color meshes.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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


def render_missing_vertex_color(out_root: Path, cls_id: str, device: str) -> list[str]:
    from utils.camera_utils import create_cameras, render_per_vertex_color_mesh
    import nvdiffrast.torch as dr

    mesh_cls = out_root / "meshes" / cls_id
    names = sorted(p.name for p in mesh_cls.iterdir() if p.is_dir())
    missing = []
    for name in names:
        save_path = out_root / "rendered_imgs" / cls_id / name
        albedo0 = save_path / "albedo_001.png"
        if albedo0.is_file():
            continue
        missing.append(name)

    if not missing:
        print("[render] all objects already have rendered_imgs", flush=True)
        return []

    print(f"[render] rendering {len(missing)} objects with missing renders", flush=True)
    try:
        glctx = dr.RasterizeGLContext(False, device=device)
    except Exception:
        glctx = dr.RasterizeCudaContext(device=device)
    cameras, _, _, _ = create_cameras(
        num_views=20, distance=1.6, res=1024, device=device, distribution="self_defined"
    )
    for i, name in enumerate(missing):
        mesh_file = str(mesh_cls / name / "models" / "model_normalized.obj")
        save_path = str(out_root / "rendered_imgs" / cls_id / name)
        print(f"[render] {i+1}/{len(missing)} {name}", flush=True)
        render_per_vertex_color_mesh(mesh_file, cameras, device, save_path, glctx)
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--gt-root", default="datasets/google_scanned_objects/rendered_imgs_vflip_false")
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    py = sys.executable

    if not args.skip_render:
        log_path = out_root.parent / f"{out_root.name}.render.log"
        # redirect selective render stdout to log as well
        class Tee:
            def __init__(self, path: Path):
                path.parent.mkdir(parents=True, exist_ok=True)
                self.f = path.open("w", encoding="utf-8")
                self.stdout = sys.stdout

            def write(self, s):
                self.stdout.write(s)
                self.f.write(s)

            def flush(self):
                self.stdout.flush()
                self.f.flush()

            def close(self):
                self.f.close()

        tee = Tee(log_path)
        old = sys.stdout
        sys.stdout = tee  # type: ignore
        try:
            render_missing_vertex_color(out_root, args.cls_id, args.device)
        finally:
            sys.stdout = old
            tee.close()

    eval_log = out_root.parent / f"{out_root.name}.corrected_gt_eval.log"
    run(
        [
            py,
            "-u",
            "data/run_evaluation.py",
            "--pred_root_path",
            str(out_root / "rendered_imgs"),
            "--dataset_name",
            "google_scanned_objects",
            "--gt_root_path",
            args.gt_root,
        ],
        eval_log,
    )
    text = eval_log.read_text(encoding="utf-8", errors="replace")
    print("\n".join(text.strip().splitlines()[-8:]))
    print(f"[done] eval log: {eval_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
