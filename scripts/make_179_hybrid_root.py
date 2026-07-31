#!/usr/bin/env python3
"""179: Seed auto-refined views into PD nearest recon, bake, blend onto 166, assemble on 172.

Pipeline per selected refined object:
  1. Copy 175 run others/ + geo/models assets into a new recon run dir
  2. Replace {view}_inpainted.png with full_view_refined.png
  3. Run demo.py nearest texture recon (loads existing inpainted views)
  4. Bake vertex colors (no V-flip) and alpha-blend onto 166 PC geom
  5. Assemble full54 = 172 symlinks + overridden refined objects
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pointdreamer.pc_aligned_fusion_data import (  # noqa: E402
    link_or_copy_tree,
    load_router_base_labels,
    read_colored_obj,
    save_json,
    transfer_features_to_pc,
)


def run(cmd: list[str], log: Path | None = None) -> None:
    print(f"[run] {' '.join(cmd)}", flush=True)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"failed: {' '.join(cmd)}")


def find_refine_dir(refines_root: Path, name: str) -> Path | None:
    obj = refines_root / name
    if not obj.is_dir():
        return None
    views = sorted(obj.glob("view_*/full_view_refined.png"))
    if not views:
        return None
    return views[0].parent


def prepare_recon_seed(
    name: str,
    refine_dir: Path,
    pd_runs_root: Path,
    recon_root: Path,
    exp_name: str,
) -> tuple[Path, Path]:
    src_run = pd_runs_root / f"{name}_pointdreamer_full_full54"
    if not src_run.is_dir():
        raise FileNotFoundError(src_run)
    meta = json.loads((refine_dir / "metadata.json").read_text(encoding="utf-8"))
    view = int(meta["view"])
    dst_run = recon_root / f"{name}_{exp_name}"
    if dst_run.exists():
        shutil.rmtree(dst_run)
    dst_run.mkdir(parents=True)
    # copy essentials
    for sub in ("others", "geo", "models", "input_pc.ply"):
        src = src_run / sub
        dst = dst_run / sub
        if src.is_dir():
            shutil.copytree(src, dst)
        elif src.is_file():
            shutil.copy2(src, dst)
    # demo.py looks for geo/{name}_untextured/...; rename copied geo folder.
    geo_dir = dst_run / "geo"
    if geo_dir.is_dir():
        for child in list(geo_dir.iterdir()):
            if child.is_dir() and child.name.endswith("_untextured"):
                target = geo_dir / f"{name}_{exp_name}_untextured"
                if child.resolve() != target.resolve():
                    if target.exists():
                        shutil.rmtree(target)
                    child.rename(target)
    # xatlas cache filename is independent; keep as-is if present
    # overwrite refined view (downscale to pipeline res if keep_hires produced a larger canvas)
    refined = refine_dir / "full_view_refined.png"
    dst_img = dst_run / "others" / f"{view}_inpainted.png"
    try:
        from PIL import Image

        im = Image.open(refined).convert("RGB")
        # Match sibling views if present, else 256.
        sibling = dst_run / "others" / f"{(view + 1) % 8}_inpainted.png"
        target = 256
        if sibling.is_file():
            target = Image.open(sibling).size[0]
        if im.size[0] != target or im.size[1] != target:
            im = im.resize((target, target), Image.Resampling.LANCZOS)
        im.save(dst_img)
    except Exception:
        shutil.copy2(refined, dst_img)

    cfg = {
        "exp_name": exp_name,
        "exist_root_path": None,
        "dataset_name": "google_scanned_objects",
        "cls_id": "google_scanned_objects",
        "input_pc_generate_method": "kaolin",
        "demo": False,
        "geo_root": None,
        "geo_from": "POCO",
        "load_exist_dense_img_path": None,
        "use_GT_geo_watertight": False,
        "use_GT_multi_view_img": False,
        "noise_stddev": None,
        "coords_scale": 1.0,
        "input_type": "object",
        "input_already_noisy": False,
        "save_dir": "out_inference",
        "output_path": str(recon_root),
        "render_after_inference": False,
        "save_input_pc": True,
        "project2mesh": False,
        "texture_gen_method": "nearest",
        "camera_distribution": "fibonacci_sphere",
        "cam_res": 256,
        "view_num": 8,
        "res": 256,
        "point_size": 1,
        "edge_point_size": 1,
        "point_validation_by_o3d": True,
        "hidden_point_removal_radius": 100,
        "refine_point_validation_by_remove_abnormal_depth": False,
        "refine_res": 512,
        "crop_img": False,
        "crop_padding": 0.05,
        "mask_ratio_thresh": 1.0,
        "edge_dilate_kernels": [21],
        "optimize_from": "None",
        "xatlas_texture_res": 1024,
        "complete_unseen_by": "neighbor",
        "smooth_mesh": False,
        "sample_num": 100000,
    }
    cfg_path = recon_root / f"{name}_{exp_name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path, dst_run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refines-root",
        default="output/10_大狠劲视觉补图/179_AutoLocalRefineFull54/refines",
    )
    parser.add_argument(
        "--pd-runs-root",
        default=(
            "output/10_大狠劲视觉补图/175_PDFullBaselineFull54Corrected/"
            "pointdreamer_full_full54_runs"
        ),
    )
    parser.add_argument(
        "--pc-root",
        default="output/10_大狠劲视觉补图/166_PCNearestVertexColorFull54/full54_anchorGeom_pcNearestVertex_sub2",
    )
    parser.add_argument(
        "--router-root",
        default=(
            "output/10_大狠劲视觉补图/172_NoGTPCRouterFull54/"
            "full54_noGT_pcDefault_screenFallback_v1"
        ),
    )
    parser.add_argument(
        "--router-stats-csv",
        default=(
            "output/10_大狠劲视觉补图/172_NoGTPCRouterFull54/"
            "full54_noGT_pcDefault_screenFallback_v1/no_gt_pc_screen_router_stats.csv"
        ),
    )
    parser.add_argument(
        "--out-root",
        default="output/10_大狠劲视觉补图/179_AutoLocalRefineFull54",
    )
    parser.add_argument("--exp-name", default="auto_local_refine_v1")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--skip-recon", action="store_true")
    parser.add_argument("--skip-bake", action="store_true")
    parser.add_argument(
        "--keep-if-mse-better",
        action="store_true",
        help="Keep refined object only if vertex MSE vs GT improves over PC.",
    )
    parser.add_argument(
        "--features-root",
        default="output/10_大狠劲视觉补图/176_VertexFusionGateFull54/features_full54",
    )
    parser.add_argument(
        "--cache-root",
        default="output/10_大狠劲视觉补图/178_SparseDetailIslandFull54/pc_aligned_features",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    refines_root = Path(args.refines_root)
    recon_root = out_root / "recon_runs"
    texture_root = out_root / "texture_eval_root"
    baked_root = out_root / "baked_vertex_sub2"
    blend_root = out_root / f"pcGeom_localRefineBlend_a{str(args.alpha).replace('.', '')}"
    eval_root = out_root / "full54_auto_local_refine_v1"
    recon_root.mkdir(parents=True, exist_ok=True)

    selected_path = refines_root / "selected_objects.json"
    if not selected_path.is_file():
        raise FileNotFoundError(f"missing {selected_path}; run run_auto_local_refine.py first")
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    names = [s["object"] for s in selected]
    py = sys.executable

    # Recon
    if not args.skip_recon:
        for name in names:
            refine_dir = find_refine_dir(refines_root, name)
            if refine_dir is None:
                print(f"[skip] no refine for {name}", flush=True)
                continue
            cfg_path, dst_run = prepare_recon_seed(
                name, refine_dir, Path(args.pd_runs_root), recon_root, args.exp_name
            )
            # Point demo at already-seeded run by using output_path=recon_root and matching name.
            # demo names runs as {ply_stem}_{exp_name}; we pre-created that folder with others/.
            pc = ROOT / "datasets/google_scanned_objects/pc_ply" / f"{name}.ply"
            run(
                [py, "demo.py", "--config", str(cfg_path), "--pc_file", str(pc)],
                out_root / f"recon_{name}.log",
            )
            # Collect textured mesh into texture_eval_root
            models = dst_run / "models"
            # demo may write to recon_root/{name}_{exp}/models
            src_models = models if (models / "model_normalized.obj").is_file() else None
            if src_models is None:
                # search
                cand = list(recon_root.glob(f"{name}_*/models/model_normalized.obj"))
                if not cand:
                    raise FileNotFoundError(f"no textured mesh for {name}")
                src_models = cand[0].parent
            dst_models = texture_root / "meshes" / "google_scanned_objects" / name / "models"
            if dst_models.exists():
                shutil.rmtree(dst_models)
            dst_models.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_models, dst_models)
            print(f"[texture] {name} -> {dst_models}", flush=True)

    if not args.skip_bake:
        run(
            [
                py,
                "scripts/make_vertex_color_fusion_root.py",
                "--mesh-root",
                str(texture_root),
                "--out-root",
                str(baked_root),
                "--objects",
                *names,
                "--subdivide-midpoint",
                "2",
                "--pc-alpha",
                "0.0",
                "--no-texture-flip-v",
            ],
            out_root / "bake.log",
        )
        run(
            [
                py,
                "scripts/make_pc_atlas_residual_vertex_color_root.py",
                "--pc-root",
                args.pc_root,
                "--atlas-root",
                str(baked_root),
                "--out-root",
                str(blend_root),
                "--objects",
                *names,
                "--alpha",
                str(args.alpha),
                "--max-nn-dist",
                "0.02",
                "--max-mean-abs-diff",
                "1.0",
                "--max-channel-drop",
                "1.0",
                "--dark-atlas-lum",
                "-1.0",
                "--light-pc-lum",
                "2.0",
            ],
            out_root / "blend.log",
        )

    # Assemble full54
    base_labels = load_router_base_labels(Path(args.router_stats_csv))
    router_root = Path(args.router_root)
    if eval_root.exists():
        shutil.rmtree(eval_root)
    eval_root.mkdir(parents=True)

    kept = []
    rejected = []
    for name in names:
        blend_obj = blend_root / "meshes" / "google_scanned_objects" / name / "models" / "model_normalized.obj"
        if not blend_obj.is_file():
            rejected.append({"object": name, "reason": "missing_blend"})
            continue
        if args.keep_if_mse_better:
            data = transfer_features_to_pc(
                Path(args.features_root), Path(args.pc_root), name, Path(args.cache_root)
            )
            _, blend_colors, _ = read_colored_obj(blend_obj)
            # NN transfer blend colors if vertex count mismatches
            if blend_colors.shape[0] != data["gt_color"].shape[0]:
                from scipy.spatial import cKDTree

                bv, bc, _ = read_colored_obj(blend_obj)
                _, idx = cKDTree(bv).query(data["vertices"], k=1, workers=-1)
                blend_colors = bc[idx]
            mse_b = float(np.mean((blend_colors - data["gt_color"]) ** 2))
            mse_pc = float(np.mean((data["pc_nearest_color"] - data["gt_color"]) ** 2))
            if mse_b >= mse_pc:
                rejected.append({"object": name, "reason": "mse_not_better", "mse_blend": mse_b, "mse_pc": mse_pc})
                continue
            kept.append({"object": name, "mse_blend": mse_b, "mse_pc": mse_pc})
        else:
            kept.append({"object": name})

    kept_names = {k["object"] for k in kept}
    for name, label in sorted(base_labels.items()):
        mesh_dst = eval_root / "meshes" / "google_scanned_objects" / name
        render_dst = eval_root / "rendered_imgs" / "google_scanned_objects" / name
        if name in kept_names:
            link_or_copy_tree(blend_root / "meshes" / "google_scanned_objects" / name, mesh_dst)
            if render_dst.exists() or render_dst.is_symlink():
                if render_dst.is_symlink():
                    render_dst.unlink()
                else:
                    shutil.rmtree(render_dst)
        else:
            link_or_copy_tree(router_root / "meshes" / "google_scanned_objects" / name, mesh_dst)
            src_r = router_root / "rendered_imgs" / "google_scanned_objects" / name
            if src_r.exists():
                link_or_copy_tree(src_r, render_dst)

    save_json(
        eval_root / "assemble_summary.json",
        {
            "candidate_objects": names,
            "kept": kept,
            "rejected": rejected,
            "alpha": args.alpha,
            "keep_if_mse_better": bool(args.keep_if_mse_better),
            "router_root": str(router_root),
            "blend_root": str(blend_root),
        },
    )
    print(f"[done] eval root {eval_root} kept={[k['object'] for k in kept]} rejected={len(rejected)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
