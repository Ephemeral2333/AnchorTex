#!/usr/bin/env python3
"""Check legacy Kaolin mesh/cache agreement; standard-viewer QA is separate.

Render cameras retain the dataset's original point-cloud normalization and the
saved run role (P0 overfit or shared-model validation). This is not an official
metric run. Detail regions are selected from the baseline and
reconstructed foreground only, before loading restored renders or GT labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointdreamer.surface_detail_sampling import sample_atlas


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def rgb_tensor(path):
    array = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def image(tensor):
    array = (tensor.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(array)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def font(size):
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def bbox(mask, pad=16):
    ys, xs = np.where(mask)
    h, w = mask.shape
    if len(xs) == 0:
        return (0, 0, w, h)
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1))


def select_detail_box(baseline, mask, size=192):
    """Select a fixed high-frequency input ROI without reading GT/output.

    Maximize baseline grayscale finite-difference energy inside a window with
    >=80% reconstructed foreground. Two-pixel silhouette edges are excluded
    from scoring. The lexicographic first box breaks ties deterministically.
    """
    from scipy.ndimage import binary_erosion

    rgb = baseline.detach().float().cpu().numpy()
    valid = mask.detach().cpu().numpy().astype(bool).squeeze()
    h, w = valid.shape
    x0, y0, x1, y1 = bbox(valid, pad=0)
    size = min(size, max(32, min(x1 - x0, y1 - y0)), h, w)
    gray = rgb.mean(0)
    gx = np.pad(np.abs(np.diff(gray, axis=1)), ((0, 0), (0, 1)))
    gy = np.pad(np.abs(np.diff(gray, axis=0)), ((0, 1), (0, 0)))
    score_image = (gx + gy) * binary_erosion(valid, iterations=2)

    def integral(array):
        return np.pad(array.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    energy, count = integral(score_image), integral(valid)

    def box_sum(table, x, y):
        return table[y + size, x + size] - table[y, x + size] - table[y + size, x] + table[y, x]

    starts_x = sorted(set(list(range(max(0, x0), max(x0 + 1, min(w - size, x1 - size) + 1), 16)) + [max(0, min(w - size, (x0 + x1 - size) // 2))]))
    starts_y = sorted(set(list(range(max(0, y0), max(y0 + 1, min(h - size, y1 - size) + 1), 16)) + [max(0, min(h - size, (y0 + y1 - size) // 2))]))
    choices = []
    for y in starts_y:
        for x in starts_x:
            if x + size > w or y + size > h:
                continue
            coverage = box_sum(count, x, y) / (size * size)
            energy_score = box_sum(energy, x, y) / (size * size)
            choices.append((coverage >= 0.8, energy_score, coverage, -y, -x, (x, y, x + size, y + size)))
    return max(choices)[-1]


def panel(rows, path, *, detail=False, title="P0 supervised overfit on this object; NOT unseen-object performance"):
    cell, row_height, header = 420, 458, 96
    canvas = Image.new("RGB", (3 * cell, header + len(rows) * row_height), (246, 247, 249))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), title, fill=(24, 29, 38), font=font(18))
    subtitle = "Input-selected detail crop; identical pixels and resize for all methods" if detail else "Legacy Kaolin renders at 1024; common cameras and original point-cloud frame"
    draw.text((12, 36), subtitle, fill=(72, 77, 85), font=font(16))
    for col, label in enumerate(("GT reference", "195 baseline / 2048 atlas", "Restored exported UV mesh")):
        draw.text((col * cell + 12, 68), label, fill=(24, 29, 38), font=font(18))
    for row, record in enumerate(rows):
        y = header + row * row_height
        box = record["detail_box"] if detail else record["foreground_box"]
        for col, label in enumerate(("GT", "baseline", "restored")):
            crop = record["images"][label].crop(box)
            crop.thumbnail((404, 408), Image.Resampling.LANCZOS)
            # Upsize small detail crops for inspection, keeping identical scale.
            if detail:
                scale = min(404 / crop.width, 408 / crop.height)
                crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
            canvas.paste(crop, (col * cell + (cell - crop.width) // 2, y + 30 + (408 - crop.height) // 2))
            draw.text((col * cell + 12, y + 5), f"View {record['view']}: {record['role']}", fill=(58, 65, 77), font=font(14))
    canvas.save(path)


@torch.no_grad()
def run_one(run_root, dataset_root, args):
    import nvdiffrast.torch as dr
    from utils.camera_utils import create_cameras, render_textured_mesh

    config = json.loads((run_root / "resolved_run.json").read_text())
    name = config["object"]
    result_path = run_root / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    saved_role = result.get("mode", config.get("mode", "P0_per_object_overfit"))
    if saved_role == "unseen_object_validation":
        diagnostic = "unseen_object_validation"
        title = "Unseen-object validation: exported static texture; no object-specific GT fitting"
    elif saved_role == "training_object_diagnostic":
        diagnostic = "training_object_diagnostic"
        title = "Training-object diagnostic; NOT unseen-object performance"
    else:
        diagnostic = "per_object_supervised_overfit_not_unseen_object"
        title = "P0 supervised overfit on this object; NOT unseen-object performance"
    data_path = dataset_root / name
    manifest = json.loads((data_path / "manifest.json").read_text())
    resolution = int(manifest["resolution"])
    if resolution != args.resolution:
        raise ValueError(f"Cached UV resolution {resolution} differs from requested {args.resolution}; re-export native UV maps")
    selected = args.views or config["eval_views"]
    if not set(selected) <= set(manifest["view_ids"]):
        raise ValueError("Requested views are missing cached geometry maps")
    mesh_path = run_root / "models/model_normalized.obj"
    if not mesh_path.exists():
        raise FileNotFoundError(f"Exported mesh not ready: {mesh_path}")
    out = run_root / "external_render_qa"
    out.mkdir(exist_ok=True)
    baseline_dir = out / "baseline_models"
    baseline_dir.mkdir(exist_ok=True)
    for suffix in ("obj", "mtl"):
        shutil.copy2(run_root / f"models/model_normalized.{suffix}", baseline_dir / f"model_normalized.{suffix}")
    baseline_png = run_root / "baseline_atlas.png"
    if baseline_png.exists():
        shutil.copy2(baseline_png, baseline_dir / "model_normalized.png")
    else:
        image(load(data_path / "input/object.pt")["base_atlas"]).save(baseline_dir / "model_normalized.png")

    device = torch.device("cuda")
    ctx = dr.RasterizeCudaContext(device=device)
    cameras, _, _, _ = create_cameras(20, 1.6, resolution, "self_defined", device)
    caches = {vi: load(data_path / f"geometry_cache/view_{vi:03d}.pt") for vi in selected}
    camera_errors = {}
    for vi in selected:
        cached = caches[vi]["camera_matrix"].float()
        error = float((cameras[vi].view_projection_matrix()[0].cpu() - cached).abs().max())
        camera_errors[vi] = error
        if error > 1e-5:
            raise RuntimeError(f"Camera {vi} no longer matches exported geometry cache: {error}")

    outputs = {}
    for label, path in (("baseline", baseline_dir / "model_normalized.obj"), ("restored", mesh_path)):
        outputs[label] = render_textured_mesh(str(path), [cameras[v] for v in selected], device, str(out / label), ctx, save=True, normalize_mesh=False, texture_flip_v=True).cpu()
    textures = {"baseline": rgb_tensor(baseline_dir / "model_normalized.png"), "restored": rgb_tensor(run_root / "models/model_normalized.png")}
    coverage_path = run_root / "coverage.png"
    coverage = rgb_tensor(coverage_path)[:1] if coverage_path.exists() else None
    original_obj = manifest["input_fingerprints"]["geometry"]["path"]
    qa = {"object": name, "diagnostic": diagnostic, "saved_run_role": saved_role, "render_resolution": resolution,
          "qa_scope": "legacy_kaolin_mesh_reload_vs_cached_sampling", "standard_viewer_compatibility_tested": False,
          "normalize_mesh": False, "texture_flip_v": True, "wrap_uv": True, "camera_matrix_max_errors": camera_errors,
          "exported_obj_matches_original_bytes": sha(mesh_path) == sha(original_obj),
          "baseline_texture_sha256": sha(baseline_dir / "model_normalized.png"),
          "restored_texture_sha256": sha(run_root / "models/model_normalized.png"),
          "detail_selection": "baseline finite-difference energy; reconstructed foreground only; no GT/output selection",
          "views": []}
    rows = []
    for index, vi in enumerate(selected):
        cached = caches[vi]
        mask = cached["mask"].float()
        if getattr(args,"visual_protocol_data",None):
            frozen=[v for v in args.visual_protocol_data["objects"][name]["views"] if v["view"]==vi]
            if len(frozen)!=1:raise ValueError(f"No unique frozen ROI: {name} view {vi}")
            roi=tuple(frozen[0]["detail_box"]);frame=tuple(frozen[0]["foreground_box"])
            if resolution!=1024:raise ValueError("Frozen broad ROIs use the native 1024 frame")
        else:
            roi = select_detail_box(outputs["baseline"][index], mask, args.detail_size)
            frame = bbox(mask[0].numpy().astype(bool))
        if diagnostic == "unseen_object_validation":
            role = "reference angle / new object" if vi in config["train_views"] else "heldout angle / new object"
        else:
            role = "training camera" if vi in config["train_views"] else "unseen camera / trained object"
        record = {"view": vi, "role": role, "foreground_box": list(frame), "detail_box": list(roi)}
        display = {}
        for label in ("baseline", "restored"):
            expected = sample_atlas(textures[label], cached["uv"][None], mask[None], background=(0, 0, 0), wrap_uv=True)[0]
            diff = (outputs[label][index] - expected).abs()
            record[label + "_external_vs_cached_max_error"] = float(diff.max())
            record[label + "_external_vs_cached_mean_error"] = float((diff * mask).sum() / (mask.sum() * 3).clamp_min(1))
            if float(diff.max()) > args.identity_tolerance:
                raise RuntimeError(f"{name} {label} view {vi} mesh/render mismatch: {float(diff.max())}")
            display[label] = image(outputs[label][index] * mask + 1 - mask)
            display[label].save(out / f"view_{vi:03d}_{label}_1024.png")
            display[label].crop(roi).save(out / f"view_{vi:03d}_{label}_detail.png")
        labels_path = data_path / f"labels_eval/view_{vi:03d}.pt"
        if not labels_path.exists():
            labels_path = data_path / f"labels_train/view_{vi:03d}.pt"
        record["evaluation_labels_available"] = labels_path.exists()
        record["evaluation_label_path"] = str(labels_path) if labels_path.exists() else None
        if labels_path.exists():
            labels = load(labels_path)
            target = labels["target"].float()
            gt_mask = labels.get("gt_mask", mask).float()
            display["GT"] = image(target * gt_mask + 1 - gt_mask)
            display["GT"].save(out / f"view_{vi:03d}_GT_1024.png")
            display["GT"].crop(roi).save(out / f"view_{vi:03d}_GT_detail.png")
            valid = labels["valid"].float()
            x0, y0, x1, y1 = roi
            roi_valid = valid[:, y0:y1, x0:x1]
            for label in ("baseline", "restored"):
                err = (outputs[label][index] - target).abs()
                record[label + "_native1024_valid_mae"] = float((err * valid).sum() / (valid.sum() * 3).clamp_min(1))
                record[label + "_input_selected_roi_mae"] = float((err[:, y0:y1, x0:x1] * roi_valid).sum() / (roi_valid.sum() * 3).clamp_min(1))
        else:
            display["GT"] = Image.new("RGB", (resolution, resolution), "white")
        if coverage is not None:
            projected = sample_atlas(coverage, cached["uv"][None], mask[None], background=(0,), wrap_uv=True)[0]
            # Coverage boundaries are a diagnostic location, not a UV seam metric.
            from scipy.ndimage import binary_dilation, binary_erosion
            covered = (projected[0].numpy() > 0.5) & mask[0].numpy().astype(bool)
            boundary = (binary_dilation(covered, iterations=2) ^ binary_erosion(covered, iterations=2)) & mask[0].numpy().astype(bool)
            delta = (outputs["restored"][index] - outputs["baseline"][index]).abs().mean(0).numpy()
            record["coverage_boundary_pixels"] = int(boundary.sum())
            record["coverage_boundary_abs_change_mean"] = float(delta[boundary].mean()) if boundary.any() else None
            record["coverage_boundary_abs_change_p95"] = float(np.quantile(delta[boundary], .95)) if boundary.any() else None
        qa["views"].append(record)
        rows.append(dict(record, images=display))
    qa["passed"] = qa["exported_obj_matches_original_bytes"]
    (out / "qa.json").write_text(json.dumps(qa, indent=2) + "\n")
    panel(rows, out / "comparison.png", title=title)
    panel(rows, out / "detail_comparison.png", detail=True, title=title)
    print(json.dumps({"object": name, "passed": qa["passed"], "out": str(out), "views": len(rows)}), flush=True)
    return qa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--objects", nargs="+", help="Explicit object subset; defaults to all completed runs")
    parser.add_argument("--visual-protocol", type=Path, help="Frozen per-object input-selected regions")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--views", type=int, nargs="+")
    parser.add_argument("--detail-size", type=int, default=192)
    parser.add_argument("--identity-tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.visual_protocol_data = json.loads(args.visual_protocol.read_text()) if args.visual_protocol else None
    if (args.run_root / "resolved_run.json").exists() and (args.run_root / "models/model_normalized.obj").exists():
        runs = [args.run_root]
    else:
        runs = sorted(p.parent for p in args.run_root.rglob("resolved_run.json") if (p.parent / "models/model_normalized.obj").exists())
    if args.objects:
        if len(args.objects)!=len(set(args.objects)):raise ValueError("Duplicate objects")
        runs=[path for path in runs if path.name in args.objects]
        if {path.name for path in runs}!=set(args.objects):raise FileNotFoundError("Some explicitly requested objects are missing")
    if not runs:
        raise FileNotFoundError(f"No completed runs under {args.run_root}")
    for path in runs:
        run_one(path, args.dataset_root, args)


if __name__ == "__main__":
    main()
