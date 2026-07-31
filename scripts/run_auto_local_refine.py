#!/usr/bin/env python3
"""179: Automatic no-GT local SD refine (generalizes 07/08 dial refine).

For each object:
  1. Score 8 views by Sobel energy inside foreground_mask (buffers or 175 inpainted).
  2. Pick best view; locate crop center at HF peak; circular crop.
  3. SD inpaint at 768; paste back → full_view_refined.png.

No object-name hardcoding. Porcelain-like / low-HF objects can be skipped via
--min-view-score / --max-objects gates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parents[1]


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def load_mask(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return arr > 0.5


def sobel_mag(rgb: np.ndarray) -> np.ndarray:
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # simple Sobel
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    def conv(img, k):
        from numpy.lib.stride_tricks import sliding_window_view

        pad = np.pad(img, 1, mode="edge")
        windows = sliding_window_view(pad, (3, 3))
        return np.einsum("ij,hwij->hw", k, windows)

    gx = conv(gray, kx)
    gy = conv(gray, ky)
    return np.sqrt(gx * gx + gy * gy)


def score_view(rgb: np.ndarray, fg: np.ndarray) -> dict[str, float]:
    """Return mean HF and localized peak-to-mean (compact detail island cue)."""
    from scipy.ndimage import gaussian_filter

    mag = sobel_mag(rgb)
    if fg is not None and fg.any():
        vals = mag[fg]
        mean_hf = float(vals.mean())
        blur = gaussian_filter(mag * fg.astype(np.float32), sigma=3.0)
        peak = float(blur.max())
    else:
        mean_hf = float(mag.mean())
        blur = gaussian_filter(mag, sigma=3.0)
        peak = float(blur.max())
    peak_ratio = peak / max(mean_hf, 1e-6)
    # Compact-detail gate:
    # - reject porcelain/noise (very low mean HF but huge peak_ratio)
    # - reject globally busy textures (towels: high mean HF, low peak_ratio)
    # - rank survivors by absolute peak strength
    # Compact island: mid mean-HF, moderate peak_ratio (not porcelain noise, not towel).
    if mean_hf < 0.10 or mean_hf > 0.40 or peak_ratio < 3.0 or peak_ratio > 12.0:
        localized = 0.0
    else:
        localized = float(peak)
    return {"mean_hf": mean_hf, "peak": peak, "peak_ratio": peak_ratio, "localized": float(localized)}


def auto_crop_box(rgb: np.ndarray, fg: np.ndarray, radius: float, padding: float) -> tuple[int, int, int, int, float, float]:
    h, w = rgb.shape[:2]
    mag = sobel_mag(rgb)
    if fg is not None and fg.any():
        mag = mag * fg.astype(np.float32)
    # blur to find blob center
    from scipy.ndimage import gaussian_filter

    blur = gaussian_filter(mag, sigma=3.0)
    cy, cx = np.unravel_index(int(np.argmax(blur)), blur.shape)
    cx_n, cy_n = cx / w, cy / h
    half = (radius + padding) * min(h, w)
    left = int(round(cx - half))
    top = int(round(cy - half))
    right = int(round(cx + half))
    bottom = int(round(cy + half))
    left = max(0, left)
    top = max(0, top)
    right = min(w, right)
    bottom = min(h, bottom)
    return left, top, right, bottom, float(cx_n), float(cy_n)


def circular_mask(size: int, radius_ratio: float = 0.44) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    r = radius_ratio * size
    cx = cy = size / 2
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    return mask


def paste_refined(
    full: Image.Image,
    local: Image.Image,
    box: tuple[int, int, int, int],
    feather: int = 2,
    keep_hires: bool = False,
) -> Image.Image:
    """Paste a refined local crop back into the full view.

    If keep_hires=True, upscale the full view so the crop region matches
    `local.size` before pasting — preserves SD refine detail instead of
    crushing e.g. 768px back down to a ~178px crop.
    """
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    if keep_hires and w > 0 and h > 0:
        scale = min(local.size[0] / w, local.size[1] / h)
        if scale > 1.01:
            new_w = max(1, int(round(full.width * scale)))
            new_h = max(1, int(round(full.height * scale)))
            full = full.resize((new_w, new_h), Image.Resampling.LANCZOS)
            left = int(round(left * scale))
            top = int(round(top * scale))
            right = int(round(right * scale))
            bottom = int(round(bottom * scale))
            w, h = right - left, bottom - top
    local_r = local.resize((w, h), Image.Resampling.LANCZOS)
    mask = circular_mask(max(w, h)).resize((w, h), Image.Resampling.BILINEAR)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
    out = full.copy()
    out.paste(local_r, (left, top), mask)
    return out


def list_objects(buffer_root: Path) -> list[str]:
    names = []
    for p in sorted(buffer_root.iterdir()):
        if p.is_dir() and p.name.endswith("_training_buffers"):
            names.append(p.name[: -len("_training_buffers")])
    return names


def view_paths(buffer_root: Path, name: str, view_idx: int) -> dict[str, Path]:
    vdir = buffer_root / f"{name}_training_buffers" / "views" / f"view_{view_idx:02d}"
    return {
        "sparse": vdir / "sparse_rgb.png",
        "fg": vdir / "foreground_mask.png",
        "gt": vdir / "dense_rgb_gt.png",
    }


def inpainted_path(runs_root: Path, name: str, view_idx: int) -> Path:
    return runs_root / f"{name}_pointdreamer_full_full54" / "others" / f"{view_idx}_inpainted.png"


def select_objects(
    scores: list[dict],
    router_labels: dict[str, str],
    min_view_score: float,
    max_objects: int,
    pc_std: dict[str, float] | None = None,
    min_pc_std: float = 0.10,
) -> list[dict]:
    cand = []
    for s in scores:
        name = s["object"]
        if router_labels.get(name, "pcExpert") != "pcExpert":
            continue
        if s["best_score"] < min_view_score:
            continue
        # Flat PC color ⇒ porcelain / smooth; local SD refine usually hurts.
        if pc_std is not None and pc_std.get(name, 1.0) < min_pc_std:
            continue
        cand.append(s)
    # Rank by detail-rich compact views (mean_hf among gated localized survivors).
    cand.sort(key=lambda x: (-x.get("best_mean_hf", 0.0), -x.get("best_localized", 0.0)))
    return cand[:max_objects]


def run_sd_inpaint(
    init_crop: Image.Image,
    mask: Image.Image,
    prompt: str,
    negative: str,
    model_id: str,
    steps: int,
    guidance: float,
    strength: float,
    seed: int,
    device: str,
) -> Image.Image:
    import torch
    from diffusers import AutoPipelineForInpainting

    pipe = AutoPipelineForInpainting.from_pretrained(model_id, torch_dtype=torch.float16)
    pipe = pipe.to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = pipe(
        prompt=prompt,
        negative_prompt=negative,
        image=init_crop.convert("RGB"),
        mask_image=mask,
        num_inference_steps=steps,
        guidance_scale=guidance,
        strength=strength,
        generator=gen,
    ).images[0]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--buffer-root",
        default="datasets/surface_texture_adapter/04_gso_full",
    )
    parser.add_argument(
        "--pd-runs-root",
        default=(
            "output/10_大狠劲视觉补图/175_PDFullBaselineFull54Corrected/"
            "pointdreamer_full_full54_runs"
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
        default="output/10_大狠劲视觉补图/179_AutoLocalRefineFull54/refines",
    )
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument(
        "--min-view-score",
        type=float,
        default=0.0,
        help="Minimum localized score gate (0 keeps ranking-only top-k).",
    )
    parser.add_argument("--max-objects", type=int, default=8)
    parser.add_argument("--crop-radius", type=float, default=0.33)
    parser.add_argument("--crop-padding", type=float, default=0.05)
    parser.add_argument("--local-size", type=int, default=768)
    parser.add_argument("--strength", type=float, default=0.15)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--model-id", default="runwayml/stable-diffusion-inpainting")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--keep-hires",
        action="store_true",
        help="Upscale full view before pasting so the 768px refine is not crushed back to the tiny crop.",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "a sharp close-up photo of detailed object surface, crisp high-frequency texture, "
            "clean edges, photorealistic, high resolution"
        ),
    )
    parser.add_argument(
        "--negative-prompt",
        default="blurry, distorted, warped text, cartoon, painting, messy marks, artifacts",
    )
    parser.add_argument("--objects", nargs="*", default=None, help="Optional subset; still no hardcode in default path.")
    args = parser.parse_args()

    import csv

    buffer_root = Path(args.buffer_root)
    runs_root = Path(args.pd_runs_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    router_labels = {}
    with Path(args.router_stats_csv).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            router_labels[row["object"]] = row["selected_label"]

    pc_std: dict[str, float] = {}
    stats_168 = Path(
        "output/10_大狠劲视觉补图/168_NoGTVertexRouterFull54/"
        "full54_noGT_lowVarConsistency_v1/no_gt_vertex_color_router_stats.csv"
    )
    if stats_168.is_file():
        with stats_168.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pc_std[row["object"]] = float(row["pc_std"])

    objects = list_objects(buffer_root)
    if args.objects:
        keep = set(args.objects)
        objects = [o for o in objects if o in keep]

    scores = []
    for name in objects:
        best = None
        per_view = []
        for vi in range(8):
            vp = view_paths(buffer_root, name, vi)
            if not vp["sparse"].is_file() or not vp["fg"].is_file():
                continue
            # prefer 175 inpainted as init/score source when present
            init_p = inpainted_path(runs_root, name, vi)
            rgb = load_rgb(init_p if init_p.is_file() else vp["sparse"])
            fg = load_mask(vp["fg"])
            sc = score_view(rgb, fg)
            per_view.append({"view": vi, **sc})
            # Prefer compact islands on detail-rich views (mean_hf breaks peak ties).
            key = sc["localized"] * (0.5 + sc["mean_hf"])
            if best is None or key > best.get("key", -1.0):
                best = {
                    "view": vi,
                    "score": sc["mean_hf"],
                    "localized": sc["localized"],
                    "peak_ratio": sc["peak_ratio"],
                    "key": key,
                    "init": str(init_p if init_p.is_file() else vp["sparse"]),
                }
        if best is None:
            continue
        row = {
            "object": name,
            "label": router_labels.get(name, "pcExpert"),
            "best_view": best["view"],
            "best_score": best["localized"],
            "best_mean_hf": best["score"],
            "best_localized": best["localized"],
            "best_peak_ratio": best["peak_ratio"],
            "best_init": best["init"],
            "per_view": per_view,
        }
        scores.append(row)
        print(
            f"[score] {name} view={best['view']} localized={best['localized']:.5f} "
            f"mean_hf={best['score']:.5f} peak_ratio={best['peak_ratio']:.3f} label={row['label']}",
            flush=True,
        )

    scores.sort(key=lambda x: -x["best_localized"])
    (out_root / "view_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")

    selected = select_objects(
        scores, router_labels, args.min_view_score, args.max_objects, pc_std=pc_std, min_pc_std=0.10
    )
    (out_root / "selected_objects.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(f"[select] {len(selected)} objects: {[s['object'] for s in selected]}", flush=True)
    if args.score_only:
        return 0

    # Lazy-load SD once
    pipe = None
    for s in selected:
        name = s["object"]
        vi = int(s["best_view"])
        obj_out = out_root / name / f"view_{vi:02d}"
        obj_out.mkdir(parents=True, exist_ok=True)
        init_path = Path(s["best_init"])
        vp = view_paths(buffer_root, name, vi)
        full = Image.open(init_path).convert("RGB")
        rgb = np.asarray(full, dtype=np.float32) / 255.0
        fg = load_mask(vp["fg"]) if vp["fg"].is_file() else np.ones(rgb.shape[:2], dtype=bool)
        box = auto_crop_box(rgb, fg, args.crop_radius, args.crop_padding)
        left, top, right, bottom, cx_n, cy_n = box
        crop = full.crop((left, top, right, bottom)).resize((args.local_size, args.local_size), Image.Resampling.LANCZOS)
        mask = circular_mask(args.local_size)
        crop.save(obj_out / "dial_crop_input.png")
        mask.save(obj_out / "dial_crop_mask.png")

        if pipe is None:
            import torch
            from diffusers import AutoPipelineForInpainting

            print(f"[sd] loading {args.model_id}", flush=True)
            pipe = AutoPipelineForInpainting.from_pretrained(args.model_id, torch_dtype=torch.float16)
            pipe = pipe.to(args.device)

        import torch

        gen = torch.Generator(device=args.device).manual_seed(args.seed)
        refined_local = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            image=crop.convert("RGB"),
            mask_image=mask,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            strength=args.strength,
            generator=gen,
        ).images[0]
        refined_local.save(obj_out / "dial_crop_refined.png")
        refined_full = paste_refined(
            full, refined_local, (left, top, right, bottom), keep_hires=bool(args.keep_hires)
        )
        refined_full.save(obj_out / "full_view_refined.png")
        meta = {
            "object": name,
            "view": vi,
            "init_image": str(init_path),
            "box": [left, top, right, bottom],
            "center_xy_norm": [cx_n, cy_n],
            "view_score": s["best_score"],
            "local_size": args.local_size,
            "keep_hires": bool(args.keep_hires),
            "refined_full_size": list(refined_full.size),
            "strength": args.strength,
            "steps": args.steps,
            "seed": args.seed,
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
        }
        (obj_out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[refine] {name} view={vi} box={meta['box']}", flush=True)

    print(f"[done] refines -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
