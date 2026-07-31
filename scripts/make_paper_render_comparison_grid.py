#!/usr/bin/env python3
"""Paper-ready multi-method render comparison grids (corrected GT protocol)."""

from __future__ import annotations

import argparse
import csv
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GT_ROOT = ROOT / "datasets/google_scanned_objects/rendered_imgs_vflip_false"
# End-to-end PointDreamer-full (175) uses POCO geometry + its own UV atlas, so shapes /
# stripe orientation do not match the GT-wedge columns (PC / 172 / 176). For fair
# qualitative comparison use 167 atlasBake on the same wedge geometry instead.
DEFAULT_ATLAS_ROOT = (
    ROOT
    / "output/10_大狠劲视觉补图/167_VertexColorFusionFull54/"
    "full54_atlasBake_wedge_sub2_a000/rendered_imgs"
)
DEFAULT_PD_ROOT = (
    ROOT
    / "output/10_大狠劲视觉补图/175_PDFullBaselineFull54Corrected/"
    "full54_pointdreamer_full_eval_root/rendered_imgs"
)
DEFAULT_SCREEN_ROOT = (
    ROOT
    / "output/10_大狠劲视觉补图/161_ScreenSplatFull54MipmapOfficial/"
    "official_eval_full54_screen_splat_288_bicubic/rendered_imgs"
)
DEFAULT_PC_ROOT = (
    ROOT
    / "output/10_大狠劲视觉补图/166_PCNearestVertexColorFull54/"
    "full54_anchorGeom_pcNearestVertex_sub2/rendered_imgs"
)
DEFAULT_ROUTER172_ROOT = (
    ROOT
    / "output/10_大狠劲视觉补图/181_SyncDDNMRouterFull54/"
    "full54_pcDefault_syncScreenFallback_v1/rendered_imgs"
)
DEFAULT_FUSION176_ROOT = (
    ROOT
    / "output/10_大狠劲视觉补图/176_VertexFusionGateFull54/"
    "full54_vertex_fusion_b2_alpha_prior_pc/rendered_imgs"
)
DEFAULT_OURS179_ROOT = (
    ROOT
    / "output/10_大狠劲视觉补图/179_AutoLocalRefineFull54/"
    "full54_auto_local_refine_v1/rendered_imgs"
)
DEFAULT_OURS182_ROOT = (
    ROOT
    / "output/10_大狠劲视觉补图/189_GatherRouterRefine12Full54/"
    "full54_auto_local_refine_v1/rendered_imgs"
)
DEFAULT_174_ROOT = (
    ROOT
    / "output/10_大狠劲视觉补图/174_ClockDialDetailHybrid/"
    "full54_pc_screen_clockDialVertexBlend_a050/rendered_imgs"
)

PAPER_OBJECTS = [
    "Crosley_Alarm_Clock_Vintage_Metal",
    "Tag_Dishtowel_18_x_26",
    "Threshold_Porcelain_Teapot_White",
    "Sootheze_Toasty_Orca",
    "Threshold_Bead_Cereal_Bowl_White",
]


@dataclass(frozen=True)
class RenderSet:
    label: str
    root: Path


def find_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def image_path(root: Path, object_name: str, view_id: int) -> Path:
    obj_dir = root / "google_scanned_objects" / object_name
    for name in (f"albedo_{view_id:03d}.png", f"color_{view_id:03d}.png"):
        path = obj_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No albedo/color image for {object_name} view {view_id:03d} in {root}")


def load_rgba(root: Path, object_name: str, view_id: int, thumb: int) -> Image.Image:
    return Image.open(image_path(root, object_name, view_id)).convert("RGBA").resize((thumb, thumb), Image.Resampling.LANCZOS)


def composite_white(image: Image.Image) -> Image.Image:
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    background.alpha_composite(image)
    return background.convert("RGB")


def diff_image(gt_rgba: Image.Image, pred_rgba: Image.Image, gain: float = 4.0) -> Image.Image:
    gt_rgb = np.asarray(composite_white(gt_rgba)).astype(np.float32)
    pred_rgb = np.asarray(composite_white(pred_rgba)).astype(np.float32)
    gt_alpha = np.asarray(gt_rgba.getchannel("A")) > 0
    pred_alpha = np.asarray(pred_rgba.getchannel("A")) > 0
    mask = gt_alpha | pred_alpha
    error = np.abs(pred_rgb - gt_rgb).mean(axis=2) / 255.0
    heat = np.ones((*error.shape, 3), dtype=np.float32) * 238.0
    scaled = np.clip(error * gain, 0.0, 1.0)
    heat[..., 0] = 255.0
    heat[..., 1] = 255.0 * (1.0 - 0.70 * scaled)
    heat[..., 2] = 255.0 * (1.0 - scaled)
    heat[~mask] = np.array([238.0, 240.0, 243.0], dtype=np.float32)
    return Image.fromarray(np.clip(heat, 0, 255).astype(np.uint8), mode="RGB")


def draw_centered(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font: ImageFont.ImageFont, fill=(20, 20, 20)) -> None:
    left, top, right, bottom = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=2, align="center")
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    x = left + (right - left - width) / 2
    y = top + (bottom - top - height) / 2
    draw.multiline_text((x, y), text, font=font, fill=fill, spacing=2, align="center")


def wrap_label(text: str, width: int = 22, max_lines: int = 3) -> str:
    lines = textwrap.wrap(text.replace("_", " "), width=width)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".") + "..."
    return "\n".join(lines)


def make_grid(
    out_path: Path,
    title: str,
    objects: list[str],
    views: list[int],
    gt_root: Path,
    sets: list[RenderSet],
    diff_set: RenderSet,
    thumb: int,
) -> None:
    label_w = 240
    pad = 12
    cell_w = thumb + pad
    title_h = 48
    header_h = 52
    row_h = thumb + 36
    cols = [s.label for s in sets] + [f"abs diff\n({diff_set.label}) x4"]
    rows = [(obj, view) for obj in objects for view in views]
    width = label_w + len(cols) * cell_w + pad
    height = title_h + header_h + len(rows) * row_h + pad

    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    title_font = find_font(18)
    header_font = find_font(12)
    label_font = find_font(11)

    draw.rectangle((0, 0, width, title_h), fill=(31, 35, 42))
    draw.text((pad, 12), title, font=title_font, fill=(255, 255, 255))
    draw.text((pad, title_h + 16), "object / view", font=header_font, fill=(25, 30, 38))
    for col_idx, col in enumerate(cols):
        x0 = label_w + col_idx * cell_w
        draw_centered(draw, (x0, title_h, x0 + thumb, title_h + header_h), col, header_font)

    for row_idx, (object_name, view_id) in enumerate(rows):
        y0 = title_h + header_h + row_idx * row_h
        if row_idx % 2 == 0:
            draw.rectangle((0, y0, width, y0 + row_h), fill=(255, 255, 255))
        draw.multiline_text((pad, y0 + 10), f"{wrap_label(object_name)}\nview {view_id:03d}", font=label_font, fill=(32, 36, 44), spacing=2)

        gt_rgba = load_rgba(gt_root, object_name, view_id, thumb)
        diff_rgba = None
        for col_idx, render_set in enumerate(sets):
            x0 = label_w + col_idx * cell_w
            try:
                if render_set.label == "GT":
                    image = composite_white(gt_rgba)
                else:
                    rgba = load_rgba(render_set.root, object_name, view_id, thumb)
                    image = composite_white(rgba)
                    if render_set.label == diff_set.label:
                        diff_rgba = rgba
            except FileNotFoundError as exc:
                image = Image.new("RGB", (thumb, thumb), (230, 232, 235))
                draw_centered(draw, (x0, y0 + 8, x0 + thumb, y0 + 8 + thumb), "missing", header_font, fill=(130, 35, 35))
                print(f"[warn] {exc}")
                continue
            canvas.paste(image, (x0, y0 + 8))

        x0 = label_w + len(sets) * cell_w
        if diff_rgba is not None:
            canvas.paste(diff_image(gt_rgba, diff_rgba), (x0, y0 + 8))
        else:
            draw_centered(draw, (x0, y0 + 8, x0 + thumb, y0 + 8 + thumb), "missing", header_font, fill=(130, 35, 35))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[done] {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "docs/paper/figures"))
    parser.add_argument("--gt-root", default=str(DEFAULT_GT_ROOT))
    parser.add_argument("--atlas-root", default=str(DEFAULT_ATLAS_ROOT))
    parser.add_argument("--pd-root", default=str(DEFAULT_PD_ROOT), help="End-to-end POCO PointDreamer-full (175); not used in default matched-geo grid.")
    parser.add_argument("--screen-root", default=str(DEFAULT_SCREEN_ROOT))
    parser.add_argument("--pc-root", default=str(DEFAULT_PC_ROOT))
    parser.add_argument("--router172-root", default=str(DEFAULT_ROUTER172_ROOT))
    parser.add_argument("--fusion176-root", default=str(DEFAULT_FUSION176_ROOT))
    parser.add_argument("--hybrid174-root", default=str(DEFAULT_174_ROOT))
    parser.add_argument("--ours179-root", default=str(DEFAULT_OURS179_ROOT))
    parser.add_argument("--ours182-root", default=str(DEFAULT_OURS182_ROOT))
    parser.add_argument(
        "--include-pd-full",
        action="store_true",
        help="Also emit a separate overview that includes end-to-end PointDreamer-full (POCO geo).",
    )
    parser.add_argument("--objects", nargs="+", default=PAPER_OBJECTS)
    parser.add_argument("--views", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--thumb", type=int, default=144)
    args = parser.parse_args()

    gt_root = Path(args.gt_root)
    # Matched-geometry qualitative grid (same wedge/anchor family as PC/172/182).
    sets = [
        RenderSet("GT", gt_root),
        RenderSet("Baseline\n(PointDreamer)", Path(args.atlas_root)),
        RenderSet("Screen-Splat\n288", Path(args.screen_root)),
        RenderSet("181 router", Path(args.router172_root)),
        RenderSet("174 clock\nblend", Path(args.hybrid174_root)),
        RenderSet("Ours 189", Path(args.ours182_root)),
    ]
    diff_set = sets[-1]
    out_dir = Path(args.out_dir)

    overview = out_dir / "fig_render_comparison_overview.png"
    make_grid(
        overview,
        "Corrected-GT Full54: GT / Baseline / Screen-Splat / 181 / 174 / Ours 189",
        list(args.objects),
        list(args.views),
        gt_root,
        sets,
        diff_set,
        args.thumb,
    )

    for object_name in args.objects[:3]:
        detail = out_dir / f"fig_render_comparison_{object_name}.png"
        make_grid(
            detail,
            f"Render comparison: {object_name.replace('_', ' ')}",
            [object_name],
            list(args.views),
            gt_root,
            sets,
            diff_set,
            max(args.thumb, 200),
        )

    manifest = out_dir / "render_comparison_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["figure", "objects", "views", "columns"])
        writer.writeheader()
        writer.writerow(
            {
                "figure": overview.name,
                "objects": ";".join(args.objects),
                "views": ";".join(str(v) for v in args.views),
                "columns": ";".join(s.label.replace("\n", " ") for s in sets),
            }
        )

    if args.include_pd_full:
        # Diagnostic only: end-to-end POCO PointDreamer-full does not share GT-wedge geometry.
        pd_sets = [
            RenderSet("GT", gt_root),
            RenderSet("PointDreamer\nfull (POCO)", Path(args.pd_root)),
            RenderSet("Baseline\n(PointDreamer)", Path(args.atlas_root)),
            RenderSet("Screen-Splat\n288", Path(args.screen_root)),
            RenderSet("176 B2\nalpha-prior", Path(args.fusion176_root)),
        ]
        pd_overview = out_dir / "fig_render_comparison_with_pd_full_poco.png"
        make_grid(
            pd_overview,
            "Diagnostic: PointDreamer-full uses POCO geo (shapes may not match GT-wedge columns)",
            list(args.objects[:3]),
            list(args.views),
            gt_root,
            pd_sets,
            pd_sets[-1],
            args.thumb,
        )
        with manifest.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=["figure", "objects", "views", "columns"]).writerow(
                {
                    "figure": pd_overview.name,
                    "objects": ";".join(args.objects[:3]),
                    "views": ";".join(str(v) for v in args.views),
                    "columns": ";".join(s.label.replace("\n", " ") for s in pd_sets),
                }
            )

    print(f"[done] {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
