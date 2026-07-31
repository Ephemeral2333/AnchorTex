#!/usr/bin/env python3
"""Paper Figure: input-density bound, in the same style as fig_unified_innovations.

Layout
------
Top band  : short claim + LPIPS note
Bottom    : qualitative rows (same three objects as the unified figure)
            GT | Baseline | Screen-Splat | Gather 30k | Gather 500k | Ours 189

Gather columns use NO generative model (nearest hole-fill). Geometry is fixed to the
185 POCO mesh. The 500k column is analysis-only (outside the 30k benchmark budget).
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "output/10_大狠劲视觉补图/191_InputDensityStudy/multi"

DEFAULT_GT = ROOT / "datasets/google_scanned_objects/rendered_imgs_vflip_false"
DEFAULT_BASELINE = (
    ROOT
    / "output/10_大狠劲视觉补图/167_VertexColorFusionFull54/"
    "full54_atlasBake_wedge_sub2_a000/rendered_imgs"
)
DEFAULT_SCREEN = (
    ROOT
    / "output/10_大狠劲视觉补图/161_ScreenSplatFull54MipmapOfficial/"
    "official_eval_full54_screen_splat_288_bicubic/rendered_imgs"
)
DEFAULT_GATHER30 = STUDY / "render_pc30000/rendered_imgs"
DEFAULT_GATHER500 = STUDY / "render_pc500000/rendered_imgs"
DEFAULT_OURS = (
    ROOT
    / "output/10_大狠劲视觉补图/189_GatherRouterRefine12Full54/"
    "full54_auto_local_refine_v1/rendered_imgs"
)

CASES = [
    ("Crosley_Alarm_Clock_Vintage_Metal", 10, "high-frequency dial"),
    ("Tag_Dishtowel_18_x_26", 5, "woven towel pattern"),
    ("Threshold_Porcelain_Teapot_White", 5, "smooth porcelain"),
]

COL_DEFS = [
    ("GT", "ground truth"),
    ("Baseline", "old atlas bake"),
    ("Screen-Splat\n(push)", "screen→UV scatter"),
    ("Gather 30k\n(no diffusion)", "benchmark budget"),
    ("Gather 500k\n(no diffusion)", "analysis · denser PC"),
    ("Ours 189\n(Inn. 1+2)", "vertex protocol SOTA"),
]

ANALYSIS_COLS = (3, 4)  # Gather density columns
OURS_COL = 5


def find_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_rgb(root: Path, object_name: str, view_id: int, size: int) -> Image.Image:
    obj = root / "google_scanned_objects" / object_name
    path = obj / f"albedo_{view_id:03d}.png"
    if not path.exists():
        path = obj / f"color_{view_id:03d}.png"
    im = Image.open(path).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    return bg.convert("RGB")


def draw_centered(draw, box, text, font, fill=(20, 20, 20)) -> None:
    l, t, r, b = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=2, align="center")
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.multiline_text(
        (l + (r - l - tw) / 2, t + (b - t - th) / 2),
        text, font=font, fill=fill, spacing=2, align="center",
    )


def rounded_box(draw, box, fill, outline, radius=12, width=2) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def draw_band(canvas: Image.Image, y0: int, width: int, pad: int) -> int:
    draw = ImageDraw.Draw(canvas)
    title_font = find_font(20)
    small = find_font(12)
    band_h = 118
    draw.rectangle((0, y0, width, y0 + band_h), fill=(32, 36, 42))
    draw.text(
        (pad, y0 + 14),
        "Dial blur is an input-sampling bound — denser input, same Gather, no generative model",
        font=title_font, fill=(255, 255, 255),
    )
    draw.multiline_text(
        (pad, y0 + 46),
        "Blue columns: Surface-Gather with nearest hole-fill only (geometry fixed to 185 POCO).\n"
        "At 30k the dial carries 0.24 pts/covered-px (no legible glyph); at 500k LPIPS on the clock\n"
        "falls 0.0514 → 0.0340 vs 185's 0.0543. Orange = deployed Ours 189 (vertex FID 42.27).",
        font=small, fill=(196, 202, 212), spacing=4,
    )
    return y0 + band_h


def make_figure(
    out_path: Path,
    cases,
    gt_root, baseline_root, screen_root, gather30_root, gather500_root, ours_root,
    thumb: int,
) -> None:
    pad = 14
    label_w = 200
    header_h = 70
    band_h = 118
    n_cols = len(COL_DEFS)
    n_rows = len(cases)
    cell_w = thumb + pad
    row_h = thumb + 36
    width = label_w + n_cols * cell_w + pad
    height = band_h + header_h + n_rows * row_h + pad + 28

    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    y = draw_band(canvas, 0, width, pad)

    header_font = find_font(13)
    sub_font = find_font(10)
    label_font = find_font(12)
    header_fills = [
        (235, 236, 238),
        (235, 236, 238),
        (235, 236, 238),
        (220, 236, 250),  # Gather 30k
        (220, 236, 250),  # Gather 500k
        (255, 236, 214),  # Ours
    ]
    for i, ((title, subtitle), fill) in enumerate(zip(COL_DEFS, header_fills)):
        x0 = label_w + i * cell_w
        draw.rectangle((x0, y, x0 + thumb, y + header_h - 4), fill=fill)
        draw_centered(draw, (x0, y + 4, x0 + thumb, y + 40), title, header_font, fill=(25, 30, 38))
        draw_centered(draw, (x0, y + 40, x0 + thumb, y + header_h - 8), subtitle, sub_font, fill=(90, 95, 105))
    draw.text((pad, y + 24), "object / view", font=header_font, fill=(40, 44, 52))
    y += header_h

    roots = [gt_root, baseline_root, screen_root, gather30_root, gather500_root, ours_root]
    for row_i, (obj, view, note) in enumerate(cases):
        if row_i % 2 == 0:
            draw.rectangle((0, y, width, y + row_h), fill=(255, 255, 255))
        short = textwrap.fill(obj.replace("_", " "), width=22)
        draw.multiline_text(
            (pad, y + 18),
            f"{short}\nview {view:03d}\n{note}",
            font=label_font, fill=(35, 38, 45), spacing=3,
        )
        for col, root in enumerate(roots):
            x0 = label_w + col * cell_w
            try:
                img = load_rgb(root, obj, view, thumb)
            except FileNotFoundError:
                img = Image.new("RGB", (thumb, thumb), (230, 232, 235))
                d = ImageDraw.Draw(img)
                draw_centered(d, (0, 0, thumb, thumb), "missing", header_font, fill=(140, 40, 40))
            canvas.paste(img, (x0, y + 8))
            if col in ANALYSIS_COLS or col == OURS_COL:
                color = (46, 110, 168) if col in ANALYSIS_COLS else (180, 110, 40)
                draw.rectangle((x0 - 1, y + 7, x0 + thumb, y + 8 + thumb), outline=color, width=2)
        y += row_h

    foot = find_font(11)
    draw.text(
        (pad, height - 22),
        "Blue = analysis Gather (no diffusion; 500k outside 30k budget) · Orange = Ours 189. "
        "Meshes: output/10_大狠劲视觉补图/191_InputDensityStudy/multi/meshes_for_view/",
        font=foot, fill=(100, 105, 112),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[done] {out_path}  ({canvas.size[0]}x{canvas.size[1]})")


def make_per_object_detail(
    out_dir: Path,
    cases,
    gt_root, baseline_root, screen_root, gather30_root, gather500_root, ours_root,
    views, thumb: int,
) -> None:
    header_font = find_font(14)
    sub_font = find_font(11)
    label_font = find_font(12)
    for obj, _default_view, note in cases:
        pad = 12
        label_w = 90
        header_h = 58
        n_cols = len(COL_DEFS)
        n_rows = len(views)
        cell_w = thumb + pad
        row_h = thumb + 16
        width = label_w + n_cols * cell_w + pad
        height = 40 + header_h + n_rows * row_h + pad
        canvas = Image.new("RGB", (width, height), (247, 248, 250))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, width, 40), fill=(32, 36, 42))
        draw.text(
            (pad, 10),
            f"{obj.replace('_', ' ')}  |  input-density scaling (Gather, no diffusion)  ({note})",
            font=header_font, fill=(255, 255, 255),
        )
        y = 40
        fills = [
            (235, 236, 238), (235, 236, 238), (235, 236, 238),
            (220, 236, 250), (220, 236, 250), (255, 236, 214),
        ]
        for i, ((title, _), fill) in enumerate(zip(COL_DEFS, fills)):
            x0 = label_w + i * cell_w
            draw.rectangle((x0, y, x0 + thumb, y + header_h - 4), fill=fill)
            draw_centered(draw, (x0, y + 8, x0 + thumb, y + header_h - 8), title, sub_font)
        y += header_h
        roots = [gt_root, baseline_root, screen_root, gather30_root, gather500_root, ours_root]
        for view in views:
            draw.text((pad, y + thumb // 2 - 8), f"v{view:03d}", font=label_font, fill=(40, 44, 52))
            for col, root in enumerate(roots):
                x0 = label_w + col * cell_w
                try:
                    img = load_rgb(root, obj, view, thumb)
                except FileNotFoundError:
                    img = Image.new("RGB", (thumb, thumb), (230, 232, 235))
                canvas.paste(img, (x0, y + 4))
            y += row_h
        out = out_dir / f"fig_input_density_{obj}.png"
        canvas.save(out)
        print(f"[done] {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "docs/paper/figures"))
    parser.add_argument("--gt-root", default=str(DEFAULT_GT))
    parser.add_argument("--baseline-root", default=str(DEFAULT_BASELINE))
    parser.add_argument("--screen-root", default=str(DEFAULT_SCREEN))
    parser.add_argument("--gather30-root", default=str(DEFAULT_GATHER30))
    parser.add_argument("--gather500-root", default=str(DEFAULT_GATHER500))
    parser.add_argument("--ours-root", default=str(DEFAULT_OURS))
    parser.add_argument("--thumb", type=int, default=280)
    parser.add_argument("--detail-thumb", type=int, default=160)
    parser.add_argument("--detail-views", nargs="+", type=int, default=[1, 5, 10])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    roots = dict(
        gt_root=Path(args.gt_root),
        baseline_root=Path(args.baseline_root),
        screen_root=Path(args.screen_root),
        gather30_root=Path(args.gather30_root),
        gather500_root=Path(args.gather500_root),
        ours_root=Path(args.ours_root),
    )
    make_figure(out_dir / "fig_input_density_scaling.png", CASES, thumb=args.thumb, **roots)
    make_per_object_detail(
        out_dir, CASES, views=list(args.detail_views), thumb=args.detail_thumb, **roots,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
