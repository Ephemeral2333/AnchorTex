#!/usr/bin/env python3
"""Paper Figure: both innovations on one canvas (pipeline + qualitative grid).

Layout
------
Top band  : method pipeline (Inn.1 Surface-Gather → Inn.2 Auto Local Refine)
Bottom    : qualitative rows
            GT | Baseline | Screen-Splat (push) | 181 router | Ours 189 (Inn.1+2)

This is the single figure to put in the paper as the combined-method showcase.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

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
DEFAULT_ROUTER = (
    ROOT
    / "output/10_大狠劲视觉补图/181_SyncDDNMRouterFull54/"
    "full54_pcDefault_syncScreenFallback_v1/rendered_imgs"
)
DEFAULT_GATHER = (
    ROOT
    / "output/10_大狠劲视觉补图/185_SurfaceGatherFull54/"
    "official_eval/rendered_imgs"
)
DEFAULT_OURS = (
    ROOT
    / "output/10_大狠劲视觉补图/189_GatherRouterRefine12Full54/"
    "full54_auto_local_refine_v1/rendered_imgs"
)

CASES = [
    ("Crosley_Alarm_Clock_Vintage_Metal", 10, "high-frequency dial"),
    ("Tag_Dishtowel_18_x_26", 5, "towel (189 kept)"),
    ("Threshold_Porcelain_Teapot_White", 5, "smooth porcelain"),
]

COL_DEFS = [
    ("GT", "ground truth"),
    ("Baseline", "old atlas bake"),
    ("Screen-Splat\n(push)", "screen→UV scatter"),
    ("Surface-Gather\n(Inn. 1, UV)", "texel-wise pull"),
    ("181 router", "PC default + Sync Screen"),
    ("Ours 189\n(Inn. 1+2)", "Gather router + local SD"),
]

# Innovation-1 columns get a blue outline, the deployed "Ours" column an orange one.
INN1_COLS = (2, 3)
OURS_COL = 5


def find_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_rgb(root: Path, object_name: str, view_id: int, size: int, *, alpha_heat: bool = False) -> Image.Image:
    if alpha_heat:
        path = root / object_name / f"albedo_{view_id:03d}.png"
        if not path.exists():
            path = root / object_name / f"color_{view_id:03d}.png"
    else:
        obj = root / "google_scanned_objects" / object_name
        path = obj / f"albedo_{view_id:03d}.png"
        if not path.exists():
            path = obj / f"color_{view_id:03d}.png"
    im = Image.open(path).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    return bg.convert("RGB")


def rounded_box(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill, outline, radius: int = 14, width: int = 2) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def draw_centered(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill=(20, 20, 20)) -> None:
    l, t, r, b = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=2, align="center")
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = l + (r - l - tw) / 2
    y = t + (b - t - th) / 2
    draw.multiline_text((x, y), text, font=font, fill=fill, spacing=2, align="center")


def draw_pipeline(canvas: Image.Image, y0: int, width: int, pad: int) -> int:
    """Draw pipeline band; return y after the band."""
    draw = ImageDraw.Draw(canvas)
    title_font = find_font(20)
    box_font = find_font(13)
    small_font = find_font(11)
    band_h = 168
    draw.rectangle((0, y0, width, y0 + band_h), fill=(32, 36, 42))
    draw.text((pad, y0 + 12), "Our method = Innovation 1 + Innovation 2 (one pipeline)", font=title_font, fill=(255, 255, 255))

    stages = [
        ("Input", "colored PC\n+ mesh", (70, 78, 90), (210, 214, 220)),
        ("Views", "Surface-\nControlNet", (70, 78, 90), (210, 214, 220)),
        ("Inn. 1", "Surface-Gather\npull→UV", (46, 110, 168), (230, 242, 255)),
        ("Router", "PC-default\n(+ Gather Screen)", (70, 78, 90), (210, 214, 220)),
        ("Inn. 2", "Auto local\nSD refine", (160, 96, 40), (255, 240, 220)),
        ("Output", "textured\nmesh", (56, 120, 72), (230, 250, 232)),
    ]
    n = len(stages)
    gap = 18
    usable = width - 2 * pad - (n - 1) * gap
    box_w = usable // n
    box_h = 78
    y_box = y0 + 52
    for i, (tag, body, edge, fill) in enumerate(stages):
        x = pad + i * (box_w + gap)
        rounded_box(draw, (x, y_box, x + box_w, y_box + box_h), fill=fill, outline=edge, radius=12, width=3)
        draw_centered(draw, (x, y_box + 6, x + box_w, y_box + 28), tag, box_font, fill=edge)
        draw_centered(draw, (x, y_box + 30, x + box_w, y_box + box_h - 4), body, small_font, fill=(35, 38, 44))
        if i < n - 1:
            ax0 = x + box_w + 3
            ax1 = x + box_w + gap - 3
            mid = y_box + box_h // 2
            draw.line((ax0, mid, ax1 - 6, mid), fill=(200, 205, 212), width=3)
            draw.polygon([(ax1, mid), (ax1 - 8, mid - 5), (ax1 - 8, mid + 5)], fill=(200, 205, 212))

    draw.text(
        (pad, y0 + band_h - 22),
        "Inn.1 builds Surface-Gather/Sync textures; Inn.2 auto-selects compact HF views, SD-refines (keep-hires), and blends onto the Gather-screen router.",
        font=small_font,
        fill=(180, 185, 192),
    )
    return y0 + band_h


def make_figure(
    out_path: Path,
    cases: list[tuple[str, int, str]],
    gt_root: Path,
    baseline_root: Path,
    screen_root: Path,
    gather_root: Path,
    router_root: Path,
    ours_root: Path,
    thumb: int,
) -> None:
    pad = 14
    label_w = 200
    header_h = 70
    title_pipeline_reserve = 168
    n_cols = len(COL_DEFS)
    n_rows = len(cases)
    cell_w = thumb + pad
    row_h = thumb + 36
    width = label_w + n_cols * cell_w + pad
    height = title_pipeline_reserve + header_h + n_rows * row_h + pad + 28

    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    y = draw_pipeline(canvas, 0, width, pad)

    header_font = find_font(13)
    sub_font = find_font(10)
    label_font = find_font(12)
    # column headers with innovation tint
    header_fills = [
        (235, 236, 238),
        (235, 236, 238),
        (220, 236, 250),  # Inn.1 push
        (220, 236, 250),  # Inn.1 pull
        (235, 236, 238),  # 181
        (255, 236, 214),  # Ours 189
    ]
    for i, ((title, subtitle), fill) in enumerate(zip(COL_DEFS, header_fills)):
        x0 = label_w + i * cell_w
        draw.rectangle((x0, y, x0 + thumb, y + header_h - 4), fill=fill)
        draw_centered(draw, (x0, y + 4, x0 + thumb, y + 40), title, header_font, fill=(25, 30, 38))
        draw_centered(draw, (x0, y + 40, x0 + thumb, y + header_h - 8), subtitle, sub_font, fill=(90, 95, 105))
    draw.text((pad, y + 24), "object / view", font=header_font, fill=(40, 44, 52))
    y += header_h

    roots = [gt_root, baseline_root, screen_root, gather_root, router_root, ours_root]
    for row_i, (obj, view, note) in enumerate(cases):
        if row_i % 2 == 0:
            draw.rectangle((0, y, width, y + row_h), fill=(255, 255, 255))
        short = textwrap.fill(obj.replace("_", " "), width=22)
        draw.multiline_text((pad, y + 18), f"{short}\nview {view:03d}\n{note}", font=label_font, fill=(35, 38, 45), spacing=3)
        for col, root in enumerate(roots):
            x0 = label_w + col * cell_w
            try:
                img = load_rgb(root, obj, view, thumb)
            except FileNotFoundError:
                img = Image.new("RGB", (thumb, thumb), (230, 232, 235))
                d = ImageDraw.Draw(img)
                draw_centered(d, (0, 0, thumb, thumb), "missing", header_font, fill=(140, 40, 40))
            canvas.paste(img, (x0, y + 8))
            if col in INN1_COLS or col == OURS_COL:
                color = (46, 110, 168) if col in INN1_COLS else (180, 110, 40)
                draw.rectangle((x0 - 1, y + 7, x0 + thumb, y + 8 + thumb), outline=color, width=2)
        y += row_h

    foot = find_font(11)
    draw.text(
        (pad, height - 22),
        "Blue = Innovation 1 fusion (push vs pull; UV protocol) · Orange = deployed Ours 189 (vertex protocol, FID 42.27). "
        "Gather UV FID 40.82 vs Screen-Splat 65.23.",
        font=foot,
        fill=(100, 105, 112),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[done] {out_path}")


def make_per_object_detail(
    out_dir: Path,
    cases: list[tuple[str, int, str]],
    gt_root: Path,
    baseline_root: Path,
    screen_root: Path,
    gather_root: Path,
    router_root: Path,
    ours_root: Path,
    views: list[int],
    thumb: int,
) -> None:
    """One object × multi-view strip with the same columns (no pipeline band)."""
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
            f"{obj.replace('_', ' ')}  |  Inn.1 Surface-Gather + Inn.2 Auto Local Refine  ({note})",
            font=header_font,
            fill=(255, 255, 255),
        )
        y = 40
        fills = [
            (235, 236, 238),
            (235, 236, 238),
            (220, 236, 250),
            (220, 236, 250),
            (235, 236, 238),
            (255, 236, 214),
        ]
        for i, ((title, _), fill) in enumerate(zip(COL_DEFS, fills)):
            x0 = label_w + i * cell_w
            draw.rectangle((x0, y, x0 + thumb, y + header_h - 4), fill=fill)
            draw_centered(draw, (x0, y + 8, x0 + thumb, y + header_h - 8), title, sub_font)
        y += header_h
        roots = [gt_root, baseline_root, screen_root, gather_root, router_root, ours_root]
        for view in views:
            draw.text((pad, y + thumb // 2 - 8), f"v{view:03d}", font=label_font, fill=(40, 44, 52))
            for col, root in enumerate(roots):
                x0 = label_w + col * cell_w
                img = load_rgb(root, obj, view, thumb)
                canvas.paste(img, (x0, y + 4))
            y += row_h
        out = out_dir / f"fig_unified_{obj}.png"
        canvas.save(out)
        print(f"[done] {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "docs/paper/figures"))
    parser.add_argument("--gt-root", default=str(DEFAULT_GT))
    parser.add_argument("--baseline-root", default=str(DEFAULT_BASELINE))
    parser.add_argument("--screen-root", default=str(DEFAULT_SCREEN))
    parser.add_argument("--gather-root", default=str(DEFAULT_GATHER))
    parser.add_argument("--router-root", default=str(DEFAULT_ROUTER))
    parser.add_argument("--ours-root", default=str(DEFAULT_OURS))
    parser.add_argument("--thumb", type=int, default=180)
    parser.add_argument("--detail-thumb", type=int, default=160)
    parser.add_argument("--detail-views", nargs="+", type=int, default=[1, 5, 10])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    make_figure(
        out_dir / "fig_unified_innovations.png",
        CASES,
        Path(args.gt_root),
        Path(args.baseline_root),
        Path(args.screen_root),
        Path(args.gather_root),
        Path(args.router_root),
        Path(args.ours_root),
        args.thumb,
    )
    make_per_object_detail(
        out_dir,
        CASES,
        Path(args.gt_root),
        Path(args.baseline_root),
        Path(args.screen_root),
        Path(args.gather_root),
        Path(args.router_root),
        Path(args.ours_root),
        list(args.detail_views),
        args.detail_thumb,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
