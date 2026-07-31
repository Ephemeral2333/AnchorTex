#!/usr/bin/env python3
"""Difference-emphasized paper figure: render + abs-diff heat + zoom crops.

Makes Baseline / Screen-Splat failures obvious versus PC-family methods by
pairing every method column with an error heatmap (vs GT) and a zoom inset.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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
DEFAULT_PC = (
    ROOT
    / "output/10_大狠劲视觉补图/166_PCNearestVertexColorFull54/"
    "full54_anchorGeom_pcNearestVertex_sub2/rendered_imgs"
)
DEFAULT_ROUTER = (
    ROOT
    / "output/10_大狠劲视觉补图/181_SyncDDNMRouterFull54/"
    "full54_pcDefault_syncScreenFallback_v1/rendered_imgs"
)
DEFAULT_174 = (
    ROOT
    / "output/10_大狠劲视觉补图/174_ClockDialDetailHybrid/"
    "full54_pc_screen_clockDialVertexBlend_a050/rendered_imgs"
)
DEFAULT_176 = (
    ROOT
    / "output/10_大狠劲视觉补图/176_VertexFusionGateFull54/"
    "full54_vertex_fusion_b2_alpha_prior_pc/rendered_imgs"
)
DEFAULT_179 = (
    ROOT
    / "output/10_大狠劲视觉补图/179_AutoLocalRefineFull54/"
    "full54_auto_local_refine_v1/rendered_imgs"
)
DEFAULT_182 = (
    ROOT
    / "output/10_大狠劲视觉补图/189_GatherRouterRefine12Full54/"
    "full54_auto_local_refine_v1/rendered_imgs"
)

# (object, view, zoom_box as fraction left,top,right,bottom of object bbox or full frame)
CASES = [
    {
        "object": "Tag_Dishtowel_18_x_26",
        "view": 5,
        "zoom": (0.28, 0.22, 0.72, 0.62),
        "note": "towel (189 kept)",
    },
    {
        "object": "Threshold_Porcelain_Teapot_White",
        "view": 5,
        "zoom": (0.30, 0.18, 0.70, 0.58),
        "note": "atlas seam / dark crack",
    },
    {
        "object": "Crosley_Alarm_Clock_Vintage_Metal",
        "view": 10,
        "zoom": (0.32, 0.28, 0.68, 0.72),
        "note": "dial detail",
    },
    {
        "object": "Threshold_Bead_Cereal_Bowl_White",
        "view": 1,
        "zoom": (0.25, 0.20, 0.75, 0.70),
        "note": "smooth porcelain noise",
    },
]


@dataclass(frozen=True)
class Method:
    label: str
    root: Path
    is_gt: bool = False


def find_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_rgba(root: Path, object_name: str, view_id: int, size: int) -> Image.Image:
    obj_dir = root / "google_scanned_objects" / object_name
    for name in (f"albedo_{view_id:03d}.png", f"color_{view_id:03d}.png"):
        path = obj_dir / name
        if path.exists():
            return Image.open(path).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    raise FileNotFoundError(f"missing {object_name} view {view_id} in {root}")


def composite_white(image: Image.Image) -> Image.Image:
    bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
    bg.alpha_composite(image)
    return bg.convert("RGB")


def abs_error(gt: Image.Image, pred: Image.Image) -> np.ndarray:
    gt_rgb = np.asarray(composite_white(gt)).astype(np.float32)
    pred_rgb = np.asarray(composite_white(pred)).astype(np.float32)
    mask = (np.asarray(gt.getchannel("A")) > 0) | (np.asarray(pred.getchannel("A")) > 0)
    err = np.abs(pred_rgb - gt_rgb).mean(axis=2) / 255.0
    err[~mask] = 0.0
    return err


def heat_from_error(err: np.ndarray, gain: float = 5.0) -> Image.Image:
    scaled = np.clip(err * gain, 0.0, 1.0)
    heat = np.ones((*err.shape, 3), dtype=np.float32) * 245.0
    heat[..., 0] = 255.0
    heat[..., 1] = 255.0 * (1.0 - 0.75 * scaled)
    heat[..., 2] = 255.0 * (1.0 - scaled)
    heat[err <= 0] = np.array([238.0, 240.0, 243.0], dtype=np.float32)
    return Image.fromarray(np.clip(heat, 0, 255).astype(np.uint8), mode="RGB")


def crop_frac(image: Image.Image, box: tuple[float, float, float, float], out: int) -> Image.Image:
    w, h = image.size
    l, t, r, b = box
    crop = image.crop((int(l * w), int(t * h), int(r * w), int(b * h)))
    return crop.resize((out, out), Image.Resampling.LANCZOS)


def draw_zoom_box(image: Image.Image, box: tuple[float, float, float, float], color=(220, 40, 40), width: int = 3) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    l, t, r, b = box
    draw.rectangle((int(l * w), int(t * h), int(r * w), int(b * h)), outline=color, width=width)
    return out


def mae_on_mask(err: np.ndarray) -> float:
    mask = err > 0
    if not mask.any():
        return 0.0
    return float(err[mask].mean())


def make_case_panel(
    out_path: Path,
    case: dict,
    methods: list[Method],
    thumb: int,
    zoom_size: int,
    gain: float,
) -> None:
    obj, view, zoom, note = case["object"], case["view"], case["zoom"], case["note"]
    title_h, header_h, pad = 44, 40, 10
    label_w = 90
    n = len(methods)
    # 3 rows: render+box, abs-diff, zoom
    row_h = [thumb + 8, thumb + 28, zoom_size + 8]
    width = label_w + n * (thumb + pad) + pad
    height = title_h + header_h + sum(row_h) + pad

    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    title_font = find_font(16)
    header_font = find_font(12)
    small_font = find_font(11)
    label_font = find_font(12)

    draw.rectangle((0, 0, width, title_h), fill=(31, 35, 42))
    short = obj.replace("_", " ")
    if len(short) > 48:
        short = short[:45] + "..."
    draw.text((pad, 12), f"{short}  |  view {view:03d}  |  {note}", font=title_font, fill=(255, 255, 255))

    gt = load_rgba(methods[0].root, obj, view, thumb)
    for i, method in enumerate(methods):
        x0 = label_w + i * (thumb + pad)
        draw.text((x0 + 4, title_h + 12), method.label.replace("\n", " "), font=header_font, fill=(25, 30, 38))

    y = title_h + header_h
    row_labels = ["render", "abs diff×5\nvs GT", "zoom"]
    for row_idx, (ylab, rh) in enumerate(zip(row_labels, row_h)):
        draw.multiline_text((8, y + rh // 2 - 16), ylab, font=label_font, fill=(40, 44, 52), spacing=2)
        for i, method in enumerate(methods):
            x0 = label_w + i * (thumb + pad)
            rgba = load_rgba(method.root, obj, view, thumb) if not method.is_gt else gt
            rgb = composite_white(rgba)
            if row_idx == 0:
                shown = draw_zoom_box(rgb, zoom) if not method.is_gt or True else rgb
                canvas.paste(shown, (x0, y + 4))
            elif row_idx == 1:
                if method.is_gt:
                    blank = Image.new("RGB", (thumb, thumb), (238, 240, 243))
                    canvas.paste(blank, (x0, y + 4))
                    draw.text((x0 + thumb // 2 - 18, y + thumb // 2), "GT", font=header_font, fill=(120, 120, 120))
                else:
                    err = abs_error(gt, rgba)
                    heat = heat_from_error(err, gain=gain).resize((thumb, thumb), Image.Resampling.NEAREST)
                    canvas.paste(heat, (x0, y + 4))
                    mae = mae_on_mask(err)
                    draw.text((x0 + 6, y + thumb + 8), f"MAE {mae:.3f}", font=small_font, fill=(180, 40, 40) if mae > 0.04 else (40, 110, 40))
            else:
                z = crop_frac(rgb, zoom, zoom_size)
                # center zoom under thumb
                zx = x0 + (thumb - zoom_size) // 2
                canvas.paste(z, (zx, y + 4))
        y += rh

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[done] {out_path}")


def make_summary_strip(out_path: Path, cases: list[dict], methods: list[Method], thumb: int, gain: float) -> None:
    """One compact figure: each case as a row of renders + MAE-annotated diffs."""
    focus = list(methods)

    title_h, header_h, pad = 48, 36, 8
    label_w = 160
    n = len(focus)
    # each case: render row + diff row
    case_h = 2 * (thumb + 22)
    width = label_w + n * (thumb + pad) + pad
    height = title_h + header_h + len(cases) * case_h + pad

    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    title_font = find_font(17)
    header_font = find_font(11)
    small_font = find_font(11)
    label_font = find_font(11)

    draw.rectangle((0, 0, width, title_h), fill=(31, 35, 42))
    draw.text((pad, 14), "Where the gap shows: Baseline / Screen-Splat artifacts vs Ours (abs-diff ×5 vs GT)", font=title_font, fill=(255, 255, 255))
    for i, m in enumerate(focus):
        x0 = label_w + i * (thumb + pad)
        draw.text((x0 + 2, title_h + 10), m.label.replace("\n", " "), font=header_font, fill=(25, 30, 38))

    y = title_h + header_h
    for case in cases:
        obj, view, zoom = case["object"], case["view"], case["zoom"]
        short = obj.replace("_", " ")
        if len(short) > 22:
            short = short[:20] + "..."
        draw.multiline_text((6, y + 20), f"{short}\nview {view:03d}\n{case['note']}", font=label_font, fill=(35, 38, 45), spacing=2)
        gt = load_rgba(focus[0].root, obj, view, thumb)
        # render row
        for i, m in enumerate(focus):
            x0 = label_w + i * (thumb + pad)
            rgba = gt if m.is_gt else load_rgba(m.root, obj, view, thumb)
            canvas.paste(draw_zoom_box(composite_white(rgba), zoom, width=2), (x0, y + 2))
        y += thumb + 6
        # diff row
        draw.text((6, y + thumb // 2 - 8), "abs diff", font=small_font, fill=(90, 90, 90))
        for i, m in enumerate(focus):
            x0 = label_w + i * (thumb + pad)
            if m.is_gt:
                blank = Image.new("RGB", (thumb, thumb), (238, 240, 243))
                canvas.paste(blank, (x0, y))
            else:
                rgba = load_rgba(m.root, obj, view, thumb)
                err = abs_error(gt, rgba)
                canvas.paste(heat_from_error(err, gain=gain), (x0, y))
                mae = mae_on_mask(err)
                color = (170, 35, 35) if mae > 0.045 else (35, 120, 50)
                draw.text((x0 + 4, y + thumb + 2), f"MAE {mae:.3f}", font=small_font, fill=color)
        y += thumb + 22

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[done] {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "docs/paper/figures"))
    parser.add_argument("--gt-root", default=str(DEFAULT_GT))
    parser.add_argument("--baseline-root", default=str(DEFAULT_BASELINE))
    parser.add_argument("--screen-root", default=str(DEFAULT_SCREEN))
    parser.add_argument("--pc-root", default=str(DEFAULT_PC))
    parser.add_argument("--router-root", default=str(DEFAULT_ROUTER))
    parser.add_argument("--hybrid174-root", default=str(DEFAULT_174))
    parser.add_argument("--fusion176-root", default=str(DEFAULT_176))
    parser.add_argument("--ours179-root", default=str(DEFAULT_179))
    parser.add_argument("--ours182-root", default=str(DEFAULT_182))
    parser.add_argument("--thumb", type=int, default=160)
    parser.add_argument("--zoom-size", type=int, default=140)
    parser.add_argument("--gain", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    methods = [
        Method("GT", Path(args.gt_root), is_gt=True),
        Method("Baseline\n(PointDreamer)", Path(args.baseline_root)),
        Method("Screen-Splat\n288", Path(args.screen_root)),
        Method("181 router", Path(args.router_root)),
        Method("174 clock\nblend", Path(args.hybrid174_root)),
        Method("Ours 189", Path(args.ours182_root)),
    ]
    methods_summary = [
        Method("GT", Path(args.gt_root), is_gt=True),
        Method("Baseline\n(PointDreamer)", Path(args.baseline_root)),
        Method("Screen-Splat\n288", Path(args.screen_root)),
        Method("181 router", Path(args.router_root)),
        Method("174 clock\nblend", Path(args.hybrid174_root)),
        Method("Ours 189", Path(args.ours182_root)),
    ]

    make_summary_strip(out_dir / "fig_gap_absdiff_summary.png", CASES, methods_summary, args.thumb, args.gain)

    for case in CASES:
        name = f"fig_gap_{case['object']}_v{case['view']:03d}.png"
        make_case_panel(out_dir / name, case, methods, args.thumb, args.zoom_size, args.gain)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
